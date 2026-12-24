from __future__ import annotations

import heapq
import json
import math
import re
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping, Sequence

from scheme_ingestion import MetadataValue, SchemeChunk
from search_terms import normalized_text, index_terms, query_terms


BM25_K1 = 1.2
BM25_B = 0.75
SCHEME_NAME_FIELD_WEIGHT = 3
SCHEME_TAG_FIELD_WEIGHT = 2
_CHUNK_HEADER_PATTERN = re.compile(r"\A(?:[^\n]*\n){4}")


@lru_cache(maxsize=16_384)
def metadata_values(value: MetadataValue | None) -> tuple[str, ...]:
    if not isinstance(value, str) or not value:
        return ()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
        return tuple(parsed)
    return (value,)


@lru_cache(maxsize=4_096)
def _normalized_values(value: MetadataValue | None) -> frozenset[str]:
    return frozenset(normalized_text(item) for item in metadata_values(value))


@lru_cache(maxsize=8_192)
def _topic_text_terms(text: str) -> frozenset[str]:
    return frozenset(query_terms(text))


@dataclass(frozen=True)
class SearchFilters:
    states: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    include_inactive: bool = False
    topic_terms: tuple[str, ...] = ()

    @property
    def narrows_results(self) -> bool:
        return bool(self.states or self.categories or self.topic_terms)

    def matches(self, metadata: Mapping[str, MetadataValue]) -> bool:
        publication_status = str(metadata.get("publication_status", "unknown"))
        if not self.include_inactive and publication_status.casefold() == "inactive":
            return False

        requested_states = {
            normalized_text(value) for value in self.states if value.strip()
        }
        if requested_states:
            available_states = _normalized_values(metadata.get("states"))
            if "all" not in available_states and not requested_states & available_states:
                return False

        requested_categories = {
            normalized_text(value) for value in self.categories if value.strip()
        }
        if requested_categories and not requested_categories & _normalized_values(
            metadata.get("categories")
        ):
            return False
        if self.topic_terms:
            topic_text = " ".join(
                (
                    str(metadata.get("name", "")),
                    *sorted(_normalized_values(metadata.get("categories"))),
                    *metadata_values(metadata.get("tags")),
                )
            )
            if not _topic_text_terms(topic_text).intersection(self.topic_terms):
                return False
        return True


@dataclass(frozen=True)
class LexicalMatch:
    chunk: SchemeChunk
    score: float


def chunk_body(page_content: str) -> str:
    return _CHUNK_HEADER_PATTERN.sub("", page_content, count=1)


def _lexical_document(chunk: SchemeChunk) -> str:
    """Weight the fields a citizen is most likely to name, as in BM25F."""

    name = str(chunk.metadata.get("name", ""))
    tags = " ".join(metadata_values(chunk.metadata.get("tags")))
    categories = " ".join(metadata_values(chunk.metadata.get("categories")))
    return " ".join(
        (
            *[name] * SCHEME_NAME_FIELD_WEIGHT,
            *[tags] * SCHEME_TAG_FIELD_WEIGHT,
            categories,
            chunk_body(chunk.page_content),
        )
    )


class LexicalIndex:
    """Small in-process BM25 index over the canonical section chunks."""

    def __init__(self, chunks: Sequence[SchemeChunk]) -> None:
        if not chunks:
            raise ValueError("lexical index requires at least one chunk")
        self._chunks = tuple(chunks)
        document_lengths = array("i")
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for document_index, chunk in enumerate(self._chunks):
            frequencies = Counter(index_terms(_lexical_document(chunk)))
            document_length = sum(frequencies.values())
            document_lengths.append(max(document_length, 1))
            for term, frequency in frequencies.items():
                postings[term].append((document_index, frequency))

        self._postings = dict(postings)
        average_length = sum(document_lengths) / len(document_lengths)
        self._length_norms = array(
            "d",
            (
                BM25_K1 * (1 - BM25_B + BM25_B * (length / average_length))
                for length in document_lengths
            ),
        )

    def inverse_document_frequency(self, term: str) -> float:
        document_count = len(self._chunks)
        document_frequency = len(self._postings.get(term, ()))
        return math.log(
            1 + (document_count - document_frequency + 0.5)
            / (document_frequency + 0.5)
        )

    def search(
        self,
        terms: Sequence[str],
        *,
        filters: SearchFilters,
        limit: int,
    ) -> tuple[LexicalMatch, ...]:
        if not terms or limit < 1:
            return ()

        scores: dict[int, float] = defaultdict(float)
        allowed: dict[int, bool] = {}
        for term in dict.fromkeys(terms):
            matches = self._postings.get(term, ())
            if not matches:
                continue
            inverse_document_frequency = self.inverse_document_frequency(term)
            for document_index, frequency in matches:
                is_allowed = allowed.get(document_index)
                if is_allowed is None:
                    is_allowed = filters.matches(self._chunks[document_index].metadata)
                    allowed[document_index] = is_allowed
                if not is_allowed:
                    continue
                denominator = frequency + self._length_norms[document_index]
                scores[document_index] += inverse_document_frequency * (
                    frequency * (BM25_K1 + 1) / denominator
                )

        ordered = heapq.nsmallest(
            limit,
            scores.items(),
            key=lambda item: (-item[1], self._chunks[item[0]].document_id),
        )
        return tuple(
            LexicalMatch(chunk=self._chunks[index], score=score)
            for index, score in ordered
        )
