from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, Iterable, Mapping, Sequence
from urllib.parse import urlparse

from lexical_index import (
    LexicalIndex,
    SearchFilters,
    chunk_body,
    metadata_values,
)
from name_index import (
    CONFIDENT_NAME_SCORE,
    SchemeNameIndex,
    SchemeNameMatch,
    SECTION_TERMS,
    merged_name_matches,
)
from scheme_ingestion import MetadataValue, SchemeChunk
from search_terms import (
    # Not used here: tests/test_trust_regressions.py still imports it from this module.
    _canonical_term,
    expansion_terms,
    normalized_text,
    index_terms,
    query_terms,
)

DEFAULT_RESULT_LIMIT = 6
DEFAULT_CANDIDATE_LIMIT = 60
DEFAULT_MIN_CONFIDENCE = 0.42
# Reciprocal Rank Fusion constant from Cormack et al., SIGIR 2009.
RRF_K = 60
NAME_MATCH_WEIGHT = 3.0
# Unknown state favours schemes open everywhere; a known state favours its own schemes.
SCOPE_MATCH_BONUS = 0.5 / RRF_K
# A cross-encoder reads each pair on CPU at about 90 ms, so it sees only the strongest
# candidates. These are the least harmful dev settings; hybrid search ranks better without it.
RERANK_CANDIDATE_LIMIT = 5
RERANK_WEIGHT = 0.5
FILTERED_VECTOR_OVERSAMPLE = 5
MAX_EVIDENCE_PER_SCHEME = 2
# all-MiniLM-L6-v2 cosine relevance: unrelated text sits near 0.3, matches above 0.6.
VECTOR_NOISE_FLOOR = 0.42
VECTOR_FULL_MATCH = 0.72
# multilingual-e5-small sits higher: unrelated top hits near 0.80, matches above 0.86.
E5_VECTOR_NOISE_FLOOR = 0.78
E5_VECTOR_FULL_MATCH = 0.86
MAX_ALTERNATIVE_QUERIES = 3
ALTERNATIVE_QUERY_WEIGHT = 0.5
MAX_NAME_WORDS = 6
# Punctuation and the words for "and" or "or" that separate two scheme names.
_BETWEEN_NAMES = re.compile(
    r"[.?!।,;:()]+|(?<!\S)(?:and|or|with|than|vs|versus|aur|ya|ar|aar|ba|और|या|तथा|আর|ও|এবং|বা|নাকি|&)(?!\S)", re.I,
)
# Off by default until measured: reject when the best scheme lacks the query's rarest known word.
OFF_TOPIC_KEY_TERM_RULE = False
TERM_CACHE_PASSAGES = 2048
@dataclass(frozen=True)
class VectorCandidate:
    page_content: str
    metadata: Mapping[str, MetadataValue]
    relevance_score: float


@dataclass(frozen=True)
class RetrievalEvidence:
    scheme_id: str
    scheme_name: str
    section: str
    supporting_text: str
    source_url: str
    last_verified_at: str
    publication_status: str
    source_status: str
    applicable_states: tuple[str, ...]
    categories: tuple[str, ...]
    lexical_score: float
    vector_score: float
    reranker_score: float
    required_documents: tuple[str, ...] = ()
    confidence: float = 0.0
    myscheme_url: str = ""
    reference_url: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "scheme_id": self.scheme_id,
            "scheme_name": self.scheme_name,
            "section": self.section,
            "supporting_text": self.supporting_text,
            "source_url": self.source_url or None,
            "myscheme_url": self.myscheme_url or None,
            "reference_url": self.reference_url or None,
            "last_verified_at": self.last_verified_at or None,
            "publication_status": self.publication_status,
            "source_status": self.source_status,
            "applicable_states": list(self.applicable_states),
            "categories": list(self.categories),
            "required_documents": list(self.required_documents),
            "scores": {
                "lexical": self.lexical_score,
                "vector": self.vector_score,
                "reranker": self.reranker_score,
                "confidence": self.confidence,
            },
        }


@dataclass(frozen=True)
class SearchResponse:
    query: str
    normalized_terms: tuple[str, ...]
    evidence: tuple[RetrievalEvidence, ...]
    rejected: bool
    rejection_reason: str | None
    vector_degraded: bool
    reranker_degraded: bool = False

    def to_tool_payload(self) -> dict[str, object]:
        return {
            "query": self.query,
            "normalized_terms": list(self.normalized_terms),
            "rejected": self.rejected,
            "rejection_reason": self.rejection_reason,
            "vector_degraded": self.vector_degraded,
            "reranker_degraded": self.reranker_degraded,
            "evidence": [item.to_dict() for item in self.evidence],
        }


VectorSearch =Callable[[str, int], Sequence[VectorCandidate]]
Reranker = Callable[[str, Sequence[str]], Sequence[float]]


def _candidate_key(
    page_content: str,
    metadata: Mapping[str, MetadataValue],
) -> tuple[str, str, int, str]:
    chunk_index = metadata.get("chunk_index", 0)
    return (
        str(metadata.get("scheme_id", "")),
        str(metadata.get("section", "")),
        int(chunk_index) if isinstance(chunk_index, int) else 0,
        page_content,
    )


def _english_terms(terms: Sequence[str]) -> Sequence[str]:
    """Untranslated words cannot occur in the English records, so they would only dilute a match."""

    translated = [term for term in terms if term.isascii()]
    # One known word is too little to tell a real question from an off-topic sentence.
    return translated if len(translated) >= 2 else terms


def _english_query(query: str, terms: Sequence[str]) -> str:
    """English-only models read non-Latin text through its aliases."""

    return query if query.isascii() else " ".join(_english_terms(terms))


def _bounded_score(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))


@dataclass
class _Candidate:
    page_content: str
    metadata: Mapping[str, MetadataValue]
    lexical_raw: float = 0.0
    lexical_rank: int | None = None
    profile_rank: int | None = None
    vector_score: float = 0.0
    vector_rank: int | None = None
    rerank_rank: int | None = None
    alternative_score: float = 0.0

    @property
    def fused_score(self) -> float:
        score = sum(
            1 / (RRF_K + rank)
            for rank in (self.lexical_rank, self.vector_rank)
            if rank is not None
        )
        if self.rerank_rank is not None:
            score += RERANK_WEIGHT / (RRF_K + self.rerank_rank)
        return score + self.alternative_score

    @property
    def profile_score(self) -> float:
        """Strength of the scheme as a whole, which never reorders its passages."""

        return 1 / (RRF_K + self.profile_rank) if self.profile_rank is not None else 0.0


@lru_cache(maxsize=TERM_CACHE_PASSAGES)
def _passage_terms(name: str, tags: str, categories: str, page_content: str) -> frozenset[str]:
    """Only passages that become candidates are tokenized, and the common ones once."""

    return frozenset(
        index_terms(
            " ".join(
                (
                    name,
                    " ".join(metadata_values(tags)),
                    " ".join(metadata_values(categories)),
                    chunk_body(page_content),
                )
            )
        )
    )


def _candidate_terms(candidate: _Candidate) -> frozenset[str]:
    return _passage_terms(
        str(candidate.metadata.get("name", "")),
        candidate.metadata.get("tags"),
        candidate.metadata.get("categories"),
        candidate.page_content,
    )


_LINK_PATTERN = re.compile(r"https?://[^\s<>\"\]|]+", re.IGNORECASE)


def _government_link(text: str) -> str:
    """First government link written in the passage; it is not a verified source."""

    for match in _LINK_PATTERN.finditer(text):
        link = match.group().rstrip(".,;:!?)([{}'*_`\u2019\u201d")
        try:
            parsed = urlparse(link)
        except ValueError:
            continue
        host = parsed.hostname or ""
        # A backslash or "@" makes browsers and urlparse disagree about the host.
        if "@" in parsed.netloc or not re.fullmatch(r"[a-z0-9.:-]+", parsed.netloc, re.IGNORECASE):
            continue
        if host == "myscheme.gov.in" or host.endswith(".myscheme.gov.in"):
            continue
        if host in {"gov.in", "nic.in"} or host.endswith((".gov.in", ".nic.in")):
            return link
    return ""


def _myscheme_url(metadata: Mapping[str, MetadataValue]) -> str:
    slug = str(metadata.get("slug", ""))
    if metadata.get("slug_collision_review_required") or not re.fullmatch(r"[a-z0-9-]+", slug):
        return ""
    return f"https://www.myscheme.gov.in/schemes/{slug}"


def _evidence(
    page_content: str,
    metadata: Mapping[str, MetadataValue],
    *,
    lexical_score: float = 0.0,
    vector_score: float = 0.0,
    reranker_score: float = 0.0,
    confidence: float = 0.0,
) -> RetrievalEvidence:
    return RetrievalEvidence(
        scheme_id=str(metadata.get("scheme_id", "")),
        scheme_name=str(metadata.get("name", "")),
        section=str(metadata.get("section", "unknown")),
        supporting_text=page_content,
        source_url=str(metadata.get("source_url", "")),
        last_verified_at=str(metadata.get("last_verified_at", "")),
        publication_status=str(metadata.get("publication_status", "unknown")),
        source_status=str(metadata.get("source_status", "unverified")),
        applicable_states=metadata_values(metadata.get("states")),
        categories=metadata_values(metadata.get("categories")),
        lexical_score=round(lexical_score, 6),
        vector_score=round(vector_score, 6),
        reranker_score=round(reranker_score, 6),
        required_documents=metadata_values(metadata.get("required_documents")),
        confidence=round(confidence, 6),
        myscheme_url=_myscheme_url(metadata),
        reference_url=_government_link(page_content),
    )


class SchemeSearchService:
    """Hybrid search: BM25 and vector rankings merged with Reciprocal Rank Fusion."""

    def __init__(
        self,
        chunks: Sequence[SchemeChunk],
        *,
        vector_search: VectorSearch | None = None,
        reranker: Reranker | None = None,
        multilingual_vectors: bool = False,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    ) -> None:
        if not 0 < min_confidence <= 1:
            raise ValueError("min_confidence must be greater than zero and at most one")
        if candidate_limit < 1:
            raise ValueError("candidate_limit must be positive")
        self._lexical_index = LexicalIndex(chunks)
        # One short document per scheme, so a long FAQ passage cannot outrank what a scheme is for.
        self._profile_index = LexicalIndex(
            [chunk for chunk in chunks if chunk.metadata.get("section") == "overview"] or chunks
        )
        self._vector_search = vector_search
        self._reranker = reranker
        self._multilingual_vectors = multilingual_vectors
        self._vector_noise_floor = E5_VECTOR_NOISE_FLOOR if multilingual_vectors else VECTOR_NOISE_FLOOR
        self._vector_full_match = E5_VECTOR_FULL_MATCH if multilingual_vectors else VECTOR_FULL_MATCH
        self._min_confidence = min_confidence
        self._candidate_limit = candidate_limit
        self._chunks_by_scheme: dict[str, list[SchemeChunk]] = defaultdict(list)
        for chunk in chunks:
            self._chunks_by_scheme[str(chunk.metadata.get("scheme_id", ""))].append(chunk)
        self._name_index = SchemeNameIndex(
            {
                scheme_id: str(scheme_chunks[0].metadata.get("name", ""))
                for scheme_id, scheme_chunks in self._chunks_by_scheme.items()
            }
        )

    def scheme_name_match(self, query: str) -> SchemeNameMatch | None:
        """Return the scheme a message clearly names, if any."""

        matches = self._name_index.match(query, limit=1)
        if matches and matches[0].score >= CONFIDENT_NAME_SCORE:
            return matches[0]
        return None

    def named_schemes(self, message: str) -> set[str]:
        """The schemes a message names, read one phrase at a time so two names do not dilute."""

        found: set[str] = set()
        for part in _BETWEEN_NAMES.split(message):
            words = part.split()
            start = 0
            while start < len(words) and len(found) < 2:
                for length in range(min(MAX_NAME_WORDS, len(words) - start), 0, -1):
                    match = self._name_index.distinctive_match(" ".join(words[start : start + length]))
                    if match:
                        found.add(match.scheme_id)
                        start += length
                        break
                else:
                    start += 1
        return found

    def names_scheme_in_full(self, query: str) -> bool:
        return self._name_index.phrase_match(query) is not None

    def scheme_evidence(
        self,
        scheme_id: str,
        *,
        sections: Sequence[str],
        per_section: int = 3,
    ) -> tuple[RetrievalEvidence, ...]:
        """Load sections by identity so a rule never depends on what ranked highly."""

        selected: list[RetrievalEvidence] = []
        scheme_chunks = self._chunks_by_scheme.get(scheme_id, ())
        for section in sections:
            section_chunks = [
                chunk for chunk in scheme_chunks if chunk.metadata.get("section") == section
            ]
            selected.extend(
                _evidence(chunk.page_content, chunk.metadata)
                for chunk in section_chunks[:per_section]
            )
        return tuple(selected)

    def _section_chunk(
        self,
        scheme_id: str,
        section: str,
    ) -> SchemeChunk | None:
        return next(
            (
                chunk
                for chunk in self._chunks_by_scheme.get(scheme_id, ())
                if chunk.metadata.get("section") == section
            ),
            None,
        )

    def _term_weights(self, terms: Sequence[str]) -> dict[str, float]:
        return {
            term: self._lexical_index.inverse_document_frequency(term)
            for term in _english_terms(terms)
        }

    @staticmethod
    def _coverage(weights: Mapping[str, float], candidate: _Candidate) -> float:
        """Share of the query's information content that this chunk contains."""

        total_weight = sum(weights.values())
        if total_weight <= 0:
            return 0.0
        chunk_terms = _candidate_terms(candidate)
        return sum(weight for term, weight in weights.items() if term in chunk_terms) / total_weight

    def _lacks_key_term(
        self,
        terms: Sequence[str],
        candidates: Iterable[_Candidate],
    ) -> bool:
        """True if no passage of the scheme has the query's rarest word known to the data."""

        known = [
            term
            for term in terms
            if term not in SECTION_TERMS and term in self._lexical_index._postings
        ]
        if not known:
            return False
        key_term = max(known, key=self._lexical_index.inverse_document_frequency)
        return not any(key_term in _candidate_terms(candidate) for candidate in candidates)

    def _vector_candidates(
        self,
        query: str,
        terms: Sequence[str],
        filters: SearchFilters,
    ) -> tuple[Sequence[VectorCandidate], bool]:
        if self._vector_search is None:
            return (), False
        vector_query = query if self._multilingual_vectors else _english_query(query, terms)
        fetch_limit = self._candidate_limit
        if filters.narrows_results:
            fetch_limit *= FILTERED_VECTOR_OVERSAMPLE
        try:
            return self._vector_search(vector_query, fetch_limit), False
        except Exception:
            return (), True

    def _rerank(
        self,
        query: str,
        terms: Sequence[str],
        candidates: Iterable[_Candidate],
    ) -> bool:
        """Rank the strongest candidates by content; return True if the reranker failed."""

        if self._reranker is None:
            return False
        pool = sorted(
            candidates,
            key=lambda item: -(item.fused_score + item.profile_score),
        )[:RERANK_CANDIDATE_LIMIT]
        try:
            scores = self._reranker(
                _english_query(query, terms),
                [candidate.page_content for candidate in pool],
            )
            if len(scores) != len(pool):
                raise ValueError("reranker must return one score per passage")
        except Exception:
            return True
        order = sorted(range(len(pool)), key=lambda index: -float(scores[index]))
        for rank, index in enumerate(order, start=1):
            pool[index].rerank_rank = rank
        return False

    def _lexical_candidates(
        self,
        terms: tuple[str, ...],
        selected_filters: SearchFilters,
    ) -> dict[tuple[str, str, int, str], _Candidate]:
        searched_terms = (*terms, *expansion_terms(terms))
        candidates: dict[tuple[str, str, int, str], _Candidate] = {}
        lexical_matches = self._lexical_index.search(
            searched_terms,
            filters=selected_filters,
            limit=self._candidate_limit,
        )
        for rank, match in enumerate(lexical_matches, start=1):
            key = _candidate_key(match.chunk.page_content, match.chunk.metadata)
            candidates[key] = _Candidate(
                page_content=match.chunk.page_content,
                metadata=match.chunk.metadata,
                lexical_raw=match.score,
                lexical_rank=rank,
            )

        profile_matches = self._profile_index.search(
            searched_terms,
            filters=selected_filters,
            limit=self._candidate_limit,
        )
        for rank, match in enumerate(profile_matches, start=1):
            key = _candidate_key(match.chunk.page_content, match.chunk.metadata)
            candidate = candidates.setdefault(
                key,
                _Candidate(page_content=match.chunk.page_content, metadata=match.chunk.metadata),
            )
            candidate.profile_rank = rank
        return candidates

    def _add_vector_ranking(
        self,
        candidates: dict[tuple[str, str, int, str], _Candidate],
        text: str,
        text_terms: Sequence[str],
        filters: SearchFilters,
        weight: float | None,
    ) -> bool:
        """Add one query's vector matches; return True if the search was degraded."""

        matches, degraded = self._vector_candidates(text, text_terms, filters)
        vector_rank = 0
        for match in matches:
            if (
                not match.page_content.strip()
                or not str(match.metadata.get("scheme_id", "")).strip()
                or not str(match.metadata.get("name", "")).strip()
                or not str(match.metadata.get("section", "")).strip()
            ):
                degraded = True
                continue
            if not filters.matches(match.metadata):
                continue
            vector_rank += 1
            key = _candidate_key(match.page_content, match.metadata)
            candidate = candidates.setdefault(
                key,
                _Candidate(page_content=match.page_content, metadata=match.metadata),
            )
            candidate.vector_score = max(
                candidate.vector_score,
                _bounded_score(match.relevance_score),
            )
            if weight is None:
                candidate.vector_rank = vector_rank
            else:
                candidate.alternative_score += weight / (RRF_K + vector_rank)
        return degraded

    def _add_name_matches(
        self,
        candidates: dict[tuple[str, str, int, str], _Candidate],
        normalized_query: str,
        alternatives: Sequence[tuple[str, tuple[str, ...]]],
        selected_filters: SearchFilters,
        requested_section: str,
    ) -> tuple[dict[str, float], dict[str, float]]:
        name_scores: dict[str, float] = {}
        name_boosts: dict[str, float] = {}
        name_matches = self._name_index.match(normalized_query)
        if alternatives:
            best_alternative = max(
                (self._name_index.match(text) for text, _ in alternatives),
                key=lambda matches: matches[0].score if matches else 0.0,
            )
            name_matches = tuple(merged_name_matches(name_matches, best_alternative))
        for rank, match in enumerate(name_matches, start=1):
            representative = self._section_chunk(match.scheme_id, requested_section)
            representative = representative or self._section_chunk(match.scheme_id, "overview")
            if representative is None or not selected_filters.matches(representative.metadata):
                continue
            name_scores[match.scheme_id] = match.score
            name_boosts[match.scheme_id] = NAME_MATCH_WEIGHT * match.score / (RRF_K + rank)
            key = _candidate_key(representative.page_content, representative.metadata)
            candidates.setdefault(
                key,
                _Candidate(
                    page_content=representative.page_content,
                    metadata=representative.metadata,
                ),
            )
        return name_scores, name_boosts

    def search(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        limit: int = DEFAULT_RESULT_LIMIT,
        alternative_queries: Sequence[str] = (),
    ) -> SearchResponse:
        normalized_query = query.strip()
        terms = query_terms(normalized_query)
        selected_filters = filters or SearchFilters()
        alternatives = [
            (text, alternative_terms)
            for text in dict.fromkeys(item.strip() for item in alternative_queries)
            if text != normalized_query and (alternative_terms := query_terms(text))
        ][:MAX_ALTERNATIVE_QUERIES]
        if not normalized_query or not (terms or alternatives) or limit < 1:
            return SearchResponse(
                query=normalized_query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="query_has_no_searchable_terms",
                vector_degraded=False,
            )

        candidates = self._lexical_candidates(terms, selected_filters)

        vector_degraded = False
        if terms:
            vector_degraded |= self._add_vector_ranking(
                candidates, normalized_query, terms, selected_filters, None
            )
        for text, alternative_terms in alternatives:
            lexical = self._lexical_index.search(
                (*alternative_terms, *expansion_terms(alternative_terms)),
                filters=selected_filters,
                limit=self._candidate_limit,
            )
            for rank, match in enumerate(lexical, start=1):
                key = _candidate_key(match.chunk.page_content, match.chunk.metadata)
                candidate = candidates.setdefault(
                    key,
                    _Candidate(page_content=match.chunk.page_content, metadata=match.chunk.metadata),
                )
                candidate.lexical_raw = max(candidate.lexical_raw, match.score)
                candidate.alternative_score += ALTERNATIVE_QUERY_WEIGHT / (RRF_K + rank)
            vector_degraded |= self._add_vector_ranking(
                candidates, text, alternative_terms, selected_filters, ALTERNATIVE_QUERY_WEIGHT
            )

        requested_section = self._requested_section(set(terms))
        name_scores, name_boosts = self._add_name_matches(
            candidates, normalized_query, alternatives, selected_filters, requested_section
        )

        if not candidates:
            return SearchResponse(
                query=normalized_query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="no_candidates",
                vector_degraded=vector_degraded,
            )

        reranker_degraded = self._rerank(normalized_query, terms, candidates.values())
        response = self._ranked_response(
            normalized_query,
            terms,
            candidates.values(),
            name_scores=name_scores,
            name_boosts=name_boosts,
            requested_section=requested_section,
            state_known=bool(selected_filters.states),
            limit=limit,
            vector_degraded=vector_degraded,
            alternative_terms=[alternative_terms for _, alternative_terms in alternatives],
        )
        return replace(response, reranker_degraded=reranker_degraded)

    def _score_candidates(
        self,
        candidates: Iterable[_Candidate],
        term_weights: Sequence[Mapping[str, float]],
        name_scores: Mapping[str, float],
        requested_section: str,
        vector_active: bool,
    ) -> tuple[
        dict[str, list[_Candidate]],
        dict[str, list[RetrievalEvidence]],
        Counter[str],
    ]:
        by_candidates: dict[str, list[_Candidate]] = defaultdict(list)
        by_scheme: dict[str, list[RetrievalEvidence]] = defaultdict(list)
        scheme_scores: Counter[str] = Counter()
        for candidate in candidates:
            scheme_id = str(candidate.metadata.get("scheme_id", ""))
            by_candidates[scheme_id].append(candidate)
            scheme_scores[scheme_id] += candidate.profile_score
            coverage = max(self._coverage(weights, candidate) for weights in term_weights)
            confidence = coverage
            if vector_active:
                semantic = _bounded_score(
                    (candidate.vector_score - self._vector_noise_floor)
                    / (self._vector_full_match - self._vector_noise_floor)
                )
                confidence = max(coverage * 0.75, (coverage + semantic) / 2)
            name_score = name_scores.get(scheme_id, 0.0)
            if name_score >= CONFIDENT_NAME_SCORE:
                confidence = max(confidence, name_score)
            fused = candidate.fused_score
            if candidate.metadata.get("section") == requested_section:
                fused += 0.25 / RRF_K
            by_scheme[scheme_id].append(
                _evidence(
                    candidate.page_content,
                    candidate.metadata,
                    lexical_score=1 - math.exp(-candidate.lexical_raw / 3.0),
                    vector_score=candidate.vector_score,
                    reranker_score=fused,
                    confidence=confidence,
                )
            )
        return by_candidates, by_scheme, scheme_scores

    @staticmethod
    def _add_scheme_support(
        by_scheme: Mapping[str, list[RetrievalEvidence]],
        scheme_scores: Counter[str],
        name_boosts: Mapping[str, float],
        state_known: bool,
    ) -> None:
        """Sort each scheme's passages and add their support to its score."""

        for scheme_id, evidence in by_scheme.items():
            evidence.sort(
                key=lambda item: (
                    -item.reranker_score,
                    item.section,
                    item.supporting_text,
                )
            )
            # Several matching sections are stronger support than one lucky chunk.
            support = sum(
                item.reranker_score / (position + 1)
                for position, item in enumerate(evidence[:3])
            )
            scheme_scores[scheme_id] += support + name_boosts.get(scheme_id, 0.0)
            nationwide = "all" in {
                normalized_text(state) for state in evidence[0].applicable_states
            }
            if nationwide != state_known:
                scheme_scores[scheme_id] += SCOPE_MATCH_BONUS

    def _select_evidence(
        self,
        ranked_schemes: Sequence[str],
        by_scheme: Mapping[str, list[RetrievalEvidence]],
        scheme_scores: Counter[str],
        limit: int,
    ) -> tuple[RetrievalEvidence, ...]:
        selected: list[RetrievalEvidence] = []
        result_floor = self._min_confidence * 0.6
        for scheme_id in ranked_schemes:
            scheme_evidence = [
                item for item in by_scheme[scheme_id] if item.confidence >= result_floor
            ][:MAX_EVIDENCE_PER_SCHEME]
            for item in scheme_evidence:
                selected.append(
                    replace(item, reranker_score=round(scheme_scores[scheme_id], 6))
                )
            if len(selected) >= limit:
                break
        return tuple(selected[:limit])

    def _ranked_response(
        self,
        query: str,
        terms: tuple[str, ...],
        candidates: Iterable[_Candidate],
        *,
        name_scores: Mapping[str, float],
        name_boosts: Mapping[str, float],
        requested_section: str,
        state_known: bool,
        limit: int,
        vector_degraded: bool,
        alternative_terms: Sequence[Sequence[str]] = (),
    ) -> SearchResponse:
        term_weights = [self._term_weights(item) for item in (terms, *alternative_terms)]
        vector_active = self._vector_search is not None and not vector_degraded
        by_candidates, by_scheme, scheme_scores = self._score_candidates(
            candidates, term_weights, name_scores, requested_section, vector_active
        )
        self._add_scheme_support(by_scheme, scheme_scores, name_boosts, state_known)

        ranked_schemes = sorted(
            by_scheme,
            key=lambda scheme_id: (-scheme_scores[scheme_id], scheme_id),
        )
        best_confidence = max(
            item.confidence for evidence in by_scheme.values() for item in evidence
        )
        off_topic = False
        if OFF_TOPIC_KEY_TERM_RULE:
            best_scheme = ranked_schemes[0]
            strong_evidence = name_scores.get(best_scheme, 0.0) >= CONFIDENT_NAME_SCORE or (
                vector_active
                and any(
                    candidate.vector_score >= self._vector_full_match
                    for candidate in by_candidates[best_scheme]
                )
            )
            off_topic = not strong_evidence and all(
                self._lacks_key_term(item, by_candidates[best_scheme])
                for item in (terms, *alternative_terms)
            )
        if off_topic or best_confidence < self._min_confidence:
            return SearchResponse(
                query=query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="low_confidence",
                vector_degraded=vector_degraded,
            )

        return SearchResponse(
            query=query,
            normalized_terms=terms,
            evidence=self._select_evidence(ranked_schemes, by_scheme, scheme_scores, limit),
            rejected=False,
            rejection_reason=None,
            vector_degraded=vector_degraded,
        )

    @staticmethod
    def _requested_section(terms: set[str]) -> str:
        if terms.intersection({"eligible", "eligibility", "qualify"}):
            return "eligibility"
        if terms.intersection({"apply", "application", "document"}):
            return "application"
        if terms.intersection({"benefit", "amount"}):
            return "benefits"
        return "overview"


@dataclass(frozen=True)
class RetrievalEvaluationCase:
    query: str
    expected_scheme_ids: frozenset[str]
    filters: SearchFilters = SearchFilters()


@dataclass(frozen=True)
class RetrievalEvaluation:
    recall_at_limit: float
    mean_reciprocal_rank: float
    rejection_accuracy: float


def evaluate_retrieval(
    service: SchemeSearchService,
    cases: Sequence[RetrievalEvaluationCase],
    *,
    limit: int = 10,
) -> RetrievalEvaluation:
    if not cases:
        raise ValueError("retrieval evaluation requires at least one case")

    expected_total = 0
    retrieved_expected = 0
    reciprocal_rank_sum = 0.0
    rejection_cases = 0
    correct_rejections = 0
    for case in cases:
        response = service.search(case.query, filters=case.filters, limit=limit)
        retrieved_ids = [item.scheme_id for item in response.evidence]
        if case.expected_scheme_ids:
            expected_total += len(case.expected_scheme_ids)
            retrieved_expected += len(
                case.expected_scheme_ids.intersection(retrieved_ids)
            )
            first_relevant_rank = next(
                (
                    rank
                    for rank, scheme_id in enumerate(retrieved_ids, start=1)
                    if scheme_id in case.expected_scheme_ids
                ),
                None,
            )
            if first_relevant_rank is not None:
                reciprocal_rank_sum += 1 / first_relevant_rank
        else:
            rejection_cases += 1
            if response.rejected:
                correct_rejections += 1

    positive_cases = sum(bool(case.expected_scheme_ids) for case in cases)
    return RetrievalEvaluation(
        recall_at_limit=(
            retrieved_expected / expected_total if expected_total else 1.0
        ),
        mean_reciprocal_rank=(
            reciprocal_rank_sum / positive_cases if positive_cases else 1.0
        ),
        rejection_accuracy=(
            correct_rejections / rejection_cases if rejection_cases else 1.0
        ),
    )
