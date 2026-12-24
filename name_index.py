from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping

from search_terms import (
    TERM_EXPANSIONS,
    expansion_terms,
    latin_name_query,
    unicode_terms,
    word_similarity,
    word_trigrams,
    query_terms,
)


MIN_NAME_SCORE = 0.5
CONFIDENT_NAME_SCORE = 0.72
# Whole-name similarity alone lets one shared word through, as in "Seed Capital" for
# "capital of France", so every query word must also resemble a word in the name.
TRIGRAM_MATCH_THRESHOLD = 0.36
TRIGRAM_WORD_FLOOR = 0.25
TRIGRAM_RARE_TERM_SCHEMES = 3
# One transliterated word proves less: "thik" (okay) is close to "aarthik" and "dhanyavad"
# (thanks) to "dhan", so short words are left to exact matching and longer ones must be closer.
TRIGRAM_LONE_WORD_FLOOR = 0.35
TRIGRAM_LONE_WORD_LENGTH = 5
# A word in more names than this does not tell one scheme from another.
DISTINCTIVE_TERM_SCHEMES = 30
# A name of this many words is a name even when all of them are common.
LONG_NAME_WORDS = 5
_BRACKETED_PATTERN = re.compile(r"[\(\[]([^()\[\]]*)[\)\]]")
# These words pick a section of a scheme and never identify the scheme itself.
SECTION_TERMS = frozenset(
    {
        "amount",
        "application",
        "apply",
        "benefit",
        "criteria",
        "detail",
        "document",
        "eligibility",
        "eligible",
        "explain",
        "how",
        "qualify",
        "tell",
        "yojana",
        "yojna",
    }
)

@dataclass(frozen=True)
class SchemeNameMatch:
    scheme_id: str
    scheme_name: str
    score: float


def merged_name_matches(
    first: Iterable[SchemeNameMatch],
    second: Iterable[SchemeNameMatch],
) -> list[SchemeNameMatch]:
    """Each scheme once with its higher score, best first."""

    best: dict[str, SchemeNameMatch] = {}
    for item in (*first, *second):
        if item.scheme_id not in best or item.score > best[item.scheme_id].score:
            best[item.scheme_id] = item
    return sorted(best.values(), key=lambda item: (-item.score, item.scheme_id))


class SchemeNameIndex:
    """Find schemes a query names, weighting rare words such as Kanyashree."""

    def __init__(self, names: Mapping[str, str]) -> None:
        self._names = dict(names)
        self._terms = {
            scheme_id: frozenset(query_terms(name))
            for scheme_id, name in self._names.items()
        }
        self._postings: dict[str, list[str]] = defaultdict(list)
        for scheme_id, terms in self._terms.items():
            for term in terms:
                self._postings[term].append(scheme_id)
        scheme_count = max(len(self._names), 1)
        self._default_weight = math.log(1 + scheme_count)
        self._weights = {
            term: math.log(1 + scheme_count / len(scheme_ids))
            for term, scheme_ids in self._postings.items()
        }
        self._trigram_postings: dict[str, list[str]] = defaultdict(list)
        scheme_trigrams: dict[str, set[str]] = {}
        for scheme_id, terms in self._terms.items():
            scheme_trigrams[scheme_id] = {
                trigram
                for term in terms - SECTION_TERMS
                for trigram in word_trigrams(term)
            }
            for trigram in scheme_trigrams[scheme_id]:
                self._trigram_postings[trigram].append(scheme_id)
        self._trigram_weights = {
            trigram: math.log(1 + scheme_count / len(scheme_ids))
            for trigram, scheme_ids in self._trigram_postings.items()
        }
        self._trigram_norms = {
            scheme_id: math.sqrt(sum(self._trigram_weights[item] ** 2 for item in trigrams))
            for scheme_id, trigrams in scheme_trigrams.items()
        }
        self._build_phrases()

    def _build_phrases(self) -> None:
        """Full names and bracketed short names, keyed by their words; None if shared."""

        full: dict[tuple[str, ...], set[str]] = defaultdict(set)
        short: dict[tuple[str, ...], set[str]] = defaultdict(set)
        for scheme_id, name in self._names.items():
            full[unicode_terms(name)].add(scheme_id)
            for inner in _BRACKETED_PATTERN.findall(name):
                words = unicode_terms(inner)
                # "SVANidhi" is a short name; "Gujarat" and "SHE" are not safe to read as one.
                if any(sum(map(str.isupper, word)) >= 2 for word in inner.split()) and (
                    len(words) > 1 or len(inner.strip()) >= 5
                ):
                    short[words].add(scheme_id)
        # A short name many schemes carry is a board or a state, not a name.
        unique_short = {words: ids for words, ids in short.items() if len(ids) == 1}
        self._phrases = {
            words: next(iter(ids)) if len(ids) == 1 else None
            for words, ids in {**unique_short, **full}.items()
            # Common topic words alone, such as "Education Loan", describe a need.
            if len(words) >= LONG_NAME_WORDS
            or any(
                0 < len(self._postings.get(term, ())) <= TRIGRAM_RARE_TERM_SCHEMES
                for term in query_terms(" ".join(words))
            )
        }
        self._longest_phrase = max(map(len, self._phrases), default=0)

    def phrase_match(self, query: str) -> SchemeNameMatch | None:
        """The scheme whose whole name the query contains, taking the longest name."""

        words = unicode_terms(query)
        for length in range(min(self._longest_phrase, len(words)), 0, -1):
            found = {
                self._phrases[phrase]
                for start in range(len(words) - length + 1)
                if (phrase := words[start : start + length]) in self._phrases
            }
            if found:
                scheme_id = found.pop()
                if found or scheme_id is None:
                    return None
                return SchemeNameMatch(scheme_id, self._names[scheme_id], 1.0)
        return None

    def distinctive_match(self, query: str) -> SchemeNameMatch | None:
        """A confident match resting on a word that few scheme names carry."""

        terms = set(query_terms(latin_name_query(query) or query, for_name=True)) - SECTION_TERMS - {"pm", "cm"}
        rare = {term for term in terms if 0 < len(self._postings.get(term, ())) <= DISTINCTIVE_TERM_SCHEMES}
        if not rare:
            return None
        for item in self.match(query, limit=1):
            if item.score >= CONFIDENT_NAME_SCORE and rare & self._terms[item.scheme_id]:
                return item
        return None

    def _weight(self, terms: Iterable[str]) -> float:
        return sum(self._weights.get(term, self._default_weight) for term in terms)

    def match(self, query: str, *, limit: int = 10) -> tuple[SchemeNameMatch, ...]:
        """Match the query as written, then its Latin spelling if that did not settle it."""

        matches = self._match(query)
        if not matches or matches[0].score < CONFIDENT_NAME_SCORE:
            latin_query = latin_name_query(query)
            if latin_query:
                matches = merged_name_matches(
                    matches, self._match(latin_query, romanized=True)
                )
        named = self.phrase_match(query)
        if named:
            matches = [named, *(item for item in matches if item.scheme_id != named.scheme_id)]
        return tuple(matches[:limit])

    def _match(self, query: str, *, romanized: bool = False) -> list[SchemeNameMatch]:
        """Exact words first; trigrams only rescue a query they did not settle."""

        matches = self._word_matches(query)
        if not matches or matches[0].score < CONFIDENT_NAME_SCORE:
            matches = merged_name_matches(
                matches, self._misspelled_matches(query, romanized=romanized)
            )
        return matches

    def _is_misspelling_of(
        self,
        terms: Iterable[str],
        scheme_id: str,
        word_floor: float = TRIGRAM_WORD_FLOOR,
        *,
        same_initial: bool = False,
    ) -> bool:
        """Every word resembles the name, and at least one is not spelled as it is there."""

        name_terms = self._terms[scheme_id] - SECTION_TERMS
        closest = [
            max(
                (
                    word_similarity(term, name_term)
                    for name_term in name_terms
                    if not same_initial or term[0] == name_term[0]
                ),
                default=0.0,
            )
            for term in terms
        ]
        return word_floor <= min(closest) < 1.0

    def _misspelled_matches(
        self,
        query: str,
        *,
        romanized: bool = False,
    ) -> list[SchemeNameMatch]:
        """Rank names by IDF-weighted trigram cosine, which survives spelling changes."""

        terms = set(query_terms(query, for_name=True)) - SECTION_TERMS - {"pm", "cm"}
        # A misspelling is missing from the names or looks like a rare one, as "krushak"
        # does. "old age pension" uses common words and must not become a named scheme.
        if not any(
            len(self._postings.get(term, ())) <= TRIGRAM_RARE_TERM_SCHEMES for term in terms
        ):
            return []
        # A lone short word ("sad") is inside too many names to say which one was meant.
        lone = len(terms) == 1
        if lone and len(next(iter(terms))) < TRIGRAM_LONE_WORD_LENGTH:
            return []
        word_floor = TRIGRAM_LONE_WORD_FLOOR if lone else TRIGRAM_WORD_FLOOR
        query_trigrams = {trigram for term in terms for trigram in word_trigrams(term)}
        query_norm = math.sqrt(
            sum(
                self._trigram_weights.get(trigram, self._default_weight) ** 2
                for trigram in query_trigrams
            )
        )
        overlaps: Counter[str] = Counter()
        for trigram in query_trigrams:
            for scheme_id in self._trigram_postings.get(trigram, ()):
                overlaps[scheme_id] += self._trigram_weights[trigram] ** 2

        matches: list[SchemeNameMatch] = []
        for scheme_id, overlap in overlaps.items():
            similarity = overlap / (query_norm * self._trigram_norms[scheme_id])
            if similarity >= TRIGRAM_MATCH_THRESHOLD and self._is_misspelling_of(
                # English typos keep the first letter; "night" is not "bright".
                terms, scheme_id, word_floor, same_initial=not romanized
            ):
                # A match past the threshold is as trustworthy as a confident word match.
                rescaled = (similarity - TRIGRAM_MATCH_THRESHOLD) / (1 - TRIGRAM_MATCH_THRESHOLD)
                score = CONFIDENT_NAME_SCORE + (1 - CONFIDENT_NAME_SCORE) * rescaled
                matches.append(
                    SchemeNameMatch(scheme_id, self._names[scheme_id], round(score, 6))
                )
        return matches

    def _word_matches(self, query: str) -> list[SchemeNameMatch]:
        terms = query_terms(query, for_name=True)
        core_terms = {
            *(term for term in terms if term not in SECTION_TERMS),
            *(item for term in terms for item in TERM_EXPANSIONS.get(term, ())),
        }
        core_terms -= {"pm", "cm"}
        if not core_terms:
            return []
        supporting_terms = core_terms.union(expansion_terms(terms))
        candidates: set[str] = set()
        for term in core_terms:
            candidates.update(self._postings.get(term, ()))

        core_weight = self._weight(core_terms)
        matches: list[SchemeNameMatch] = []
        for scheme_id in candidates:
            name_terms = self._terms[scheme_id]
            query_coverage = self._weight(core_terms & name_terms) / core_weight
            name_coverage = self._weight(supporting_terms & name_terms) / self._weight(name_terms)
            if query_coverage + name_coverage == 0:
                continue
            score = 2 * query_coverage * name_coverage / (query_coverage + name_coverage)
            if score >= MIN_NAME_SCORE:
                matches.append(
                    SchemeNameMatch(scheme_id, self._names[scheme_id], round(score, 6))
                )
        matches.sort(key=lambda item: (-item.score, item.scheme_id))
        return matches
