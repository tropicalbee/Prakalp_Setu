from __future__ import annotations

import json
import math
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

from scheme_ingestion import MetadataValue, SchemeChunk


DEFAULT_RESULT_LIMIT = 6
DEFAULT_CANDIDATE_LIMIT = 40
DEFAULT_MIN_CONFIDENCE = 0.20
_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "am",
        "an",
        "and",
        "are",
        "can",
        "do",
        "for",
        "help",
        "i",
        "in",
        "is",
        "me",
        "my",
        "of",
        "on",
        "please",
        "scheme",
        "schemes",
        "the",
        "to",
        "what",
        "which",
        "with",
    }
)

# The canonical dataset is currently English. These deterministic domain aliases
# keep common discovery queries useful across every locale exposed by the client.
_DOMAIN_TERM_ALIASES = {
    # English morphology and common alternatives.
    "scholarships": "scholarship",
    "students": "student",
    "farmers": "farmer",
    "pensions": "pension",
    "women": "woman",
    "jobs": "employment",
    "job": "employment",
    "documents": "document",
    "disabilities": "disability",
    "disabled": "disability",
    "work": "employment",
    "healthcare": "health",
    "studies": "education",
    "studying": "education",
    "पढ़ाई": "education",
    "शिक्षण": "education",
    "खेती": "agriculture",
    # Hindi and Marathi.
    "छात्रवृत्ति": "scholarship",
    "शिष्यवृत्ती": "scholarship",
    "किसान": "farmer",
    "शेतकरी": "farmer",
    "पेंशन": "pension",
    "पेन्शन": "pension",
    "स्वास्थ्य": "health",
    "आरोग्य": "health",
    "महिला": "woman",
    "आवास": "housing",
    "घरकुल": "housing",
    "रोजगार": "employment",
    "नोकरी": "employment",
    "ऋण": "loan",
    "कर्ज": "loan",
    "दस्तावेज": "document",
    "कागदपत्रे": "document",
    "पात्रता": "eligibility",
    "दिव्यांग": "disability",
    # Bengali and Assamese.
    "বৃত্তি": "scholarship",
    "জলপানি": "scholarship",
    "কৃষক": "farmer",
    "পেনশন": "pension",
    "স্বাস্থ্য": "health",
    "মহিলা": "woman",
    "আবাসন": "housing",
    "কৰ্মসংস্থান": "employment",
    "কর্মসংস্থান": "employment",
    "ঋণ": "loan",
    "নথি": "document",
    "যোগ্যতা": "eligibility",
    "প্রতিবন্ধী": "disability",
    "পড়াশোনা": "education",
    "ছাত্র": "student",
    "ছাত্রী": "student",
    "শিক্ষার্থী": "student",
    "চাকরি": "employment",
    "চিকিৎসা": "health",
    "কৃষিকাজ": "agriculture",
    "বাসস্থান": "housing",
    "ব্যবসা": "business",
    "porashona": "education",
    "porasuna": "education",
    "chhatro": "student",
    "chatro": "student",
    "chhatri": "student",
    "chakri": "employment",
    "chikitsa": "health",
    "byabsha": "business",
    "পঢ়া": "education",
    "শুনা": "education",
    "চাকৰি": "employment",
    "কৃষি": "agriculture",
    # Tamil.
    "உதவித்தொகை": "scholarship",
    "விவசாயி": "farmer",
    "ஓய்வூதியம்": "pension",
    "சுகாதாரம்": "health",
    "பெண்கள்": "woman",
    "வீடு": "housing",
    "வேலைவாய்ப்பு": "employment",
    "கடன்": "loan",
    "ஆவணங்கள்": "document",
    "தகுதி": "eligibility",
    "மாற்றுத்திறனாளி": "disability",
    "கல்வி": "education",
    "வேலை": "employment",
    "மருத்துவம்": "health",
    "விவசாயம்": "agriculture",
    # Telugu.
    "ఉపకారవేతనం": "scholarship",
    "రైతు": "farmer",
    "పింఛను": "pension",
    "ఆరోగ్యం": "health",
    "మహిళలు": "woman",
    "గృహం": "housing",
    "ఉపాధి": "employment",
    "రుణం": "loan",
    "పత్రాలు": "document",
    "అర్హత": "eligibility",
    "వికలాంగులు": "disability",
    "విద్య": "education",
    "ఉద్యోగం": "employment",
    "వైద్యం": "health",
    "వ్యవసాయం": "agriculture",
    # Gujarati.
    "શિષ્યવૃત્તિ": "scholarship",
    "ખેડૂત": "farmer",
    "પેન્શન": "pension",
    "આરોગ્ય": "health",
    "મહિલા": "woman",
    "આવાસ": "housing",
    "રોજગાર": "employment",
    "લોન": "loan",
    "દસ્તાવેજો": "document",
    "પાત્રતા": "eligibility",
    "દિવ્યાંગ": "disability",
    "શિક્ષણ": "education",
    "નોકરી": "employment",
    "ખેતી": "agriculture",
    "રહેઠાણ": "housing",
    # Malayalam.
    "സ്കോളർഷിപ്പ്": "scholarship",
    "കർഷകൻ": "farmer",
    "പെൻഷൻ": "pension",
    "ആരോഗ്യം": "health",
    "സ്ത്രീകൾ": "woman",
    "ഭവനം": "housing",
    "തൊഴിൽ": "employment",
    "വായ്പ": "loan",
    "രേഖകൾ": "document",
    "യോഗ്യത": "eligibility",
    "ഭിന്നശേഷി": "disability",
    "വിദ്യാഭ്യാസം": "education",
    "ജോലി": "employment",
    "ചികിത്സ": "health",
    "കൃഷി": "agriculture",
    "വീട്": "housing",
    # Punjabi.
    "ਵਜ਼ੀਫ਼ਾ": "scholarship",
    "ਕਿਸਾਨ": "farmer",
    "ਪੈਨਸ਼ਨ": "pension",
    "ਸਿਹਤ": "health",
    "ਮਹਿਲਾ": "woman",
    "ਰਿਹਾਇਸ਼": "housing",
    "ਰੁਜ਼ਗਾਰ": "employment",
    "ਕਰਜ਼ਾ": "loan",
    "ਦਸਤਾਵੇਜ਼": "document",
    "ਯੋਗਤਾ": "eligibility",
    "ਅਪਾਹਜ": "disability",
    "ਪੜ੍ਹਾਈ": "education",
    "ਨੌਕਰੀ": "employment",
    "ਖੇਤੀ": "agriculture",
    "ਘਰ": "housing",
    # Odia.
    "ବୃତ୍ତି": "scholarship",
    "କୃଷକ": "farmer",
    "ପେନସନ": "pension",
    "ସ୍ୱାସ୍ଥ୍ୟ": "health",
    "ମହିଳା": "woman",
    "ଆବାସ": "housing",
    "ରୋଜଗାର": "employment",
    "ଋଣ": "loan",
    "ଦଲିଲ": "document",
    "ଯୋଗ୍ୟତା": "eligibility",
    "ଭିନ୍ନକ୍ଷମ": "disability",
    "ଶିକ୍ଷା": "education",
    "ଚାକିରି": "employment",
    "ଚିକିତ୍ସା": "health",
    "କୃଷି": "agriculture",
    "ଘର": "housing",
}


def _normalized_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).casefold().strip()


_NORMALIZED_DOMAIN_TERM_ALIASES = {
    _normalized_text(term): canonical
    for term, canonical in _DOMAIN_TERM_ALIASES.items()
}


def _unicode_terms(value: str) -> tuple[str, ...]:
    terms: list[str] = []
    current: list[str] = []
    for character in _normalized_text(value):
        if unicodedata.category(character)[0] in {"L", "M", "N"}:
            current.append(character)
        elif current:
            terms.append("".join(current))
            current = []
    if current:
        terms.append("".join(current))
    return tuple(terms)


def query_terms(value: str) -> tuple[str, ...]:
    terms: list[str] = []
    seen: set[str] = set()
    for raw_term in _unicode_terms(value):
        term = _NORMALIZED_DOMAIN_TERM_ALIASES.get(raw_term, raw_term)
        if len(term) < 2 or term in _ENGLISH_STOPWORDS or term in seen:
            continue
        seen.add(term)
        terms.append(term)
    return tuple(terms)


def _metadata_values(value: MetadataValue | None) -> tuple[str, ...]:
    if not isinstance(value, str) or not value:
        return ()
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = None
    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
        return tuple(parsed)
    return (value,)


@dataclass(frozen=True)
class SearchFilters:
    states: tuple[str, ...] = ()
    categories: tuple[str, ...] = ()
    include_inactive: bool = False
    topic_terms: tuple[str, ...] = ()

    def matches(self, metadata: Mapping[str, MetadataValue]) -> bool:
        publication_status = str(metadata.get("publication_status", "unknown"))
        if not self.include_inactive and publication_status.casefold() == "inactive":
            return False

        available_states = {
            _normalized_text(value)
            for value in _metadata_values(metadata.get("states"))
        }
        requested_states = {
            _normalized_text(value) for value in self.states if value.strip()
        }
        if requested_states and "all" not in available_states:
            if not requested_states.intersection(available_states):
                return False

        available_categories = {
            _normalized_text(value)
            for value in _metadata_values(metadata.get("categories"))
        }
        requested_categories = {
            _normalized_text(value) for value in self.categories if value.strip()
        }
        if requested_categories and not requested_categories.intersection(
            available_categories
        ):
            return False
        if self.topic_terms:
            topic_text = " ".join((str(metadata.get("name", "")), *available_categories))
            if not set(self.topic_terms).intersection(query_terms(topic_text)):
                return False
        return True


@dataclass(frozen=True)
class VectorCandidate:
    page_content: str
    metadata: Mapping[str, MetadataValue]
    relevance_score: float


@dataclass(frozen=True)
class LexicalMatch:
    chunk: SchemeChunk
    score: float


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

    def to_dict(self) -> dict[str, object]:
        return {
            "scheme_id": self.scheme_id,
            "scheme_name": self.scheme_name,
            "section": self.section,
            "supporting_text": self.supporting_text,
            "source_url": self.source_url or None,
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

    def to_tool_payload(self) -> dict[str, object]:
        return {
            "query": self.query,
            "normalized_terms": list(self.normalized_terms),
            "rejected": self.rejected,
            "rejection_reason": self.rejection_reason,
            "vector_degraded": self.vector_degraded,
            "evidence": [item.to_dict() for item in self.evidence],
        }


class LexicalIndex:
    """Small in-process BM25 index over the canonical section chunks."""

    def __init__(self, chunks: Sequence[SchemeChunk]) -> None:
        if not chunks:
            raise ValueError("lexical index requires at least one chunk")
        self._chunks = tuple(chunks)
        self._document_lengths: list[int] = []
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for document_index, chunk in enumerate(self._chunks):
            frequencies = Counter(query_terms(chunk.page_content))
            document_length = sum(frequencies.values())
            self._document_lengths.append(max(document_length, 1))
            for term, frequency in frequencies.items():
                postings[term].append((document_index, frequency))

        self._postings = dict(postings)
        self._average_document_length = sum(self._document_lengths) / len(
            self._document_lengths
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
        document_count = len(self._chunks)
        for term in dict.fromkeys(terms):
            matches = self._postings.get(term, ())
            if not matches:
                continue
            document_frequency = len(matches)
            inverse_document_frequency = math.log(
                1 + (document_count - document_frequency + 0.5)
                / (document_frequency + 0.5)
            )
            for document_index, frequency in matches:
                chunk = self._chunks[document_index]
                if not filters.matches(chunk.metadata):
                    continue
                length_ratio = (
                    self._document_lengths[document_index]
                    / self._average_document_length
                )
                denominator = frequency + 1.2 * (0.25 + 0.75 * length_ratio)
                scores[document_index] += inverse_document_frequency * (
                    frequency * 2.2 / denominator
                )

        ordered = sorted(
            scores.items(),
            key=lambda item: (-item[1], self._chunks[item[0]].document_id),
        )[:limit]
        return tuple(
            LexicalMatch(chunk=self._chunks[index], score=score)
            for index, score in ordered
        )


VectorSearch = Callable[[str, int], Sequence[VectorCandidate]]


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


def _bounded_score(value: float) -> float:
    if not math.isfinite(value):
        return 0.0
    return min(1.0, max(0.0, value))


class SchemeSearchService:
    def __init__(
        self,
        chunks: Sequence[SchemeChunk],
        *,
        vector_search: VectorSearch | None = None,
        min_confidence: float = DEFAULT_MIN_CONFIDENCE,
        candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    ) -> None:
        if not 0 < min_confidence <= 1:
            raise ValueError("min_confidence must be greater than zero and at most one")
        if candidate_limit < 1:
            raise ValueError("candidate_limit must be positive")
        self._lexical_index = LexicalIndex(chunks)
        self._vector_search = vector_search
        self._min_confidence = min_confidence
        self._candidate_limit = candidate_limit

    def search(
        self,
        query: str,
        *,
        filters: SearchFilters | None = None,
        limit: int = DEFAULT_RESULT_LIMIT,
    ) -> SearchResponse:
        normalized_query = query.strip()
        terms = query_terms(normalized_query)
        selected_filters = filters or SearchFilters()
        if not normalized_query or not terms or limit < 1:
            return SearchResponse(
                query=normalized_query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="query_has_no_searchable_terms",
                vector_degraded=False,
            )

        lexical_matches = self._lexical_index.search(
            terms,
            filters=selected_filters,
            limit=self._candidate_limit,
        )
        candidates: dict[
            tuple[str, str, int, str],
            dict[str, object],
        ] = {}
        for match in lexical_matches:
            key = _candidate_key(match.chunk.page_content, match.chunk.metadata)
            candidates[key] = {
                "page_content": match.chunk.page_content,
                "metadata": match.chunk.metadata,
                "lexical_raw": match.score,
                "vector": 0.0,
            }

        vector_degraded = False
        if self._vector_search is not None:
            try:
                vector_matches = self._vector_search(
                    " ".join(terms),
                    self._candidate_limit,
                )
            except Exception:
                vector_matches = ()
                vector_degraded = True
            for match in vector_matches:
                if (
                    not match.page_content.strip()
                    or not str(match.metadata.get("scheme_id", "")).strip()
                    or not str(match.metadata.get("name", "")).strip()
                    or not str(match.metadata.get("section", "")).strip()
                ):
                    vector_degraded = True
                    continue
                if not selected_filters.matches(match.metadata):
                    continue
                key = _candidate_key(match.page_content, match.metadata)
                candidate = candidates.setdefault(
                    key,
                    {
                        "page_content": match.page_content,
                        "metadata": match.metadata,
                        "lexical_raw": 0.0,
                        "vector": 0.0,
                    },
                )
                candidate["vector"] = max(
                    float(candidate["vector"]),
                    _bounded_score(match.relevance_score),
                )

        ranked: list[RetrievalEvidence] = []
        query_term_set = set(terms)
        requested_section = self._requested_section(query_term_set)
        normalized_query_for_name = " ".join(terms)
        for candidate in candidates.values():
            page_content = str(candidate["page_content"])
            metadata = candidate["metadata"]
            if not isinstance(metadata, Mapping):
                continue
            lexical_raw = float(candidate["lexical_raw"])
            lexical_score = 1 - math.exp(-lexical_raw / 3.0)
            vector_score = _bounded_score(float(candidate["vector"]))
            candidate_terms = set(query_terms(page_content))
            overlap_score = len(query_term_set.intersection(candidate_terms)) / len(
                query_term_set
            )
            section = str(metadata.get("section", "unknown"))
            section_bonus = 0.08 if section == requested_section else 0.0
            scheme_name = str(metadata.get("name", ""))
            normalized_name = " ".join(query_terms(scheme_name))
            name_bonus = (
                0.12
                if normalized_query_for_name
                and normalized_query_for_name in normalized_name
                else 0.0
            )
            reranker_score = _bounded_score(
                0.45 * vector_score
                + 0.35 * lexical_score
                + 0.15 * overlap_score
                + section_bonus
                + name_bonus
            )
            ranked.append(
                RetrievalEvidence(
                    scheme_id=str(metadata.get("scheme_id", "")),
                    scheme_name=scheme_name,
                    section=section,
                    supporting_text=page_content,
                    source_url=str(metadata.get("source_url", "")),
                    last_verified_at=str(metadata.get("last_verified_at", "")),
                    publication_status=str(
                        metadata.get("publication_status", "unknown")
                    ),
                    source_status=str(metadata.get("source_status", "unverified")),
                    applicable_states=_metadata_values(metadata.get("states")),
                    categories=_metadata_values(metadata.get("categories")),
                    lexical_score=round(lexical_score, 6),
                    vector_score=round(vector_score, 6),
                    reranker_score=round(reranker_score, 6),
                    required_documents=_metadata_values(
                        metadata.get("required_documents")
                    ),
                )
            )

        ranked.sort(
            key=lambda item: (
                -item.reranker_score,
                item.scheme_id,
                item.section,
                item.supporting_text,
            )
        )
        if not ranked:
            return SearchResponse(
                query=normalized_query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="no_candidates",
                vector_degraded=vector_degraded,
            )
        if ranked[0].reranker_score < self._min_confidence:
            return SearchResponse(
                query=normalized_query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="low_confidence",
                vector_degraded=vector_degraded,
            )

        selected: list[RetrievalEvidence] = []
        scheme_counts: Counter[str] = Counter()
        result_floor = self._min_confidence * 0.6
        for item in ranked:
            if item.reranker_score < result_floor:
                continue
            if scheme_counts[item.scheme_id] >= 2:
                continue
            selected.append(item)
            scheme_counts[item.scheme_id] += 1
            if len(selected) >= limit:
                break

        return SearchResponse(
            query=normalized_query,
            normalized_terms=terms,
            evidence=tuple(selected),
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
        if terms.intersection({"benefit", "benefits", "amount"}):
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
