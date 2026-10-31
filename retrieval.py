from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Callable, Iterable, Mapping, Sequence

from scheme_ingestion import MetadataValue, SchemeChunk


DEFAULT_RESULT_LIMIT = 6
DEFAULT_CANDIDATE_LIMIT = 60
DEFAULT_MIN_CONFIDENCE = 0.42
BM25_K1 = 1.2
BM25_B = 0.75
# Reciprocal Rank Fusion constant from Cormack et al., SIGIR 2009.
RRF_K = 60
NAME_MATCH_WEIGHT = 3.0
# Unknown state favours schemes open everywhere; a known state favours its own schemes.
SCOPE_MATCH_BONUS = 0.5 / RRF_K
# A cross-encoder reads each pair on CPU at about 90 ms, so it sees only the strongest
# candidates. These are the least harmful dev settings; hybrid search ranks better without it.
RERANK_CANDIDATE_LIMIT = 5
RERANK_WEIGHT = 0.5
SCHEME_NAME_FIELD_WEIGHT = 3
SCHEME_TAG_FIELD_WEIGHT = 2
FILTERED_VECTOR_OVERSAMPLE = 5
MAX_EVIDENCE_PER_SCHEME = 2
MIN_NAME_SCORE = 0.5
CONFIDENT_NAME_SCORE = 0.72
# Whole-name similarity alone lets one shared word through, as in "Seed Capital" for
# "capital of France", so every query word must also resemble a word in the name.
TRIGRAM_MATCH_THRESHOLD = 0.36
TRIGRAM_WORD_FLOOR = 0.25
TRIGRAM_RARE_TERM_SCHEMES = 3
# all-MiniLM-L6-v2 cosine relevance: unrelated text sits near 0.3, matches above 0.6.
VECTOR_NOISE_FLOOR = 0.42
VECTOR_FULL_MATCH = 0.72
# multilingual-e5-small sits higher: unrelated top hits near 0.80, matches above 0.86.
E5_VECTOR_NOISE_FLOOR = 0.78
E5_VECTOR_FULL_MATCH = 0.86
_ENGLISH_STOPWORDS = frozenset(
    {
        "a",
        "about",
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
    # Scheme text mixes British and American spellings, so both meet in one form.
    "unorganised": "unorganized",
    "organised": "organized",
    "organisation": "organization",
    "recognised": "recognized",
    "authorised": "authorized",
    "subsidised": "subsidized",
    "hospitalisation": "hospitalization",
    "hospitalised": "hospitalized",
    "fertiliser": "fertilizer",
    "mechanisation": "mechanization",
    "mechanised": "mechanized",
    "modernisation": "modernization",
    "utilisation": "utilization",
    "nationalised": "nationalized",
    "specialised": "specialized",
    "immunisation": "immunization",
    "labor": "labour",
    "laborer": "labourer",
    "center": "centre",
    "instalment": "installment",
    "enrolment": "enrollment",
    "enrol": "enroll",
    "licence": "license",
    "defense": "defence",
    "counselling": "counseling",
    "honor": "honour",
    # Trigrams cannot see this romanisation, since the two spellings share almost none.
    "beema": "bima",
    # Ages are written in digits in scheme text and often spoken as words.
    "eighteen": "18",
    "forty": "40",
    "fifty": "50",
    "sixty": "60",
    "seventy": "70",
    "eighty": "80",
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
    # Scheme vocabulary that the English dataset spells in Latin script.
    "पीएम": "pm",
    "পিএম": "pm",
    "பிஎம்": "pm",
    "పీఎం": "pm",
    "પીએમ": "pm",
    "പിഎം": "pm",
    "ਪੀਐਮ": "pm",
    "ପିଏମ": "pm",
    "কিষাণ": "kisan",
    "கிசான்": "kisan",
    "కిసాన్": "kisan",
    "કિસાન": "kisan",
    "കിസാൻ": "kisan",
    "କିଷାନ": "kisan",
    "স্কলারশিপ": "scholarship",
    "জলপানী": "scholarship",
    "ஸ்காலர்ஷிப்": "scholarship",
    "స్కాలర్‌షిప్": "scholarship",
    "സ്കോളർഷിപ്പ": "scholarship",
    "ਸਕਾਲਰਸ਼ਿਪ": "scholarship",
    "ଛାତ୍ରବୃତ୍ତି": "scholarship",
    "पात्र": "eligibility",
    "যোগ্য": "eligibility",
    "தகுதியான": "eligibility",
    "అర్హ": "eligibility",
    "അർഹത": "eligibility",
    "ਯੋਗ": "eligibility",
    "ଯୋଗ୍ୟ": "eligibility",
    "लाभ": "benefit",
    "फायदे": "benefit",
    "সুবিধা": "benefit",
    "நன்மை": "benefit",
    "ప్రయోజన": "benefit",
    "ફાયદા": "benefit",
    "ഗുണ": "benefit",
    "ਲਾਭ": "benefit",
    "ଲାଭ": "benefit",
    "ভাতা": "pension",
    "ଭତ୍ତା": "pension",
    "পেঞ্চন": "pension",
    "নথিপত্র": "document",
    "ନଥିପତ୍ର": "document",
    "କାଗଜପତ୍ର": "document",
    "दस्तावेज़": "document",
}

_INVISIBLE_JOINERS = dict.fromkeys((0x200C, 0x200D))


def _normalized_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).translate(_INVISIBLE_JOINERS).casefold().strip()


_NORMALIZED_DOMAIN_TERM_ALIASES = {
    _normalized_text(term): canonical
    for term, canonical in _DOMAIN_TERM_ALIASES.items()
}
_INFLECTED_ALIAS_PREFIXES: dict[str, tuple[tuple[str, str], ...]] = {}
for _alias, _canonical in sorted(
    _NORMALIZED_DOMAIN_TERM_ALIASES.items(),
    key=lambda item: -len(item[0]),
):
    if not _alias.isascii() and len(_alias) >= 3:
        _INFLECTED_ALIAS_PREFIXES[_alias[0]] = (
            *_INFLECTED_ALIAS_PREFIXES.get(_alias[0], ()),
            (_alias, _canonical),
        )

# Spoken shorthand that does not appear in official scheme names.
_TERM_EXPANSIONS: Mapping[str, tuple[str, ...]] = {
    "pm": ("pradhan", "mantri"),
    "cm": ("chief", "minister", "mukhyamantri"),
    "farmer": ("kisan",),
    "pmkisan": ("pradhan", "mantri", "kisan", "samman", "nidhi"),
    "pmay": ("pradhan", "mantri", "awas", "yojana"),
    "pmjay": ("pradhan", "mantri", "jan", "arogya", "yojana", "ayushman", "bharat"),
    "kcc": ("kisan", "credit", "card"),
}
_COMMON_SCHEME_NAMES: tuple[tuple[frozenset[str], frozenset[str]], ...] = (
    (frozenset({"pm", "kisan"}), frozenset({"samman", "nidhi"})),
    (frozenset({"ayushman", "bharat"}), frozenset({"pradhan", "mantri", "jan", "arogya", "yojana"})),
    (frozenset({"mudra"}), frozenset({"pradhan", "mantri", "yojana"})),
)
# These words pick a section of a scheme and never identify the scheme itself.
_SECTION_TERMS = frozenset(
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
_CHUNK_HEADER_PATTERN = re.compile(r"\A(?:[^\n]*\n){4}")
# Indian-language writers often space out the letters of "PM".
_SPACED_PM_PATTERN = re.compile(
    "पी\\s+एम|পি\\s+এম|பி\\s+எம்|పీ\\s+ఎం|પી\\s+એમ|പി\\s+എം|ਪੀ\\s+ਐਮ|ପି\\s+ଏମ"
)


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


def _english_stem(term: str) -> str:
    """Harman S-stemmer: merge plurals without the errors of aggressive stemming."""

    if len(term) <= 3 or not term.isalpha() or term.endswith(("ss", "us", "is")):
        return term
    if term.endswith("ies") and not term.endswith(("eies", "aies")):
        return f"{term[:-3]}y"
    if term.endswith(("sses", "shes", "ches", "xes", "zes")):
        return term[:-2]
    if term.endswith("es") and not term.endswith(("aes", "ees", "oes")):
        return term[:-1]
    if term.endswith("s"):
        return term[:-1]
    return term


@lru_cache(maxsize=200_000)
def _canonical_term(raw_term: str) -> str:
    aliased = _NORMALIZED_DOMAIN_TERM_ALIASES.get(raw_term)
    if aliased is not None:
        return aliased
    if raw_term.isascii():
        stemmed = _english_stem(raw_term)
        return _NORMALIZED_DOMAIN_TERM_ALIASES.get(stemmed, stemmed)
    # Indian languages inflect with suffixes, so a known stem can start a longer word.
    for alias, canonical in _INFLECTED_ALIAS_PREFIXES.get(raw_term[0], ()):
        if raw_term.startswith(alias):
            return canonical
    return raw_term


def index_terms(value: str) -> tuple[str, ...]:
    """Tokens with repeats preserved, which BM25 needs for term frequency."""

    if not value.isascii():
        value = _SPACED_PM_PATTERN.sub(" pm ", value)
    terms = (_canonical_term(raw_term) for raw_term in _unicode_terms(value))
    return tuple(
        term for term in terms if len(term) >= 2 and term not in _ENGLISH_STOPWORDS
    )


def query_terms(value: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(index_terms(value)))


def _expansion_terms(terms: Iterable[str]) -> tuple[str, ...]:
    term_set = set(terms)
    expansions: list[str] = []
    for term in term_set:
        expansions.extend(_TERM_EXPANSIONS.get(term, ()))
    for short_name, full_name in _COMMON_SCHEME_NAMES:
        if short_name <= term_set:
            expansions.extend(sorted(full_name))
    return tuple(dict.fromkeys(item for item in expansions if item not in term_set))


@lru_cache(maxsize=200_000)
def _word_trigrams(term: str) -> frozenset[str]:
    """Padded so the start and end of a word count, as in PostgreSQL pg_trgm."""

    padded = f" {term} "
    return frozenset(padded[index : index + 3] for index in range(len(padded) - 2))


def _word_similarity(first: str, second: str) -> float:
    first_trigrams = _word_trigrams(first)
    second_trigrams = _word_trigrams(second)
    return len(first_trigrams & second_trigrams) / len(first_trigrams | second_trigrams)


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

    @property
    def narrows_results(self) -> bool:
        return bool(self.states or self.categories or self.topic_terms)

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
            topic_text = " ".join(
                (
                    str(metadata.get("name", "")),
                    *available_categories,
                    *_metadata_values(metadata.get("tags")),
                )
            )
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
    confidence: float = 0.0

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


def _chunk_body(page_content: str) -> str:
    return _CHUNK_HEADER_PATTERN.sub("", page_content, count=1)


def _lexical_document(chunk: SchemeChunk) -> str:
    """Weight the fields a citizen is most likely to name, as in BM25F."""

    name = str(chunk.metadata.get("name", ""))
    tags = " ".join(_metadata_values(chunk.metadata.get("tags")))
    categories = " ".join(_metadata_values(chunk.metadata.get("categories")))
    return " ".join(
        (
            *[name] * SCHEME_NAME_FIELD_WEIGHT,
            *[tags] * SCHEME_TAG_FIELD_WEIGHT,
            categories,
            _chunk_body(chunk.page_content),
        )
    )


class LexicalIndex:
    """Small in-process BM25 index over the canonical section chunks."""

    def __init__(self, chunks: Sequence[SchemeChunk]) -> None:
        if not chunks:
            raise ValueError("lexical index requires at least one chunk")
        self._chunks = tuple(chunks)
        self._document_lengths: list[int] = []
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for document_index, chunk in enumerate(self._chunks):
            frequencies = Counter(index_terms(_lexical_document(chunk)))
            document_length = sum(frequencies.values())
            self._document_lengths.append(max(document_length, 1))
            for term, frequency in frequencies.items():
                postings[term].append((document_index, frequency))

        self._postings = dict(postings)
        self._average_document_length = sum(self._document_lengths) / len(
            self._document_lengths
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
                length_ratio = (
                    self._document_lengths[document_index]
                    / self._average_document_length
                )
                denominator = frequency + BM25_K1 * (1 - BM25_B + BM25_B * length_ratio)
                scores[document_index] += inverse_document_frequency * (
                    frequency * (BM25_K1 + 1) / denominator
                )

        ordered = sorted(
            scores.items(),
            key=lambda item: (-item[1], self._chunks[item[0]].document_id),
        )[:limit]
        return tuple(
            LexicalMatch(chunk=self._chunks[index], score=score)
            for index, score in ordered
        )


@dataclass(frozen=True)
class SchemeNameMatch:
    scheme_id: str
    scheme_name: str
    score: float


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
                for term in terms - _SECTION_TERMS
                for trigram in _word_trigrams(term)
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

    def _weight(self, terms: Iterable[str]) -> float:
        return sum(self._weights.get(term, self._default_weight) for term in terms)

    def match(self, query: str, *, limit: int = 10) -> tuple[SchemeNameMatch, ...]:
        """Exact words first; trigrams only rescue a query they did not settle."""

        matches = self._word_matches(query)
        if not matches or matches[0].score < CONFIDENT_NAME_SCORE:
            best = {item.scheme_id: item for item in matches}
            for item in self._misspelled_matches(query):
                if item.scheme_id not in best or item.score > best[item.scheme_id].score:
                    best[item.scheme_id] = item
            matches = sorted(best.values(), key=lambda item: (-item.score, item.scheme_id))
        return tuple(matches[:limit])

    def _is_misspelling_of(self, terms: Iterable[str], scheme_id: str) -> bool:
        """Every word resembles the name, and at least one is not spelled as it is there."""

        name_terms = self._terms[scheme_id] - _SECTION_TERMS
        closest = [
            max((_word_similarity(term, name_term) for name_term in name_terms), default=0.0)
            for term in terms
        ]
        return TRIGRAM_WORD_FLOOR <= min(closest) < 1.0

    def _misspelled_matches(self, query: str) -> list[SchemeNameMatch]:
        """Rank names by IDF-weighted trigram cosine, which survives spelling changes."""

        terms = set(query_terms(query)) - _SECTION_TERMS - {"pm", "cm"}
        # A misspelling is missing from the names or looks like a rare one, as "krushak"
        # does. "old age pension" uses common words and must not become a named scheme.
        if not any(
            len(self._postings.get(term, ())) <= TRIGRAM_RARE_TERM_SCHEMES for term in terms
        ):
            return []
        query_trigrams = {trigram for term in terms for trigram in _word_trigrams(term)}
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
            if similarity >= TRIGRAM_MATCH_THRESHOLD and self._is_misspelling_of(terms, scheme_id):
                # A match past the threshold is as trustworthy as a confident word match.
                rescaled = (similarity - TRIGRAM_MATCH_THRESHOLD) / (1 - TRIGRAM_MATCH_THRESHOLD)
                score = CONFIDENT_NAME_SCORE + (1 - CONFIDENT_NAME_SCORE) * rescaled
                matches.append(
                    SchemeNameMatch(scheme_id, self._names[scheme_id], round(score, 6))
                )
        return matches

    def _word_matches(self, query: str) -> list[SchemeNameMatch]:
        terms = query_terms(query)
        core_terms = {
            *(term for term in terms if term not in _SECTION_TERMS),
            *(item for term in terms for item in _TERM_EXPANSIONS.get(term, ())),
        }
        core_terms -= {"pm", "cm"}
        if not core_terms:
            return []
        supporting_terms = core_terms.union(_expansion_terms(terms))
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


def _english_query(query: str, terms: Sequence[str]) -> str:
    """English-only models read non-Latin text through its aliases."""

    return query if query.isascii() else " ".join(terms)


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

    @property
    def fused_score(self) -> float:
        score = sum(
            1 / (RRF_K + rank)
            for rank in (self.lexical_rank, self.vector_rank)
            if rank is not None
        )
        if self.rerank_rank is not None:
            score += RERANK_WEIGHT / (RRF_K + self.rerank_rank)
        return score

    @property
    def profile_score(self) -> float:
        """Strength of the scheme as a whole, which never reorders its passages."""

        return 1 / (RRF_K + self.profile_rank) if self.profile_rank is not None else 0.0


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
        applicable_states=_metadata_values(metadata.get("states")),
        categories=_metadata_values(metadata.get("categories")),
        lexical_score=round(lexical_score, 6),
        vector_score=round(vector_score, 6),
        reranker_score=round(reranker_score, 6),
        required_documents=_metadata_values(metadata.get("required_documents")),
        confidence=round(confidence, 6),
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

    def _coverage(self, terms: Sequence[str], candidate: _Candidate) -> float:
        """Share of the query's information content that this chunk contains."""

        weights = {
            term: self._lexical_index.inverse_document_frequency(term) for term in terms
        }
        total_weight = sum(weights.values())
        if total_weight <= 0:
            return 0.0
        chunk_terms = set(
            index_terms(
                " ".join(
                    (
                        str(candidate.metadata.get("name", "")),
                        " ".join(_metadata_values(candidate.metadata.get("tags"))),
                        " ".join(_metadata_values(candidate.metadata.get("categories"))),
                        _chunk_body(candidate.page_content),
                    )
                )
            )
        )
        return sum(weight for term, weight in weights.items() if term in chunk_terms) / total_weight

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

        searched_terms = (*terms, *_expansion_terms(terms))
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

        vector_matches, vector_degraded = self._vector_candidates(
            normalized_query,
            terms,
            selected_filters,
        )
        vector_rank = 0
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
            candidate.vector_rank = vector_rank

        requested_section = self._requested_section(set(terms))
        name_scores: dict[str, float] = {}
        name_boosts: dict[str, float] = {}
        for rank, match in enumerate(self._name_index.match(normalized_query), start=1):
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
        )
        return replace(response, reranker_degraded=reranker_degraded)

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
    ) -> SearchResponse:
        vector_active = self._vector_search is not None and not vector_degraded
        by_scheme: dict[str, list[RetrievalEvidence]] = defaultdict(list)
        scheme_scores: Counter[str] = Counter()
        for candidate in candidates:
            scheme_id = str(candidate.metadata.get("scheme_id", ""))
            scheme_scores[scheme_id] += candidate.profile_score
            coverage = self._coverage(terms, candidate)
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
                _normalized_text(state) for state in evidence[0].applicable_states
            }
            if nationwide != state_known:
                scheme_scores[scheme_id] += SCOPE_MATCH_BONUS

        ranked_schemes = sorted(
            by_scheme,
            key=lambda scheme_id: (-scheme_scores[scheme_id], scheme_id),
        )
        best_confidence = max(
            item.confidence for evidence in by_scheme.values() for item in evidence
        )
        if best_confidence < self._min_confidence:
            return SearchResponse(
                query=query,
                normalized_terms=terms,
                evidence=(),
                rejected=True,
                rejection_reason="low_confidence",
                vector_degraded=vector_degraded,
            )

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

        return SearchResponse(
            query=query,
            normalized_terms=terms,
            evidence=tuple(selected[:limit]),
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
