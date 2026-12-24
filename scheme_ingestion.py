"""Pure validation and document preparation for the scheme search index."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Literal, Mapping, Sequence

from pydantic import (
    AnyHttpUrl,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)


INDEX_SCHEMA_VERSION = "2"
SUPPORTED_INDEX_SCHEMA_VERSIONS = frozenset({"1", INDEX_SCHEMA_VERSION})
CANONICAL_SERIALIZATION = "json-utf8-lf-v1"
SCHEME_RECORD_SCHEMA_VERSION = "1"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
# E5 models are trained with a task prefix, and they read the supported Indian languages.
_E5_MODEL_MARKER = "e5"


def embedding_is_multilingual(model_name: str) -> bool:
    return _E5_MODEL_MARKER in model_name.casefold()


def embedding_options(model_name: str) -> dict[str, Any]:
    """Keyword arguments for HuggingFaceEmbeddings, shared by index builds and queries."""

    options: dict[str, Any] = {
        "model_name": model_name,
        "model_kwargs": {"local_files_only": True},
    }
    if embedding_is_multilingual(model_name):
        options["encode_kwargs"] = {"prompt": "passage: ", "normalize_embeddings": True}
        options["query_encode_kwargs"] = {"prompt": "query: ", "normalize_embeddings": True}
    return options
DEFAULT_COLLECTION_NAME = "langchain"
DEFAULT_DISTANCE_METRIC = "cosine"
DEFAULT_CHUNK_SIZE = 1_000
DEFAULT_CHUNK_OVERLAP = 120
INDEX_MANIFEST_FILENAME = "index_manifest.json"
CHROMA_DATABASE_FILENAME = "chroma.sqlite3"
CANONICAL_DATASET_FILENAME = "canonical_schemes.json"

MetadataValue = str | int | float | bool


class DatasetValidationError(ValueError):
    """Raised when source records cannot safely be indexed."""

    def __init__(self, issues: Sequence[str]) -> None:
        self.issues = tuple(issues)
        super().__init__("Scheme dataset validation failed:\n- " + "\n- ".join(self.issues))


class _PlainTextParser(HTMLParser):
    """Extract readable text while preserving useful block boundaries."""

    _BLOCK_TAGS = {
        "br",
        "div",
        "li",
        "ol",
        "p",
        "section",
        "table",
        "td",
        "th",
        "tr",
        "ul",
    }
    _INLINE_TAGS = {
        "a",
        "b",
        "code",
        "em",
        "i",
        "small",
        "span",
        "strong",
        "sub",
        "sup",
        "u",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        normalized_tag = tag.casefold()
        if normalized_tag in self._BLOCK_TAGS:
            self.parts.append("\n")
        elif normalized_tag not in self._INLINE_TAGS:
            self.parts.append(self.get_starttag_text() or f"<{tag}>")

    def handle_endtag(self, tag: str) -> None:
        normalized_tag = tag.casefold()
        if normalized_tag in self._BLOCK_TAGS:
            self.parts.append("\n")
        elif normalized_tag not in self._INLINE_TAGS:
            self.parts.append(f"</{tag}>")

    def handle_startendtag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        del attrs
        normalized_tag = tag.casefold()
        if normalized_tag in self._BLOCK_TAGS:
            self.parts.append("\n")
        elif normalized_tag not in self._INLINE_TAGS:
            self.parts.append(self.get_starttag_text() or f"<{tag} />")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)

    def text(self) -> str:
        return "".join(self.parts)


_FORMATTING_TAGS = _PlainTextParser._BLOCK_TAGS | _PlainTextParser._INLINE_TAGS
_HTML_TAG_PATTERN = re.compile(
    rf"</?(?:{'|'.join(sorted(_FORMATTING_TAGS))})(?:\s[^>]*)?\s*/?>",
    re.IGNORECASE,
)
_INLINE_WHITESPACE_PATTERN = re.compile(r"[^\S\n]+")


def normalize_text(value: str) -> str:
    """Normalize source text without attempting unsafe mojibake repair."""

    normalized = unicodedata.normalize("NFC", html.unescape(value))
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    if _HTML_TAG_PATTERN.search(normalized):
        parser = _PlainTextParser()
        parser.feed(normalized)
        parser.close()
        normalized = parser.text()

    lines = []
    for line in normalized.split("\n"):
        clean_line = _INLINE_WHITESPACE_PATTERN.sub(" ", line).strip()
        if clean_line:
            lines.append(clean_line)
    return "\n".join(lines)


_MARKDOWN_LINK_PATTERN = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MARKDOWN_EMPHASIS_PATTERN = re.compile(r"\*\*|__|(?<!\w)\*(?=\S)|(?<=\S)\*(?!\w)")
_MARKDOWN_QUOTE_PATTERN = re.compile(r"^\s*>\s?", re.MULTILINE)
SENTENCE_END = re.compile(
    r"(?<=[.!?])(?<!\bRs\.)(?<!\bNo\.)(?<!\bDr\.)(?<!\bMr\.)(?<!\bSmt\.)(?<!\b[A-Z]\.)\s+(?=[A-Z(])"
)


def plain_scheme_text(value: str) -> str:
    """Remove the Markdown carried over from scraped scheme pages."""

    plain = _MARKDOWN_LINK_PATTERN.sub(r"\1", value)
    plain = _MARKDOWN_EMPHASIS_PATTERN.sub("", plain)
    return _MARKDOWN_QUOTE_PATTERN.sub("", plain).strip()


def _normalize_identifier(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    return unicodedata.normalize("NFC", value).strip()


def _normalize_optional_text(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    normalized = normalize_text(value)
    return normalized or None


def _normalize_string_list(value: Any) -> Any:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        return value

    normalized_values: list[Any] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            normalized_values.append(item)
            continue
        normalized = normalize_text(item)
        if normalized and normalized not in seen:
            normalized_values.append(normalized)
            seen.add(normalized)
    return normalized_values


class SchemeRecord(BaseModel):
    """Validated representation of one source scheme."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scheme_id: str = Field(min_length=1)
    slug: str = Field(min_length=1)
    name: str = Field(min_length=1)
    ministry: str = Field(min_length=1)
    states: tuple[str, ...] = Field(default_factory=tuple)
    description: str = Field(min_length=1)
    tags: tuple[str, ...] = Field(default_factory=tuple)
    categories: tuple[str, ...] = Field(default_factory=tuple)
    eligibility_criteria: str = Field(min_length=1)
    benefits_details: str = Field(min_length=1)
    exclusions: str | None = None
    application_process: str | None = None
    faqs: str | None = None
    required_documents: tuple[str, ...] = Field(default_factory=tuple)
    source_url: AnyHttpUrl | None = None
    source_type: Literal["official", "aggregator", "manual", "unknown"] = "unknown"
    publication_status: Literal["active", "inactive", "unknown"] = "unknown"
    effective_from: date | None = None
    effective_until: date | None = None
    last_verified_at: AwareDatetime | None = None
    record_schema_version: Literal["1"] = SCHEME_RECORD_SCHEMA_VERSION
    record_version: int = Field(default=1, ge=1)
    validation_state: Literal["unverified", "verified", "needs_review"] = (
        "unverified"
    )
    reviewer_id: str | None = None

    @field_validator("scheme_id", "slug", mode="before")
    @classmethod
    def normalize_identifier(cls, value: Any) -> Any:
        return _normalize_identifier(value)

    @field_validator(
        "name",
        "ministry",
        "description",
        "eligibility_criteria",
        "benefits_details",
        mode="before",
    )
    @classmethod
    def normalize_required_text(cls, value: Any) -> Any:
        if not isinstance(value, str):
            return value
        return normalize_text(value)

    @field_validator(
        "exclusions",
        "application_process",
        "faqs",
        "reviewer_id",
        mode="before",
    )
    @classmethod
    def normalize_optional_text(cls, value: Any) -> Any:
        return _normalize_optional_text(value)

    @field_validator(
        "states",
        "tags",
        "categories",
        "required_documents",
        mode="before",
    )
    @classmethod
    def normalize_string_list(cls, value: Any) -> Any:
        return _normalize_string_list(value)

    @model_validator(mode="after")
    def validate_provenance(self) -> "SchemeRecord":
        if (
            self.effective_from is not None
            and self.effective_until is not None
            and self.effective_until < self.effective_from
        ):
            raise ValueError("effective_until must not be before effective_from")

        if self.validation_state == "verified":
            missing_fields: list[str] = []
            if self.source_url is None:
                missing_fields.append("source_url")
            if self.source_type != "official":
                missing_fields.append("source_type=official")
            if self.publication_status == "unknown":
                missing_fields.append("publication_status")
            if self.last_verified_at is None:
                missing_fields.append("last_verified_at")
            if self.reviewer_id is None:
                missing_fields.append("reviewer_id")
            if missing_fields:
                raise ValueError(
                    "verified records require " + ", ".join(missing_fields)
                )
        return self


@dataclass(frozen=True)
class ValidationReport:
    source_records: int
    unique_scheme_ids: int
    unique_records: int
    exact_duplicate_ids: int
    duplicate_content_groups: int
    alias_ids_collapsed: int
    duplicate_name_groups: int
    slug_collision_groups: int
    records_without_states: int
    verified_records: int
    unverified_records: int
    records_missing_source_url: int
    scheme_id_aliases: tuple[tuple[str, str], ...]
    duplicate_names: tuple[tuple[str, tuple[str, ...]], ...]
    slug_collisions: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def alias_map(self) -> dict[str, str]:
        return dict(self.scheme_id_aliases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_records": self.source_records,
            "unique_scheme_ids": self.unique_scheme_ids,
            "unique_records": self.unique_records,
            "exact_duplicate_ids": self.exact_duplicate_ids,
            "duplicate_content_groups": self.duplicate_content_groups,
            "alias_ids_collapsed": self.alias_ids_collapsed,
            "duplicate_name_groups": self.duplicate_name_groups,
            "slug_collision_groups": self.slug_collision_groups,
            "records_without_states": self.records_without_states,
            "verified_records": self.verified_records,
            "unverified_records": self.unverified_records,
            "records_missing_source_url": self.records_missing_source_url,
            "scheme_id_aliases": self.alias_map,
            "duplicate_names": [
                {"name": name, "scheme_ids": list(scheme_ids)}
                for name, scheme_ids in self.duplicate_names
            ],
            "slug_collisions": [
                {"slug": slug, "scheme_ids": list(scheme_ids)}
                for slug, scheme_ids in self.slug_collisions
            ],
        }


@dataclass(frozen=True)
class SchemeChunk:
    document_id: str
    page_content: str
    metadata: Mapping[str, MetadataValue]


@dataclass(frozen=True)
class PreparedIndex:
    source_path: Path
    output_path: Path
    input_sha256: str
    canonical_sha256: str
    version: str
    embedding_model: str
    collection_name: str
    distance_metric: str
    chunk_size: int
    chunk_overlap: int
    records: tuple[SchemeRecord, ...]
    chunks: tuple[SchemeChunk, ...]
    validation: ValidationReport

    def canonical_json(self) -> str:
        return render_canonical_dataset(
            self.records,
            scheme_id_aliases=self.validation.scheme_id_aliases,
        )

    def canonical_bytes(self) -> bytes:
        return self.canonical_json().encode("utf-8")

    def manifest(self) -> dict[str, Any]:
        canonical_file_sha256 = hashlib.sha256(self.canonical_bytes()).hexdigest()
        return {
            "status": "complete",
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "index_version": self.version,
            "source_file": self.source_path.name,
            "input_sha256": self.input_sha256,
            "canonical_sha256": self.canonical_sha256,
            "canonical_dataset_file": CANONICAL_DATASET_FILENAME,
            "canonical_serialization": CANONICAL_SERIALIZATION,
            "canonical_file_sha256": canonical_file_sha256,
            "embedding_model": self.embedding_model,
            "collection_name": self.collection_name,
            "distance_metric": self.distance_metric,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "record_count": len(self.records),
            "document_count": len(self.chunks),
            "validation": self.validation.to_dict(),
        }


@dataclass(frozen=True)
class RuntimeIndexConfig:
    index_path: Path
    embedding_model: str
    collection_name: str
    distance_metric: str
    expected_document_count: int | None


def _format_pydantic_error(row_index: int, error: ValidationError) -> list[str]:
    issues: list[str] = []
    for detail in error.errors(include_input=False, include_url=False):
        location = ".".join(str(part) for part in detail["loc"]) or "record"
        issues.append(f"row {row_index}: {location}: {detail['msg']}")
    return issues


def _canonical_record(record: SchemeRecord, *, exclude_id: bool = False) -> str:
    data = record.model_dump(mode="json")
    if exclude_id:
        data.pop("scheme_id", None)
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def record_content_sha256(record: SchemeRecord) -> str:
    return hashlib.sha256(_canonical_record(record).encode("utf-8")).hexdigest()


def _duplicate_record_groups(
    records: Sequence[SchemeRecord],
    attribute: Literal["name", "slug"],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    groups: dict[str, list[SchemeRecord]] = {}
    for record in records:
        display_value = getattr(record, attribute)
        groups.setdefault(display_value.casefold(), []).append(record)

    duplicates = []
    for group in groups.values():
        if len(group) > 1:
            duplicates.append(
                (
                    getattr(group[0], attribute),
                    tuple(sorted(record.scheme_id for record in group)),
                )
            )
    return tuple(sorted(duplicates, key=lambda item: item[0].casefold()))


def validate_schemes(raw_data: Any) -> tuple[tuple[SchemeRecord, ...], ValidationReport]:
    """Validate, normalize, and canonicalize exact duplicate records."""

    if not isinstance(raw_data, list):
        raise DatasetValidationError(("top-level JSON value must be an array",))

    issues: list[str] = []
    parsed: list[tuple[int, SchemeRecord]] = []
    for row_index, raw_record in enumerate(raw_data):
        try:
            parsed.append((row_index, SchemeRecord.model_validate(raw_record)))
        except ValidationError as error:
            issues.extend(_format_pydantic_error(row_index, error))

    if issues:
        raise DatasetValidationError(issues)

    unique_by_id: dict[str, tuple[int, SchemeRecord, str]] = {}
    exact_duplicate_ids = 0
    for row_index, record in parsed:
        canonical = _canonical_record(record)
        existing = unique_by_id.get(record.scheme_id)
        if existing is None:
            unique_by_id[record.scheme_id] = (row_index, record, canonical)
            continue

        existing_index, existing_record, existing_canonical = existing
        if existing_canonical == canonical:
            exact_duplicate_ids += 1
            continue

        existing_data = existing_record.model_dump(mode="json")
        current_data = record.model_dump(mode="json")
        changed_fields = sorted(
            field for field in existing_data if existing_data[field] != current_data[field]
        )
        issues.append(
            "scheme_id "
            f"{record.scheme_id!r} conflicts between rows {existing_index} and "
            f"{row_index}; changed fields: {', '.join(changed_fields)}"
        )

    if issues:
        raise DatasetValidationError(issues)

    unique_id_records = tuple(
        sorted(
            (item[1] for item in unique_by_id.values()),
            key=lambda record: record.scheme_id,
        )
    )
    if not unique_id_records:
        raise DatasetValidationError(("dataset contains no valid scheme records",))

    content_groups: dict[str, list[SchemeRecord]] = {}
    for record in unique_id_records:
        content_groups.setdefault(
            _canonical_record(record, exclude_id=True),
            [],
        ).append(record)

    canonical_records: list[SchemeRecord] = []
    aliases: dict[str, str] = {}
    duplicate_content_groups = 0
    for group in content_groups.values():
        ordered_group = sorted(group, key=lambda record: record.scheme_id)
        canonical = ordered_group[0]
        canonical_records.append(canonical)
        if len(ordered_group) > 1:
            duplicate_content_groups += 1
            for alias in ordered_group[1:]:
                aliases[alias.scheme_id] = canonical.scheme_id

    records = tuple(sorted(canonical_records, key=lambda record: record.scheme_id))
    duplicate_names = _duplicate_record_groups(records, "name")
    slug_collisions = _duplicate_record_groups(records, "slug")

    report = ValidationReport(
        source_records=len(raw_data),
        unique_scheme_ids=len(unique_id_records),
        unique_records=len(records),
        exact_duplicate_ids=exact_duplicate_ids,
        duplicate_content_groups=duplicate_content_groups,
        alias_ids_collapsed=len(aliases),
        duplicate_name_groups=len(duplicate_names),
        slug_collision_groups=len(slug_collisions),
        records_without_states=sum(not record.states for record in records),
        verified_records=sum(record.validation_state == "verified" for record in records),
        unverified_records=sum(
            record.validation_state != "verified" for record in records
        ),
        records_missing_source_url=sum(record.source_url is None for record in records),
        scheme_id_aliases=tuple(sorted(aliases.items())),
        duplicate_names=duplicate_names,
        slug_collisions=slug_collisions,
    )
    return records, report


def load_schemes(path: Path) -> tuple[tuple[SchemeRecord, ...], ValidationReport]:
    try:
        raw_data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise DatasetValidationError(
            (f"invalid JSON at line {error.lineno}, column {error.colno}",)
        ) from error
    return validate_schemes(raw_data)


def split_text(text: str, *, chunk_size: int, chunk_overlap: int) -> tuple[str, ...]:
    """Split normalized text deterministically at readable boundaries."""

    if chunk_size < 200:
        raise ValueError("chunk_size must be at least 200 characters")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size // 2:
        raise ValueError("chunk_overlap must be non-negative and less than half chunk_size")

    text = normalize_text(text)
    if not text:
        return ()
    if len(text) <= chunk_size:
        return (text,)

    chunks: list[str] = []
    cursor = 0
    while cursor < len(text):
        hard_end = min(cursor + chunk_size, len(text))
        end = hard_end
        if hard_end < len(text):
            search_start = cursor + chunk_size // 2
            candidates = (
                text.rfind("\n", search_start, hard_end),
                text.rfind(". ", search_start, hard_end),
                text.rfind("; ", search_start, hard_end),
                text.rfind(" ", search_start, hard_end),
            )
            boundary = max(candidates)
            if boundary > cursor:
                end = boundary + 1

        chunk = text[cursor:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break

        next_cursor = max(cursor + 1, end - chunk_overlap)
        next_space = text.find(" ", next_cursor, end)
        cursor = next_space + 1 if next_space >= 0 else end

    return tuple(chunks)


def stable_chunk_id(
    scheme_id: str,
    section: str,
    chunk_index: int,
    normalized_text: str,
) -> str:
    payload = "\0".join(
        (
            INDEX_SCHEMA_VERSION,
            scheme_id,
            section,
            str(chunk_index),
            normalized_text,
        )
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_FAQ_PATTERN = re.compile(r"^Q:[ \t]*(.*?)\nA:[ \t]*(.*?)(?=\nQ:|\Z)", re.MULTILINE | re.DOTALL)
_DOCUMENT_QUESTION_PATTERN = re.compile(
    r"^(?:(?:what|which)(?: are| is)?(?: all)?(?: the)?"
    r"(?: (?:required|necessary|mandatory|essential|supporting|important))* "
    r"(?:documents|documentation)\b"
    r"|are there any (?:specific )?documents (?:required|needed)\b"
    r"|(?:list of )?(?:required )?documents(?: required| needed)?\s*[?:]?$)",
    re.IGNORECASE,
)
# Questions about one stage, case or rule, not the documents needed to apply.
_SPECIFIC_QUESTION_PATTERN = re.compile(
    r"\b(?:when|where|who|how|why|if|deadline|last date|verif\w*|additional\w*|other than|"
    r"after|renew\w*|appeals?|claim\w*|complet\w+ of|completion|reimburs\w*|disburs\w*|"
    r"maturity|instal?lments?|second|final|release|withdraw\w*|selected|selection|interview|"
    r"counsell?ing|joining|sanction\w*|wrong|incomplete|format|upload\w*|self.attest\w*|"
    r"mandatory to|prove|proof|purpose|verification|not required)\b",
    re.IGNORECASE,
)
_ITEM_MARKER_PATTERN = re.compile(
    r"^\s*(?:(?:step\s*)?\d{1,2}\s*(?:[.):\]]|-(?=\s))|\d{1,2}(?=\s+(?!Digit)(?-i:[A-Z]))|\(\w{1,4}\)|[a-z][.)](?=\s)|"
    r"[ivx]{1,4}[.)](?=\s)|[-*\u2022\u25cf\u25aa\u27a2\u00b7])\s*",
    re.IGNORECASE,
)
_LEAD_IN_PATTERN = re.compile(
    r"^[^:;()]*?\bdocuments?\b[^,:;()]*,?\s+(?:includes?|including|are|namely)\b\s*:?\s*"
    r"|^[^,;():]*?\b(?:need|needs|required) to (?:submit|provide|furnish|attach|produce|upload)\b:?\s*"
    r"|^[^,;():]*?\b(?:includes?|including|provide|submit|need(?:s|ed)?|furnish|attach|requires?|"
    r"required|produce|upload)\b(?!\s+(?:to|for|in|at|by)\b)(?:\s+(?:includes?|are)\b)?\s*:?\s*"
    r"|^[^:.]{0,200}\bfollowing[^:.]{0,80}:\s*",
    re.IGNORECASE,
)
_DOCUMENT_NOUN_PATTERN = re.compile(
    r"\b(?:certificates?|cards?|proofs?|documents?|passbook|photo(?:graph)?s?|photocopy|form|"
    r"reports?|cop(?:y|ies)|affidavit|declaration|receipts?|mark\W?sheets?|letter|details|"
    r"records?|licen[cs]e|passport|aadhaa?r|pan|id|identity|identification|statement|"
    r"quotations?|bills?|estimate|agreement|deed|resume|undertaking|number|registration|"
    r"cheque|invoice|voucher|plan|book)\b",
    re.IGNORECASE,
)
# Words that mark a sentence or a choice rather than the name of a document.
_NOT_AN_ITEM_PATTERN = re.compile(
    r"^(?:or|as|if|in|for|the same|which|who|where|when|however|please|note|including|include|"
    r"with|mandatory|required|necessary|needed|several|(?:the |all )?documents?|denotes|during|at|after|before)\b|\bas (?:per|mentioned)\b"
    r"|\b(?:is|are|be|been|will|shall|should|must|can|may|might|need|needs|submit\w*|"
    r"provide[ds]?|apply|applicants?|you|your|we|see|refer|visit|guidelines|website|portal|"
    r"such as|like|e\.g|either|any one|one of|following)\b|https?:|:$|\?",
    re.IGNORECASE,
)
_FILLER_ITEM_PATTERN = re.compile(
    r"^(?:etc\.?|(?:and |any |among )?(?:others?|additional)\b.*|"
    r"any .*(?:specified|asked|prescribed)\b.*)$",
    re.IGNORECASE,
)
_BRACKETED_PATTERN = re.compile(r"\([^()]*\)|\[[^\[\]]*\]")
# Two list items glued together by a full stop with no space after it.
_JOINED_ITEMS_PATTERN = re.compile(r"(?<=[a-z)]{3})\.(?=[A-Z])|(?<=\))\s?-\s(?=[A-Z])")
# A person or a payment with no document word is a list that was split wrongly.
_PERSON_OR_FEE_PATTERN = re.compile(
    r"\b(?:officer|bride|bridegroom|groom|mother|father|fees?)\b",
    re.IGNORECASE,
)
# The answer offers a choice, so its entries are not all required.
_CHOICE_ANSWER_PATTERN = re.compile(
    r"\b(?:acceptable documents|any one|any of the following|one of the following)\b",
    re.IGNORECASE,
)
MAX_DOCUMENTS = 25
MAX_DOCUMENT_CHARS = 150


def _split_outside_brackets(text: str) -> list[str]:
    parts, depth, start = [], 0, 0
    for position, character in enumerate(text):
        if character in "([":
            depth += 1
        elif character in ")]":
            depth -= 1
        elif character == "," and depth <= 0:
            parts.append(text[start:position])
            start = position + 1
    return [*parts, text[start:]]


def _clean_item(text: str) -> str:
    item = _ITEM_MARKER_PATTERN.sub("", text.strip())
    item = re.sub(r"\s+and (?:any )?other (?:\w+ )?documents?\b.*$|\s+along with other documents?\b.*$", "", item, flags=re.IGNORECASE)
    item = re.sub(r"^(?:and\s+)?(?:along with|as well as)\s+", "", item)
    item = re.sub(r"\s+(?:while|when|at the time of) appl\w+\b.*$", "", item)
    item = re.sub(r"\s+(?:is|are) (?:required|needed|necessary|mandatory)\b[^,]*$", "", item)
    item = re.sub(r"^(?:and\s+)?(?:your|their)\s+", "", item)
    item = re.sub(r"^and\s+|[\s,]+etc\b\.?|(?:[;,]\s*(?:and)?|\s+and)$", "", item.strip())
    return item.strip().rstrip(" .;,")


def _document_items(answer: str) -> list[str]:
    text = plain_scheme_text(normalize_text(html.unescape(answer)))
    text = re.sub(r"^answer\s*:\s*", "", text, flags=re.IGNORECASE)
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    marked = [line for line in lines if _ITEM_MARKER_PATTERN.match(line)]
    if len(marked) >= 2:
        # An unmarked line after the list starts may be a wrapped item or a second list.
        tail = lines[lines.index(marked[0]):]
        if any(line not in marked and not line.lower().startswith("note") for line in tail):
            return []
        return [part for line in marked for part in _JOINED_ITEMS_PATTERN.split(line)]
    if lines and (lines[0].endswith(":") or re.search(r"\bfollowing\b[^,]*[.:]$", lines[0])):
        lines = lines[1:]
    if len(lines) >= 2:
        return [part for line in lines for part in _JOINED_ITEMS_PATTERN.split(line)]
    if not lines:
        return []
    prose = _LEAD_IN_PATTERN.sub("", re.sub(r"^yes,\s*", "", lines[0], flags=re.IGNORECASE))
    # A second sentence can add conditions or more documents.
    if re.search(r"(?<!\bNo)(?<!\bRs)\.\s*[A-Z]", _BRACKETED_PATTERN.sub("", prose)):
        return []
    parts = _split_outside_brackets(prose)
    last_and = parts[-1].rsplit(", and ", 1)
    return [*parts[:-1], *last_and]


def documents_from_faqs(faqs: str | None) -> tuple[str, ...]:
    """Documents listed in a general FAQ answer; empty when the answer is not clearly a list."""

    for question, answer in _FAQ_PATTERN.findall(faqs or ""):
        question = question.strip()
        if not _DOCUMENT_QUESTION_PATTERN.search(question) or _SPECIFIC_QUESTION_PATTERN.search(
            question
        ) or _CHOICE_ANSWER_PATTERN.search(answer):
            continue
        documents: dict[str, str] = {}
        for raw_item in _document_items(answer):
            item = _clean_item(raw_item)
            if not item or _FILLER_ITEM_PATTERN.match(item):
                continue
            bare = _BRACKETED_PATTERN.sub("", item)
            if (
                len(item) > MAX_DOCUMENT_CHARS
                or _NOT_AN_ITEM_PATTERN.search(bare.strip())
                or item.count("(") != item.count(")")
                or (_PERSON_OR_FEE_PATTERN.search(bare) and not _DOCUMENT_NOUN_PATTERN.search(bare))
            ):
                documents = {}
                break
            documents.setdefault(item.casefold(), item[0].upper() + item[1:])
        nouns = sum(bool(_DOCUMENT_NOUN_PATTERN.search(item)) for item in documents)
        if documents and nouns * 3 >= len(documents) * 2:
            return tuple(documents.values())[:MAX_DOCUMENTS]
    return ()


_SECTIONS = (
    ("overview", "Description", "description"),
    ("eligibility", "Eligibility", "eligibility_criteria"),
    ("benefits", "Benefits", "benefits_details"),
    ("exclusions", "Exclusions", "exclusions"),
    ("application", "Application Process", "application_process"),
    ("faqs", "Frequently Asked Questions", "faqs"),
)


def build_chunks(
    records: Sequence[SchemeRecord],
    *,
    scheme_id_aliases: Mapping[str, str] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[SchemeChunk, ...]:
    chunks: list[SchemeChunk] = []
    aliases_by_canonical: dict[str, list[str]] = {}
    for alias_id, canonical_id in (scheme_id_aliases or {}).items():
        aliases_by_canonical.setdefault(canonical_id, []).append(alias_id)
    name_counts: dict[str, int] = {}
    slug_counts: dict[str, int] = {}
    for record in records:
        normalized_name = record.name.casefold()
        normalized_slug = record.slug.casefold()
        name_counts[normalized_name] = name_counts.get(normalized_name, 0) + 1
        slug_counts[normalized_slug] = slug_counts.get(normalized_slug, 0) + 1

    for record in records:
        states = ", ".join(record.states) if record.states else "Unspecified"
        alias_ids = sorted(aliases_by_canonical.get(record.scheme_id, []))
        shared_metadata: dict[str, MetadataValue] = {
            "scheme_id": record.scheme_id,
            "alias_scheme_ids": json.dumps(alias_ids, ensure_ascii=False),
            "slug": record.slug,
            "name": record.name,
            "ministry": record.ministry,
            "states": json.dumps(record.states, ensure_ascii=False),
            "categories": json.dumps(record.categories, ensure_ascii=False),
            "tags": json.dumps(record.tags, ensure_ascii=False),
            "required_documents": json.dumps(
                record.required_documents or documents_from_faqs(record.faqs),
                ensure_ascii=False,
            ),
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "record_schema_version": record.record_schema_version,
            "record_version": record.record_version,
            "record_content_sha256": record_content_sha256(record),
            "source_url": str(record.source_url) if record.source_url else "",
            "source_type": record.source_type,
            "source_status": record.validation_state,
            "publication_status": record.publication_status,
            "last_verified_at": (
                record.last_verified_at.isoformat()
                if record.last_verified_at is not None
                else ""
            ),
            "effective_from": (
                record.effective_from.isoformat()
                if record.effective_from is not None
                else ""
            ),
            "effective_until": (
                record.effective_until.isoformat()
                if record.effective_until is not None
                else ""
            ),
            "reviewer_id": record.reviewer_id or "",
            "duplicate_name_review_required": name_counts[record.name.casefold()] > 1,
            "slug_collision_review_required": slug_counts[record.slug.casefold()] > 1,
        }

        for section, label, field_name in _SECTIONS:
            section_text = getattr(record, field_name)
            if not section_text:
                continue
            section_chunks = split_text(
                section_text,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for chunk_index, chunk_text in enumerate(section_chunks):
                header = (
                    f"Scheme Name: {record.name}\n"
                    f"Ministry: {record.ministry}\n"
                    f"Applicable States: {states}\n"
                    f"Section: {label}\n"
                )
                metadata = {
                    **shared_metadata,
                    "section": section,
                    "chunk_index": chunk_index,
                    "chunk_count": len(section_chunks),
                }
                chunks.append(
                    SchemeChunk(
                        document_id=stable_chunk_id(
                            record.scheme_id,
                            section,
                            chunk_index,
                            chunk_text,
                        ),
                        page_content=header + chunk_text,
                        metadata=metadata,
                    )
                )

    return tuple(chunks)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_dataset_sha256(
    records: Sequence[SchemeRecord],
    *,
    scheme_id_aliases: Mapping[str, str] | Iterable[tuple[str, str]] = (),
) -> str:
    canonical_document = _canonical_dataset_document(
        records,
        scheme_id_aliases=scheme_id_aliases,
    )
    serialized = json.dumps(
        canonical_document,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _canonical_dataset_document(
    records: Sequence[SchemeRecord],
    *,
    scheme_id_aliases: Mapping[str, str] | Iterable[tuple[str, str]] = (),
) -> dict[str, Any]:
    aliases = dict(scheme_id_aliases)
    ordered_records = sorted(records, key=lambda record: record.scheme_id)
    canonical_records = []
    for record in ordered_records:
        record_data = record.model_dump(mode="json")
        record_data["content_sha256"] = record_content_sha256(record)
        canonical_records.append(record_data)
    return {
        "record_schema_version": SCHEME_RECORD_SCHEMA_VERSION,
        "records": canonical_records,
        "scheme_id_aliases": dict(sorted(aliases.items())),
    }


def render_canonical_dataset(
    records: Sequence[SchemeRecord],
    *,
    scheme_id_aliases: Mapping[str, str] | Iterable[tuple[str, str]] = (),
) -> str:
    document = _canonical_dataset_document(
        records,
        scheme_id_aliases=scheme_id_aliases,
    )
    return json.dumps(document, ensure_ascii=False, indent=2) + "\n"


def index_version(
    records: Sequence[SchemeRecord],
    *,
    scheme_id_aliases: Mapping[str, str] | Iterable[tuple[str, str]] = (),
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    distance_metric: str = DEFAULT_DISTANCE_METRIC,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> str:
    canonical_hash = canonical_dataset_sha256(
        records,
        scheme_id_aliases=scheme_id_aliases,
    )
    version_payload = json.dumps(
        {
            "canonical_sha256": canonical_hash,
            "canonical_serialization": CANONICAL_SERIALIZATION,
            "chunk_overlap": chunk_overlap,
            "chunk_size": chunk_size,
            "collection_name": collection_name,
            "distance_metric": distance_metric,
            "embedding_model": embedding_model,
            "index_schema_version": INDEX_SCHEMA_VERSION,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(version_payload.encode("utf-8")).hexdigest()
    return f"v{INDEX_SCHEMA_VERSION}-{digest[:16]}"


def versioned_output_path(output_root: Path, version: str) -> Path:
    return output_root / version


def prepare_index(
    source_path: Path,
    output_root: Path,
    *,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    distance_metric: str = DEFAULT_DISTANCE_METRIC,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> PreparedIndex:
    embedding_model = embedding_model.strip()
    collection_name = collection_name.strip()
    distance_metric = distance_metric.strip().casefold()
    if not embedding_model:
        raise ValueError("embedding_model must not be blank")
    if not collection_name:
        raise ValueError("collection_name must not be blank")
    if distance_metric not in {"cosine", "ip", "l2"}:
        raise ValueError("distance_metric must be one of: cosine, ip, l2")

    records, validation = load_schemes(source_path)
    chunks = build_chunks(
        records,
        scheme_id_aliases=validation.alias_map,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    canonical_hash = canonical_dataset_sha256(
        records,
        scheme_id_aliases=validation.scheme_id_aliases,
    )
    version = index_version(
        records,
        scheme_id_aliases=validation.scheme_id_aliases,
        embedding_model=embedding_model,
        collection_name=collection_name,
        distance_metric=distance_metric,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return PreparedIndex(
        source_path=source_path,
        output_path=versioned_output_path(output_root, version),
        input_sha256=sha256_file(source_path),
        canonical_sha256=canonical_hash,
        version=version,
        embedding_model=embedding_model,
        collection_name=collection_name,
        distance_metric=distance_metric,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        records=records,
        chunks=chunks,
        validation=validation,
    )


def manifests_match(existing: Mapping[str, Any], expected: Mapping[str, Any]) -> bool:
    identity_fields = (
        "status",
        "index_schema_version",
        "index_version",
        "canonical_sha256",
        "canonical_dataset_file",
        "canonical_serialization",
        "canonical_file_sha256",
        "embedding_model",
        "collection_name",
        "distance_metric",
        "chunk_size",
        "chunk_overlap",
        "record_count",
        "document_count",
    )
    return all(existing.get(key) == expected.get(key) for key in identity_fields)


def runtime_config_from_manifest(
    index_path: Path,
    manifest: Any,
) -> RuntimeIndexConfig:
    """Validate the fields required to query a completed versioned index."""

    if not isinstance(manifest, Mapping):
        raise RuntimeError("index manifest must be a JSON object")
    if manifest.get("status") != "complete":
        raise RuntimeError("index manifest does not describe a complete build")
    schema_version = manifest.get("index_schema_version")
    if schema_version not in SUPPORTED_INDEX_SCHEMA_VERSIONS:
        raise RuntimeError("index manifest schema version is not supported")
    if schema_version == "2":
        if manifest.get("canonical_dataset_file") != CANONICAL_DATASET_FILENAME:
            raise RuntimeError("index manifest has an invalid canonical dataset file")
        if manifest.get("canonical_serialization") != CANONICAL_SERIALIZATION:
            raise RuntimeError("index manifest has an unsupported canonical serialization")
        canonical_file_sha256 = manifest.get("canonical_file_sha256")
        if not isinstance(canonical_file_sha256, str) or re.fullmatch(
            r"[0-9a-f]{64}",
            canonical_file_sha256,
        ) is None:
            raise RuntimeError("index manifest has an invalid canonical file hash")

    embedding_model = manifest.get("embedding_model")
    collection_name = manifest.get("collection_name")
    distance_metric = manifest.get("distance_metric")
    document_count = manifest.get("document_count")
    if not isinstance(embedding_model, str) or not embedding_model.strip():
        raise RuntimeError("index manifest has an invalid embedding_model")
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise RuntimeError("index manifest has an invalid collection_name")
    if distance_metric not in {"cosine", "ip", "l2"}:
        raise RuntimeError("index manifest has an invalid distance_metric")
    if (
        not isinstance(document_count, int)
        or isinstance(document_count, bool)
        or document_count <= 0
    ):
        raise RuntimeError("index manifest has an invalid document_count")

    return RuntimeIndexConfig(
        index_path=index_path.resolve(),
        embedding_model=embedding_model.strip(),
        collection_name=collection_name.strip(),
        distance_metric=distance_metric,
        expected_document_count=document_count,
    )


def select_runtime_index_path(
    configured_path: str | None,
    *,
    project_root: Path,
    expected_version: str,
    legacy_index_path: Path,
) -> Path:
    """Honor an explicit choice, else use the version built from this dataset."""

    if configured_path:
        path = Path(configured_path)
        return path if path.is_absolute() else project_root / path
    matching_version = project_root / "scheme_db_versions" / expected_version
    if (matching_version / INDEX_MANIFEST_FILENAME).is_file():
        return matching_version
    return legacy_index_path


def load_runtime_index_config(
    index_path: Path,
    *,
    legacy_index_path: Path,
) -> RuntimeIndexConfig:
    """Load a complete version manifest, with an explicit legacy fallback."""

    resolved_index = index_path.resolve()
    resolved_legacy = legacy_index_path.resolve()
    database_path = resolved_index / CHROMA_DATABASE_FILENAME
    if not database_path.is_file():
        raise RuntimeError(f"scheme index database is missing: {database_path}")

    manifest_path = resolved_index / INDEX_MANIFEST_FILENAME
    if not manifest_path.is_file():
        if resolved_index != resolved_legacy:
            raise RuntimeError(
                "a versioned scheme index requires a complete manifest: "
                f"{manifest_path}"
            )
        return RuntimeIndexConfig(
            index_path=resolved_index,
            embedding_model=DEFAULT_EMBEDDING_MODEL,
            collection_name=DEFAULT_COLLECTION_NAME,
            distance_metric=DEFAULT_DISTANCE_METRIC,
            expected_document_count=None,
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"index manifest is invalid JSON: {manifest_path}") from error
    config = runtime_config_from_manifest(resolved_index, manifest)
    if manifest.get("index_schema_version") == "2":
        canonical_path = resolved_index / CANONICAL_DATASET_FILENAME
        if not canonical_path.is_file():
            raise RuntimeError(
                f"canonical scheme dataset is missing: {canonical_path}"
            )
        if sha256_file(canonical_path) != manifest["canonical_file_sha256"]:
            raise RuntimeError(
                f"canonical scheme dataset hash does not match: {canonical_path}"
            )
    return config
