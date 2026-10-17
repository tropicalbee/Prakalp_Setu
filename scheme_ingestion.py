"""Pure validation and document preparation for the scheme search index."""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator


INDEX_SCHEMA_VERSION = "1"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "langchain"
DEFAULT_DISTANCE_METRIC = "cosine"
DEFAULT_CHUNK_SIZE = 1_000
DEFAULT_CHUNK_OVERLAP = 120
INDEX_MANIFEST_FILENAME = "index_manifest.json"
CHROMA_DATABASE_FILENAME = "chroma.sqlite3"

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

    @field_validator("exclusions", "application_process", "faqs", mode="before")
    @classmethod
    def normalize_optional_text(cls, value: Any) -> Any:
        return _normalize_optional_text(value)

    @field_validator("states", "tags", "categories", mode="before")
    @classmethod
    def normalize_string_list(cls, value: Any) -> Any:
        return _normalize_string_list(value)


@dataclass(frozen=True)
class ValidationReport:
    source_records: int
    unique_records: int
    exact_duplicate_ids: int
    duplicate_content_groups: int
    duplicate_name_groups: int
    slug_collision_groups: int
    records_without_states: int

    def to_dict(self) -> dict[str, int]:
        return {
            "source_records": self.source_records,
            "unique_records": self.unique_records,
            "exact_duplicate_ids": self.exact_duplicate_ids,
            "duplicate_content_groups": self.duplicate_content_groups,
            "duplicate_name_groups": self.duplicate_name_groups,
            "slug_collision_groups": self.slug_collision_groups,
            "records_without_states": self.records_without_states,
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

    def manifest(self) -> dict[str, Any]:
        return {
            "status": "complete",
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "index_version": self.version,
            "source_file": self.source_path.name,
            "input_sha256": self.input_sha256,
            "canonical_sha256": self.canonical_sha256,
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


def _duplicate_group_count(values: Iterable[str]) -> int:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return sum(1 for count in counts.values() if count > 1)


def validate_schemes(raw_data: Any) -> tuple[tuple[SchemeRecord, ...], ValidationReport]:
    """Validate, normalize, and safely collapse exact duplicate IDs."""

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

    records = tuple(
        sorted(
            (item[1] for item in unique_by_id.values()),
            key=lambda record: record.scheme_id,
        )
    )
    if not records:
        raise DatasetValidationError(("dataset contains no valid scheme records",))

    report = ValidationReport(
        source_records=len(raw_data),
        unique_records=len(records),
        exact_duplicate_ids=exact_duplicate_ids,
        duplicate_content_groups=_duplicate_group_count(
            _canonical_record(record, exclude_id=True) for record in records
        ),
        duplicate_name_groups=_duplicate_group_count(
            record.name.casefold() for record in records
        ),
        slug_collision_groups=_duplicate_group_count(
            record.slug.casefold() for record in records
        ),
        records_without_states=sum(not record.states for record in records),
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
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[SchemeChunk, ...]:
    chunks: list[SchemeChunk] = []

    for record in records:
        states = ", ".join(record.states) if record.states else "Unspecified"
        shared_metadata: dict[str, MetadataValue] = {
            "scheme_id": record.scheme_id,
            "slug": record.slug,
            "name": record.name,
            "ministry": record.ministry,
            "states": json.dumps(record.states, ensure_ascii=False),
            "categories": json.dumps(record.categories, ensure_ascii=False),
            "tags": json.dumps(record.tags, ensure_ascii=False),
            "index_schema_version": INDEX_SCHEMA_VERSION,
            "source_status": "unverified",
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


def canonical_dataset_sha256(records: Sequence[SchemeRecord]) -> str:
    serialized = "\n".join(
        sorted(_canonical_record(record) for record in records)
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def index_version(
    records: Sequence[SchemeRecord],
    *,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
    distance_metric: str = DEFAULT_DISTANCE_METRIC,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> str:
    canonical_hash = canonical_dataset_sha256(records)
    version_payload = json.dumps(
        {
            "canonical_sha256": canonical_hash,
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
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    canonical_hash = canonical_dataset_sha256(records)
    version = index_version(
        records,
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
    if manifest.get("index_schema_version") != INDEX_SCHEMA_VERSION:
        raise RuntimeError("index manifest schema version is not supported")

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
    return runtime_config_from_manifest(resolved_index, manifest)
