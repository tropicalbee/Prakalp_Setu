"""Validate scheme data and optionally build a versioned Chroma index."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from scheme_ingestion import (
    CANONICAL_DATASET_FILENAME,
    CHROMA_DATABASE_FILENAME,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_COLLECTION_NAME,
    DEFAULT_DISTANCE_METRIC,
    DEFAULT_EMBEDDING_MODEL,
    DatasetValidationError,
    INDEX_MANIFEST_FILENAME,
    PreparedIndex,
    manifests_match,
    prepare_index,
    sha256_file,
)


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = PROJECT_ROOT / "ultimate_schemes.json"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "scheme_db_versions"
ACTIVE_INDEX_PATH = PROJECT_ROOT / "scheme_db"


def _positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def _load_existing_manifest(path: Path) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"existing index manifest is invalid JSON: {path}") from error
    if not isinstance(loaded, dict):
        raise RuntimeError(f"existing index manifest must be a JSON object: {path}")
    return loaded


def ensure_safe_output_root(output_root: Path) -> None:
    """Prevent a versioned build from writing into the active legacy index."""

    resolved_output = output_root.resolve()
    resolved_active = ACTIVE_INDEX_PATH.resolve()
    if resolved_output == resolved_active or resolved_active in resolved_output.parents:
        raise ValueError(
            "output root must not be the active scheme_db directory or one of "
            f"its descendants: {resolved_output}"
        )


def existing_index_is_reusable(prepared: PreparedIndex) -> bool:
    """Return True only for a complete index with the expected manifest."""

    target = prepared.output_path
    if not target.exists():
        return False
    if not target.is_dir():
        raise RuntimeError(f"index target exists but is not a directory: {target}")

    manifest_path = target / INDEX_MANIFEST_FILENAME
    database_path = target / CHROMA_DATABASE_FILENAME
    canonical_path = target / CANONICAL_DATASET_FILENAME
    if not manifest_path.is_file():
        if database_path.is_file() and canonical_path.is_file():
            return False
        raise RuntimeError(
            "index target already exists but is incomplete; it will not be "
            f"overwritten or removed automatically: {target}"
        )
    if not database_path.is_file() or not canonical_path.is_file():
        raise RuntimeError(
            "index target has a manifest but is missing required artifacts; it "
            f"will not be overwritten or removed automatically: {target}"
        )

    existing_manifest = _load_existing_manifest(manifest_path)
    expected_manifest = prepared.manifest()
    if not manifests_match(existing_manifest, expected_manifest):
        raise RuntimeError(
            "index target already exists with a different manifest; it will not "
            f"be overwritten automatically: {target}"
        )
    if sha256_file(canonical_path) != expected_manifest["canonical_file_sha256"]:
        raise RuntimeError(
            "canonical dataset file does not match its manifest; the index will "
            f"not be reused: {target}"
        )
    stored_count = _stored_document_count(target, prepared.collection_name)
    if stored_count != len(prepared.chunks):
        raise RuntimeError(
            "index target document count does not match its manifest; it will "
            f"not be reused: {target}"
        )
    return True


def _stored_document_count(index_path: Path, collection_name: str) -> int:
    try:
        from langchain_chroma import Chroma

        vectorstore = Chroma(
            collection_name=collection_name,
            persist_directory=str(index_path),
            create_collection_if_not_exists=False,
        )
        return vectorstore._collection.count()
    except Exception as error:
        raise RuntimeError(
            f"unable to verify the stored index collection: {index_path}"
        ) from error


def _resumable_document_ids(prepared: PreparedIndex) -> set[str]:
    """Validate an interrupted build and return its already stored chunk IDs."""

    canonical_path = prepared.output_path / CANONICAL_DATASET_FILENAME
    database_path = prepared.output_path / CHROMA_DATABASE_FILENAME
    manifest_path = prepared.output_path / INDEX_MANIFEST_FILENAME
    if manifest_path.exists():
        raise RuntimeError(
            f"completed index was not reusable: {prepared.output_path}"
        )
    if not canonical_path.is_file() or not database_path.is_file():
        raise RuntimeError(
            "index target is not a resumable interrupted build: "
            f"{prepared.output_path}"
        )
    if sha256_file(canonical_path) != prepared.manifest()["canonical_file_sha256"]:
        raise RuntimeError(
            "interrupted index canonical dataset does not match the requested "
            f"build: {prepared.output_path}"
        )

    try:
        from langchain_chroma import Chroma

        vectorstore = Chroma(
            collection_name=prepared.collection_name,
            persist_directory=str(prepared.output_path),
            create_collection_if_not_exists=False,
        )
        stored_ids = set(vectorstore._collection.get(include=[])["ids"])
    except Exception as error:
        raise RuntimeError(
            f"unable to inspect interrupted index: {prepared.output_path}"
        ) from error

    expected_ids = {chunk.document_id for chunk in prepared.chunks}
    unexpected_ids = stored_ids - expected_ids
    if unexpected_ids:
        raise RuntimeError(
            "interrupted index contains documents from a different build; it "
            f"will not be resumed: {prepared.output_path}"
        )
    return stored_ids


def build_index(prepared: PreparedIndex, *, batch_size: int) -> str:
    """Build a new index or safely reuse an identical completed version."""

    if existing_index_is_reusable(prepared):
        return "reused"

    resuming = prepared.output_path.exists()
    if resuming:
        stored_ids = _resumable_document_ids(prepared)
    else:
        try:
            prepared.output_path.parent.mkdir(parents=True, exist_ok=True)
            prepared.output_path.mkdir()
        except OSError as error:
            raise RuntimeError(
                "unable to reserve the versioned index target; another build may "
                f"already be using it: {prepared.output_path}"
            ) from error
        stored_ids = set()

    try:
        canonical_path = prepared.output_path / CANONICAL_DATASET_FILENAME
        if not resuming:
            canonical_path.write_bytes(prepared.canonical_bytes())

        from langchain_chroma import Chroma
        from langchain_core.documents import Document
        from langchain_huggingface import HuggingFaceEmbeddings

        embeddings = HuggingFaceEmbeddings(
            model_name=prepared.embedding_model,
            model_kwargs={"local_files_only": True},
        )
        vectorstore = Chroma(
            collection_name=prepared.collection_name,
            persist_directory=str(prepared.output_path),
            embedding_function=embeddings,
            collection_metadata={"hnsw:space": prepared.distance_metric},
            create_collection_if_not_exists=True,
        )

        pending_chunks = [
            chunk for chunk in prepared.chunks if chunk.document_id not in stored_ids
        ]
        if resuming:
            print(
                f"Resuming interrupted index with {len(stored_ids)}/"
                f"{len(prepared.chunks)} documents already stored"
            )
        for offset in range(0, len(pending_chunks), batch_size):
            batch = pending_chunks[offset : offset + batch_size]
            documents = [
                Document(
                    page_content=chunk.page_content,
                    metadata=dict(chunk.metadata),
                )
                for chunk in batch
            ]
            vectorstore.add_documents(
                documents=documents,
                ids=[chunk.document_id for chunk in batch],
            )
            indexed_count = len(stored_ids) + offset + len(batch)
            print(f"Indexed {indexed_count}/{len(prepared.chunks)} documents")

        stored_count = vectorstore._collection.count()
        if stored_count != len(prepared.chunks):
            raise RuntimeError(
                f"stored document count is {stored_count}; expected {len(prepared.chunks)}"
            )

        manifest = {
            **prepared.manifest(),
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        manifest_path = prepared.output_path / INDEX_MANIFEST_FILENAME
        manifest_path.write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except Exception as error:
        raise RuntimeError(
            "index build failed; a partial version may remain and will not be "
            f"removed automatically: {prepared.output_path}"
        ) from error

    return "built"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the scheme dataset. Use --build to create a new versioned "
            "index without modifying the active scheme_db directory."
        )
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--collection-name", default=DEFAULT_COLLECTION_NAME)
    parser.add_argument("--chunk-size", type=_positive_integer, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
    )
    parser.add_argument("--batch-size", type=_positive_integer, default=256)
    parser.add_argument(
        "--build",
        action="store_true",
        help="Build the validated version. Without this flag, no index is written.",
    )
    return parser


def _summary(prepared: PreparedIndex) -> dict[str, Any]:
    return {
        "mode": "build" if prepared.output_path.exists() else "validation",
        "source": str(prepared.source_path),
        "planned_output": str(prepared.output_path),
        "canonical_dataset": str(
            prepared.output_path / CANONICAL_DATASET_FILENAME
        ),
        "index_version": prepared.version,
        "embedding_model": prepared.embedding_model,
        "collection_name": prepared.collection_name,
        "distance_metric": prepared.distance_metric,
        "document_count": len(prepared.chunks),
        "validation": prepared.validation.to_dict(),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:
        ensure_safe_output_root(args.output_root)
        prepared = prepare_index(
            args.source.resolve(),
            args.output_root.resolve(),
            embedding_model=args.embedding_model,
            collection_name=args.collection_name,
            distance_metric=DEFAULT_DISTANCE_METRIC,
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
        )
    except (DatasetValidationError, FileNotFoundError, OSError, ValueError) as error:
        print(str(error))
        return 2

    summary = _summary(prepared)
    summary["mode"] = "build" if args.build else "validation"
    print(json.dumps(summary, indent=2))

    if not args.build:
        print("Validation completed. No index files were written.")
        return 0

    try:
        outcome = build_index(prepared, batch_size=args.batch_size)
    except RuntimeError as error:
        print(str(error))
        return 1

    print(f"Index {outcome}: {prepared.output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
