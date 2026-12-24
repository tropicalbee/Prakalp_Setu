"""Dataset, scheme index and the search service built on them."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder

from retrieval import (
    Reranker,
    SchemeSearchService,
    VectorCandidate,
)
from scheme_ingestion import (
    build_chunks,
    embedding_is_multilingual,
    embedding_options,
    index_version,
    load_runtime_index_config,
    load_schemes,
    select_runtime_index_path,
)

logger = logging.getLogger("prakalp_setu")


@dataclass(frozen=True)
class SearchSetup:
    service: SchemeSearchService
    active_index_name: str
    vector_search_enabled: bool
    reranker: Reranker | None
    document_count: int


def load_reranker(model_name: str) -> Reranker | None:
    """Search keeps working without the reranker, so a missing model only logs a warning."""

    if not model_name:
        return None
    try:
        cross_encoder = CrossEncoder(model_name, local_files_only=True)
    except Exception:
        logger.warning("Reranker is off: model %s could not be loaded.", model_name)
        return None

    def rerank(query: str, passages: Sequence[str]) -> Sequence[float]:
        return cross_encoder.predict(
            [(query, passage) for passage in passages],
            show_progress_bar=False,
        )

    return rerank


def load_scheme_search(
    project_root: Path,
    *,
    scheme_db_path: str | None,
    reranker_model: str,
) -> SearchSetup:
    legacy_index_path = project_root / "scheme_db"
    scheme_records, scheme_validation = load_schemes(project_root / "ultimate_schemes.json")
    dataset_index_version = index_version(
        scheme_records,
        scheme_id_aliases=scheme_validation.scheme_id_aliases,
    )
    configured_index_path = select_runtime_index_path(
        scheme_db_path,
        project_root=project_root,
        expected_version=dataset_index_version,
        legacy_index_path=legacy_index_path,
    )
    index_config = load_runtime_index_config(
        configured_index_path,
        legacy_index_path=legacy_index_path,
    )
    embeddings = HuggingFaceEmbeddings(**embedding_options(index_config.embedding_model))
    vectorstore = Chroma(
        collection_name=index_config.collection_name,
        persist_directory=str(index_config.index_path),
        embedding_function=embeddings,
        create_collection_if_not_exists=False,
    )
    if (
        index_config.expected_document_count is not None
        and vectorstore._collection.count() != index_config.expected_document_count
    ):
        raise RuntimeError("scheme index document count does not match its manifest")
    # The legacy index stores no scheme identity, so its hits can never be cited.
    vector_search_enabled = index_config.expected_document_count is not None
    active_index_name = index_config.index_path.name
    logger.info(
        "Scheme index selected index=%s hybrid=%s",
        active_index_name,
        vector_search_enabled,
    )
    if not vector_search_enabled:
        logger.warning(
            "Vector search is off: index %s has no manifest. Build %s with rebuild_db.py --build.",
            active_index_name,
            dataset_index_version,
        )

    def vector_search(query: str, limit: int) -> tuple[VectorCandidate, ...]:
        matches = vectorstore.similarity_search_with_relevance_scores(query, k=limit)
        return tuple(
            VectorCandidate(
                page_content=document.page_content,
                metadata=document.metadata,
                relevance_score=float(score),
            )
            for document, score in matches
        )

    reranker = load_reranker(reranker_model)
    search_chunks = build_chunks(
        scheme_records,
        scheme_id_aliases=scheme_validation.alias_map,
    )
    service = SchemeSearchService(
        search_chunks,
        vector_search=vector_search if vector_search_enabled else None,
        reranker=reranker,
        multilingual_vectors=embedding_is_multilingual(index_config.embedding_model),
    )
    return SearchSetup(
        service=service,
        active_index_name=active_index_name,
        vector_search_enabled=vector_search_enabled,
        reranker=reranker,
        document_count=len(search_chunks),
    )
