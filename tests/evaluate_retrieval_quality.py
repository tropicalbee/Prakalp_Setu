"""Measure each retrieval method on the real scheme dataset and record the results.

Compare every method and save a report:
    python tests/evaluate_retrieval_quality.py --index scheme_db_versions/<version> --record

Without --index only the methods that need no embedding model run.
Results go to docs/evaluation/retrieval-<method>.json, one file per method.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from retrieval import (  # noqa: E402
    RetrievalEvaluationCase,
    SchemeSearchService,
    SearchFilters,
    VectorCandidate,
    VectorSearch,
    evaluate_retrieval,
)
from scheme_ingestion import SchemeRecord, build_chunks, load_schemes  # noqa: E402


RESULTS_DIRECTORY = PROJECT_ROOT / "docs" / "evaluation"


@dataclass(frozen=True)
class GoldenCase:
    query: str
    expected_names: tuple[str, ...] = ()
    state: str | None = None


NAMED_SCHEME_CASES = (
    GoldenCase("PM Kisan", ("Pradhan Mantri Kisan Samman Nidhi",)),
    GoldenCase("What are the benefits of PM Kisan?", ("Pradhan Mantri Kisan Samman Nidhi",)),
    GoldenCase("Ayushman Bharat", ("Ayushman Bharat - Pradhan Mantri Jan Arogya Yojana",)),
    GoldenCase("Tell me about Atal Pension Yojana", ("Atal Pension Yojana",)),
    GoldenCase("Mudra loan", ("Pradhan Mantri Mudra Yojana",)),
    GoldenCase("Stand Up India loan", ("Stand-Up India",)),
    GoldenCase("Kanyashree", ("Kanyashree Prakalpa",)),
    GoldenCase("Ladli Behna", ("Chief Minister Ladli Behna Yojana",)),
    GoldenCase("Kisan credit card", ("Kisan Credit Card",)),
    GoldenCase("PM Awas Yojana urban housing", ("Pradhan Mantri Awas Yojana - Urban",)),
    GoldenCase("PM Kisan Maandhan", ("Pradhan Mantri Kisan Maandhan Yojana",)),
    GoldenCase("What is the Bihar Student Credit Card Scheme?", ("Bihar Student Credit Card Scheme",)),
)
PARAPHRASE_CASES = (
    GoldenCase(
        "cashless hospital treatment for poor families",
        ("Ayushman Bharat - Pradhan Mantri Jan Arogya Yojana",),
    ),
    GoldenCase(
        "income support of six thousand rupees a year for land holding farmers",
        ("Pradhan Mantri Kisan Samman Nidhi",),
    ),
    GoldenCase(
        "pension after sixty for people in the unorganised sector",
        ("Atal Pension Yojana", "Pradhan Mantri Shram Yogi Maan-dhan"),
    ),
    GoldenCase(
        "loan to start a small business without collateral",
        ("Pradhan Mantri Mudra Yojana", "Stand-Up India"),
    ),
)
STATE_FILTERED_CASES = (
    GoldenCase("widow pension", ("Widow Pension-West Bengal",), "West Bengal"),
    GoldenCase("old age pension", ("Old Age Pension - Chandigarh",), "Chandigarh"),
    GoldenCase("student credit card", ("Bihar Student Credit Card Scheme",), "Bihar"),
    GoldenCase("money for girls to stay in school", ("Kanyashree Prakalpa",), "West Bengal"),
)
OUT_OF_SCOPE_CASES = (
    GoldenCase("xylophonic quasars"),
    GoldenCase("what is the capital of France"),
    GoldenCase("write a poem about the rain"),
    GoldenCase("best biryani recipe"),
    GoldenCase("who won the cricket world cup"),
)
GOLDEN_CASES = (
    *NAMED_SCHEME_CASES,
    *PARAPHRASE_CASES,
    *STATE_FILTERED_CASES,
    *OUT_OF_SCOPE_CASES,
)
CASE_GROUPS = {
    "named": NAMED_SCHEME_CASES,
    "paraphrase": PARAPHRASE_CASES,
    "state_filtered": STATE_FILTERED_CASES,
    "out_of_scope": OUT_OF_SCOPE_CASES,
    "all": GOLDEN_CASES,
}


def load_dataset() -> tuple[tuple[SchemeRecord, ...], dict[str, str]]:
    records, report = load_schemes(PROJECT_ROOT / "ultimate_schemes.json")
    return records, report.alias_map


def evaluation_cases(
    records: Sequence[SchemeRecord],
    cases: Sequence[GoldenCase] = GOLDEN_CASES,
) -> tuple[RetrievalEvaluationCase, ...]:
    ids_by_name = {record.name.casefold(): record.scheme_id for record in records}
    resolved = []
    for case in cases:
        missing = [name for name in case.expected_names if name.casefold() not in ids_by_name]
        if missing:
            raise ValueError(f"golden case references unknown schemes: {missing}")
        resolved.append(
            RetrievalEvaluationCase(
                query=case.query,
                expected_scheme_ids=frozenset(
                    ids_by_name[name.casefold()] for name in case.expected_names
                ),
                filters=SearchFilters(states=(case.state,) if case.state else ()),
            )
        )
    return tuple(resolved)


def build_service(
    records: Sequence[SchemeRecord],
    aliases: dict[str, str],
    *,
    vector_search: VectorSearch | None = None,
) -> SchemeSearchService:
    return SchemeSearchService(
        build_chunks(records, scheme_id_aliases=aliases),
        vector_search=vector_search,
    )


def chroma_vector_search(index_path: Path) -> VectorSearch:
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    manifest = json.loads((index_path / "index_manifest.json").read_text(encoding="utf-8"))
    store = Chroma(
        collection_name=manifest["collection_name"],
        persist_directory=str(index_path),
        embedding_function=HuggingFaceEmbeddings(
            model_name=manifest["embedding_model"],
            model_kwargs={"local_files_only": True},
        ),
        create_collection_if_not_exists=False,
    )

    def search(query: str, limit: int) -> tuple[VectorCandidate, ...]:
        return tuple(
            VectorCandidate(
                page_content=document.page_content,
                metadata=document.metadata,
                relevance_score=float(score),
            )
            for document, score in store.similarity_search_with_relevance_scores(query, k=limit)
        )

    return search


def configure_method(service: SchemeSearchService, method: str) -> SchemeSearchService:
    """Switch off parts of the search so each one's contribution can be measured."""

    from retrieval import SchemeNameIndex

    if method in {"bm25", "vector"}:
        service._name_index = SchemeNameIndex({})
    if method == "vector":
        service._lexical_index.search = lambda terms, *, filters, limit: ()
    return service


def measure(
    service: SchemeSearchService,
    records: Sequence[SchemeRecord],
    method: str,
) -> dict[str, object]:
    groups: dict[str, dict[str, float]] = {}
    for name, cases in CASE_GROUPS.items():
        evaluation = evaluate_retrieval(service, evaluation_cases(records, cases), limit=10)
        groups[name] = {key: round(value, 3) for key, value in asdict(evaluation).items()}

    latencies: list[float] = []
    top_hits = positives = 0
    misses: list[dict[str, object]] = []
    false_accepts: list[dict[str, object]] = []
    for case, resolved in zip(GOLDEN_CASES, evaluation_cases(records)):
        started = time.perf_counter()
        response = service.search(case.query, filters=resolved.filters, limit=10)
        latencies.append((time.perf_counter() - started) * 1000)
        ids = [item.scheme_id for item in response.evidence]
        names = list(dict.fromkeys(item.scheme_name for item in response.evidence))
        if case.expected_names:
            positives += 1
            top_hits += bool(ids) and ids[0] in resolved.expected_scheme_ids
            if not resolved.expected_scheme_ids.intersection(ids):
                misses.append({"query": case.query, "rejected": response.rejected, "got": names[:3]})
        elif not response.rejected:
            false_accepts.append({"query": case.query, "got": names[:2]})

    return {
        "method": method,
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "case_count": len(GOLDEN_CASES),
        "groups": groups,
        "hit_at_1": round(top_hits / positives, 3),
        "latency_ms": {
            "median": round(statistics.median(latencies), 1),
            "max": round(max(latencies), 1),
        },
        "misses": misses,
        "false_accepts": false_accepts,
    }


def print_result(result: dict[str, object]) -> None:
    overall = result["groups"]["all"]
    print(
        f"{result['method']:12} recall@10={overall['recall_at_limit']:.3f} "
        f"mrr={overall['mean_reciprocal_rank']:.3f} hit@1={result['hit_at_1']:.3f} "
        f"rejection={overall['rejection_accuracy']:.3f} "
        f"median={result['latency_ms']['median']}ms"
    )
    for miss in result["misses"]:
        print(f"    MISS {miss['query']!r} got={miss['got'][:2]}")
    for accept in result["false_accepts"]:
        print(f"    FALSE ACCEPT {accept['query']!r} got={accept['got'][:1]}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="versioned Chroma index for vector methods")
    parser.add_argument("--record", action="store_true", help="save results under docs/evaluation")
    parser.add_argument("--only", help="run one method: bm25, bm25+names, vector, hybrid")
    parser.add_argument("--label", help="save under this name instead of the method name")
    arguments = parser.parse_args()

    records, aliases = load_dataset()
    vector_search = None
    if arguments.index:
        index_path = arguments.index
        if not index_path.is_absolute():
            index_path = PROJECT_ROOT / index_path
        vector_search = chroma_vector_search(index_path)

    methods = ["bm25", "bm25+names"]
    if vector_search is not None:
        methods.extend(["vector", "hybrid"])
    if arguments.only:
        methods = [arguments.only]

    for method in methods:
        uses_vectors = method in {"vector", "hybrid"}
        service = build_service(
            records,
            aliases,
            vector_search=vector_search if uses_vectors else None,
        )
        result = measure(configure_method(service, method), records, arguments.label or method)
        print_result(result)
        if arguments.record:
            RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
            name = (arguments.label or method).replace("+", "-")
            (RESULTS_DIRECTORY / f"retrieval-{name}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
