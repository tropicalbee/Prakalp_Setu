"""Measure each retrieval method on the real scheme dataset and record the results.

Compare every method and save a report:
    python tests/evaluate_retrieval_quality.py --index scheme_db_versions/<version> --record

Without --index only the methods that need no embedding model run.
Results go to docs/evaluation/retrieval-<method>.json, one file per method.

Tune with the dev paraphrases. Pass --held-out only to score a finished configuration.
--unseen scores tests/unseen_questions.json and reports totals only, so tuning stays blind.
--methods bm25+names,hybrid shortens a run. An existing results file is never overwritten.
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
    Reranker,
    RetrievalEvaluationCase,
    SchemeSearchService,
    SearchFilters,
    VectorCandidate,
    VectorSearch,
    evaluate_retrieval,
)
from scheme_ingestion import (  # noqa: E402
    SchemeRecord,
    build_chunks,
    embedding_is_multilingual,
    embedding_options,
    load_schemes,
)


RESULTS_DIRECTORY = PROJECT_ROOT / "docs" / "evaluation"
UNSEEN_PATH = PROJECT_ROOT / "tests" / "unseen_questions.json"
METHODS = ("bm25", "bm25+names", "vector", "hybrid")
VECTOR_METHODS = frozenset({"vector", "hybrid"})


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
# Any one expected scheme satisfies a case below. The dev set is for tuning. The held-out
# set was labelled from scheme names alone, and its misses stay out of the console report.
PARAPHRASE_DEV_CASES = (
    *PARAPHRASE_CASES,
    GoldenCase(
        "free cooking gas connection for poor women",
        ("Pradhan Mantri Ujjwala Yojana", "Pradhan Mantri Ujjwala Yojana 2.0"),
    ),
    GoldenCase(
        "accident insurance cover for a very small yearly premium",
        ("Pradhan Mantri Suraksha Bima Yojana",),
    ),
    GoldenCase(
        "crop insurance when drought or flood destroys the harvest",
        ("Pradhan Mantri Fasal Bima Yojna (PMFBY)",),
    ),
    GoldenCase(
        "cash support for pregnant women for their first child",
        ("Pradhan Mantri Matru Vandana Yojana",),
    ),
    GoldenCase(
        "working capital loan for street vendors",
        ("PM Street Vendor’s AtmaNirbhar Nidhi (PM SVANidhi)",),
    ),
    GoldenCase(
        "help for carpenters, blacksmiths and other traditional artisans",
        ("PM Vishwakarma",),
    ),
    GoldenCase(
        "pension for shopkeepers and small traders",
        ("National Pension Scheme For Traders And Self Employed Persons",),
    ),
    GoldenCase(
        "money for the family when the main earner dies",
        ("National Family Benefit Scheme",),
    ),
    GoldenCase("monthly cash for women", ("Mahtari Vandan Yojana",), "Chhattisgarh"),
    GoldenCase("bicycle for girls going to school", ("Mukhyamantri Balika Cycle Yojna",), "Bihar"),
)
PARAPHRASE_HELD_OUT_CASES = (
    GoldenCase(
        "life insurance through my bank account at a low premium",
        ("Pradhan Mantri Jeevan Jyoti Bima Yojana",),
    ),
    GoldenCase(
        "subsidy to set up a new small factory or service unit",
        ("Prime Minister's Employment Generation Programme",),
    ),
    GoldenCase(
        "free skill training for unemployed youth",
        (
            "Pradhan Mantri Kaushal Vikas Yojana - Short Term Training",
            "Pradhan Mantri Kaushal Vikas Yojana - Special Projects",
        ),
    ),
    GoldenCase(
        "pucca house for a homeless family in a village",
        ("Pradhan Mantri Awaas Yojana - Gramin",),
    ),
    GoldenCase(
        "monthly pension for widows from poor households",
        ("Indira Gandhi National Widow Pension Scheme",),
    ),
    GoldenCase(
        "cash reward for delivering a baby in a government hospital",
        ("Janani Suraksha Yojana (JSY)",),
    ),
    GoldenCase(
        "solar panels on my roof and free electricity",
        ("PM – Surya Ghar: Muft Bijli Yojana",),
    ),
    GoldenCase(
        "test the soil on my farm",
        (
            "RKVY Soil Health and Fertility - Soil Health Card",
            "RKVY Soil Health and Fertility Village level Soil Testing Lab",
        ),
    ),
    GoldenCase(
        "money to build a toilet for rural households",
        ("Swachh Bharat Mission (Grameen) Phase II", "Swachh Bharat Mission – Grameen PHASE I"),
    ),
    GoldenCase(
        "stipend for young people learning a trade at a company",
        ("National Apprenticeship Promotion Scheme-2",),
    ),
    GoldenCase(
        "school scholarship for tribal children",
        ("Pre Matric Scholarship For Scheduled Tribe Students",),
    ),
    GoldenCase("monthly money for women", ("Mukhyamantri - Majhi Ladki Bahin Yojana",), "Maharashtra"),
    GoldenCase("monthly allowance for homemakers", ("Lakshmir Bhandar Scheme",), "West Bengal"),
    GoldenCase("financial help for farmers", ("Krishak Bandhu Scheme",), "West Bengal"),
    GoldenCase("savings for a baby girl when she is born", ("Ladli Laxmi Yojana",), "Madhya Pradesh"),
    GoldenCase("life insurance for farmers if they die", ("Rythu Bima Scheme",), "Telangana"),
)
# One dev paraphrase per supported Indian language, machine-translated, not native-checked.
PARAPHRASE_INDIAN_LANGUAGE_CASES = (
    GoldenCase(
        "गरीब परिवारों के लिए अस्पताल में मुफ्त इलाज",
        ("Ayushman Bharat - Pradhan Mantri Jan Arogya Yojana",),
    ),
    GoldenCase(
        "গর্ভবতী মহিলাদের প্রথম সন্তানের জন্য আর্থিক সহায়তা",
        ("Pradhan Mantri Matru Vandana Yojana",),
    ),
    GoldenCase(
        "ஏழை பெண்களுக்கு இலவச சமையல் எரிவாயு இணைப்பு",
        ("Pradhan Mantri Ujjwala Yojana", "Pradhan Mantri Ujjwala Yojana 2.0"),
    ),
    GoldenCase(
        "వరద లేదా కరువు వల్ల పంట నష్టపోతే బీమా",
        ("Pradhan Mantri Fasal Bima Yojna (PMFBY)",),
    ),
    GoldenCase(
        "अतिशय कमी वार्षिक हप्त्यात अपघात विमा",
        ("Pradhan Mantri Suraksha Bima Yojana",),
    ),
    GoldenCase(
        "જમીન ધરાવતા ખેડૂતોને વર્ષે છ હજાર રૂપિયાની આવક સહાય",
        ("Pradhan Mantri Kisan Samman Nidhi",),
    ),
    GoldenCase(
        "തെരുവ് കച്ചവടക്കാർക്ക് പ്രവർത്തന മൂലധന വായ്പ",
        ("PM Street Vendor’s AtmaNirbhar Nidhi (PM SVANidhi)",),
    ),
    GoldenCase(
        "ਅਸੰਗਠਿਤ ਖੇਤਰ ਦੇ ਲੋਕਾਂ ਲਈ ਸੱਠ ਸਾਲ ਤੋਂ ਬਾਅਦ ਪੈਨਸ਼ਨ",
        ("Atal Pension Yojana", "Pradhan Mantri Shram Yogi Maan-dhan"),
    ),
    GoldenCase(
        "ବିନା ବନ୍ଧକରେ ଛୋଟ ବ୍ୟବସାୟ ଆରମ୍ଭ କରିବା ପାଇଁ ଋଣ",
        ("Pradhan Mantri Mudra Yojana", "Stand-Up India"),
    ),
    GoldenCase(
        "পৰিয়ালৰ মূল উপাৰ্জনকাৰীৰ মৃত্যু হ'লে ধন সাহায্য",
        ("National Family Benefit Scheme",),
    ),
)
MISSPELLED_NAME_CASES = (
    GoldenCase("pradhan mantri kisaan samman nidi", ("Pradhan Mantri Kisan Samman Nidhi",)),
    GoldenCase(
        "ayushmaan bharat yojna",
        ("Ayushman Bharat - Pradhan Mantri Jan Arogya Yojana",),
    ),
    GoldenCase("atal pensioin yojna", ("Atal Pension Yojana",)),
    GoldenCase("kanyasree", ("Kanyashree Prakalpa",)),
    GoldenCase("ladli behan yojana", ("Chief Minister Ladli Behna Yojana",)),
    GoldenCase("mudra yojna", ("Pradhan Mantri Mudra Yojana",)),
    GoldenCase(
        "ujjawala yojana",
        ("Pradhan Mantri Ujjwala Yojana", "Pradhan Mantri Ujjwala Yojana 2.0"),
    ),
    GoldenCase("krushak bandhu", ("Krishak Bandhu Scheme",)),
    GoldenCase("lakshmi bhandar", ("Lakshmir Bhandar Scheme",)),
    GoldenCase("fasal beema yojana", ("Pradhan Mantri Fasal Bima Yojna (PMFBY)",)),
    GoldenCase("jeevan jyoti beema", ("Pradhan Mantri Jeevan Jyoti Bima Yojana",)),
    GoldenCase("standup india", ("Stand-Up India",)),
    GoldenCase("vishvakarma yojana", ("PM Vishwakarma",)),
    GoldenCase("shram yogi mandhan", ("Pradhan Mantri Shram Yogi Maan-dhan",)),
)
PARAPHRASE_SETS = {
    "dev": PARAPHRASE_DEV_CASES,
    "indian_languages": PARAPHRASE_INDIAN_LANGUAGE_CASES,
    "misspelled_names": MISSPELLED_NAME_CASES,
    "held_out": PARAPHRASE_HELD_OUT_CASES,
}
# SchemeSearchService.search defaults to this, and the chat app does not override it.
APP_RESULT_LIMIT = 6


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
    reranker: Reranker | None = None,
    multilingual_vectors: bool = False,
) -> SchemeSearchService:
    return SchemeSearchService(
        build_chunks(records, scheme_id_aliases=aliases),
        vector_search=vector_search,
        reranker=reranker,
        multilingual_vectors=multilingual_vectors,
    )


def index_embedding_model(index_path: Path) -> str:
    manifest = json.loads((index_path / "index_manifest.json").read_text(encoding="utf-8"))
    return manifest["embedding_model"]


def cross_encoder_reranker(model_name: str) -> Reranker:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, local_files_only=True)

    def rerank(query: str, passages: Sequence[str]) -> Sequence[float]:
        return model.predict([(query, passage) for passage in passages], show_progress_bar=False)

    return rerank


def chroma_vector_search(index_path: Path) -> VectorSearch:
    from langchain_chroma import Chroma
    from langchain_huggingface import HuggingFaceEmbeddings

    manifest = json.loads((index_path / "index_manifest.json").read_text(encoding="utf-8"))
    store = Chroma(
        collection_name=manifest["collection_name"],
        persist_directory=str(index_path),
        embedding_function=HuggingFaceEmbeddings(**embedding_options(manifest["embedding_model"])),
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

    from name_index import SchemeNameIndex

    if method in {"bm25", "vector"}:
        service._name_index = SchemeNameIndex({})
    if method == "vector":
        service._lexical_index.search = lambda terms, *, filters, limit: ()
        service._profile_index.search = lambda terms, *, filters, limit: ()
    return service


def first_rank(response, expected_ids: frozenset[str]) -> int | None:
    """Position of the first accepted scheme among the distinct schemes returned."""

    schemes = dict.fromkeys(item.scheme_id for item in response.evidence)
    return next(
        (position for position, scheme_id in enumerate(schemes, start=1) if scheme_id in expected_ids),
        None,
    )


def rank_totals(ranks: Sequence[int | None]) -> dict[str, object]:
    return {
        "cases": len(ranks),
        "found": sum(rank is not None for rank in ranks),
        "first": sum(rank == 1 for rank in ranks),
        "mrr": round(statistics.fmean(1 / rank if rank else 0.0 for rank in ranks), 3) if ranks else 0.0,
    }


def measure_paraphrases(
    service: SchemeSearchService,
    records: Sequence[SchemeRecord],
    cases: Sequence[GoldenCase],
) -> dict[str, object]:
    """Score what the chat app receives: distinct schemes at its real result limit."""

    ranks: list[int | None] = []
    misses: list[dict[str, object]] = []
    for case, resolved in zip(cases, evaluation_cases(records, cases)):
        response = service.search(case.query, filters=resolved.filters, limit=APP_RESULT_LIMIT)
        rank = first_rank(response, resolved.expected_scheme_ids)
        ranks.append(rank)
        if rank is None:
            names = list(dict.fromkeys(item.scheme_name for item in response.evidence))
            misses.append({"query": case.query, "rejected": response.rejected, "got": names[:3]})
    return {**rank_totals(ranks), "misses": misses}


def measure_unseen(
    service: SchemeSearchService,
    records: Sequence[SchemeRecord],
    question_set: dict[str, list[dict[str, object]]],
) -> dict[str, object]:
    """Score the blind set and return totals only: no query, name, id or miss."""

    questions = question_set["questions"]
    cases = [
        GoldenCase(item["query"], tuple(item["expected_scheme_names"]), item["state"])
        for item in questions
    ]
    try:
        resolved = evaluation_cases(records, cases)
    except ValueError:
        # The original message lists scheme names from the blind set.
        raise ValueError("the unseen set references unknown schemes") from None
    ranks: list[tuple[dict[str, object], int | None]] = []
    for item, case in zip(questions, resolved):
        response = service.search(case.query, filters=case.filters, limit=APP_RESULT_LIMIT)
        ranks.append((item, first_rank(response, case.expected_scheme_ids)))

    def totals(keep) -> dict[str, object]:
        return rank_totals([rank for item, rank in ranks if keep(item)])

    off_topic = question_set["off_topic"]
    return {
        "all": totals(lambda item: True),
        "english": totals(lambda item: item["language"] == "en"),
        "indian": totals(lambda item: item["language"] != "en"),
        "state_filtered": totals(lambda item: item["state"] is not None),
        "no_state_filter": totals(lambda item: item["state"] is None),
        "off_topic": {
            "cases": len(off_topic),
            "rejected": sum(
                service.search(item["query"], limit=APP_RESULT_LIMIT).rejected
                for item in off_topic
            ),
        },
    }


def measure(
    service: SchemeSearchService,
    records: Sequence[SchemeRecord],
    method: str,
    *,
    include_held_out: bool = False,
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
        "paraphrase_sets": {
            name: measure_paraphrases(service, records, cases)
            for name, cases in PARAPHRASE_SETS.items()
            if name != "held_out" or include_held_out
        },
        "hit_at_1": round(top_hits / positives, 3),
        "latency_ms": {
            "median": round(statistics.median(latencies), 1),
            "p95": round(statistics.quantiles(latencies, n=20, method="inclusive")[-1], 1),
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
        f"median={result['latency_ms']['median']}ms p95={result['latency_ms']['p95']}ms"
    )
    for miss in result["misses"]:
        print(f"    MISS {miss['query']!r} got={miss['got'][:2]}")
    for accept in result["false_accepts"]:
        print(f"    FALSE ACCEPT {accept['query']!r} got={accept['got'][:1]}")
    for name, scores in result["paraphrase_sets"].items():
        print(
            f"    paraphrase {name}: found {scores['found']}/{scores['cases']} "
            f"first {scores['first']}/{scores['cases']} mrr={scores['mrr']:.3f}"
        )
    for name, scores in result["paraphrase_sets"].items():
        if name == "held_out":
            continue
        for miss in scores["misses"]:
            print(f"    {name} MISS {miss['query']!r} got={miss['got'][:2]}")
    if "build_seconds" in result:
        print(f"    index build {result['build_seconds']}s")
    for name, scores in result.get("unseen", {}).items():
        if name == "off_topic":
            print(f"    unseen off_topic: rejected {scores['rejected']}/{scores['cases']}")
            continue
        print(
            f"    unseen {name}: found {scores['found']}/{scores['cases']} "
            f"first {scores['first']}/{scores['cases']} mrr={scores['mrr']:.3f}"
        )


def selected_methods(requested: str | None, *, has_index: bool) -> list[str]:
    if requested is None:
        return [method for method in METHODS if has_index or method not in VECTOR_METHODS]
    methods = [method.strip() for method in requested.split(",") if method.strip()]
    if not methods or set(methods) - set(METHODS):
        raise ValueError(f"methods must be among: {', '.join(METHODS)}")
    if not has_index and VECTOR_METHODS.intersection(methods):
        raise ValueError("vector and hybrid need --index")
    return methods


def result_path(name: str) -> Path:
    """First free file name for a run, so earlier records are kept."""

    stem = "retrieval-" + "".join(
        character if character.isalnum() or character in "-_." else "-" for character in name
    )
    path = RESULTS_DIRECTORY / f"{stem}.json"
    number = 2
    while path.exists():
        path = RESULTS_DIRECTORY / f"{stem}-{number}.json"
        number += 1
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, help="versioned Chroma index for vector methods")
    parser.add_argument("--record", action="store_true", help="save results under docs/evaluation")
    parser.add_argument("--only", help="run one method: bm25, bm25+names, vector, hybrid")
    parser.add_argument("--methods", help="comma separated methods to run; default all")
    parser.add_argument(
        "--label",
        help="name of this run in the file name and JSON; the method is appended when several run",
    )
    parser.add_argument(
        "--unseen",
        action="store_true",
        help="also score tests/unseen_questions.json, totals only",
    )
    parser.add_argument("--reranker", help="cross-encoder model for the hybrid method")
    parser.add_argument(
        "--held-out",
        action="store_true",
        help="also score the held-out paraphrases; leave off while tuning",
    )
    arguments = parser.parse_args()
    if arguments.only and arguments.methods:
        parser.error("use --only or --methods, not both")
    try:
        methods = selected_methods(
            arguments.only or arguments.methods, has_index=arguments.index is not None
        )
    except ValueError as error:
        parser.error(str(error))
    unseen = json.loads(UNSEEN_PATH.read_text(encoding="utf-8")) if arguments.unseen else None

    records, aliases = load_dataset()
    vector_search = None
    multilingual_vectors = False
    if arguments.index:
        index_path = arguments.index
        if not index_path.is_absolute():
            index_path = PROJECT_ROOT / index_path
        vector_search = chroma_vector_search(index_path)
        multilingual_vectors = embedding_is_multilingual(index_embedding_model(index_path))
    reranker = cross_encoder_reranker(arguments.reranker) if arguments.reranker else None

    for method in methods:
        uses_vectors = method in VECTOR_METHODS
        started = time.perf_counter()
        service = build_service(
            records,
            aliases,
            vector_search=vector_search if uses_vectors else None,
            reranker=reranker if method == "hybrid" else None,
            multilingual_vectors=multilingual_vectors,
        )
        build_seconds = round(time.perf_counter() - started, 1)
        service = configure_method(service, method)
        result = measure(service, records, method, include_held_out=arguments.held_out)
        result["build_seconds"] = build_seconds
        if arguments.label:
            result["label"] = arguments.label
        if unseen is not None:
            result["unseen"] = measure_unseen(service, records, unseen)
        print_result(result)
        if arguments.record:
            RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
            name = arguments.label or method
            if arguments.label and len(methods) > 1:
                name = f"{arguments.label}-{method}"
            with result_path(name).open("x", encoding="utf-8") as output:
                output.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
