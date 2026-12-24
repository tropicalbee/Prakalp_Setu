import json
import unittest

from eligibility import assess_eligibility, extract_profile_facts
from api_contracts import SupportedLocale
from evaluate_retrieval_quality import (
    GOLDEN_CASES,
    MISSPELLED_NAME_CASES,
    NAMED_SCHEME_CASES,
    OUT_OF_SCOPE_CASES,
    PARAPHRASE_DEV_CASES,
    RESULTS_DIRECTORY,
    UNSEEN_PATH,
    build_service,
    evaluation_cases,
    load_dataset,
    measure_paraphrases,
    measure_unseen,
    result_path,
    selected_methods,
)
from retrieval import LexicalIndex, evaluate_retrieval
from scheme_ingestion import build_chunks


class RealDatasetRetrievalTests(unittest.TestCase):
    """Quality gates on the shipped data; lexical only, so CI needs no index."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.records, cls.aliases = load_dataset()
        cls.service = build_service(cls.records, cls.aliases)

    def evaluate(self, cases):
        return evaluate_retrieval(self.service, evaluation_cases(self.records, cases), limit=10)

    def test_bm25_uses_real_term_frequency(self) -> None:
        postings = self.service._lexical_index._postings
        self.assertGreater(max(count for _, count in postings["scholarship"]), 1)

    def test_scheme_names_rank_first(self) -> None:
        evaluation = self.evaluate(NAMED_SCHEME_CASES)
        self.assertEqual(evaluation.recall_at_limit, 1.0)
        self.assertGreaterEqual(evaluation.mean_reciprocal_rank, 0.95)

    def test_overall_quality_gate(self) -> None:
        evaluation = self.evaluate(GOLDEN_CASES)
        self.assertGreaterEqual(evaluation.recall_at_limit, 0.75)
        self.assertGreaterEqual(evaluation.mean_reciprocal_rank, 0.75)

    def test_paraphrases_reach_the_app_result_limit(self) -> None:
        scores = measure_paraphrases(self.service, self.records, PARAPHRASE_DEV_CASES)
        self.assertGreaterEqual(scores["found"], 11)

    def test_most_unrelated_queries_are_rejected(self) -> None:
        self.assertGreaterEqual(self.evaluate(OUT_OF_SCOPE_CASES).rejection_accuracy, 0.6)

    def test_plain_scheme_names_are_recognised(self) -> None:
        for message in ("PM Kisan", "Ayushman Bharat", "Kanyashree", "Atal Pension Yojana"):
            with self.subTest(message=message):
                self.assertIsNotNone(self.service.scheme_name_match(message))

    def test_general_questions_do_not_look_like_scheme_names(self) -> None:
        for message in (
            "what is the capital of France",
            "write a poem about the rain",
            "capital of india",
            "good morning",
            "how to bake a cake",
        ):
            with self.subTest(message=message):
                self.assertIsNone(self.service.scheme_name_match(message))

    def test_common_words_never_reach_the_trigram_fallback(self) -> None:
        for message in ("old age pension", "widow pension", "kisan credit card"):
            with self.subTest(message=message):
                self.assertEqual(self.service._name_index._misspelled_matches(message), [])

    def test_misspelled_scheme_names_are_found(self) -> None:
        scores = measure_paraphrases(self.service, self.records, MISSPELLED_NAME_CASES)
        self.assertEqual(scores["found"], 14)
        self.assertGreaterEqual(scores["first"], 12)

    def test_unseen_question_set_is_well_formed(self) -> None:
        # Failure messages carry counts only, so the set stays blind.
        data = json.loads(UNSEEN_PATH.read_text(encoding="utf-8"))
        self.assertIsInstance(data["seed"], int)
        questions, off_topic = data["questions"], data["off_topic"]
        self.assertEqual(len(questions), 60)
        self.assertEqual(len(off_topic), 15)
        indian = ["as", "bn", "gu", "hi", "ml", "mr", "or", "pa", "ta", "te"]
        languages = [item["language"] for item in questions]
        self.assertEqual(languages.count("en"), 40)
        self.assertEqual(sorted(code for code in languages if code != "en"), sorted(indian * 2))
        self.assertEqual(sum(item["language"] == "en" for item in off_topic), 8)
        ids = [item["id"] for item in questions + off_topic]
        self.assertEqual(len(set(ids)), len(ids))
        names = {record.name for record in self.records}
        states = {state for record in self.records for state in record.states}
        malformed = sum(
            not item["query"].strip()
            or not item["topic"]
            or not (item["state"] is None or item["state"] in states)
            or not item["expected_scheme_names"]
            or not names.issuperset(item["expected_scheme_names"])
            for item in questions
        )
        self.assertEqual(malformed, 0)

    def test_unseen_scores_are_totals_only(self) -> None:
        question_set = {
            "questions": [
                {
                    "id": "x1",
                    "language": "en",
                    "query": "Atal Pension Yojana",
                    "state": None,
                    "expected_scheme_names": ["Atal Pension Yojana"],
                }
            ],
            "off_topic": [{"id": "x2", "language": "en", "query": "xylophonic quasars"}],
        }
        scores = measure_unseen(self.service, self.records, question_set)
        self.assertEqual(scores["english"], {"cases": 1, "found": 1, "first": 1, "mrr": 1.0})
        self.assertEqual(scores["indian"]["cases"], 0)
        self.assertEqual(scores["off_topic"], {"cases": 1, "rejected": 1})
        self.assertNotIn("Pension", json.dumps(scores))

    def test_recording_never_reuses_an_existing_file(self) -> None:
        self.assertTrue((RESULTS_DIRECTORY / "retrieval-bm25.json").exists())
        self.assertFalse(result_path("bm25").exists())

    def test_method_selection(self) -> None:
        self.assertEqual(selected_methods(None, has_index=False), ["bm25", "bm25+names"])
        self.assertEqual(selected_methods("hybrid,bm25+names", has_index=True), ["hybrid", "bm25+names"])
        for requested in ("hybrid", "bm52"):
            with self.assertRaises(ValueError):
                selected_methods(requested, has_index=False)

    def test_every_eligibility_section_can_be_assessed(self) -> None:
        facts = extract_profile_facts(["I am 25"], run_id="dataset-scan")
        chunks = build_chunks(self.records, scheme_id_aliases=self.aliases)
        for chunk in chunks:
            if chunk.metadata["section"] != "eligibility":
                continue
            assess_eligibility(
                [
                    {
                        "scheme_id": chunk.metadata["scheme_id"],
                        "scheme_name": chunk.metadata["name"],
                        "section": "eligibility",
                        "supporting_text": chunk.page_content,
                        "applicable_states": json.loads(str(chunk.metadata["states"])),
                    }
                ],
                facts,
                locale=SupportedLocale.ENGLISH,
            )


class LexicalIndexTests(unittest.TestCase):
    def test_lexical_index_requires_chunks(self) -> None:
        with self.assertRaises(ValueError):
            LexicalIndex(())


if __name__ == "__main__":
    unittest.main()
