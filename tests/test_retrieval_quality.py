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
    build_service,
    evaluation_cases,
    load_dataset,
    measure_paraphrases,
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
