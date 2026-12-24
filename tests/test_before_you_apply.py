import unittest

from before_you_apply import MAX_SECTION_CHUNKS, build_before_you_apply
from scheme_ingestion import split_text

HEADER = "Scheme Name: S\nMinistry: M\nApplicable States: All\nSection: X\n"


def chunk(section: str, text: str) -> dict[str, object]:
    return {"scheme_id": "s1", "scheme_name": "S", "section": section, "supporting_text": HEADER + text}


def quotes(group: str, text: str, section: str = "eligibility") -> list[str]:
    return [item["quote"] for item in build_before_you_apply([chunk(section, text)])[group]]


class BeforeYouApplyTests(unittest.TestCase):
    def test_another_scheme_clashes_are_quoted(self) -> None:
        for sentence in (
            "The applicant should not be receiving pension under any other social security scheme.",
            "A scholarship holder cannot hold any other scholarship or stipend.",
            "Students who are availing another similar scholarship are not eligible.",
            "The applicant must not have received a similar benefit from the State.",
            "The applicant should not be a beneficiary of any other similar pension scheme.",
            "The applicant cannot claim benefits from other marriage assistance schemes.",
            "Units which have availed subsidy under any other scheme are not eligible.",
            "Applicants receiving aid from similar government health schemes are excluded.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(quotes("cannot_combine", sentence), [sentence])

    def test_permissions_questions_and_unrelated_sentences_are_not_clashes(self) -> None:
        for sentence in (
            "The applicant can also avail benefits of any other scheme, not only this one.",
            "There is no bar on students receiving any other scholarship.",
            "Priority goes to applicants who have not received any other similar scheme.",
            "Applicants receiving other fellowships are eligible to apply provided it does not restrict them.",
            "The applicant should not be a defaulter for any other grants received.",
            "Can an applicant not receiving any other pension apply?",
            "The applicant must not be an income tax payer.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(quotes("cannot_combine", sentence), [])

    def test_the_applicants_own_time_limits_are_quoted(self) -> None:
        for sentence in (
            "The application must be submitted within one year of the marriage.",
            "The applicant should apply within 90 days after the transplantation.",
            "Claims must be submitted within 3 months from the date of the result.",
            "You must register within 30 (thirty) days of the birth.",
            "Applicants must submit the application form by 31st December.",
            "Last date of receipt of applications: 31st July",
            "All required documents must be submitted within 7 days of the online application.",
            "An applicant may submit a claim within 6 months from the end of the year.",
            "Within six months of receiving the number, the farmer must apply for the subsidy.",
            "The application must be submitted within within one year of the loan.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(quotes("deadlines", sentence, "application"), [sentence])

    def test_office_times_and_durations_are_not_deadlines(self) -> None:
        for sentence in (
            "The application is processed within 30 days.",
            "The department will verify the application within 15 days.",
            "LIC shall settle the claim within one month of receipt of the claim.",
            "After receipt of the application, the AFO shall submit it to the DFO within 15 days.",
            "The utilisation certificate must be submitted within 3 months.",
            "The loan must be repaid within 5 years.",
            "The scheme is implemented for a period of 5 years.",
        ):
            with self.subTest(sentence=sentence):
                self.assertEqual(quotes("deadlines", sentence, "application"), [])

    def test_sentences_cut_by_chunk_edges_are_rejoined_once(self) -> None:
        sentences = [f"Rule {number}: workers in group {number} are not eligible for this aid." for number in range(40)]
        chunks = split_text("\n".join(sentences), chunk_size=200, chunk_overlap=60)
        card = build_before_you_apply([chunk("exclusions", part) for part in chunks])
        self.assertEqual([item["quote"] for item in card["cannot_apply"]], sentences[:5])
        self.assertIn("cannot_apply", card["incomplete"])

    def test_a_section_over_the_load_limit_drops_its_cut_last_line(self) -> None:
        parts = [chunk("exclusions", f"Group {number} people are excluded.") for number in range(MAX_SECTION_CHUNKS - 1)]
        card = build_before_you_apply([*parts, chunk("exclusions", "Group of people who are")])
        self.assertNotIn("Group of people who are", [item["quote"] for item in card["cannot_apply"]])

    def test_faq_answers_count_and_their_questions_do_not(self) -> None:
        faqs = (
            "Q: Can one not receiving any other pension apply within 30 days?\n"
            "A: No, you must not be receiving any other pension."
        )
        self.assertEqual(quotes("cannot_combine", faqs, "faqs"), ["No, you must not be receiving any other pension."])
        self.assertEqual(quotes("deadlines", faqs, "faqs"), [])

    def test_na_exclusions_long_quotes_and_documents(self) -> None:
        self.assertEqual(quotes("cannot_apply", "N/A", "exclusions"), [])
        long_line = "Those " + "very " * 70 + "rich are not eligible."
        card = build_before_you_apply([chunk("exclusions", long_line)], [f"Proof {n}" for n in range(30)])
        self.assertEqual(card["cannot_apply"], [])
        self.assertEqual(len(card["documents"]), 25)
        self.assertEqual(card["incomplete"], ["cannot_apply", "documents"])
        self.assertIsNone(build_before_you_apply([]))


if __name__ == "__main__":
    unittest.main()
