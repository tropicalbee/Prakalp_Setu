import unittest

from api_contracts import SupportedLocale
from eligibility import assess_eligibility, extract_profile_facts


def evidence(
    text: str,
    *,
    states: list[str] | None = None,
) -> list[dict[str, object]]:
    return [
        {
            "scheme_id": "scheme-1",
            "scheme_name": "Example Scheme",
            "section": "eligibility",
            "supporting_text": text,
            "source_url": "https://example.gov/scheme",
            "source_status": "verified",
            "applicable_states": states or ["All"],
        }
    ]


class ProfileFactTests(unittest.TestCase):
    def test_bengali_and_banglish_student_negations_are_preserved(self) -> None:
        for message in ("ami student noi", "আমি ছাত্রী নই"):
            with self.subTest(message=message):
                facts = extract_profile_facts([message], run_id="student-negation")
                self.assertEqual(len(facts), 1)
                self.assertFalse(facts[0].value)
                self.assertEqual(facts[0].status, "user_asserted")

    def test_extracts_only_explicit_profile_assertions(self) -> None:
        facts = extract_profile_facts(
            [
                "I am 24 years old, I am a student, and my annual family income is 2 lakh.",
                "I live in Maharashtra.",
            ],
            run_id="run-1",
        )
        values = {fact.key: fact.value for fact in facts}

        self.assertEqual(values["age_years"], 24)
        self.assertEqual(values["annual_household_income"], 200_000)
        self.assertEqual(values["state"], "Maharashtra")
        self.assertIs(values["is_student"], True)

    def test_scheme_search_text_is_not_mistaken_for_a_user_fact(self) -> None:
        facts = extract_profile_facts(
            ["Show scholarships for students in Maharashtra."],
            run_id="run-1",
        )

        self.assertEqual(facts, ())

    def test_direct_answer_resolves_the_pending_fact(self) -> None:
        facts = extract_profile_facts(
            ["25"],
            run_id="run-2",
            pending_fact="age_years",
        )

        self.assertEqual(facts[0].key, "age_years")
        self.assertEqual(facts[0].value, 25)

    def test_direct_answers_accept_native_state_names_and_digits(self) -> None:
        state_facts = extract_profile_facts(
            ["महाराष्ट्र"],
            run_id="run-native-state",
            pending_fact="state",
        )
        income_facts = extract_profile_facts(
            ["२०००००"],
            run_id="run-native-income",
            pending_fact="annual_household_income",
        )

        self.assertEqual(state_facts[0].value, "Maharashtra")
        self.assertEqual(income_facts[0].value, 200_000)

    def test_contradictory_facts_are_not_silently_resolved(self) -> None:
        facts = extract_profile_facts(
            ["I am 20 years old.", "My age is 40 years."],
            run_id="run-3",
        )

        self.assertIsNone(facts[0].value)
        self.assertEqual(facts[0].status, "contradictory")


class EligibilityAssessmentTests(unittest.TestCase):
    def test_residence_and_unparsed_conditions_do_not_imply_possible_eligibility(self) -> None:
        facts = extract_profile_facts(["I live in West Bengal."], run_id="residence-only")
        result = assess_eligibility(
            evidence("The applicant must own an eligible textile enterprise.", states=["West Bengal"]),
            facts,
            locale=SupportedLocale.ENGLISH,
        )

        self.assertEqual(result.level, "unknown")
        self.assertIn("met", [criterion.status for criterion in result.criteria])

    def test_one_question_contract_is_preserved_for_every_locale(self) -> None:
        for locale in SupportedLocale:
            with self.subTest(locale=locale):
                result = assess_eligibility(
                    evidence(
                        "The age of the applicant must be at least 18 years.",
                        states=["Maharashtra"],
                    ),
                    (),
                    locale=locale,
                )

                self.assertEqual(result.missing_fact, "state")
                self.assertIsNotNone(result.next_question)
                self.assertEqual((result.next_question or "").count("?"), 1)

    def test_asks_only_highest_priority_missing_question(self) -> None:
        result = assess_eligibility(
            evidence(
                "The age of the applicant must be between 18 and 55 years.\n"
                "Annual family income must not exceed ₹ 2.50 lakh per annum.",
                states=["Karnataka"],
            ),
            (),
            locale=SupportedLocale.ENGLISH,
        )

        self.assertEqual(result.level, "unknown")
        self.assertEqual(result.missing_fact, "state")
        self.assertEqual(result.next_question, "Which state or union territory do you live in?")
        self.assertEqual(result.next_question.count("?"), 1)

    def test_returns_unlikely_when_an_explicit_criterion_is_not_met(self) -> None:
        facts = extract_profile_facts(
            ["I am 17 years old."],
            run_id="run-4",
        )
        result = assess_eligibility(
            evidence("The age of the applicant must be at least 18 years."),
            facts,
            locale=SupportedLocale.ENGLISH,
        )

        self.assertEqual(result.level, "unlikely")
        self.assertEqual(result.criteria[0].status, "not_met")
        self.assertIn("at least 18", result.criteria[0].explanation)

    def test_returns_likely_only_when_every_normalized_criterion_is_met(self) -> None:
        facts = extract_profile_facts(
            ["I am 25 years old."],
            run_id="run-5",
        )
        result = assess_eligibility(
            evidence("The age of the applicant must be between 18 and 55 years."),
            facts,
            locale=SupportedLocale.ENGLISH,
        )

        self.assertEqual(result.level, "likely")
        self.assertEqual(
            [criterion.status for criterion in result.criteria],
            ["met", "met"],
        )

    def test_unparsed_official_condition_prevents_false_likely_result(self) -> None:
        facts = extract_profile_facts(
            ["I am 25 years old."],
            run_id="run-6",
        )
        result = assess_eligibility(
            evidence(
                "The age of the applicant must be between 18 and 55 years.\n"
                "The applicant must have completed the approved training course."
            ),
            facts,
            locale=SupportedLocale.ENGLISH,
        )

        self.assertEqual(result.level, "possible")
        self.assertEqual(result.criteria[-1].operator, "manual_review")
        self.assertEqual(result.criteria[-1].status, "unknown")

    def test_unverified_source_never_produces_likely_guidance(self) -> None:
        facts = extract_profile_facts(["I am 25 years old."], run_id="run-7")
        unverified = evidence("The age of the applicant must be at least 18 years.")
        unverified[0]["source_status"] = "unverified"
        unverified[0]["source_url"] = None

        result = assess_eligibility(
            unverified,
            facts,
            locale=SupportedLocale.ENGLISH,
        )

        self.assertEqual(result.level, "possible")
        self.assertEqual(result.criteria[-1].operator, "source_verification")


if __name__ == "__main__":
    unittest.main()
