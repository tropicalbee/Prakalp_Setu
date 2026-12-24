import unittest

from api_contracts import SupportedLocale
from eligibility import (
    _applicant_age_bounds,
    assess_eligibility,
    extract_profile_facts,
)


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


def facts_of(message: str, pending: str | None = None, existing=()) -> dict[str, object]:
    facts = extract_profile_facts(
        [message], run_id="t", pending_fact=pending, existing_facts=existing
    )
    return {
        fact.key: fact.value if fact.status == "user_asserted" else "contradictory"
        for fact in facts
    }


def assess(text: str, *, age: int | None = None, exclusions: str | None = None, **options):
    items = evidence(text)
    if exclusions is not None:
        items.append({**items[0], "section": "exclusions", "supporting_text": exclusions})
    facts = extract_profile_facts([f"I am {age}"], run_id="t") if age else ()
    options.setdefault("locale", SupportedLocale.ENGLISH)
    return assess_eligibility(items, facts, **options)


def bounds(result, key: str = "age_years") -> dict[str, object]:
    return {c.operator: c.expected for c in result.criteria if c.fact_key == key}


class FactSafetyTests(unittest.TestCase):
    def check(self, cases, pending: str | None = None) -> None:
        for message, expected in cases:
            with self.subTest(message=message, pending=pending):
                self.assertEqual(facts_of(message, pending), expected)

    def test_messages_that_state_no_fact(self) -> None:
        self.check((message, {}) for message in (
            "मैं काम करने में असमर्थ हूँ",
            "আমি কাজ করতে অসমর্থ",
            "मुझे असमानता के बारे में बताओ",
            "Tell me about the Kashmir handloom scheme",
            "Is the Bengal scheme good?",
            "I do not live in Bihar",
            "I am 12 pass",
            "10th pass",
            "12th standard",
            "I am 2 lakh in debt",
            "I am 5 feet",
            "my son age 5 needs a scholarship",
            "My wife is pregnant, age 24",
            "मैं किसान की बेटी हूँ",
        ))

    def test_residence_cues_give_the_state(self) -> None:
        self.check((message, {"state": state}) for message, state in (
            ("I moved from Kerala and now live in Goa", "Goa"),
            ("My father is 65 and needs pension. I live in Bihar", "Bihar"),
            ("मैं बिहार में रहता हूँ", "Bihar"),
            ("मैं बिहार से हूँ", "Bihar"),
            ("আমি বিহারে থাকি", "Bihar"),
            ("আমি কেরলে থাকি", "Kerala"),
            ("நான் கேரளாவில் வசிக்கிறேன்", "Kerala"),
            ("ഞാൻ കേരളത്തിൽ താമസിക്കുന്നു", "Kerala"),
            ("मी महाराष्ट्रात राहतो", "Maharashtra"),
            ("నేను తెలంగాణలో నివసిస్తున్నాను", "Telangana"),
            ("હું ગુજરાતમાં રહું છું", "Gujarat"),
            ("ਮੈਂ ਪੰਜਾਬ ਵਿੱਚ ਰਹਿੰਦਾ ਹਾਂ", "Punjab"),
            ("ମୁଁ ଓଡ଼ିଶାରେ ରହେ", "Odisha"),
            ("মই অসমত থাকোঁ", "Assam"),
        ))

    def test_direct_state_answers(self) -> None:
        self.check(
            (("What is the Bihar Student Credit Card Scheme?", {}),
             ("Bihar", {"state": "Bihar"}),
             ("I live in Bihar", {"state": "Bihar"}),
             ("I'm from Patna, Bihar", {"state": "Bihar"}),
             ("WB", {"state": "West Bengal"})),
            "state",
        )

    def test_direct_age_answers(self) -> None:
        self.check(
            (("12 pass", {}), ("born in 1980", {}), ("21", {"age_years": 21}),
             ("21 साल", {"age_years": 21}), ("I'm 21", {"age_years": 21})),
            "age_years",
        )

    def test_income_units(self) -> None:
        self.check(
            tuple((message, {"annual_household_income": value}) for message, value in (
                ("20000 per month", 240_000),
                ("२०००० महीना", 240_000),
                ("মাসে 15000", 180_000),
                ("2.5 lakh", 250_000),
                ("0", 0),
            )) + (("2.5", {}), ("20", {}), ("about 15-20 thousand monthly", {}), ("2 lakh or less", {}),
                  ("between 1 and 2 lakh", {}), ("under 90000", {})),
            "annual_household_income",
        )
        self.check((("My family income is 20000 per month", {"annual_household_income": 240_000}),
                    ("My monthly family income is 20000 per month", {"annual_household_income": 240_000})))

    def test_volunteered_indian_language_facts(self) -> None:
        self.check(
            tuple((message, {"age_years": 45}) for message in (
                "मेरी उम्र 45 साल है", "আমার বয়স ৪৫", "என் வயது 45",
            ))
            + tuple((message, {"is_farmer": True}) for message in (
                "मैं किसान हूँ", "আমি একজন কৃষক", "நான் ஒரு விவசாயி", "నేను రైతును",
                "मी शेतकरी आहे", "હું ખેડૂત છું", "ഞാൻ ഒരു കർഷകനാണ്", "ਮੈਂ ਕਿਸਾਨ ਹਾਂ",
                "ମୁଁ ଜଣେ କୃଷକ", "মই কৃষক",
            ))
            + (
                ("मैं छात्र हूँ", {"is_student": True}),
                ("मैं महिला हूँ", {"is_woman": True}),
                ("मैं किसान नहीं हूँ", {"is_farmer": False}),
                ("నేను రైతును కాదు", {"is_farmer": False}),
                ("ഞാൻ കർഷകനല്ല", {"is_farmer": False}),
                ("I am a college student", {"is_student": True}),
                ("I am a small farmer from Bihar", {"is_farmer": True, "state": "Bihar"}),
                ("I am a poor farmer from Bihar", {"is_farmer": True, "state": "Bihar"}),
                ("I am a widow", {"is_woman": True}),
            )
        )

    def test_correction_cue_replaces_and_other_conflicts_do_not(self) -> None:
        old = [{"key": "age_years", "value": 20, "status": "user_asserted"}]
        self.assertEqual(facts_of("Sorry, I am 30", existing=old), {"age_years": 30})
        self.assertEqual(facts_of("I am 30", existing=old), {"age_years": "contradictory"})
        self.assertEqual(facts_of("30", "age_years", old), {"age_years": 30})


    def test_general_phrasings(self) -> None:
        self.check((
            ("मेरे परिवार की सालाना आमदनी ढाई लाख है", {"annual_household_income": 250_000}),
            ("நமது குடும்ப வருமானம் ஒன்றரை லட்சம்", {"annual_household_income": 150_000}),
            ("I'm a 45-year-old farmer", {"age_years": 45, "is_farmer": True}),
            ("I am forty-one years old", {"age_years": 41}),
            ("I am in class 9", {"is_student": True}),
            ("I am a 12th pass student", {"is_student": True}),
            ("My age is not 30 but 31", {"age_years": 31}),
            ("I have 45% disability", {"has_disability": True, "disability_percentage": 45}),
        ))

    def test_general_phrasings_that_stay_unknown(self) -> None:
        self.check((message, {}) for message in (
            "My son is in class 9",
            "I am one of five",
            "My brother has 50% disability",
            "I am not 30",
            "मेरे परिवार की वार्षिक आय 2 लाख से कम है",
            "क्या वार्षिक आय 2 लाख होनी चाहिए?",
            "मेरे बेटे की मासिक आय 9000 है",
            "मेरी आयु 2 लाख",
        ))
        self.assertEqual(facts_of("not 30", "age_years"), {})
        self.assertEqual(facts_of("class 9", "is_student"), {"is_student": True})


class RuleSafetyTests(unittest.TestCase):
    def test_age_wordings(self) -> None:
        cases = {
            "The applicant should not have completed the age of 60 years.": (None, 59),
            "The applicant has not yet attained 60 years of age.": (None, 59),
            "The applicant should be completed 18 years of age, but not completed 60 years of age.": (18, 59),
            "The applicant’s age should not be less than 18 years old or more than 50 years of age.": (18, 50),
            "The applicant should not be 60 years of age or above.": (None, None),
            "The applicant must be a widow in the age group of 40-79 years.": (40, 79),
            "The bride's age should be above 18 years and the groom's age should be above 21 years.": (None, None),
            "The deceased should have completed the age of 18 years.": (None, None),
            "Class 1 and 2: Maximum age 6 to 8 years": (None, None),
            "Graduate and postgraduate: Maximum age 18 to 25 years": (None, None),
            "In the case of music artist, the age should be above 16 years.": (None, None),
        }
        for clause, expected in cases.items():
            with self.subTest(clause=clause):
                self.assertEqual(_applicant_age_bounds(clause), expected)

    def test_conflicting_limits_use_the_loosest_without_asking_again(self) -> None:
        text = (
            "The applicant should be at least 18 years of age.\n"
            "The applicant should be at least 60 years of age."
        )
        self.assertEqual(bounds(assess(text)), {"gte": 18})
        self.assertEqual(assess(text, age=17).level, "unlikely")
        inside = assess(text, age=30)
        self.assertEqual(bounds(inside), {})
        self.assertNotEqual(inside.level, "likely")
        self.assertIsNone(inside.missing_fact)

    def test_contradicting_limits_never_rule_anyone_out(self) -> None:
        result = assess(
            "The applicant should be at least 60 years of age.\n"
            "The age of the applicant should not exceed 55 years.",
            age=58,
        )
        self.assertEqual(bounds(result), {})
        self.assertNotEqual(result.level, "unlikely")

    def test_exclusions_block_likely_and_add_only_unambiguous_rules(self) -> None:
        rule = "The age of the applicant must be at least 18 years."
        for text, expected in (
            ("Government employees.", {"gte": 18}),
            ("Applicants above 60 years of age are not eligible", {"gte": 18, "lte": 60}),
            ("Applicants 60 years and above are not eligible.", {"gte": 18, "lte": 59}),
            ("The children above the age of 6 years are not eligible.", {"gte": 18}),
        ):
            with self.subTest(text=text):
                result = assess(rule, age=25, exclusions=text)
                self.assertNotEqual(result.level, "likely")
                self.assertEqual(bounds(result), expected)
                self.assertIn(text, [c.evidence for c in result.criteria if c.operator == "exclusion"])
        for empty in ("NA", "N/A", "None", "Nil", "Not applicable", "-"):
            with self.subTest(empty=empty):
                self.assertEqual(assess(rule, age=25, exclusions=empty).level, "likely")

    def test_declined_fact_is_skipped(self) -> None:
        items = evidence("The age of the applicant must be at least 18 years.", states=["Goa"])
        result = assess_eligibility(
            items, (), locale=SupportedLocale.ENGLISH, declined_facts=frozenset({"state"})
        )
        self.assertEqual(result.missing_fact, "age_years")

    def test_explanations_and_disclaimer_are_localized(self) -> None:
        text = "The applicant must be a farmer.\nThe applicant must own a textile unit."
        english = assess(text, exclusions="Government employees.")
        for locale in SupportedLocale:
            if locale is SupportedLocale.ENGLISH:
                continue
            with self.subTest(locale=locale):
                result = assess(text, exclusions="Government employees.", locale=locale)
                self.assertNotEqual(result.disclaimer, english.disclaimer)
                for ours, theirs in zip(result.criteria, english.criteria):
                    self.assertNotEqual(ours.explanation, theirs.explanation)


if __name__ == "__main__":
    unittest.main()
