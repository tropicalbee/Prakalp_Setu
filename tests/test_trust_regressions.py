import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from langchain_core.messages import AIMessage

from api_contracts import SupportedLocale, localized_status, source_excerpt
from application_assistance import build_application_checklist
from conversation_state import ConversationStore, SqliteCheckpointSaver, SqliteDatabase
from eligibility import (
    assess_eligibility,
    extract_profile_facts,
    figures_in_text,
    normalized_fact_value,
    profile_question,
)
from grounding import unsupported_figures, written_in_locale
from orchestration import MAX_TRACE_ENTRIES, BoundedOrchestrator
from prompts import bounded_evidence_json, understanding_from_text
from provider_io import ProviderIOSettings
from retrieval import (
    RetrievalEvidence,
    SchemeNameIndex,
    SearchResponse,
    _canonical_term,
    query_terms,
)
from scheme_ingestion import plain_scheme_text, select_runtime_index_path


def evidence(text: str, *, scheme_id: str = "scheme-a", section: str = "eligibility") -> RetrievalEvidence:
    return RetrievalEvidence(
        scheme_id=scheme_id,
        scheme_name=f"Scheme {scheme_id}",
        section=section,
        supporting_text=text,
        source_url="",
        last_verified_at="",
        publication_status="unknown",
        source_status="unverified",
        applicable_states=("All",),
        categories=("Education",),
        lexical_score=0.5,
        vector_score=0.5,
        reranker_score=0.5,
    )


class Search:
    def __init__(self, *items: RetrievalEvidence, sections: dict[str, tuple] | None = None) -> None:
        self.items = items
        self.sections = sections or {}
        self.calls: list[str] = []

    def search(self, query: str, *, filters=None) -> SearchResponse:
        del filters
        self.calls.append(query)
        return SearchResponse(query, (), self.items, False, None, False)

    def scheme_evidence(self, scheme_id: str, *, sections, per_section: int = 3):
        del sections, per_section
        return self.sections.get(scheme_id, ())


class Model:
    def __init__(self, response: str = "Scheme scheme-a may help you.") -> None:
        self.response = response
        self.calls = 0

    async def ainvoke(self, messages):
        del messages
        self.calls += 1
        if isinstance(self.response, Exception):
            raise self.response
        return AIMessage(content=self.response)


def run(orchestrator: BoundedOrchestrator, message: str, *, locale=SupportedLocale.ENGLISH, config=None):
    state = orchestrator.initial_state(message=message, locale=locale, run_id=f"run-{abs(hash(message))}")
    return asyncio.run(orchestrator.graph.ainvoke(state, **({"config": config} if config else {})))


def rule_for(clause: str, age: int = 25):
    facts = extract_profile_facts([f"I am {age}"], run_id="rule")
    return assess_eligibility(
        [{"scheme_id": "s", "scheme_name": "S", "section": "eligibility", "supporting_text": clause}],
        facts,
        locale=SupportedLocale.ENGLISH,
    )


class EligibilityParsingTests(unittest.TestCase):
    def test_age_maximum_without_a_number_no_longer_crashes(self) -> None:
        assessment = rule_for("The maximum age limit is decided by the department every year.")
        self.assertEqual(assessment.level, "unknown")

    def test_common_age_wordings_become_rules(self) -> None:
        cases = {
            "The applicant should be between 18 and 40 years of age.": (18, 40),
            "The applicant's age should be 18 years or above.": (18, None),
            "The applicant must be above 60 years of age.": (60, None),
            "The applicant should have completed the age of 21 years.": (21, None),
            "The age of the applicant should not exceed 35 years.": (None, 35),
        }
        for clause, (minimum, maximum) in cases.items():
            with self.subTest(clause=clause):
                criteria = rule_for(clause).criteria
                self.assertEqual(
                    minimum,
                    next((c.expected for c in criteria if c.operator == "gte"), None),
                )
                self.assertEqual(
                    maximum,
                    next((c.expected for c in criteria if c.operator == "lte"), None),
                )

    def test_a_childs_age_is_not_read_as_the_applicants(self) -> None:
        assessment = rule_for("The applicant must be caring for a child aged between 0 to 18 years.", age=40)
        self.assertNotEqual(assessment.level, "unlikely")
        self.assertFalse([c for c in assessment.criteria if c.fact_key == "age_years"])

    def test_residence_duration_is_not_read_as_age(self) -> None:
        assessment = rule_for("The applicant should be a resident of Puducherry for at least 5 years.")
        self.assertFalse([c for c in assessment.criteria if c.fact_key == "age_years"])

    def test_money_is_not_read_as_a_minimum_age(self) -> None:
        assessment = rule_for("The loan amount should not be less than 180000 rupees.")
        self.assertFalse([c for c in assessment.criteria if c.fact_key == "age_years"])

    def test_financial_year_is_not_read_as_an_income_limit(self) -> None:
        assessment = rule_for("Annual income for 2023-24 must be below Rs. 2,50,000 per annum.")
        limits = [c.expected for c in assessment.criteria if c.fact_key == "annual_household_income"]
        self.assertEqual(limits, [250_000])

    def test_malformed_income_does_not_crash(self) -> None:
        facts = extract_profile_facts(["my family income is 1.5.2"], run_id="bad-number")
        self.assertEqual(facts, ())

    def test_pending_answers_work_with_words_around_the_number(self) -> None:
        for message in ("21 साल", "২১ বছর", "I am twenty one, so 21"):
            with self.subTest(message=message):
                facts = extract_profile_facts([message], run_id="age", pending_fact="age_years")
                self.assertEqual(facts[0].value, 21)

    def test_income_units_in_indian_languages(self) -> None:
        for message, expected in (("2 लाख", 200_000), ("৩ লাখ", 300_000), ("50 हजार", 50_000)):
            with self.subTest(message=message):
                facts = extract_profile_facts(
                    [message], run_id="income", pending_fact="annual_household_income",
                )
                self.assertEqual(facts[0].value, expected)

    def test_states_are_recognised_across_languages(self) -> None:
        for message, expected in (
            ("केरल", "Kerala"),
            ("पश्चिम बंगाल", "West Bengal"),
            ("তমিলনাড়ু", None),
            ("கேரளா", "Kerala"),
            ("WB", "West Bengal"),
            ("up", "Uttar Pradesh"),
        ):
            with self.subTest(message=message):
                facts = extract_profile_facts([message], run_id="state", pending_fact="state")
                self.assertEqual(facts[0].value if facts else None, expected)

    def test_abbreviations_only_count_as_a_direct_answer(self) -> None:
        self.assertEqual(extract_profile_facts(["what's up"], run_id="state"), ())

    def test_boolean_questions_are_fully_translated(self) -> None:
        self.assertIn("किसान", profile_question(SupportedLocale.HINDI, "is_farmer"))
        self.assertNotIn("farmer", profile_question(SupportedLocale.HINDI, "is_farmer"))

    def test_model_supplied_facts_are_validated(self) -> None:
        self.assertEqual(normalized_fact_value("state", "kerala"), "Kerala")
        self.assertIsNone(normalized_fact_value("state", "Atlantis"))
        self.assertIsNone(normalized_fact_value("age_years", 400))
        self.assertIsNone(normalized_fact_value("age_years", True))
        self.assertIsNone(normalized_fact_value("is_student", "yes"))
        self.assertEqual(normalized_fact_value("is_student", True), True)


class GroundingTests(unittest.TestCase):
    def test_figures_compare_across_number_formats(self) -> None:
        self.assertIn(200_000.0, figures_in_text("up to Rs. 2,00,000/- a year"))
        self.assertIn(200_000.0, figures_in_text("up to 2 lakh a year"))
        self.assertIn(6_000.0, figures_in_text("six thousand rupees"))
        self.assertIn(21.0, figures_in_text("वय २१"))

    def test_invented_amount_is_flagged(self) -> None:
        self.assertEqual(
            unsupported_figures("You get ₹9,000 a year.", ("The benefit is ₹6,000 a year.",)),
            frozenset({9000.0}),
        )

    def test_supported_amount_and_small_counts_pass(self) -> None:
        self.assertEqual(
            unsupported_figures("You get 2 lakh in 3 instalments.", ("Rs. 2,00,000 is paid.",)),
            frozenset(),
        )

    def test_unsupported_figure_never_reaches_the_citizen(self) -> None:
        search = Search(evidence("The benefit is Rs. 6,000.", section="benefits"))
        orchestrator = BoundedOrchestrator(Model("Scheme gives Rs. 99,000 every year."), search)

        result = run(orchestrator, "Explain the student scholarship")

        self.assertNotIn("99,000", result["response_text"])
        self.assertIn("Scheme scheme-a", result["response_text"])
        self.assertEqual(result["trace"][-1]["outcome"], "unsupported_figures")
        self.assertTrue(result["evidence"])

    def test_model_failure_still_returns_the_evidence(self) -> None:
        search = Search(evidence("The benefit is Rs. 6,000.", section="benefits"))
        orchestrator = BoundedOrchestrator(Model(RuntimeError("provider down")), search)

        result = run(orchestrator, "Explain the student scholarship", locale=SupportedLocale.HINDI)

        self.assertIn("Scheme scheme-a", result["response_text"])
        self.assertIn("स्रोत", result["response_text"])
        self.assertEqual(result["trace"][-1]["outcome"], "model_unavailable")


class NumberClaimTests(unittest.TestCase):
    SOURCE = (
        "Rs. 6000 per annum per family, paid in three equal installments of Rs. 2000 each, "
        "every four months."
    )

    def test_correct_answers_are_not_rejected(self) -> None:
        for answer in (
            "\u20b96,000 per year in three instalments of \u20b92,000.",
            "You get \u20b96,000 a year as \u20b92,000 per instalment.",
            "\u20b92,000 is paid every four months, \u20b96,000 in a year.",
            "आपको हर साल \u20b96,000 मिलते हैं, \u20b92,000 की तीन किस्तों में।",
            "हर चार महीने में \u20b92,000 मिलते हैं।",
            "আপনি বছরে \u20b96,000 পাবেন, \u20b92,000 করে তিনটি কিস্তিতে।",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(unsupported_figures(answer, (self.SOURCE,)), frozenset())

    def test_wrong_periods_and_small_claims_are_rejected(self) -> None:
        for answer, figure in (
            ("You get 2,000 a year.", 2000.0),
            ("You get \u20b92,000 every month.", 2000.0),
            ("It is a loan at 4% interest.", 4.0),
            ("It runs for nine years.", 9.0),
            ("आपको 5 साल तक मिलेगा।", 5.0),
            ("You get \u20b95.", 5.0),
        ):
            with self.subTest(answer=answer):
                self.assertIn(figure, unsupported_figures(answer, (self.SOURCE,)))

    def test_a_figure_needs_the_same_kind_of_unit(self) -> None:
        source = ("Interest is 7 per cent. A loan of \u20b92 lakh for 5 years, "
                  "paid every four months to 40 families.")
        for answer in (
            "Interest is 7% on \u20b92,00,000.",
            "ब्याज 7 प्रतिशत है और कर्ज़ 2 लाख रुपये का है।",
            "সুদ ৭ শতাংশ, ঋণ ২ লক্ষ টাকা।",
            "শতকরা ৭ সুদ।",
            "It runs for 5 years and reaches 40 families.",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(unsupported_figures(answer, (source,)), frozenset())
        for answer, figure in (
            ("Interest is 4%.", 4.0),
            ("ब्याज 5 प्रतिशत है।", 5.0),
            ("সুদ ৪০ শতাংশ।", 40.0),
            ("You get \u20b97.", 7.0),
            ("It runs for 7 years.", 7.0),
            ("It runs for 4 years.", 4.0),
        ):
            with self.subTest(answer=answer):
                self.assertIn(figure, unsupported_figures(answer, (source,)))

    def test_a_percent_range_and_a_monthly_amount_keep_their_units(self) -> None:
        source = "Interest of 4 to 6% and a pension of Rs. 500."
        self.assertEqual(unsupported_figures("Interest starts at 4% and you get 500 মাসিক.", (source,)), frozenset())

    def test_what_the_user_said_is_not_support(self) -> None:
        search = Search(evidence("The benefit is Rs. 6,000.", section="benefits"))
        orchestrator = BoundedOrchestrator(Model("Scheme scheme-a gives Rs. 99,000."), search)

        result = run(orchestrator, "Explain the student scholarship of Rs. 99,000")

        self.assertEqual(result["trace"][-1]["outcome"], "unsupported_figures")

    def test_an_address_missing_from_the_evidence_is_rejected(self) -> None:
        search = Search(evidence("Apply at https://real.gov.in/apply today.", section="overview"))
        for reply, outcome in (
            ("Visit https://real.gov.in/apply.", "response_created"),
            ("Visit https://fake.example/apply.", "unsupported_url"),
        ):
            with self.subTest(reply=reply):
                orchestrator = BoundedOrchestrator(Model(reply), search)
                result = run(orchestrator, "Explain the student scholarship")
                self.assertEqual(result["trace"][-1]["outcome"], outcome)


class RateLimited(Exception):
    status_code = 429
    response = type("Response", (), {"headers": {"retry-after": "120"}})()


class ModelFailureTests(unittest.TestCase):
    def failing(self) -> Model:
        return Model(RateLimited("Rate limit for org_secret123 reached (TPD): user text"))

    def test_only_the_limit_code_and_wait_are_logged(self) -> None:
        search = Search(evidence("The benefit is Rs. 6,000.", section="benefits"))
        orchestrator = BoundedOrchestrator(self.failing(), search)

        with self.assertLogs("prakalp_setu.orchestration", "WARNING") as logs:
            run(orchestrator, "Explain the student scholarship")

        text = "\n".join(logs.output)
        self.assertIn("limit=TPD retry_after=120.0", text)
        self.assertNotIn("org_secret123", text)
        self.assertNotIn("user text", text)

    def test_backup_answers_and_a_limited_primary_is_skipped(self) -> None:
        search = Search(evidence("Text.", section="overview"))
        primary, backup = self.failing(), Model("Scheme scheme-a may help.")
        orchestrator = BoundedOrchestrator(primary, search, fallback_model=backup)

        for _ in range(2):
            result = run(orchestrator, "Explain the student scholarship")

        self.assertEqual(result["response_text"], "Scheme scheme-a may help.")
        self.assertEqual((primary.calls, backup.calls), (1, 2))

    def test_router_backup_is_tried_once(self) -> None:
        search = Search(evidence("Text.", section="overview"))
        router = Model(RuntimeError("down"))
        backup = Model('{"intent":"scheme_explanation","english_query":"backup query"}')
        orchestrator = BoundedOrchestrator(
            Model(), search, router_model=router, router_fallback_model=backup,
        )

        run(orchestrator, "Explain the student scholarship")

        self.assertEqual((router.calls, backup.calls, search.calls), (1, 1, ["backup query"]))

    def test_without_a_model_the_record_sentences_are_quoted_in_every_language(self) -> None:
        text = (
            "Scheme Name: S\nMinistry: M\nApplicable States: All\nSection: Benefits\n"
            "Rs. 6000 is paid each year. It goes to the bank account. A third sentence."
        )
        markers = ("Please read the source details", "स्रोत का विवरण", "উৎসের বিবরণ", "மூல விவரங்களைப்",
                   "మూల వివరాలు", "स्रोताचा तपशील", "સ્રોત વિગતો", "ഉറവിട വിവരങ്ങൾ", "ਸਰੋਤ ਦੇ ਵੇਰਵੇ",
                   "ଉତ୍ସ ବିବରଣୀ", "উৎসৰ বিৱৰণ")
        for locale in SupportedLocale:
            with self.subTest(locale=locale):
                orchestrator = BoundedOrchestrator(
                    Model(RuntimeError("down")), Search(evidence(text, section="benefits")),
                )
                reply = run(orchestrator, "Explain the scholarship benefits", locale=locale)["response_text"]
                self.assertTrue(any(marker in reply for marker in markers))
                if locale is SupportedLocale.ENGLISH:
                    self.assertIn("text from the scheme record", reply)
                    self.assertNotIn("official", reply)
                self.assertIn("Rs. 6000 is paid each year. It goes to the bank account.", reply)
                self.assertNotIn("third", reply)
                self.assertNotIn("Ministry", reply)


class Conversation:
    def __init__(self, test: unittest.TestCase, search: Search, **models) -> None:
        database = SqliteDatabase.in_memory()
        test.addCleanup(database.close)
        self.model = models.pop("model", Model())
        self.orchestrator = BoundedOrchestrator(
            self.model, search, checkpointer=SqliteCheckpointSaver(database), **models,
        )
        self.turns = 0
        self.locale = SupportedLocale.ENGLISH

    def say(self, message: str):
        self.turns += 1
        state = self.orchestrator.initial_state(
            message=message, locale=self.locale, run_id=f"turn-{self.turns}",
        )
        return asyncio.run(self.orchestrator.graph.ainvoke(
            state, config={"configurable": {"thread_id": "conversation"}},
        ))


def named_search() -> Search:
    search = Search(evidence("Text for students.", section="overview"))
    search.scheme_name_match = lambda query: "Credit Card" in query or None
    return search


class IntakeTests(unittest.TestCase):
    def test_a_scheme_question_during_intake_is_answered_and_facts_are_kept(self) -> None:
        chat = Conversation(self, named_search())
        chat.say("Which schemes am I eligible for?")
        chat.say("I am a farmer")

        result = chat.say("What is the Bihar Student Credit Card Scheme?")

        self.assertEqual(result["intent"], "scheme_explanation")
        self.assertEqual(result["response_text"], chat.model.response)
        self.assertEqual({fact["key"] for fact in result["profile_facts"]}, {"is_farmer"})

    def test_router_value_is_ignored_for_a_classified_question(self) -> None:
        router = Model('{"intent":"scheme_discovery","english_query":"schemes"}')
        chat = Conversation(self, named_search(), router_model=router)
        chat.say("Which schemes am I eligible for?")
        router.response = json.dumps({
            "intent": "application_help", "english_query": "Credit Card", "pending_fact_value": "Kerala",
        })

        result = chat.say("അത് എങ്ങനെ")

        self.assertEqual(result["intent"], "application_help")
        self.assertFalse(result.get("profile_facts"))

    def test_saying_no_to_everything_never_repeats_a_question(self) -> None:
        chat = Conversation(self, Search(evidence("Text.", section="overview")))
        replies = [chat.say("Which schemes am I eligible for?")["response_text"]]
        for _ in range(3):
            result = chat.say("no")
            replies.append(result["response_text"])

        self.assertEqual(len(set(replies)), len(replies))
        self.assertNotIn("?", replies[2])
        self.assertEqual(result["declined_facts"], ["state", "support_need"])
        # Only the last "no", with nothing left open, is ordinary conversation.
        self.assertEqual(chat.model.calls, 1)

    def test_skipped_age_goes_on_to_the_search(self) -> None:
        for reply in ("skip", "I don't want to say", "पता नहीं", "தெரியாது"):
            with self.subTest(reply=reply):
                search = Search(evidence("Text for students.", section="overview"))
                chat = Conversation(self, search)
                for message in ("Which schemes am I eligible for?", "Bihar", "education"):
                    chat.say(message)

                result = chat.say(reply)

                self.assertEqual(result["declined_facts"], ["age_years"])
                self.assertEqual(len(search.calls), 1)
                self.assertNotEqual(result["missing_fact"], "age_years")

    def test_a_correction_updates_the_stored_fact(self) -> None:
        chat = Conversation(self, Search())
        chat.say("Which schemes am I eligible for?")
        chat.say("Bihar")

        result = chat.say("Sorry, I live in Kerala")

        self.assertEqual(result["intent"], "scheme_discovery")
        self.assertEqual(
            [(fact["value"], fact["status"]) for fact in result["profile_facts"]],
            [("Kerala", "user_asserted")],
        )

    def test_router_facts_are_validated_before_use(self) -> None:
        router = Model(json.dumps({
            "intent": "scheme_discovery", "english_query": "schemes",
            "facts": {"is_farmer": True, "age_years": 500, "state": "Atlantis", "caste": "x"},
        }))
        chat = Conversation(self, Search(), router_model=router)

        result = chat.say("मुझे मदद चाहिए")

        self.assertEqual([(f["key"], f["value"]) for f in result["profile_facts"]], [("is_farmer", True)])

    def test_the_end_of_a_long_message_reaches_router_and_search(self) -> None:
        filler = "My family has many worries to describe. " * 40
        message = f"{filler * 2}What is the Bihar Student Credit Card Scheme? {filler}"
        search = named_search()
        chat = Conversation(self, search)
        result = chat.say(message)
        self.assertEqual(result["intent"], "scheme_explanation")
        self.assertIn("Bihar Student Credit Card Scheme?", search.calls[0])
        self.assertLessEqual(len(search.calls[0]), 500)

        seen: list[str] = []

        class Router:
            async def ainvoke(self, messages):
                seen.append(json.loads(messages[-1].content)["message"])
                return AIMessage(content="{}")

        Conversation(self, named_search(), router_model=Router()).say("a" * 3000 + "END")
        self.assertTrue(seen[0].endswith("END"))
        self.assertLess(len(seen[0]), 2100)


class ComposerInputTests(unittest.TestCase):
    def test_exclusions_and_all_eligibility_chunks_are_loaded(self) -> None:
        calls: list[tuple] = []

        class Recording(Search):
            def scheme_evidence(self, scheme_id, *, sections, per_section: int = 3):
                calls.append((tuple(sections), per_section))
                return ()

        run(
            BoundedOrchestrator(Model(), Recording(evidence("Text."))),
            "Am I eligible for this scholarship?",
        )

        self.assertIn((("eligibility", "exclusions"), 12), calls)

    def test_the_second_scheme_reaches_the_writer(self) -> None:
        items = [
            {"scheme_id": scheme, "supporting_text": f"{number}" + "y" * 1_200}
            for scheme in ("first", "second")
            for number in range(6)
        ]
        kept = [item["scheme_id"] for item in json.loads(bounded_evidence_json(items))]
        self.assertEqual(kept.count("first"), kept.count("second"))
        self.assertGreater(kept.count("second"), 0)

    def test_only_the_first_question_is_kept(self) -> None:
        search = Search(evidence("Text.", section="overview"))
        orchestrator = BoundedOrchestrator(Model("Are you a student? Do you farm?"), search)

        result = run(orchestrator, "Explain the student scholarship")

        self.assertEqual(result["response_text"], "Are you a student?")


class QueryUnderstandingTests(unittest.TestCase):
    def test_model_output_is_parsed_and_bounded(self) -> None:
        understanding = understanding_from_text(
            '```json\n{"intent":"scheme_explanation","english_query":"PM Kisan","support_topic":"astrology"}\n```'
        )
        self.assertEqual(understanding.intent, "scheme_explanation")
        self.assertIsNone(understanding.support_topic)

    def test_invalid_model_output_is_discarded(self) -> None:
        self.assertIsNone(understanding_from_text("I cannot do that"))
        self.assertIsNone(understanding_from_text('{"intent":"delete_everything"}'))

    def test_translated_query_drives_retrieval(self) -> None:
        search = Search(evidence("Farmers receive support.", section="overview"))
        router = Model(json.dumps({
            "intent": "scheme_explanation",
            "english_query": "Pradhan Mantri Kisan Samman Nidhi benefits",
        }))
        orchestrator = BoundedOrchestrator(Model(), search, router_model=router)

        result = run(orchestrator, "பிஎம் கிசான் நன்மைகளை விளக்குக.", locale=SupportedLocale.TAMIL)

        self.assertEqual(result["intent"], "scheme_explanation")
        self.assertEqual(search.calls, ["Pradhan Mantri Kisan Samman Nidhi benefits"])

    def test_router_failure_falls_back_to_rules(self) -> None:
        search = Search(evidence("Text.", section="overview"))
        orchestrator = BoundedOrchestrator(Model(), search, router_model=Model(RuntimeError("down")))

        result = run(orchestrator, "Explain the student scholarship")

        self.assertEqual(result["intent"], "scheme_explanation")

    def test_router_refusal_is_respected_without_searching(self) -> None:
        search = Search(evidence("Text.", section="overview"))
        router = Model('{"intent":"out_of_scope","english_query":""}')
        orchestrator = BoundedOrchestrator(Model(), search, router_model=router)

        result = run(orchestrator, "write a poem")

        self.assertEqual(result["intent"], "out_of_scope")
        self.assertEqual(search.calls, [])

    def test_model_can_answer_a_pending_question_in_any_language(self) -> None:
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        router = Model('{"intent":"out_of_scope","english_query":"","pending_fact_value":"Kerala"}')
        orchestrator = BoundedOrchestrator(
            Model(),
            Search(evidence("Text.", section="overview")),
            router_model=router,
            checkpointer=SqliteCheckpointSaver(database),
        )
        config = {"configurable": {"thread_id": "pending-state"}}
        router.response = '{"intent":"scheme_discovery","english_query":"scholarships","support_topic":"education"}'
        first = run(orchestrator, "Which schemes can help me?", config=config)
        self.assertEqual(first["missing_fact"], "state")

        router.response = '{"intent":"out_of_scope","english_query":"","pending_fact_value":"Kerala"}'
        second = run(orchestrator, "തിരുവനന്തപുരം", locale=SupportedLocale.MALAYALAM, config=config)

        state = {fact["key"]: fact["value"] for fact in second["profile_facts"]}
        self.assertEqual(state["state"], "Kerala")
        self.assertEqual(second["intent"], "scheme_discovery")


class SequencedModel:
    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.calls = 0

    async def ainvoke(self, messages):
        del messages
        self.calls += 1
        return AIMessage(content=self.responses.pop(0))


class AnswerLanguageTests(unittest.TestCase):
    gujarati = "આ યોજના ખેડૂતોને દર વર્ષે આર્થિક મદદ આપે છે."

    def test_english_scheme_names_are_allowed_inside_an_answer(self) -> None:
        answer = f"Pradhan Mantri Kisan Samman Nidhi {self.gujarati}"
        self.assertTrue(
            written_in_locale(answer, SupportedLocale.GUJARATI, ("Pradhan Mantri Kisan Samman Nidhi",))
        )

    def test_english_answer_for_an_indian_language_is_detected(self) -> None:
        self.assertFalse(written_in_locale("This scheme helps farmers.", SupportedLocale.GUJARATI))
        self.assertTrue(written_in_locale("This scheme helps farmers.", SupportedLocale.ENGLISH))

    def test_letters_from_a_third_script_are_rejected(self) -> None:
        self.assertFalse(written_in_locale("ప్రతి నెలకు రూ. 2000씩 ఇస్తారు", SupportedLocale.TELUGU))
        self.assertFalse(written_in_locale("કિસાન સમાન నిధి યોજના", SupportedLocale.GUJARATI))

    def test_wrong_language_gets_one_correction(self) -> None:
        model = SequencedModel("This scheme helps farmers.", self.gujarati)
        orchestrator = BoundedOrchestrator(model, Search(evidence("Text.", section="overview")))

        result = run(orchestrator, "Explain the student scholarship", locale=SupportedLocale.GUJARATI)

        self.assertEqual(model.calls, 2)
        self.assertEqual(result["response_text"], self.gujarati)

    def test_failed_correction_does_not_release_the_rejected_draft(self) -> None:
        class FailsOnCorrection(SequencedModel):
            async def ainvoke(self, messages):
                if self.calls == 1:
                    self.calls += 1
                    raise RuntimeError("rate limited")
                return await super().ainvoke(messages)

        model = FailsOnCorrection("This scheme helps farmers.")
        orchestrator = BoundedOrchestrator(model, Search(evidence("Text.", section="overview")))

        result = run(orchestrator, "Explain the student scholarship", locale=SupportedLocale.GUJARATI)

        self.assertNotIn("helps farmers", result["response_text"])
        self.assertIn("સ્રોત", result["response_text"])

    def test_second_wrong_language_falls_back_to_localized_sources(self) -> None:
        model = SequencedModel("This scheme helps.", "It still helps.", "Unused.")
        orchestrator = BoundedOrchestrator(model, Search(evidence("Text.", section="overview")))

        result = run(orchestrator, "Explain the student scholarship", locale=SupportedLocale.GUJARATI)

        self.assertEqual(model.calls, 2)
        self.assertIn("સ્રોત", result["response_text"])
        self.assertEqual(result["trace"][-1]["outcome"], "model_unavailable")


class NoRouterTests(unittest.TestCase):
    def chat(self, locale: SupportedLocale) -> Conversation:
        search = Search(evidence("Text.", section="overview"))
        index = SchemeNameIndex({"sathi": "Sabooj Sathi"})
        search.scheme_name_match = lambda query: index.phrase_match(query)
        search.names_scheme_in_full = lambda query: index.phrase_match(query) is not None
        chat = Conversation(self, search)
        chat.locale = locale
        return chat

    def test_broad_questions_in_every_language_start_intake(self) -> None:
        for locale, message in (
            (SupportedLocale.HINDI, "मैं किन योजनाओं के लिए पात्र हूँ?"),
            (SupportedLocale.MARATHI, "मी कोणत्या योजनांसाठी पात्र आहे?"),
            (SupportedLocale.BENGALI, "আমি কোন প্রকল্পের জন্য যোগ্য?"),
            (SupportedLocale.ASSAMESE, "মই কোনবোৰ আঁচনিৰ বাবে যোগ্য?"),
            (SupportedLocale.TAMIL, "நான் என்ன உதவித்தொகை பெற தகுதியானவன்?"),
            (SupportedLocale.TELUGU, "నేను ఏ పథకాలకు అర్హుడిని?"),
            (SupportedLocale.GUJARATI, "હું કઈ યોજનાઓ માટે પાત્ર છું?"),
            (SupportedLocale.MALAYALAM, "എനിക്ക് ഏതൊക്കെ പദ്ധതികൾക്ക് അർഹതയുണ്ട്?"),
            (SupportedLocale.PUNJABI, "ਮੈਂ ਕਿਹੜੀਆਂ ਯੋਜਨਾਵਾਂ ਲਈ ਯੋਗ ਹਾਂ?"),
            (SupportedLocale.ODIA, "ମୁଁ କେଉଁ ଯୋଜନା ପାଇଁ ଯୋଗ୍ୟ?"),
        ):
            with self.subTest(locale=locale):
                result = self.chat(locale).say(message)
                self.assertEqual(result["intent"], "scheme_discovery")
                self.assertEqual(result["missing_fact"], "state")

    def test_hindi_intake_continues_through_state_need_and_refusal(self) -> None:
        chat = self.chat(SupportedLocale.HINDI)
        chat.say("मैं किन योजनाओं के लिए पात्र हूँ?")
        self.assertTrue(chat.say("राजस्थान")["awaiting_support_need"])
        self.assertEqual(chat.say("पेंशन")["missing_fact"], "age_years")
        self.assertEqual(chat.say("नहीं")["intent"], "scheme_discovery")

    def test_an_unreadable_short_reply_repeats_the_open_question(self) -> None:
        chat = self.chat(SupportedLocale.ENGLISH)
        chat.say("Which schemes am I eligible for?")
        asked = chat.say("qwerty 21")
        self.assertEqual(asked["response_text"], profile_question(SupportedLocale.ENGLISH, "state"))
        chat.say("Kerala")
        need = chat.say("zzz")
        self.assertTrue(need["awaiting_support_need"])
        self.assertEqual(need["intent"], "scheme_discovery")

        off_topic = chat.say("please write me a long poem about the sea")

        self.assertEqual(off_topic["intent"], "out_of_scope")

    def test_a_named_scheme_question_gets_the_intent_it_asks_for(self) -> None:
        for message, intent in (
            ("How do I apply for Sabooj Sathi?", "application_help"),
            ("Who is eligible for Sabooj Sathi?", "eligibility_navigation"),
            ("Sabooj Sathi এর কী কী সুবিধা?", "scheme_explanation"),
            ("What does Sabooj Sathi cover?", "scheme_explanation"),
        ):
            with self.subTest(message=message):
                self.assertEqual(self.chat(SupportedLocale.ENGLISH).say(message)["intent"], intent)


class RouterSafetyTests(unittest.TestCase):
    def test_general_eligibility_question_starts_intake(self) -> None:
        search = Search(evidence("Text.", section="overview"))
        search.scheme_name_match = lambda query: None
        router = Model(json.dumps({
            "intent": "eligibility_navigation",
            "english_query": "which scholarships am I eligible for",
            "support_topic": "education",
        }))
        orchestrator = BoundedOrchestrator(Model(), search, router_model=router)

        result = run(orchestrator, "நான் என்ன உதவித்தொகை பெற தகுதியானவன்?", locale=SupportedLocale.TAMIL)

        self.assertEqual(result["intent"], "scheme_discovery")
        self.assertEqual(result["missing_fact"], "state")
        self.assertEqual(search.calls, [])

    def test_prompt_excludes_scores_and_internal_fields(self) -> None:
        encoded = bounded_evidence_json(
            [{**evidence("Text.").to_dict(), "scores": {"reranker": 0.9}}]
        )
        self.assertNotIn("reranker", encoded)
        self.assertNotIn("publication_status", encoded)
        self.assertIn("supporting_text", encoded)


class MultiSchemeAssessmentTests(unittest.TestCase):
    def test_discovery_prefers_a_scheme_the_person_can_use(self) -> None:
        ruled_out = "The applicant should be between 18 and 20 years of age."
        workable = "The applicant should be between 18 and 40 years of age."
        search = Search(
            evidence("Overview.", scheme_id="too-young", section="overview"),
            evidence("Overview.", scheme_id="fits", section="overview"),
            sections={
                "too-young": (evidence(ruled_out, scheme_id="too-young"),),
                "fits": (evidence(workable, scheme_id="fits"),),
            },
        )
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        orchestrator = BoundedOrchestrator(
            Model(), search, checkpointer=SqliteCheckpointSaver(database),
        )

        result = run(
            orchestrator,
            "I am 25 years old. I live in West Bengal. Which schemes support students?",
            config={"configurable": {"thread_id": "multi"}},
        )

        self.assertEqual(result["eligibility_assessment"]["scheme_id"], "fits")
        self.assertEqual(
            [item["scheme_id"] for item in result["eligibility_assessment"]["alternatives"]],
            ["too-young"],
        )
        self.assertEqual({item["scheme_id"] for item in result["evidence"]}, {"fits"})

    def test_rules_come_from_the_whole_section_not_the_ranked_chunk(self) -> None:
        search = Search(
            evidence("Overview only.", section="overview"),
            sections={"scheme-a": (evidence("The applicant should be between 18 and 40 years of age."),)},
        )
        orchestrator = BoundedOrchestrator(Model(), search)

        result = run(orchestrator, "Am I eligible for this scholarship? I am 25")

        operators = {c["operator"] for c in result["eligibility_assessment"]["criteria"]}
        self.assertIn("gte", operators)


class StateHygieneTests(unittest.TestCase):
    def test_failed_search_does_not_change_the_next_refusal(self) -> None:
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        rejected = Search()
        rejected.search = lambda query, *, filters=None: SearchResponse(
            query, (), (), True, "no_candidates", False,
        )
        orchestrator = BoundedOrchestrator(
            Model(), rejected, checkpointer=SqliteCheckpointSaver(database),
        )
        config = {"configurable": {"thread_id": "stale"}}

        run(orchestrator, "Explain the student scholarship", config=config)
        result = run(orchestrator, "weather today", config=config)

        self.assertEqual(result["trace"][-1]["outcome"], "out_of_scope")

    def test_trace_stays_bounded_across_turns(self) -> None:
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        orchestrator = BoundedOrchestrator(
            Model(), Search(), checkpointer=SqliteCheckpointSaver(database),
        )
        config = {"configurable": {"thread_id": "trace"}}
        for number in range(MAX_TRACE_ENTRIES):
            result = run(orchestrator, f"weather number {number}", config=config)
        self.assertLessEqual(len(result["trace"]), MAX_TRACE_ENTRIES)


class RetrievalTermTests(unittest.TestCase):
    def test_english_plurals_are_merged(self) -> None:
        self.assertEqual(query_terms("benefits widows"), ("benefit", "widow"))
        self.assertEqual(_canonical_term("classes"), "class")
        self.assertEqual(_canonical_term("status"), "status")

    def test_spaced_pm_is_understood(self) -> None:
        self.assertIn("pm", query_terms("পি এম কিষাণৰ সুবিধাৱলী বৰ্ণনা কৰক।"))
        self.assertIn("pm", query_terms("पी एम किसान"))

    def test_indian_language_inflections_reach_the_stem(self) -> None:
        self.assertEqual(_canonical_term("छात्रवृत्तियों"), "scholarship")
        self.assertIn("scholarship", query_terms("నేను ఏ స్కాలర్‌షిప్‌లకు అర్హుడిని?"))


class OperationalTests(unittest.TestCase):
    def test_every_status_stage_is_localized(self) -> None:
        for locale in SupportedLocale:
            for stage in ("searching", "checking", "writing"):
                self.assertTrue(localized_status(locale, stage))

    def test_router_model_defaults_to_the_main_model(self) -> None:
        settings = ProviderIOSettings.from_environment({"GROQ_MODEL": "main-model"})
        self.assertEqual(settings.groq_router_model, "main-model")

    def test_index_selection_prefers_the_version_built_from_this_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            legacy = root / "scheme_db"
            version = root / "scheme_db_versions" / "v2-abc"
            version.mkdir(parents=True)

            self.assertEqual(
                select_runtime_index_path(
                    None, project_root=root, expected_version="v2-abc", legacy_index_path=legacy,
                ),
                legacy,
            )
            (version / "index_manifest.json").write_text("{}", encoding="utf-8")
            self.assertEqual(
                select_runtime_index_path(
                    None, project_root=root, expected_version="v2-abc", legacy_index_path=legacy,
                ),
                version,
            )
            self.assertEqual(
                select_runtime_index_path(
                    "custom", project_root=root, expected_version="v2-abc", legacy_index_path=legacy,
                ),
                root / "custom",
            )

class ReadableTextTests(unittest.TestCase):
    def test_scheme_markup_is_removed(self) -> None:
        self.assertEqual(
            plain_scheme_text("**Step 1:** Visit [the portal](https://example.gov).\n> Bring ID"),
            "Step 1: Visit the portal.\nBring ID",
        )

    def test_source_excerpt_drops_the_chunk_header(self) -> None:
        text = "Scheme Name: A\nMinistry: B\nApplicable States: All\nSection: Benefits\n**Rs. 500** a month"
        self.assertEqual(source_excerpt(text), "Rs. 500 a month")

    def test_checklist_steps_have_no_markup(self) -> None:
        checklist = build_application_checklist(
            [
                evidence("**Step 1:** Fill the form online.\n**Step 2:** Print the receipt.", section="application").to_dict(),
            ],
        )
        steps = [item.title for item in checklist.items if item.kind == "application_step"]
        self.assertEqual(steps, ["Step 1: Fill the form online", "Step 2: Print the receipt"])


if __name__ == "__main__":
    unittest.main()
