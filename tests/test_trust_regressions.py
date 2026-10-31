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
from orchestration import (
    MAX_TRACE_ENTRIES,
    BoundedOrchestrator,
    _bounded_evidence_json,
    _understanding_from_text,
    unsupported_figures,
    written_in_locale,
)
from provider_io import ProviderIOSettings
from retrieval import RetrievalEvidence, SearchResponse, _canonical_term, query_terms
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


class QueryUnderstandingTests(unittest.TestCase):
    def test_model_output_is_parsed_and_bounded(self) -> None:
        understanding = _understanding_from_text(
            '```json\n{"intent":"scheme_explanation","english_query":"PM Kisan","support_topic":"astrology"}\n```'
        )
        self.assertEqual(understanding.intent, "scheme_explanation")
        self.assertIsNone(understanding.support_topic)

    def test_invalid_model_output_is_discarded(self) -> None:
        self.assertIsNone(_understanding_from_text("I cannot do that"))
        self.assertIsNone(_understanding_from_text('{"intent":"delete_everything"}'))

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
        encoded = _bounded_evidence_json(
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

    def test_expired_persistent_chats_are_listed_for_cloud_cleanup(self) -> None:
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        store = ConversationStore(database, clock=lambda: 1000.0)
        store.register_conversation("a" * 32, "o" * 32, "persistent", 30, 500.0)
        store.register_conversation("b" * 32, "o" * 32, "session_only", None, 500.0)
        store.register_conversation("c" * 32, "o" * 32, "persistent", 30, 5000.0)

        self.assertEqual(store.expired_persistent_ids(), ("a" * 32,))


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
