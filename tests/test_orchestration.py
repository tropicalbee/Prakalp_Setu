import asyncio
import json
import unittest

from langchain_core.messages import AIMessage, HumanMessage

from api_contracts import SupportedLocale
from conversation_state import SqliteCheckpointSaver, SqliteDatabase
from eligibility import extract_profile_facts
from orchestration import BoundedOrchestrator, OrchestrationBudgets
from prompts import (
    MAX_EVIDENCE_CHARS,
    MAX_EVIDENCE_TEXT_CHARS,
    bounded_evidence_json,
    bounded_workflow_json,
)
from retrieval import RetrievalEvidence, SchemeSearchService, SearchFilters, SearchResponse
from scheme_ingestion import build_chunks
from tests.test_retrieval import record_fixture


def evidence_fixture() -> RetrievalEvidence:
    return RetrievalEvidence(
        scheme_id="scholarship-1",
        scheme_name="Student Scholarship",
        section="eligibility",
        supporting_text="Students below the published income limit may apply.",
        source_url="https://example.gov/scholarship",
        last_verified_at="2026-10-18T00:00:00+00:00",
        publication_status="active",
        source_status="verified",
        applicable_states=("All",),
        categories=("Education",),
        lexical_score=0.8,
        vector_score=0.7,
        reranker_score=0.75,
    )


class FakeSearchService:
    def __init__(self, response: SearchResponse) -> None:
        self.response = response
        self.calls: list[str] = []
        self.filters: list[SearchFilters | None] = []

    def search(self, query: str, *, filters: SearchFilters | None = None) -> SearchResponse:
        self.calls.append(query)
        self.filters.append(filters)
        return self.response


class FakeModel:
    def __init__(self, response: str = "This scholarship may help. Check the official source.") -> None:
        self.response = response
        self.calls: list[object] = []

    async def ainvoke(self, messages):
        self.calls.append(messages)
        return AIMessage(content=self.response)


def accepted_response() -> SearchResponse:
    return SearchResponse(
        query="student scholarship",
        normalized_terms=("student", "scholarship"),
        evidence=(evidence_fixture(),),
        rejected=False,
        rejection_reason=None,
        vector_degraded=False,
    )


def rejected_response() -> SearchResponse:
    return SearchResponse(
        query="unknown",
        normalized_terms=("unknown",),
        evidence=(),
        rejected=True,
        rejection_reason="no_candidates",
        vector_degraded=False,
    )


class BoundedOrchestratorTests(unittest.TestCase):
    def test_request_replay_replaces_checkpoint_messages_instead_of_duplicating(self) -> None:
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        search = FakeSearchService(accepted_response())
        orchestrator = BoundedOrchestrator(FakeModel(), search, checkpointer=SqliteCheckpointSaver(database))
        config = {"configurable": {"thread_id": "retry-memory"}}

        async def scenario():
            for run_id in ("first-attempt", "retried-attempt"):
                result = await orchestrator.graph.ainvoke(orchestrator.initial_state(
                    message="Which schemes am I eligible for?", locale=SupportedLocale.ENGLISH,
                    run_id=run_id, request_id="same-request",
                ), config=config)
            return result

        result = asyncio.run(scenario())
        self.assertEqual(len(result["messages"]), 2)
        self.assertEqual(result["messages"][0].id, "user:same-request")
        self.assertEqual(result["messages"][1].id, "assistant:same-request")
        self.assertEqual(result["missing_fact"], "state")
        self.assertEqual(search.calls, [])

    def test_bounded_evidence_remains_valid_json(self) -> None:
        encoded = bounded_evidence_json(
            [{"scheme_id": "one", "supporting_text": "x" * 50_000}]
        )

        decoded = json.loads(encoded)
        self.assertLessEqual(len(encoded), MAX_EVIDENCE_CHARS)
        self.assertEqual(decoded[0]["scheme_id"], "one")
        self.assertEqual(len(decoded[0]["supporting_text"]), MAX_EVIDENCE_TEXT_CHARS)

    def test_bounded_workflow_payload_remains_valid_json(self) -> None:
        encoded = bounded_workflow_json(
            {
                "level": "unknown",
                "criteria": [
                    {"criterion_id": str(index), "evidence": "x" * 1_000}
                    for index in range(100)
                ],
            },
            list_path=("criteria",),
        )

        decoded = json.loads(encoded)
        self.assertLessEqual(len(encoded), MAX_EVIDENCE_CHARS)
        self.assertEqual(decoded["level"], "unknown")
        self.assertTrue(decoded["payload_truncated"])
        self.assertLess(len(decoded["criteria"]), 100)

    def test_relevant_request_uses_one_allowlisted_search_and_one_model_call(self) -> None:
        model = FakeModel()
        search = FakeSearchService(accepted_response())
        orchestrator = BoundedOrchestrator(model, search)  # type: ignore[arg-type]

        result = asyncio.run(
            orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Explain student scholarship eligibility",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-1",
                )
            )
        )

        self.assertEqual(orchestrator.tool_allowlist, ("scheme_search",))
        self.assertEqual(len(search.calls), 1)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(result["tool_calls_remaining"], 0)
        self.assertEqual(result["response_text"], model.response)
        self.assertEqual(result["evidence"][0]["scheme_id"], "scholarship-1")
        self.assertEqual(
            [trace["node"] for trace in result["trace"]],
            ["route", "retrieve", "assess", "compose"],
        )
        system_prompt = model.calls[0][0].content
        self.assertIn("Use only the supplied evidence", system_prompt)
        self.assertIn("English (en-IN)", system_prompt)

    def test_broad_discovery_asks_one_profile_question_before_searching(self) -> None:
        model = FakeModel()
        search = FakeSearchService(accepted_response())
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        orchestrator = BoundedOrchestrator(
            model,
            search,  # type: ignore[arg-type]
            checkpointer=SqliteCheckpointSaver(database),
        )
        config = {"configurable": {"thread_id": "discovery-intake"}}

        async def scenario():
            first = await orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Are there government welfare schemes for students?",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-discovery",
                ),
                config=config,
            )
            second = await orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Madhya Pradesh",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-discovery-state",
                ),
                config=config,
            )
            third = await orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="21",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-discovery-age",
                ),
                config=config,
            )
            return first, second, third

        first, second, third = asyncio.run(scenario())

        self.assertEqual(first["intent"], "scheme_discovery")
        self.assertEqual(first["missing_fact"], "state")
        self.assertEqual(
            first["response_text"],
            "Which state or union territory do you live in?",
        )
        self.assertEqual(second["missing_fact"], "age_years")
        self.assertEqual(search.calls, ["Are there government welfare schemes for students? education Madhya Pradesh"])
        self.assertEqual(search.filters[0].states, ("Madhya Pradesh",))
        self.assertIn("education", search.filters[0].topic_terms)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(second["profile_facts"][0]["value"], "Madhya Pradesh")
        self.assertEqual(third["profile_facts"][0]["value"], 21)
        self.assertEqual(
            [trace["node"] for trace in first["trace"]],
            ["route", "ask"],
        )

    def test_banglish_intake_does_not_recommend_schemes_from_residence_alone(self) -> None:
        model = FakeModel("এই বৃত্তি আপনার কাজে লাগতে পারে।")
        search = FakeSearchService(accepted_response())
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        orchestrator = BoundedOrchestrator(model, search, checkpointer=SqliteCheckpointSaver(database))
        config = {"configurable": {"thread_id": "banglish-intake"}}

        async def scenario():
            results = []
            for index, message in enumerate((
                "ami ki ki government scheme er jonno eligible?",
                "ami west bengal theke bolchi",
                "yes",
                "ami student",
                "amar boyosh 21",
            )):
                results.append(await orchestrator.graph.ainvoke(
                    orchestrator.initial_state(message=message, locale=SupportedLocale.BENGALI, run_id=f"banglish-{index}"),
                    config=config,
                ))
                if index < 4:
                    self.assertEqual(search.calls, [])
                    self.assertEqual(model.calls, [])
                    self.assertEqual(results[-1]["response_text"].count("?"), 1)
            return results

        first, second, confirmation, student, final = asyncio.run(scenario())

        self.assertEqual(first["missing_fact"], "state")
        self.assertTrue(second["awaiting_support_need"])
        self.assertEqual(second["response_text"], confirmation["response_text"])
        self.assertEqual(student["missing_fact"], "age_years")
        self.assertEqual(final["discovery_topic"], "education")
        self.assertEqual(search.filters[0].states, ("West Bengal",))
        self.assertIn("education", search.filters[0].topic_terms)
        self.assertEqual(len(model.calls), 1)
        self.assertIn("Explicit profile facts", model.calls[0][1].content)
        self.assertIn('"value": 21', model.calls[0][1].content)

    def test_confirmation_continues_the_preceding_question_and_search_topic(self) -> None:
        for reply in ("yes", "yes please", "হ্যাঁ", "hya", "हाँ"):
            with self.subTest(reply=reply):
                model = FakeModel("This scholarship covers tuition. Would you like more details?")
                search = FakeSearchService(accepted_response())
                database = SqliteDatabase.in_memory()
                self.addCleanup(database.close)
                orchestrator = BoundedOrchestrator(model, search, checkpointer=SqliteCheckpointSaver(database))
                config = {"configurable": {"thread_id": f"confirmation-{reply}"}}

                async def scenario():
                    await orchestrator.graph.ainvoke(
                        orchestrator.initial_state(message="Explain this scholarship", locale=SupportedLocale.ENGLISH, run_id="offer"), config=config,
                    )
                    return await orchestrator.graph.ainvoke(
                        orchestrator.initial_state(message=reply, locale=SupportedLocale.ENGLISH, run_id="accept"), config=config,
                    )

                result = asyncio.run(scenario())
                self.assertEqual(result["intent"], "scheme_explanation")
                self.assertEqual(search.calls, ["Explain this scholarship"] * 2)
                self.assertEqual(len(model.calls), 2)

    def test_yes_to_a_profile_question_records_the_fact_before_follow_up_routing(self) -> None:
        model = FakeModel("এই বৃত্তি আপনার কাজে লাগতে পারে।")
        response = accepted_response()
        search = FakeSearchService(SearchResponse(**{
            **response.__dict__,
            "evidence": (RetrievalEvidence(**{
                **evidence_fixture().__dict__,
                "supporting_text": "The applicant must be a student.",
            }),),
        }))
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        orchestrator = BoundedOrchestrator(model, search, checkpointer=SqliteCheckpointSaver(database))
        config = {"configurable": {"thread_id": "boolean-answer"}}

        async def scenario():
            first = await orchestrator.graph.ainvoke(orchestrator.initial_state(
                message="Am I eligible for this scholarship?", locale=SupportedLocale.ENGLISH, run_id="student-question",
            ), config=config)
            self.assertEqual(first["missing_fact"], "is_student")
            return await orchestrator.graph.ainvoke(orchestrator.initial_state(
                message="hya", locale=SupportedLocale.BENGALI, run_id="student-answer",
            ), config=config)

        result = asyncio.run(scenario())

        self.assertEqual(result["eligibility_assessment"]["level"], "likely")
        self.assertEqual(result["profile_facts"][0]["value"], True)
        self.assertEqual(len(model.calls), 1)

    def test_older_checkpoint_confirmation_recovers_unfinished_general_intake(self) -> None:
        model = FakeModel()
        search = FakeSearchService(accepted_response())
        orchestrator = BoundedOrchestrator(model, search)
        state = orchestrator.initial_state(message="yes", locale=SupportedLocale.ENGLISH, run_id="legacy")
        state.update(
            messages=[
                HumanMessage(content="ami ki ki government scheme er jonno eligible?"),
                AIMessage(content="Which state do you live in?"),
                HumanMessage(content="ami west bengal theke bolchi"),
                AIMessage(content="Would you like more details on how to check eligibility?"),
                HumanMessage(content="yes"),
            ],
            intent="eligibility_navigation",
            profile_facts=[fact.to_dict() for fact in extract_profile_facts(["West Bengal"], run_id="previous", pending_fact="state")],
        )

        result = asyncio.run(orchestrator.graph.ainvoke(state))

        self.assertEqual(result["intent"], "scheme_discovery")
        self.assertTrue(result["awaiting_support_need"])
        self.assertEqual(search.calls, [])
        self.assertEqual(model.calls, [])

    def test_explicit_scheme_question_can_interrupt_intake_and_keep_its_follow_up(self) -> None:
        search = FakeSearchService(accepted_response())
        model = FakeModel("The scholarship covers tuition. Would you like the details?")
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        orchestrator = BoundedOrchestrator(model, search, checkpointer=SqliteCheckpointSaver(database))
        config = {"configurable": {"thread_id": "intake-topic-change"}}

        async def scenario():
            for index, message in enumerate(("Which schemes am I eligible for?", "Explain student scholarship eligibility", "yes")):
                result = await orchestrator.graph.ainvoke(orchestrator.initial_state(
                    message=message, locale=SupportedLocale.ENGLISH, run_id=str(index),
                ), config=config)
            return result

        result = asyncio.run(scenario())

        self.assertEqual(result["intent"], "eligibility_navigation")
        self.assertFalse(result["discovery_active"])
        self.assertEqual(search.calls, ["Explain student scholarship eligibility"] * 2)
        self.assertEqual(len(model.calls), 2)

    def test_discovery_discards_business_results_for_an_education_request(self) -> None:
        model = FakeModel()
        business = RetrievalEvidence(**{
            **evidence_fixture().__dict__,
            "scheme_id": "textile-1",
            "scheme_name": "West Bengal Textile Incentive Scheme",
            "categories": ("Business & Entrepreneurship",),
        })
        for evidence in ((business,), (business, evidence_fixture())):
            with self.subTest(evidence_count=len(evidence)):
                search = FakeSearchService(SearchResponse(**{**accepted_response().__dict__, "evidence": evidence}))
                orchestrator = BoundedOrchestrator(model, search)
                result = asyncio.run(orchestrator.graph.ainvoke(orchestrator.initial_state(
                    message="I am 21 years old. I live in West Bengal. Which schemes support students?",
                    locale=SupportedLocale.ENGLISH,
                    run_id="relevance",
                )))
                self.assertNotIn("textile-1", [item["scheme_id"] for item in result["evidence"]])
                if len(evidence) == 1:
                    self.assertEqual(model.calls, [])
                    self.assertEqual(result["trace"][-1]["outcome"], "no_reliable_evidence")
                else:
                    self.assertEqual(result["evidence"][0]["scheme_id"], "scholarship-1")

    def test_support_intake_is_localized_and_accepts_suggested_categories(self) -> None:
        categories = {
            SupportedLocale.ENGLISH: "education", SupportedLocale.HINDI: "पढ़ाई",
            SupportedLocale.BENGALI: "পড়াশোনা", SupportedLocale.TAMIL: "கல்வி",
            SupportedLocale.TELUGU: "విద్య", SupportedLocale.MARATHI: "शिक्षण",
            SupportedLocale.GUJARATI: "શિક્ષણ", SupportedLocale.MALAYALAM: "വിദ്യാഭ്യാസം",
            SupportedLocale.PUNJABI: "ਪੜ੍ਹਾਈ", SupportedLocale.ODIA: "ଶିକ୍ଷା",
            SupportedLocale.ASSAMESE: "পঢ়া-শুনা",
        }
        for locale, category in categories.items():
            with self.subTest(locale=locale):
                search = FakeSearchService(accepted_response())
                database = SqliteDatabase.in_memory()
                self.addCleanup(database.close)
                orchestrator = BoundedOrchestrator(FakeModel(), search, checkpointer=SqliteCheckpointSaver(database))
                config = {"configurable": {"thread_id": locale.value}}

                async def scenario():
                    result = None
                    for index, message in enumerate(("Which schemes am I eligible for?", "West Bengal", category)):
                        result = await orchestrator.graph.ainvoke(orchestrator.initial_state(
                            message=message, locale=locale, run_id=str(index),
                        ), config=config)
                        self.assertEqual(result["response_text"].count("?"), 1)
                    return result

                result = asyncio.run(scenario())
                self.assertEqual(result["discovery_topic"], "education")
                self.assertEqual(result["missing_fact"], "age_years")
                self.assertEqual(search.calls, [])

    def test_out_of_scope_request_falls_back_when_the_reply_states_a_fact(self) -> None:
        model = FakeModel("The winners get Rs. 100.")
        search = FakeSearchService(accepted_response())
        orchestrator = BoundedOrchestrator(model, search)  # type: ignore[arg-type]

        result = asyncio.run(
            orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Who won the football match?",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-2",
                )
            )
        )

        self.assertEqual(search.calls, [])
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(result["intent"], "out_of_scope")
        self.assertNotIn("100", result["response_text"])
        self.assertEqual(result["trace"][-1]["outcome"], "out_of_scope")

    def test_greeting_gets_a_localized_greeting_without_search(self) -> None:
        model = FakeModel()
        search = FakeSearchService(accepted_response())
        orchestrator = BoundedOrchestrator(model, search)  # type: ignore[arg-type]

        result = asyncio.run(
            orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="nomoskar",
                    locale=SupportedLocale.BENGALI,
                    run_id="run-greeting",
                )
            )
        )

        self.assertEqual(search.calls, [])
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(result["intent"], "greeting")
        self.assertTrue(result["response_text"].startswith("নমস্কার!"))
        self.assertEqual(result["response_text"].count("?"), 1)
        self.assertEqual(result["trace"][-1]["outcome"], "greeting")

    def test_low_confidence_retrieval_does_not_reach_the_model(self) -> None:
        model = FakeModel()
        search = FakeSearchService(rejected_response())
        orchestrator = BoundedOrchestrator(model, search)  # type: ignore[arg-type]

        result = asyncio.run(
            orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Explain the student scholarship",
                    locale=SupportedLocale.HINDI,
                    run_id="run-3",
                )
            )
        )

        self.assertEqual(len(search.calls), 1)
        self.assertEqual(model.calls, [])
        self.assertEqual(result["evidence"], [])
        self.assertEqual(result["trace"][-1]["outcome"], "no_reliable_evidence")
        self.assertIn("भरोसेमंद", result["response_text"])

    def test_zero_tool_budget_fails_closed_without_searching(self) -> None:
        model = FakeModel()
        search = FakeSearchService(accepted_response())
        orchestrator = BoundedOrchestrator(
            model,
            search,  # type: ignore[arg-type]
            budgets=OrchestrationBudgets(steps=4, tool_calls=0),
        )

        result = asyncio.run(
            orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Explain farmer income support",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-4",
                )
            )
        )

        self.assertEqual(search.calls, [])
        self.assertEqual(model.calls, [])
        self.assertTrue(result["budget_exhausted"])
        self.assertEqual(result["trace"][1]["outcome"], "budget_exhausted")

    def test_budget_configuration_is_bounded(self) -> None:
        for kwargs in (
            {"steps": 0, "tool_calls": 1},
            {"steps": 11, "tool_calls": 1},
            {"steps": 4, "tool_calls": 4},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    OrchestrationBudgets(**kwargs)

    def test_eligibility_path_asks_one_deterministic_missing_question(self) -> None:
        model = FakeModel()
        search = FakeSearchService(
            SearchResponse(
                query="eligibility",
                normalized_terms=("eligibility",),
                evidence=(
                    RetrievalEvidence(
                        **{
                            **evidence_fixture().__dict__,
                            "supporting_text": (
                                "The age of the applicant must be between 18 and 55 years."
                            ),
                        }
                    ),
                ),
                rejected=False,
                rejection_reason=None,
                vector_degraded=False,
            )
        )
        orchestrator = BoundedOrchestrator(model, search)  # type: ignore[arg-type]

        result = asyncio.run(
            orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Am I eligible for this scholarship?",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-eligibility",
                )
            )
        )

        self.assertEqual(model.calls, [])
        self.assertEqual(result["missing_fact"], "age_years")
        self.assertEqual(result["response_text"].count("?"), 1)
        self.assertEqual(result["eligibility_assessment"]["level"], "unknown")
        self.assertEqual(
            [trace["node"] for trace in result["trace"]],
            ["route", "retrieve", "assess", "ask"],
        )

    def test_missing_fact_answer_resumes_from_checkpoint(self) -> None:
        model = FakeModel()
        search = FakeSearchService(
            SearchResponse(
                query="eligibility",
                normalized_terms=("eligibility",),
                evidence=(
                    RetrievalEvidence(
                        **{
                            **evidence_fixture().__dict__,
                            "supporting_text": (
                                "The age of the applicant must be between 18 and 55 years."
                            ),
                        }
                    ),
                ),
                rejected=False,
                rejection_reason=None,
                vector_degraded=False,
            )
        )
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        orchestrator = BoundedOrchestrator(
            model,
            search,  # type: ignore[arg-type]
            checkpointer=SqliteCheckpointSaver(database),
        )
        config = {"configurable": {"thread_id": "eligibility-thread"}}

        async def scenario():
            first = await orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Am I eligible for this scholarship?",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-first",
                ),
                config=config,
            )
            second = await orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="25",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-second",
                ),
                config=config,
            )
            return first, second

        first, second = asyncio.run(scenario())

        self.assertEqual(first["missing_fact"], "age_years")
        self.assertEqual(second["eligibility_assessment"]["level"], "likely")
        self.assertIsNone(second["missing_fact"])
        self.assertEqual(second["profile_facts"][0]["value"], 25)
        self.assertEqual(len(model.calls), 1)

    def test_pending_question_does_not_hijack_an_unrelated_request(self) -> None:
        model = FakeModel()
        search = FakeSearchService(
            SearchResponse(
                query="eligibility",
                normalized_terms=("eligibility",),
                evidence=(
                    RetrievalEvidence(
                        **{
                            **evidence_fixture().__dict__,
                            "supporting_text": (
                                "The age of the applicant must be between 18 and 55 years."
                            ),
                        }
                    ),
                ),
                rejected=False,
                rejection_reason=None,
                vector_degraded=False,
            )
        )
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        orchestrator = BoundedOrchestrator(
            model,
            search,  # type: ignore[arg-type]
            checkpointer=SqliteCheckpointSaver(database),
        )
        config = {"configurable": {"thread_id": "topic-change-thread"}}

        async def scenario():
            await orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Am I eligible for this scholarship?",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-question",
                ),
                config=config,
            )
            return await orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Who won the football match?",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-topic-change",
                ),
                config=config,
            )

        result = asyncio.run(scenario())

        self.assertEqual(result["intent"], "out_of_scope")
        self.assertEqual(len(search.calls), 1)
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(result["missing_fact"], "age_years")

    def test_application_checklist_progress_resumes_without_another_search(self) -> None:
        model = FakeModel("Your read-only checklist is ready.")
        application_evidence = RetrievalEvidence(
            **{
                **evidence_fixture().__dict__,
                "section": "application",
                "supporting_text": (
                    "Scheme Name: Student Scholarship\n"
                    "Section: Application Process\n"
                    "1. Register on the official portal."
                ),
                "required_documents": ("Income certificate",),
            }
        )
        search = FakeSearchService(
            SearchResponse(
                query="application documents",
                normalized_terms=("application", "document"),
                evidence=(application_evidence,),
                rejected=False,
                rejection_reason=None,
                vector_degraded=False,
            )
        )
        database = SqliteDatabase.in_memory()
        self.addCleanup(database.close)
        orchestrator = BoundedOrchestrator(
            model,
            search,  # type: ignore[arg-type]
            checkpointer=SqliteCheckpointSaver(database),
        )
        config = {"configurable": {"thread_id": "application-thread"}}

        async def scenario():
            first = await orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="What documents do I need to apply for this scholarship?",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-app-first",
                ),
                config=config,
            )
            second = await orchestrator.graph.ainvoke(
                orchestrator.initial_state(
                    message="Mark item 2 complete",
                    locale=SupportedLocale.ENGLISH,
                    run_id="run-app-second",
                ),
                config=config,
            )
            return first, second

        first, second = asyncio.run(scenario())

        self.assertEqual(first["application_assistance"]["checklist"]["items"][1]["kind"], "document")
        self.assertEqual(second["application_assistance"]["checklist"]["items"][1]["status"], "completed")
        self.assertEqual(len(search.calls), 1)
        self.assertEqual(len(model.calls), 1)
        self.assertIn("items are complete", second["response_text"])
        self.assertEqual(
            [trace["node"] for trace in second["trace"][-2:]],
            ["route", "application"],
        )

    def test_how_to_apply_in_every_language_gets_application_help_without_a_router(self) -> None:
        service = SchemeSearchService(build_chunks((record_fixture(name="Pradhan Mantri Mudra Yojana"),)))
        for locale, message in (
            (SupportedLocale.HINDI, "मुद्रा के लिए आवेदन कैसे करें?"),
            (SupportedLocale.MARATHI, "मुद्रा साठी अर्ज कसा करायचा?"),
            (SupportedLocale.BENGALI, "মুদ্রা প্রকল্পে কীভাবে আবেদন করব?"),
            (SupportedLocale.ASSAMESE, "মুদ্ৰা আঁচনিত কেনেকৈ আবেদন কৰিব?"),
            # Tamil script writes d as t, so the name is kept in Latin letters here.
            (SupportedLocale.TAMIL, "Mudra திட்டத்திற்கு எப்படி விண்ணப்பிப்பது?"),
            (SupportedLocale.TELUGU, "ముద్ర పథకానికి ఎలా దరఖాస్తు చేయాలి?"),
            (SupportedLocale.GUJARATI, "મુદ્રા યોજના માટે અરજી કેવી રીતે કરવી?"),
            (SupportedLocale.MALAYALAM, "മുദ്ര പദ്ധതിക്ക് എങ്ങനെ അപേക്ഷിക്കാം?"),
            (SupportedLocale.PUNJABI, "ਮੁਦਰਾ ਯੋਜਨਾ ਲਈ ਅਰਜ਼ੀ ਕਿਵੇਂ ਦੇਣੀ ਹੈ?"),
            (SupportedLocale.ODIA, "ମୁଦ୍ରା ଯୋଜନା ପାଇଁ କିପରି ଆବେଦନ କରିବେ?"),
        ):
            with self.subTest(locale=locale):
                orchestrator = BoundedOrchestrator(FakeModel(), service)
                state = orchestrator.initial_state(message=message, locale=locale, run_id="apply")

                result = asyncio.run(orchestrator.graph.ainvoke(state))

                self.assertEqual(result["intent"], "application_help")


class BeforeYouApplyWiringTests(unittest.TestCase):
    def test_the_card_is_built_for_single_scheme_answers_only(self) -> None:
        service = SchemeSearchService(build_chunks((record_fixture(),)))
        orchestrator = BoundedOrchestrator(FakeModel(), service)  # type: ignore[arg-type]
        evidence = [item.to_dict() for item in service.scheme_evidence("scholarship-1", sections=("overview",))]
        evidence = [{**evidence[0], "required_documents": ["Income certificate"]}]
        for intent in ("scheme_explanation", "eligibility_navigation", "application_help"):
            card = orchestrator.before_you_apply({"intent": intent, "evidence": evidence})
            self.assertEqual(card["scheme_id"], "scholarship-1")
            self.assertEqual(card["documents"], ["Income certificate"])
        for intent in ("scheme_discovery", "greeting", "out_of_scope"):
            self.assertIsNone(orchestrator.before_you_apply({"intent": intent, "evidence": evidence}))
        self.assertIsNone(orchestrator.before_you_apply({"intent": "scheme_explanation", "evidence": []}))


class SupportNeedReplyTests(unittest.TestCase):
    def test_a_topic_reply_answers_the_need_question_but_a_scheme_name_does_not(self) -> None:
        class NamingSearch(FakeSearchService):
            # Like the real index, a bare topic word can look like a scheme name.
            def scheme_name_match(self, query):
                return any(word in query.casefold() for word in ("pension", "पेंशन", "housing", "gatidhara")) or None

            def names_scheme_in_full(self, query):
                return "Atal Pension Yojana" in query

        for reply, router, is_answer in (
            ("पेंशन", None, True),
            ("pension", None, True),
            ("housing", None, True),
            ("pension", "pension", True),
            ("Gatidhara Scheme", None, False),
            ("Atal Pension Yojana", None, False),
            ("Gatidhara Scheme", "Gatidhara Scheme", False),
        ):
            with self.subTest(reply=reply, router=router):
                database = SqliteDatabase.in_memory()
                self.addCleanup(database.close)
                router_model = router and FakeModel(json.dumps(
                    {"intent": "scheme_explanation", "english_query": router}
                ))
                orchestrator = BoundedOrchestrator(
                    FakeModel(), NamingSearch(accepted_response()),
                    checkpointer=SqliteCheckpointSaver(database), router_model=router_model,
                )

                def say(message, turn):
                    state = orchestrator.initial_state(
                        message=message, locale=SupportedLocale.ENGLISH, run_id=f"turn-{turn}",
                    )
                    return asyncio.run(orchestrator.graph.ainvoke(
                        state, config={"configurable": {"thread_id": "need"}},
                    ))

                # The opening turns run without the router so both cases start alike.
                orchestrator._router_model = None
                say("Which schemes am I eligible for?", 1)
                self.assertTrue(say("Kerala", 2)["awaiting_support_need"])
                orchestrator._router_model = router_model
                result = say(reply, 3)

                if is_answer:
                    self.assertEqual(result["intent"], "scheme_discovery")
                    self.assertEqual(result["missing_fact"], "age_years")
                    orchestrator._router_model = None
                    self.assertNotEqual(say("नहीं", 4)["intent"], "out_of_scope")
                else:
                    self.assertEqual(result["intent"], "scheme_explanation")


if __name__ == "__main__":
    unittest.main()
