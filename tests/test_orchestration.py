import asyncio
import json
import unittest

from langchain_core.messages import AIMessage

from api_contracts import SupportedLocale
from conversation_state import SqliteCheckpointSaver, SqliteDatabase
from orchestration import (
    MAX_EVIDENCE_CHARS,
    BoundedOrchestrator,
    OrchestrationBudgets,
    _bounded_evidence_json,
    _bounded_workflow_json,
)
from retrieval import RetrievalEvidence, SearchResponse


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

    def search(self, query: str) -> SearchResponse:
        self.calls.append(query)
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
    def test_bounded_evidence_remains_valid_json(self) -> None:
        encoded = _bounded_evidence_json(
            [{"scheme_id": "one", "supporting_text": "x" * 50_000}]
        )

        decoded = json.loads(encoded)
        self.assertLessEqual(len(encoded), MAX_EVIDENCE_CHARS)
        self.assertEqual(decoded[0]["scheme_id"], "one")
        self.assertEqual(len(decoded[0]["supporting_text"]), 2_000)

    def test_bounded_workflow_payload_remains_valid_json(self) -> None:
        encoded = _bounded_workflow_json(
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
            return first, second

        first, second = asyncio.run(scenario())

        self.assertEqual(first["intent"], "scheme_discovery")
        self.assertEqual(first["missing_fact"], "state")
        self.assertEqual(
            first["response_text"],
            "Which state or union territory do you live in?",
        )
        self.assertEqual(search.calls, ["Are there government welfare schemes for students? Madhya Pradesh"])
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(second["profile_facts"][0]["value"], "Madhya Pradesh")
        self.assertEqual(
            [trace["node"] for trace in first["trace"]],
            ["route", "ask"],
        )

    def test_out_of_scope_request_uses_deterministic_fallback(self) -> None:
        model = FakeModel()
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
        self.assertEqual(model.calls, [])
        self.assertEqual(result["intent"], "out_of_scope")
        self.assertEqual(result["response_text"].count("?"), 1)
        self.assertEqual(result["trace"][-1]["outcome"], "out_of_scope")

    def test_greeting_gets_a_localized_greeting_without_search_or_model(self) -> None:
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
        self.assertEqual(model.calls, [])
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
        self.assertEqual(model.calls, [])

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
        self.assertEqual(len(model.calls), 2)
        self.assertEqual(
            [trace["node"] for trace in second["trace"][-3:]],
            ["route", "application", "compose"],
        )


if __name__ == "__main__":
    unittest.main()
