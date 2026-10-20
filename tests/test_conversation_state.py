import asyncio
import unittest
from typing import TypedDict

from conversation_state import (
    ConversationAuthorizationError,
    ConversationBusyError,
    ConversationStore,
    IdempotencyConflictError,
    SqliteCheckpointSaver,
    SqliteDatabase,
)
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.graph import END, START, StateGraph


class ConversationStoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 1_800_000_000.0
        self.database = SqliteDatabase.in_memory()
        self.store = ConversationStore(
            self.database,
            run_lease_seconds=120,
            clock=lambda: self.now,
        )
        self.store.register_conversation("conversation-1", "owner-1")

    def tearDown(self) -> None:
        self.database.close()

    def test_conversation_is_durably_owner_bound(self) -> None:
        self.store.authorize("conversation-1", "owner-1")

        with self.assertRaises(ConversationAuthorizationError):
            self.store.authorize("conversation-1", "owner-2")
        with self.assertRaises(ConversationAuthorizationError):
            self.store.register_conversation("conversation-1", "owner-2")

        recreated_store = ConversationStore(self.database)
        recreated_store.authorize("conversation-1", "owner-1")

    def test_development_signing_key_is_generated_once_in_the_database(self) -> None:
        key = self.database.session_signing_key()
        self.assertEqual(len(key), 32)
        self.assertEqual(self.database.session_signing_key(), key)

    def test_recent_history_is_bounded_and_owner_authorized(self) -> None:
        for index in range(3):
            started = self.store.start_turn(
                conversation_id="conversation-1", owner_id="owner-1",
                request_id=f"history-{index}", run_id=f"history-{index}",
                locale="en-IN", user_message=f"Message {index}",
            )
            self.store.complete_turn(
                conversation_id="conversation-1", owner_id="owner-1",
                request_id=started.turn.request_id, run_id=started.turn.run_id,
                assistant_message=f"Response {index}", sources=(),
            )
        recent = self.store.list_turns("conversation-1", "owner-1", limit=2)
        self.assertEqual([turn.sequence for turn in recent], [2, 3])
        with self.assertRaises(ConversationAuthorizationError):
            self.store.list_turns("conversation-1", "owner-2", limit=2)

    def test_turns_are_ordered_and_completed_requests_are_idempotent(self) -> None:
        first = self.store.start_turn(
            conversation_id="conversation-1",
            owner_id="owner-1",
            request_id="request-1",
            run_id="run-1",
            locale="en-IN",
            user_message="First message",
        )
        self.assertFalse(first.cached)
        self.assertEqual(first.turn.sequence, 1)

        self.store.complete_turn(
            conversation_id="conversation-1",
            owner_id="owner-1",
            request_id="request-1",
            run_id="run-1",
            assistant_message="First response",
            sources=({"scheme_id": "scheme-1"},),
            result={"eligibility": {"level": "possible"}},
        )
        cached = self.store.start_turn(
            conversation_id="conversation-1",
            owner_id="owner-1",
            request_id="request-1",
            run_id="new-run-is-ignored",
            locale="en-IN",
            user_message="First message",
        )
        self.assertTrue(cached.cached)
        self.assertEqual(cached.turn.assistant_message, "First response")
        self.assertEqual(cached.turn.sources, ({"scheme_id": "scheme-1"},))
        self.assertEqual(
            cached.turn.result,
            {"eligibility": {"level": "possible"}},
        )

        second = self.store.start_turn(
            conversation_id="conversation-1",
            owner_id="owner-1",
            request_id="request-2",
            run_id="run-2",
            locale="hi-IN",
            user_message="Second message",
        )
        self.assertEqual(second.turn.sequence, 2)
        self.store.complete_turn(
            conversation_id="conversation-1",
            owner_id="owner-1",
            request_id="request-2",
            run_id="run-2",
            assistant_message="Second response",
            sources=(),
        )

        turns = self.store.list_turns("conversation-1", "owner-1")
        self.assertEqual([turn.sequence for turn in turns], [1, 2])
        self.assertEqual([turn.request_id for turn in turns], ["request-1", "request-2"])

    def test_concurrent_runs_and_conflicting_idempotency_keys_fail_closed(self) -> None:
        self.store.start_turn(
            conversation_id="conversation-1",
            owner_id="owner-1",
            request_id="request-1",
            run_id="run-1",
            locale="en-IN",
            user_message="Original message",
        )

        with self.assertRaises(ConversationBusyError):
            self.store.start_turn(
                conversation_id="conversation-1",
                owner_id="owner-1",
                request_id="request-2",
                run_id="run-2",
                locale="en-IN",
                user_message="Concurrent message",
            )

        self.store.fail_turn(
            conversation_id="conversation-1",
            request_id="request-1",
            run_id="run-1",
        )
        with self.assertRaises(IdempotencyConflictError):
            self.store.start_turn(
                conversation_id="conversation-1",
                owner_id="owner-1",
                request_id="request-1",
                run_id="run-3",
                locale="en-IN",
                user_message="Changed message",
            )

    def test_stale_run_lease_can_be_recovered_without_reordering_turns(self) -> None:
        self.store.start_turn(
            conversation_id="conversation-1",
            owner_id="owner-1",
            request_id="request-1",
            run_id="run-1",
            locale="en-IN",
            user_message="Interrupted message",
        )
        self.now += 121

        recovered = self.store.start_turn(
            conversation_id="conversation-1",
            owner_id="owner-1",
            request_id="request-1",
            run_id="run-2",
            locale="en-IN",
            user_message="Interrupted message",
        )

        self.assertFalse(recovered.cached)
        self.assertEqual(recovered.turn.sequence, 1)
        self.assertEqual(recovered.turn.run_id, "run-2")

    def test_consent_and_retention_are_stored_with_the_conversation(self) -> None:
        self.store.register_conversation(
            "conversation-persistent",
            "owner-2",
            storage_mode="persistent",
            retention_days=30,
            expires_at=self.now + 30 * 86400,
        )

        privacy = self.store.get_privacy("conversation-persistent", "owner-2")

        self.assertEqual(privacy.storage_mode, "persistent")
        self.assertEqual(privacy.retention_days, 30)
        self.assertEqual(privacy.expires_at, self.now + 30 * 86400)

    def test_expired_data_is_purged_and_no_longer_authorized(self) -> None:
        self.store.start_turn(
            conversation_id="conversation-1",
            owner_id="owner-1",
            request_id="request-1",
            run_id="run-1",
            locale="en-IN",
            user_message="Temporary message",
        )
        self.store.fail_turn(
            conversation_id="conversation-1",
            request_id="request-1",
            run_id="run-1",
        )
        self.now += 86401

        self.assertEqual(self.store.purge_expired(), 1)
        with self.assertRaises(ConversationAuthorizationError):
            self.store.authorize("conversation-1", "owner-1")

    def test_owner_can_delete_their_conversation_data(self) -> None:
        self.store.delete_conversation("conversation-1", "owner-1")

        with self.assertRaises(ConversationAuthorizationError):
            self.store.authorize("conversation-1", "owner-1")


class SqliteCheckpointSaverTests(unittest.TestCase):
    def setUp(self) -> None:
        self.database = SqliteDatabase.in_memory()

    def tearDown(self) -> None:
        self.database.close()

    def test_checkpoint_and_pending_writes_survive_saver_recreation(self) -> None:
        saver = SqliteCheckpointSaver(self.database)
        checkpoint = empty_checkpoint()
        checkpoint["channel_values"] = {"messages": ["saved message"]}
        config = {"configurable": {"thread_id": "thread-1", "checkpoint_ns": ""}}

        saved_config = saver.put(
            config,
            checkpoint,
            {"source": "input", "step": 0},
            {},
        )
        saver.put_writes(
            saved_config,
            (("messages", "pending message"),),
            "task-1",
        )

        recreated_saver = SqliteCheckpointSaver(self.database)
        restored = recreated_saver.get_tuple(
            {"configurable": {"thread_id": "thread-1"}}
        )

        self.assertIsNotNone(restored)
        assert restored is not None
        self.assertEqual(
            restored.checkpoint["channel_values"]["messages"],
            ["saved message"],
        )
        self.assertEqual(restored.metadata["step"], 0)
        self.assertEqual(
            restored.pending_writes,
            [("task-1", "messages", "pending message")],
        )

    def test_checkpointer_restores_compiled_graph_state(self) -> None:
        class CounterState(TypedDict):
            value: int

        def increment(state: CounterState) -> CounterState:
            return {"value": state["value"] + 1}

        builder = StateGraph(CounterState)
        builder.add_node("increment", increment)
        builder.add_edge(START, "increment")
        builder.add_edge("increment", END)
        config = {"configurable": {"thread_id": "graph-thread"}}

        async def run_scenario() -> None:
            first_graph = builder.compile(
                checkpointer=SqliteCheckpointSaver(self.database)
            )
            result = await first_graph.ainvoke({"value": 4}, config=config)
            self.assertEqual(result["value"], 5)

            recreated_graph = builder.compile(
                checkpointer=SqliteCheckpointSaver(self.database)
            )
            snapshot = await recreated_graph.aget_state(config)
            self.assertEqual(snapshot.values["value"], 5)

        asyncio.run(run_scenario())


if __name__ == "__main__":
    unittest.main()
