import asyncio
import sqlite3
import unittest
import uuid
from pathlib import Path
from typing import TypedDict

from conversation_state import (
    ConversationAuthorizationError,
    ConversationBusyError,
    ConversationStore,
    IdempotencyConflictError,
    SqliteCheckpointSaver,
    SqliteDatabase,
    run_periodically,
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


    def _complete(self, request_id: str, result: dict[str, object] | None = None) -> None:
        self.store.start_turn(
            conversation_id="conversation-1", owner_id="owner-1",
            request_id=request_id, run_id=request_id,
            locale="en-IN", user_message="Message",
        )
        self.store.complete_turn(
            conversation_id="conversation-1", owner_id="owner-1",
            request_id=request_id, run_id=request_id,
            assistant_message="Response", sources=(), result=result,
        )

    def test_a_deleted_chat_accepts_no_late_checkpoint_or_write(self) -> None:
        saver = SqliteCheckpointSaver(self.database)
        config = {"configurable": {"thread_id": "conversation-1", "checkpoint_ns": ""}}
        self.store.delete_conversation("conversation-1", "owner-1")

        saved = saver.put(config, empty_checkpoint(), {"source": "loop", "step": 1}, {})
        saver.put_writes(saved, (("messages", "late"),), "task-1")

        self.assertIsNone(saver.get_tuple(config))
        with self.database.connection() as connection:
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM checkpoint_writes").fetchone()[0], 0
            )

    def test_purge_removes_orphans_and_drops_old_markers(self) -> None:
        self.store.delete_conversation("conversation-1", "owner-1")
        with self.database.connection(write=True) as connection:
            connection.execute(
                "INSERT INTO checkpoints VALUES ('conversation-1', '', '1', NULL, 't', x'', 't', x'')"
            )

        self.store.purge_expired()
        with self.database.connection() as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0], 0)

        self.now += 86401
        self.store.purge_expired()
        with self.database.connection() as connection:
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM deleted_conversations").fetchone()[0], 0
            )

    def test_a_chat_once_copied_to_the_cloud_expires_and_deletes_locally(self) -> None:
        for name in ("expiring", "deleted"):
            self.store.register_conversation(
                name, "owner-1", "persistent", 1, expires_at=self.now + 10,
            )
        with self.database.connection(write=True) as connection:
            connection.execute("UPDATE conversations SET cloud_copy = 1")

        self.store.delete_conversation("deleted", "owner-1")
        self.now += 11
        self.assertEqual(asyncio.run(self.store.apurge_expired()), 1)

        with self.database.connection() as connection:
            remaining = connection.execute("SELECT conversation_id FROM conversations").fetchall()
        self.assertEqual([row["conversation_id"] for row in remaining], ["conversation-1"])

    def test_the_server_has_no_cloud_database_left(self) -> None:
        root = Path(__file__).resolve().parents[1]
        for name in ("main.py", "provider_io.py", "conversation_state.py", "requirements.txt"):
            with self.subTest(name=name):
                source = (root / name).read_text(encoding="utf-8").lower()
                for word in ("firebase", "firestore", "mirror"):
                    self.assertNotIn(word, source)

    def test_completing_a_turn_keeps_only_the_latest_checkpoint(self) -> None:
        saver = SqliteCheckpointSaver(self.database)
        config = {"configurable": {"thread_id": "conversation-1", "checkpoint_ns": ""}}
        for _ in range(3):
            checkpoint = empty_checkpoint()
            saved = saver.put(config, checkpoint, {"source": "loop", "step": 1}, {})
            saver.put_writes(saved, (("messages", "pending"),), "task-1")

        self._complete("request-1")

        remaining = list(saver.list(config))
        self.assertEqual([item.checkpoint["id"] for item in remaining], [checkpoint["id"]])
        self.assertEqual(len(remaining[0].pending_writes), 1)
        with self.database.connection() as connection:
            self.assertEqual(
                connection.execute("SELECT COUNT(*) FROM checkpoint_writes").fetchone()[0], 1
            )

    def test_checklist_lease_blocks_a_chat_turn_until_released(self) -> None:
        self.store.acquire_run("conversation-1", "checklist-run")
        with self.assertRaises(ConversationBusyError):
            self._complete("request-1")
        with self.assertRaises(ConversationBusyError):
            self.store.acquire_run("conversation-1", "another-run")

        self.store.release_run("conversation-1", "checklist-run")
        self._complete("request-1")
        self.assertEqual(len(self.store.list_turns("conversation-1", "owner-1")), 1)

    def test_checklist_update_changes_the_newest_application_result(self) -> None:
        self._complete("request-1", {"application": {"version": 1}})
        self._complete("request-2", {"application": {"version": 2}})
        self._complete("request-3")

        self.store.update_application("conversation-1", {"version": 3})

        turns = self.store.list_turns("conversation-1", "owner-1")
        self.assertEqual(
            [turn.result for turn in turns],
            [{"application": {"version": 1}}, {"application": {"version": 3}}, {}],
        )

    def test_periodic_purge_survives_a_failure_and_can_be_cancelled(self) -> None:
        calls: list[int] = []

        async def scenario() -> None:
            done = asyncio.Event()

            async def action() -> None:
                calls.append(1)
                if len(calls) == 1:
                    raise RuntimeError("private detail")
                done.set()

            task = asyncio.create_task(run_periodically(action, 0))
            await asyncio.wait_for(done.wait(), 5)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        with self.assertLogs("prakalp_setu", "WARNING") as logs:
            asyncio.run(scenario())
        self.assertIn("RuntimeError", logs.output[0])
        self.assertNotIn("private detail", logs.output[0])


class FileDatabaseTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = Path(__file__).resolve().parents[1] / ".scratch" / "test-state"
        self.path = folder / f"{uuid.uuid4().hex}.sqlite3"
        self.database = SqliteDatabase.from_path(self.path)
        self.store = ConversationStore(self.database)

    def tearDown(self) -> None:
        self.database.close()

    def test_file_database_uses_wal_and_reuses_one_connection_per_thread(self) -> None:
        with self.database.connection() as first:
            self.assertEqual(first.execute("PRAGMA journal_mode").fetchone()[0], "wal")
            self.assertEqual(first.execute("PRAGMA synchronous").fetchone()[0], 1)
            self.assertEqual(first.execute("PRAGMA secure_delete").fetchone()[0], 1)
        with self.database.connection() as second:
            self.assertIs(first, second)

    def test_migration_assumes_existing_persistent_chats_were_mirrored(self) -> None:
        path = self.path.with_name(f"{uuid.uuid4().hex}.sqlite3")
        old = sqlite3.connect(path)
        old.execute(
            "CREATE TABLE conversations (conversation_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, "
            "storage_mode TEXT NOT NULL, retention_days INTEGER, expires_at REAL NOT NULL, "
            "created_at REAL NOT NULL)"
        )
        old.execute("INSERT INTO conversations VALUES ('kept', 'o', 'persistent', 1, 9e9, 0)")
        old.execute("INSERT INTO conversations VALUES ('brief', 'o', 'session_only', NULL, 9e9, 0)")
        old.commit()
        old.close()

        database = SqliteDatabase.from_path(path)
        self.addCleanup(database.close)
        store = ConversationStore(database)

        self.assertTrue(store.get_privacy("kept", "o").cloud_copy)
        self.assertFalse(store.get_privacy("brief", "o").cloud_copy)

    def test_deleted_text_does_not_remain_in_the_database_files(self) -> None:
        marker = "SECRETWELFAREPROFILE"
        self.store.register_conversation("conversation-1", "owner-1")
        self.store.start_turn(
            conversation_id="conversation-1", owner_id="owner-1",
            request_id="request-1", run_id="run-1",
            locale="en-IN", user_message=marker * 20,
        )

        self.store.delete_conversation("conversation-1", "owner-1")

        for path in (self.path, Path(f"{self.path}-wal")):
            if path.exists():
                self.assertNotIn(marker.encode(), path.read_bytes())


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
