from __future__ import annotations

import json
import logging
import secrets
import sqlite3
import threading
import time
import uuid
from collections.abc import (
    AsyncIterator,
    Awaitable,
    Iterator,
    Mapping,
    Sequence,
)
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable

import anyio
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_checkpoint_metadata,
)

logger = logging.getLogger("prakalp_setu")

DELETION_MARKER_SECONDS = 86400


async def run_periodically(
    action: Callable[[], Awaitable[object]], interval_seconds: float,
) -> None:
    """Run now and then on every interval until cancelled. A failure never ends the loop."""

    while True:
        try:
            await action()
        except Exception as error:
            logger.warning("Expired chat purge failed error_type=%s", type(error).__name__)
        await anyio.sleep(interval_seconds)


class ConversationAuthorizationError(PermissionError):
    pass


class ConversationBusyError(RuntimeError):
    pass


class IdempotencyConflictError(RuntimeError):
    pass


@dataclass(frozen=True)
class StoredTurn:
    conversation_id: str
    request_id: str
    sequence: int
    run_id: str
    locale: str
    user_message: str
    status: str
    assistant_message: str | None
    sources: tuple[dict[str, object], ...]
    result: dict[str, object]


@dataclass(frozen=True)
class TurnStart:
    turn: StoredTurn
    cached: bool


@dataclass(frozen=True)
class ConversationPrivacy:
    storage_mode: str
    retention_days: int | None
    expires_at: float
    cloud_copy: bool = False


class SqliteDatabase:
    """Connection factory with a durable schema and bounded lock waits."""

    def __init__(
        self,
        target: str,
        *,
        uri: bool = False,
        keep_alive: bool = False,
    ) -> None:
        self._target = target
        self._uri = uri
        # Shared-cache memory databases cannot use WAL, so they stay serialised.
        self._in_memory = keep_alive
        self._lock = threading.RLock()
        self._connections: dict[threading.Thread, sqlite3.Connection] = {}
        self._connections_lock = threading.Lock()
        self._keeper: sqlite3.Connection | None = None
        if keep_alive:
            self._keeper = self._new_connection()
        else:
            with self.connection() as connection:
                connection.execute("PRAGMA journal_mode = WAL")
        self._setup()

    @classmethod
    def from_path(cls, path: Path) -> SqliteDatabase:
        resolved = path.resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        return cls(str(resolved))

    @classmethod
    def in_memory(cls, name: str | None = None) -> SqliteDatabase:
        database_name = name or uuid.uuid4().hex
        return cls(
            f"file:{database_name}?mode=memory&cache=shared",
            uri=True,
            keep_alive=True,
        )

    def _new_connection(self) -> sqlite3.Connection:
        connection = sqlite3.connect(
            self._target,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
            uri=self._uri,
        )
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 5000")
        connection.execute("PRAGMA secure_delete = ON")
        if not self._in_memory:
            connection.execute("PRAGMA synchronous = NORMAL")
        return connection

    def _thread_connection(self) -> sqlite3.Connection:
        thread = threading.current_thread()
        connection = self._connections.get(thread)
        if connection is None:
            connection = self._new_connection()
            with self._connections_lock:
                # Worker threads retire when idle, so their connections are closed here.
                for dead in [item for item in self._connections if not item.is_alive()]:
                    self._connections.pop(dead).close()
                self._connections[thread] = connection
        return connection

    @contextmanager
    def connection(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        # Queue writers here: ones sleeping in SQLite's busy handler can wait far too long.
        with self._lock if write or self._in_memory else nullcontext():
            connection = self._new_connection() if self._in_memory else self._thread_connection()
            try:
                if write:
                    connection.execute("BEGIN IMMEDIATE")
                yield connection
                if write:
                    connection.commit()
            except BaseException:
                if write:
                    connection.rollback()
                raise
            finally:
                if self._in_memory:
                    connection.close()

    def truncate_wal(self) -> None:
        """Drop deleted text from the write-ahead log. A busy log is retried by the next purge."""

        if self._in_memory:
            return
        try:
            with self.connection() as connection:
                connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
        except sqlite3.OperationalError:
            logger.warning("Write-ahead log was not truncated")

    def _setup(self) -> None:
        with self.connection(write=True) as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS application_secrets (
                    name TEXT PRIMARY KEY,
                    value BLOB NOT NULL
                );

                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    checkpoint_type TEXT NOT NULL,
                    checkpoint_blob BLOB NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata_blob BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );

                CREATE TABLE IF NOT EXISTS checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL,
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    write_index INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    value_type TEXT NOT NULL,
                    value_blob BLOB NOT NULL,
                    task_path TEXT NOT NULL,
                    PRIMARY KEY (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        write_index
                    )
                );

                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    owner_id TEXT NOT NULL,
                    storage_mode TEXT NOT NULL CHECK (
                        storage_mode IN ('session_only', 'persistent')
                    ),
                    retention_days INTEGER,
                    expires_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    cloud_copy INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS conversation_turns (
                    conversation_id TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    sequence_number INTEGER NOT NULL,
                    run_id TEXT NOT NULL,
                    locale TEXT NOT NULL,
                    user_message TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (status IN ('pending', 'completed', 'failed')),
                    assistant_message TEXT,
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    result_json TEXT NOT NULL DEFAULT '{}',
                    created_at REAL NOT NULL,
                    completed_at REAL,
                    PRIMARY KEY (conversation_id, request_id),
                    UNIQUE (conversation_id, sequence_number),
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id)
                );

                CREATE TABLE IF NOT EXISTS active_conversation_runs (
                    conversation_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    acquired_at REAL NOT NULL,
                    FOREIGN KEY (conversation_id)
                        REFERENCES conversations(conversation_id)
                );

                CREATE TABLE IF NOT EXISTS deleted_conversations (
                    conversation_id TEXT PRIMARY KEY,
                    deleted_at REAL NOT NULL
                );
                """
            )
            conversation_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(conversations)")
            }
            if "storage_mode" not in conversation_columns:
                connection.execute(
                    """
                    ALTER TABLE conversations
                    ADD COLUMN storage_mode TEXT NOT NULL DEFAULT 'session_only'
                    """
                )
            if "retention_days" not in conversation_columns:
                connection.execute(
                    "ALTER TABLE conversations ADD COLUMN retention_days INTEGER"
                )
            if "expires_at" not in conversation_columns:
                connection.execute(
                    "ALTER TABLE conversations ADD COLUMN expires_at REAL"
                )
                connection.execute(
                    """
                    UPDATE conversations
                    SET expires_at = created_at + 86400
                    WHERE expires_at IS NULL
                    """
                )
            if "cloud_copy" not in conversation_columns:
                connection.execute(
                    "ALTER TABLE conversations ADD COLUMN cloud_copy INTEGER NOT NULL DEFAULT 0"
                )
                # Older rows never recorded a cloud copy, so the column assumes persistent ones had one.
                connection.execute(
                    "UPDATE conversations SET cloud_copy = 1 WHERE storage_mode = 'persistent'"
                )
            turn_columns = {
                str(row["name"])
                for row in connection.execute("PRAGMA table_info(conversation_turns)")
            }
            if "result_json" not in turn_columns:
                connection.execute(
                    "ALTER TABLE conversation_turns ADD COLUMN result_json TEXT NOT NULL DEFAULT '{}'"
                )

    def session_signing_key(self) -> bytes:
        """Keep the development signing key stable across server restarts."""

        with self.connection(write=True) as connection:
            connection.execute(
                "INSERT OR IGNORE INTO application_secrets (name, value) VALUES (?, ?)",
                ("development_session_signing_key", secrets.token_bytes(32)),
            )
            row = connection.execute(
                "SELECT value FROM application_secrets WHERE name = ?",
                ("development_session_signing_key",),
            ).fetchone()
        if row is None or len(bytes(row["value"])) < 32:
            raise RuntimeError("Stored session signing key is invalid")
        return bytes(row["value"])

    def close(self) -> None:
        with self._connections_lock:
            for connection in self._connections.values():
                connection.close()
            self._connections.clear()
        if self._keeper is not None:
            self._keeper.close()
            self._keeper = None


def _is_deleted(connection: sqlite3.Connection, thread_id: str) -> bool:
    return connection.execute(
        "SELECT 1 FROM deleted_conversations WHERE conversation_id = ?",
        (thread_id,),
    ).fetchone() is not None


def _prune_checkpoints(connection: sqlite3.Connection, thread_id: str) -> None:
    """Keep the latest checkpoint per namespace, which is all that resume reads."""

    for table in ("checkpoint_writes", "checkpoints"):
        connection.execute(
            f"""
            DELETE FROM {table}
            WHERE thread_id = ? AND (checkpoint_ns, checkpoint_id) NOT IN (
                SELECT checkpoint_ns, MAX(checkpoint_id) FROM checkpoints
                WHERE thread_id = ? GROUP BY checkpoint_ns
            )
            """,
            (thread_id, thread_id),
        )


class SqliteCheckpointSaver(BaseCheckpointSaver[int]):
    """LangGraph checkpointer backed by SQLite and safe for async callers."""

    def __init__(self, database: SqliteDatabase) -> None:
        super().__init__()
        self._database = database

    def _checkpoint_tuple(self, row: sqlite3.Row) -> CheckpointTuple:
        thread_id = str(row["thread_id"])
        checkpoint_ns = str(row["checkpoint_ns"])
        checkpoint_id = str(row["checkpoint_id"])
        checkpoint = self.serde.loads_typed(
            (str(row["checkpoint_type"]), bytes(row["checkpoint_blob"]))
        )
        metadata = self.serde.loads_typed(
            (str(row["metadata_type"]), bytes(row["metadata_blob"]))
        )
        with self._database.connection() as connection:
            write_rows = connection.execute(
                """
                SELECT task_id, channel, value_type, value_blob
                FROM checkpoint_writes
                WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                ORDER BY task_id, write_index
                """,
                (thread_id, checkpoint_ns, checkpoint_id),
            ).fetchall()
        pending_writes = [
            (
                str(write_row["task_id"]),
                str(write_row["channel"]),
                self.serde.loads_typed(
                    (
                        str(write_row["value_type"]),
                        bytes(write_row["value_blob"]),
                    )
                ),
            )
            for write_row in write_rows
        ]
        parent_checkpoint_id = row["parent_checkpoint_id"]
        return CheckpointTuple(
            config={
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            },
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=(
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": str(parent_checkpoint_id),
                    }
                }
                if parent_checkpoint_id
                else None
            ),
            pending_writes=pending_writes,
        )

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = get_checkpoint_id(config)
        with self._database.connection() as connection:
            if checkpoint_id:
                row = connection.execute(
                    """
                    SELECT * FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT * FROM checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()
        return self._checkpoint_tuple(row) if row is not None else None

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        clauses: list[str] = []
        parameters: list[object] = []
        if config:
            configurable = config["configurable"]
            clauses.append("thread_id = ?")
            parameters.append(str(configurable["thread_id"]))
            if "checkpoint_ns" in configurable:
                clauses.append("checkpoint_ns = ?")
                parameters.append(str(configurable["checkpoint_ns"]))
            if checkpoint_id := get_checkpoint_id(config):
                clauses.append("checkpoint_id = ?")
                parameters.append(checkpoint_id)
        if before and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < ?")
            parameters.append(before_id)
        where_clause = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT * FROM checkpoints {where_clause} ORDER BY checkpoint_id DESC"
        with self._database.connection() as connection:
            rows = connection.execute(sql, parameters).fetchall()

        yielded = 0
        for row in rows:
            checkpoint_tuple = self._checkpoint_tuple(row)
            if filter and not all(
                checkpoint_tuple.metadata.get(key) == value
                for key, value in filter.items()
            ):
                continue
            if limit is not None and yielded >= limit:
                return
            yielded += 1
            yield checkpoint_tuple

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        del new_versions
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_type, checkpoint_blob = self.serde.dumps_typed(checkpoint)
        metadata_type, metadata_blob = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )
        with self._database.connection(write=True) as connection:
            # A reply still running after deletion must not bring the chat back.
            if not _is_deleted(connection, thread_id):
                connection.execute(
                    """
                    INSERT OR REPLACE INTO checkpoints (
                        thread_id, checkpoint_ns, checkpoint_id,
                        parent_checkpoint_id, checkpoint_type, checkpoint_blob,
                        metadata_type, metadata_blob
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint["id"],
                        configurable.get("checkpoint_id"),
                        checkpoint_type,
                        checkpoint_blob,
                        metadata_type,
                        metadata_blob,
                    ),
                )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        configurable = config["configurable"]
        thread_id = str(configurable["thread_id"])
        checkpoint_ns = str(configurable.get("checkpoint_ns", ""))
        checkpoint_id = str(configurable["checkpoint_id"])
        with self._database.connection(write=True) as connection:
            if _is_deleted(connection, thread_id):
                return
            for index, (channel, value) in enumerate(writes):
                write_index = WRITES_IDX_MAP.get(channel, index)
                value_type, value_blob = self.serde.dumps_typed(value)
                insert_mode = "OR REPLACE" if write_index < 0 else "OR IGNORE"
                connection.execute(
                    f"""
                    INSERT {insert_mode} INTO checkpoint_writes (
                        thread_id, checkpoint_ns, checkpoint_id, task_id,
                        write_index, channel, value_type, value_blob, task_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint_id,
                        task_id,
                        write_index,
                        channel,
                        value_type,
                        value_blob,
                        task_path,
                    ),
                )

    def delete_thread(self, thread_id: str) -> None:
        with self._database.connection(write=True) as connection:
            connection.execute(
                "DELETE FROM checkpoint_writes WHERE thread_id = ?",
                (thread_id,),
            )
            connection.execute(
                "DELETE FROM checkpoints WHERE thread_id = ?",
                (thread_id,),
            )

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await anyio.to_thread.run_sync(self.get_tuple, config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        items = await anyio.to_thread.run_sync(
            lambda: list(self.list(config, filter=filter, before=before, limit=limit))
        )
        for item in items:
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await anyio.to_thread.run_sync(
            self.put,
            config,
            checkpoint,
            metadata,
            new_versions,
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await anyio.to_thread.run_sync(
            self.put_writes,
            config,
            writes,
            task_id,
            task_path,
        )

    async def adelete_thread(self, thread_id: str) -> None:
        await anyio.to_thread.run_sync(self.delete_thread, thread_id)


class ConversationStore:
    def __init__(
        self,
        database: SqliteDatabase,
        *,
        run_lease_seconds: float = 120.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if run_lease_seconds <= 0:
            raise ValueError("run_lease_seconds must be positive")
        self._database = database
        self._run_lease_seconds = run_lease_seconds
        self._clock = clock

    def register_conversation(
        self,
        conversation_id: str,
        owner_id: str,
        storage_mode: str = "session_only",
        retention_days: int | None = None,
        expires_at: float | None = None,
    ) -> None:
        if storage_mode not in {"session_only", "persistent"}:
            raise ValueError("unsupported conversation storage mode")
        if storage_mode == "persistent" and retention_days is None:
            raise ValueError("persistent conversations require retention_days")
        expiration = expires_at if expires_at is not None else self._clock() + 86400
        with self._database.connection(write=True) as connection:
            existing = connection.execute(
                "SELECT owner_id FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            if existing is not None and existing["owner_id"] != owner_id:
                raise ConversationAuthorizationError("conversation owner mismatch")
            connection.execute(
                """
                INSERT OR IGNORE INTO conversations (
                    conversation_id, owner_id, storage_mode, retention_days,
                    expires_at, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    owner_id,
                    storage_mode,
                    retention_days,
                    expiration,
                    self._clock(),
                ),
            )

    def authorize(self, conversation_id: str, owner_id: str) -> None:
        with self._database.connection() as connection:
            row = connection.execute(
                """
                SELECT owner_id, expires_at FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()
        if (
            row is None
            or row["owner_id"] != owner_id
            or float(row["expires_at"]) <= self._clock()
        ):
            raise ConversationAuthorizationError("conversation access denied")

    def get_privacy(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> ConversationPrivacy:
        with self._database.connection() as connection:
            row = connection.execute(
                """
                SELECT owner_id, storage_mode, retention_days, expires_at, cloud_copy
                FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()
        if (
            row is None
            or row["owner_id"] != owner_id
            or float(row["expires_at"]) <= self._clock()
        ):
            raise ConversationAuthorizationError("conversation access denied")
        return ConversationPrivacy(
            storage_mode=str(row["storage_mode"]),
            retention_days=(
                int(row["retention_days"])
                if row["retention_days"] is not None
                else None
            ),
            expires_at=float(row["expires_at"]),
            cloud_copy=bool(row["cloud_copy"]),
        )

    @staticmethod
    def _stored_turn(row: sqlite3.Row) -> StoredTurn:
        raw_sources = json.loads(row["sources_json"])
        sources = tuple(item for item in raw_sources if isinstance(item, dict))
        raw_result = json.loads(row["result_json"])
        return StoredTurn(
            conversation_id=str(row["conversation_id"]),
            request_id=str(row["request_id"]),
            sequence=int(row["sequence_number"]),
            run_id=str(row["run_id"]),
            locale=str(row["locale"]),
            user_message=str(row["user_message"]),
            status=str(row["status"]),
            assistant_message=row["assistant_message"],
            sources=sources,
            result=raw_result if isinstance(raw_result, dict) else {},
        )

    def _take_lease(
        self,
        connection: sqlite3.Connection,
        conversation_id: str,
        request_id: str,
        run_id: str,
    ) -> None:
        now = self._clock()
        connection.execute(
            """
            DELETE FROM active_conversation_runs
            WHERE conversation_id = ? AND acquired_at < ?
            """,
            (conversation_id, now - self._run_lease_seconds),
        )
        active = connection.execute(
            "SELECT 1 FROM active_conversation_runs WHERE conversation_id = ?",
            (conversation_id,),
        ).fetchone()
        if active is not None:
            raise ConversationBusyError("conversation already has an active run")
        connection.execute(
            """
            INSERT INTO active_conversation_runs (
                conversation_id, request_id, run_id, acquired_at
            ) VALUES (?, ?, ?, ?)
            """,
            (conversation_id, request_id, run_id, now),
        )

    def acquire_run(self, conversation_id: str, run_id: str) -> None:
        """Take the chat's run lease for a change that adds no turn."""

        with self._database.connection(write=True) as connection:
            if connection.execute(
                "SELECT 1 FROM conversations WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone() is None:
                raise ConversationAuthorizationError("conversation access denied")
            self._take_lease(connection, conversation_id, run_id, run_id)

    def release_run(self, conversation_id: str, run_id: str) -> None:
        with self._database.connection(write=True) as connection:
            connection.execute(
                "DELETE FROM active_conversation_runs WHERE conversation_id = ? AND run_id = ?",
                (conversation_id, run_id),
            )

    def update_application(
        self, conversation_id: str, application: Mapping[str, object],
    ) -> None:
        """Make a reload show the same ticks as the graph state."""

        with self._database.connection(write=True) as connection:
            rows = connection.execute(
                """
                SELECT request_id, result_json FROM conversation_turns
                WHERE conversation_id = ? AND status = 'completed'
                ORDER BY sequence_number DESC
                """,
                (conversation_id,),
            ).fetchall()
            for row in rows:
                result = json.loads(row["result_json"])
                if isinstance(result, dict) and "application" in result:
                    result["application"] = dict(application)
                    connection.execute(
                        """
                        UPDATE conversation_turns SET result_json = ?
                        WHERE conversation_id = ? AND request_id = ?
                        """,
                        (
                            json.dumps(result, ensure_ascii=False, separators=(",", ":")),
                            conversation_id,
                            row["request_id"],
                        ),
                    )
                    break
            _prune_checkpoints(connection, conversation_id)

    def start_turn(
        self,
        *,
        conversation_id: str,
        owner_id: str,
        request_id: str,
        run_id: str,
        locale: str,
        user_message: str,
    ) -> TurnStart:
        now = self._clock()
        with self._database.connection(write=True) as connection:
            owner_row = connection.execute(
                """
                SELECT owner_id, expires_at FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()
            if (
                owner_row is None
                or owner_row["owner_id"] != owner_id
                or float(owner_row["expires_at"]) <= now
            ):
                raise ConversationAuthorizationError("conversation access denied")

            existing = connection.execute(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id = ? AND request_id = ?
                """,
                (conversation_id, request_id),
            ).fetchone()
            if existing is not None and (
                existing["locale"] != locale
                or existing["user_message"] != user_message
            ):
                raise IdempotencyConflictError(
                    "request_id was already used for a different request"
                )
            if existing is not None and existing["status"] == "completed":
                return TurnStart(turn=self._stored_turn(existing), cached=True)

            self._take_lease(connection, conversation_id, request_id, run_id)
            if existing is None:
                sequence = int(
                    connection.execute(
                        """
                        SELECT COALESCE(MAX(sequence_number), 0) + 1
                        FROM conversation_turns
                        WHERE conversation_id = ?
                        """,
                        (conversation_id,),
                    ).fetchone()[0]
                )
                connection.execute(
                    """
                    INSERT INTO conversation_turns (
                        conversation_id, request_id, sequence_number, run_id,
                        locale, user_message, status, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                    """,
                    (
                        conversation_id,
                        request_id,
                        sequence,
                        run_id,
                        locale,
                        user_message,
                        now,
                    ),
                )
            else:
                connection.execute(
                    """
                    UPDATE conversation_turns
                    SET run_id = ?, locale = ?, user_message = ?, status = 'pending',
                        assistant_message = NULL, sources_json = '[]',
                        result_json = '{}', completed_at = NULL
                    WHERE conversation_id = ? AND request_id = ?
                    """,
                    (run_id, locale, user_message, conversation_id, request_id),
                )
            row = connection.execute(
                """
                SELECT * FROM conversation_turns
                WHERE conversation_id = ? AND request_id = ?
                """,
                (conversation_id, request_id),
            ).fetchone()
        if row is None:
            raise RuntimeError("turn was not created")
        return TurnStart(turn=self._stored_turn(row), cached=False)

    def complete_turn(
        self,
        *,
        conversation_id: str,
        owner_id: str,
        request_id: str,
        run_id: str,
        assistant_message: str,
        sources: Sequence[Mapping[str, object]],
        result: Mapping[str, object] | None = None,
    ) -> None:
        with self._database.connection(write=True) as connection:
            owner_row = connection.execute(
                """
                SELECT owner_id, expires_at FROM conversations
                WHERE conversation_id = ?
                """,
                (conversation_id,),
            ).fetchone()
            if (
                owner_row is None
                or owner_row["owner_id"] != owner_id
                or float(owner_row["expires_at"]) <= self._clock()
            ):
                raise ConversationAuthorizationError("conversation access denied")
            updated = connection.execute(
                """
                UPDATE conversation_turns
                SET status = 'completed', assistant_message = ?, sources_json = ?,
                    result_json = ?, completed_at = ?
                WHERE conversation_id = ? AND request_id = ? AND run_id = ?
                    AND status = 'pending'
                """,
                (
                    assistant_message,
                    json.dumps(list(sources), ensure_ascii=False, separators=(",", ":")),
                    json.dumps(result or {}, ensure_ascii=False, separators=(",", ":")),
                    self._clock(),
                    conversation_id,
                    request_id,
                    run_id,
                ),
            )
            if updated.rowcount != 1:
                raise ConversationBusyError("turn is no longer owned by this run")
            connection.execute(
                """
                DELETE FROM active_conversation_runs
                WHERE conversation_id = ? AND request_id = ? AND run_id = ?
                """,
                (conversation_id, request_id, run_id),
            )
            _prune_checkpoints(connection, conversation_id)

    def fail_turn(
        self,
        *,
        conversation_id: str,
        request_id: str,
        run_id: str,
    ) -> None:
        with self._database.connection(write=True) as connection:
            connection.execute(
                """
                UPDATE conversation_turns
                SET status = 'failed', completed_at = ?
                WHERE conversation_id = ? AND request_id = ? AND run_id = ?
                    AND status = 'pending'
                """,
                (self._clock(), conversation_id, request_id, run_id),
            )
            connection.execute(
                """
                DELETE FROM active_conversation_runs
                WHERE conversation_id = ? AND request_id = ? AND run_id = ?
                """,
                (conversation_id, request_id, run_id),
            )

    def list_turns(
        self, conversation_id: str, owner_id: str, *, limit: int | None = None,
    ) -> tuple[StoredTurn, ...]:
        self.authorize(conversation_id, owner_id)
        if limit is not None and not 1 <= limit <= 1000:
            raise ValueError("history limit must be between 1 and 1000")
        with self._database.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM conversation_turns WHERE conversation_id = ? "
                + ("ORDER BY sequence_number" if limit is None else "ORDER BY sequence_number DESC LIMIT ?"),
                (conversation_id,) if limit is None else (conversation_id, limit),
            ).fetchall()
        if limit is not None:
            rows.reverse()
        return tuple(self._stored_turn(row) for row in rows)

    def _delete_conversation_rows(
        self,
        connection: sqlite3.Connection,
        conversation_id: str,
    ) -> None:
        connection.execute(
            "INSERT OR REPLACE INTO deleted_conversations (conversation_id, deleted_at) VALUES (?, ?)",
            (conversation_id, self._clock()),
        )
        connection.execute(
            "DELETE FROM checkpoint_writes WHERE thread_id = ?",
            (conversation_id,),
        )
        connection.execute(
            "DELETE FROM checkpoints WHERE thread_id = ?",
            (conversation_id,),
        )
        connection.execute(
            "DELETE FROM active_conversation_runs WHERE conversation_id = ?",
            (conversation_id,),
        )
        connection.execute(
            "DELETE FROM conversation_turns WHERE conversation_id = ?",
            (conversation_id,),
        )
        connection.execute(
            "DELETE FROM conversations WHERE conversation_id = ?",
            (conversation_id,),
        )

    def delete_conversation(self, conversation_id: str, owner_id: str) -> None:
        self.authorize(conversation_id, owner_id)
        with self._database.connection(write=True) as connection:
            self._delete_conversation_rows(connection, conversation_id)
        self._database.truncate_wal()

    def purge_expired(self) -> int:
        with self._database.connection(write=True) as connection:
            rows = connection.execute(
                "SELECT conversation_id FROM conversations WHERE expires_at <= ?",
                (self._clock(),),
            ).fetchall()
            expired = [str(row["conversation_id"]) for row in rows]
            for conversation_id in expired:
                self._delete_conversation_rows(connection, conversation_id)
            for table in ("checkpoint_writes", "checkpoints"):
                connection.execute(
                    f"DELETE FROM {table} WHERE thread_id IN "
                    "(SELECT conversation_id FROM deleted_conversations)"
                )
            connection.execute(
                "DELETE FROM deleted_conversations WHERE deleted_at < ?",
                (self._clock() - DELETION_MARKER_SECONDS,),
            )
        self._database.truncate_wal()
        return len(expired)

    async def apurge_expired(self) -> int:
        return await anyio.to_thread.run_sync(self.purge_expired)

    async def aacquire_run(self, conversation_id: str, run_id: str) -> None:
        await anyio.to_thread.run_sync(self.acquire_run, conversation_id, run_id)

    async def arelease_run(self, conversation_id: str, run_id: str) -> None:
        await anyio.to_thread.run_sync(self.release_run, conversation_id, run_id)

    async def aupdate_application(
        self, conversation_id: str, application: Mapping[str, object],
    ) -> None:
        await anyio.to_thread.run_sync(
            self.update_application, conversation_id, application,
        )

    async def aregister_conversation(
        self,
        conversation_id: str,
        owner_id: str,
        storage_mode: str = "session_only",
        retention_days: int | None = None,
        expires_at: float | None = None,
    ) -> None:
        await anyio.to_thread.run_sync(
            partial(
                self.register_conversation,
                conversation_id,
                owner_id,
                storage_mode,
                retention_days,
                expires_at,
            )
        )

    async def aauthorize(self, conversation_id: str, owner_id: str) -> None:
        await anyio.to_thread.run_sync(self.authorize, conversation_id, owner_id)

    async def aget_privacy(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> ConversationPrivacy:
        return await anyio.to_thread.run_sync(
            self.get_privacy,
            conversation_id,
            owner_id,
        )

    async def astart_turn(self, **kwargs: str) -> TurnStart:
        return await anyio.to_thread.run_sync(partial(self.start_turn, **kwargs))

    async def acomplete_turn(self, **kwargs: Any) -> None:
        await anyio.to_thread.run_sync(partial(self.complete_turn, **kwargs))

    async def afail_turn(self, **kwargs: str) -> None:
        await anyio.to_thread.run_sync(partial(self.fail_turn, **kwargs))

    async def alist_turns(
        self,
        conversation_id: str,
        owner_id: str,
        *,
        limit: int | None = None,
    ) -> tuple[StoredTurn, ...]:
        return await anyio.to_thread.run_sync(
            partial(self.list_turns, conversation_id, owner_id, limit=limit),
        )

    async def adelete_conversation(
        self,
        conversation_id: str,
        owner_id: str,
    ) -> None:
        await anyio.to_thread.run_sync(
            self.delete_conversation,
            conversation_id,
            owner_id,
        )
