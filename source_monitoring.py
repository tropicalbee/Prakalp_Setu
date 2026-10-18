from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import sqlite3
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import urlparse


MAX_SNAPSHOT_BYTES = 5 * 1024 * 1024
MAX_DIFF_LINES = 200
_OFFICIAL_HOST_SUFFIXES = (".gov.in", ".nic.in")


class SourceMonitoringError(RuntimeError):
    pass


class InvalidReviewTransition(SourceMonitoringError):
    pass


@dataclass(frozen=True)
class ChangeDetection:
    source_id: str
    source_url: str
    candidate_sha256: str
    changed: bool
    proposal_id: str | None
    status: str
    added_lines: int
    removed_lines: int
    diff_lines: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "source_id": self.source_id,
            "source_url": self.source_url,
            "candidate_sha256": self.candidate_sha256,
            "changed": self.changed,
            "proposal_id": self.proposal_id,
            "status": self.status,
            "added_lines": self.added_lines,
            "removed_lines": self.removed_lines,
            "diff_lines": list(self.diff_lines),
        }


@dataclass(frozen=True)
class ArtifactVerification:
    canonical_sha256: str
    index_version: str
    document_count: int

    def __post_init__(self) -> None:
        if len(self.canonical_sha256) != 64 or any(
            character not in "0123456789abcdef" for character in self.canonical_sha256
        ):
            raise ValueError("canonical_sha256 must be a lowercase SHA-256 digest")
        if not self.index_version.strip():
            raise ValueError("index_version is required")
        if (
            not isinstance(self.document_count, int)
            or isinstance(self.document_count, bool)
            or self.document_count <= 0
        ):
            raise ValueError("document_count must be greater than zero")


def validate_official_source_url(source_url: str) -> str:
    parsed = urlparse(source_url.strip())
    hostname = (parsed.hostname or "").casefold()
    if parsed.scheme != "https" or not hostname:
        raise ValueError("official source URL must use HTTPS")
    if not any(hostname == suffix[1:] or hostname.endswith(suffix) for suffix in _OFFICIAL_HOST_SUFFIXES):
        raise ValueError("source URL is not on an approved official government domain")
    if parsed.username or parsed.password or parsed.fragment:
        raise ValueError("official source URL must not contain credentials or fragments")
    return parsed.geturl()


def normalize_snapshot(content: bytes) -> str:
    if not content or len(content) > MAX_SNAPSHOT_BYTES:
        raise ValueError("snapshot must be non-empty and no larger than 5 MiB")
    try:
        text = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("snapshot must be UTF-8 text") from error
    normalized = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    normalized = "\n".join(line.rstrip() for line in normalized.split("\n")).strip()
    if not normalized:
        raise ValueError("snapshot must contain meaningful text")
    return normalized + "\n"


def verify_artifact_documents(
    canonical_content: bytes,
    manifest: Mapping[str, object],
) -> ArtifactVerification:
    if manifest.get("status") != "complete":
        raise ValueError("index manifest is not complete")
    expected_hash = manifest.get("canonical_file_sha256")
    actual_hash = hashlib.sha256(canonical_content).hexdigest()
    if not isinstance(expected_hash, str) or actual_hash != expected_hash:
        raise ValueError("canonical artifact does not match the index manifest")
    index_version = manifest.get("index_version")
    document_count = manifest.get("document_count")
    if not isinstance(index_version, str) or not index_version:
        raise ValueError("index manifest has no valid version")
    if not isinstance(document_count, int) or isinstance(document_count, bool) or document_count <= 0:
        raise ValueError("index manifest has no valid document count")
    return ArtifactVerification(
        canonical_sha256=actual_hash,
        index_version=index_version,
        document_count=document_count,
    )


def verify_publication_artifacts(
    canonical_path: Path,
    manifest_path: Path,
) -> ArtifactVerification:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError("index manifest is invalid JSON") from error
    if not isinstance(manifest, Mapping):
        raise ValueError("index manifest must be a JSON object")
    return verify_artifact_documents(canonical_path.read_bytes(), manifest)


class SourceReviewStore:
    """Append-audited source review gate. It never fetches or publishes content."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._connection = connection
        self._connection.row_factory = sqlite3.Row
        self._setup()

    @classmethod
    def in_memory(cls) -> "SourceReviewStore":
        return cls(sqlite3.connect(":memory:"))

    @classmethod
    def from_path(cls, path: Path) -> "SourceReviewStore":
        resolved = path.resolve()
        resolved.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(resolved))
        return cls(connection)

    def close(self) -> None:
        self._connection.close()

    def _setup(self) -> None:
        self._connection.executescript(
            """
            PRAGMA foreign_keys = ON;

            CREATE TABLE IF NOT EXISTS monitored_sources (
                source_id TEXT PRIMARY KEY,
                source_url TEXT NOT NULL UNIQUE,
                active_snapshot_sha256 TEXT,
                active_index_version TEXT,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS source_snapshots (
                source_id TEXT NOT NULL,
                snapshot_sha256 TEXT NOT NULL,
                observed_at TEXT NOT NULL,
                normalized_content TEXT NOT NULL,
                PRIMARY KEY (source_id, snapshot_sha256),
                FOREIGN KEY (source_id) REFERENCES monitored_sources(source_id)
            );

            CREATE TABLE IF NOT EXISTS source_change_proposals (
                proposal_id TEXT PRIMARY KEY,
                source_id TEXT NOT NULL,
                base_snapshot_sha256 TEXT,
                candidate_snapshot_sha256 TEXT NOT NULL,
                status TEXT NOT NULL CHECK (
                    status IN ('pending', 'approved', 'rejected', 'published', 'activated')
                ),
                added_lines INTEGER NOT NULL,
                removed_lines INTEGER NOT NULL,
                diff_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                reviewed_at TEXT,
                reviewer_id TEXT,
                review_reason TEXT,
                canonical_sha256 TEXT,
                index_version TEXT,
                document_count INTEGER,
                FOREIGN KEY (source_id) REFERENCES monitored_sources(source_id)
            );

            CREATE TABLE IF NOT EXISTS source_review_audit (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                proposal_id TEXT NOT NULL,
                action TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                reason TEXT,
                details_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (proposal_id) REFERENCES source_change_proposals(proposal_id)
            );
            """
        )

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).isoformat()

    def _audit(
        self,
        proposal_id: str,
        action: str,
        actor_id: str,
        *,
        reason: str | None = None,
        details: Mapping[str, object] | None = None,
    ) -> None:
        self._connection.execute(
            """
            INSERT INTO source_review_audit (
                proposal_id, action, actor_id, reason, details_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                proposal_id,
                action,
                actor_id,
                reason,
                json.dumps(details or {}, ensure_ascii=False, separators=(",", ":")),
                self._now(),
            ),
        )

    def observe(
        self,
        *,
        source_id: str,
        source_url: str,
        content: bytes,
        observer_id: str,
    ) -> ChangeDetection:
        source_id = source_id.strip()
        observer_id = observer_id.strip()
        if not source_id or not observer_id:
            raise ValueError("source_id and observer_id are required")
        source_url = validate_official_source_url(source_url)
        candidate_content = normalize_snapshot(content)
        candidate_hash = hashlib.sha256(candidate_content.encode("utf-8")).hexdigest()
        now = self._now()
        source = self._connection.execute(
            "SELECT * FROM monitored_sources WHERE source_id = ?",
            (source_id,),
        ).fetchone()
        if source is None:
            self._connection.execute(
                """
                INSERT INTO monitored_sources (
                    source_id, source_url, active_snapshot_sha256, created_at
                ) VALUES (?, ?, NULL, ?)
                """,
                (source_id, source_url, now),
            )
            base_hash = None
            base_content = ""
        else:
            if source["source_url"] != source_url:
                raise SourceMonitoringError("source ID is already bound to a different URL")
            base_hash = source["active_snapshot_sha256"]
            if base_hash:
                base_row = self._connection.execute(
                    """
                    SELECT normalized_content FROM source_snapshots
                    WHERE source_id = ? AND snapshot_sha256 = ?
                    """,
                    (source_id, base_hash),
                ).fetchone()
                if base_row is None:
                    raise SourceMonitoringError("active snapshot record is missing")
                base_content = str(base_row["normalized_content"])
            else:
                base_content = ""

        if base_hash == candidate_hash:
            return ChangeDetection(
                source_id=source_id,
                source_url=source_url,
                candidate_sha256=candidate_hash,
                changed=False,
                proposal_id=None,
                status="unchanged",
                added_lines=0,
                removed_lines=0,
                diff_lines=(),
            )

        self._connection.execute(
            """
            INSERT OR IGNORE INTO source_snapshots (
                snapshot_sha256, source_id, observed_at, normalized_content
            ) VALUES (?, ?, ?, ?)
            """,
            (candidate_hash, source_id, now, candidate_content),
        )
        diff = tuple(
            difflib.unified_diff(
                base_content.splitlines(),
                candidate_content.splitlines(),
                fromfile=base_hash or "unpublished",
                tofile=candidate_hash,
                lineterm="",
            )
        )
        added = sum(line.startswith("+") and not line.startswith("+++") for line in diff)
        removed = sum(line.startswith("-") and not line.startswith("---") for line in diff)
        proposal_payload = f"{source_id}\0{base_hash or ''}\0{candidate_hash}"
        proposal_id = hashlib.sha256(proposal_payload.encode("utf-8")).hexdigest()[:24]
        existing = self._connection.execute(
            "SELECT status, diff_json FROM source_change_proposals WHERE proposal_id = ?",
            (proposal_id,),
        ).fetchone()
        if existing is None:
            stored_diff = list(diff[:MAX_DIFF_LINES])
            self._connection.execute(
                """
                INSERT INTO source_change_proposals (
                    proposal_id, source_id, base_snapshot_sha256,
                    candidate_snapshot_sha256, status, added_lines,
                    removed_lines, diff_json, created_at
                ) VALUES (?, ?, ?, ?, 'pending', ?, ?, ?, ?)
                """,
                (
                    proposal_id,
                    source_id,
                    base_hash,
                    candidate_hash,
                    added,
                    removed,
                    json.dumps(stored_diff, ensure_ascii=False, separators=(",", ":")),
                    now,
                ),
            )
            self._audit(
                proposal_id,
                "observed",
                observer_id,
                details={"added_lines": added, "removed_lines": removed},
            )
            status = "pending"
        else:
            stored_diff = json.loads(existing["diff_json"])
            status = str(existing["status"])
        self._connection.commit()
        return ChangeDetection(
            source_id=source_id,
            source_url=source_url,
            candidate_sha256=candidate_hash,
            changed=True,
            proposal_id=proposal_id,
            status=status,
            added_lines=added,
            removed_lines=removed,
            diff_lines=tuple(str(line) for line in stored_diff),
        )

    def review(
        self,
        proposal_id: str,
        *,
        decision: str,
        reviewer_id: str,
        reason: str,
    ) -> None:
        decision = decision.casefold().strip()
        reviewer_id = reviewer_id.strip()
        reason = reason.strip()
        if decision not in {"approve", "reject"}:
            raise ValueError("decision must be approve or reject")
        if not reviewer_id or not reason:
            raise ValueError("reviewer_id and reason are required")
        row = self._proposal(proposal_id)
        if row["status"] != "pending":
            raise InvalidReviewTransition("only pending proposals can be reviewed")
        status = "approved" if decision == "approve" else "rejected"
        self._connection.execute(
            """
            UPDATE source_change_proposals
            SET status = ?, reviewed_at = ?, reviewer_id = ?, review_reason = ?
            WHERE proposal_id = ?
            """,
            (status, self._now(), reviewer_id, reason, proposal_id),
        )
        self._audit(proposal_id, status, reviewer_id, reason=reason)
        self._connection.commit()

    def record_publication(
        self,
        proposal_id: str,
        *,
        artifacts: ArtifactVerification,
        actor_id: str,
    ) -> None:
        actor_id = actor_id.strip()
        if not actor_id:
            raise ValueError("actor_id is required")
        row = self._proposal(proposal_id)
        if row["status"] != "approved":
            raise InvalidReviewTransition("publication requires an approved proposal")
        self._connection.execute(
            """
            UPDATE source_change_proposals
            SET status = 'published', canonical_sha256 = ?, index_version = ?,
                document_count = ?
            WHERE proposal_id = ?
            """,
            (
                artifacts.canonical_sha256,
                artifacts.index_version,
                artifacts.document_count,
                proposal_id,
            ),
        )
        self._audit(
            proposal_id,
            "published",
            actor_id,
            details={
                "canonical_sha256": artifacts.canonical_sha256,
                "index_version": artifacts.index_version,
                "document_count": artifacts.document_count,
            },
        )
        self._connection.commit()

    def approve_activation(
        self,
        proposal_id: str,
        *,
        reviewer_id: str,
        canary_report: Mapping[str, object],
    ) -> None:
        reviewer_id = reviewer_id.strip()
        if not reviewer_id:
            raise ValueError("reviewer_id is required")
        if canary_report.get("passed") is not True:
            raise InvalidReviewTransition("activation requires a passing canary report")
        try:
            serialized_canary = json.dumps(
                canary_report,
                ensure_ascii=False,
                separators=(",", ":"),
            )
        except (TypeError, ValueError) as error:
            raise ValueError("canary report must be JSON serializable") from error
        if len(serialized_canary) > 65_536:
            raise ValueError("canary report is too large")
        row = self._proposal(proposal_id)
        if row["status"] != "published":
            raise InvalidReviewTransition("activation requires a published proposal")
        self._connection.execute(
            """
            UPDATE source_change_proposals SET status = 'activated'
            WHERE proposal_id = ?
            """,
            (proposal_id,),
        )
        self._connection.execute(
            """
            UPDATE monitored_sources
            SET active_snapshot_sha256 = ?, active_index_version = ?
            WHERE source_id = ?
            """,
            (
                row["candidate_snapshot_sha256"],
                row["index_version"],
                row["source_id"],
            ),
        )
        self._audit(
            proposal_id,
            "activation_approved",
            reviewer_id,
            details={"canary_report": dict(canary_report)},
        )
        self._connection.commit()

    def _proposal(self, proposal_id: str) -> sqlite3.Row:
        row = self._connection.execute(
            "SELECT * FROM source_change_proposals WHERE proposal_id = ?",
            (proposal_id,),
        ).fetchone()
        if row is None:
            raise SourceMonitoringError("proposal was not found")
        return row

    def proposal(self, proposal_id: str) -> dict[str, object]:
        row = self._proposal(proposal_id)
        result = {key: row[key] for key in row.keys()}
        result["diff"] = json.loads(str(result.pop("diff_json")))
        return result

    def audit_events(self, proposal_id: str) -> tuple[dict[str, object], ...]:
        self._proposal(proposal_id)
        rows = self._connection.execute(
            """
            SELECT action, actor_id, reason, details_json, created_at
            FROM source_review_audit
            WHERE proposal_id = ? ORDER BY event_id
            """,
            (proposal_id,),
        ).fetchall()
        return tuple(
            {
                "action": row["action"],
                "actor_id": row["actor_id"],
                "reason": row["reason"],
                "details": json.loads(row["details_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Record and review supplied official-source snapshots without fetching or auto-publishing."
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path("data/source_reviews.sqlite3"),
    )
    commands = parser.add_subparsers(dest="command", required=True)

    observe = commands.add_parser("observe")
    observe.add_argument("--source-id", required=True)
    observe.add_argument("--source-url", required=True)
    observe.add_argument("--snapshot", type=Path, required=True)
    observe.add_argument("--observer", required=True)

    review = commands.add_parser("review")
    review.add_argument("--proposal-id", required=True)
    review.add_argument("--decision", choices=("approve", "reject"), required=True)
    review.add_argument("--reviewer", required=True)
    review.add_argument("--reason", required=True)

    publish = commands.add_parser("publish")
    publish.add_argument("--proposal-id", required=True)
    publish.add_argument("--canonical", type=Path, required=True)
    publish.add_argument("--manifest", type=Path, required=True)
    publish.add_argument("--actor", required=True)

    activate = commands.add_parser("activate")
    activate.add_argument("--proposal-id", required=True)
    activate.add_argument("--canary-report", type=Path, required=True)
    activate.add_argument("--reviewer", required=True)

    show = commands.add_parser("show")
    show.add_argument("--proposal-id", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    store = SourceReviewStore.from_path(args.database)
    try:
        if args.command == "observe":
            output = store.observe(
                source_id=args.source_id,
                source_url=args.source_url,
                content=args.snapshot.read_bytes(),
                observer_id=args.observer,
            ).to_dict()
        elif args.command == "review":
            store.review(
                args.proposal_id,
                decision=args.decision,
                reviewer_id=args.reviewer,
                reason=args.reason,
            )
            output = store.proposal(args.proposal_id)
        elif args.command == "publish":
            artifacts = verify_publication_artifacts(args.canonical, args.manifest)
            store.record_publication(
                args.proposal_id,
                artifacts=artifacts,
                actor_id=args.actor,
            )
            output = store.proposal(args.proposal_id)
        elif args.command == "activate":
            canary_report = json.loads(args.canary_report.read_text(encoding="utf-8"))
            if not isinstance(canary_report, Mapping):
                raise ValueError("canary report must be a JSON object")
            store.approve_activation(
                args.proposal_id,
                reviewer_id=args.reviewer,
                canary_report=canary_report,
            )
            output = store.proposal(args.proposal_id)
        else:
            output = {
                "proposal": store.proposal(args.proposal_id),
                "audit": list(store.audit_events(args.proposal_id)),
            }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, SourceMonitoringError, json.JSONDecodeError) as error:
        print(str(error))
        return 2
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
