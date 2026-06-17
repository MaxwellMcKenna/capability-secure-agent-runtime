"""
Shadow commit: require shadow execution for risky actions before commit.

Provides a narrow module that integrates ShadowWorld with CommitProtocol
to enforce that risky actions are first executed in a shadow branch,
verified, and only then committed. Risky actions are those that involve
authority, money, side effects, memory, or cross-peer communication.

State transitions are explicitly modeled so that later waves can inspect,
replay, or verify them.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RISKY_ACTION_KINDS = frozenset({
    "authority",
    "money",
    "side_effect",
    "memory_write",
    "cross_peer",
})

VALID_SHADOW_COMMIT_STATUSES = frozenset({
    "pending",
    "shadow_executing",
    "shadow_verified",
    "committed",
    "rejected",
    "failed",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ShadowCommitError(Exception):
    """Base exception for shadow commit errors."""
    pass


class RiskyActionNotShadowedError(ShadowCommitError):
    """Raised when a risky action is attempted without shadow execution."""
    pass


class ShadowCommitNotFoundError(ShadowCommitError):
    """Raised when a shadow commit record is not found."""
    pass


class InvalidStatusTransitionError(ShadowCommitError):
    """Raised when an invalid status transition is attempted."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ShadowCommitRecord:
    """Record of a shadow commit lifecycle."""
    record_id: str
    intent_id: str
    action_kind: str
    action_description: str
    branch_id: str
    destination: str
    status: str  # one of VALID_SHADOW_COMMIT_STATUSES
    verifier_results: dict[str, bool] = field(default_factory=dict)
    constraint_decisions: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


@dataclass
class ShadowCommitEvent:
    """A state transition event in a shadow commit lifecycle."""
    event_id: str
    record_id: str
    from_status: str
    to_status: str
    reason: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_action_kind(action_kind: str) -> None:
    if action_kind not in RISKY_ACTION_KINDS:
        raise ValueError(
            f"Invalid action_kind '{action_kind}'. "
            f"Must be one of {sorted(RISKY_ACTION_KINDS)}"
        )


def _validate_status_transition(from_status: str, to_status: str) -> None:
    """Validate status transitions for shadow commit records."""
    valid_transitions: dict[str, frozenset[str]] = {
        "pending": frozenset({"shadow_executing", "rejected"}),
        "shadow_executing": frozenset({"shadow_verified", "failed", "rejected"}),
        "shadow_verified": frozenset({"committed", "rejected", "shadow_executing"}),
        "committed": frozenset(),
        "rejected": frozenset(),
        "failed": frozenset({"shadow_executing"}),
    }
    allowed = valid_transitions.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError(
            f"Cannot transition from '{from_status}' to '{to_status}'. "
            f"Allowed transitions from '{from_status}': {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# ShadowCommitManager
# ---------------------------------------------------------------------------


class ShadowCommitManager:
    """
    Manages shadow execution for risky actions before commit.

    Integrates with ShadowWorld for branch execution and CommitProtocol
    for gated commits. Requires explicit policy/capability/proof inputs
    where authority, money, side effects, memory, or cross-peer communication
    appear.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        shadow_world: Any = None,
        commit_protocol: Any = None,
    ) -> None:
        """
        Initialize the ShadowCommitManager.

        Args:
            db_path: Path to SQLite database for persistence.
            shadow_world: Optional ShadowWorld instance for branch management.
            commit_protocol: Optional CommitProtocol instance for gated commits.
        """
        self._db_path = str(db_path)
        self._shadow_world = shadow_world
        self._commit_protocol = commit_protocol
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS shadow_commit_records (
                record_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                action_kind TEXT NOT NULL,
                action_description TEXT NOT NULL,
                branch_id TEXT NOT NULL,
                destination TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                verifier_results TEXT NOT NULL DEFAULT '{}',
                constraint_decisions TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS shadow_commit_events (
                event_id TEXT PRIMARY KEY,
                record_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (record_id) REFERENCES shadow_commit_records(record_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_shadow_commit_records_intent
            ON shadow_commit_records(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_shadow_commit_records_status
            ON shadow_commit_records(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_shadow_commit_events_record
            ON shadow_commit_events(record_id)
        """)
        self._conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> ShadowCommitRecord:
        return ShadowCommitRecord(
            record_id=row["record_id"],
            intent_id=row["intent_id"],
            action_kind=row["action_kind"],
            action_description=row["action_description"],
            branch_id=row["branch_id"],
            destination=row["destination"],
            status=row["status"],
            verifier_results=json.loads(row["verifier_results"]),
            constraint_decisions=json.loads(row["constraint_decisions"]),
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_event(self, row: sqlite3.Row) -> ShadowCommitEvent:
        return ShadowCommitEvent(
            event_id=row["event_id"],
            record_id=row["record_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        record_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitEvent:
        event = ShadowCommitEvent(
            event_id=_generate_id(),
            record_id=record_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO shadow_commit_events
               (event_id, record_id, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.record_id,
                event.from_status,
                event.to_status,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create(
        self,
        intent_id: str,
        action_kind: str,
        action_description: str,
        branch_id: str,
        destination: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitRecord:
        """Create a new shadow commit record.

        Args:
            intent_id: The ID of the intent this shadow commit belongs to.
            action_kind: One of RISKY_ACTION_KINDS.
            action_description: Human-readable description of the action.
            branch_id: The shadow branch ID.
            destination: The destination path for the commit.
            metadata: Optional metadata dict.

        Returns:
            The created ShadowCommitRecord.

        Raises:
            ValueError: If action_kind is invalid.
        """
        _validate_action_kind(action_kind)
        if not intent_id:
            raise ValueError("intent_id must be non-empty")
        if not branch_id:
            raise ValueError("branch_id must be non-empty")
        if not destination:
            raise ValueError("destination must be non-empty")

        record_id = _generate_id()
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO shadow_commit_records
               (record_id, intent_id, action_kind, action_description, branch_id,
                destination, status, verifier_results, constraint_decisions,
                metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, 'pending', '{}', '[]', ?, ?, ?)""",
            (
                record_id,
                intent_id,
                action_kind,
                action_description,
                branch_id,
                destination,
                meta_json,
                now,
                now,
            ),
        )
        self._conn.commit()

        self._record_event(
            record_id=record_id,
            from_status="",
            to_status="pending",
            reason="shadow commit created",
        )

        return ShadowCommitRecord(
            record_id=record_id,
            intent_id=intent_id,
            action_kind=action_kind,
            action_description=action_description,
            branch_id=branch_id,
            destination=destination,
            status="pending",
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )

    def get(self, record_id: str) -> Optional[ShadowCommitRecord]:
        """Retrieve a shadow commit record by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM shadow_commit_records WHERE record_id = ?",
            (record_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def require(self, record_id: str) -> ShadowCommitRecord:
        """Retrieve a shadow commit record or raise ShadowCommitNotFoundError."""
        record = self.get(record_id)
        if record is None:
            raise ShadowCommitNotFoundError(
                f"Shadow commit record '{record_id}' not found"
            )
        return record

    def list(
        self,
        intent_id: Optional[str] = None,
        status: Optional[str] = None,
        action_kind: Optional[str] = None,
    ) -> list[ShadowCommitRecord]:
        """List shadow commit records with optional filters."""
        query = "SELECT * FROM shadow_commit_records WHERE 1=1"
        params: list[Any] = []
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if action_kind is not None:
            query += " AND action_kind = ?"
            params.append(action_kind)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def _set_status(
        self,
        record_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitRecord:
        """Internal: set status and record event. Caller must hold lock."""
        record = self.require(record_id)
        _validate_status_transition(record.status, new_status)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE shadow_commit_records SET status = ?, updated_at = ? WHERE record_id = ?",
            (new_status, now, record_id),
        )
        self._conn.commit()

        self._record_event(
            record_id=record_id,
            from_status=record.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        record.status = new_status
        record.updated_at = now
        return record

    def start_shadow_execution(
        self,
        record_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitRecord:
        """Transition from 'pending' to 'shadow_executing'.

        Creates the shadow branch if ShadowWorld is configured.
        """
        with self._conn:  # use connection as lock
            record = self.require(record_id)
            if record.status != "pending":
                raise InvalidStatusTransitionError(
                    f"Cannot start shadow execution for record '{record_id}' "
                    f"with status '{record.status}'"
                )

            # Create shadow branch if ShadowWorld is configured
            if self._shadow_world is not None:
                try:
                    self._shadow_world.create_branch(
                        name=record.branch_id,
                        source_dir=record.destination,
                    )
                except ValueError as e:
                    raise ShadowCommitError(
                        f"Failed to create shadow branch: {e}"
                    ) from e

            return self._set_status(
                record_id, "shadow_executing", reason=reason, metadata=metadata
            )

    def verify_shadow(
        self,
        record_id: str,
        verifier_results: Optional[dict[str, bool]] = None,
        constraint_decisions: Optional[list[dict[str, Any]]] = None,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitRecord:
        """Transition from 'shadow_executing' to 'shadow_verified'.

        Records verifier results and constraint decisions.
        If any verifier fails or any constraint denies, the record is rejected.
        """
        with self._conn:
            record = self.require(record_id)
            if record.status != "shadow_executing":
                raise InvalidStatusTransitionError(
                    f"Cannot verify shadow for record '{record_id}' "
                    f"with status '{record.status}'"
                )

            v_results = verifier_results or {}
            c_decisions = constraint_decisions or []

            # Check if all verifiers passed
            all_verifiers_pass = all(v_results.values()) if v_results else True
            all_constraints_pass = all(
                d.get("allowed", False) for d in c_decisions
            ) if c_decisions else True

            if not all_verifiers_pass or not all_constraints_pass:
                # Reject the record
                cur = self._conn.cursor()
                cur.execute(
                    """UPDATE shadow_commit_records
                       SET status = 'rejected', verifier_results = ?,
                           constraint_decisions = ?, updated_at = ?
                       WHERE record_id = ?""",
                    (
                        json.dumps(v_results),
                        json.dumps(c_decisions, default=str),
                        _now_iso(),
                        record_id,
                    ),
                )
                self._conn.commit()

                self._record_event(
                    record_id=record_id,
                    from_status=record.status,
                    to_status="rejected",
                    reason=reason or "verifier or constraint check failed",
                    metadata=metadata,
                )

                record.status = "rejected"
                record.updated_at = _now_iso()
                record.verifier_results = v_results
                record.constraint_decisions = c_decisions
                return record

            # All checks passed, transition to shadow_verified
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE shadow_commit_records
                   SET status = 'shadow_verified', verifier_results = ?,
                       constraint_decisions = ?, updated_at = ?
                   WHERE record_id = ?""",
                (
                    json.dumps(v_results),
                    json.dumps(c_decisions, default=str),
                    _now_iso(),
                    record_id,
                ),
            )
            self._conn.commit()

            self._record_event(
                record_id=record_id,
                from_status=record.status,
                to_status="shadow_verified",
                reason=reason or "all checks passed",
                metadata=metadata,
            )

            record.status = "shadow_verified"
            record.updated_at = _now_iso()
            record.verifier_results = v_results
            record.constraint_decisions = c_decisions
            return record

    def commit(
        self,
        record_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitRecord:
        """Transition from 'shadow_verified' to 'committed'.

        Executes the actual commit via ShadowWorld or CommitProtocol.
        """
        with self._conn:
            record = self.require(record_id)
            if record.status != "shadow_verified":
                raise InvalidStatusTransitionError(
                    f"Cannot commit record '{record_id}' "
                    f"with status '{record.status}'"
                )

            # Execute the commit
            if self._shadow_world is not None:
                try:
                    self._shadow_world.commit(record.branch_id, record.destination)
                except ValueError as e:
                    raise ShadowCommitError(
                        f"Failed to commit shadow branch: {e}"
                    ) from e
            elif self._commit_protocol is not None:
                # Use commit protocol if available
                try:
                    self._commit_protocol.commit(record.branch_id)
                except (ValueError, KeyError) as e:
                    raise ShadowCommitError(
                        f"Failed to commit via protocol: {e}"
                    ) from e
            else:
                # Without ShadowWorld or CommitProtocol, just mark as committed
                pass

            return self._set_status(
                record_id, "committed", reason=reason, metadata=metadata
            )

    def reject(
        self,
        record_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitRecord:
        """Reject a shadow commit record from any non-terminal status."""
        with self._conn:
            record = self.require(record_id)
            if record.status in ("committed",):
                raise InvalidStatusTransitionError(
                    f"Cannot reject record '{record_id}' "
                    f"with status '{record.status}'"
                )

            # Abort shadow branch if ShadowWorld is configured
            if self._shadow_world is not None:
                try:
                    self._shadow_world.abort(record.branch_id)
                except KeyError:
                    pass  # Branch may not exist

            return self._set_status(
                record_id, "rejected", reason=reason, metadata=metadata
            )

    def fail(
        self,
        record_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitRecord:
        """Mark a shadow commit record as failed (e.g., execution error)."""
        with self._conn:
            record = self.require(record_id)
            if record.status not in ("shadow_executing",):
                raise InvalidStatusTransitionError(
                    f"Cannot fail record '{record_id}' "
                    f"with status '{record.status}'"
                )

            return self._set_status(
                record_id, "failed", reason=reason, metadata=metadata
            )

    def retry(
        self,
        record_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitRecord:
        """Retry a failed shadow commit (transition from 'failed' to 'shadow_executing')."""
        with self._conn:
            record = self.require(record_id)
            if record.status != "failed":
                raise InvalidStatusTransitionError(
                    f"Cannot retry record '{record_id}' "
                    f"with status '{record.status}'"
                )

            return self._set_status(
                record_id, "shadow_executing", reason=reason, metadata=metadata
            )

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def events(self, record_id: str) -> list[ShadowCommitEvent]:
        """Return all events for a given shadow commit record."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM shadow_commit_events WHERE record_id = ? ORDER BY timestamp ASC",
            (record_id,),
        )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[ShadowCommitEvent]:
        """Return all shadow commit events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM shadow_commit_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Policy enforcement
    # ------------------------------------------------------------------

    def require_shadow_for_risky_action(
        self,
        intent_id: str,
        action_kind: str,
        action_description: str,
        branch_id: str,
        destination: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ShadowCommitRecord:
        """Require shadow execution for a risky action.

        This is the main entry point for enforcing shadow execution.
        It creates a shadow commit record and starts shadow execution.

        Args:
            intent_id: The ID of the intent.
            action_kind: One of RISKY_ACTION_KINDS.
            action_description: Human-readable description.
            branch_id: The shadow branch ID.
            destination: The destination path.
            metadata: Optional metadata.

        Returns:
            The created ShadowCommitRecord in 'shadow_executing' status.

        Raises:
            RiskyActionNotShadowedError: If the action kind is not risky.
            ValueError: If inputs are invalid.
        """
        _validate_action_kind(action_kind)

        record = self.create(
            intent_id=intent_id,
            action_kind=action_kind,
            action_description=action_description,
            branch_id=branch_id,
            destination=destination,
            metadata=metadata,
        )

        return self.start_shadow_execution(
            record_id=record.record_id,
            reason=f"Required shadow execution for risky action: {action_kind}",
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
