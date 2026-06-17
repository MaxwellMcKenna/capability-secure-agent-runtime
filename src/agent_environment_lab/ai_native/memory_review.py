"""
MemoryReview: review, inspect, and manage memory writes with source, confidence,
scope, and delete controls.

Provides a bounded slice for reviewing memory entries with provenance tracking,
confidence scoring, scope filtering, and explicit delete controls. Supports
state transitions that can be inspected, replayed, or verified by later waves.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_SCOPES = frozenset({
    "global",
    "intent",
    "agent",
    "session",
    "user",
    "ephemeral",
})

VALID_REVIEW_STATUSES = frozenset({
    "pending",
    "approved",
    "rejected",
    "flagged",
    "deleted",
})

MIN_CONFIDENCE = 0.0
MAX_CONFIDENCE = 1.0


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MemoryReviewError(Exception):
    """Base exception for MemoryReview errors."""
    pass


class InvalidScopeError(MemoryReviewError):
    """Raised when an invalid scope is used."""

    def __init__(self, scope: str) -> None:
        self.scope = scope
        super().__init__(f"Invalid scope: {scope!r}. Valid scopes: {sorted(VALID_SCOPES)}")


class InvalidConfidenceError(MemoryReviewError):
    """Raised when confidence is out of range."""

    def __init__(self, confidence: float) -> None:
        self.confidence = confidence
        super().__init__(f"Confidence {confidence} out of range [{MIN_CONFIDENCE}, {MAX_CONFIDENCE}]")


class InvalidStatusTransitionError(MemoryReviewError):
    """Raised when an invalid status transition is attempted."""

    def __init__(self, memory_id: str, from_status: str, to_status: str) -> None:
        self.memory_id = memory_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition memory '{memory_id}' from '{from_status}' to '{to_status}'"
        )


class MemoryNotFoundError(MemoryReviewError):
    """Raised when a memory entry is not found."""

    def __init__(self, memory_id: str) -> None:
        self.memory_id = memory_id
        super().__init__(f"Memory entry not found: {memory_id!r}")


class DeleteControlError(MemoryReviewError):
    """Raised when a delete operation is rejected by policy."""

    def __init__(self, memory_id: str, reason: str) -> None:
        self.memory_id = memory_id
        self.reason = reason
        super().__init__(f"Delete rejected for memory '{memory_id}': {reason}")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ReviewAction(Enum):
    """Actions that can be taken on a memory entry during review."""
    APPROVE = "approve"
    REJECT = "reject"
    FLAG = "flag"
    DELETE = "delete"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class MemoryWrite:
    """A single memory write entry with provenance and review metadata."""
    memory_id: str
    content: dict[str, Any]
    source: str  # e.g., "causal_ledger", "human_input", "inference", "agent"
    confidence: float  # 0.0 to 1.0
    scope: str  # one of VALID_SCOPES
    status: str  # one of VALID_REVIEW_STATUSES
    created_at: float  # unix timestamp
    updated_at: float  # unix timestamp
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReviewEvent:
    """A single review action event on a memory entry."""
    event_id: str
    memory_id: str
    action: str  # approve, reject, flag, delete
    previous_status: str
    new_status: str
    reason: str
    actor_id: str
    timestamp: float
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"approved", "rejected", "flagged", "deleted"}),
    "approved": frozenset({"flagged", "deleted"}),
    "rejected": frozenset({"pending", "deleted"}),
    "flagged": frozenset({"approved", "rejected", "deleted"}),
    "deleted": frozenset(),  # terminal
}


def _validate_transition(from_status: str, to_status: str) -> None:
    """Raise InvalidStatusTransitionError if the transition is not allowed."""
    allowed = _VALID_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError("?", from_status, to_status)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_scope(scope: str) -> None:
    if scope not in VALID_SCOPES:
        raise InvalidScopeError(scope)


def _validate_confidence(confidence: float) -> None:
    if not (MIN_CONFIDENCE <= confidence <= MAX_CONFIDENCE):
        raise InvalidConfidenceError(confidence)


# ---------------------------------------------------------------------------
# MemoryReview
# ---------------------------------------------------------------------------


class MemoryReview:
    """
    SQLite-backed memory review system with source, confidence, scope, and
    delete controls.

    Thread-safe. Maintains a memory_writes table with review status and a
    review_events table for audit trail. Supports explicit state transitions
    that can be inspected, replayed, or verified by later waves.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS memory_writes (
                memory_id TEXT PRIMARY KEY,
                content TEXT NOT NULL DEFAULT '{}',
                source TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                scope TEXT NOT NULL DEFAULT 'global',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS review_events (
                event_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                action TEXT NOT NULL,
                previous_status TEXT NOT NULL,
                new_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                actor_id TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (memory_id) REFERENCES memory_writes(memory_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_writes_status
            ON memory_writes(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_writes_scope
            ON memory_writes(scope)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_memory_writes_source
            ON memory_writes(source)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_review_events_memory_id
            ON review_events(memory_id)
        """)
        self._conn.commit()

    def _row_to_write(self, row: sqlite3.Row) -> MemoryWrite:
        return MemoryWrite(
            memory_id=row["memory_id"],
            content=json.loads(row["content"]),
            source=row["source"],
            confidence=row["confidence"],
            scope=row["scope"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> ReviewEvent:
        return ReviewEvent(
            event_id=row["event_id"],
            memory_id=row["memory_id"],
            action=row["action"],
            previous_status=row["previous_status"],
            new_status=row["new_status"],
            reason=row["reason"],
            actor_id=row["actor_id"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        memory_id: str,
        action: str,
        previous_status: str,
        new_status: str,
        reason: str = "",
        actor_id: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ReviewEvent:
        event = ReviewEvent(
            event_id=_generate_id(),
            memory_id=memory_id,
            action=action,
            previous_status=previous_status,
            new_status=new_status,
            reason=reason,
            actor_id=actor_id,
            timestamp=_now_timestamp(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO review_events
               (event_id, memory_id, action, previous_status, new_status,
                reason, actor_id, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.memory_id,
                event.action,
                event.previous_status,
                event.new_status,
                event.reason,
                event.actor_id,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def write(
        self,
        content: dict[str, Any],
        source: str,
        confidence: float = 0.5,
        scope: str = "global",
        memory_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> MemoryWrite:
        """Write a new memory entry.

        Args:
            content: The memory content as a dict.
            source: Source identifier (e.g., "causal_ledger", "human_input").
            confidence: Confidence score (0.0 to 1.0).
            scope: Scope of the memory (one of VALID_SCOPES).
            memory_id: Optional explicit memory ID (auto-generated if not provided).
            metadata: Optional metadata dict.

        Returns:
            The created MemoryWrite with status 'pending'.

        Raises:
            InvalidScopeError: If scope is invalid.
            InvalidConfidenceError: If confidence is out of range.
        """
        _validate_scope(scope)
        _validate_confidence(confidence)
        if not source:
            raise ValueError("source must be non-empty")

        if memory_id is None:
            memory_id = _generate_id()
        now = _now_timestamp()

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO memory_writes
                   (memory_id, content, source, confidence, scope, status,
                    created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
                (
                    memory_id,
                    json.dumps(content, sort_keys=True),
                    source,
                    confidence,
                    scope,
                    now,
                    now,
                    json.dumps(metadata or {}, sort_keys=True),
                ),
            )
            self._conn.commit()

            write = MemoryWrite(
                memory_id=memory_id,
                content=content,
                source=source,
                confidence=confidence,
                scope=scope,
                status="pending",
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

            self._record_event(
                memory_id=memory_id,
                action="write",
                previous_status="",
                new_status="pending",
                reason="memory written",
            )

            return write

    def get(self, memory_id: str) -> Optional[MemoryWrite]:
        """Retrieve a memory write by its ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM memory_writes WHERE memory_id = ?",
            (memory_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_write(row)

    def require(self, memory_id: str) -> MemoryWrite:
        """Retrieve a memory write or raise MemoryNotFoundError."""
        write = self.get(memory_id)
        if write is None:
            raise MemoryNotFoundError(memory_id)
        return write

    def list(
        self,
        scope: Optional[str] = None,
        source: Optional[str] = None,
        status: Optional[str] = None,
        min_confidence: Optional[float] = None,
        max_confidence: Optional[float] = None,
    ) -> list[MemoryWrite]:
        """List memory writes with optional filters.

        Args:
            scope: Filter by scope.
            source: Filter by source.
            status: Filter by review status.
            min_confidence: Minimum confidence (inclusive).
            max_confidence: Maximum confidence (inclusive).

        Returns:
            List of matching MemoryWrite entries, ordered by created_at descending.
        """
        query = "SELECT * FROM memory_writes WHERE 1=1"
        params: list[Any] = []
        if scope is not None:
            _validate_scope(scope)
            query += " AND scope = ?"
            params.append(scope)
        if source is not None:
            query += " AND source = ?"
            params.append(source)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if min_confidence is not None:
            _validate_confidence(min_confidence)
            query += " AND confidence >= ?"
            params.append(min_confidence)
        if max_confidence is not None:
            _validate_confidence(max_confidence)
            query += " AND confidence <= ?"
            params.append(max_confidence)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_write(row) for row in cur.fetchall()]

    def count(
        self,
        scope: Optional[str] = None,
        source: Optional[str] = None,
        status: Optional[str] = None,
    ) -> int:
        """Count memory writes with optional filters."""
        query = "SELECT COUNT(*) as cnt FROM memory_writes WHERE 1=1"
        params: list[Any] = []
        if scope is not None:
            _validate_scope(scope)
            query += " AND scope = ?"
            params.append(scope)
        if source is not None:
            query += " AND source = ?"
            params.append(source)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        cur = self._conn.cursor()
        cur.execute(query, params)
        row = cur.fetchone()
        return row["cnt"] if row else 0

    # ------------------------------------------------------------------
    # Review actions
    # ------------------------------------------------------------------

    def _transition(
        self,
        memory_id: str,
        new_status: str,
        action: str,
        reason: str = "",
        actor_id: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> MemoryWrite:
        """Internal: transition a memory write's status. Caller must hold lock."""
        write = self.require(memory_id)
        _validate_transition(write.status, new_status)

        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE memory_writes SET status = ?, updated_at = ? WHERE memory_id = ?",
            (new_status, now, memory_id),
        )
        self._conn.commit()

        self._record_event(
            memory_id=memory_id,
            action=action,
            previous_status=write.status,
            new_status=new_status,
            reason=reason,
            actor_id=actor_id,
            metadata=metadata,
        )

        write.status = new_status
        write.updated_at = now
        return write

    def approve(
        self,
        memory_id: str,
        reason: str = "",
        actor_id: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> MemoryWrite:
        """Approve a pending or flagged memory write.

        Transitions from 'pending' or 'flagged' to 'approved'.
        """
        with self._lock:
            return self._transition(
                memory_id, "approved", "approve", reason=reason,
                actor_id=actor_id, metadata=metadata,
            )

    def reject(
        self,
        memory_id: str,
        reason: str = "",
        actor_id: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> MemoryWrite:
        """Reject a pending or flagged memory write.

        Transitions from 'pending' or 'flagged' to 'rejected'.
        """
        with self._lock:
            return self._transition(
                memory_id, "rejected", "reject", reason=reason,
                actor_id=actor_id, metadata=metadata,
            )

    def flag(
        self,
        memory_id: str,
        reason: str = "",
        actor_id: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> MemoryWrite:
        """Flag a memory write for review.

        Transitions from 'pending' or 'approved' to 'flagged'.
        """
        with self._lock:
            return self._transition(
                memory_id, "flagged", "flag", reason=reason,
                actor_id=actor_id, metadata=metadata,
            )

    def delete(
        self,
        memory_id: str,
        reason: str = "",
        actor_id: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> MemoryWrite:
        """Delete (soft-delete) a memory write.

        Transitions any non-terminal status to 'deleted'.
        The record remains in the database for audit purposes.

        Raises DeleteControlError if the memory is already deleted.
        """
        with self._lock:
            write = self.require(memory_id)
            if write.status == "deleted":
                raise DeleteControlError(
                    memory_id,
                    "memory is already deleted",
                )
            return self._transition(
                memory_id, "deleted", "delete", reason=reason,
                actor_id=actor_id, metadata=metadata,
            )

    def restore(
        self,
        memory_id: str,
        reason: str = "",
        actor_id: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> MemoryWrite:
        """Restore a deleted memory write back to 'pending'.

        Transitions from 'deleted' to 'pending'.
        """
        with self._lock:
            write = self.require(memory_id)
            if write.status != "deleted":
                raise InvalidStatusTransitionError(
                    memory_id, write.status, "pending"
                )
            return self._transition(
                memory_id, "pending", "restore", reason=reason,
                actor_id=actor_id, metadata=metadata,
            )

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def events(
        self,
        memory_id: Optional[str] = None,
    ) -> list[ReviewEvent]:
        """Get review events, optionally filtered by memory_id."""
        query = "SELECT * FROM review_events"
        params: list[Any] = []
        if memory_id is not None:
            query += " WHERE memory_id = ?"
            params.append(memory_id)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[ReviewEvent]:
        """Get all review events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM review_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Summary / inspection
    # ------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Return a summary of memory review state."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT status, COUNT(*) as cnt FROM memory_writes GROUP BY status"
        )
        status_counts: dict[str, int] = {}
        for row in cur.fetchall():
            status_counts[row["status"]] = row["cnt"]

        cur.execute(
            "SELECT scope, COUNT(*) as cnt FROM memory_writes GROUP BY scope"
        )
        scope_counts: dict[str, int] = {}
        for row in cur.fetchall():
            scope_counts[row["scope"]] = row["cnt"]

        cur.execute(
            "SELECT source, COUNT(*) as cnt FROM memory_writes GROUP BY source"
        )
        source_counts: dict[str, int] = {}
        for row in cur.fetchall():
            source_counts[row["source"]] = row["cnt"]

        cur.execute("SELECT COUNT(*) as cnt FROM memory_writes")
        total = cur.fetchone()["cnt"]

        cur.execute("SELECT COUNT(*) as cnt FROM review_events")
        total_events = cur.fetchone()["cnt"]

        return {
            "total_memories": total,
            "total_events": total_events,
            "by_status": status_counts,
            "by_scope": scope_counts,
            "by_source": source_counts,
        }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
