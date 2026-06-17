"""
IntentScheduler: priority, dependency, deadline, pause/resume/cancel, and retry support for IntentCells.

Provides a SQLite-backed scheduler that manages intent execution ordering,
state transitions, and retry policies. Integrates with IntentCellStore for
persistence and supports explicit state machine transitions that can be
inspected, replayed, or verified by later waves.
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
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_PRIORITY = 0
MIN_PRIORITY = -100
MAX_PRIORITY = 100

VALID_SCHEDULER_STATUSES = frozenset({
    "pending",
    "running",
    "paused",
    "completed",
    "failed",
    "cancelled",
    "retrying",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class IntentSchedulerError(Exception):
    """Base exception for IntentScheduler errors."""
    pass


class InvalidPriorityError(IntentSchedulerError):
    """Raised when a priority is out of range."""
    pass


class InvalidStatusTransitionError(IntentSchedulerError):
    """Raised when an invalid status transition is attempted."""
    pass


class DependencyNotMetError(IntentSchedulerError):
    """Raised when a dependency is not yet satisfied."""
    pass


class IntentNotFoundError(IntentSchedulerError):
    """Raised when an intent is not found in the scheduler."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RetryStrategy(Enum):
    """Strategy for retrying failed intents."""
    FIXED = "fixed"
    EXPONENTIAL_BACKOFF = "exponential_backoff"
    NO_RETRY = "no_retry"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SchedulerEntry:
    """A single intent entry in the scheduler with scheduling metadata."""
    intent_id: str
    priority: int = DEFAULT_PRIORITY
    deadline: Optional[float] = None  # Unix timestamp
    dependencies: tuple[str, ...] = field(default_factory=tuple)
    status: str = "pending"
    retry_strategy: RetryStrategy = RetryStrategy.NO_RETRY
    max_retries: int = 0
    retry_count: int = 0
    retry_delay_seconds: float = 1.0
    created_at: float = 0.0
    updated_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SchedulerEvent:
    """A single state transition event in the scheduler."""
    event_id: str
    intent_id: str
    from_status: str
    to_status: str
    reason: str = ""
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_priority(priority: int) -> None:
    if not (MIN_PRIORITY <= priority <= MAX_PRIORITY):
        raise InvalidPriorityError(
            f"Priority {priority} out of range [{MIN_PRIORITY}, {MAX_PRIORITY}]"
        )


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

# Maps current status -> set of allowed next statuses
_VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"running", "paused", "cancelled", "failed"}),
    "running": frozenset({"completed", "failed", "paused", "cancelled"}),
    "paused": frozenset({"running", "cancelled"}),
    "completed": frozenset(),  # terminal
    "failed": frozenset({"retrying", "cancelled"}),
    "cancelled": frozenset(),  # terminal
    "retrying": frozenset({"running", "failed", "cancelled"}),
}


def _validate_transition(from_status: str, to_status: str) -> None:
    """Raise InvalidStatusTransitionError if the transition is not allowed."""
    allowed = _VALID_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError(
            f"Cannot transition from '{from_status}' to '{to_status}'. "
            f"Allowed transitions from '{from_status}': {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# IntentScheduler
# ---------------------------------------------------------------------------


class IntentScheduler:
    """
    SQLite-backed scheduler for IntentCells with priority, dependency,
    deadline, pause/resume/cancel, and retry support.

    Thread-safe. Maintains a separate scheduling table alongside the
    IntentCellStore, with explicit state transitions recorded as events.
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
            CREATE TABLE IF NOT EXISTS scheduler_entries (
                intent_id TEXT PRIMARY KEY,
                priority INTEGER NOT NULL DEFAULT 0,
                deadline REAL,
                dependencies TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'pending',
                retry_strategy TEXT NOT NULL DEFAULT 'no_retry',
                max_retries INTEGER NOT NULL DEFAULT 0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                retry_delay_seconds REAL NOT NULL DEFAULT 1.0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS scheduler_events (
                event_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (intent_id) REFERENCES scheduler_entries(intent_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_scheduler_entries_status
            ON scheduler_entries(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_scheduler_entries_priority
            ON scheduler_entries(priority DESC)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_scheduler_events_intent_id
            ON scheduler_events(intent_id)
        """)
        self._conn.commit()

    def _row_to_entry(self, row: sqlite3.Row) -> SchedulerEntry:
        return SchedulerEntry(
            intent_id=row["intent_id"],
            priority=row["priority"],
            deadline=row["deadline"],
            dependencies=tuple(json.loads(row["dependencies"])),
            status=row["status"],
            retry_strategy=RetryStrategy(row["retry_strategy"]),
            max_retries=row["max_retries"],
            retry_count=row["retry_count"],
            retry_delay_seconds=row["retry_delay_seconds"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> SchedulerEvent:
        return SchedulerEvent(
            event_id=row["event_id"],
            intent_id=row["intent_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        intent_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> SchedulerEvent:
        event = SchedulerEvent(
            event_id=_generate_id(),
            intent_id=intent_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            timestamp=_now_timestamp(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO scheduler_events
               (event_id, intent_id, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.intent_id,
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

    def register(
        self,
        intent_id: str,
        priority: int = DEFAULT_PRIORITY,
        deadline: Optional[float] = None,
        dependencies: Optional[list[str]] = None,
        retry_strategy: RetryStrategy = RetryStrategy.NO_RETRY,
        max_retries: int = 0,
        retry_delay_seconds: float = 1.0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SchedulerEntry:
        """Register an intent with the scheduler.

        Args:
            intent_id: The ID of the intent to schedule.
            priority: Priority value (default 0, range -100 to 100).
            deadline: Optional Unix timestamp deadline.
            dependencies: Optional list of intent_ids that must complete first.
            retry_strategy: Retry strategy on failure.
            max_retries: Maximum number of retries (0 = no retries).
            retry_delay_seconds: Base delay between retries in seconds.
            metadata: Optional metadata dict.

        Returns:
            The created SchedulerEntry.

        Raises:
            InvalidPriorityError: If priority is out of range.
            ValueError: If intent_id is empty or already registered.
        """
        _validate_priority(priority)
        if not intent_id:
            raise ValueError("intent_id must be non-empty")

        with self._lock:
            # Check if already registered
            cur = self._conn.cursor()
            cur.execute(
                "SELECT 1 FROM scheduler_entries WHERE intent_id = ?",
                (intent_id,),
            )
            if cur.fetchone() is not None:
                raise ValueError(f"Intent '{intent_id}' is already registered in scheduler")

            now = _now_timestamp()
            deps_json = json.dumps(dependencies or [], sort_keys=True)
            meta_json = json.dumps(metadata or {}, sort_keys=True)

            cur.execute(
                """INSERT INTO scheduler_entries
                   (intent_id, priority, deadline, dependencies, status,
                    retry_strategy, max_retries, retry_count, retry_delay_seconds,
                    created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, 'pending', ?, ?, 0, ?, ?, ?, ?)""",
                (
                    intent_id,
                    priority,
                    deadline,
                    deps_json,
                    retry_strategy.value,
                    max_retries,
                    retry_delay_seconds,
                    now,
                    now,
                    meta_json,
                ),
            )
            self._conn.commit()

            entry = SchedulerEntry(
                intent_id=intent_id,
                priority=priority,
                deadline=deadline,
                dependencies=tuple(dependencies or []),
                status="pending",
                retry_strategy=retry_strategy,
                max_retries=max_retries,
                retry_count=0,
                retry_delay_seconds=retry_delay_seconds,
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

            self._record_event(
                intent_id=intent_id,
                from_status="",
                to_status="pending",
                reason="registered",
            )

            return entry

    def unregister(self, intent_id: str) -> bool:
        """Remove an intent from the scheduler.

        Returns True if the intent was removed, False if not found.
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "DELETE FROM scheduler_entries WHERE intent_id = ?",
                (intent_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def get(self, intent_id: str) -> Optional[SchedulerEntry]:
        """Retrieve a scheduler entry by intent_id."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM scheduler_entries WHERE intent_id = ?",
            (intent_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def require(self, intent_id: str) -> SchedulerEntry:
        """Retrieve a scheduler entry or raise IntentNotFoundError."""
        entry = self.get(intent_id)
        if entry is None:
            raise IntentNotFoundError(f"Intent '{intent_id}' not found in scheduler")
        return entry

    def list(
        self,
        status: Optional[str] = None,
        min_priority: Optional[int] = None,
    ) -> list[SchedulerEntry]:
        """List scheduler entries, optionally filtered by status and/or min_priority."""
        query = "SELECT * FROM scheduler_entries WHERE 1=1"
        params: list[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if min_priority is not None:
            query += " AND priority >= ?"
            params.append(min_priority)
        query += " ORDER BY priority DESC, created_at ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_entry(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def _set_status(
        self,
        intent_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> SchedulerEntry:
        """Internal: set status and record event. Caller must hold lock."""
        entry = self.require(intent_id)
        _validate_transition(entry.status, new_status)

        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE scheduler_entries SET status = ?, updated_at = ? WHERE intent_id = ?",
            (new_status, now, intent_id),
        )
        self._conn.commit()

        self._record_event(
            intent_id=intent_id,
            from_status=entry.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        entry.status = new_status
        entry.updated_at = now
        return entry

    def start(self, intent_id: str, reason: str = "") -> SchedulerEntry:
        """Transition an intent from 'pending' to 'running'.

        Checks dependencies: all dependencies must be in 'completed' status.
        Checks deadline: if deadline is past, the intent is marked 'failed'.

        Raises:
            DependencyNotMetError: If any dependency is not completed.
            InvalidStatusTransitionError: If the transition is not allowed.
            IntentNotFoundError: If the intent is not registered.
        """
        with self._lock:
            entry = self.require(intent_id)

            # Check deadline
            if entry.deadline is not None and _now_timestamp() > entry.deadline:
                return self._set_status(
                    intent_id,
                    "failed",
                    reason=f"deadline passed: {entry.deadline}",
                    metadata={"deadline": entry.deadline},
                )

            # Check dependencies
            if entry.dependencies:
                for dep_id in entry.dependencies:
                    dep_entry = self.get(dep_id)
                    if dep_entry is None or dep_entry.status != "completed":
                        raise DependencyNotMetError(
                            f"Dependency '{dep_id}' is not completed "
                            f"(status: {dep_entry.status if dep_entry else 'not registered'})"
                        )

            return self._set_status(intent_id, "running", reason=reason)

    def complete(self, intent_id: str, reason: str = "") -> SchedulerEntry:
        """Transition an intent from 'running' to 'completed'."""
        with self._lock:
            return self._set_status(intent_id, "completed", reason=reason)

    def fail(self, intent_id: str, reason: str = "") -> SchedulerEntry:
        """Transition an intent from 'running' to 'failed'.

        If retry is configured, automatically transitions to 'retrying'.
        """
        with self._lock:
            entry = self.require(intent_id)
            if entry.retry_strategy != RetryStrategy.NO_RETRY and entry.retry_count < entry.max_retries:
                # Transition to retrying
                new_count = entry.retry_count + 1
                now = _now_timestamp()
                cur = self._conn.cursor()
                cur.execute(
                    "UPDATE scheduler_entries SET status = 'retrying', retry_count = ?, updated_at = ? WHERE intent_id = ?",
                    (new_count, now, intent_id),
                )
                self._conn.commit()

                self._record_event(
                    intent_id=intent_id,
                    from_status=entry.status,
                    to_status="retrying",
                    reason=f"retry {new_count}/{entry.max_retries}: {reason}",
                    metadata={"retry_count": new_count, "max_retries": entry.max_retries},
                )

                entry.status = "retrying"
                entry.retry_count = new_count
                entry.updated_at = now
                return entry
            else:
                return self._set_status(intent_id, "failed", reason=reason)

    def pause(self, intent_id: str, reason: str = "") -> SchedulerEntry:
        """Pause an intent (from 'pending' or 'running' to 'paused')."""
        with self._lock:
            return self._set_status(intent_id, "paused", reason=reason)

    def resume(self, intent_id: str, reason: str = "") -> SchedulerEntry:
        """Resume a paused intent (from 'paused' to 'running')."""
        with self._lock:
            return self._set_status(intent_id, "running", reason=reason)

    def cancel(self, intent_id: str, reason: str = "") -> SchedulerEntry:
        """Cancel an intent (from any non-terminal status to 'cancelled')."""
        with self._lock:
            return self._set_status(intent_id, "cancelled", reason=reason)

    def retry(self, intent_id: str, reason: str = "") -> SchedulerEntry:
        """Retry a failed or retrying intent (to 'running').

        Applies retry delay if configured.
        """
        with self._lock:
            entry = self.require(intent_id)
            if entry.status not in ("failed", "retrying"):
                raise InvalidStatusTransitionError(
                    f"Cannot retry intent '{intent_id}' with status '{entry.status}'. "
                    "Must be 'failed' or 'retrying'."
                )

            # Apply retry delay
            if entry.retry_strategy == RetryStrategy.FIXED:
                delay = entry.retry_delay_seconds
            elif entry.retry_strategy == RetryStrategy.EXPONENTIAL_BACKOFF:
                delay = entry.retry_delay_seconds * (2 ** (entry.retry_count - 1))
            else:
                delay = 0.0

            if delay > 0:
                time.sleep(delay)

            return self._set_status(intent_id, "running", reason=reason)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def next_ready(
        self,
        limit: int = 10,
        min_priority: Optional[int] = None,
    ) -> list[SchedulerEntry]:
        """Return the next ready intents (pending, dependencies met, deadline not passed).

        Results are ordered by priority descending, then created_at ascending.
        """
        now = _now_timestamp()
        query = """
            SELECT * FROM scheduler_entries
            WHERE status = 'pending'
              AND (deadline IS NULL OR deadline > ?)
        """
        params: list[Any] = [now]
        if min_priority is not None:
            query += " AND priority >= ?"
            params.append(min_priority)
        query += " ORDER BY priority DESC, created_at ASC LIMIT ?"
        params.append(limit)

        cur = self._conn.cursor()
        cur.execute(query, params)
        entries = [self._row_to_entry(row) for row in cur.fetchall()]

        # Filter by dependency satisfaction
        result: list[SchedulerEntry] = []
        for entry in entries:
            deps_met = True
            for dep_id in entry.dependencies:
                dep_entry = self.get(dep_id)
                if dep_entry is None or dep_entry.status != "completed":
                    deps_met = False
                    break
            if deps_met:
                result.append(entry)

        return result

    def events(self, intent_id: str) -> list[SchedulerEvent]:
        """Return all events for a given intent, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM scheduler_events WHERE intent_id = ? ORDER BY timestamp ASC",
            (intent_id,),
        )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[SchedulerEvent]:
        """Return all scheduler events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM scheduler_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

