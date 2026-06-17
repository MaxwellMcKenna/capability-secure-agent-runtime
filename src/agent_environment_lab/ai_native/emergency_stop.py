"""
Emergency stop: global, per-agent, per-intent, and per-capability stop controls.

Provides a SQLite-backed emergency stop system that can halt all operations,
specific agents, specific intents, or specific capabilities. State transitions
are explicitly recorded for later inspection, replay, or verification.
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

STOP_SCOPE_GLOBAL = "global"
STOP_SCOPE_AGENT = "agent"
STOP_SCOPE_INTENT = "intent"
STOP_SCOPE_CAPABILITY = "capability"

VALID_STOP_SCOPES = frozenset({
    STOP_SCOPE_GLOBAL,
    STOP_SCOPE_AGENT,
    STOP_SCOPE_INTENT,
    STOP_SCOPE_CAPABILITY,
})

VALID_STOP_STATUSES = frozenset({"active", "released", "expired"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EmergencyStopError(Exception):
    """Base exception for emergency stop errors."""
    pass


class InvalidScopeError(EmergencyStopError):
    """Raised when an invalid scope is used."""

    def __init__(self, scope: str) -> None:
        self.scope = scope
        super().__init__(f"Invalid stop scope: {scope!r}")


class InvalidStatusTransitionError(EmergencyStopError):
    """Raised when an invalid status transition is attempted."""

    def __init__(self, stop_id: str, from_status: str, to_status: str) -> None:
        self.stop_id = stop_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition stop '{stop_id}' from '{from_status}' to '{to_status}'"
        )


class StopNotFoundError(EmergencyStopError):
    """Raised when a stop record is not found."""

    def __init__(self, stop_id: str) -> None:
        self.stop_id = stop_id
        super().__init__(f"Stop not found: {stop_id!r}")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class StopScope(Enum):
    """Scope of an emergency stop."""
    GLOBAL = "global"
    AGENT = "agent"
    INTENT = "intent"
    CAPABILITY = "capability"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class EmergencyStopRecord:
    """A single emergency stop record."""
    stop_id: str
    scope: str
    target_id: str  # agent_id, intent_id, or capability_id; empty for global
    reason: str
    status: str  # active, released, expired
    created_at: float
    updated_at: float
    released_at: Optional[float] = None
    expires_at: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class StopEvent:
    """A state transition event for an emergency stop."""
    event_id: str
    stop_id: str
    scope: str
    target_id: str
    from_status: str
    to_status: str
    reason: str
    timestamp: float
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_scope(scope: str) -> None:
    if scope not in VALID_STOP_SCOPES:
        raise InvalidScopeError(scope)


# ---------------------------------------------------------------------------
# Valid status transitions for stops
# ---------------------------------------------------------------------------

_VALID_STOP_TRANSITIONS: dict[str, frozenset[str]] = {
    "active": frozenset({"released", "expired"}),
    "released": frozenset(),
    "expired": frozenset(),
}


def _validate_stop_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_STOP_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError("?", from_status, to_status)


# ---------------------------------------------------------------------------
# EmergencyStop
# ---------------------------------------------------------------------------


class EmergencyStop:
    """
    SQLite-backed emergency stop system.

    Supports global, per-agent, per-intent, and per-capability stop controls.
    Thread-safe. Records all state transitions as events for later inspection,
    replay, or verification.

    A stop is 'active' when it is in effect. It can be 'released' (manually
    lifted) or 'expired' (TTL reached). The system checks stops in order:
    global -> agent -> intent -> capability. Any active stop at a higher
    scope blocks all lower scopes.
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
            CREATE TABLE IF NOT EXISTS emergency_stops (
                stop_id TEXT PRIMARY KEY,
                scope TEXT NOT NULL,
                target_id TEXT NOT NULL DEFAULT '',
                reason TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                released_at REAL,
                expires_at REAL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS stop_events (
                event_id TEXT PRIMARY KEY,
                stop_id TEXT NOT NULL,
                scope TEXT NOT NULL,
                target_id TEXT NOT NULL DEFAULT '',
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_emergency_stops_scope
            ON emergency_stops(scope)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_emergency_stops_target
            ON emergency_stops(target_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_emergency_stops_status
            ON emergency_stops(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_stop_events_stop_id
            ON stop_events(stop_id)
        """)
        self._conn.commit()

    def _row_to_stop(self, row: sqlite3.Row) -> EmergencyStopRecord:
        return EmergencyStopRecord(
            stop_id=row["stop_id"],
            scope=row["scope"],
            target_id=row["target_id"],
            reason=row["reason"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            released_at=row["released_at"],
            expires_at=row["expires_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> StopEvent:
        return StopEvent(
            event_id=row["event_id"],
            stop_id=row["stop_id"],
            scope=row["scope"],
            target_id=row["target_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        stop_id: str,
        scope: str,
        target_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> StopEvent:
        event = StopEvent(
            event_id=_generate_id(),
            stop_id=stop_id,
            scope=scope,
            target_id=target_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            timestamp=_now_timestamp(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO stop_events
               (event_id, stop_id, scope, target_id, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.stop_id,
                event.scope,
                event.target_id,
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

    def activate(
        self,
        scope: str,
        target_id: str = "",
        reason: str = "",
        ttl_seconds: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> EmergencyStopRecord:
        """Activate an emergency stop.

        Args:
            scope: One of 'global', 'agent', 'intent', 'capability'.
            target_id: The target identifier (agent_id, intent_id, or capability_id).
                       Empty string for global scope.
            reason: Human-readable reason for the stop.
            ttl_seconds: Optional TTL in seconds. After this, the stop auto-expires.
            metadata: Optional metadata dict.

        Returns:
            The created EmergencyStopRecord with status 'active'.

        Raises:
            InvalidScopeError: If scope is invalid.
        """
        _validate_scope(scope)
        if scope == STOP_SCOPE_GLOBAL:
            target_id = ""

        now = _now_timestamp()
        expires_at = (now + ttl_seconds) if ttl_seconds is not None else None
        stop_id = _generate_id()

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO emergency_stops
                   (stop_id, scope, target_id, reason, status, created_at, updated_at,
                    released_at, expires_at, metadata)
                   VALUES (?, ?, ?, ?, 'active', ?, ?, NULL, ?, ?)""",
                (
                    stop_id,
                    scope,
                    target_id,
                    reason,
                    now,
                    now,
                    expires_at,
                    json.dumps(metadata or {}, sort_keys=True),
                ),
            )
            self._conn.commit()

            stop = EmergencyStopRecord(
                stop_id=stop_id,
                scope=scope,
                target_id=target_id,
                reason=reason,
                status="active",
                created_at=now,
                updated_at=now,
                released_at=None,
                expires_at=expires_at,
                metadata=metadata or {},
            )

            self._record_event(
                stop_id=stop_id,
                scope=scope,
                target_id=target_id,
                from_status="",
                to_status="active",
                reason=reason,
                metadata=metadata,
            )

            return stop

    def get(self, stop_id: str) -> Optional[EmergencyStopRecord]:
        """Retrieve a stop record by its ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM emergency_stops WHERE stop_id = ?",
            (stop_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_stop(row)

    def require(self, stop_id: str) -> EmergencyStopRecord:
        """Retrieve a stop record or raise StopNotFoundError."""
        stop = self.get(stop_id)
        if stop is None:
            raise StopNotFoundError(stop_id)
        return stop

    def list(
        self,
        scope: Optional[str] = None,
        target_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[EmergencyStopRecord]:
        """List stop records with optional filters."""
        query = "SELECT * FROM emergency_stops WHERE 1=1"
        params: list[Any] = []
        if scope is not None:
            _validate_scope(scope)
            query += " AND scope = ?"
            params.append(scope)
        if target_id is not None:
            query += " AND target_id = ?"
            params.append(target_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_stop(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def _transition(
        self,
        stop_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> EmergencyStopRecord:
        """Internal: transition a stop's status. Caller must hold lock."""
        stop = self.require(stop_id)
        _validate_stop_transition(stop.status, new_status)

        now = _now_timestamp()
        cur = self._conn.cursor()

        if new_status == "released":
            cur.execute(
                "UPDATE emergency_stops SET status = ?, updated_at = ?, released_at = ? WHERE stop_id = ?",
                (new_status, now, now, stop_id),
            )
        else:
            cur.execute(
                "UPDATE emergency_stops SET status = ?, updated_at = ? WHERE stop_id = ?",
                (new_status, now, stop_id),
            )
        self._conn.commit()

        self._record_event(
            stop_id=stop_id,
            scope=stop.scope,
            target_id=stop.target_id,
            from_status=stop.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        stop.status = new_status
        stop.updated_at = now
        if new_status == "released":
            stop.released_at = now
        return stop

    def release(self, stop_id: str, reason: str = "") -> EmergencyStopRecord:
        """Release an active stop (manually lift it)."""
        with self._lock:
            return self._transition(stop_id, "released", reason=reason)

    def expire(self, stop_id: str, reason: str = "") -> EmergencyStopRecord:
        """Expire a stop (e.g., TTL reached)."""
        with self._lock:
            return self._transition(stop_id, "expired", reason=reason)

    # ------------------------------------------------------------------
    # Check methods
    # ------------------------------------------------------------------

    def is_stopped(
        self,
        agent_id: str,
        intent_id: str,
        capability_id: str,
    ) -> tuple[bool, Optional[EmergencyStopRecord]]:
        """Check if any active stop applies to the given agent, intent, and capability.

        Checks stops in order: global -> agent -> intent -> capability.
        Returns (True, stop_record) if any active stop is found, (False, None) otherwise.

        Also auto-expires stops whose TTL has passed.
        """
        now = _now_timestamp()

        with self._lock:
            cur = self._conn.cursor()

            # Auto-expire stops whose TTL has passed
            cur.execute(
                "SELECT * FROM emergency_stops WHERE status = 'active' AND expires_at IS NOT NULL AND expires_at <= ?",
                (now,),
            )
            expired_rows = cur.fetchall()
            for row in expired_rows:
                stop = self._row_to_stop(row)
                self._transition(
                    stop.stop_id,
                    "expired",
                    reason="TTL reached",
                    metadata={"auto_expired": True, "expires_at": stop.expires_at},
                )

            # Check global stops
            cur.execute(
                "SELECT * FROM emergency_stops WHERE scope = 'global' AND status = 'active' LIMIT 1",
            )
            row = cur.fetchone()
            if row is not None:
                return True, self._row_to_stop(row)

            # Check agent stops
            cur.execute(
                "SELECT * FROM emergency_stops WHERE scope = 'agent' AND target_id = ? AND status = 'active' LIMIT 1",
                (agent_id,),
            )
            row = cur.fetchone()
            if row is not None:
                return True, self._row_to_stop(row)

            # Check intent stops
            cur.execute(
                "SELECT * FROM emergency_stops WHERE scope = 'intent' AND target_id = ? AND status = 'active' LIMIT 1",
                (intent_id,),
            )
            row = cur.fetchone()
            if row is not None:
                return True, self._row_to_stop(row)

            # Check capability stops
            cur.execute(
                "SELECT * FROM emergency_stops WHERE scope = 'capability' AND target_id = ? AND status = 'active' LIMIT 1",
                (capability_id,),
            )
            row = cur.fetchone()
            if row is not None:
                return True, self._row_to_stop(row)

            return False, None

    def assert_not_stopped(
        self,
        agent_id: str,
        intent_id: str,
        capability_id: str,
    ) -> None:
        """Raise EmergencyStopError if any active stop applies.

        This is a convenience method for callers that want to fail-fast.
        """
        stopped, record = self.is_stopped(agent_id, intent_id, capability_id)
        if stopped and record is not None:
            raise EmergencyStopError(
                f"Operation blocked by emergency stop '{record.stop_id}': "
                f"scope={record.scope}, target={record.target_id!r}, "
                f"reason={record.reason!r}"
            )

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def events(
        self,
        stop_id: Optional[str] = None,
    ) -> list[StopEvent]:
        """Get stop events, optionally filtered by stop_id."""
        query = "SELECT * FROM stop_events"
        params: list[Any] = []
        if stop_id is not None:
            query += " WHERE stop_id = ?"
            params.append(stop_id)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[StopEvent]:
        """Get all stop events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM stop_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
