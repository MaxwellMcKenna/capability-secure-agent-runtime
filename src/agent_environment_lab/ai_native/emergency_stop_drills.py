"""
Emergency stop drills: exercises global, agent, intent, capability, route, market, and mesh stop controls.

Provides a unified interface to activate, release, expire, and check stops across all scopes.
Models state transitions explicitly for later inspection, replay, and verification.  Where authority,
money, side effects, memory, or cross-peer communication appear, explicit policy/capability/proof
inputs are required.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.emergency_stop import (
    EmergencyStop,
    EmergencyStopRecord,
    InvalidScopeError as BaseInvalidScopeError,
    InvalidStatusTransitionError as BaseInvalidStatusTransitionError,
    StopNotFoundError as BaseStopNotFoundError,
)

# ---------------------------------------------------------------------------
# New stop scopes
# ---------------------------------------------------------------------------
STOP_SCOPE_ROUTE = "route"
STOP_SCOPE_MARKET = "market"
STOP_SCOPE_MESH = "mesh"

VALID_DRILL_SCOPES = frozenset({
    STOP_SCOPE_ROUTE,
    STOP_SCOPE_MARKET,
    STOP_SCOPE_MESH,
})

VALID_STOP_STATUSES = frozenset({"active", "released", "expired"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class DrillStopError(Exception):
    """Base exception for drill stop errors."""


class InvalidDrillScopeError(DrillStopError):
    """Raised when an invalid drill scope is used."""

    def __init__(self, scope: str) -> None:
        super().__init__(f"Invalid drill stop scope: {scope!r}. Valid: {sorted(VALID_DRILL_SCOPES)}")


class DrillStopNotFoundError(DrillStopError):
    """Raised when a drill stop record is not found."""


class AuthorityDeniedError(DrillStopError):
    """Raised when authority to manage stops is denied."""


class InvalidStatusTransitionError(DrillStopError):
    """Raised when a drill stop status transition is not allowed."""


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class DrillStopRecord:
    """A stop record for route, market, or mesh scopes."""
    stop_id: str
    scope: str
    target_id: str
    reason: str
    status: str
    created_at: float
    updated_at: float
    released_at: Optional[float] = None
    expires_at: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DrillStopRecord":
        # Filter out unexpected keys to be safe
        keys = {
            "stop_id", "scope", "target_id", "reason", "status",
            "created_at", "updated_at", "released_at", "expires_at", "metadata",
        }
        filtered = {k: data[k] for k in keys if k in data}
        return cls(**filtered)


@dataclass
class DrillStopEvent:
    """An event recording a state transition for a drill stop."""
    event_id: str
    stop_id: str
    scope: str
    target_id: str
    from_status: str
    to_status: str
    reason: str
    timestamp: float
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DrillStopEvent":
        return cls(**data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


# Valid status transitions for drill stops (same semantics as EmergencyStop)
_VALID_DRILL_TRANSITIONS: dict[str, frozenset[str]] = {
    "active": frozenset({"released", "expired"}),
    "released": frozenset(),
    "expired": frozenset(),
}


def _validate_drill_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_DRILL_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError(
            f"Cannot transition drill stop from '{from_status}' to '{to_status}'"
        )


# ---------------------------------------------------------------------------
# EmergencyStopDrills
# ---------------------------------------------------------------------------

class EmergencyStopDrills:
    """
    Unified stop controls covering global, agent, intent, capability (backed by EmergencyStop),
    plus route, market, and mesh stops with their own SQLite-backed persistence.

    Activation, release, and expiry require explicit authority (a capability grant or a
    configurable authorization callable).  State transitions are recorded for later
    inspection, replay, or verification.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        authorization_check: Optional[Callable[[str, str, str], bool]] = None,
    ) -> None:
        self._db_path = db_path
        self._authorization_check = authorization_check
        self._lock = threading.Lock()

        # Separate SQLite connection for drill-specific tables
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

        # Delegate basic scopes (global/agent/intent/capability) to the existing EmergencyStop
        self._basic_stop = EmergencyStop(db_path=db_path)

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        for scope in VALID_DRILL_SCOPES:
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {scope}_stops (
                    stop_id TEXT PRIMARY KEY,
                    scope TEXT NOT NULL DEFAULT '{scope}',
                    target_id TEXT NOT NULL DEFAULT '',
                    reason TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    released_at REAL,
                    expires_at REAL,
                    metadata TEXT NOT NULL DEFAULT '{{}}'
                )
            """)
            cur.execute(f"""
                CREATE TABLE IF NOT EXISTS {scope}_stop_events (
                    event_id TEXT PRIMARY KEY,
                    stop_id TEXT NOT NULL,
                    scope TEXT NOT NULL DEFAULT '{scope}',
                    target_id TEXT NOT NULL DEFAULT '',
                    from_status TEXT NOT NULL,
                    to_status TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    timestamp REAL NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{{}}'
                )
            """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Authority
    # ------------------------------------------------------------------

    def _authorize(self, grant_id: str, action: str, target: str) -> None:
        """
        Check authorization for a stop management operation.

        If an authorization_check callable was provided, it is invoked with
        (grant_id, action, target).  If no check is configured, authority is
        denied by default to enforce explicit policy/capability inputs.
        """
        if self._authorization_check is None:
            raise AuthorityDeniedError(
                f"No authorization check configured for action '{action}' on '{target}'"
            )
        if not self._authorization_check(grant_id, action, target):
            raise AuthorityDeniedError(
                f"Authorization denied for action '{action}' on '{target}' (grant_id={grant_id!r})"
            )

    # ------------------------------------------------------------------
    # Event recording (drill scopes)
    # ------------------------------------------------------------------

    def _record_drill_event(
        self,
        scope: str,
        stop_id: str,
        target_id: str,
        from_status: str,
        to_status: str,
        reason: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DrillStopEvent:
        event = DrillStopEvent(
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
            f"""INSERT INTO {scope}_stop_events
                (event_id, stop_id, scope, target_id, from_status, to_status, reason, timestamp, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                stop_id,
                scope,
                target_id,
                from_status,
                to_status,
                reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # Basic stop controls (delegated to EmergencyStop)
    # ------------------------------------------------------------------

    def activate_basic_stop(
        self,
        scope: str,
        target_id: str = "",
        reason: str = "",
        *,
        ttl_seconds: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
        grant_id: str = "",
    ) -> EmergencyStopRecord:
        """Activate a stop for one of the basic scopes (global/agent/intent/capability)."""
        self._authorize(grant_id, f"stop:activate:{scope}", target_id or scope)
        return self._basic_stop.activate(
            scope=scope,
            target_id=target_id,
            reason=reason,
            ttl_seconds=ttl_seconds,
            metadata=metadata,
        )

    def release_basic_stop(self, stop_id: str, reason: str = "", *, grant_id: str = "") -> EmergencyStopRecord:
        """Release an active basic-scope stop."""
        self._authorize(grant_id, "stop:release", stop_id)
        return self._basic_stop.release(stop_id, reason=reason)

    def expire_basic_stop(self, stop_id: str, reason: str = "") -> EmergencyStopRecord:
        """Expire a basic-scope stop (e.g. TTL)."""
        return self._basic_stop.expire(stop_id, reason=reason)

    # ------------------------------------------------------------------
    # Drill stop controls (route, market, mesh)
    # ------------------------------------------------------------------

    def _insert_drill_stop(
        self,
        scope: str,
        target_id: str,
        reason: str,
        ttl_seconds: Optional[float],
        metadata: Optional[dict[str, Any]],
    ) -> DrillStopRecord:
        now = _now_timestamp()
        expires_at = (now + ttl_seconds) if ttl_seconds is not None else None
        stop_id = _generate_id()
        cur = self._conn.cursor()
        cur.execute(
            f"""INSERT INTO {scope}_stops
                (stop_id, scope, target_id, reason, status, created_at, updated_at, released_at, expires_at, metadata)
                VALUES (?, ?, ?, ?, 'active', ?, ?, NULL, ?, ?)""",
            (
                stop_id, scope, target_id, reason,
                now, now, expires_at,
                json.dumps(metadata or {}, sort_keys=True),
            ),
        )
        self._conn.commit()
        record = DrillStopRecord(
            stop_id=stop_id,
            scope=scope,
            target_id=target_id,
            reason=reason,
            status="active",
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
            metadata=metadata or {},
        )
        self._record_drill_event(scope, stop_id, target_id, "", "active", reason, metadata)
        return record

    def activate_drill_stop(
        self,
        scope: str,
        target_id: str = "",
        reason: str = "",
        *,
        ttl_seconds: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
        grant_id: str = "",
    ) -> DrillStopRecord:
        """Activate a stop for a drill scope (route, market, mesh)."""
        if scope not in VALID_DRILL_SCOPES:
            raise InvalidDrillScopeError(scope)
        self._authorize(grant_id, f"stop:activate:{scope}", target_id or scope)
        return self._insert_drill_stop(scope, target_id, reason, ttl_seconds, metadata)

    def get_drill_stop(self, scope: str, stop_id: str) -> Optional[DrillStopRecord]:
        if scope not in VALID_DRILL_SCOPES:
            raise InvalidDrillScopeError(scope)
        cur = self._conn.cursor()
        cur.execute(f"SELECT * FROM {scope}_stops WHERE stop_id = ?", (stop_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return DrillStopRecord(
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

    def _transition_drill_stop(
        self,
        scope: str,
        stop_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> DrillStopRecord:
        record = self.get_drill_stop(scope, stop_id)
        if record is None:
            raise DrillStopNotFoundError(f"Drill stop {stop_id!r} not found in scope {scope!r}")
        _validate_drill_transition(record.status, new_status)
        now = _now_timestamp()
        cur = self._conn.cursor()
        if new_status == "released":
            cur.execute(
                f"UPDATE {scope}_stops SET status = ?, updated_at = ?, released_at = ? WHERE stop_id = ?",
                (new_status, now, now, stop_id),
            )
        else:
            cur.execute(
                f"UPDATE {scope}_stops SET status = ?, updated_at = ? WHERE stop_id = ?",
                (new_status, now, stop_id),
            )
        self._conn.commit()
        self._record_drill_event(scope, stop_id, record.target_id, record.status, new_status, reason, metadata)
        record.status = new_status
        record.updated_at = now
        if new_status == "released":
            record.released_at = now
        return record

    def release_drill_stop(
        self,
        scope: str,
        stop_id: str,
        reason: str = "",
        *,
        grant_id: str = "",
    ) -> DrillStopRecord:
        """Release an active drill stop."""
        self._authorize(grant_id, f"stop:release:{scope}", stop_id)
        return self._transition_drill_stop(scope, stop_id, "released", reason)

    def expire_drill_stop(self, scope: str, stop_id: str, reason: str = "") -> DrillStopRecord:
        """Expire a drill stop (e.g. TTL)."""
        return self._transition_drill_stop(scope, stop_id, "expired", reason)

    # ------------------------------------------------------------------
    # Active stop queries (drill scopes, with auto-expiry)
    # ------------------------------------------------------------------

    def _get_active_drill_stops(self, scope: str) -> list[DrillStopRecord]:
        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(f"SELECT * FROM {scope}_stops WHERE status = 'active'")
        rows = cur.fetchall()
        active: list[DrillStopRecord] = []
        for row in rows:
            record = DrillStopRecord(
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
            # Auto-expire if TTL has passed
            if record.expires_at is not None and now > record.expires_at:
                self._transition_drill_stop(scope, record.stop_id, "expired", "TTL reached")
                continue
            active.append(record)
        return active

    # ------------------------------------------------------------------
    # Stop-check helpers for drill scopes
    # ------------------------------------------------------------------

    def check_route_stop(self, capability: str = "", agent_id: str = "") -> bool:
        """Return True if any active route stop blocks routing involving the given capability or agent."""
        stops = self._get_active_drill_stops(STOP_SCOPE_ROUTE)
        for stop in stops:
            if stop.target_id == "":
                return True  # global route stop
            if capability and stop.target_id == capability:
                return True
            if agent_id and stop.target_id == agent_id:
                return True
        return False

    def check_market_stop(self, listing_id: str = "", agent_id: str = "") -> bool:
        """Return True if any active market stop blocks the given listing or agent."""
        stops = self._get_active_drill_stops(STOP_SCOPE_MARKET)
        for stop in stops:
            if stop.target_id == "":
                return True
            if listing_id and stop.target_id == listing_id:
                return True
            if agent_id and stop.target_id == agent_id:
                return True
        return False

    def check_mesh_stop(self, agent_id: str = "") -> bool:
        """Return True if any active mesh stop blocks mesh communication for the given peer."""
        stops = self._get_active_drill_stops(STOP_SCOPE_MESH)
        for stop in stops:
            if stop.target_id == "":
                return True
            if agent_id and stop.target_id == agent_id:
                return True
        return False

    # ------------------------------------------------------------------
    # Unified stop check (all scopes)
    # ------------------------------------------------------------------

    def is_stopped(
        self,
        agent_id: str = "",
        intent_id: str = "",
        capability_id: str = "",
        route_capability: str = "",
        route_agent_id: str = "",
        market_listing_id: str = "",
        market_agent_id: str = "",
        mesh_peer_id: str = "",
    ) -> bool:
        """
        Return True if any active stop (basic or drill) covers the given context.

        Basic stops are checked first (global/agent/intent/capability), then
        drill stops for route, market, and mesh.
        """
        # Basic scopes
        blocked, _ = self._basic_stop.is_stopped(
            agent_id=agent_id,
            intent_id=intent_id,
            capability_id=capability_id,
        )
        if blocked:
            return True

        # Drill scopes
        if route_capability or route_agent_id:
            if self.check_route_stop(capability=route_capability, agent_id=route_agent_id):
                return True
        if market_listing_id or market_agent_id:
            if self.check_market_stop(listing_id=market_listing_id, agent_id=market_agent_id):
                return True
        if mesh_peer_id:
            if self.check_mesh_stop(agent_id=mesh_peer_id):
                return True
        return False

    # ------------------------------------------------------------------
    # Serialization / inspection helpers
    # ------------------------------------------------------------------

    def list_drill_stops(self, scope: str, status: Optional[str] = None) -> list[DrillStopRecord]:
        if scope not in VALID_DRILL_SCOPES:
            raise InvalidDrillScopeError(scope)
        query = f"SELECT * FROM {scope}_stops"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [DrillStopRecord(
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
        ) for row in cur.fetchall()]

    def drill_stop_events(self, scope: str, stop_id: Optional[str] = None) -> list[DrillStopEvent]:
        if scope not in VALID_DRILL_SCOPES:
            raise InvalidDrillScopeError(scope)
        query = f"SELECT * FROM {scope}_stop_events"
        params: list[Any] = []
        if stop_id is not None:
            query += " WHERE stop_id = ?"
            params.append(stop_id)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [DrillStopEvent(
            event_id=row["event_id"],
            stop_id=row["stop_id"],
            scope=row["scope"],
            target_id=row["target_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        ) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()
        self._basic_stop.close()
