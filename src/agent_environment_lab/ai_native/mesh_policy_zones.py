"""
Mesh policy zones: routing policies for local-only, org-only, approved-peer,
and public routing.

Provides a policy zone model that constrains which peers a message can be
routed to based on the zone of the sender and the target. Zones are
enforced at the mesh routing layer and can be inspected, replayed, or
verified by later waves.
"""

from __future__ import annotations

import enum
import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Zone definitions
# ---------------------------------------------------------------------------


class MeshPolicyZone(enum.Enum):
    """Policy zones for mesh routing, ordered from most restrictive to least."""
    LOCAL_ONLY = "local_only"
    ORG_ONLY = "org_only"
    APPROVED_PEER = "approved_peer"
    PUBLIC = "public"

    def allows(self, target_zone: MeshPolicyZone) -> bool:
        """Return True if this zone allows routing to the target zone.

        The zone ordering is: LOCAL_ONLY < ORG_ONLY < APPROVED_PEER < PUBLIC.
        A zone allows routing to itself and any zone that is equally or less
        restrictive (i.e., higher in the ordering). For example, LOCAL_ONLY
        only allows LOCAL_ONLY; ORG_ONLY allows ORG_ONLY and LOCAL_ONLY;
        PUBLIC allows all zones.
        """
        order = [
            MeshPolicyZone.LOCAL_ONLY,
            MeshPolicyZone.ORG_ONLY,
            MeshPolicyZone.APPROVED_PEER,
            MeshPolicyZone.PUBLIC,
        ]
        sender_idx = order.index(self)
        target_idx = order.index(target_zone)
        # Sender can route to zones that are <= its own restrictiveness
        return target_idx <= sender_idx


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MeshPolicyZoneError(Exception):
    """Base exception for mesh policy zone errors."""
    pass


class UnknownZoneError(MeshPolicyZoneError):
    """Raised when an unknown zone name is used."""

    def __init__(self, zone: str) -> None:
        self.zone = zone
        super().__init__(f"Unknown mesh policy zone: {zone!r}")


class ZoneRoutingDeniedError(MeshPolicyZoneError):
    """Raised when routing is denied by zone policy."""

    def __init__(self, sender_zone: str, target_zone: str, reason: str) -> None:
        self.sender_zone = sender_zone
        self.target_zone = target_zone
        super().__init__(
            f"Routing denied: sender zone {sender_zone!r} -> target zone {target_zone!r}: {reason}"
        )


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZoneAssignment:
    """Assignment of a peer agent to a policy zone."""
    agent_id: str
    zone: MeshPolicyZone
    assigned_at: str
    assigned_by: str
    reason: str = ""


@dataclass(frozen=True)
class ZoneRoutingRequest:
    """A routing request with zone information."""
    sender_agent_id: str
    sender_zone: MeshPolicyZone
    target_agent_id: str
    target_zone: MeshPolicyZone
    message_type: str
    payload: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ZoneRoutingDecision:
    """Result of a zone policy routing check."""
    allowed: bool
    reason: str
    sender_zone: MeshPolicyZone
    target_zone: MeshPolicyZone
    request_id: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def parse_zone(name: str) -> MeshPolicyZone:
    """Parse a zone name string into a MeshPolicyZone enum value.

    Raises UnknownZoneError if the name is not valid.
    """
    for zone in MeshPolicyZone:
        if zone.value == name:
            return zone
    raise UnknownZoneError(name)


# ---------------------------------------------------------------------------
# MeshPolicyZones
# ---------------------------------------------------------------------------


class MeshPolicyZones:
    """
    SQLite-backed policy zone registry for mesh routing.

    Manages zone assignments for peer agents and enforces routing policies
    based on zone membership. Supports local-only, org-only, approved-peer,
    and public routing policies.

    State transitions are recorded in the database so later waves can
    inspect, replay, or verify them.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS zone_assignments (
                    assignment_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    zone TEXT NOT NULL,
                    assigned_at TEXT NOT NULL,
                    assigned_by TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    UNIQUE(agent_id)
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_zone_assignments_agent
                ON zone_assignments(agent_id)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_zone_assignments_zone
                ON zone_assignments(zone)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS zone_routing_decisions (
                    decision_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    sender_agent_id TEXT NOT NULL,
                    sender_zone TEXT NOT NULL,
                    target_agent_id TEXT NOT NULL,
                    target_zone TEXT NOT NULL,
                    message_type TEXT NOT NULL,
                    allowed INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_zone_routing_decisions_sender
                ON zone_routing_decisions(sender_agent_id)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_zone_routing_decisions_target
                ON zone_routing_decisions(target_agent_id)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS zone_transition_log (
                    transition_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    old_zone TEXT,
                    new_zone TEXT NOT NULL,
                    changed_by TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_zone_transition_log_agent
                ON zone_transition_log(agent_id)
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Zone assignment management
    # ------------------------------------------------------------------

    def assign_zone(
        self,
        agent_id: str,
        zone: MeshPolicyZone,
        assigned_by: str,
        reason: str = "",
    ) -> ZoneAssignment:
        """Assign a peer agent to a policy zone.

        If the agent already has a zone assignment, the old assignment is
        replaced and the transition is logged.
        """
        now = _now_iso()
        assignment_id = _generate_id()

        with self._lock:
            # Check for existing assignment
            cur = self._conn.execute(
                "SELECT zone FROM zone_assignments WHERE agent_id = ?",
                (agent_id,),
            )
            row = cur.fetchone()
            old_zone = row["zone"] if row else None

            # Upsert the assignment
            self._conn.execute(
                """INSERT OR REPLACE INTO zone_assignments
                   (assignment_id, agent_id, zone, assigned_at, assigned_by, reason)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (assignment_id, agent_id, zone.value, now, assigned_by, reason),
            )

            # Log the transition
            self._conn.execute(
                """INSERT INTO zone_transition_log
                   (transition_id, agent_id, old_zone, new_zone, changed_by, reason, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (_generate_id(), agent_id, old_zone, zone.value, assigned_by, reason, now),
            )

            self._conn.commit()

        return ZoneAssignment(
            agent_id=agent_id,
            zone=zone,
            assigned_at=now,
            assigned_by=assigned_by,
            reason=reason,
        )

    def get_zone(self, agent_id: str) -> Optional[MeshPolicyZone]:
        """Get the policy zone for a peer agent.

        Returns None if the agent has no zone assignment.
        """
        with self._lock:
            cur = self._conn.execute(
                "SELECT zone FROM zone_assignments WHERE agent_id = ?",
                (agent_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return parse_zone(row["zone"])

    def remove_assignment(self, agent_id: str) -> bool:
        """Remove a zone assignment for an agent.

        Returns True if the assignment existed and was removed.
        """
        now = _now_iso()
        with self._lock:
            cur = self._conn.execute(
                "SELECT zone FROM zone_assignments WHERE agent_id = ?",
                (agent_id,),
            )
            row = cur.fetchone()
            if row is None:
                return False
            old_zone = row["zone"]

            self._conn.execute(
                "DELETE FROM zone_assignments WHERE agent_id = ?",
                (agent_id,),
            )

            # Log the removal as a transition to None
            self._conn.execute(
                """INSERT INTO zone_transition_log
                   (transition_id, agent_id, old_zone, new_zone, changed_by, reason, created_at)
                   VALUES (?, ?, ?, 'none', 'system', 'assignment removed', ?)""",
                (_generate_id(), agent_id, old_zone, now),
            )

            self._conn.commit()
        return True

    def list_assignments(self) -> List[ZoneAssignment]:
        """List all zone assignments."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM zone_assignments ORDER BY assigned_at"
            ).fetchall()
        results: List[ZoneAssignment] = []
        for row in rows:
            results.append(ZoneAssignment(
                agent_id=row["agent_id"],
                zone=parse_zone(row["zone"]),
                assigned_at=row["assigned_at"],
                assigned_by=row["assigned_by"],
                reason=row["reason"],
            ))
        return results

    def list_agents_in_zone(self, zone: MeshPolicyZone) -> List[str]:
        """List all agent IDs assigned to a specific zone."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT agent_id FROM zone_assignments WHERE zone = ?",
                (zone.value,),
            ).fetchall()
        return [row["agent_id"] for row in rows]

    # ------------------------------------------------------------------
    # Routing policy enforcement
    # ------------------------------------------------------------------

    def check_routing(
        self,
        sender_agent_id: str,
        target_agent_id: str,
        message_type: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> ZoneRoutingDecision:
        """Check whether routing from sender to target is allowed by zone policy.

        The decision is based on the zone assignments of both agents:
        - If either agent has no zone assignment, routing is denied.
        - Routing is allowed only if the sender's zone allows the target's zone
          (see MeshPolicyZone.allows()).

        The decision is recorded in the database for audit/inspection.
        """
        sender_zone = self.get_zone(sender_agent_id)
        target_zone = self.get_zone(target_agent_id)

        request_id = _generate_id()
        now = _now_iso()

        if sender_zone is None:
            decision = ZoneRoutingDecision(
                allowed=False,
                reason=f"Sender agent {sender_agent_id!r} has no zone assignment",
                sender_zone=MeshPolicyZone.LOCAL_ONLY,  # default for logging
                target_zone=target_zone or MeshPolicyZone.LOCAL_ONLY,
                request_id=request_id,
            )
        elif target_zone is None:
            decision = ZoneRoutingDecision(
                allowed=False,
                reason=f"Target agent {target_agent_id!r} has no zone assignment",
                sender_zone=sender_zone,
                target_zone=MeshPolicyZone.LOCAL_ONLY,  # default for logging
                request_id=request_id,
            )
        elif sender_zone.allows(target_zone):
            decision = ZoneRoutingDecision(
                allowed=True,
                reason=f"Sender zone {sender_zone.value!r} allows target zone {target_zone.value!r}",
                sender_zone=sender_zone,
                target_zone=target_zone,
                request_id=request_id,
            )
        else:
            decision = ZoneRoutingDecision(
                allowed=False,
                reason=(
                    f"Sender zone {sender_zone.value!r} does not allow "
                    f"routing to target zone {target_zone.value!r}"
                ),
                sender_zone=sender_zone,
                target_zone=target_zone,
                request_id=request_id,
            )

        self._store_decision(
            request_id=request_id,
            sender_agent_id=sender_agent_id,
            sender_zone=decision.sender_zone,
            target_agent_id=target_agent_id,
            target_zone=decision.target_zone,
            message_type=message_type,
            allowed=decision.allowed,
            reason=decision.reason,
            created_at=now,
        )

        return decision

    def _store_decision(
        self,
        request_id: str,
        sender_agent_id: str,
        sender_zone: MeshPolicyZone,
        target_agent_id: str,
        target_zone: MeshPolicyZone,
        message_type: str,
        allowed: bool,
        reason: str,
        created_at: str,
    ) -> None:
        decision_id = _generate_id()
        with self._lock:
            self._conn.execute(
                """INSERT INTO zone_routing_decisions
                   (decision_id, request_id, sender_agent_id, sender_zone,
                    target_agent_id, target_zone, message_type, allowed,
                    reason, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    decision_id,
                    request_id,
                    sender_agent_id,
                    sender_zone.value,
                    target_agent_id,
                    target_zone.value,
                    message_type,
                    1 if allowed else 0,
                    reason,
                    created_at,
                ),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # History and inspection
    # ------------------------------------------------------------------

    def get_routing_decisions(
        self,
        sender_agent_id: Optional[str] = None,
        target_agent_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Retrieve routing decision history, optionally filtered."""
        query = "SELECT * FROM zone_routing_decisions"
        conditions: List[str] = []
        params: List[Any] = []
        if sender_agent_id is not None:
            conditions.append("sender_agent_id = ?")
            params.append(sender_agent_id)
        if target_agent_id is not None:
            conditions.append("target_agent_id = ?")
            params.append(target_agent_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_transition_log(
        self,
        agent_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Retrieve zone transition history, optionally filtered by agent."""
        query = "SELECT * FROM zone_transition_log"
        params: List[Any] = []
        if agent_id is not None:
            query += " WHERE agent_id = ?"
            params.append(agent_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Export all zone assignments as a JSON-serializable dict."""
        assignments = self.list_assignments()
        return {
            "assignments": [
                {
                    "agent_id": a.agent_id,
                    "zone": a.zone.value,
                    "assigned_at": a.assigned_at,
                    "assigned_by": a.assigned_by,
                    "reason": a.reason,
                }
                for a in assignments
            ],
            "exported_at": _now_iso(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], db_path: str = ":memory:") -> MeshPolicyZones:
        """Create a MeshPolicyZones instance from a dict (as produced by to_dict)."""
        zones = cls(db_path=db_path)
        for a in data.get("assignments", []):
            zone = parse_zone(a["zone"])
            zones.assign_zone(
                agent_id=a["agent_id"],
                zone=zone,
                assigned_by=a.get("assigned_by", "import"),
                reason=a.get("reason", ""),
            )
        return zones

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
