"""
Agent Address and Route Book

Maintains agent addresses, capabilities, trust zones, routes, availability,
proof requirements, and reputation.  Provides explicit state transitions
(REGISTERED -> ACTIVE -> SUSPENDED -> REVOKED) and a deterministic route
planner that respects trust zones, proof requirements, availability,
reputation, and cost.  All authority-sensitive operations require a
capability token and an optional policy evaluator.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# Valid agent entry states and allowed transitions
AGENT_STATES = ("REGISTERED", "ACTIVE", "SUSPENDED", "REVOKED")
AGENT_TRANSITIONS: Dict[str, Tuple[str, ...]] = {
    "REGISTERED": ("ACTIVE", "SUSPENDED"),
    "ACTIVE": ("SUSPENDED", "REVOKED"),
    "SUSPENDED": ("ACTIVE", "REVOKED"),
    "REVOKED": (),
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AgentAddressBookError(Exception):
    """Base exception for the agent address and route book."""
    pass


class AgentNotFoundError(AgentAddressBookError):
    """Raised when an agent is not found."""

    def __init__(self, agent_id: str) -> None:
        super().__init__(f"Agent not found: {agent_id!r}")


class DuplicateAgentError(AgentAddressBookError):
    """Raised when a duplicate agent is registered."""

    def __init__(self, agent_id: str) -> None:
        super().__init__(f"Agent already registered: {agent_id!r}")


class InvalidAgentStateTransitionError(AgentAddressBookError):
    """Raised for invalid state transitions."""

    def __init__(self, from_state: str, to_state: str) -> None:
        super().__init__(
            f"Cannot transition from {from_state!r} to {to_state!r}"
        )


class PermissionDeniedError(AgentAddressBookError):
    """Raised when a capability or policy check fails."""

    def __init__(self, action: str, reason: str = "") -> None:
        msg = f"Permission denied for action {action!r}"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class RoutingFailedError(AgentAddressBookError):
    """Raised when routing fails."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# Agent entry stored in the address book
@dataclass
class AgentAddressEntry:
    """A record in the agent address book."""
    agent_id: str
    display_name: str
    capabilities: List[str] = field(default_factory=list)
    trust_zone: str = "public"
    proof_requirements: List[Dict[str, Any]] = field(default_factory=list)
    availability: float = 1.0
    endpoint: str = ""
    status: str = "REGISTERED"   # one of AGENT_STATES
    reputation: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValueError("agent_id must be non-empty")
        if self.status not in AGENT_STATES:
            raise ValueError(f"Invalid status: {self.status!r}")
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AgentAddressEntry:
        return cls(
            agent_id=data["agent_id"],
            display_name=data.get("display_name", ""),
            capabilities=data.get("capabilities", []),
            trust_zone=data.get("trust_zone", "public"),
            proof_requirements=data.get("proof_requirements", []),
            availability=float(data.get("availability", 1.0)),
            endpoint=data.get("endpoint", ""),
            status=data.get("status", "REGISTERED"),
            reputation=float(data.get("reputation", 0.0)),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


@dataclass
class RouteBookEntry:
    """A recorded route decision."""
    route_id: str = field(default_factory=_generate_id)
    required_capability: str = ""
    trust_zone: Optional[str] = None
    selected_agent_id: Optional[str] = None
    decision: str = "rejected"      # "accepted" or "rejected"
    reason: str = ""
    cost_estimate: float = 0.0
    reputation_used: float = 0.0
    proofs_validated: bool = False
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()


# ---------------------------------------------------------------------------
# Policy evaluator signature
# ---------------------------------------------------------------------------
#
# The policy evaluator is an optional callable that receives:
#   action       - a string like "agent:register", "agent:suspend", "route:request"
#   target_id    - the affected agent ID (may be None)
#   capability_token - the capability token string provided by the caller (may be None)
#   context      - additional context dict
# It must return True to permit the action, or False to deny it.
#
PolicyEvaluator = Callable[[str, Optional[str], Optional[str], Dict[str, Any]], bool]


# ---------------------------------------------------------------------------
# AgentAddressAndRouteBook
# ---------------------------------------------------------------------------


class AgentAddressAndRouteBook:
    """
    SQLite-backed agent address and route book.

    Stores agent entries with capabilities, trust zones, proof requirements,
    availability and reputation.  Exposes explicit state-machine transitions
    gated by an optional policy evaluator.  Route planning filters agents by
    capability, trust zone, availability, cost, reputation, and proof
    requirements before selecting the best match.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        *,
        policy_evaluator: PolicyEvaluator | None = None,
        reputation_ledger: Any = None,
        cost_model: Any = None,
        verifier_mesh: Any = None,
    ) -> None:
        self._policy_evaluator = policy_evaluator
        self._reputation_ledger = reputation_ledger
        self._cost_model = cost_model
        self._verifier_mesh = verifier_mesh
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS agent_entries (
                agent_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                capabilities TEXT NOT NULL DEFAULT '[]',
                trust_zone TEXT NOT NULL DEFAULT 'public',
                proof_requirements TEXT NOT NULL DEFAULT '[]',
                availability REAL NOT NULL DEFAULT 1.0,
                endpoint TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'REGISTERED',
                reputation REAL NOT NULL DEFAULT 0.0,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS route_book (
                route_id TEXT PRIMARY KEY,
                required_capability TEXT NOT NULL,
                trust_zone TEXT,
                selected_agent_id TEXT,
                decision TEXT NOT NULL DEFAULT 'rejected',
                reason TEXT NOT NULL DEFAULT '',
                cost_estimate REAL NOT NULL DEFAULT 0.0,
                reputation_used REAL NOT NULL DEFAULT 0.0,
                proofs_validated INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_entries_capabilities
            ON agent_entries(capabilities)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_entries_trust_zone
            ON agent_entries(trust_zone)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_entries_status
            ON agent_entries(status)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Authority checkpoint
    # ------------------------------------------------------------------

    def _check_authority(
        self,
        action: str,
        target_id: Optional[str] = None,
        capability_token: Optional[str] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._policy_evaluator is None:
            return
        if not self._policy_evaluator(action, target_id, capability_token, context or {}):
            raise PermissionDeniedError(action)

    # ------------------------------------------------------------------
    # Agent entry management
    # ------------------------------------------------------------------

    def register_agent(
        self,
        agent_id: str,
        display_name: str,
        capabilities: List[str] | None = None,
        trust_zone: str = "public",
        proof_requirements: List[Dict[str, Any]] | None = None,
        availability: float = 1.0,
        endpoint: str = "",
        reputation: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None,
        capability_token: Optional[str] = None,
    ) -> AgentAddressEntry:
        """Register a new agent entry (status REGISTERED)."""
        self._check_authority("agent:register", agent_id, capability_token)

        # Check for duplicates
        existing = self._get_agent(agent_id)
        if existing is not None:
            raise DuplicateAgentError(agent_id)

        caps_json = json.dumps(capabilities or [], sort_keys=True)
        proofs_json = json.dumps(proof_requirements or [], sort_keys=True)
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        now = _now_iso()

        entry = AgentAddressEntry(
            agent_id=agent_id,
            display_name=display_name,
            capabilities=capabilities or [],
            trust_zone=trust_zone,
            proof_requirements=proof_requirements or [],
            availability=availability,
            endpoint=endpoint,
            status="REGISTERED",
            reputation=reputation,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO agent_entries
               (agent_id, display_name, capabilities, trust_zone,
                proof_requirements, availability, endpoint, status,
                reputation, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry.agent_id,
                entry.display_name,
                caps_json,
                entry.trust_zone,
                proofs_json,
                entry.availability,
                entry.endpoint,
                entry.status,
                entry.reputation,
                meta_json,
                entry.created_at,
                entry.updated_at,
            ),
        )
        self._conn.commit()
        return entry

    def get_agent(self, agent_id: str) -> AgentAddressEntry:
        """Retrieve an agent entry by ID (raises AgentNotFoundError)."""
        entry = self._get_agent(agent_id)
        if entry is None:
            raise AgentNotFoundError(agent_id)
        return entry

    def _get_agent(self, agent_id: str) -> AgentAddressEntry | None:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM agent_entries WHERE agent_id = ?", (agent_id,)
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def _row_to_entry(self, row: sqlite3.Row) -> AgentAddressEntry:
        return AgentAddressEntry(
            agent_id=row["agent_id"],
            display_name=row["display_name"],
            capabilities=json.loads(row["capabilities"]),
            trust_zone=row["trust_zone"],
            proof_requirements=json.loads(row["proof_requirements"]),
            availability=row["availability"],
            endpoint=row["endpoint"],
            status=row["status"],
            reputation=row["reputation"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def activate_agent(
        self,
        agent_id: str,
        capability_token: Optional[str] = None,
    ) -> AgentAddressEntry:
        """Transition from REGISTERED -> ACTIVE."""
        self._check_authority("agent:activate", agent_id, capability_token)
        return self._transition_state(agent_id, "ACTIVE")

    def suspend_agent(
        self,
        agent_id: str,
        capability_token: Optional[str] = None,
    ) -> AgentAddressEntry:
        """Transition from ACTIVE/REGISTERED -> SUSPENDED."""
        self._check_authority("agent:suspend", agent_id, capability_token)
        return self._transition_state(agent_id, "SUSPENDED")

    def reactivate_agent(
        self,
        agent_id: str,
        capability_token: Optional[str] = None,
    ) -> AgentAddressEntry:
        """Transition from SUSPENDED -> ACTIVE."""
        self._check_authority("agent:reactivate", agent_id, capability_token)
        return self._transition_state(agent_id, "ACTIVE")

    def revoke_agent(
        self,
        agent_id: str,
        capability_token: Optional[str] = None,
    ) -> AgentAddressEntry:
        """Transition from ACTIVE/SUSPENDED/REGISTERED -> REVOKED."""
        self._check_authority("agent:revoke", agent_id, capability_token)
        return self._transition_state(agent_id, "REVOKED")

    def _transition_state(
        self, agent_id: str, new_state: str
    ) -> AgentAddressEntry:
        entry = self._get_agent(agent_id)
        if entry is None:
            raise AgentNotFoundError(agent_id)

        allowed = AGENT_TRANSITIONS.get(entry.status, ())
        if new_state not in allowed:
            raise InvalidAgentStateTransitionError(entry.status, new_state)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE agent_entries SET status = ?, updated_at = ? WHERE agent_id = ?",
            (new_state, now, agent_id),
        )
        self._conn.commit()

        entry.status = new_state
        entry.updated_at = now
        return entry

    def update_availability(
        self,
        agent_id: str,
        availability: float,
        capability_token: Optional[str] = None,
    ) -> AgentAddressEntry:
        """Update the availability field of an agent entry."""
        self._check_authority("agent:update_availability", agent_id, capability_token)
        entry = self._get_agent(agent_id)
        if entry is None:
            raise AgentNotFoundError(agent_id)
        if not (0.0 <= availability <= 1.0):
            raise ValueError("availability must be between 0.0 and 1.0")
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE agent_entries SET availability = ?, updated_at = ? WHERE agent_id = ?",
            (availability, now, agent_id),
        )
        self._conn.commit()
        entry.availability = availability
        entry.updated_at = now
        return entry

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def list_agents(
        self,
        status: str | None = None,
        trust_zone: str | None = None,
    ) -> List[AgentAddressEntry]:
        """Return all agent entries, optionally filtered by status or trust zone."""
        query = "SELECT * FROM agent_entries WHERE 1=1"
        params: List[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if trust_zone is not None:
            query += " AND trust_zone = ?"
            params.append(trust_zone)
        query += " ORDER BY agent_id"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_entry(row) for row in cur.fetchall()]

    def list_agents_by_capability(
        self, capability: str, status: str = "ACTIVE"
    ) -> List[AgentAddressEntry]:
        """Return active agents that have the given capability."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM agent_entries WHERE status = ?",
            (status,),
        )
        rows = cur.fetchall()
        result: List[AgentAddressEntry] = []
        for row in rows:
            caps = json.loads(row["capabilities"])
            if capability in caps:
                result.append(self._row_to_entry(row))
        return result

    def list_agents_by_trust_zone(
        self, trust_zone: str, status: str = "ACTIVE"
    ) -> List[AgentAddressEntry]:
        """Return active agents in the given trust zone."""
        return self.list_agents(status=status, trust_zone=trust_zone)

    # ------------------------------------------------------------------
    # Proof verification
    # ------------------------------------------------------------------

    def verify_proofs(
        self, agent_id: str, provided_proof_types: List[str]
    ) -> bool:
        """
        Check whether the provided proof types satisfy the agent's
        proof requirements.  Each requirement is a dict with at least
        a 'type' key.  The check is satisfied if every required type
        appears in `provided_proof_types`.  If a verifier_mesh is
        configured, additional verifier-based checks could be added
        here in later waves.
        """
        entry = self.get_agent(agent_id)
        required = {req["type"] for req in entry.proof_requirements if "type" in req}
        if not required:
            return True
        return required.issubset(set(provided_proof_types))

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route(
        self,
        required_capability: str,
        *,
        trust_zone: Optional[str] = None,
        min_reputation: float = float("-inf"),
        max_cost: float = float("inf"),
        min_availability: float = 0.0,
        provided_proof_types: Optional[List[str]] = None,
        capability_token: Optional[str] = None,
    ) -> RouteBookEntry:
        """
        Route a request to the best matching ACTIVE agent.

        The request must satisfy the authority gate.  Candidate agents
        must be ACTIVE, have the required capability, match the trust
        zone (if given), meet min_availability, and satisfy any proof
        requirements (if `provided_proof_types` is supplied).  Among
        eligible candidates the one with the highest reputation is
        chosen (cost is used only as a filter via max_cost).  If no
        candidate qualifies, a rejected entry is returned.
        """
        self._check_authority(
            "route:request",
            target_id=None,
            capability_token=capability_token,
            context={
                "required_capability": required_capability,
                "trust_zone": trust_zone,
            },
        )

        provided = provided_proof_types or []

        # 1. Fetch active agents with the required capability
        candidates = self.list_agents_by_capability(required_capability, status="ACTIVE")

        # 2. Filter by trust_zone, availability, proof requirements, cost, reputation
        scored: List[Tuple[float, AgentAddressEntry]] = []
        for agent in candidates:
            if trust_zone is not None and agent.trust_zone != trust_zone:
                continue
            if agent.availability < min_availability:
                continue

            # Proofs
            if not self.verify_proofs(agent.agent_id, provided):
                continue

            # Reputation (from ledger if available, else stored value)
            rep = self._lookup_reputation(agent.agent_id)
            if rep < min_reputation:
                continue

            # Cost (from cost model if available, else 0.0) — used only as a filter
            cost = self._lookup_cost(agent.agent_id, required_capability)
            if cost > max_cost:
                continue

            # Rank: higher reputation better (cost is only a filter, not a penalty)
            rank = rep
            scored.append((rank, agent))

        if not scored:
            route = RouteBookEntry(
                route_id=_generate_id(),
                required_capability=required_capability,
                trust_zone=trust_zone,
                selected_agent_id=None,
                decision="rejected",
                reason="No eligible agent found for routing",
            )
            self._store_route(route)
            return route

        # 3. Pick best (deterministic tie-break by agent_id)
        scored.sort(key=lambda x: (-x[0], x[1].agent_id))
        best_rank, best_agent = scored[0]

        route = RouteBookEntry(
            route_id=_generate_id(),
            required_capability=required_capability,
            trust_zone=trust_zone,
            selected_agent_id=best_agent.agent_id,
            decision="accepted",
            reason=f"Agent {best_agent.agent_id} selected (rank={best_rank:.2f})",
            cost_estimate=self._lookup_cost(best_agent.agent_id, required_capability),
            reputation_used=self._lookup_reputation(best_agent.agent_id),
            proofs_validated=bool(provided),
        )
        self._store_route(route)
        return route

    def _lookup_reputation(self, agent_id: str) -> float:
        """Obtain reputation score for an agent."""
        if self._reputation_ledger is not None:
            try:
                return self._reputation_ledger.score(agent_id)
            except Exception:
                pass
        entry = self._get_agent(agent_id)
        return entry.reputation if entry else 0.0

    def _lookup_cost(self, agent_id: str, capability: str) -> float:
        """Estimate cost for an agent / capability pair."""
        if self._cost_model is not None:
            try:
                return self._cost_model.estimate_cost(
                    capability=capability, agent_id=agent_id
                )
            except Exception:
                pass
        return 0.0

    def _store_route(self, route: RouteBookEntry) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO route_book
               (route_id, required_capability, trust_zone, selected_agent_id,
                decision, reason, cost_estimate, reputation_used,
                proofs_validated, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                route.route_id,
                route.required_capability,
                route.trust_zone,
                route.selected_agent_id,
                route.decision,
                route.reason,
                route.cost_estimate,
                route.reputation_used,
                1 if route.proofs_validated else 0,
                route.created_at,
            ),
        )
        self._conn.commit()

    def route_history(self, limit: int = 100) -> List[RouteBookEntry]:
        """Return recent route decisions."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM route_book ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        rows = cur.fetchall()
        return [
            RouteBookEntry(
                route_id=row["route_id"],
                required_capability=row["required_capability"],
                trust_zone=row["trust_zone"],
                selected_agent_id=row["selected_agent_id"],
                decision=row["decision"],
                reason=row["reason"],
                cost_estimate=row["cost_estimate"],
                reputation_used=row["reputation_used"],
                proofs_validated=bool(row["proofs_validated"]),
                created_at=row["created_at"],
            )
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def entry_to_dict(self, entry: AgentAddressEntry) -> Dict[str, Any]:
        return entry.to_dict()

    def entry_from_dict(self, data: Dict[str, Any]) -> AgentAddressEntry:
        return AgentAddressEntry.from_dict(data)

    def export_agents(self) -> List[Dict[str, Any]]:
        """Export all agent entries as dicts."""
        return [e.to_dict() for e in self.list_agents()]

    def export_routes(self) -> List[Dict[str, Any]]:
        """Export all route entries as dicts."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM route_book ORDER BY created_at")
        rows = cur.fetchall()
        return [
            {
                "route_id": row["route_id"],
                "required_capability": row["required_capability"],
                "trust_zone": row["trust_zone"],
                "selected_agent_id": row["selected_agent_id"],
                "decision": row["decision"],
                "reason": row["reason"],
                "cost_estimate": row["cost_estimate"],
                "reputation_used": row["reputation_used"],
                "proofs_validated": bool(row["proofs_validated"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()
