"""
Object Store Index Planner: plan indexes for object store categories (refs, lifecycle,
authority, proof, events, memory, routes, contracts, trust domains).

Provides a deterministic planner that analyzes a list of object references and produces
a recommended set of indexes, gated by capability proof. State transitions are recorded
for auditability.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set

from agent_environment_lab.ai_native.object_ref import parse_object_ref, ObjectRefError, UnknownKindError
from agent_environment_lab.ai_native.schemas import known_schema_kinds

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_INDEX_CATEGORIES = frozenset({
    "refs",
    "lifecycle",
    "authority",
    "proof",
    "events",
    "memory",
    "routes",
    "contracts",
    "trust_domains",
})

# Mapping from category to recommended fields for each object kind.
# Each entry: kind -> list of field names to index.
_CATEGORY_INDEX_MAP: Dict[str, Dict[str, List[str]]] = {
    "refs": {
        "principal": ["principal_id"],
        "intent": ["intent_id"],
        "capsule": ["capsule_id"],
        "capability": ["capability_id"],
        "agent": ["agent_id"],
        "instrument": ["instrument_id"],
        "contract": ["contract_id"],
        "proof": ["proof_id"],
        "event": ["event_id"],
        "memory": ["memory_id"],
        "resource": ["resource_id"],
        "route": ["route_id"],
        "commit": ["commit_id"],
    },
    "lifecycle": {
        "intent": ["state"],
        "capsule": [],  # no state field defined in schema
        "contract": ["state"],
        "proof": ["state"],
        "commit": ["accepted"],
        "event": ["kind"],
        "memory": [],
        "route": [],
    },
    "authority": {
        "principal": ["public_identity", "trust_domain", "revoked"],
        "capability": ["issuer", "holder", "target", "action", "revoked"],
        "agent": ["identity", "capabilities", "policy_refs"],
        "instrument": ["required_capabilities", "verifier_refs"],
        "contract": ["authority_grant_id", "verifier_refs"],
        "proof": ["verifier"],
        "event": ["authority_ref"],
        "memory": [],
        "route": [],
        "commit": ["authority_ref"],
    },
    "proof": {
        "proof": ["claim", "verifier", "confidence", "state"],
        "contract": ["proofs", "verifier_refs"],
    },
    "events": {
        "event": ["event_type", "source", "timestamp", "causal_parents"],
    },
    "memory": {
        "memory": ["scope", "confidence", "provenance"],
    },
    "routes": {
        "route": ["request", "target", "reason", "confidence"],
    },
    "contracts": {
        "contract": ["requester_id", "provider_id", "state", "price", "deadline"],
    },
    "trust_domains": {
        "principal": ["trust_domain"],
        "capability": ["issuer", "holder"],
        "agent": ["identity"],
    },
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ObjectStoreIndexPlannerError(Exception):
    """Base exception for object store index planner."""
    pass


class AuthorizationError(ObjectStoreIndexPlannerError):
    """Raised when capability proof is insufficient."""
    pass


class InvalidRefsError(ObjectStoreIndexPlannerError):
    """Raised when an invalid object reference is encountered."""
    pass


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------


class PlanState(str, Enum):
    CREATED = "created"
    ANALYZING = "analyzing"
    PLANNED = "planned"
    REJECTED = "rejected"
    ERROR = "error"


_VALID_PLAN_TRANSITIONS: Dict[PlanState, Set[PlanState]] = {
    PlanState.CREATED: {PlanState.ANALYZING, PlanState.REJECTED},
    PlanState.ANALYZING: {PlanState.PLANNED, PlanState.ERROR, PlanState.REJECTED},
    PlanState.PLANNED: set(),
    PlanState.REJECTED: set(),
    PlanState.ERROR: set(),
}


def _validate_plan_transition(from_state: PlanState, to_state: PlanState) -> None:
    allowed = _VALID_PLAN_TRANSITIONS.get(from_state, set())
    if to_state not in allowed:
        raise ObjectStoreIndexPlannerError(
            f"Cannot transition plan from {from_state.value} to {to_state.value}"
        )


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class IndexSpec:
    """A single recommended index for an object store category."""
    category: str
    object_kind: str
    field: str
    reason: str = ""
    recommended: bool = True
    required_capability: str = ""  # capability needed to create this index (if any)


@dataclass
class IndexPlan:
    """A plan containing a list of index specifications."""
    plan_id: str = ""
    state: str = PlanState.CREATED.value
    entries: List[IndexSpec] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class PlanEvent:
    """A state transition event for an index plan."""
    event_id: str
    plan_id: str
    from_state: str
    to_state: str
    reason: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# ObjectStoreIndexPlanner
# ---------------------------------------------------------------------------


class ObjectStoreIndexPlanner:
    """
    Deterministic index planner that analyzes object references and recommends
    indexes for various categories.

    State transitions:
        (none) -> created -> analyzing -> planned  (success)
        (none) -> created -> rejected (authority denied)
        analyzing -> error (invalid refs)
        analyzing -> rejected (mid-analysis rejection)
    """

    def __init__(
        self,
        required_capability: str = "object_store.index_planner",
        db_path: str = ":memory:",
    ) -> None:
        self._required_capability = required_capability
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()

    def _create_tables(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS index_plans (
                    plan_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL DEFAULT 'created',
                    entries TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS plan_events (
                    event_id TEXT PRIMARY KEY,
                    plan_id TEXT NOT NULL,
                    from_state TEXT NOT NULL,
                    to_state TEXT NOT NULL,
                    reason TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}',
                    FOREIGN KEY (plan_id) REFERENCES index_plans(plan_id)
                )
            """)
            self._conn.commit()

    # ------------------------------------------------------------------
    # Authority check
    # ------------------------------------------------------------------

    def _check_authority(self, capability_proof: Optional[Dict[str, Any]]) -> None:
        """Verify that the capability proof includes the required capability."""
        if capability_proof is None:
            raise AuthorizationError("No capability proof provided")
        caps = capability_proof.get("capabilities", [])
        if self._required_capability not in caps:
            raise AuthorizationError(
                f"Proof missing required capability '{self._required_capability}'"
            )

    # ------------------------------------------------------------------
    # Plan generation
    # ------------------------------------------------------------------

    def plan_indexes(
        self,
        refs: List[str],
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> IndexPlan:
        """
        Analyze the provided object references and produce an index plan.

        Args:
            refs: List of object references (ai://...).
            capability_proof: Capability proof for authorization.

        Returns:
            IndexPlan with recommended indexes.

        Raises:
            AuthorizationError: If the proof is insufficient.
            InvalidRefsError: If any ref is malformed beyond unknown kind.
        """
        self._check_authority(capability_proof)

        # Create plan
        plan = IndexPlan(
            plan_id=_generate_id(),
            state=PlanState.CREATED.value,
            created_at=_now_iso(),
            updated_at=_now_iso(),
            metadata={"capability_proof_hash": hash(json.dumps(capability_proof, sort_keys=True))},
        )
        self._store_plan(plan)
        self._record_event(plan.plan_id, "", PlanState.CREATED.value, "Plan created")

        # Transition to analyzing
        self._transition_plan(plan, PlanState.ANALYZING)
        self._record_event(plan.plan_id, PlanState.CREATED.value, PlanState.ANALYZING.value, "Starting analysis")

        # Parse refs and collect unique kinds
        kinds: Set[str] = set()
        for ref in refs:
            try:
                obj_ref = parse_object_ref(ref)
            except UnknownKindError:
                # Skip references with unknown kinds; they do not block planning
                continue
            except ObjectRefError as e:
                raise InvalidRefsError(f"Invalid object reference: {e}") from e
            kinds.add(obj_ref.kind)

        if not kinds:
            # No valid objects, plan empty
            self._transition_plan(plan, PlanState.PLANNED)
            self._record_event(plan.plan_id, PlanState.ANALYZING.value, PlanState.PLANNED.value, "No objects to index")
            return plan

        # Generate entries
        entries: List[IndexSpec] = []
        for category in VALID_INDEX_CATEGORIES:
            kind_to_fields = _CATEGORY_INDEX_MAP.get(category, {})
            for kind in kinds:
                if kind not in known_schema_kinds():
                    continue  # skip unknown kinds
                fields = kind_to_fields.get(kind, [])
                for field in fields:
                    entry = IndexSpec(
                        category=category,
                        object_kind=kind,
                        field=field,
                        reason=f"Recommended by policy for {category}",
                        recommended=True,
                        required_capability="object_store.create_index",
                    )
                    entries.append(entry)

        plan.entries = entries
        self._update_plan(plan)
        self._transition_plan(plan, PlanState.PLANNED)
        self._record_event(plan.plan_id, PlanState.ANALYZING.value, PlanState.PLANNED.value, "Plan completed")

        return plan

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def _transition_plan(self, plan: IndexPlan, new_state: PlanState) -> None:
        from_state = PlanState(plan.state)
        _validate_plan_transition(from_state, new_state)
        plan.state = new_state.value
        plan.updated_at = _now_iso()
        self._update_plan_state(plan)

    def _update_plan_state(self, plan: IndexPlan) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE index_plans SET state = ?, updated_at = ? WHERE plan_id = ?",
                (plan.state, plan.updated_at, plan.plan_id),
            )
            self._conn.commit()

    def _store_plan(self, plan: IndexPlan) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO index_plans (plan_id, state, entries, created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (
                    plan.plan_id,
                    plan.state,
                    json.dumps([asdict(e) for e in plan.entries], sort_keys=True),
                    plan.created_at,
                    plan.updated_at,
                    json.dumps(plan.metadata, sort_keys=True),
                ),
            )
            self._conn.commit()

    def _update_plan(self, plan: IndexPlan) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE index_plans SET entries = ?, updated_at = ? WHERE plan_id = ?""",
                (
                    json.dumps([asdict(e) for e in plan.entries], sort_keys=True),
                    _now_iso(),
                    plan.plan_id,
                ),
            )
            self._conn.commit()

    def _record_event(
        self,
        plan_id: str,
        from_state: str,
        to_state: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PlanEvent:
        event = PlanEvent(
            event_id=_generate_id(),
            plan_id=plan_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
        )
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO plan_events (event_id, plan_id, from_state, to_state, reason, timestamp, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.event_id,
                    event.plan_id,
                    event.from_state,
                    event.to_state,
                    event.reason,
                    event.timestamp,
                    json.dumps(event.metadata, sort_keys=True),
                ),
            )
            self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_plan(self, plan_id: str) -> Optional[IndexPlan]:
        """Retrieve a plan by ID."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM index_plans WHERE plan_id = ?", (plan_id,))
            row = cur.fetchone()
            if row is None:
                return None
            entries_data = json.loads(row["entries"])
            entries = [IndexSpec(**item) for item in entries_data]
            return IndexPlan(
                plan_id=row["plan_id"],
                state=row["state"],
                entries=entries,
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                metadata=json.loads(row["metadata"]),
            )

    def get_events(self, plan_id: str) -> List[PlanEvent]:
        """Get all state transition events for a plan."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM plan_events WHERE plan_id = ? ORDER BY timestamp",
                (plan_id,),
            )
            events = []
            for row in cur.fetchall():
                events.append(PlanEvent(
                    event_id=row["event_id"],
                    plan_id=row["plan_id"],
                    from_state=row["from_state"],
                    to_state=row["to_state"],
                    reason=row["reason"],
                    timestamp=row["timestamp"],
                    metadata=json.loads(row["metadata"]),
                ))
            return events

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
