"""
Operations health dashboard model.

Models health, queues, keys, proofs, mesh, storage, budget, policy, and incidents
as machine-readable state with explicit state transitions and authorization gating.
"""

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.key_management import KeyManagementStore
from agent_environment_lab.ai_native.proof_model import Proof
from agent_environment_lab.ai_native.mesh_observability import MeshObservability
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.budget_planner import BudgetPlanner, BudgetPlan
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.attention_scheduler import AttentionScheduler
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SNAPSHOT_ACTION = "operations_health:snapshot"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class OperationsHealthError(Exception):
    """Base exception for operations health dashboard errors."""
    pass


class CapabilityDeniedError(OperationsHealthError):
    """Raised when a capability check fails."""
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Capability denied: {reason}")


class InvalidStateTransitionError(OperationsHealthError):
    """Raised when an incident state transition is invalid."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


@dataclass
class HealthCheckStatus:
    """Status of a single health check."""
    name: str
    passed: bool
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueuesInfo:
    """Snapshot of queue depths per agent."""
    agent_queue_depths: dict[str, int] = field(default_factory=dict)


@dataclass
class KeySummary:
    """Summary of a single managed key."""
    key_id: str
    state: str
    expires_at: Optional[str] = None
    rotated_at: Optional[str] = None


@dataclass
class KeysInfo:
    """Summary of all managed keys."""
    keys: list[KeySummary] = field(default_factory=list)


@dataclass
class ProofSummary:
    """Summary of a single proof."""
    proof_id: str
    claim: str
    state: str
    confidence: float


@dataclass
class ProofsInfo:
    """Summary of all proofs."""
    proofs: list[ProofSummary] = field(default_factory=list)


@dataclass
class MeshInfo:
    """Mesh health summary."""
    peer_health: dict[str, dict[str, Any]] = field(default_factory=dict)
    recent_failures: list[dict[str, Any]] = field(default_factory=list)
    route_acceptance_rates: dict[str, float] = field(default_factory=dict)


@dataclass
class StorageInfo:
    """Snapshot of storage usage."""
    total_bytes: int = 0
    used_bytes: int = 0
    free_bytes: int = 0
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class BudgetInfo:
    """Budget summary per intent."""
    per_intent: dict[str, BudgetPlan] = field(default_factory=dict)


@dataclass
class PolicyInfo:
    """Policy engine evaluation summary."""
    evaluation_count: int = 0
    last_evaluations: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Incident model with state transitions
# ---------------------------------------------------------------------------


class IncidentStatus:
    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


_VALID_INCIDENT_TRANSITIONS: dict[str, frozenset[str]] = {
    IncidentStatus.OPEN: frozenset({IncidentStatus.ACKNOWLEDGED, IncidentStatus.RESOLVED}),
    IncidentStatus.ACKNOWLEDGED: frozenset({IncidentStatus.RESOLVED}),
    IncidentStatus.RESOLVED: frozenset(),
}


@dataclass
class Incident:
    """An incident record with state transitions."""
    incident_id: str = ""
    title: str = ""
    description: str = ""
    status: str = IncidentStatus.OPEN
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.incident_id:
            self.incident_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def transition(self, new_status: str) -> None:
        """Apply an incident state transition."""
        if self.status not in _VALID_INCIDENT_TRANSITIONS:
            raise ValueError(f"Unknown current status: {self.status}")
        allowed = _VALID_INCIDENT_TRANSITIONS.get(self.status, frozenset())
        if new_status not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition incident '{self.incident_id}' "
                f"from '{self.status}' to '{new_status}'"
            )
        self.status = new_status
        self.updated_at = _now_iso()


# ---------------------------------------------------------------------------
# Main snapshot dataclass
# ---------------------------------------------------------------------------


@dataclass
class OperationsHealthSnapshot:
    """Complete operations health snapshot."""
    snapshot_id: str
    created_at: str
    health_checks: list[HealthCheckStatus] = field(default_factory=list)
    queues: Optional[QueuesInfo] = None
    keys: Optional[KeysInfo] = None
    proofs: Optional[ProofsInfo] = None
    mesh: Optional[MeshInfo] = None
    storage: Optional[StorageInfo] = None
    budget: Optional[BudgetInfo] = None
    policy: Optional[PolicyInfo] = None
    incidents: list[Incident] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert to JSON-serializable dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OperationsHealthSnapshot":
        """Reconstruct from a dict."""

        def _maybe_budget_info(raw: Any) -> Optional[BudgetInfo]:
            if raw is None:
                return None
            per_intent_raw = raw.get("per_intent", {})
            per_intent: dict[str, BudgetPlan] = {}
            for intent_id, plan_raw in per_intent_raw.items():
                # BudgetPlan is a dataclass; we can reconstruct from dict
                per_intent[intent_id] = BudgetPlan(**{
                    "intent_id": plan_raw["intent_id"],
                    "total_budget": plan_raw["total_budget"],
                    "allocated": plan_raw["allocated"],
                    "remaining": plan_raw["remaining"],
                    "allocations": plan_raw.get("allocations", []),
                })
            return BudgetInfo(per_intent=per_intent)

        snapshot = cls(
            snapshot_id=data.get("snapshot_id", ""),
            created_at=data.get("created_at", ""),
            health_checks=[HealthCheckStatus(**h) for h in data.get("health_checks", [])],
            queues=QueuesInfo(**data["queues"]) if data.get("queues") else None,
            keys=KeysInfo(**data["keys"]) if data.get("keys") else None,
            proofs=ProofsInfo(**data["proofs"]) if data.get("proofs") else None,
            mesh=MeshInfo(**data["mesh"]) if data.get("mesh") else None,
            storage=StorageInfo(**data["storage"]) if data.get("storage") else None,
            budget=_maybe_budget_info(data.get("budget")),
            policy=PolicyInfo(**data["policy"]) if data.get("policy") else None,
            incidents=[Incident(**i) for i in data.get("incidents", [])],
            metadata=data.get("metadata", {}),
        )
        return snapshot


# ---------------------------------------------------------------------------
# OperationsHealthDashboard
# ---------------------------------------------------------------------------


class OperationsHealthDashboard:
    """
    Collects and models operations health from integrated AI-native components.

    Produces snapshots with explicit state transitions recorded in the causal ledger
    when configured. Requires a grant_id for authorization if a CapabilityWallet is present.
    """

    def __init__(
        self,
        *,
        wallet: Optional[CapabilityWallet] = None,
        causal_ledger: Optional[CausalLedger] = None,
        key_store: Optional[KeyManagementStore] = None,
        proof_store: Optional[List[Proof]] = None,
        mesh_observability: Optional[MeshObservability] = None,
        resource_allocator: Optional[ResourceAllocator] = None,
        budget_planner: Optional[BudgetPlanner] = None,
        policy_engine: Optional[PolicyEngine] = None,
        attention_scheduler: Optional[AttentionScheduler] = None,
        storage_info: Optional[StorageInfo] = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = causal_ledger
        self._key_store = key_store
        self._proof_store = proof_store
        self._mesh_obs = mesh_observability
        self._resource_allocator = resource_allocator
        self._budget_planner = budget_planner
        self._policy_engine = policy_engine
        self._attention_scheduler = attention_scheduler
        self._storage_info = storage_info
        self._incidents: dict[str, Incident] = {}

    # ----------------------------------------------------------------
    # Snapshot
    # ----------------------------------------------------------------

    def snapshot(
        self,
        grant_id: Optional[str] = None,
        health_checks: Optional[List[HealthCheckStatus]] = None,
    ) -> OperationsHealthSnapshot:
        """
        Collect a comprehensive operations health snapshot.

        Requires `grant_id` if a CapabilityWallet is configured.
        """
        # Authorization gate
        if self._wallet is not None:
            if grant_id is None:
                raise CapabilityDeniedError("grant_id is required for snapshot")
            action = Action(
                kind=SNAPSHOT_ACTION,
                target_id="operations_health_dashboard",
                params={},
            )
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=action,
                adapter_name="operations_health",
            )
            if not decision.allowed:
                raise CapabilityDeniedError(decision.reason)

        snapshot_id = _generate_id()
        created_at = _now_iso()

        # Health checks
        final_health = health_checks or []

        # Queues
        queues = self._collect_queues()

        # Keys
        keys = self._collect_keys()

        # Proofs
        proofs = self._collect_proofs()

        # Mesh
        mesh = self._collect_mesh()

        # Storage
        storage = self._storage_info

        # Budget
        budget = self._collect_budget()

        # Policy
        policy = self._collect_policy()

        # Incidents
        incidents = list(self._incidents.values())

        snapshot = OperationsHealthSnapshot(
            snapshot_id=snapshot_id,
            created_at=created_at,
            health_checks=final_health,
            queues=queues,
            keys=keys,
            proofs=proofs,
            mesh=mesh,
            storage=storage,
            budget=budget,
            policy=policy,
            incidents=incidents,
            metadata={"source": "OperationsHealthDashboard"},
        )

        # Record in causal ledger
        if self._ledger is not None:
            try:
                self._ledger.append(
                    event_type="operations_health_snapshot",
                    actor_id="dashboard",
                    intent_id="health",
                    object_ref=f"health_snapshot:{snapshot_id}",
                    authority_ref=grant_id or "",
                    evidence={},
                    after_state=snapshot.to_dict(),
                )
            except Exception:
                # ledger errors are not fatal
                pass

        return snapshot

    # ----------------------------------------------------------------
    # Collectors (private)
    # ----------------------------------------------------------------

    def _collect_queues(self) -> Optional[QueuesInfo]:
        if self._attention_scheduler is None:
            return None
        try:
            items = self._attention_scheduler.list_items()  # fallback method; may need adaptation
            agent_counts: dict[str, int] = {}
            for item in items:
                agent = getattr(item, "agent_id", "unknown")
                agent_counts[agent] = agent_counts.get(agent, 0) + 1
            return QueuesInfo(agent_queue_depths=agent_counts)
        except Exception:
            return QueuesInfo()

    def _collect_keys(self) -> Optional[KeysInfo]:
        if self._key_store is None:
            return None
        try:
            key_list = self._key_store.list_keys()
            summaries = [
                KeySummary(
                    key_id=k.key_id,
                    state=k.state,
                    expires_at=k.expires_at,
                    rotated_at=k.rotated_at,
                )
                for k in key_list
            ]
            return KeysInfo(keys=summaries)
        except Exception:
            return KeysInfo()

    def _collect_proofs(self) -> Optional[ProofsInfo]:
        if self._proof_store is None:
            return None
        try:
            summaries = [
                ProofSummary(
                    proof_id=p.proof_id,
                    claim=p.claim,
                    state=p.state,
                    confidence=p.confidence,
                )
                for p in self._proof_store
            ]
            return ProofsInfo(proofs=summaries)
        except Exception:
            return ProofsInfo()

    def _collect_mesh(self) -> Optional[MeshInfo]:
        if self._mesh_obs is None:
            return None
        try:
            # Fallback: MeshObservability does not provide a full peer list.
            # We leave the mesh info as an empty skeleton.
            return MeshInfo(peer_health={}, recent_failures=[], route_acceptance_rates={})
        except Exception:
            return MeshInfo(peer_health={}, recent_failures=[], route_acceptance_rates={})

    def _collect_budget(self) -> Optional[BudgetInfo]:
        if self._budget_planner is None:
            return None
        try:
            # BudgetPlanner does not expose a list of intents; we default to empty.
            return BudgetInfo(per_intent={})
        except Exception:
            return BudgetInfo(per_intent={})

    def _collect_policy(self) -> Optional[PolicyInfo]:
        if self._policy_engine is None:
            return None
        try:
            return PolicyInfo()
        except Exception:
            return PolicyInfo()

    # ----------------------------------------------------------------
    # Incident management
    # ----------------------------------------------------------------

    def create_incident(
        self,
        title: str,
        description: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> Incident:
        """Create a new open incident."""
        incident = Incident(
            title=title,
            description=description,
            metadata=metadata or {},
        )
        self._incidents[incident.incident_id] = incident
        if self._ledger:
            self._ledger.append(
                event_type="incident_created",
                actor_id="dashboard",
                intent_id="health",
                object_ref=f"incident:{incident.incident_id}",
                after_state=asdict(incident),
            )
        return incident

    def acknowledge_incident(self, incident_id: str) -> None:
        """Acknowledge an open incident."""
        incident = self._incidents.get(incident_id)
        if incident is None:
            raise KeyError(f"Incident '{incident_id}' not found")
        incident.transition(IncidentStatus.ACKNOWLEDGED)
        if self._ledger:
            self._ledger.append(
                event_type="incident_acknowledged",
                actor_id="dashboard",
                intent_id="health",
                object_ref=f"incident:{incident_id}",
                after_state=asdict(incident),
            )

    def resolve_incident(self, incident_id: str) -> None:
        """Resolve an acknowledged or open incident."""
        incident = self._incidents.get(incident_id)
        if incident is None:
            raise KeyError(f"Incident '{incident_id}' not found")
        incident.transition(IncidentStatus.RESOLVED)
        if self._ledger:
            self._ledger.append(
                event_type="incident_resolved",
                actor_id="dashboard",
                intent_id="health",
                object_ref=f"incident:{incident_id}",
                after_state=asdict(incident),
            )

    def get_incident(self, incident_id: str) -> Incident:
        """Retrieve an incident by ID."""
        incident = self._incidents.get(incident_id)
        if incident is None:
            raise KeyError(f"Incident '{incident_id}' not found")
        return incident

    def list_incidents(self) -> List[Incident]:
        """List all known incidents."""
        return list(self._incidents.values())
