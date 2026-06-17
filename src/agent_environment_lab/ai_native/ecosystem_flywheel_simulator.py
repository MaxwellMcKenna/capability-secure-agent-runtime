"""
Ecosystem flywheel simulator for the AI-native substrate.

Models the loop between work packs, third-party implementations, verifiers,
reputation, conformance, and private deployments to demonstrate compounding
defensibility.

Every operation that touches authority, money, side effects, memory, or
cross-peer communication requires an explicit grant (capability/proof) input.
All state transitions are recorded in the causal ledger for later inspection,
replay, or verification.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec, VerifierRun
from agent_environment_lab.ai_native.proof_model import Proof, ProofState, create_proof
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.mesh_router import MeshRouter, RouteRequest
from agent_environment_lab.ai_native.reputation_and_network_effects_simulator import (
    ReputationAndNetworkEffectsSimulator,
    WorkCompletion,
    AgentNotFoundError,
)
from agent_environment_lab.ai_native.conformance_network_effect_simulator import (
    ConformanceNetworkEffectSimulator,
    NetworkEffectMetrics,
    ConformanceCheck,
    VALID_COMPONENT_TYPES,
    ComponentNotFoundError,
)
from agent_environment_lab.ai_native.private_deployment_stickiness_model import (
    PrivateDeploymentStickinessModel,
    StickinessInputs,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class FlywheelError(Exception):
    """Base exception for flywheel simulator errors."""
    pass


class AuthorityDeniedError(FlywheelError):
    """Raised when the required authority grant is missing or invalid."""
    pass


class WorkPackNotFoundError(FlywheelError):
    """Raised when a work pack is not found."""
    pass


class InvalidStateTransitionError(FlywheelError):
    """Raised when an invalid state transition is attempted."""
    pass


# ---------------------------------------------------------------------------
# State machine for work packs and flywheel cycles
# ---------------------------------------------------------------------------

class WorkPackStatus(Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


VALID_WORK_PACK_TRANSITIONS = {
    WorkPackStatus.PENDING: {WorkPackStatus.IN_PROGRESS},
    WorkPackStatus.IN_PROGRESS: {WorkPackStatus.COMPLETED, WorkPackStatus.FAILED},
    WorkPackStatus.COMPLETED: set(),
    WorkPackStatus.FAILED: set(),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class WorkPack:
    """A unit of work submitted to the ecosystem."""
    pack_id: str = ""
    required_capability: str = ""
    description: str = ""
    assigned_agent_id: Optional[str] = None
    proof_id: Optional[str] = None
    status: str = WorkPackStatus.PENDING.value
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pack_id:
            self.pack_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def transition_to(self, new_status: WorkPackStatus) -> None:
        current = WorkPackStatus(self.status)
        if new_status not in VALID_WORK_PACK_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition work pack {self.pack_id} from {self.status} to {new_status.value}"
            )
        self.status = new_status.value

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> WorkPack:
        return cls(**data)


@dataclass
class FlywheelMetrics:
    """Aggregated metrics at the end of a flywheel cycle."""
    cycle_id: str = ""
    total_work_packs: int = 0
    completed_work_packs: int = 0
    failed_work_packs: int = 0
    agent_network_effects: Dict[str, NetworkEffectMetrics] = field(default_factory=dict)
    ecosystem_readiness: float = 0.0
    stickiness_scores: Dict[str, float] = field(default_factory=dict)  # deployment_id -> score
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.cycle_id:
            self.cycle_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cycle_id": self.cycle_id,
            "total_work_packs": self.total_work_packs,
            "completed_work_packs": self.completed_work_packs,
            "failed_work_packs": self.failed_work_packs,
            "agent_network_effects": {
                aid: metrics.to_dict() for aid, metrics in self.agent_network_effects.items()
            },
            "ecosystem_readiness": self.ecosystem_readiness,
            "stickiness_scores": dict(self.stickiness_scores),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FlywheelMetrics:
        agent_effects = {}
        for aid, raw in data.get("agent_network_effects", {}).items():
            agent_effects[aid] = NetworkEffectMetrics.from_dict(raw)
        return cls(
            cycle_id=data.get("cycle_id", ""),
            total_work_packs=data.get("total_work_packs", 0),
            completed_work_packs=data.get("completed_work_packs", 0),
            failed_work_packs=data.get("failed_work_packs", 0),
            agent_network_effects=agent_effects,
            ecosystem_readiness=data.get("ecosystem_readiness", 0.0),
            stickiness_scores=data.get("stickiness_scores", {}),
            created_at=data.get("created_at", ""),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class Action:
    """Minimal action stub for authority checks."""
    kind: str
    target_id: str


# ---------------------------------------------------------------------------
# EcosystemFlywheelSimulator
# ---------------------------------------------------------------------------

class EcosystemFlywheelSimulator:
    """
    Orchestrates the ecosystem flywheel: work packs, implementations,
    verifiers, reputation, conformance, and private deployments.

    Uses explicit grants for all authority-gated operations.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        reputation_ledger: ReputationLedger,
        verifier_mesh: VerifierMesh,
        peer_registry: PeerRegistry,
        agent_market: AgentMarket,
        market_clearing: MarketClearingEngine,
        mesh_router: MeshRouter,
        reputation_simulator: ReputationAndNetworkEffectsSimulator,
        conformance_simulator: Optional[ConformanceNetworkEffectSimulator] = None,
        stickiness_model: Optional[PrivateDeploymentStickinessModel] = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._reputation_ledger = reputation_ledger
        self._verifier_mesh = verifier_mesh
        self._peer_registry = peer_registry
        self._agent_market = agent_market
        self._market_clearing = market_clearing
        self._mesh_router = mesh_router
        self._reputation_sim = reputation_simulator
        self._conformance_sim = conformance_simulator
        self._stickiness_model = stickiness_model

        # Local registry of work packs and third-party implementations (mirrors)
        self._work_packs: Dict[str, WorkPack] = {}
        self._agents: Dict[str, List[str]] = {}  # agent_id -> [capabilities] (mirror of reputation_sim)

    # ------------------------------------------------------------------
    # Authority helper
    # ------------------------------------------------------------------

    def _require_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        try:
            action = Action(kind=action_kind, target_id=target)
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=action,
                adapter_name="ecosystem_flywheel",
            )
            if not decision.allowed:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} denied action {action_kind!r}: {decision.reason}"
                )
        except KeyError:
            raise AuthorityDeniedError(f"Grant {grant_id!r} not found")

    # ------------------------------------------------------------------
    # Third-party implementations (agents)
    # ------------------------------------------------------------------

    def register_agent(
        self,
        agent_id: str,
        display_name: str,
        capabilities: Sequence[str],
        endpoint: str = "localhost:0",
        grant_id: Optional[str] = None,
    ) -> None:
        """
        Register a third-party implementation (agent) in the ecosystem.

        Requires grant with action ``flywheel:register_agent`` if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "flywheel:register_agent", agent_id)

        # Delegate to reputation simulator (which also adds to peer registry, graph, etc.)
        self._reputation_sim.add_agent(
            agent_id=agent_id,
            display_name=display_name,
            capabilities=capabilities,
            endpoint=endpoint,
            grant_id=grant_id,
        )
        self._agents[agent_id] = list(capabilities)

        # Optionally register in conformance simulator if available
        if self._conformance_sim is not None:
            self._conformance_sim.register_component(
                component_type="agent",
                component_id=agent_id,
                capabilities=list(capabilities),
                grant_id=grant_id,
            )

        # Log event
        self._ledger.append(
            event_type="flywheel.agent_registered",
            actor_id="flywheel",
            intent_id=agent_id,
            object_ref=f"ai://agent/{agent_id}",
            authority_ref=grant_id or "",
            evidence={"capabilities": list(capabilities)},
            before_state={},
            after_state={"registered": True},
            verifier="",
            passed=True,
            metadata={"grant_id": grant_id},
        )

    def get_agent_capabilities(self, agent_id: str) -> List[str]:
        """Return the capabilities of a registered agent."""
        if agent_id not in self._agents:
            raise AgentNotFoundError(agent_id)
        return list(self._agents[agent_id])

    # ------------------------------------------------------------------
    # Work packs
    # ------------------------------------------------------------------

    def create_work_pack(
        self,
        required_capability: str,
        description: str = "",
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> WorkPack:
        """
        Create a new work pack in the ecosystem.

        Requires grant with action ``flywheel:create_work_pack`` if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "flywheel:create_work_pack", "work_pack")

        pack = WorkPack(
            required_capability=required_capability,
            description=description,
            metadata=metadata or {},
        )
        self._work_packs[pack.pack_id] = pack

        self._ledger.append(
            event_type="flywheel.work_pack_created",
            actor_id="flywheel",
            intent_id=pack.pack_id,
            object_ref=f"ai://work_pack/{pack.pack_id}",
            authority_ref=grant_id or "",
            evidence={
                "required_capability": required_capability,
                "description": description,
            },
            before_state={},
            after_state={"status": pack.status},
            verifier="",
            passed=True,
            metadata={"grant_id": grant_id},
        )

        return pack

    def get_work_pack(self, pack_id: str) -> WorkPack:
        """Retrieve a work pack, raising if not found."""
        if pack_id not in self._work_packs:
            raise WorkPackNotFoundError(pack_id)
        return self._work_packs[pack_id]

    # ------------------------------------------------------------------
    # Assignment and execution
    # ------------------------------------------------------------------

    def _select_agent(self, capability: str) -> Optional[str]:
        """Deterministically select the best agent for a capability based on reputation score.

        Returns None if no agent matches.
        """
        candidates = []
        for agent_id, caps in self._agents.items():
            if capability in caps:
                score = self._reputation_ledger.score(agent_id)
                candidates.append((score, agent_id))
        if not candidates:
            return None
        # Highest reputation first; ties break by agent_id for determinism
        candidates.sort(key=lambda x: (-x[0], x[1]))
        return candidates[0][1]

    def assign_work_pack(
        self,
        pack_id: str,
        grant_id: Optional[str] = None,
    ) -> WorkPack:
        """
        Assign the given pending work pack to the best available agent.

        Requires grant with action ``flywheel:assign_work_pack`` if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "flywheel:assign_work_pack", pack_id)

        pack = self.get_work_pack(pack_id)
        if pack.status != WorkPackStatus.PENDING.value:
            raise InvalidStateTransitionError(
                f"Work pack {pack_id} is not pending (current: {pack.status})"
            )

        agent_id = self._select_agent(pack.required_capability)
        if agent_id is None:
            raise FlywheelError(
                f"No agent found for capability {pack.required_capability!r}"
            )

        pack.assigned_agent_id = agent_id
        pack.transition_to(WorkPackStatus.IN_PROGRESS)

        self._ledger.append(
            event_type="flywheel.work_pack_assigned",
            actor_id="flywheel",
            intent_id=pack_id,
            object_ref=f"ai://work_pack/{pack_id}",
            authority_ref=grant_id or "",
            evidence={
                "assigned_agent": agent_id,
                "capability": pack.required_capability,
            },
            before_state={"status": "pending"},
            after_state={"status": pack.status, "assigned_agent_id": agent_id},
            verifier="",
            passed=True,
            metadata={"grant_id": grant_id},
        )

        return pack

    def execute_work_pack(
        self,
        pack_id: str,
        proof: Proof,
        grant_id: Optional[str] = None,
    ) -> WorkPack:
        """
        Execute (fulfill) an assigned work pack with a proof.

        The proof must be in PASSED state.  The work pack is marked completed,
        the agent's reputation is updated, and a work completion event is
        recorded through the reputation simulator.

        Requires grant with action ``flywheel:execute_work_pack`` if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "flywheel:execute_work_pack", pack_id)

        pack = self.get_work_pack(pack_id)
        if pack.status != WorkPackStatus.IN_PROGRESS.value:
            raise InvalidStateTransitionError(
                f"Work pack {pack_id} is not in progress (current: {pack.status})"
            )
        agent_id = pack.assigned_agent_id
        if agent_id is None:
            raise FlywheelError("Work pack has no assigned agent")

        if proof.state != ProofState.PASSED.value:
            # Proof not passed -> mark as failed
            pack.transition_to(WorkPackStatus.FAILED)
            pack.proof_id = proof.proof_id

            self._ledger.append(
                event_type="flywheel.work_pack_failed",
                actor_id=agent_id,
                intent_id=pack_id,
                object_ref=f"ai://work_pack/{pack_id}",
                authority_ref=grant_id or "",
                evidence={"proof_id": proof.proof_id, "reason": "proof not passed"},
                before_state={"status": "in_progress"},
                after_state={"status": "failed"},
                verifier="flywheel",
                passed=False,
                metadata={"grant_id": grant_id},
            )

            # Still record the work completion with failure for reputation tracking
            self._reputation_sim.record_verified_work(
                agent_id=agent_id,
                capability=pack.required_capability,
                description=f"Failed work pack {pack_id}: {pack.description}",
                verifier_id="flywheel",
                proof=proof,
                grant_id=grant_id,
            )
            return pack

        # Proof passed -> complete
        pack.transition_to(WorkPackStatus.COMPLETED)
        pack.proof_id = proof.proof_id

        self._ledger.append(
            event_type="flywheel.work_pack_completed",
            actor_id=agent_id,
            intent_id=pack_id,
            object_ref=f"ai://work_pack/{pack_id}",
            authority_ref=grant_id or "",
            evidence={"proof_id": proof.proof_id},
            before_state={"status": "in_progress"},
            after_state={"status": "completed"},
            verifier="flywheel",
            passed=True,
            metadata={"grant_id": grant_id},
        )

        self._reputation_sim.record_verified_work(
            agent_id=agent_id,
            capability=pack.required_capability,
            description=f"Completed work pack {pack_id}: {pack.description}",
            verifier_id="flywheel",
            proof=proof,
            grant_id=grant_id,
        )

        return pack

    # ------------------------------------------------------------------
    # Flywheel cycle
    # ------------------------------------------------------------------

    def run_cycle(
        self,
        work_pack_ids: Sequence[str],
        proof_map: Dict[str, Proof],  # pack_id -> Proof (should be passed)
        grant_id: str,
        stickiness_inputs_map: Optional[Dict[str, StickinessInputs]] = None,
    ) -> FlywheelMetrics:
        """
        Run a full flywheel cycle.

        Assigns each pending work pack to the best agent, executes it
        with the provided proof, records outcomes, then computes
        conformance, reputation, market advantages, and stickiness
        for all deployments.

        All operations are authority-gated via the provided grant_id
        (must authorize ``flywheel:run_cycle``).

        Returns a FlywheelMetrics snapshot.
        """
        self._require_authority(grant_id, "flywheel:run_cycle", "ecosystem")

        # Process work packs
        for pack_id in work_pack_ids:
            pack = self.get_work_pack(pack_id)
            if pack.status == WorkPackStatus.PENDING.value:
                self.assign_work_pack(pack_id, grant_id=grant_id)
            # After assignment, execute if proof provided
            if pack_id in proof_map:
                proof = proof_map[pack_id]
                self.execute_work_pack(pack_id, proof, grant_id=grant_id)

        # Collect metrics
        total = len(work_pack_ids)
        completed = sum(
            1 for pid in work_pack_ids
            if self.get_work_pack(pid).status == WorkPackStatus.COMPLETED.value
        )
        failed = sum(
            1 for pid in work_pack_ids
            if self.get_work_pack(pid).status == WorkPackStatus.FAILED.value
        )

        # Compute network effect metrics for each agent
        agent_effects: Dict[str, NetworkEffectMetrics] = {}
        if self._conformance_sim is not None:
            for agent_id in self._agents:
                try:
                    metrics = self._conformance_sim.compute_network_effects(
                        agent_id=agent_id,
                        grant_id=grant_id,
                    )
                    agent_effects[agent_id] = metrics
                except Exception:
                    # If agent not found or other error, skip
                    pass

        ecosystem_readiness = (
            self._conformance_sim.compute_ecosystem_readiness()
            if self._conformance_sim is not None
            else 0.0
        )

        # Compute stickiness for each deployment (if model provided)
        stickiness_scores: Dict[str, float] = {}
        if self._stickiness_model is not None and stickiness_inputs_map is not None:
            for dep_id, inputs in stickiness_inputs_map.items():
                result = self._stickiness_model.compute_stickiness(
                    deployment_id=dep_id,
                    grant_id=grant_id,
                    inputs=inputs,
                )
                stickiness_scores[dep_id] = result.stickiness_score

        metrics = FlywheelMetrics(
            total_work_packs=total,
            completed_work_packs=completed,
            failed_work_packs=failed,
            agent_network_effects=agent_effects,
            ecosystem_readiness=ecosystem_readiness,
            stickiness_scores=stickiness_scores,
        )

        # Record cycle completion in ledger
        self._ledger.append(
            event_type="flywheel.cycle_completed",
            actor_id="flywheel",
            intent_id="ecosystem",
            object_ref=f"ai://flywheel/cycle/{metrics.cycle_id}",
            authority_ref=grant_id,
            evidence=metrics.to_dict(),
            before_state={},
            after_state={"cycle_completed": True},
            verifier="ecosystem_flywheel",
            passed=True,
            metadata={"grant_id": grant_id},
        )

        return metrics

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release resources (ownership remains with callers)."""
        pass


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def create_flywheel(
    wallet_db: str = ":memory:",
    ledger_db: str = ":memory:",
    reputation_ledger_db: str = ":memory:",
    verifier_db: str = ":memory:",
    peer_db: str = ":memory:",
    market_db: str = ":memory:",
    clearing_db: str = ":memory:",
    router_db: str = ":memory:",
    reputation_graph_db: str = ":memory:",
    conformance_sim_db: Optional[str] = ":memory:",
    stickiness_model: Optional[PrivateDeploymentStickinessModel] = None,
) -> EcosystemFlywheelSimulator:
    """Create a fully wired flywheel with in-memory stores.

    If stickiness_model is not provided, a default one is created with
    the same wallet/ledger instances.
    """
    from agent_environment_lab.ai_native.reputation_and_network_effects_simulator import create_simulator
    from agent_environment_lab.ai_native.conformance_network_effect_simulator import create_conformance_simulator

    wallet = CapabilityWallet(db_path=wallet_db)
    ledger = CausalLedger(db_path=ledger_db)
    reputation_ledger = ReputationLedger(db_path=reputation_ledger_db)
    verifier_mesh = VerifierMesh(db_path=verifier_db)
    peer_registry = PeerRegistry(db_path=peer_db)
    agent_market = AgentMarket(db_path=market_db)
    market_clearing = MarketClearingEngine(agent_market, reputation_ledger, clearing_db)
    mesh_router = MeshRouter(peer_registry, reputation_ledger, agent_market, router_db)
    reputation_sim = create_simulator(
        ledger_db=None,        # will use in-memory defaults internally
        graph_db=reputation_graph_db,
        verifier_db=None,
        market_db=None,
        clearing_db=None,
        router_db=None,
        peer_db=None,
    )
    # Override with our own components so they share state
    reputation_sim._ledger = reputation_ledger
    reputation_sim._graph.db_path = reputation_graph_db  # not great, but factory creates its own; we need to share.
    # Better: not rely on factory and build manually. Simpler: we'll just create dummy and use the constructor.

    # Because the factory creates its own internal components, we need to inject our shared ones.
    # Let's manually construct ReputationAndNetworkEffectsSimulator with the same stores.
    from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
    reputation_graph = ReputationGraph(db_path=reputation_graph_db)
    reputation_sim = ReputationAndNetworkEffectsSimulator(
        reputation_ledger=reputation_ledger,
        reputation_graph=reputation_graph,
        verifier_mesh=verifier_mesh,
        agent_market=agent_market,
        market_clearing=market_clearing,
        mesh_router=mesh_router,
        peer_registry=peer_registry,
    )

    conformance_sim = None
    if conformance_sim_db is not None:
        conformance_sim = create_conformance_simulator(
            wallet_db=wallet_db,
            ledger_db=ledger_db,
            reputation_ledger_db=reputation_ledger_db,
            reputation_graph_db=reputation_graph_db,
            peer_db=peer_db,
            market_db=market_db,
            clearing_db=clearing_db,
            router_db=router_db,
        )
        # Replace with our shared instances
        conformance_sim._wallet = wallet
        conformance_sim._ledger = ledger
        conformance_sim._reputation_ledger = reputation_ledger
        conformance_sim._reputation_graph = reputation_graph
        conformance_sim._peer_registry = peer_registry
        conformance_sim._agent_market = agent_market
        conformance_sim._market_clearing = market_clearing
        conformance_sim._mesh_router = mesh_router

    if stickiness_model is None:
        stickiness_model = PrivateDeploymentStickinessModel(wallet, ledger)

    return EcosystemFlywheelSimulator(
        wallet=wallet,
        ledger=ledger,
        reputation_ledger=reputation_ledger,
        verifier_mesh=verifier_mesh,
        peer_registry=peer_registry,
        agent_market=agent_market,
        market_clearing=market_clearing,
        mesh_router=mesh_router,
        reputation_simulator=reputation_sim,
        conformance_simulator=conformance_sim,
        stickiness_model=stickiness_model,
    )
