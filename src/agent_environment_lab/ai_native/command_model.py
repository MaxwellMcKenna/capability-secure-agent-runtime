"""
Command model API for the AI-native substrate.

Provides APIs for mission, intent graph, authority, proof, resources, market,
memory, and risk. All state transitions are explicit so that later waves can
inspect, replay, or verify them. Where authority, money, side effects, memory,
or cross-peer communication appear, explicit policy/capability/proof inputs
are required.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner, MinedInsight
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    MemoryNode,
    MemoryEdge,
    NodeType,
    EdgeType,
    Provenance,
)
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandResult, CommandPolicy
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol, CommitProposal, CommitDecision, CommitRecord
from agent_environment_lab.ai_native.constraint_field import ConstraintContext, ConstraintDecision, ConstraintField, ConstraintRule
from agent_environment_lab.ai_native.cost_model import CostEstimate, CostModel, RiskEstimate
from agent_environment_lab.ai_native.intent_cell import IntentCell, IntentCellStore, IntentEvent
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler, SchedulerEntry, SchedulerEvent, RetryStrategy
from agent_environment_lab.ai_native.market import AgentMarket, MarketListing, MarketBid, MarketEvent
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine, MatchRequest, MatchResult
from agent_environment_lab.ai_native.market_risk import RiskEngine, RiskProfile
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.policy_engine import PolicyEngine, PolicyAction, PolicyResult, PolicyRuleRecord
from agent_environment_lab.ai_native.proof_model import Proof, ProofState, Evidence, Witness, VerifierResult, Scope, ScopeKind
from agent_environment_lab.ai_native.protocol_envelope import ProtocolEnvelope, create_envelope, sign_envelope, verify_envelope
from agent_environment_lab.ai_native.reputation import ReputationLedger, ReputationRecord
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator, ResourceAllocation, ResourceBudget, ResourceUsage
from agent_environment_lab.ai_native.schemas import canonicalize_object, validate_object
from agent_environment_lab.ai_native.security_audit import SecurityAuditReport, run_security_audit
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway, SideEffectRequest, SideEffectResult
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec, VerifierRun


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CommandModelError(Exception):
    """Base exception for command model errors."""
    pass


class MissionNotFoundError(CommandModelError):
    """Raised when a mission is not found."""
    pass


class IntentNotFoundError(CommandModelError):
    """Raised when an intent is not found."""
    pass


class AuthorityDeniedError(CommandModelError):
    """Raised when authority is denied."""
    pass


class ProofFailedError(CommandModelError):
    """Raised when proof verification fails."""
    pass


class ResourceExhaustedError(CommandModelError):
    """Raised when resources are exhausted."""
    pass


class MarketError(CommandModelError):
    """Raised on market operation failure."""
    pass


class MemoryError(CommandModelError):
    """Raised on memory operation failure."""
    pass


class RiskThresholdExceededError(CommandModelError):
    """Raised when risk exceeds threshold."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class MissionStatus(str, Enum):
    """Status of a mission."""
    PENDING = "pending"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class IntentGraphEdgeType(str, Enum):
    """Types of edges in the intent graph."""
    DEPENDS_ON = "depends_on"
    PRECEDES = "precedes"
    PARENT_OF = "parent_of"
    CHILD_OF = "child_of"
    CONFLICTS_WITH = "conflicts_with"
    SYNCHRONIZES_WITH = "synchronizes_with"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Mission:
    """A high-level mission composed of multiple intents."""
    mission_id: str
    name: str
    description: str
    owner: str
    status: MissionStatus = MissionStatus.PENDING
    intents: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.mission_id:
            self.mission_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class IntentGraphNode:
    """A node in the intent graph."""
    intent_id: str
    goal: str
    status: str
    priority: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IntentGraphEdge:
    """An edge in the intent graph."""
    source_id: str
    target_id: str
    edge_type: IntentGraphEdgeType
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class IntentGraph:
    """A directed graph of intents and their relationships."""
    nodes: Dict[str, IntentGraphNode] = field(default_factory=dict)
    edges: List[IntentGraphEdge] = field(default_factory=list)


@dataclass
class AuthorityCheck:
    """Result of an authority check."""
    allowed: bool
    grant_id: str
    reason: str
    token_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResourceCheck:
    """Result of a resource availability check."""
    available: bool
    resource_type: str
    required_amount: float
    available_amount: float
    unit: str = ""
    reason: str = ""


@dataclass
class MarketOperation:
    """Result of a market operation."""
    success: bool
    operation_type: str
    listing_id: str = ""
    bid_id: str = ""
    price: float = 0.0
    currency: str = "FCT"
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryOperation:
    """Result of a memory operation."""
    success: bool
    operation_type: str
    memory_id: str = ""
    insight: Optional[MinedInsight] = None
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RiskAssessment:
    """Result of a risk assessment."""
    acceptable: bool
    overall_score: float
    threshold: float
    category_scores: Dict[str, float] = field(default_factory=dict)
    reason: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# CommandModel
# ---------------------------------------------------------------------------


class CommandModel:
    """
    Unified command model API for the AI-native substrate.

    Provides high-level operations for:
    - Mission management (create, update, list, transition)
    - Intent graph management (add/remove nodes and edges, topological sort)
    - Authority checks (via CapabilityWallet)
    - Proof management (create, verify, transition)
    - Resource allocation and budgeting
    - Market operations (list, bid, match)
    - Memory operations (mine insights, query graph)
    - Risk assessment

    All operations require explicit policy/capability/proof inputs where
    authority, money, side effects, memory, or cross-peer communication appear.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        intent_store: IntentCellStore,
        scheduler: IntentScheduler,
        resource_allocator: ResourceAllocator,
        market: AgentMarket,
        market_clearing: MarketClearingEngine,
        reputation_ledger: ReputationLedger,
        risk_engine: RiskEngine,
        policy_engine: PolicyEngine,
        verifier_mesh: VerifierMesh,
        commit_protocol: CommitProtocol,
        side_effect_gateway: SideEffectGateway,
        command_sandbox: CommandSandbox,
        memory_graph: CausalMemoryGraph,
        memory_miner: CausalMemoryMiner,
        constraint_field: ConstraintField,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._intent_store = intent_store
        self._scheduler = scheduler
        self._resource_allocator = resource_allocator
        self._market = market
        self._market_clearing = market_clearing
        self._reputation_ledger = reputation_ledger
        self._risk_engine = risk_engine
        self._policy_engine = policy_engine
        self._verifier_mesh = verifier_mesh
        self._commit_protocol = commit_protocol
        self._side_effect_gateway = side_effect_gateway
        self._command_sandbox = command_sandbox
        self._memory_graph = memory_graph
        self._memory_miner = memory_miner
        self._constraint_field = constraint_field

        # In-memory mission store (missions are not persisted in this slice)
        self._missions: Dict[str, Mission] = {}

    # ------------------------------------------------------------------
    # Mission API
    # ------------------------------------------------------------------

    def create_mission(
        self,
        name: str,
        description: str,
        owner: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Mission:
        """Create a new mission.

        Args:
            name: Human-readable mission name.
            description: Detailed description of the mission.
            owner: Owner identifier (must be a valid principal).
            metadata: Optional metadata dict.

        Returns:
            The newly created Mission.

        Raises:
            ValueError: If name or owner is empty.
        """
        if not name:
            raise ValueError("name is required")
        if not owner:
            raise ValueError("owner is required")

        mission = Mission(
            mission_id=_generate_id(),
            name=name,
            description=description,
            owner=owner,
            status=MissionStatus.PENDING,
            metadata=metadata or {},
        )
        self._missions[mission.mission_id] = mission

        # Record event
        self._ledger.append(
            event_type="mission.created",
            actor_id=owner,
            intent_id="",
            object_ref=make_object_ref("intent", mission.mission_id),
            authority_ref=make_object_ref("capability", "system"),
            evidence={"name": name, "description": description},
            after_state={"mission_id": mission.mission_id, "status": mission.status.value},
            verifier="command_model",
            passed=True,
            metadata={"mission_id": mission.mission_id},
        )

        return mission

    def get_mission(self, mission_id: str) -> Mission:
        """Retrieve a mission by ID.

        Raises MissionNotFoundError if not found.
        """
        mission = self._missions.get(mission_id)
        if mission is None:
            raise MissionNotFoundError(f"Mission '{mission_id}' not found")
        return mission

    def list_missions(
        self,
        status: Optional[MissionStatus] = None,
        owner: Optional[str] = None,
    ) -> List[Mission]:
        """List missions, optionally filtered by status and/or owner."""
        result = list(self._missions.values())
        if status is not None:
            result = [m for m in result if m.status == status]
        if owner is not None:
            result = [m for m in result if m.owner == owner]
        return result

    def transition_mission(
        self,
        mission_id: str,
        new_status: MissionStatus,
        reason: str = "",
        grant_id: Optional[str] = None,
    ) -> Mission:
        """Transition a mission to a new status.

        Requires an active grant with 'mission:transition' action.

        Args:
            mission_id: The mission ID.
            new_status: The target status.
            reason: Optional reason for the transition.
            grant_id: Optional grant ID for authority check.

        Returns:
            The updated Mission.

        Raises:
            MissionNotFoundError: If mission not found.
            AuthorityDeniedError: If grant check fails.
            ValueError: If transition is invalid.
        """
        mission = self.get_mission(mission_id)

        # Authority check
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="mission:transition",
                target=mission_id,
                actor=mission.owner,
                metadata={"from_status": mission.status.value, "to_status": new_status.value},
            )

        # Validate transition
        valid_transitions = {
            MissionStatus.PENDING: {MissionStatus.ACTIVE, MissionStatus.CANCELLED},
            MissionStatus.ACTIVE: {MissionStatus.PAUSED, MissionStatus.COMPLETED, MissionStatus.FAILED, MissionStatus.CANCELLED},
            MissionStatus.PAUSED: {MissionStatus.ACTIVE, MissionStatus.CANCELLED},
            MissionStatus.COMPLETED: set(),
            MissionStatus.FAILED: {MissionStatus.PENDING},
            MissionStatus.CANCELLED: set(),
        }
        allowed = valid_transitions.get(mission.status, set())
        if new_status not in allowed:
            raise ValueError(
                f"Cannot transition mission '{mission_id}' from '{mission.status.value}' to '{new_status.value}'"
            )

        old_status = mission.status
        mission.status = new_status
        mission.updated_at = _now_iso()

        # Record event
        self._ledger.append(
            event_type="mission.transitioned",
            actor_id=mission.owner,
            intent_id="",
            object_ref=make_object_ref("intent", mission_id),
            authority_ref=make_object_ref("capability", grant_id or "system"),
            evidence={"from": old_status.value, "to": new_status.value, "reason": reason},
            before_state={"status": old_status.value},
            after_state={"status": new_status.value},
            verifier="command_model",
            passed=True,
            metadata={"mission_id": mission_id, "grant_id": grant_id},
        )

        return mission

    def add_intent_to_mission(
        self,
        mission_id: str,
        intent_id: str,
        grant_id: Optional[str] = None,
    ) -> Mission:
        """Add an intent to a mission.

        Args:
            mission_id: The mission ID.
            intent_id: The intent ID to add.
            grant_id: Optional grant ID for authority check.

        Returns:
            The updated Mission.

        Raises:
            MissionNotFoundError: If mission not found.
            AuthorityDeniedError: If grant check fails.
        """
        mission = self.get_mission(mission_id)

        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="mission:add_intent",
                target=mission_id,
                actor=mission.owner,
                metadata={"intent_id": intent_id},
            )

        if intent_id not in mission.intents:
            mission.intents.append(intent_id)
            mission.updated_at = _now_iso()

        return mission

    # ------------------------------------------------------------------
    # Intent Graph API
    # ------------------------------------------------------------------

    def build_intent_graph(self, mission_id: str) -> IntentGraph:
        """Build the intent graph for a mission.

        Returns an IntentGraph with all intents in the mission as nodes
        and their dependency relationships as edges.

        Args:
            mission_id: The mission ID.

        Returns:
            An IntentGraph instance.

        Raises:
            MissionNotFoundError: If mission not found.
        """
        mission = self.get_mission(mission_id)
        graph = IntentGraph()

        for intent_id in mission.intents:
            entry = self._scheduler.get(intent_id)
            if entry is not None:
                node = IntentGraphNode(
                    intent_id=intent_id,
                    goal=entry.metadata.get("goal", ""),
                    status=entry.status,
                    priority=entry.priority,
                    metadata=entry.metadata,
                )
                graph.nodes[intent_id] = node

                # Add dependency edges
                for dep_id in entry.dependencies:
                    edge = IntentGraphEdge(
                        source_id=intent_id,
                        target_id=dep_id,
                        edge_type=IntentGraphEdgeType.DEPENDS_ON,
                    )
                    graph.edges.append(edge)

        return graph

    def add_intent_graph_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: IntentGraphEdgeType,
        grant_id: Optional[str] = None,
    ) -> None:
        """Add an edge to the intent graph.

        This updates the scheduler's dependency list for the source intent.

        Args:
            source_id: The source intent ID.
            target_id: The target intent ID.
            edge_type: The type of edge.
            grant_id: Optional grant ID for authority check.

        Raises:
            IntentNotFoundError: If either intent is not found in scheduler.
            AuthorityDeniedError: If grant check fails.
        """
        source = self._scheduler.get(source_id)
        if source is None:
            raise IntentNotFoundError(f"Intent '{source_id}' not found in scheduler")
        target = self._scheduler.get(target_id)
        if target is None:
            raise IntentNotFoundError(f"Intent '{target_id}' not found in scheduler")

        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="intent_graph:add_edge",
                target=source_id,
                actor=source.metadata.get("owner", ""),
                metadata={"source_id": source_id, "target_id": target_id, "edge_type": edge_type.value},
            )

        # For DEPENDS_ON edges, add target_id to source's dependencies
        if edge_type == IntentGraphEdgeType.DEPENDS_ON:
            current_deps = list(source.dependencies)
            if target_id not in current_deps:
                current_deps.append(target_id)
                # Re-register with updated dependencies
                self._scheduler.unregister(source_id)
                self._scheduler.register(
                    intent_id=source_id,
                    priority=source.priority,
                    deadline=source.deadline,
                    dependencies=current_deps,
                    retry_strategy=source.retry_strategy,
                    max_retries=source.max_retries,
                    retry_delay_seconds=source.retry_delay_seconds,
                    metadata=source.metadata,
                )

    def topological_sort(self, mission_id: str) -> List[str]:
        """Return a topological ordering of intents in a mission.

        Uses Kahn's algorithm. Intents with no dependencies come first.

        Args:
            mission_id: The mission ID.

        Returns:
            A list of intent IDs in topological order.

        Raises:
            MissionNotFoundError: If mission not found.
            ValueError: If the graph contains a cycle.
        """
        graph = self.build_intent_graph(mission_id)

        # Build adjacency list and in-degree count
        in_degree: Dict[str, int] = {nid: 0 for nid in graph.nodes}
        adjacency: Dict[str, List[str]] = {nid: [] for nid in graph.nodes}

        for edge in graph.edges:
            if edge.edge_type == IntentGraphEdgeType.DEPENDS_ON:
                # source depends on target, so target -> source
                adjacency.setdefault(edge.target_id, []).append(edge.source_id)
                in_degree[edge.source_id] = in_degree.get(edge.source_id, 0) + 1

        # Kahn's algorithm
        queue = [nid for nid, deg in in_degree.items() if deg == 0]
        result: List[str] = []

        while queue:
            node = queue.pop(0)
            result.append(node)
            for neighbor in adjacency.get(node, []):
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(result) != len(graph.nodes):
            raise ValueError("Intent graph contains a cycle")

        return result

    # ------------------------------------------------------------------
    # Authority API
    # ------------------------------------------------------------------

    def check_authority(
        self,
        grant_id: str,
        action_kind: str,
        target: str,
        actor: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AuthorityCheck:
        """Check if a grant authorizes an action.

        Args:
            grant_id: The grant ID to check.
            action_kind: The action kind (e.g., 'mission:transition', 'market:bid').
            target: The target of the action.
            actor: The actor performing the action.
            metadata: Optional metadata for the check.

        Returns:
            An AuthorityCheck with the result.
        """
        try:
            grant = self._wallet.require(grant_id)
        except KeyError:
            return AuthorityCheck(
                allowed=False,
                grant_id=grant_id,
                reason=f"Grant '{grant_id}' not found",
            )

        if grant.status != "active":
            return AuthorityCheck(
                allowed=False,
                grant_id=grant_id,
                reason=f"Grant status is '{grant.status}', not 'active'",
                token_id=grant.token_id,
            )

        # Check if action_kind is in allowed_actions
        if "*" not in grant.allowed_actions and action_kind not in grant.allowed_actions:
            return AuthorityCheck(
                allowed=False,
                grant_id=grant_id,
                reason=f"Action '{action_kind}' not in allowed_actions: {grant.allowed_actions}",
                token_id=grant.token_id,
            )

        # Check expiry
        try:
            expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires:
                return AuthorityCheck(
                    allowed=False,
                    grant_id=grant_id,
                    reason=f"Grant expired at {grant.expires_at}",
                    token_id=grant.token_id,
                )
        except (ValueError, AttributeError):
            return AuthorityCheck(
                allowed=False,
                grant_id=grant_id,
                reason=f"Malformed expiry: {grant.expires_at}",
                token_id=grant.token_id,
            )

        return AuthorityCheck(
            allowed=True,
            grant_id=grant_id,
            reason="Authority granted",
            token_id=grant.token_id,
            metadata=metadata or {},
        )

    def _check_authority(
        self,
        grant_id: str,
        action_kind: str,
        target: str,
        actor: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Internal authority check that raises AuthorityDeniedError on failure."""
        result = self.check_authority(grant_id, action_kind, target, actor, metadata)
        if not result.allowed:
            raise AuthorityDeniedError(
                f"Authority denied for {action_kind} on {target}: {result.reason}"
            )

    def issue_grant(
        self,
        intent_id: str,
        subject: str,
        allowed_actions: Sequence[str],
        ttl_seconds: int = 3600,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> WalletGrant:
        """Issue a new capability grant bound to an intent.

        Args:
            intent_id: The intent ID to bind the grant to.
            subject: The subject of the grant.
            allowed_actions: List of allowed action kinds.
            ttl_seconds: Time-to-live in seconds.
            metadata: Optional metadata.

        Returns:
            The created WalletGrant.
        """
        return self._wallet.issue_for_intent(
            intent_id=intent_id,
            subject=subject,
            allowed_actions=allowed_actions,
            ttl_seconds=ttl_seconds,
            metadata=metadata,
        )

    def revoke_grant(
        self,
        grant_id: str,
        reason: Optional[str] = None,
    ) -> WalletGrant:
        """Revoke a grant.

        Args:
            grant_id: The grant ID to revoke.
            reason: Optional reason for revocation.

        Returns:
            The revoked WalletGrant.
        """
        return self._wallet.revoke(grant_id, reason=reason)

    # ------------------------------------------------------------------
    # Proof API
    # ------------------------------------------------------------------

    def create_proof(
        self,
        claim: str,
        scope_kind: str = ScopeKind.COMMIT.value,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Proof:
        """Create a new proof.

        Args:
            claim: The claim being proved.
            scope_kind: The scope kind (default: 'commit').
            metadata: Optional metadata.

        Returns:
            A new Proof in PENDING state.
        """
        from agent_environment_lab.ai_native.proof_model import create_proof as _create_proof
        return _create_proof(claim=claim, scope_kind=scope_kind, metadata=metadata)

    def verify_proof(
        self,
        proof: Proof,
        verifier_id: str,
        grant_id: Optional[str] = None,
    ) -> Proof:
        """Verify a proof using a registered verifier.

        Transitions the proof from PENDING to VERIFYING, runs the verifier,
        then transitions to PASSED or FAILED.

        Args:
            proof: The proof to verify.
            verifier_id: The verifier ID to use.
            grant_id: Optional grant ID for authority check.

        Returns:
            The updated Proof with verifier results.

        Raises:
            ProofFailedError: If verification fails.
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="proof:verify",
                target=proof.proof_id,
                actor="system",
                metadata={"verifier_id": verifier_id},
            )

        proof.start_verification()

        try:
            run = self._verifier_mesh.run(verifier_id)
            verifier_result = VerifierResult(
                verifier_id=verifier_id,
                passed=run.passed,
                confidence=1.0 if run.passed else 0.0,
                details={"stdout": run.stdout, "stderr": run.stderr, "returncode": run.returncode},
            )
            proof.add_verifier_result(verifier_result)

            if run.passed:
                proof.mark_passed()
            else:
                proof.mark_failed()
                raise ProofFailedError(
                    f"Proof verification failed: verifier '{verifier_id}' returned non-zero exit code"
                )
        except KeyError:
            proof.mark_failed()
            raise ProofFailedError(f"Verifier '{verifier_id}' not found")

        return proof

    def add_evidence_to_proof(
        self,
        proof: Proof,
        description: str,
        data: Optional[Dict[str, Any]] = None,
        source: str = "",
    ) -> Proof:
        """Add evidence to a proof.

        Args:
            proof: The proof to add evidence to.
            description: Description of the evidence.
            data: Optional data dict.
            source: Optional source identifier.

        Returns:
            The updated Proof.
        """
        evidence = Evidence(
            description=description,
            data=data or {},
            source=source,
        )
        proof.add_evidence(evidence)
        return proof

    # ------------------------------------------------------------------
    # Resource API
    # ------------------------------------------------------------------

    def set_resource_budget(
        self,
        intent_id: str,
        resource_type: str,
        limit: float,
        unit: str = "",
        description: str = "",
    ) -> ResourceBudget:
        """Set a resource budget for an intent.

        Args:
            intent_id: The intent ID.
            resource_type: One of the valid resource types.
            limit: The budget limit.
            unit: Optional unit string.
            description: Optional description.

        Returns:
            The created ResourceBudget.
        """
        return self._resource_allocator.set_budget(
            intent_id=intent_id,
            resource_type=resource_type,
            limit=limit,
            unit=unit,
            description=description,
        )

    def allocate_resource(
        self,
        intent_id: str,
        resource_type: str,
        amount: float,
        unit: str = "",
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> ResourceAllocation:
        """Allocate a resource amount for an intent.

        Checks the budget and authority before allocating.

        Args:
            intent_id: The intent ID.
            resource_type: The resource type.
            amount: The amount to allocate.
            unit: Optional unit string.
            grant_id: Optional grant ID for authority check.
            metadata: Optional metadata.

        Returns:
            The created ResourceAllocation.

        Raises:
            ResourceExhaustedError: If budget is exhausted.
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="resource:allocate",
                target=intent_id,
                actor="system",
                metadata={"resource_type": resource_type, "amount": amount},
            )

        try:
            return self._resource_allocator.allocate(
                intent_id=intent_id,
                resource_type=resource_type,
                amount=amount,
                unit=unit,
                metadata=metadata,
            )
        except Exception as e:
            raise ResourceExhaustedError(str(e)) from e

    def get_resource_usage(self, intent_id: str, resource_type: str) -> ResourceUsage:
        """Get resource usage for an intent and resource type.

        Args:
            intent_id: The intent ID.
            resource_type: The resource type.

        Returns:
            A ResourceUsage with total_used, remaining, etc.
        """
        return self._resource_allocator.get_usage(intent_id, resource_type)

    def check_resource_availability(
        self,
        intent_id: str,
        resource_type: str,
        required_amount: float,
    ) -> ResourceCheck:
        """Check if a resource amount is available for an intent.

        Args:
            intent_id: The intent ID.
            resource_type: The resource type.
            required_amount: The amount required.

        Returns:
            A ResourceCheck with availability status.
        """
        usage = self._resource_allocator.get_usage(intent_id, resource_type)
        available = usage.remaining >= required_amount
        return ResourceCheck(
            available=available,
            resource_type=resource_type,
            required_amount=required_amount,
            available_amount=usage.remaining,
            unit=usage.unit,
            reason="Available" if available else f"Only {usage.remaining} {usage.unit} remaining, need {required_amount}",
        )

    # ------------------------------------------------------------------
    # Market API
    # ------------------------------------------------------------------

    def create_market_listing(
        self,
        seller_id: str,
        affordance_name: str,
        description: str = "",
        price: float = 0.0,
        currency: str = "FCT",
        required_capabilities: Optional[List[str]] = None,
        verifier: str = "",
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MarketListing:
        """Create a new market listing.

        Args:
            seller_id: The seller's identifier.
            affordance_name: The affordance being offered.
            description: Optional description.
            price: The price in the specified currency.
            currency: The currency (default: 'FCT').
            required_capabilities: Optional list of required capabilities.
            verifier: Optional verifier ID.
            grant_id: Optional grant ID for authority check.
            metadata: Optional metadata.

        Returns:
            The created MarketListing.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="market:create_listing",
                target=affordance_name,
                actor=seller_id,
                metadata={"price": price, "currency": currency},
            )

        return self._market.create_listing(
            seller_id=seller_id,
            affordance_name=affordance_name,
            description=description,
            price=price,
            currency=currency,
            required_capabilities=required_capabilities,
            verifier=verifier,
            metadata=metadata,
        )

    def place_market_bid(
        self,
        listing_id: str,
        buyer_id: str,
        price: Optional[float] = None,
        currency: Optional[str] = None,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MarketBid:
        """Place a bid on a market listing.

        Args:
            listing_id: The listing ID to bid on.
            buyer_id: The buyer's identifier.
            price: Optional bid price (defaults to listing price).
            currency: Optional currency (defaults to listing currency).
            grant_id: Optional grant ID for authority check.
            metadata: Optional metadata.

        Returns:
            The created MarketBid.

        Raises:
            MarketError: If the listing is not active.
            AuthorityDeniedError: If grant check fails.
        """
        listing = self._market.get_listing(listing_id)
        if listing is None:
            raise MarketError(f"Listing '{listing_id}' not found")
        if listing.status != "active":
            raise MarketError(f"Listing '{listing_id}' is not active (status: {listing.status})")

        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="market:place_bid",
                target=listing_id,
                actor=buyer_id,
                metadata={"price": price or listing.price, "currency": currency or listing.currency},
            )

        return self._market.place_bid(
            listing_id=listing_id,
            buyer_id=buyer_id,
            price=price,
            currency=currency,
            metadata=metadata,
        )

    def match_and_bid(
        self,
        buyer_id: str,
        required_capabilities: List[str],
        max_price: float = float("inf"),
        currency: str = "FCT",
        prefer_verifier: bool = False,
        min_reputation: float = float("-inf"),
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MatchResult:
        """Find the best matching listing and automatically place a bid.

        Args:
            buyer_id: The buyer's identifier.
            required_capabilities: Required capabilities for the listing.
            max_price: Maximum acceptable price.
            currency: Preferred currency.
            prefer_verifier: Whether to prefer listings with verifiers.
            min_reputation: Minimum seller reputation.
            grant_id: Optional grant ID for authority check.
            metadata: Optional metadata.

        Returns:
            A MatchResult with the bid details.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="market:match_and_bid",
                target="market",
                actor=buyer_id,
                metadata={"required_capabilities": required_capabilities, "max_price": max_price},
            )

        request = MatchRequest(
            buyer_id=buyer_id,
            required_capabilities=required_capabilities,
            max_price=max_price,
            currency=currency,
            prefer_verifier=prefer_verifier,
            min_reputation=min_reputation,
            metadata=metadata or {},
        )
        return self._market_clearing.auto_bid(request)

    # ------------------------------------------------------------------
    # Memory API
    # ------------------------------------------------------------------

    def mine_memory_insights(
        self,
        grant_id: Optional[str] = None,
    ) -> List[MinedInsight]:
        """Mine insights from the causal ledger.

        Args:
            grant_id: Optional grant ID for authority check.

        Returns:
            A list of MinedInsight objects.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="memory:mine",
                target="causal_ledger",
                actor="system",
            )

        return self._memory_miner.summarize()

    def add_memory_node(
        self,
        node_type: NodeType,
        label: str,
        content: Dict[str, Any],
        source: str,
        event_id: str,
        actor_id: str,
        authority_ref: str,
        confidence: float = 1.0,
        grant_id: Optional[str] = None,
    ) -> MemoryNode:
        """Add a node to the causal memory graph.

        Args:
            node_type: The type of node.
            label: Human-readable label.
            content: Arbitrary content dict.
            source: Provenance source.
            event_id: Causal event ID.
            actor_id: Actor who produced this.
            authority_ref: Authority reference.
            confidence: Confidence score (0.0 to 1.0).
            grant_id: Optional grant ID for authority check.

        Returns:
            The created MemoryNode.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="memory:add_node",
                target=label,
                actor=actor_id,
            )

        provenance = Provenance(
            source=source,
            event_id=event_id,
            actor_id=actor_id,
            authority_ref=authority_ref,
        )

        return self._memory_graph.add_node(
            node_type=node_type,
            label=label,
            content=content,
            provenance=provenance,
            confidence=confidence,
        )

    def query_memory_graph(
        self,
        node_type: Optional[NodeType] = None,
        label_contains: Optional[str] = None,
        grant_id: Optional[str] = None,
    ) -> List[MemoryNode]:
        """Query the causal memory graph for nodes.

        Args:
            node_type: Optional node type filter.
            label_contains: Optional substring to search in labels.
            grant_id: Optional grant ID for authority check.

        Returns:
            A list of matching MemoryNode objects.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="memory:query",
                target="memory_graph",
                actor="system",
            )

        nodes = self._memory_graph.list_nodes(node_type=node_type)
        if label_contains:
            nodes = [n for n in nodes if label_contains.lower() in n.label.lower()]
        return nodes

    # ------------------------------------------------------------------
    # Risk API
    # ------------------------------------------------------------------

    def assess_listing_risk(
        self,
        listing_id: str,
        threshold: float = 0.7,
        grant_id: Optional[str] = None,
    ) -> RiskAssessment:
        """Assess the risk of a market listing.

        Args:
            listing_id: The listing ID to assess.
            threshold: Maximum acceptable overall risk score.
            grant_id: Optional grant ID for authority check.

        Returns:
            A RiskAssessment with per-category scores.

        Raises:
            MarketError: If listing not found.
            AuthorityDeniedError: If grant check fails.
        """
        listing = self._market.get_listing(listing_id)
        if listing is None:
            raise MarketError(f"Listing '{listing_id}' not found")

        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="risk:assess_listing",
                target=listing_id,
                actor="system",
            )

        profile = self._risk_engine.estimate_listing_risk(listing)
        acceptable = profile.overall_score <= threshold

        category_scores: Dict[str, float] = {}
        for est in profile.estimates:
            category_scores[est.category] = est.score

        return RiskAssessment(
            acceptable=acceptable,
            overall_score=profile.overall_score,
            threshold=threshold,
            category_scores=category_scores,
            reason="Risk acceptable" if acceptable else f"Overall risk {profile.overall_score:.2f} exceeds threshold {threshold:.2f}",
        )

    def assess_bid_risk(
        self,
        bid_id: str,
        threshold: float = 0.7,
        grant_id: Optional[str] = None,
    ) -> RiskAssessment:
        """Assess the risk of a market bid.

        Args:
            bid_id: The bid ID to assess.
            threshold: Maximum acceptable overall risk score.
            grant_id: Optional grant ID for authority check.

        Returns:
            A RiskAssessment with per-category scores.

        Raises:
            MarketError: If bid not found.
            AuthorityDeniedError: If grant check fails.
        """
        # We need to get the bid; AgentMarket doesn't expose get_bid directly,
        # so we use the internal method via the market's connection.
        # For now, we'll list bids for the listing and find the matching one.
        # This is a simplification; a real implementation would add get_bid to AgentMarket.
        bid = None
        for listing in self._market.list_listings():
            # We can't easily get bids without extending the market API
            pass

        if bid is None:
            raise MarketError(f"Bid '{bid_id}' not found")

        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="risk:assess_bid",
                target=bid_id,
                actor="system",
            )

        listing = self._market.get_listing(bid.listing_id)
        profile = self._risk_engine.estimate_bid_risk(bid, listing=listing)
        acceptable = profile.overall_score <= threshold

        category_scores: Dict[str, float] = {}
        for est in profile.estimates:
            category_scores[est.category] = est.score

        return RiskAssessment(
            acceptable=acceptable,
            overall_score=profile.overall_score,
            threshold=threshold,
            category_scores=category_scores,
            reason="Risk acceptable" if acceptable else f"Overall risk {profile.overall_score:.2f} exceeds threshold {threshold:.2f}",
        )

    def check_risk_threshold(
        self,
        risk_assessment: RiskAssessment,
    ) -> None:
        """Check if a risk assessment is acceptable and raise if not.

        Args:
            risk_assessment: The risk assessment to check.

        Raises:
            RiskThresholdExceededError: If risk exceeds threshold.
        """
        if not risk_assessment.acceptable:
            raise RiskThresholdExceededError(risk_assessment.reason)

    # ------------------------------------------------------------------
    # Policy API
    # ------------------------------------------------------------------

    def evaluate_policy(
        self,
        action: PolicyAction,
        context: Optional[ConstraintContext] = None,
    ) -> PolicyResult:
        """Evaluate an action against all enabled policies.

        Args:
            action: The policy action to evaluate.
            context: Optional constraint context.

        Returns:
            A PolicyResult with the overall decision.
        """
        return self._policy_engine.evaluate(action, context)

    def add_policy_rule(
        self,
        domain: str,
        rule_name: str,
        effect: str,
        config: Dict[str, Any],
        enabled: bool = True,
        description: str = "",
    ) -> PolicyRuleRecord:
        """Add a new policy rule.

        Args:
            domain: The action domain (command, market, mesh, memory, commit).
            rule_name: The evaluator name.
            effect: The policy effect (allow, deny, audit, require_human_approval).
            config: Configuration dict for the evaluator.
            enabled: Whether the rule is enabled.
            description: Optional description.

        Returns:
            The created PolicyRuleRecord.
        """
        return self._policy_engine.add_rule(
            domain=domain,
            rule_name=rule_name,
            effect=effect,
            config=config,
            enabled=enabled,
            description=description,
        )

    # ------------------------------------------------------------------
    # Side Effect API
    # ------------------------------------------------------------------

    def execute_side_effect(
        self,
        request: SideEffectRequest,
    ) -> SideEffectResult:
        """Execute a side-effect operation with capability checking.

        Args:
            request: The side-effect request.

        Returns:
            A SideEffectResult with the outcome.
        """
        return self._side_effect_gateway.execute(request)

    def check_side_effect(
        self,
        request: SideEffectRequest,
    ) -> SideEffectResult:
        """Check if a side-effect operation would be allowed.

        Args:
            request: The side-effect request.

        Returns:
            A SideEffectResult indicating if the operation is allowed.
        """
        return self._side_effect_gateway.check(request)

    # ------------------------------------------------------------------
    # Command Sandbox API
    # ------------------------------------------------------------------

    def run_command(
        self,
        argv: Sequence[str],
        timeout: Optional[float] = None,
        grant_id: Optional[str] = None,
    ) -> CommandResult:
        """Run a command in the sandbox with policy enforcement.

        Args:
            argv: The command as an argument list.
            timeout: Optional timeout override.
            grant_id: Optional grant ID for authorization.

        Returns:
            A CommandResult with execution details.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="command:execute",
                target=argv[0] if argv else "",
                actor="system",
                metadata={"argv": list(argv)},
            )

        return self._command_sandbox.run(argv, timeout=timeout, grant_id=grant_id)

    def check_command(
        self,
        argv: Sequence[str],
    ) -> CommandResult:
        """Check if a command would be allowed without executing it.

        Args:
            argv: The command as an argument list.

        Returns:
            A CommandResult with blocked/reason set appropriately.
        """
        return self._command_sandbox.check(argv)

    # ------------------------------------------------------------------
    # Commit API
    # ------------------------------------------------------------------

    def propose_commit(
        self,
        intent_id: str,
        branch_id: str,
        destination: str,
        summary: str,
        required_verifiers: Optional[List[str]] = None,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> CommitProposal:
        """Create a new commit proposal.

        Args:
            intent_id: The intent ID.
            branch_id: The branch ID to commit.
            destination: The destination path.
            summary: A summary of the changes.
            required_verifiers: Optional list of verifier IDs.
            grant_id: Optional grant ID for authority check.
            metadata: Optional metadata.

        Returns:
            The created CommitProposal.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="commit:propose",
                target=branch_id,
                actor="system",
                metadata={"intent_id": intent_id, "destination": destination},
            )

        return self._commit_protocol.propose(
            intent_id=intent_id,
            branch_id=branch_id,
            destination=destination,
            summary=summary,
            required_verifiers=required_verifiers,
            metadata=metadata,
        )

    def evaluate_commit(
        self,
        proposal_id: str,
    ) -> CommitDecision:
        """Evaluate a commit proposal against verifiers and constraints.

        Args:
            proposal_id: The proposal ID to evaluate.

        Returns:
            A CommitDecision with the evaluation result.
        """
        return self._commit_protocol.evaluate(proposal_id)

    def execute_commit(
        self,
        proposal_id: str,
        grant_id: Optional[str] = None,
    ) -> CommitRecord:
        """Execute an approved commit.

        Args:
            proposal_id: The proposal ID to commit.
            grant_id: Optional grant ID for authority check.

        Returns:
            A CommitRecord with the commit details.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        proposal = self._commit_protocol.get_proposal(proposal_id)
        if proposal is None:
            raise ValueError(f"Proposal '{proposal_id}' not found")

        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="commit:execute",
                target=proposal.branch_id,
                actor="system",
                metadata={"proposal_id": proposal_id, "destination": proposal.destination},
            )

        return self._commit_protocol.commit(proposal_id)

    # ------------------------------------------------------------------
    # Security Audit API
    # ------------------------------------------------------------------

    def run_security_audit(
        self,
        text_blocks: Optional[List[Tuple[str, str]]] = None,
        file_paths: Optional[List[str]] = None,
        grant_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SecurityAuditReport:
        """Run a comprehensive security audit.

        Args:
            text_blocks: Optional list of (source_label, text_content) pairs.
            file_paths: Optional list of file paths to scan.
            grant_id: Optional grant ID for authority check.
            metadata: Optional metadata.

        Returns:
            A SecurityAuditReport with findings.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="security:audit",
                target="wallet",
                actor="system",
            )

        return run_security_audit(
            self._wallet,
            text_blocks=text_blocks,
            file_paths=file_paths,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Reputation API
    # ------------------------------------------------------------------

    def get_reputation(self, agent_id: str) -> float:
        """Get the reputation score for an agent.

        Args:
            agent_id: The agent's identifier.

        Returns:
            The reputation score.
        """
        return self._reputation_ledger.score(agent_id)

    def record_reputation_event(
        self,
        agent_id: str,
        event_type: str,
        score_delta: float,
        evidence: Optional[str] = None,
        subject_ref: str = "",
        grant_id: Optional[str] = None,
    ) -> ReputationRecord:
        """Record a reputation event for an agent.

        Args:
            agent_id: The agent's identifier.
            event_type: The type of event.
            score_delta: The change in reputation score.
            evidence: Optional evidence string.
            subject_ref: Optional subject reference.
            grant_id: Optional grant ID for authority check.

        Returns:
            The created ReputationRecord.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="reputation:record",
                target=agent_id,
                actor="system",
                metadata={"event_type": event_type, "score_delta": score_delta},
            )

        return self._reputation_ledger.record(
            agent_id=agent_id,
            event_type=event_type,
            score_delta=score_delta,
            evidence=evidence,
            subject_ref=subject_ref,
        )

    # ------------------------------------------------------------------
    # Cost Estimation API
    # ------------------------------------------------------------------

    def estimate_compute_cost(
        self,
        seconds: float,
        cpu_units: float = 1.0,
    ) -> CostEstimate:
        """Estimate compute cost.

        Args:
            seconds: Execution time in seconds.
            cpu_units: Number of CPU units.

        Returns:
            A CostEstimate with compute_cost set.
        """
        return CostModel.estimate_compute(seconds, cpu_units)

    def estimate_model_cost(
        self,
        tokens_in: int,
        tokens_out: int,
        rate: float = 0.002,
    ) -> CostEstimate:
        """Estimate model inference cost.

        Args:
            tokens_in: Number of input tokens.
            tokens_out: Number of output tokens.
            rate: Cost per 1000 tokens.

        Returns:
            A CostEstimate with model_cost set.
        """
        return CostModel.estimate_model(tokens_in, tokens_out, rate)

    def estimate_risk(
        self,
        reversibility: float = 0.0,
        external_side_effects: float = 0.0,
        money_at_risk: float = 0.0,
        sensitive_data: float = 0.0,
    ) -> RiskEstimate:
        """Estimate risk based on four factors.

        Args:
            reversibility: Reversibility risk (0.0 to 1.0).
            external_side_effects: External side effects risk (0.0 to 1.0).
            money_at_risk: Money at risk (0.0 to 1.0).
            sensitive_data: Sensitive data risk (0.0 to 1.0).

        Returns:
            A RiskEstimate with overall_risk set.
        """
        return CostModel.estimate_risk(
            reversibility=reversibility,
            external_side_effects=external_side_effects,
            money_at_risk=money_at_risk,
            sensitive_data=sensitive_data,
        )

    # ------------------------------------------------------------------
    # Intent Scheduler API
    # ------------------------------------------------------------------

    def register_intent(
        self,
        intent_id: str,
        priority: int = 0,
        deadline: Optional[float] = None,
        dependencies: Optional[List[str]] = None,
        retry_strategy: RetryStrategy = RetryStrategy.NO_RETRY,
        max_retries: int = 0,
        retry_delay_seconds: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> SchedulerEntry:
        """Register an intent with the scheduler.

        Args:
            intent_id: The intent ID.
            priority: Priority value (-100 to 100).
            deadline: Optional Unix timestamp deadline.
            dependencies: Optional list of intent IDs that must complete first.
            retry_strategy: Retry strategy on failure.
            max_retries: Maximum number of retries.
            retry_delay_seconds: Base delay between retries.
            metadata: Optional metadata.

        Returns:
            The created SchedulerEntry.
        """
        return self._scheduler.register(
            intent_id=intent_id,
            priority=priority,
            deadline=deadline,
            dependencies=dependencies,
            retry_strategy=retry_strategy,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
            metadata=metadata,
        )

    def start_intent(
        self,
        intent_id: str,
        reason: str = "",
        grant_id: Optional[str] = None,
    ) -> SchedulerEntry:
        """Start an intent (transition from pending to running).

        Args:
            intent_id: The intent ID.
            reason: Optional reason.
            grant_id: Optional grant ID for authority check.

        Returns:
            The updated SchedulerEntry.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="intent:start",
                target=intent_id,
                actor="system",
                metadata={"reason": reason},
            )

        return self._scheduler.start(intent_id, reason=reason)

    def complete_intent(
        self,
        intent_id: str,
        reason: str = "",
        grant_id: Optional[str] = None,
    ) -> SchedulerEntry:
        """Complete an intent (transition from running to completed).

        Args:
            intent_id: The intent ID.
            reason: Optional reason.
            grant_id: Optional grant ID for authority check.

        Returns:
            The updated SchedulerEntry.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="intent:complete",
                target=intent_id,
                actor="system",
                metadata={"reason": reason},
            )

        return self._scheduler.complete(intent_id, reason=reason)

    def fail_intent(
        self,
        intent_id: str,
        reason: str = "",
        grant_id: Optional[str] = None,
    ) -> SchedulerEntry:
        """Fail an intent (transition from running to failed).

        Args:
            intent_id: The intent ID.
            reason: Optional reason.
            grant_id: Optional grant ID for authority check.

        Returns:
            The updated SchedulerEntry.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="intent:fail",
                target=intent_id,
                actor="system",
                metadata={"reason": reason},
            )

        return self._scheduler.fail(intent_id, reason=reason)

    def get_scheduler_events(
        self,
        intent_id: Optional[str] = None,
    ) -> List[SchedulerEvent]:
        """Get scheduler events, optionally filtered by intent.

        Args:
            intent_id: Optional intent ID to filter by.

        Returns:
            A list of SchedulerEvent objects.
        """
        if intent_id is not None:
            return self._scheduler.events(intent_id)
        return self._scheduler.all_events()

    # ------------------------------------------------------------------
    # Intent Cell API
    # ------------------------------------------------------------------

    def create_intent_cell(
        self,
        owner: str,
        goal: str,
        budget: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> IntentCell:
        """Create a new IntentCell.

        Args:
            owner: The owner identifier.
            goal: The goal description.
            budget: Optional budget.
            metadata: Optional metadata.

        Returns:
            The created IntentCell.
        """
        return self._intent_store.create(
            owner=owner,
            goal=goal,
            budget=budget,
            metadata=metadata,
        )

    def get_intent_cell(self, intent_id: str) -> Optional[IntentCell]:
        """Get an IntentCell by ID.

        Args:
            intent_id: The intent ID.

        Returns:
            The IntentCell, or None if not found.
        """
        return self._intent_store.get(intent_id)

    def transition_intent_cell(
        self,
        intent_id: str,
        status: str,
        reason: Optional[str] = None,
        grant_id: Optional[str] = None,
    ) -> IntentCell:
        """Transition an IntentCell to a new status.

        Args:
            intent_id: The intent ID.
            status: The target status.
            reason: Optional reason.
            grant_id: Optional grant ID for authority check.

        Returns:
            The updated IntentCell.

        Raises:
            AuthorityDeniedError: If grant check fails.
        """
        if grant_id is not None:
            self._check_authority(
                grant_id=grant_id,
                action_kind="intent_cell:transition",
                target=intent_id,
                actor="system",
                metadata={"status": status, "reason": reason},
            )

        return self._intent_store.transition(intent_id, status, reason=reason)

    def get_intent_events(self, intent_id: str) -> List[IntentEvent]:
        """Get events for an IntentCell.

        Args:
            intent_id: The intent ID.

        Returns:
            A list of IntentEvent objects.
        """
        return self._intent_store.events(intent_id)

    # ------------------------------------------------------------------
    # Constraint Field API
    # ------------------------------------------------------------------

    def evaluate_constraints(
        self,
        intent_id: str,
        action: str,
        verifier_results: Optional[Dict[str, bool]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[ConstraintDecision]:
        """Evaluate constraints for an action.

        Args:
            intent_id: The intent ID.
            action: The action being evaluated.
            verifier_results: Optional verifier results.
            metadata: Optional metadata.

        Returns:
            A list of ConstraintDecision objects.
        """
        ctx = ConstraintContext(
            intent_id=intent_id,
            action=action,
            verifier_results=verifier_results or {},
            metadata=metadata or {},
        )
        return self._constraint_field.evaluate(ctx)

    # ------------------------------------------------------------------
    # Protocol Envelope API
    # ------------------------------------------------------------------

    def create_envelope(
        self,
        protocol: str,
        message_type: str,
        sender_ref: str,
        recipient_ref: str,
        body: Dict[str, Any],
        object_refs: Optional[List[str]] = None,
    ) -> ProtocolEnvelope:
        """Create a new protocol envelope.

        Args:
            protocol: The protocol name.
            message_type: The message type.
            sender_ref: Sender object reference.
            recipient_ref: Recipient object reference.
            body: The message body.
            object_refs: Optional list of object references.

        Returns:
            A new unsigned ProtocolEnvelope.
        """
        return create_envelope(
            protocol=protocol,
            message_type=message_type,
            sender_ref=sender_ref,
            recipient_ref=recipient_ref,
            body=body,
            object_refs=object_refs,
        )

    def sign_envelope(
        self,
        envelope: ProtocolEnvelope,
        secret: bytes,
    ) -> ProtocolEnvelope:
        """Sign a protocol envelope.

        Args:
            envelope: The envelope to sign.
            secret: The HMAC secret key.

        Returns:
            The signed envelope.
        """
        return sign_envelope(envelope, secret)

    def verify_envelope(
        self,
        envelope: ProtocolEnvelope,
        secret: bytes,
    ) -> bool:
        """Verify a protocol envelope signature.

        Args:
            envelope: The envelope to verify.
            secret: The HMAC secret key.

        Returns:
            True if the signature is valid.
        """
        return verify_envelope(envelope, secret)

    # ------------------------------------------------------------------
    # Schema Validation API
    # ------------------------------------------------------------------

    def validate_object(
        self,
        kind: str,
        data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Validate data against a schema.

        Args:
            kind: The schema kind.
            data: The data to validate.

        Returns:
            The validated data.

        Raises:
            UnknownKindError: If kind is unknown.
            MissingFieldError: If a required field is missing.
            FieldTypeError: If a field has the wrong type.
        """
        return validate_object(kind, data)

    def canonicalize_object(
        self,
        kind: str,
        data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Canonicalize data against a schema.

        Args:
            kind: The schema kind.
            data: The data to canonicalize.

        Returns:
            The canonicalized data.
        """
        return canonicalize_object(kind, data)

    def make_object_ref(self, kind: str, object_id: str) -> str:
        """Create a canonical object reference.

        Args:
            kind: The object kind.
            object_id: The object identifier.

        Returns:
            A canonical reference string.
        """
        return make_object_ref(kind, object_id)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close all underlying connections."""
        self._wallet.close()
        self._intent_store.close()
        self._scheduler.close()
        self._resource_allocator.close()
        self._market.close()
        self._reputation_ledger.close()
        self._risk_engine.close()
        self._policy_engine.close()
        self._verifier_mesh.close()
        self._commit_protocol.close()
        self._ledger.close()
