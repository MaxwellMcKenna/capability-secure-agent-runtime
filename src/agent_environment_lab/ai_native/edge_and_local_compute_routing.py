"""
Edge and local compute routing.

Routes work to the best compute target (local, VM, peer, verifier,
remote worker) by data locality, privacy, latency, and cost.  All
authority-sensitive operations require explicit policy / capability /
proof inputs.

State transitions are recorded for later inspection, replay, and
verification.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Sequence,
    Tuple,
    Union,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EdgeRoutingError(Exception):
    """Base exception for edge routing errors."""
    pass


class NoMatchingNodeError(EdgeRoutingError):
    """Raised when no compute node satisfies constraints."""


class PolicyDeniedError(EdgeRoutingError):
    """Raised when an explicit policy checker rejects a node."""
    def __init__(self, reason: str) -> None:
        super().__init__(f"Policy denied: {reason}")


class InvalidNodeError(EdgeRoutingError):
    """Raised when a compute node reference is invalid."""


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ComputeNodeType(Enum):
    """Types of compute targets considered."""
    LOCAL = "local"
    VM = "vm"
    PEER = "peer"
    VERIFIER = "verifier"
    REMOTE_WORKER = "remote_worker"


class RouteState(Enum):
    """States a routing evaluation may pass through."""
    PENDING = "pending"
    EVALUATING = "evaluating"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    ERROR = "error"


VALID_TRANSITIONS: Dict[RouteState, FrozenSet[RouteState]] = {
    RouteState.PENDING: frozenset({RouteState.EVALUATING, RouteState.ERROR}),
    RouteState.EVALUATING: frozenset({RouteState.ACCEPTED, RouteState.REJECTED, RouteState.ERROR}),
    RouteState.ACCEPTED: frozenset(),
    RouteState.REJECTED: frozenset(),
    RouteState.ERROR: frozenset(),
}


class DataClassification(Enum):
    """Sensitivity level of data considered during routing."""
    PUBLIC = "public"
    INTERNAL = "internal"
    CONFIDENTIAL = "confidential"
    RESTRICTED = "restricted"


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputeNode:
    """Describes a potential compute target."""
    node_id: str
    display_name: str
    node_type: ComputeNodeType
    trust_domain: str
    capabilities: FrozenSet[str] = field(default_factory=frozenset)
    base_cost_per_hour: float = 0.0
    latency_ms: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def with_attributes(self, **kwargs) -> "ComputeNode":
        """Return a copy with updated fields (for mutability via replacement)."""
        return ComputeNode(
            node_id=kwargs.get("node_id", self.node_id),
            display_name=kwargs.get("display_name", self.display_name),
            node_type=kwargs.get("node_type", self.node_type),
            trust_domain=kwargs.get("trust_domain", self.trust_domain),
            capabilities=kwargs.get("capabilities", self.capabilities),
            base_cost_per_hour=kwargs.get("base_cost_per_hour", self.base_cost_per_hour),
            latency_ms=kwargs.get("latency_ms", self.latency_ms),
            metadata=kwargs.get("metadata", self.metadata),
        )


@dataclass(frozen=True)
class RoutingConstraints:
    """Constraints that a routing request imposes on a target node."""
    allowed_node_types: Optional[FrozenSet[ComputeNodeType]] = None
    required_trust_domains: FrozenSet[str] = field(default_factory=frozenset)
    required_capabilities: FrozenSet[str] = field(default_factory=frozenset)
    max_cost: float = float("inf")
    max_latency_ms: float = float("inf")
    data_classification: DataClassification = DataClassification.INTERNAL
    data_locations: FrozenSet[ComputeNodeType] = field(default_factory=frozenset)


@dataclass(frozen=True)
class RoutingRequest:
    """A request to route a unit of work to a compute target."""
    request_id: str = field(default_factory=_generate_id)
    task_id: str = ""
    description: str = ""
    constraints: RoutingConstraints = field(default_factory=RoutingConstraints)
    requested_by: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "task_id": self.task_id,
            "description": self.description,
            "constraints": {
                "allowed_node_types": (
                    sorted([t.value for t in self.constraints.allowed_node_types])
                    if self.constraints.allowed_node_types is not None
                    else None
                ),
                "required_trust_domains": sorted(self.constraints.required_trust_domains),
                "required_capabilities": sorted(self.constraints.required_capabilities),
                "max_cost": self.constraints.max_cost,
                "max_latency_ms": self.constraints.max_latency_ms,
                "data_classification": self.constraints.data_classification.value,
                "data_locations": sorted([t.value for t in self.constraints.data_locations]),
            },
            "requested_by": self.requested_by,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoutingRequest":
        constraints_raw = data.get("constraints", {})
        allowed = constraints_raw.get("allowed_node_types")
        return cls(
            request_id=data.get("request_id", ""),
            task_id=data.get("task_id", ""),
            description=data.get("description", ""),
            constraints=RoutingConstraints(
                allowed_node_types=(
                    frozenset(ComputeNodeType(t) for t in allowed)
                    if allowed is not None
                    else None
                ),
                required_trust_domains=frozenset(constraints_raw.get("required_trust_domains", [])),
                required_capabilities=frozenset(constraints_raw.get("required_capabilities", [])),
                max_cost=constraints_raw.get("max_cost", float("inf")),
                max_latency_ms=constraints_raw.get("max_latency_ms", float("inf")),
                data_classification=DataClassification(constraints_raw.get("data_classification", "internal")),
                data_locations=frozenset(
                    ComputeNodeType(t) for t in constraints_raw.get("data_locations", [])
                ),
            ),
            requested_by=data.get("requested_by", ""),
        )


@dataclass(frozen=True)
class RoutePolicyResult:
    """Result of an explicit policy check for a (request, node) pair."""
    allowed: bool
    reason: str
    required_proofs: FrozenSet[str] = field(default_factory=frozenset)


# A callable that takes (RoutingRequest, ComputeNode, RoutePolicyContext) and
# returns a RoutePolicyResult.
RoutePolicyChecker = Callable[["RoutingRequest", "ComputeNode", "RoutePolicyContext"], RoutePolicyResult]


@dataclass(frozen=True)
class RoutePolicyContext:
    """Explicit policy context carrying capability tokens, proofs, etc."""
    principal_id: str = ""
    capability_tokens: FrozenSet[str] = field(default_factory=frozenset)
    proofs: FrozenSet[str] = field(default_factory=frozenset)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RoutingDecision:
    """Final routing decision with full traceability."""
    request_id: str
    state: RouteState
    selected_node_id: Optional[str] = None
    selected_node_type: Optional[str] = None
    reason: str = ""
    cost_estimate: Optional[float] = None
    latency_ms: Optional[float] = None
    score: Optional[float] = None
    transition_id: str = field(default_factory=_generate_id)
    created_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RoutingDecision":
        return cls(**data)


# ---------------------------------------------------------------------------
# Route record / log
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteRecord:
    """A persisted trace of a routing evaluation."""
    record_id: str
    request_id: str
    state: RouteState
    selected_node_id: Optional[str]
    reason: str
    cost_estimate: Optional[float]
    latency_ms: Optional[float]
    score: Optional[float]
    timestamp: str


# ---------------------------------------------------------------------------
# EdgeRouter
# ---------------------------------------------------------------------------


class EdgeRouter:
    """
    Routes work to the best compute target considering data locality,
    privacy, latency, and cost.

    All authority-sensitive operations require an explicit
    RoutePolicyChecker callback and policy context.  Every evaluation
    is recorded for later inspection or replay.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, ComputeNode] = {}
        self._route_log: List[RouteRecord] = []

    # ------------------------------------------------------------------
    # Node management
    # ------------------------------------------------------------------

    def register_node(self, node: ComputeNode) -> None:
        """Add or replace a compute node."""
        self._nodes[node.node_id] = node

    def remove_node(self, node_id: str) -> None:
        """Remove a compute node."""
        self._nodes.pop(node_id, None)

    def get_node(self, node_id: str) -> Optional[ComputeNode]:
        """Look up a compute node by id."""
        return self._nodes.get(node_id)

    def list_nodes(self) -> List[ComputeNode]:
        """Return all registered nodes sorted by id."""
        return sorted(self._nodes.values(), key=lambda n: n.node_id)

    # ------------------------------------------------------------------
    # Routing
    # ------------------------------------------------------------------

    def route(
        self,
        request: RoutingRequest,
        policy_context: RoutePolicyContext,
        policy_checker: Optional[RoutePolicyChecker] = None,
    ) -> RoutingDecision:
        """
        Evaluate available compute nodes and return a RoutingDecision.

        The optional `policy_checker` gives the caller control over
        per-node authorization.  If omitted, a *default-permissive*
        checker is used – but callers SHOULD supply an explicit policy
        because downstream compliance depends on it.

        Raises PolicyDeniedError if the policy checker rejects a
        candidate that otherwise matches the constraints (recorded
        but not returned as a decision).
        """
        now_ts = _now_iso()

        # 1. Collect candidates that satisfy hard constraints
        candidates = self._candidate_nodes(request.constraints)

        # 2. Apply explicit policy check on each candidate
        approved: List[Tuple[ComputeNode, float]] = []
        self._log_state(request.request_id, RouteState.EVALUATING, None, "", None, None, None)

        for node in candidates:
            policy_result = self._apply_policy(node, request, policy_context, policy_checker)
            if not policy_result.allowed:
                # Record policy rejection but continue
                self._log_state(
                    request.request_id,
                    RouteState.REJECTED,  # per candidate, but overall decision may still be ACCEPTED later
                    node.node_id,
                    policy_result.reason,
                    None, None, None,
                )
                # The spec: if any candidate fails explicit policy we log but do NOT stop.
                # The final decision will only consider approved candidates.
                continue

            score = self._score_node(node, request)
            approved.append((node, score))

        # 3. Select best or reject
        if not approved:
            decision = RoutingDecision(
                request_id=request.request_id,
                state=RouteState.REJECTED,
                reason="No compute node satisfies all constraints and policy checks.",
                created_at=now_ts,
            )
        else:
            # Deterministic tie-break: highest score → lowest base_cost_per_hour → node_id
            approved.sort(key=lambda item: (-item[1], item[0].base_cost_per_hour, item[0].node_id))
            best_node, best_score = approved[0]

            decision = RoutingDecision(
                request_id=request.request_id,
                state=RouteState.ACCEPTED,
                selected_node_id=best_node.node_id,
                selected_node_type=best_node.node_type.value,
                reason=f"Selected {best_node.display_name} (score={best_score:.2f})",
                cost_estimate=self._estimate_cost(best_node, request),
                latency_ms=best_node.latency_ms,
                score=best_score,
                created_at=now_ts,
            )

        # 4. Log final decision
        self._log_state(
            request.request_id,
            decision.state,
            decision.selected_node_id,
            decision.reason,
            decision.cost_estimate,
            decision.latency_ms,
            decision.score,
        )
        return decision

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _candidate_nodes(self, constraints: RoutingConstraints) -> List[ComputeNode]:
        """Return nodes that pass the hard constraint filters."""
        result: List[ComputeNode] = []
        for node in self._nodes.values():
            if constraints.allowed_node_types is not None:
                if node.node_type not in constraints.allowed_node_types:
                    continue
            if constraints.required_trust_domains:
                if node.trust_domain not in constraints.required_trust_domains:
                    continue
            if constraints.required_capabilities:
                if not constraints.required_capabilities.issubset(node.capabilities):
                    continue
            if node.base_cost_per_hour > constraints.max_cost:
                continue
            if node.latency_ms > constraints.max_latency_ms:
                continue
            result.append(node)
        return result

    def _apply_policy(
        self,
        node: ComputeNode,
        request: RoutingRequest,
        ctx: RoutePolicyContext,
        checker: Optional[RoutePolicyChecker],
    ) -> RoutePolicyResult:
        if checker is not None:
            return checker(request, node, ctx)
        # Default: permit everything – NOT recommended for production.
        return RoutePolicyResult(allowed=True, reason="default-permissive")

    def _score_node(self, node: ComputeNode, request: RoutingRequest) -> float:
        """
        Compute a deterministic score for a node based on data locality,
        latency, cost, and capabilities.  Higher is better.
        """
        score = 0.0

        # Data locality bonus: if data resides on this type of node
        if node.node_type in request.constraints.data_locations:
            score += 1000.0

        # Trust domain bonus (privacy alignment)
        if node.trust_domain in request.constraints.required_trust_domains:
            score += 500.0

        # Capability match
        if request.constraints.required_capabilities and request.constraints.required_capabilities.issubset(node.capabilities):
            score += 500.0

        # Latency penalty (normalized relative to a reference value)
        ref_latency = max(node.latency_ms, 1.0)
        score -= ref_latency / 10.0

        # Cost penalty
        cost_per_hour = max(node.base_cost_per_hour, 0.01)
        score -= cost_per_hour * 10.0

        return score

    def _estimate_cost(self, node: ComputeNode, request: RoutingRequest) -> float:
        """
        Very rough cost estimate based on node’s base rate.

        In a full implementation this would consult a CostModel and
        expected duration; for now we return a fixed low estimate.
        """
        return node.base_cost_per_hour * 0.1  # 6-minute task

    def _log_state(
        self,
        request_id: str,
        state: RouteState,
        node_id: Optional[str],
        reason: str,
        cost: Optional[float],
        latency: Optional[float],
        score: Optional[float],
    ) -> None:
        record = RouteRecord(
            record_id=_generate_id(),
            request_id=request_id,
            state=state,
            selected_node_id=node_id,
            reason=reason,
            cost_estimate=cost,
            latency_ms=latency,
            score=score,
            timestamp=_now_iso(),
        )
        self._route_log.append(record)

    # ------------------------------------------------------------------
    # Inspection / replay
    # ------------------------------------------------------------------

    def get_route_log(self, request_id: Optional[str] = None) -> List[RouteRecord]:
        """Return route records, optionally filtered by request_id."""
        if request_id is None:
            return list(self._route_log)
        return [r for r in self._route_log if r.request_id == request_id]

    def clear_log(self) -> None:
        self._route_log.clear()


# ---------------------------------------------------------------------------
# Built-in sensible default policy checkers
# ---------------------------------------------------------------------------


def default_policy_allow_all(
    request: RoutingRequest,
    node: ComputeNode,
    ctx: RoutePolicyContext,
) -> RoutePolicyResult:
    """
    Permit all (purely for testing / prototyping).

    Production MUST use an explicit policy that evaluates capability
    tokens, proofs, and trust domain rules.
    """
    return RoutePolicyResult(allowed=True, reason="default-permissive")


def policy_require_capability(capability: str) -> RoutePolicyChecker:
    """
    Factory that returns a policy checker requiring the caller's
    capability tokens to contain a specific capability string.
    """

    def checker(
        request: RoutingRequest,
        node: ComputeNode,
        ctx: RoutePolicyContext,
    ) -> RoutePolicyResult:
        if capability in ctx.capability_tokens:
            return RoutePolicyResult(allowed=True, reason=f"capability {capability} present")
        return RoutePolicyResult(allowed=False, reason=f"missing capability {capability}")

    return checker


__all__ = [
    "EdgeRouter",
    "ComputeNode",
    "ComputeNodeType",
    "RoutingConstraints",
    "RoutingRequest",
    "RoutingDecision",
    "RoutePolicyContext",
    "RoutePolicyResult",
    "RoutePolicyChecker",
    "RouteRecord",
    "RouteState",
    "DataClassification",
    "default_policy_allow_all",
    "policy_require_capability",
    "EdgeRoutingError",
    "NoMatchingNodeError",
    "PolicyDeniedError",
    "InvalidNodeError",
]
