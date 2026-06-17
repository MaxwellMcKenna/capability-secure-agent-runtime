"""
Policy simulation: simulate whether a proposed intent graph would violate policy
before execution.

Provides a simulation layer that evaluates a proposed graph of intents against
registered policy rules (from PolicyEngine) and constraint rules (from
ConstraintField), returning a detailed simulation result with per-node and
per-edge policy evaluations. Supports state transition modeling for later
inspection, replay, or verification.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.constraint_field import (
    ConstraintContext,
    ConstraintDecision,
    ConstraintField,
)
from agent_environment_lab.ai_native.policy_engine import (
    PolicyAction,
    PolicyEngine,
    PolicyEvaluation,
    PolicyResult,
    VALID_ACTION_DOMAINS,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SIMULATION_SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PolicySimulationError(Exception):
    """Base exception for policy simulation errors."""
    pass


class InvalidIntentGraphError(PolicySimulationError):
    """Raised when the intent graph is malformed."""
    pass


class SimulationNotRunError(PolicySimulationError):
    """Raised when attempting to access results before simulation is run."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IntentNode:
    """A single node in the intent graph, representing a proposed intent."""
    node_id: str
    intent_id: str
    action_domain: str  # one of VALID_ACTION_DOMAINS
    action_type: str
    actor: str
    target: str
    payload: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IntentEdge:
    """A directed edge between two intent nodes, representing a dependency or flow."""
    edge_id: str
    source_node_id: str
    target_node_id: str
    edge_type: str = "depends_on"  # depends_on, triggers, blocks, etc.
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IntentGraph:
    """A proposed graph of intents to simulate."""
    graph_id: str
    nodes: tuple[IntentNode, ...]
    edges: tuple[IntentEdge, ...]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NodeSimulationResult:
    """Policy evaluation result for a single node in the intent graph."""
    node_id: str
    intent_id: str
    policy_result: PolicyResult
    constraint_decisions: tuple[ConstraintDecision, ...] = field(default_factory=tuple)
    allowed: bool = False
    reason: str = ""


@dataclass(frozen=True)
class EdgeSimulationResult:
    """Policy evaluation result for a single edge in the intent graph."""
    edge_id: str
    source_node_id: str
    target_node_id: str
    edge_type: str
    allowed: bool = False
    reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SimulationResult:
    """Overall result of simulating an intent graph against policy."""
    graph_id: str
    allowed: bool
    reason: str
    node_results: tuple[NodeSimulationResult, ...] = field(default_factory=tuple)
    edge_results: tuple[EdgeSimulationResult, ...] = field(default_factory=tuple)
    summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_action_domain(domain: str) -> None:
    if domain not in VALID_ACTION_DOMAINS:
        raise InvalidIntentGraphError(
            f"Invalid action domain '{domain}'. Must be one of {sorted(VALID_ACTION_DOMAINS)}"
        )


# ---------------------------------------------------------------------------
# PolicySimulator
# ---------------------------------------------------------------------------


class PolicySimulator:
    """
    Simulate whether a proposed intent graph would violate policy before execution.

    Evaluates each node in the graph against the PolicyEngine and ConstraintField,
    and checks edges for policy compliance. Produces a detailed SimulationResult
    with per-node and per-edge evaluations, plus an overall allow/deny decision.

    State transitions are modeled explicitly so that later waves can inspect,
    replay, or verify them.
    """

    def __init__(
        self,
        policy_engine: PolicyEngine,
        constraint_field: Optional[ConstraintField] = None,
    ) -> None:
        """
        Initialize the PolicySimulator.

        Args:
            policy_engine: A PolicyEngine instance for evaluating policy rules.
            constraint_field: Optional ConstraintField for evaluating constraint rules.
        """
        self._policy_engine = policy_engine
        self._constraint_field = constraint_field
        self._last_result: Optional[SimulationResult] = None

    # ------------------------------------------------------------------
    # Graph construction helpers
    # ------------------------------------------------------------------

    def make_node(
        self,
        intent_id: str,
        action_domain: str,
        action_type: str,
        actor: str,
        target: str,
        payload: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
        node_id: Optional[str] = None,
    ) -> IntentNode:
        """Create an IntentNode with validated fields."""
        _validate_action_domain(action_domain)
        return IntentNode(
            node_id=node_id or _generate_id(),
            intent_id=intent_id,
            action_domain=action_domain,
            action_type=action_type,
            actor=actor,
            target=target,
            payload=payload or {},
            metadata=metadata or {},
        )

    def make_edge(
        self,
        source_node_id: str,
        target_node_id: str,
        edge_type: str = "depends_on",
        metadata: Optional[dict[str, Any]] = None,
        edge_id: Optional[str] = None,
    ) -> IntentEdge:
        """Create an IntentEdge."""
        return IntentEdge(
            edge_id=edge_id or _generate_id(),
            source_node_id=source_node_id,
            target_node_id=target_node_id,
            edge_type=edge_type,
            metadata=metadata or {},
        )

    def make_graph(
        self,
        nodes: list[IntentNode],
        edges: Optional[list[IntentEdge]] = None,
        metadata: Optional[dict[str, Any]] = None,
        graph_id: Optional[str] = None,
    ) -> IntentGraph:
        """Create an IntentGraph from nodes and edges."""
        if not nodes:
            raise InvalidIntentGraphError("Intent graph must have at least one node")

        # Validate that all edge references point to existing nodes
        node_ids = {n.node_id for n in nodes}
        for edge in (edges or []):
            if edge.source_node_id not in node_ids:
                raise InvalidIntentGraphError(
                    f"Edge '{edge.edge_id}' references unknown source node '{edge.source_node_id}'"
                )
            if edge.target_node_id not in node_ids:
                raise InvalidIntentGraphError(
                    f"Edge '{edge.edge_id}' references unknown target node '{edge.target_node_id}'"
                )

        return IntentGraph(
            graph_id=graph_id or _generate_id(),
            nodes=tuple(nodes),
            edges=tuple(edges or []),
            metadata=metadata or {},
        )

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def simulate(
        self,
        graph: IntentGraph,
        context_overrides: Optional[dict[str, Any]] = None,
    ) -> SimulationResult:
        """
        Simulate the intent graph against policy.

        Evaluates each node against the PolicyEngine and optional ConstraintField,
        then evaluates edges for policy compliance. Returns a SimulationResult
        with per-node and per-edge results.

        Args:
            graph: The IntentGraph to simulate.
            context_overrides: Optional dict of overrides for ConstraintContext fields.

        Returns:
            A SimulationResult with the overall decision and detailed evaluations.

        Raises:
            InvalidIntentGraphError: If the graph is malformed.
        """
        node_results: list[NodeSimulationResult] = []
        edge_results: list[EdgeSimulationResult] = []
        denial_reasons: list[str] = []

        # Build a node_id -> IntentNode lookup
        node_map = {n.node_id: n for n in graph.nodes}

        # Evaluate each node
        for node in graph.nodes:
            node_result = self._evaluate_node(node, context_overrides)
            node_results.append(node_result)
            if not node_result.allowed:
                denial_reasons.append(
                    f"Node '{node.node_id}' (intent '{node.intent_id}'): {node_result.reason}"
                )

        # Evaluate each edge
        for edge in graph.edges:
            edge_result = self._evaluate_edge(edge, node_map)
            edge_results.append(edge_result)
            if not edge_result.allowed:
                denial_reasons.append(
                    f"Edge '{edge.edge_id}' ({edge.source_node_id} -> {edge.target_node_id}): {edge_result.reason}"
                )

        # Overall decision
        overall_allowed = all(
            nr.allowed for nr in node_results
        ) and all(
            er.allowed for er in edge_results
        )

        reason = "; ".join(denial_reasons) if denial_reasons else "All nodes and edges pass policy"

        # Build summary
        summary = {
            "total_nodes": len(graph.nodes),
            "total_edges": len(graph.edges),
            "nodes_allowed": sum(1 for nr in node_results if nr.allowed),
            "nodes_denied": sum(1 for nr in node_results if not nr.allowed),
            "edges_allowed": sum(1 for er in edge_results if er.allowed),
            "edges_denied": sum(1 for er in edge_results if not er.allowed),
            "simulation_timestamp": _now_iso(),
            "schema_version": SIMULATION_SCHEMA_VERSION,
        }

        result = SimulationResult(
            graph_id=graph.graph_id,
            allowed=overall_allowed,
            reason=reason,
            node_results=tuple(node_results),
            edge_results=tuple(edge_results),
            summary=summary,
            metadata=graph.metadata,
        )

        self._last_result = result
        return result

    def _evaluate_node(
        self,
        node: IntentNode,
        context_overrides: Optional[dict[str, Any]] = None,
    ) -> NodeSimulationResult:
        """Evaluate a single node against policy and constraints."""
        # Build PolicyAction
        action = PolicyAction(
            action_id=_generate_id(),
            domain=node.action_domain,
            action_type=node.action_type,
            actor=node.actor,
            target=node.target,
            payload=node.payload,
            metadata=node.metadata,
        )

        # Build ConstraintContext if constraint_field is configured
        constraint_decisions: list[ConstraintDecision] = []
        if self._constraint_field is not None:
            ctx = ConstraintContext(
                intent_id=node.intent_id,
                action=node.action_type,
                actor=node.actor,
                cost=node.payload.get("cost", 0.0),
                risk_score=node.payload.get("risk_score", 0.0),
                capabilities=set(node.payload.get("capabilities", [])),
                verifier_results=node.payload.get("verifier_results", {}),
                metadata=node.metadata,
                human_approval=node.payload.get("human_approval", False),
            )
            # Apply context overrides
            if context_overrides:
                for key, value in context_overrides.items():
                    if hasattr(ctx, key):
                        setattr(ctx, key, value)
            constraint_decisions = self._constraint_field.evaluate(ctx)

        # Evaluate policy
        policy_result = self._policy_engine.evaluate(action)

        # Determine overall node decision
        policy_allowed = policy_result.allowed
        constraints_allowed = all(d.allowed for d in constraint_decisions) if constraint_decisions else True
        node_allowed = policy_allowed and constraints_allowed

        # Build reason
        reason_parts: list[str] = []
        if not policy_allowed:
            reason_parts.append(f"policy: {policy_result.reason}")
        if not constraints_allowed:
            failed_constraints = [
                d for d in constraint_decisions if not d.allowed
            ]
            for fc in failed_constraints:
                reason_parts.append(f"constraint '{fc.rule_id}': {fc.reason}")
        reason = "; ".join(reason_parts) if reason_parts else "node passes all checks"

        return NodeSimulationResult(
            node_id=node.node_id,
            intent_id=node.intent_id,
            policy_result=policy_result,
            constraint_decisions=tuple(constraint_decisions),
            allowed=node_allowed,
            reason=reason,
        )

    def _evaluate_edge(
        self,
        edge: IntentEdge,
        node_map: dict[str, IntentNode],
    ) -> EdgeSimulationResult:
        """Evaluate a single edge for policy compliance.

        Currently checks that both source and target nodes exist and that
        the edge type is recognized. Future waves may add more sophisticated
        edge-level policy checks.
        """
        source_node = node_map.get(edge.source_node_id)
        target_node = node_map.get(edge.target_node_id)

        if source_node is None:
            return EdgeSimulationResult(
                edge_id=edge.edge_id,
                source_node_id=edge.source_node_id,
                target_node_id=edge.target_node_id,
                edge_type=edge.edge_type,
                allowed=False,
                reason=f"Source node '{edge.source_node_id}' not found in graph",
                metadata=edge.metadata,
            )

        if target_node is None:
            return EdgeSimulationResult(
                edge_id=edge.edge_id,
                source_node_id=edge.source_node_id,
                target_node_id=edge.target_node_id,
                edge_type=edge.edge_type,
                allowed=False,
                reason=f"Target node '{edge.target_node_id}' not found in graph",
                metadata=edge.metadata,
            )

        # Basic edge type validation
        valid_edge_types = {"depends_on", "triggers", "blocks", "informs", "delegates_to"}
        if edge.edge_type not in valid_edge_types:
            return EdgeSimulationResult(
                edge_id=edge.edge_id,
                source_node_id=edge.source_node_id,
                target_node_id=edge.target_node_id,
                edge_type=edge.edge_type,
                allowed=False,
                reason=f"Unknown edge type '{edge.edge_type}'. Valid types: {sorted(valid_edge_types)}",
                metadata=edge.metadata,
            )

        # Edge-level policy: if edge type is "blocks", check that the source
        # node's action domain is compatible with blocking the target.
        if edge.edge_type == "blocks":
            if source_node.action_domain not in ("commit", "command"):
                return EdgeSimulationResult(
                    edge_id=edge.edge_id,
                    source_node_id=edge.source_node_id,
                    target_node_id=edge.target_node_id,
                    edge_type=edge.edge_type,
                    allowed=False,
                    reason=f"Source node domain '{source_node.action_domain}' cannot block; only 'commit' or 'command' can",
                    metadata=edge.metadata,
                )

        return EdgeSimulationResult(
            edge_id=edge.edge_id,
            source_node_id=edge.source_node_id,
            target_node_id=edge.target_node_id,
            edge_type=edge.edge_type,
            allowed=True,
            reason="Edge passes policy checks",
            metadata=edge.metadata,
        )

    # ------------------------------------------------------------------
    # Result access
    # ------------------------------------------------------------------

    def last_result(self) -> Optional[SimulationResult]:
        """Return the most recent simulation result, or None if not yet run."""
        return self._last_result

    def require_last_result(self) -> SimulationResult:
        """Return the most recent simulation result, raising if not yet run."""
        if self._last_result is None:
            raise SimulationNotRunError("No simulation has been run yet")
        return self._last_result

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def result_to_dict(self, result: SimulationResult) -> dict[str, Any]:
        """Convert a SimulationResult to a JSON-serializable dict."""
        return {
            "graph_id": result.graph_id,
            "allowed": result.allowed,
            "reason": result.reason,
            "node_results": [
                {
                    "node_id": nr.node_id,
                    "intent_id": nr.intent_id,
                    "policy_result": {
                        "action_id": nr.policy_result.action_id,
                        "allowed": nr.policy_result.allowed,
                        "reason": nr.policy_result.reason,
                        "evaluations": [
                            {
                                "rule_id": e.rule_id,
                                "rule_name": e.rule_name,
                                "effect": e.effect,
                                "allowed": e.allowed,
                                "reason": e.reason,
                                "details": e.details,
                            }
                            for e in nr.policy_result.evaluations
                        ],
                        "metadata": nr.policy_result.metadata,
                    },
                    "constraint_decisions": [
                        {
                            "rule_id": cd.rule_id,
                            "rule_type": cd.rule_type,
                            "allowed": cd.allowed,
                            "reason": cd.reason,
                            "details": cd.details,
                        }
                        for cd in nr.constraint_decisions
                    ],
                    "allowed": nr.allowed,
                    "reason": nr.reason,
                }
                for nr in result.node_results
            ],
            "edge_results": [
                {
                    "edge_id": er.edge_id,
                    "source_node_id": er.source_node_id,
                    "target_node_id": er.target_node_id,
                    "edge_type": er.edge_type,
                    "allowed": er.allowed,
                    "reason": er.reason,
                    "metadata": er.metadata,
                }
                for er in result.edge_results
            ],
            "summary": result.summary,
            "metadata": result.metadata,
        }

    def graph_to_dict(self, graph: IntentGraph) -> dict[str, Any]:
        """Convert an IntentGraph to a JSON-serializable dict."""
        return {
            "graph_id": graph.graph_id,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "intent_id": n.intent_id,
                    "action_domain": n.action_domain,
                    "action_type": n.action_type,
                    "actor": n.actor,
                    "target": n.target,
                    "payload": n.payload,
                    "metadata": n.metadata,
                }
                for n in graph.nodes
            ],
            "edges": [
                {
                    "edge_id": e.edge_id,
                    "source_node_id": e.source_node_id,
                    "target_node_id": e.target_node_id,
                    "edge_type": e.edge_type,
                    "metadata": e.metadata,
                }
                for e in graph.edges
            ],
            "metadata": graph.metadata,
        }
