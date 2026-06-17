"""
Intent Compiler: compile missions and goals into typed intent graphs with
constraints, dependencies, resources, authority, proofs, and stop conditions.

Provides typed dataclasses and a compiler that transforms a Mission (from
mission_command_api) into an IntentGraph. The graph models state transitions
explicitly so that later waves can inspect, replay, or verify them.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from agent_environment_lab.ai_native.mission_command_api import (
    Goal,
    Constraint,
    ResourceNeeds,
    StopCondition,
    Mission,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_NODE_TYPES: frozenset[str] = frozenset({
    "mission",
    "goal",
    "constraint",
    "resource",
    "stop_condition",
    "approval_policy",
    "risk_tolerance",
    "proof",
})

VALID_EDGE_TYPES: frozenset[str] = frozenset({
    "contains",
    "depends_on",
    "requires",
    "constrains",
    "governs",
    "applies_to",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class IntentCompilerError(Exception):
    """Base exception for intent compiler errors."""
    pass


class InvalidMissionError(IntentCompilerError):
    """Raised when the mission is invalid or incomplete."""
    pass


class CompilationError(IntentCompilerError):
    """Raised when compilation fails."""
    pass


class GraphSerializationError(IntentCompilerError):
    """Raised when graph serialization/deserialization fails."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class IntentGraphNode:
    """A node in an intent graph representing a typed element."""
    node_id: str
    node_type: str  # one of VALID_NODE_TYPES
    label: str
    properties: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.node_type not in VALID_NODE_TYPES:
            raise ValueError(f"Invalid node_type: {self.node_type!r}")


@dataclass
class IntentGraphEdge:
    """A directed edge in an intent graph."""
    edge_id: str
    source: str
    target: str
    edge_type: str  # one of VALID_EDGE_TYPES
    properties: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.edge_type not in VALID_EDGE_TYPES:
            raise ValueError(f"Invalid edge_type: {self.edge_type!r}")


@dataclass
class IntentGraph:
    """A directed intent graph composed of nodes and edges."""
    graph_id: str
    nodes: List[IntentGraphNode] = field(default_factory=list)
    edges: List[IntentGraphEdge] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.graph_id:
            self.graph_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def add_node(self, node: IntentGraphNode) -> None:
        self.nodes.append(node)
        self.updated_at = _now_iso()

    def add_edge(self, edge: IntentGraphEdge) -> None:
        # Validate source and target exist
        node_ids = {n.node_id for n in self.nodes}
        if edge.source not in node_ids:
            raise ValueError(f"Edge source '{edge.source}' not in graph nodes")
        if edge.target not in node_ids:
            raise ValueError(f"Edge target '{edge.target}' not in graph nodes")
        self.edges.append(edge)
        self.updated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize graph to a JSON-compatible dict."""
        return {
            "graph_id": self.graph_id,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "node_type": n.node_type,
                    "label": n.label,
                    "properties": n.properties,
                    "metadata": n.metadata,
                }
                for n in self.nodes
            ],
            "edges": [
                {
                    "edge_id": e.edge_id,
                    "source": e.source,
                    "target": e.target,
                    "edge_type": e.edge_type,
                    "properties": e.properties,
                    "metadata": e.metadata,
                }
                for e in self.edges
            ],
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IntentGraph:
        """Deserialize graph from a dict (typically from to_dict)."""
        graph = cls(
            graph_id=data["graph_id"],
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )
        for nd in data.get("nodes", []):
            graph.add_node(IntentGraphNode(
                node_id=nd["node_id"],
                node_type=nd["node_type"],
                label=nd["label"],
                properties=nd.get("properties", {}),
                metadata=nd.get("metadata", {}),
            ))
        for ed in data.get("edges", []):
            graph.add_edge(IntentGraphEdge(
                edge_id=ed["edge_id"],
                source=ed["source"],
                target=ed["target"],
                edge_type=ed["edge_type"],
                properties=ed.get("properties", {}),
                metadata=ed.get("metadata", {}),
            ))
        return graph


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _make_node_ref(node_type: str, node_id: str) -> str:
    """Create an ai:// object reference for a graph node."""
    # Use a pseudo-kind for intent graph nodes; 'intent_graph' may not be in valid kinds.
    # We'll simply use 'intent://<node_type>/<node_id>' as a custom scheme that is not
    # strictly validated by object_ref but fits the ai:// pattern; for internal use only.
    # Keep it consistent: ai://intent/<node_id>? No simpler: just a string.
    return f"ai://intent/{node_type}/{node_id}"


# ---------------------------------------------------------------------------
# IntentCompiler
# ---------------------------------------------------------------------------


class IntentCompiler:
    """
    Compiler that transforms a Mission into a typed intent graph.

    The resulting graph contains nodes for the mission, each goal,
    constraints, resources, stop conditions, approval policy, risk tolerance,
    and optionally proof requirements. Edges represent structural relationships.

    The compiler models state transitions: the graph's nodes have an initial
    state 'defined', and edges can be annotated with transition triggers.

    Where authority, money, side effects, memory, or cross-peer communication
    appear, explicit policy/capability/proof inputs are required. The compiler
    extracts them from the mission definition and records them in node
    properties.
    """

    @staticmethod
    def compile(mission: Mission) -> IntentGraph:
        """
        Compile a Mission into an IntentGraph.

        Args:
            mission: A fully defined Mission with at least a name and owner.

        Returns:
            An IntentGraph with typed nodes and edges.

        Raises:
            InvalidMissionError: If the mission is missing required fields.
        """
        if not mission.mission_id:
            raise InvalidMissionError("Mission must have a mission_id")
        if not mission.name.strip():
            raise InvalidMissionError("Mission must have a non-empty name")
        if not mission.owner.strip():
            raise InvalidMissionError("Mission must have an owner")

        graph = IntentGraph(metadata={"mission_id": mission.mission_id})

        # ---- 1. Mission node ----
        mission_node = IntentGraphNode(
            node_id=_generate_id(),
            node_type="mission",
            label=mission.name,
            properties={
                "mission_id": mission.mission_id,
                "owner": mission.owner,
                "status": mission.status,
                "description": mission.description,
            },
        )
        graph.add_node(mission_node)
        mission_node_id = mission_node.node_id

        # ---- 2. Goals ----
        goal_node_ids: List[str] = []
        for goal in mission.goals:
            goal_node = IntentGraphNode(
                node_id=_generate_id(),
                node_type="goal",
                label=goal.description,
                properties={
                    "goal_id": goal.goal_id,
                    "priority": goal.priority,
                    "success_criteria": goal.success_criteria,
                },
            )
            graph.add_node(goal_node)
            goal_node_ids.append(goal_node.node_id)
            # Edge: mission contains goal
            graph.add_edge(IntentGraphEdge(
                edge_id=_generate_id(),
                source=mission_node_id,
                target=goal_node.node_id,
                edge_type="contains",
            ))

        # ---- 3. Constraints ----
        for constraint in mission.constraints:
            constr_node = IntentGraphNode(
                node_id=_generate_id(),
                node_type="constraint",
                label=constraint.constraint_type,
                properties={
                    "constraint_id": constraint.constraint_id,
                    "config": constraint.config,
                    "enabled": constraint.enabled,
                    "description": constraint.description,
                },
            )
            graph.add_node(constr_node)
            # Edge: constraint constrains mission
            graph.add_edge(IntentGraphEdge(
                edge_id=_generate_id(),
                source=constr_node.node_id,
                target=mission_node_id,
                edge_type="constrains",
            ))

        # ---- 4. Resources ----
        for resource in mission.resources:
            res_node = IntentGraphNode(
                node_id=_generate_id(),
                node_type="resource",
                label=resource.resource_type,
                properties={
                    "resource_type": resource.resource_type,
                    "amount": resource.amount,
                    "unit": resource.unit,
                    "is_hard_limit": resource.is_hard_limit,
                },
            )
            graph.add_node(res_node)
            # Edge: mission requires resource
            graph.add_edge(IntentGraphEdge(
                edge_id=_generate_id(),
                source=mission_node_id,
                target=res_node.node_id,
                edge_type="requires",
            ))

        # ---- 5. Stop conditions ----
        for sc in mission.stop_conditions:
            stop_node = IntentGraphNode(
                node_id=_generate_id(),
                node_type="stop_condition",
                label=sc.stop_type,
                properties={
                    "stop_id": sc.stop_id,
                    "stop_type": sc.stop_type,
                    "target": sc.target,
                    "threshold": sc.threshold,
                    "description": sc.description,
                },
            )
            graph.add_node(stop_node)
            # Edge: stop condition applies to mission
            graph.add_edge(IntentGraphEdge(
                edge_id=_generate_id(),
                source=stop_node.node_id,
                target=mission_node_id,
                edge_type="applies_to",
            ))

        # ---- 6. Approval policy ----
        if mission.approval_policy:
            ap_node = IntentGraphNode(
                node_id=_generate_id(),
                node_type="approval_policy",
                label="approval_policy",
                properties=mission.approval_policy.__dict__ if hasattr(mission.approval_policy, '__dict__') else {
                    "require_approval_for_start": True,
                    "require_approval_for_complete": False,
                    "require_approval_for_fail": False,
                    "require_approval_for_cancel": True,
                    "require_approval_for_pause": False,
                },
            )
            graph.add_node(ap_node)
            # Edge: policy governs mission
            graph.add_edge(IntentGraphEdge(
                edge_id=_generate_id(),
                source=ap_node.node_id,
                target=mission_node_id,
                edge_type="governs",
            ))

        # ---- 7. Risk tolerance ----
        if mission.risk_tolerance:
            rt_node = IntentGraphNode(
                node_id=_generate_id(),
                node_type="risk_tolerance",
                label="risk_tolerance",
                properties={
                    "max_overall_score": mission.risk_tolerance.max_overall_score,
                    "per_category_max": mission.risk_tolerance.per_category_max,
                    "require_rollback_plan": mission.risk_tolerance.require_rollback_plan,
                },
            )
            graph.add_node(rt_node)
            # Edge: risk tolerance governs mission
            graph.add_edge(IntentGraphEdge(
                edge_id=_generate_id(),
                source=rt_node.node_id,
                target=mission_node_id,
                edge_type="governs",
            ))

        # ---- 8. Proof nodes (derived from constraints that need verification) ----
        proof_nodes = _generate_proof_nodes(mission)
        for pn in proof_nodes:
            graph.add_node(pn)
            # A proof may be required by a goal or the mission; we connect proof -> mission
            graph.add_edge(IntentGraphEdge(
                edge_id=_generate_id(),
                source=pn.node_id,
                target=mission_node_id,
                edge_type="requires",
            ))

        return graph


def _generate_proof_nodes(mission: Mission) -> List[IntentGraphNode]:
    """
    Create proof nodes for constraints that require proof.

    A constraint of type 'require_capability' or 'deny_risk_above' is
    mapped to a proof requirement node. In a full implementation this would
    reference a verifier. Here we create a placeholder proof node.

    Returns:
        List of IntentGraphNode objects of type 'proof'.
    """
    proof_nodes: List[IntentGraphNode] = []
    for constraint in mission.constraints:
        if not constraint.enabled:
            continue
        ctype = constraint.constraint_type
        if ctype in ("require_capability", "deny_risk_above"):
            proof_node = IntentGraphNode(
                node_id=_generate_id(),
                node_type="proof",
                label=f"Proof: {ctype}",
                properties={
                    "claim": f"Constraint {constraint.constraint_id}: {ctype}",
                    "constraint_ref": constraint.constraint_id,
                    "verifier_required": True,
                },
            )
            proof_nodes.append(proof_node)
    return proof_nodes
