"""
Ownership and Accountability Graph.

Links principals, delegates, instruments, verifiers, policies, approvals,
and side effects into a directed, queryable graph.  Every mutation that
involves authority, money, side effects, memory, or cross-peer communication
requires an explicit policy/capability/proof input.  State transitions are
explicit and replayable.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, Dict, Iterable, List, Mapping, Optional, Set, Tuple, Union


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

GRAPH_SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class OwnershipGraphError(Exception):
    """Base exception for ownership & accountability graph errors."""
    pass


class NodeAlreadyExistsError(OwnershipGraphError):
    """Raised when adding a node with an existing id."""

    def __init__(self, node_id: str) -> None:
        super().__init__(f"Node with id {node_id!r} already exists")
        self.node_id = node_id


class NodeNotFoundError(OwnershipGraphError):
    """Raised when a referenced node does not exist."""

    def __init__(self, node_id: str) -> None:
        super().__init__(f"Node with id {node_id!r} not found")
        self.node_id = node_id


class EdgeAlreadyExistsError(OwnershipGraphError):
    """Raised when adding an edge that already exists."""

    def __init__(self, edge_id: str) -> None:
        super().__init__(f"Edge with id {edge_id!r} already exists")
        self.edge_id = edge_id


class EdgeNotFoundError(OwnershipGraphError):
    """Raised when a referenced edge does not exist."""

    def __init__(self, edge_id: str) -> None:
        super().__init__(f"Edge with id {edge_id!r} not found")
        self.edge_id = edge_id


class InvalidNodeTypeError(OwnershipGraphError):
    """Raised when an invalid node type is used."""

    def __init__(self, node_type: str) -> None:
        super().__init__(f"Invalid node type: {node_type!r}")
        self.node_type = node_type


class InvalidEdgeTypeError(OwnershipGraphError):
    """Raised when an invalid edge type is used."""

    def __init__(self, edge_type: str) -> None:
        super().__init__(f"Invalid edge type: {edge_type!r}")
        self.edge_type = edge_type


class InvalidStateTransitionError(OwnershipGraphError):
    """Raised when a state transition is invalid."""

    def __init__(self, current: str, target: str) -> None:
        super().__init__(f"Cannot transition from {current!r} to {target!r}")
        self.current = current
        self.target = target


class PolicyDeniedError(OwnershipGraphError):
    """Raised when a policy/capability/proof check fails."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"Policy denied: {reason}")
        self.reason = reason


class CircularReferenceError(OwnershipGraphError):
    """Raised when an operation would create a circular reference."""

    def __init__(self, detail: str) -> None:
        super().__init__(f"Circular reference detected: {detail}")
        self.detail = detail


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class NodeType(Enum):
    PRINCIPAL = "principal"
    DELEGATE = "delegate"
    INSTRUMENT = "instrument"
    VERIFIER = "verifier"
    POLICY = "policy"
    APPROVAL = "approval"
    SIDE_EFFECT = "side_effect"


class EdgeType(Enum):
    OWNS = "owns"                     # principal -> instrument
    DELEGATES_TO = "delegates_to"     # principal -> delegate (or principal->principal)
    EXECUTES = "executes"            # principal/delegate -> instrument
    VERIFIES = "verifies"             # verifier -> instrument / policy
    ENFORCES = "enforces"             # policy -> instrument / side_effect
    APPROVES = "approves"             # approval -> instrument / side_effect / execution
    CAUSES = "causes"                 # instrument -> side_effect
    REFERENCES = "references"         # general relationship


class NodeState(Enum):
    ACTIVE = "active"
    INACTIVE = "inactive"
    REVOKED = "revoked"


class EdgeState(Enum):
    ACTIVE = "active"
    REVOKED = "revoked"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_NODE_TRANSITIONS: Dict[NodeState, Set[NodeState]] = {
    NodeState.ACTIVE: {NodeState.INACTIVE, NodeState.REVOKED},
    NodeState.INACTIVE: {NodeState.ACTIVE, NodeState.REVOKED},
    NodeState.REVOKED: set(),
}

_EDGE_TRANSITIONS: Dict[EdgeState, Set[EdgeState]] = {
    EdgeState.ACTIVE: {EdgeState.REVOKED},
    EdgeState.REVOKED: set(),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id(prefix: str = "") -> str:
    return f"{prefix}{uuid.uuid4().hex[:12]}"


@dataclass
class GraphNode:
    """A node in the ownership & accountability graph."""
    node_id: str
    node_type: NodeType
    label: str
    state: NodeState = NodeState.ACTIVE
    properties: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def transition_state(self, new_state: NodeState) -> None:
        allowed = _NODE_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidStateTransitionError(self.state.value, new_state.value)
        self.state = new_state
        self.updated_at = _now_iso()


@dataclass
class GraphEdge:
    """A directed edge connecting two nodes."""
    edge_id: str
    edge_type: EdgeType
    from_node: str
    to_node: str
    state: EdgeState = EdgeState.ACTIVE
    authority_ref: str = ""  # ai://reference for policy/capability/proof that authorized this edge
    weight: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def transition_state(self, new_state: EdgeState) -> None:
        allowed = _EDGE_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidStateTransitionError(self.state.value, new_state.value)
        self.state = new_state
        self.updated_at = _now_iso()


# ---------------------------------------------------------------------------
# OwnershipAndAccountabilityGraph
# ---------------------------------------------------------------------------


class OwnershipAndAccountabilityGraph:
    """
    Directed graph linking principals, delegates, instruments, verifiers,
    policies, approvals, and side effects.

    Every mutation that changes authority, side effects, or policy enforcement
    requires an explicit authority_ref (policy/capability/proof reference).
    """

    def __init__(self, graph_id: Optional[str] = None) -> None:
        self.graph_id = graph_id or _generate_id("graph_")
        self._nodes: Dict[str, GraphNode] = {}
        self._edges: Dict[str, GraphEdge] = {}
        self._created_at = _now_iso()

    # ------------------------------------------------------------------
    # Node management
    # ------------------------------------------------------------------

    def add_node(
        self,
        node_type: Union[NodeType, str],
        label: str,
        node_id: Optional[str] = None,
        properties: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        *,
        authority_ref: str = "",
    ) -> GraphNode:
        """Add a new node. Requires authority_ref for authority-bearing node types."""
        if isinstance(node_type, str):
            try:
                node_type = NodeType(node_type.lower())
            except ValueError:
                raise InvalidNodeTypeError(node_type)

        # Authority check for authority-sensitive types
        if node_type in (NodeType.PRINCIPAL, NodeType.POLICY, NodeType.APPROVAL) and not authority_ref:
            raise PolicyDeniedError(
                f"Adding node of type {node_type.value} requires an authority_ref"
            )

        nid = node_id or _generate_id(f"{node_type.value}_")
        if nid in self._nodes:
            raise NodeAlreadyExistsError(nid)

        node = GraphNode(
            node_id=nid,
            node_type=node_type,
            label=label,
            properties=properties or {},
            metadata=metadata or {},
        )
        self._nodes[nid] = node
        return node

    def get_node(self, node_id: str) -> GraphNode:
        """Retrieve a node by id. Raises NodeNotFoundError if missing."""
        if node_id not in self._nodes:
            raise NodeNotFoundError(node_id)
        return self._nodes[node_id]

    def list_nodes(
        self,
        node_type: Optional[Union[NodeType, str]] = None,
        state: Optional[Union[NodeState, str]] = None,
    ) -> List[GraphNode]:
        """List nodes, optionally filtered by type and/or state."""
        result: List[GraphNode] = []
        for node in self._nodes.values():
            if node_type is not None:
                if isinstance(node_type, str):
                    node_type = NodeType(node_type.lower())
                if node.node_type != node_type:
                    continue
            if state is not None:
                if isinstance(state, str):
                    state = NodeState(state.lower())
                if node.state != state:
                    continue
            result.append(node)
        return result

    def update_node_state(
        self,
        node_id: str,
        new_state: Union[NodeState, str],
        *,
        authority_ref: str = "",
    ) -> GraphNode:
        """Transition a node to a new state. Requires authority_ref."""
        if not authority_ref:
            raise PolicyDeniedError("State transition requires an authority_ref")
        node = self.get_node(node_id)
        if isinstance(new_state, str):
            new_state = NodeState(new_state.lower())
        node.transition_state(new_state)
        return node

    # ------------------------------------------------------------------
    # Edge management
    # ------------------------------------------------------------------

    def add_edge(
        self,
        edge_type: Union[EdgeType, str],
        from_node: str,
        to_node: str,
        *,
        edge_id: Optional[str] = None,
        authority_ref: str = "",
        weight: float = 1.0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> GraphEdge:
        """Add a directed edge. Requires authority_ref for authority-related edges."""
        if isinstance(edge_type, str):
            try:
                edge_type = EdgeType(edge_type.lower())
            except ValueError:
                raise InvalidEdgeTypeError(edge_type)

        # Ensure nodes exist
        self.get_node(from_node)
        self.get_node(to_node)

        # Authority check for edges that imply authority or side effects
        authority_required_types = {
            EdgeType.OWNS,
            EdgeType.DELEGATES_TO,
            EdgeType.EXECUTES,
            EdgeType.ENFORCES,
            EdgeType.APPROVES,
            EdgeType.CAUSES,
        }
        if edge_type in authority_required_types and not authority_ref:
            raise PolicyDeniedError(
                f"Adding edge of type {edge_type.value} requires an authority_ref"
            )

        eid = edge_id or _generate_id("edge_")
        if eid in self._edges:
            raise EdgeAlreadyExistsError(eid)

        edge = GraphEdge(
            edge_id=eid,
            edge_type=edge_type,
            from_node=from_node,
            to_node=to_node,
            authority_ref=authority_ref,
            weight=weight,
            metadata=metadata or {},
        )
        self._edges[eid] = edge
        return edge

    def get_edge(self, edge_id: str) -> GraphEdge:
        """Retrieve an edge by id. Raises EdgeNotFoundError if missing."""
        if edge_id not in self._edges:
            raise EdgeNotFoundError(edge_id)
        return self._edges[edge_id]

    def list_edges(
        self,
        edge_type: Optional[Union[EdgeType, str]] = None,
        from_node: Optional[str] = None,
        to_node: Optional[str] = None,
        state: Optional[Union[EdgeState, str]] = None,
    ) -> List[GraphEdge]:
        """List edges with optional filters."""
        result: List[GraphEdge] = []
        for edge in self._edges.values():
            if edge_type is not None:
                if isinstance(edge_type, str):
                    edge_type = EdgeType(edge_type.lower())
                if edge.edge_type != edge_type:
                    continue
            if from_node is not None and edge.from_node != from_node:
                continue
            if to_node is not None and edge.to_node != to_node:
                continue
            if state is not None:
                if isinstance(state, str):
                    state = EdgeState(state.lower())
                if edge.state != state:
                    continue
            result.append(edge)
        return result

    def update_edge_state(
        self,
        edge_id: str,
        new_state: Union[EdgeState, str],
        *,
        authority_ref: str = "",
    ) -> GraphEdge:
        """Transition an edge to a new state. Requires authority_ref."""
        if not authority_ref:
            raise PolicyDeniedError("State transition requires an authority_ref")
        edge = self.get_edge(edge_id)
        if isinstance(new_state, str):
            new_state = EdgeState(new_state.lower())
        edge.transition_state(new_state)
        return edge

    # ------------------------------------------------------------------
    # Query and traversal helpers
    # ------------------------------------------------------------------

    def get_outgoing_edges(
        self,
        node_id: str,
        edge_type: Optional[Union[EdgeType, str]] = None,
    ) -> List[GraphEdge]:
        """Return all active outgoing edges from a node, optionally filtered by type."""
        return [
            e for e in self._edges.values()
            if e.from_node == node_id and e.state == EdgeState.ACTIVE
            and (edge_type is None or e.edge_type == (EdgeType(edge_type.lower()) if isinstance(edge_type, str) else edge_type))
        ]

    def get_incoming_edges(
        self,
        node_id: str,
        edge_type: Optional[Union[EdgeType, str]] = None,
    ) -> List[GraphEdge]:
        """Return all active incoming edges to a node, optionally filtered by type."""
        return [
            e for e in self._edges.values()
            if e.to_node == node_id and e.state == EdgeState.ACTIVE
            and (edge_type is None or e.edge_type == (EdgeType(edge_type.lower()) if isinstance(edge_type, str) else edge_type))
        ]

    def accountability_chain(
        self,
        start_node: str,
        edge_types: Optional[List[Union[EdgeType, str]]] = None,
    ) -> List[GraphEdge]:
        """
        Compute the forward accountability chain from a start node.

        Follows edges of the given types (default: OWNS, DELEGATES_TO, EXECUTES,
        ENFORCES, APPROVES) in breadth-first order, stopping at cycles.
        Returns a list of unique edges in the chain.
        """
        if edge_types is None:
            edge_types = [
                EdgeType.OWNS,
                EdgeType.DELEGATES_TO,
                EdgeType.EXECUTES,
                EdgeType.ENFORCES,
                EdgeType.APPROVES,
            ]
        targets = [
            (EdgeType(et.lower()) if isinstance(et, str) else et)
            for et in edge_types
        ]

        visited_nodes: Set[str] = set()
        visited_edges: Dict[str, GraphEdge] = {}
        frontier = [start_node]

        while frontier:
            current = frontier.pop(0)
            if current in visited_nodes:
                continue
            visited_nodes.add(current)
            for edge in self.get_outgoing_edges(current):
                if edge.edge_type in targets and edge.edge_id not in visited_edges:
                    visited_edges[edge.edge_id] = edge
                    if edge.to_node not in visited_nodes:
                        frontier.append(edge.to_node)

        return list(visited_edges.values())

    def resolve_side_effects(
        self,
        instrument_node_id: str,
    ) -> List[GraphEdge]:
        """
        Find all side effects caused by an instrument.
        Follows CAUSES edges recursively, stopping at cycles.
        """
        visited: Set[str] = set()
        result: List[GraphEdge] = []
        stack = [instrument_node_id]

        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            for edge in self.get_outgoing_edges(current, EdgeType.CAUSES):
                result.append(edge)
                stack.append(edge.to_node)
        return result

    def verify_edge(
        self,
        edge_id: str,
        proof_refs: List[str],
    ) -> bool:
        """
        Mark an edge as verified if the provided proof refs satisfy the authority_ref.

        (Currently a simple existence check; later waves can integrate with
        proof model or verifier mesh.)
        """
        edge = self.get_edge(edge_id)
        if not edge.authority_ref:
            return False
        # Stub verification: proof_refs must contain a matching reference
        return edge.authority_ref in proof_refs

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the graph to a JSON-compatible dictionary."""
        return {
            "graph_id": self.graph_id,
            "schema_version": GRAPH_SCHEMA_VERSION,
            "created_at": self._created_at,
            "exported_at": _now_iso(),
            "nodes": {
                nid: {
                    "node_id": node.node_id,
                    "node_type": node.node_type.value,
                    "label": node.label,
                    "state": node.state.value,
                    "properties": node.properties,
                    "metadata": node.metadata,
                    "created_at": node.created_at,
                    "updated_at": node.updated_at,
                }
                for nid, node in self._nodes.items()
            },
            "edges": {
                eid: {
                    "edge_id": edge.edge_id,
                    "edge_type": edge.edge_type.value,
                    "from_node": edge.from_node,
                    "to_node": edge.to_node,
                    "state": edge.state.value,
                    "authority_ref": edge.authority_ref,
                    "weight": edge.weight,
                    "metadata": edge.metadata,
                    "created_at": edge.created_at,
                    "updated_at": edge.updated_at,
                }
                for eid, edge in self._edges.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> OwnershipAndAccountabilityGraph:
        """Deserialise from a dictionary."""
        graph = cls(graph_id=data.get("graph_id"))
        for nid, ndata in data.get("nodes", {}).items():
            node = GraphNode(
                node_id=ndata["node_id"],
                node_type=NodeType(ndata["node_type"]),
                label=ndata["label"],
                state=NodeState(ndata.get("state", "active")),
                properties=ndata.get("properties", {}),
                metadata=ndata.get("metadata", {}),
                created_at=ndata.get("created_at", ""),
                updated_at=ndata.get("updated_at", ""),
            )
            graph._nodes[nid] = node
        for eid, edata in data.get("edges", {}).items():
            edge = GraphEdge(
                edge_id=edata["edge_id"],
                edge_type=EdgeType(edata["edge_type"]),
                from_node=edata["from_node"],
                to_node=edata["to_node"],
                state=EdgeState(edata.get("state", "active")),
                authority_ref=edata.get("authority_ref", ""),
                weight=edata.get("weight", 1.0),
                metadata=edata.get("metadata", {}),
                created_at=edata.get("created_at", ""),
                updated_at=edata.get("updated_at", ""),
            )
            graph._edges[eid] = edge
        return graph

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, json_str: str) -> OwnershipAndAccountabilityGraph:
        """Deserialize from a JSON string."""
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# Pre-built queries (convenience)
# ---------------------------------------------------------------------------


def get_all_principals(graph: OwnershipAndAccountabilityGraph) -> List[GraphNode]:
    """Return all principal nodes (active)."""
    return graph.list_nodes(node_type=NodeType.PRINCIPAL, state=NodeState.ACTIVE)


def get_instruments_of_principal(
    graph: OwnershipAndAccountabilityGraph,
    principal_id: str,
) -> List[GraphNode]:
    """Return all instruments owned by a principal."""
    edges = graph.get_outgoing_edges(principal_id, EdgeType.OWNS)
    return [graph.get_node(e.to_node) for e in edges]


def get_verifiers_of_instrument(
    graph: OwnershipAndAccountabilityGraph,
    instrument_id: str,
) -> List[GraphNode]:
    """Return all verifiers linked to an instrument (via VERIFIES edges)."""
    edges = graph.get_outgoing_edges(instrument_id, EdgeType.VERIFIES)
    return [graph.get_node(e.to_node) for e in edges]


def get_policies_enforcing_instrument(
    graph: OwnershipAndAccountabilityGraph,
    instrument_id: str,
) -> List[GraphNode]:
    """Return all policy nodes that enforce an instrument (ENFORCES edge)."""
    incoming = graph.get_incoming_edges(instrument_id, EdgeType.ENFORCES)
    return [graph.get_node(e.from_node) for e in incoming]


def get_approvals_required(
    graph: OwnershipAndAccountabilityGraph,
    instrument_id: str,
) -> List[GraphNode]:
    """Return all approval nodes that approve an instrument (APPROVES edge)."""
    incoming = graph.get_incoming_edges(instrument_id, EdgeType.APPROVES)
    return [graph.get_node(e.from_node) for e in incoming]
