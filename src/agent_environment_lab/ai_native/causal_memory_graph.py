"""
CausalMemoryGraph: bounded slice of the AI-native substrate for memory and self-improvement.

Represents observations, beliefs, procedures, preferences, failures, and outcomes
with provenance. Enables later waves to inspect, replay, or verify state transitions.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CausalMemoryGraphError(Exception):
    """Base exception for causal memory graph errors."""
    pass


class InvalidNodeError(CausalMemoryGraphError):
    """Raised when a node is invalid."""
    pass


class InvalidEdgeError(CausalMemoryGraphError):
    """Raised when an edge is invalid."""
    pass


class ProvenanceError(CausalMemoryGraphError):
    """Raised when provenance is missing or invalid."""
    pass


# ---------------------------------------------------------------------------
# Node types
# ---------------------------------------------------------------------------


class NodeType(str, Enum):
    """Types of nodes in the causal memory graph."""
    OBSERVATION = "observation"
    BELIEF = "belief"
    PROCEDURE = "procedure"
    PREFERENCE = "preference"
    FAILURE = "failure"
    OUTCOME = "outcome"


class EdgeType(str, Enum):
    """Types of edges in the causal memory graph."""
    CAUSES = "causes"
    LEADS_TO = "leads_to"
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    DERIVED_FROM = "derived_from"
    INSTANCE_OF = "instance_of"


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Provenance:
    """Provenance metadata for a node or edge."""
    source: str  # e.g., "causal_ledger", "human_input", "inference"
    event_id: str  # causal event id that produced this
    actor_id: str  # who/what produced this
    authority_ref: str  # authority under which this was produced
    timestamp: str = ""  # ISO timestamp, auto-filled if empty
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.timestamp:
            object.__setattr__(self, "timestamp", _now_iso())
        if not self.source:
            raise ValueError("source is required")
        if not self.event_id:
            raise ValueError("event_id is required")
        if not self.actor_id:
            raise ValueError("actor_id is required")
        if not self.authority_ref:
            raise ValueError("authority_ref is required")


# ---------------------------------------------------------------------------
# Nodes
# ---------------------------------------------------------------------------


@dataclass
class MemoryNode:
    """A node in the causal memory graph."""
    node_id: str
    node_type: NodeType
    label: str
    content: Dict[str, Any]
    provenance: Provenance
    confidence: float = 1.0  # 0.0 to 1.0
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node_id:
            raise InvalidNodeError("node_id is required")
        if not self.label:
            raise InvalidNodeError("label is required")
        if not self.created_at:
            self.created_at = _now_iso()
        if not 0.0 <= self.confidence <= 1.0:
            raise InvalidNodeError("confidence must be between 0.0 and 1.0")


# ---------------------------------------------------------------------------
# Edges
# ---------------------------------------------------------------------------


@dataclass
class MemoryEdge:
    """A directed edge between two memory nodes."""
    edge_id: str
    source_id: str
    target_id: str
    edge_type: EdgeType
    provenance: Provenance
    weight: float = 1.0  # strength of the relationship
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.edge_id:
            raise InvalidEdgeError("edge_id is required")
        if not self.source_id:
            raise InvalidEdgeError("source_id is required")
        if not self.target_id:
            raise InvalidEdgeError("target_id is required")
        if not self.created_at:
            self.created_at = _now_iso()
        if not 0.0 <= self.weight <= 1.0:
            raise InvalidEdgeError("weight must be between 0.0 and 1.0")


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


class CausalMemoryGraph:
    """
    A bounded slice of the AI-native substrate for memory and self-improvement.

    Represents observations, beliefs, procedures, preferences, failures, and outcomes
    with provenance. Supports inspection, replay, and verification of state transitions.
    """

    def __init__(self) -> None:
        self._nodes: Dict[str, MemoryNode] = {}
        self._edges: Dict[str, MemoryEdge] = {}
        self._outgoing: Dict[str, Set[str]] = {}  # source_id -> set of edge_ids
        self._incoming: Dict[str, Set[str]] = {}  # target_id -> set of edge_ids

    # -----------------------------------------------------------------------
    # Node operations
    # -----------------------------------------------------------------------

    def add_node(
        self,
        node_type: NodeType,
        label: str,
        content: Dict[str, Any],
        provenance: Provenance,
        confidence: float = 1.0,
        node_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryNode:
        """Add a new memory node to the graph.

        Args:
            node_type: Type of the node.
            label: Human-readable label.
            content: Arbitrary content dict.
            provenance: Provenance metadata.
            confidence: Confidence score (0.0 to 1.0).
            node_id: Optional explicit node ID (auto-generated if not provided).
            metadata: Optional metadata dict.

        Returns:
            The newly created MemoryNode.

        Raises:
            InvalidNodeError: If node parameters are invalid.
            ProvenanceError: If provenance is missing.
        """
        if not provenance:
            raise ProvenanceError("provenance is required")
        if node_id is None:
            node_id = _generate_id()
        node = MemoryNode(
            node_id=node_id,
            node_type=node_type,
            label=label,
            content=content,
            provenance=provenance,
            confidence=confidence,
            metadata=metadata or {},
        )
        self._nodes[node.node_id] = node
        self._outgoing.setdefault(node.node_id, set())
        self._incoming.setdefault(node.node_id, set())
        return node

    def get_node(self, node_id: str) -> Optional[MemoryNode]:
        """Retrieve a node by its ID."""
        return self._nodes.get(node_id)

    def require_node(self, node_id: str) -> MemoryNode:
        """Retrieve a node or raise KeyError."""
        node = self.get_node(node_id)
        if node is None:
            raise KeyError(f"Node '{node_id}' not found")
        return node

    def remove_node(self, node_id: str) -> None:
        """Remove a node and all its incident edges.

        Raises KeyError if the node does not exist.
        """
        if node_id not in self._nodes:
            raise KeyError(f"Node '{node_id}' not found")
        # Remove all incident edges
        edge_ids_to_remove = list(
            self._outgoing.get(node_id, set()) | self._incoming.get(node_id, set())
        )
        for edge_id in edge_ids_to_remove:
            self._remove_edge_internal(edge_id)
        del self._nodes[node_id]
        self._outgoing.pop(node_id, None)
        self._incoming.pop(node_id, None)

    def list_nodes(
        self,
        node_type: Optional[NodeType] = None,
    ) -> List[MemoryNode]:
        """List all nodes, optionally filtered by type."""
        if node_type is None:
            return list(self._nodes.values())
        return [n for n in self._nodes.values() if n.node_type == node_type]

    def node_count(self) -> int:
        """Return the total number of nodes."""
        return len(self._nodes)

    # -----------------------------------------------------------------------
    # Edge operations
    # -----------------------------------------------------------------------

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType,
        provenance: Provenance,
        weight: float = 1.0,
        edge_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryEdge:
        """Add a directed edge between two nodes.

        Args:
            source_id: ID of the source node.
            target_id: ID of the target node.
            edge_type: Type of the edge.
            provenance: Provenance metadata.
            weight: Edge weight (0.0 to 1.0).
            edge_id: Optional explicit edge ID (auto-generated if not provided).
            metadata: Optional metadata dict.

        Returns:
            The newly created MemoryEdge.

        Raises:
            InvalidEdgeError: If edge parameters are invalid.
            ProvenanceError: If provenance is missing.
            KeyError: If source or target node does not exist.
        """
        if not provenance:
            raise ProvenanceError("provenance is required")
        if source_id not in self._nodes:
            raise KeyError(f"Source node '{source_id}' not found")
        if target_id not in self._nodes:
            raise KeyError(f"Target node '{target_id}' not found")
        if edge_id is None:
            edge_id = _generate_id()
        edge = MemoryEdge(
            edge_id=edge_id,
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            provenance=provenance,
            weight=weight,
            metadata=metadata or {},
        )
        self._edges[edge.edge_id] = edge
        self._outgoing.setdefault(source_id, set()).add(edge.edge_id)
        self._incoming.setdefault(target_id, set()).add(edge.edge_id)
        return edge

    def get_edge(self, edge_id: str) -> Optional[MemoryEdge]:
        """Retrieve an edge by its ID."""
        return self._edges.get(edge_id)

    def require_edge(self, edge_id: str) -> MemoryEdge:
        """Retrieve an edge or raise KeyError."""
        edge = self.get_edge(edge_id)
        if edge is None:
            raise KeyError(f"Edge '{edge_id}' not found")
        return edge

    def remove_edge(self, edge_id: str) -> None:
        """Remove an edge.

        Raises KeyError if the edge does not exist.
        """
        self._remove_edge_internal(edge_id)

    def _remove_edge_internal(self, edge_id: str) -> None:
        edge = self._edges.get(edge_id)
        if edge is None:
            raise KeyError(f"Edge '{edge_id}' not found")
        self._outgoing.get(edge.source_id, set()).discard(edge_id)
        self._incoming.get(edge.target_id, set()).discard(edge_id)
        del self._edges[edge_id]

    def list_edges(
        self,
        edge_type: Optional[EdgeType] = None,
        source_id: Optional[str] = None,
        target_id: Optional[str] = None,
    ) -> List[MemoryEdge]:
        """List edges with optional filters."""
        result = list(self._edges.values())
        if edge_type is not None:
            result = [e for e in result if e.edge_type == edge_type]
        if source_id is not None:
            result = [e for e in result if e.source_id == source_id]
        if target_id is not None:
            result = [e for e in result if e.target_id == target_id]
        return result

    def edges_from(self, node_id: str) -> List[MemoryEdge]:
        """Return all outgoing edges from a node."""
        edge_ids = self._outgoing.get(node_id, set())
        return [self._edges[eid] for eid in edge_ids if eid in self._edges]

    def edges_to(self, node_id: str) -> List[MemoryEdge]:
        """Return all incoming edges to a node."""
        edge_ids = self._incoming.get(node_id, set())
        return [self._edges[eid] for eid in edge_ids if eid in self._edges]

    def edge_count(self) -> int:
        """Return the total number of edges."""
        return len(self._edges)

    # -----------------------------------------------------------------------
    # Query operations
    # -----------------------------------------------------------------------

    def find_path(
        self,
        source_id: str,
        target_id: str,
        max_depth: int = 10,
    ) -> List[List[MemoryEdge]]:
        """Find all paths between two nodes up to max_depth.

        Uses BFS to find all simple paths.

        Args:
            source_id: Starting node ID.
            target_id: Target node ID.
            max_depth: Maximum path length.

        Returns:
            List of paths, where each path is a list of MemoryEdges.
        """
        if source_id not in self._nodes:
            raise KeyError(f"Source node '{source_id}' not found")
        if target_id not in self._nodes:
            raise KeyError(f"Target node '{target_id}' not found")
        if source_id == target_id:
            return [[]]

        paths: List[List[MemoryEdge]] = []
        visited: Set[str] = {source_id}

        def _dfs(current_id: str, path: List[MemoryEdge]) -> None:
            if len(path) > max_depth:
                return
            if current_id == target_id:
                paths.append(list(path))
                return
            for edge in self.edges_from(current_id):
                if edge.target_id not in visited:
                    visited.add(edge.target_id)
                    path.append(edge)
                    _dfs(edge.target_id, path)
                    path.pop()
                    visited.discard(edge.target_id)

        _dfs(source_id, [])
        return paths

    def subgraph_for_node(self, node_id: str, depth: int = 1) -> CausalMemoryGraph:
        """Extract a subgraph centered on a node up to a given depth.

        Args:
            node_id: Center node ID.
            depth: How many hops outward to include.

        Returns:
            A new CausalMemoryGraph containing the subgraph.
        """
        if node_id not in self._nodes:
            raise KeyError(f"Node '{node_id}' not found")

        sub = CausalMemoryGraph()
        included_nodes: Set[str] = {node_id}
        frontier: Set[str] = {node_id}

        for _ in range(depth):
            next_frontier: Set[str] = set()
            for nid in frontier:
                for edge in self.edges_from(nid):
                    if edge.target_id not in included_nodes:
                        included_nodes.add(edge.target_id)
                        next_frontier.add(edge.target_id)
                for edge in self.edges_to(nid):
                    if edge.source_id not in included_nodes:
                        included_nodes.add(edge.source_id)
                        next_frontier.add(edge.source_id)
            frontier = next_frontier

        # Add nodes
        for nid in included_nodes:
            node = self._nodes[nid]
            sub.add_node(
                node_type=node.node_type,
                label=node.label,
                content=dict(node.content),
                provenance=node.provenance,
                confidence=node.confidence,
                node_id=node.node_id,
                metadata=dict(node.metadata),
            )

        # Add edges between included nodes
        for edge in self._edges.values():
            if edge.source_id in included_nodes and edge.target_id in included_nodes:
                sub.add_edge(
                    source_id=edge.source_id,
                    target_id=edge.target_id,
                    edge_type=edge.edge_type,
                    provenance=edge.provenance,
                    weight=edge.weight,
                    edge_id=edge.edge_id,
                    metadata=dict(edge.metadata),
                )

        return sub

    # -----------------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the graph to a JSON-compatible dict."""
        return {
            "nodes": {
                nid: {
                    "node_id": node.node_id,
                    "node_type": node.node_type.value,
                    "label": node.label,
                    "content": node.content,
                    "provenance": {
                        "source": node.provenance.source,
                        "event_id": node.provenance.event_id,
                        "actor_id": node.provenance.actor_id,
                        "authority_ref": node.provenance.authority_ref,
                        "timestamp": node.provenance.timestamp,
                        "metadata": node.provenance.metadata,
                    },
                    "confidence": node.confidence,
                    "created_at": node.created_at,
                    "metadata": node.metadata,
                }
                for nid, node in self._nodes.items()
            },
            "edges": {
                eid: {
                    "edge_id": edge.edge_id,
                    "source_id": edge.source_id,
                    "target_id": edge.target_id,
                    "edge_type": edge.edge_type.value,
                    "provenance": {
                        "source": edge.provenance.source,
                        "event_id": edge.provenance.event_id,
                        "actor_id": edge.provenance.actor_id,
                        "authority_ref": edge.provenance.authority_ref,
                        "timestamp": edge.provenance.timestamp,
                        "metadata": edge.provenance.metadata,
                    },
                    "weight": edge.weight,
                    "created_at": edge.created_at,
                    "metadata": edge.metadata,
                }
                for eid, edge in self._edges.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CausalMemoryGraph:
        """Deserialize a graph from a dict produced by to_dict()."""
        graph = cls()
        for nid, node_data in data.get("nodes", {}).items():
            provenance = Provenance(
                source=node_data["provenance"]["source"],
                event_id=node_data["provenance"]["event_id"],
                actor_id=node_data["provenance"]["actor_id"],
                authority_ref=node_data["provenance"]["authority_ref"],
                timestamp=node_data["provenance"].get("timestamp", ""),
                metadata=node_data["provenance"].get("metadata", {}),
            )
            graph.add_node(
                node_type=NodeType(node_data["node_type"]),
                label=node_data["label"],
                content=node_data["content"],
                provenance=provenance,
                confidence=node_data.get("confidence", 1.0),
                node_id=nid,
                metadata=node_data.get("metadata", {}),
            )
        for eid, edge_data in data.get("edges", {}).items():
            provenance = Provenance(
                source=edge_data["provenance"]["source"],
                event_id=edge_data["provenance"]["event_id"],
                actor_id=edge_data["provenance"]["actor_id"],
                authority_ref=edge_data["provenance"]["authority_ref"],
                timestamp=edge_data["provenance"].get("timestamp", ""),
                metadata=edge_data["provenance"].get("metadata", {}),
            )
            graph.add_edge(
                source_id=edge_data["source_id"],
                target_id=edge_data["target_id"],
                edge_type=EdgeType(edge_data["edge_type"]),
                provenance=provenance,
                weight=edge_data.get("weight", 1.0),
                edge_id=eid,
                metadata=edge_data.get("metadata", {}),
            )
        return graph

    # -----------------------------------------------------------------------
    # Inspection
    # -----------------------------------------------------------------------

    def inspect(self) -> Dict[str, Any]:
        """Return a summary of the graph state for inspection."""
        node_types: Dict[str, int] = {}
        for node in self._nodes.values():
            node_types[node.node_type.value] = node_types.get(node.node_type.value, 0) + 1
        edge_types: Dict[str, int] = {}
        for edge in self._edges.values():
            edge_types[edge.edge_type.value] = edge_types.get(edge.edge_type.value, 0) + 1
        return {
            "node_count": len(self._nodes),
            "edge_count": len(self._edges),
            "node_types": node_types,
            "edge_types": edge_types,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())
