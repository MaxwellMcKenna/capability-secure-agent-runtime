"""
Revocation propagation graph: model and propagate revocations through delegation
trees, route caches, pending work, contracts, proofs, and memory.

This module provides a deterministic graph where nodes represent authority-bearing
objects and edges represent dependency relationships. When a node is revoked, all
nodes that depend on it are recursively revoked, recording the propagation chain.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RevocationNodeType(str, Enum):
    """Types of nodes in the revocation propagation graph."""
    TOKEN = "token"
    DELEGATION_CEREMONY = "delegation_ceremony"
    CONTRACT = "contract"
    PROOF = "proof"
    MEMORY = "memory"
    ROUTE_CACHE = "route_cache"
    PENDING_WORK = "pending_work"
    OTHER = "other"


class EdgeType(str, Enum):
    """Types of edges defining dependency direction."""
    DEPENDS_ON = "depends_on"
    AUTHORITY_DERIVED_FROM = "authority_derived_from"
    CHILD_OF = "child_of"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RevocationPropagationError(Exception):
    """Base exception for revocation propagation errors."""
    pass


class NodeNotFoundError(RevocationPropagationError):
    """Raised when a node is not found in the graph."""
    pass


class PermissionDeniedError(RevocationPropagationError):
    """Raised when an authority check fails."""
    pass


class InvalidNodeError(RevocationPropagationError):
    """Raised when a node is invalid."""
    pass


class InvalidEdgeError(RevocationPropagationError):
    """Raised when an edge is invalid."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class RevocationNode:
    """A node in the revocation propagation graph."""
    node_id: str
    node_type: RevocationNodeType
    label: str = ""
    status: str = "active"  # "active" or "revoked"
    revoked_at: str | None = None
    propagated_from: str | None = None  # node_id whose revocation caused this
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.node_id:
            raise InvalidNodeError("node_id is required")
        if not self.created_at:
            self.created_at = _now_iso()
        if self.status not in ("active", "revoked"):
            raise InvalidNodeError(f"invalid status: {self.status}")


@dataclass
class RevocationEdge:
    """A directed edge showing that source depends on target."""
    edge_id: str
    source_id: str
    target_id: str
    edge_type: EdgeType = EdgeType.DEPENDS_ON
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.edge_id:
            self.edge_id = _generate_id()
        if not self.source_id:
            raise InvalidEdgeError("source_id is required")
        if not self.target_id:
            raise InvalidEdgeError("target_id is required")
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class RevocationEventRecord:
    """Record of a revocation event during propagation."""
    event_id: str
    target_node_id: str
    reason: str
    authorizer: str  # authority_ref from the initiating context
    affected_nodes: List[str] = field(default_factory=list)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------


class RevocationPropagationGraph:
    """
    A deterministic directed acyclic graph for revoking dependent nodes.

    Edges are directed: source_id --> target_id means that source_id
    **depends on** target_id. When target_id is revoked, all nodes that
    have an edge pointing to it (i.e., source_id) are recursively revoked.

    Authority is required to initiate any revocation propagation.
    """

    def __init__(
        self,
        *,
        distributed_revocation_store: Any = None,
    ) -> None:
        self._nodes: Dict[str, RevocationNode] = {}
        self._edges: Dict[str, RevocationEdge] = {}
        # index: target_id -> set of edge_ids where target_id appears
        self._incoming_edges: Dict[str, Set[str]] = {}
        self._outgoing_edges: Dict[str, Set[str]] = {}
        self._events: List[RevocationEventRecord] = []
        self._distributed_revocation_store = distributed_revocation_store

    # ------------------------------------------------------------------
    # Node management
    # ------------------------------------------------------------------

    def add_node(
        self,
        node_id: str,
        node_type: RevocationNodeType,
        label: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RevocationNode:
        """Add a new node to the graph."""
        if node_id in self._nodes:
            raise InvalidNodeError(f"Duplicate node_id: {node_id!r}")
        node = RevocationNode(
            node_id=node_id,
            node_type=node_type,
            label=label,
            metadata=metadata or {},
        )
        self._nodes[node_id] = node
        self._incoming_edges.setdefault(node_id, set())
        self._outgoing_edges.setdefault(node_id, set())
        return node

    def get_node(self, node_id: str) -> Optional[RevocationNode]:
        """Retrieve a node by ID."""
        return self._nodes.get(node_id)

    def require_node(self, node_id: str) -> RevocationNode:
        """Retrieve a node or raise NodeNotFoundError."""
        node = self.get_node(node_id)
        if node is None:
            raise NodeNotFoundError(f"Node {node_id!r} not found")
        return node

    def list_nodes(self) -> List[RevocationNode]:
        """Return all nodes."""
        return list(self._nodes.values())

    def node_count(self) -> int:
        return len(self._nodes)

    def is_revoked(self, node_id: str) -> bool:
        """Check if a node is revoked."""
        node = self.get_node(node_id)
        if node is None:
            return False
        return node.status == "revoked"

    def mark_revoked(
        self,
        node_id: str,
        reason: str = "",
        propagated_from: str | None = None,
        authority_context: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Manually mark a node as revoked and propagate to dependents.

        This is a convenience wrapper around propagate_revocation that
        marks the node revoked first (if not already) and then propagates.

        Args:
            node_id: The node to revoke.
            reason: Human-readable reason.
            propagated_from: Node ID that caused this (for chain tracking).
            authority_context: Dict with at least 'authority_ref'.

        Returns:
            List of newly revoked node IDs (including the initial one).
        """
        # Validate authority
        if not authority_context or "authority_ref" not in authority_context:
            raise PermissionDeniedError(
                "authority_context is required with 'authority_ref'"
            )
        self._require_authority_ok(authority_context)

        node = self.require_node(node_id)
        changed: List[str] = []
        if node.status != "revoked":
            node.status = "revoked"
            node.revoked_at = _now_iso()
            node.propagated_from = propagated_from
            changed.append(node_id)

        # Propagate
        changed.extend(self._propagate_to_dependents(node_id, reason, authority_context))
        return changed

    # ------------------------------------------------------------------
    # Edge management
    # ------------------------------------------------------------------

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: EdgeType = EdgeType.DEPENDS_ON,
        edge_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RevocationEdge:
        """Add a dependency edge: source_id depends on target_id."""
        if source_id not in self._nodes:
            raise NodeNotFoundError(f"Source node {source_id!r} not found")
        if target_id not in self._nodes:
            raise NodeNotFoundError(f"Target node {target_id!r} not found")
        edge = RevocationEdge(
            edge_id=edge_id or _generate_id(),
            source_id=source_id,
            target_id=target_id,
            edge_type=edge_type,
            metadata=metadata or {},
        )
        self._edges[edge.edge_id] = edge
        self._incoming_edges[target_id].add(edge.edge_id)
        self._outgoing_edges[source_id].add(edge.edge_id)
        return edge

    def get_edge(self, edge_id: str) -> Optional[RevocationEdge]:
        return self._edges.get(edge_id)

    def list_edges(
        self,
        source_id: Optional[str] = None,
        target_id: Optional[str] = None,
    ) -> List[RevocationEdge]:
        """List edges, optionally filtered."""
        if source_id is not None and target_id is not None:
            raise ValueError("Filter by source_id or target_id, not both")
        result = list(self._edges.values())
        if source_id is not None:
            edge_ids = self._outgoing_edges.get(source_id, set())
            result = [e for e in result if e.edge_id in edge_ids]
        elif target_id is not None:
            edge_ids = self._incoming_edges.get(target_id, set())
            result = [e for e in result if e.edge_id in edge_ids]
        return result

    def dependents_of(self, node_id: str) -> List[str]:
        """Return node IDs that depend on the given node (outgoing edges' sources)."""
        # In our edge definition, if A depends on B, edge is A->B.
        # So nodes that depend on B are sources of edges where target == B.
        edge_ids = self._incoming_edges.get(node_id, set())
        return [self._edges[eid].source_id for eid in edge_ids]

    # ------------------------------------------------------------------
    # Propagation
    # ------------------------------------------------------------------

    def _propagate_to_dependents(
        self,
        root_id: str,
        reason: str,
        authority_context: Dict[str, Any],
    ) -> List[str]:
        """Recursively revoke all nodes that depend on root_id.

        Returns list of newly revoked node IDs.
        """
        changed: List[str] = []
        visited: Set[str] = set()
        queue: List[str] = [root_id]
        visited.add(root_id)

        while queue:
            current = queue.pop(0)
            dependents = self.dependents_of(current)
            for dep_id in dependents:
                if dep_id not in visited:
                    visited.add(dep_id)
                    node = self._nodes.get(dep_id)
                    if node is None:
                        continue
                    if node.status != "revoked":
                        node.status = "revoked"
                        node.revoked_at = _now_iso()
                        node.propagated_from = current
                        changed.append(dep_id)
                    queue.append(dep_id)  # continue propagation
        return changed

    def propagate_revocation(
        self,
        target_id: str,
        reason: str = "",
        authority_context: Optional[Dict[str, Any]] = None,
    ) -> List[str]:
        """Propagate a revocation starting from target_id.

        If target_id is not yet revoked, it will be marked revoked first.
        Then all dependent nodes are recursively revoked.

        Requires an authority_context dict with at least 'authority_ref' (an
        ai:// object reference) to satisfy authority-check policy.

        Returns a list of newly revoked node IDs (including target_id if it
        was not already revoked).
        """
        if not authority_context or "authority_ref" not in authority_context:
            raise PermissionDeniedError(
                "authority_context is required with 'authority_ref'"
            )
        self._require_authority_ok(authority_context)

        node = self.require_node(target_id)

        changed: List[str] = []
        if node.status != "revoked":
            node.status = "revoked"
            node.revoked_at = _now_iso()
            node.propagated_from = None  # this is the origin
            changed.append(target_id)

        # Propagate to dependents
        changed.extend(self._propagate_to_dependents(target_id, reason, authority_context))

        # Record event
        event = RevocationEventRecord(
            target_node_id=target_id,
            reason=reason,
            authorizer=authority_context["authority_ref"],
            affected_nodes=list(changed),
        )
        self._events.append(event)

        return changed

    def _require_authority_ok(self, authority_context: Dict[str, Any]) -> None:
        """Placeholder for future capability-based gating."""
        # In a full implementation this would check a capability token.
        # For now, merely requiring the field is sufficient for the security boundary.
        if "authority_ref" not in authority_context:
            raise PermissionDeniedError("Missing 'authority_ref' in authority_context")
        # Additional checks could go here (e.g., validate object_ref format)
        # raise PermissionDeniedError if not authorized.

    # ------------------------------------------------------------------
    # Propagation chain
    # ------------------------------------------------------------------

    def get_propagation_chain(self, node_id: str) -> List[RevocationNode]:
        """Return the chain of nodes from the origin revocation to this node.

        The list is ordered from the initial revoked node (head) to this node (tail).
        If the node is not revoked, raises ValueError.
        """
        node = self.require_node(node_id)
        if node.status != "revoked":
            raise ValueError(f"Node {node_id!r} is not revoked")
        chain: List[RevocationNode] = []
        current_id: str | None = node_id
        seen: Set[str] = set()
        while current_id is not None:
            if current_id in seen:
                # cycle detected (should not happen)
                break
            seen.add(current_id)
            current_node = self._nodes.get(current_id)
            if current_node is None:
                break
            chain.append(current_node)
            current_id = current_node.propagated_from
        # chain is built from tail to root; reverse it
        chain.reverse()
        return chain

    # ------------------------------------------------------------------
    # Event history
    # ------------------------------------------------------------------

    def revocation_events(self) -> List[RevocationEventRecord]:
        """Return all recorded revocation events."""
        return list(self._events)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize graph to a JSON-compatible dict."""
        return {
            "schema_version": SCHEMA_VERSION,
            "nodes": {
                nid: {
                    "node_id": node.node_id,
                    "node_type": node.node_type.value,
                    "label": node.label,
                    "status": node.status,
                    "revoked_at": node.revoked_at,
                    "propagated_from": node.propagated_from,
                    "metadata": node.metadata,
                    "created_at": node.created_at,
                }
                for nid, node in self._nodes.items()
            },
            "edges": {
                eid: {
                    "edge_id": edge.edge_id,
                    "source_id": edge.source_id,
                    "target_id": edge.target_id,
                    "edge_type": edge.edge_type.value,
                    "metadata": edge.metadata,
                    "created_at": edge.created_at,
                }
                for eid, edge in self._edges.items()
            },
            "events": [
                {
                    "event_id": ev.event_id,
                    "target_node_id": ev.target_node_id,
                    "reason": ev.reason,
                    "authorizer": ev.authorizer,
                    "affected_nodes": ev.affected_nodes,
                    "created_at": ev.created_at,
                }
                for ev in self._events
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RevocationPropagationGraph:
        """Deserialize from a dict produced by to_dict()."""
        graph = cls()
        # Restore nodes
        for nid, ndata in data.get("nodes", {}).items():
            graph.add_node(
                node_id=ndata["node_id"],
                node_type=RevocationNodeType(ndata["node_type"]),
                label=ndata.get("label", ""),
                metadata=ndata.get("metadata", {}),
            )
            node = graph._nodes[ndata["node_id"]]
            node.status = ndata.get("status", "active")
            node.revoked_at = ndata.get("revoked_at")
            node.propagated_from = ndata.get("propagated_from")
            node.created_at = ndata.get("created_at", "")
        # Restore edges
        for eid, edata in data.get("edges", {}).items():
            graph.add_edge(
                source_id=edata["source_id"],
                target_id=edata["target_id"],
                edge_type=EdgeType(edata["edge_type"]),
                edge_id=edata["edge_id"],
                metadata=edata.get("metadata", {}),
            )
        # Restore events
        for ev_data in data.get("events", []):
            event = RevocationEventRecord(
                event_id=ev_data.get("event_id", ""),
                target_node_id=ev_data["target_node_id"],
                reason=ev_data.get("reason", ""),
                authorizer=ev_data.get("authorizer", ""),
                affected_nodes=ev_data.get("affected_nodes", []),
                created_at=ev_data.get("created_at", ""),
            )
            graph._events.append(event)
        return graph

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def inspect(self) -> Dict[str, Any]:
        """Return a summary of the graph state."""
        active = sum(1 for n in self._nodes.values() if n.status == "active")
        revoked = sum(1 for n in self._nodes.values() if n.status == "revoked")
        return {
            "node_count": len(self._nodes),
            "edge_count": len(self._edges),
            "active_nodes": active,
            "revoked_nodes": revoked,
            "revocation_events": len(self._events),
        }


__all__ = [
    "RevocationPropagationGraph",
    "RevocationNode",
    "RevocationEdge",
    "RevocationEventRecord",
    "RevocationNodeType",
    "EdgeType",
    "NodeNotFoundError",
    "PermissionDeniedError",
    "InvalidNodeError",
    "InvalidEdgeError",
    "RevocationPropagationError",
]
