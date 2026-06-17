"""
Memory Compaction Planner: compact memory while preserving evidence,
confidence, contradictions, expiry, and rollback.

Produces deterministic plans that can be proposed, approved, executed,
and rolled back. Every authority-bearing operation requires an explicit
capability proof.  State transitions are modelled explicitly for later
inspection, replay, or verification.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    MemoryEdge,
    MemoryNode,
    Provenance,
)
from agent_environment_lab.ai_native.memory_decay_and_expiry_engine import (
    MemoryNodeLifecycleState,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Capability names required for plan operations
CAPABILITY_PROPOSE = "memory_compaction.propose"
CAPABILITY_APPROVE = "memory_compaction.approve"
CAPABILITY_REJECT = "memory_compaction.reject"
CAPABILITY_EXECUTE = "memory_compaction.execute"
CAPABILITY_ROLLBACK = "memory_compaction.rollback"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MemoryCompactionError(Exception):
    """Base exception for memory compaction planner."""


class AuthorizationError(MemoryCompactionError):
    """Raised when a required capability is missing."""


class InvalidPlanStateError(MemoryCompactionError):
    """Raised for an invalid plan state transition."""


class PlanExecutionError(MemoryCompactionError):
    """Raised when executing a plan fails."""


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CompactionPlanState(str, Enum):
    """Valid states for a memory compaction plan."""
    DRAFT = "draft"
    PROPOSED = "proposed"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXECUTED = "executed"
    ROLLED_BACK = "rolled_back"


class CompactionOperationType(str, Enum):
    """Types of compaction operations."""
    DELETE = "delete"
    ARCHIVE = "archive"
    MERGE = "merge"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _check_capability(proof: Optional[Dict[str, Any]], required: str) -> None:
    """Raise AuthorizationError if the required capability is missing from the proof."""
    if proof is None:
        raise AuthorizationError(f"Missing capability proof for '{required}'")
    capabilities = proof.get("capabilities", [])
    if required not in capabilities:
        raise AuthorizationError(
            f"Proof does not include required capability '{required}'"
        )


# ---------------------------------------------------------------------------
# CompactionOperation
# ---------------------------------------------------------------------------


@dataclass
class CompactionOperation:
    """A single compaction operation that can be applied and undone.

    Stores enough state to roll back to the exact pre-compaction memory.
    """

    op_type: CompactionOperationType
    target_node_ids: List[str] = field(default_factory=list)
    # For merge operations, the node that will replace the target nodes.
    merged_node_data: Optional[Dict[str, Any]] = None
    # Reason for the operation (human-readable).
    reason: str = ""
    # Original snapshots of nodes and incident edges for rollback.
    _original_nodes: Optional[Dict[str, MemoryNode]] = field(
        default=None, repr=False, init=False
    )
    _original_edges: Optional[Dict[str, MemoryEdge]] = field(
        default=None, repr=False, init=False
    )
    # For merge operations, record the id of the newly created node so rollback can remove it.
    _merged_node_id: Optional[str] = field(
        default=None, repr=False, init=False
    )

    def _take_snapshot(self, graph: CausalMemoryGraph) -> None:
        """Capture the current state of affected nodes and edges."""
        nodes: Dict[str, MemoryNode] = {}
        edges: Dict[str, MemoryEdge] = {}
        for nid in self.target_node_ids:
            node = graph.get_node(nid)
            if node is not None:
                nodes[nid] = node
                # All edges incident to this node
                for edge in graph.edges_from(nid):
                    edges[edge.edge_id] = edge
                for edge in graph.edges_to(nid):
                    edges[edge.edge_id] = edge
        self._original_nodes = nodes
        self._original_edges = edges

    def apply(self, graph: CausalMemoryGraph) -> None:
        """Execute the operation against the provided graph."""
        self._take_snapshot(graph)

        if self.op_type == CompactionOperationType.DELETE:
            for nid in self.target_node_ids:
                try:
                    graph.remove_node(nid)
                except KeyError:
                    pass

        elif self.op_type == CompactionOperationType.ARCHIVE:
            # Archiving is represented by deletion (rollback restores the node).
            for nid in self.target_node_ids:
                try:
                    graph.remove_node(nid)
                except KeyError:
                    pass

        elif self.op_type == CompactionOperationType.MERGE:
            if self.merged_node_data is None:
                raise PlanExecutionError("merge operation missing merged_node_data")
            # Remove source nodes and insert the merged node.
            for nid in self.target_node_ids:
                try:
                    graph.remove_node(nid)
                except KeyError:
                    pass
            data = self.merged_node_data
            self._merged_node_id = data.get("node_id")
            graph.add_node(
                node_type=data["node_type"],
                label=data["label"],
                content=data["content"],
                provenance=data["provenance"],
                confidence=data["confidence"],
                node_id=self._merged_node_id,
                metadata=data.get("metadata", {}),
            )

        else:
            raise PlanExecutionError(f"Unknown operation type: {self.op_type}")

    def rollback(self, graph: CausalMemoryGraph) -> None:
        """Restore the graph to the pre-operation state."""
        if self._original_nodes is None or self._original_edges is None:
            raise PlanExecutionError("No snapshot available for rollback")

        # Re-insert nodes
        for nid, node in self._original_nodes.items():
            # If node already exists (shouldn't), we still replace.
            if graph.get_node(nid):
                try:
                    graph.remove_node(nid)
                except KeyError:
                    pass
            graph.add_node(
                node_type=node.node_type,
                label=node.label,
                content=node.content,
                provenance=node.provenance,
                confidence=node.confidence,
                node_id=nid,
                metadata=node.metadata,
            )

        # Re-insert edges (ignore if nodes missing, shouldn't happen)
        for eid, edge in self._original_edges.items():
            if graph.get_edge(eid) is not None:
                try:
                    graph.remove_edge(eid)
                except KeyError:
                    pass
            try:
                graph.add_edge(
                    source_id=edge.source_id,
                    target_id=edge.target_id,
                    edge_type=edge.edge_type,
                    provenance=edge.provenance,
                    weight=edge.weight,
                    edge_id=eid,
                    metadata=edge.metadata,
                )
            except KeyError:
                # Edge nodes might not exist if nodes were re-added after edge restore;
                # but we restore nodes first, so this should not happen.
                pass

        # Remove the merged node if one was created during apply.
        if self._merged_node_id is not None and graph.get_node(self._merged_node_id):
            try:
                graph.remove_node(self._merged_node_id)
            except KeyError:
                pass

    def to_dict(self) -> Dict[str, Any]:
        """Serialize operation to a JSON-compatible dict (snapshots excluded)."""
        return {
            "op_type": self.op_type.value,
            "target_node_ids": self.target_node_ids,
            "merged_node_data": self.merged_node_data,
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CompactionOperation:
        """Deserialize an operation from a dict."""
        return cls(
            op_type=CompactionOperationType(data["op_type"]),
            target_node_ids=data.get("target_node_ids", []),
            merged_node_data=data.get("merged_node_data"),
            reason=data.get("reason", ""),
        )


# ---------------------------------------------------------------------------
# MemoryCompactionPlan
# ---------------------------------------------------------------------------


@dataclass
class MemoryCompactionPlan:
    """A plan for compacting memory, with explicit state transitions.

    Each state change is recorded and can be replayed / verified.
    """

    plan_id: str
    operations: List[CompactionOperation] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    state: CompactionPlanState = CompactionPlanState.DRAFT
    created_at: str = ""
    updated_at: str = ""
    proposed_by: Optional[str] = None
    approved_by: Optional[str] = None
    rejected_by: Optional[str] = None
    executed_at: Optional[str] = None
    rolled_back_at: Optional[str] = None
    _state_history: List[Dict[str, Any]] = field(
        default_factory=list, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        self.updated_at = self.created_at
        self._state_history.append(
            {
                "from": None,
                "to": self.state,
                "at": self.created_at,
                "actor": None,
            }
        )

    def _transition(
        self,
        new_state: CompactionPlanState,
        actor_id: str,
        capability_proof: Dict[str, Any],
        required_capability: str,
        attribute: str,
    ) -> None:
        _check_capability(capability_proof, required_capability)
        if self.state not in _ALLOWED_TRANSITIONS:
            raise InvalidPlanStateError(f"Unknown state: {self.state}")
        allowed = _ALLOWED_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidPlanStateError(
                f"Cannot transition from {self.state} to {new_state}"
            )
        setattr(self, attribute, actor_id)
        self.state = new_state
        now = _now_iso()
        self.updated_at = now
        self._state_history.append(
            {
                "from": self.state,
                "to": new_state,
                "at": now,
                "actor": actor_id,
                "capability": required_capability,
            }
        )

    def propose(
        self, actor_id: str, capability_proof: Dict[str, Any]
    ) -> None:
        """Propose a draft plan."""
        self._transition(
            new_state=CompactionPlanState.PROPOSED,
            actor_id=actor_id,
            capability_proof=capability_proof,
            required_capability=CAPABILITY_PROPOSE,
            attribute="proposed_by",
        )

    def approve(
        self, actor_id: str, capability_proof: Dict[str, Any]
    ) -> None:
        """Approve a proposed plan."""
        self._transition(
            new_state=CompactionPlanState.APPROVED,
            actor_id=actor_id,
            capability_proof=capability_proof,
            required_capability=CAPABILITY_APPROVE,
            attribute="approved_by",
        )

    def reject(
        self, actor_id: str, capability_proof: Dict[str, Any]
    ) -> None:
        """Reject a proposed plan."""
        self._transition(
            new_state=CompactionPlanState.REJECTED,
            actor_id=actor_id,
            capability_proof=capability_proof,
            required_capability=CAPABILITY_REJECT,
            attribute="rejected_by",
        )

    def execute(
        self,
        memory_graph: CausalMemoryGraph,
        actor_id: str,
        capability_proof: Dict[str, Any],
    ) -> None:
        """Execute the plan's operations against the given memory graph."""
        _check_capability(capability_proof, CAPABILITY_EXECUTE)
        if self.state != CompactionPlanState.APPROVED:
            raise InvalidPlanStateError(
                "Plan must be APPROVED before execution"
            )
        now = _now_iso()
        for op in self.operations:
            op.apply(memory_graph)
        self.state = CompactionPlanState.EXECUTED
        self.executed_at = now
        self.updated_at = now
        self._state_history.append(
            {
                "from": CompactionPlanState.APPROVED,
                "to": CompactionPlanState.EXECUTED,
                "at": now,
                "actor": actor_id,
            }
        )

    def rollback(
        self,
        memory_graph: CausalMemoryGraph,
        actor_id: str,
        capability_proof: Dict[str, Any],
    ) -> None:
        """Roll back a previously executed plan."""
        _check_capability(capability_proof, CAPABILITY_ROLLBACK)
        if self.state != CompactionPlanState.EXECUTED:
            raise InvalidPlanStateError(
                "Plan must be EXECUTED before rollback"
            )
        now = _now_iso()
        # Reverse operations to undo
        for op in reversed(self.operations):
            op.rollback(memory_graph)
        self.state = CompactionPlanState.ROLLED_BACK
        self.rolled_back_at = now
        self.updated_at = now
        self._state_history.append(
            {
                "from": CompactionPlanState.EXECUTED,
                "to": CompactionPlanState.ROLLED_BACK,
                "at": now,
                "actor": actor_id,
            }
        )

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the plan to a JSON-compatible dict (excluding snapshots)."""
        return {
            "plan_id": self.plan_id,
            "state": self.state.value,
            "operations": [op.to_dict() for op in self.operations],
            "metadata": self.metadata,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "proposed_by": self.proposed_by,
            "approved_by": self.approved_by,
            "rejected_by": self.rejected_by,
            "executed_at": self.executed_at,
            "rolled_back_at": self.rolled_back_at,
            "state_history": self._state_history,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MemoryCompactionPlan:
        """Deserialize a plan from a dict."""
        plan = cls(
            plan_id=data["plan_id"],
            operations=[
                CompactionOperation.from_dict(op)
                for op in data.get("operations", [])
            ],
            metadata=data.get("metadata", {}),
            state=CompactionPlanState(data["state"]),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            proposed_by=data.get("proposed_by"),
            approved_by=data.get("approved_by"),
            rejected_by=data.get("rejected_by"),
            executed_at=data.get("executed_at"),
            rolled_back_at=data.get("rolled_back_at"),
        )
        plan._state_history = data.get("state_history", [])
        return plan


# Allowed state transitions
_ALLOWED_TRANSITIONS: Dict[CompactionPlanState, Set[CompactionPlanState]] = {
    CompactionPlanState.DRAFT: {CompactionPlanState.PROPOSED},
    CompactionPlanState.PROPOSED: {
        CompactionPlanState.APPROVED,
        CompactionPlanState.REJECTED,
    },
    CompactionPlanState.APPROVED: {CompactionPlanState.EXECUTED},
    CompactionPlanState.REJECTED: set(),
    CompactionPlanState.EXECUTED: {CompactionPlanState.ROLLED_BACK},
    CompactionPlanState.ROLLED_BACK: set(),
}


# ---------------------------------------------------------------------------
# MemoryCompactionPlanner
# ---------------------------------------------------------------------------


class MemoryCompactionPlanner:
    """Builds a MemoryCompactionPlan from a memory graph.

    Uses optional providers to determine which nodes can be compacted
    based on their lifecycle state or resolved contradictions.

    All required policy/capability inputs are made explicit.
    """

    def __init__(
        self,
        lifecycle_provider: Optional[
            Callable[[str], Optional[MemoryNodeLifecycleState]]
        ] = None,
        contradiction_provider: Optional[
            Callable[[], List[Tuple[str, str, Any]]]
        ] = None,
    ) -> None:
        """
        Args:
            lifecycle_provider: Callable that returns the lifecycle state of
                a node given its node_id, or None if unavailable.
            contradiction_provider: Callable that returns a list of resolved
                contradictions as tuples of (node_id_1, node_id_2, resolution_info).
        """
        self._lifecycle_provider = lifecycle_provider
        self._contradiction_provider = contradiction_provider

    def plan(
        self,
        memory_graph: CausalMemoryGraph,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryCompactionPlan:
        """Produce a draft compaction plan for the given memory graph.

        The plan is returned in DRAFT state.  No graph modifications are made.
        """
        operations: List[CompactionOperation] = []

        # Check every node for expiry / tombstone
        if self._lifecycle_provider is not None:
            for node in memory_graph.list_nodes():
                state = self._lifecycle_provider(node.node_id)
                if state in (
                    MemoryNodeLifecycleState.EXPIRED,
                    MemoryNodeLifecycleState.TOMBSTONED,
                ):
                    operations.append(
                        CompactionOperation(
                            op_type=CompactionOperationType.ARCHIVE,
                            target_node_ids=[node.node_id],
                            reason=f"Node lifecycle state: {state.value}",
                        )
                    )

        # Check resolved contradictions for merging
        if self._contradiction_provider is not None:
            seen: Set[str] = set()
            for nid1, nid2, _resolution in self._contradiction_provider():
                # Avoid duplicate merges for the same pair
                pair = tuple(sorted([nid1, nid2]))
                if pair in seen:
                    continue
                seen.add(pair)

                # Verify both nodes still exist
                n1 = memory_graph.get_node(nid1)
                n2 = memory_graph.get_node(nid2)
                if n1 is None or n2 is None:
                    continue

                # Create a merged node that preserves provenance and confidence.
                merged_id = _generate_id()
                merged_provenance = Provenance(
                    source="memory_contradiction_resolver",
                    event_id="resolved_contradiction",
                    actor_id="compaction_planner",
                    authority_ref="ai://capability/memory_compaction",
                )
                merged_content = {
                    "merged_from": [nid1, nid2],
                    "original_content_1": n1.content,
                    "original_content_2": n2.content,
                }
                merged_confidence = min(n1.confidence, n2.confidence)
                merged_node_data = {
                    "node_id": merged_id,
                    "node_type": n1.node_type.value,
                    "label": f"merged_{n1.label}_{n2.label}",
                    "content": merged_content,
                    "provenance": merged_provenance,
                    "confidence": merged_confidence,
                    "metadata": {"source_nodes": [nid1, nid2]},
                }
                operations.append(
                    CompactionOperation(
                        op_type=CompactionOperationType.MERGE,
                        target_node_ids=[nid1, nid2],
                        merged_node_data=merged_node_data,
                        reason="Resolved contradiction merged",
                    )
                )

        return MemoryCompactionPlan(
            plan_id=_generate_id(),
            operations=operations,
            metadata=metadata or {},
        )
