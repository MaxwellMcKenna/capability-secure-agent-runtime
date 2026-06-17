"""
Memory Snapshot and Restore: snapshot, export, restore, diff, and rollback scoped memory state.

Provides a MemorySnapshotEngine that works with a CausalMemoryGraph and a CausalLedger.
All destructive operations require an explicit capability proof.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .causal_memory_graph import CausalMemoryGraph, CausalMemoryGraphError
from .causal_ledger import CausalLedger
from .object_ref import make_object_ref

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SnapshotError(Exception):
    """Base exception for snapshot errors."""
    pass


class InvalidSnapshotError(SnapshotError):
    """Raised when a snapshot data is invalid."""
    pass


class SnapshotNotFoundError(SnapshotError):
    """Raised when a requested snapshot ID is not known."""
    pass


class AuthorityDeniedError(SnapshotError):
    """Raised when an operation lacks the required authority."""
    pass


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass
class MemorySnapshot:
    """A point-in-time snapshot of the causal memory graph state."""
    snapshot_id: str
    timestamp: str
    label: str
    scope: str
    graph_state: Dict[str, Any]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "timestamp": self.timestamp,
            "label": self.label,
            "scope": self.scope,
            "graph_state": copy.deepcopy(self.graph_state),
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MemorySnapshot:
        if not isinstance(data, dict):
            raise InvalidSnapshotError("Snapshot data must be a dict")
        required = {"snapshot_id", "timestamp", "label", "scope", "graph_state"}
        missing = required - set(data.keys())
        if missing:
            raise InvalidSnapshotError(f"Missing keys: {missing}")
        return cls(
            snapshot_id=data["snapshot_id"],
            timestamp=data["timestamp"],
            label=data.get("label", ""),
            scope=data.get("scope", ""),
            graph_state=copy.deepcopy(data["graph_state"]),
            metadata=copy.deepcopy(data.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# MemorySnapshotEngine
# ---------------------------------------------------------------------------


class MemorySnapshotEngine:
    """
    Snapshot, export, restore, diff, and rollback scoped memory state.

    State transitions:
        * take_snapshot  -> create a new snapshot from current graph.
        * restore_snapshot -> replace current graph with a previous snapshot.
        * rollback_to_snapshot -> equivalent to restore, with explicit rollback intent.
        * diff_snapshots -> compare two snapshots and return structural differences.

    Authority: if `required_capability` is set, any write operation
    (take, restore, rollback) must present that exact capability string.
    """

    def __init__(
        self,
        memory_graph: CausalMemoryGraph,
        ledger: CausalLedger,
        required_capability: str = "",
    ) -> None:
        self._graph = memory_graph
        self._ledger = ledger
        self._required_capability = required_capability
        self._snapshots: Dict[str, MemorySnapshot] = {}

    # -----------------------------------------------------------------------
    # Snapshots
    # -----------------------------------------------------------------------

    def take_snapshot(
        self,
        label: str = "",
        scope: str = "",
        capability: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemorySnapshot:
        """Capture the current memory graph state into a new snapshot.

        Args:
            label: Human-readable description.
            scope: Logical scope identifier.
            capability: Required if the engine was configured with a required_capability.
            metadata: Additional metadata to attach to the snapshot.

        Returns:
            The newly created MemorySnapshot.

        Raises:
            AuthorityDeniedError: If capability is missing when required.
        """
        self._check_authority(capability, "take snapshot")

        snapshot_id = _generate_id()
        timestamp = _now_iso()
        graph_state = self._graph.to_dict()

        snapshot = MemorySnapshot(
            snapshot_id=snapshot_id,
            timestamp=timestamp,
            label=label,
            scope=scope,
            graph_state=graph_state,
            metadata=metadata or {},
        )
        self._snapshots[snapshot_id] = snapshot

        self._log_event(
            event_type="memory_snapshot_taken",
            object_ref=snapshot_id,
            authority_ref="engine",
            evidence={
                "snapshot_id": snapshot_id,
                "label": label,
                "scope": scope,
            },
            passed=True,
        )
        return snapshot

    def get_snapshot(self, snapshot_id: str) -> MemorySnapshot:
        """Retrieve a stored snapshot by ID.

        Raises:
            SnapshotNotFoundError: If snapshot does not exist.
        """
        snap = self._snapshots.get(snapshot_id)
        if snap is None:
            raise SnapshotNotFoundError(f"Snapshot '{snapshot_id}' not found")
        return snap

    def export_snapshot(self, snapshot_id: str) -> Dict[str, Any]:
        """Export a snapshot to a JSON-serializable dict.

        Raises:
            SnapshotNotFoundError: If snapshot does not exist.
        """
        return self.get_snapshot(snapshot_id).to_dict()

    def import_snapshot(
        self,
        data: Dict[str, Any],
        capability: Optional[str] = None,
    ) -> MemorySnapshot:
        """Import a snapshot from a dict (e.g., from an external store).

        The imported snapshot is added to the engine's history and can be used
        for restore/rollback.

        Args:
            data: Dict produced by MemorySnapshot.to_dict().
            capability: Required if engine has a required_capability.

        Returns:
            The imported MemorySnapshot.

        Raises:
            InvalidSnapshotError: If data is invalid.
            AuthorityDeniedError: If capability is missing when required.
        """
        self._check_authority(capability, "import snapshot")
        snapshot = MemorySnapshot.from_dict(data)
        self._snapshots[snapshot.snapshot_id] = snapshot

        self._log_event(
            event_type="memory_snapshot_imported",
            object_ref=snapshot.snapshot_id,
            authority_ref="engine",
            evidence={"imported_snapshot_id": snapshot.snapshot_id},
            passed=True,
        )
        return snapshot

    # -----------------------------------------------------------------------
    # Restore / Rollback
    # -----------------------------------------------------------------------

    def restore_snapshot(
        self,
        snapshot_id: str,
        capability: Optional[str] = None,
    ) -> None:
        """Restore the current memory graph to the state captured in a snapshot.

        This operation is destructive; the current graph is replaced entirely.

        Args:
            snapshot_id: ID of the snapshot to restore.
            capability: Required if engine has a required_capability.

        Raises:
            SnapshotNotFoundError: If snapshot_id is unknown.
            AuthorityDeniedError: If capability is missing when required.
        """
        self._check_authority(capability, "restore snapshot")
        snapshot = self.get_snapshot(snapshot_id)

        # Replace internal graph state
        new_graph = CausalMemoryGraph.from_dict(snapshot.graph_state)
        self._graph._nodes = new_graph._nodes
        self._graph._edges = new_graph._edges
        self._graph._outgoing = new_graph._outgoing
        self._graph._incoming = new_graph._incoming

        self._log_event(
            event_type="memory_snapshot_restored",
            object_ref=snapshot_id,
            authority_ref="engine",
            evidence={"restored_snapshot_id": snapshot_id},
            passed=True,
        )

    def rollback_to_snapshot(
        self,
        snapshot_id: str,
        capability: Optional[str] = None,
    ) -> None:
        """Rollback the current memory graph to a previous snapshot.

        Semantically equivalent to restore, with explicit rollback intent
        for audit purposes.

        Args:
            snapshot_id: ID of the snapshot to rollback to.
            capability: Required if engine has a required_capability.

        Raises:
            SnapshotNotFoundError
            AuthorityDeniedError
        """
        self.restore_snapshot(snapshot_id, capability=capability)
        # Additional rollback-specific event
        self._log_event(
            event_type="memory_snapshot_rollback",
            object_ref=snapshot_id,
            authority_ref="engine",
            evidence={"rollback_snapshot_id": snapshot_id},
            passed=True,
        )

    # -----------------------------------------------------------------------
    # Diff
    # -----------------------------------------------------------------------

    def diff_snapshots(
        self,
        snapshot_id1: str,
        snapshot_id2: str,
        capability: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute a structural diff between two snapshots.

        Compares nodes and edges by ID. Returns sets of added and removed
        node/edge IDs.

        Args:
            snapshot_id1: Base snapshot.
            snapshot_id2: Target snapshot.
            capability: Required if engine has a required_capability.

        Returns:
            Dict with keys: added_nodes, removed_nodes, added_edges, removed_edges.

        Raises:
            SnapshotNotFoundError
            AuthorityDeniedError
        """
        self._check_authority(capability, "diff snapshots")
        snap1 = self.get_snapshot(snapshot_id1)
        snap2 = self.get_snapshot(snapshot_id2)

        nodes1 = set(snap1.graph_state.get("nodes", {}).keys())
        nodes2 = set(snap2.graph_state.get("nodes", {}).keys())
        edges1 = set(snap1.graph_state.get("edges", {}).keys())
        edges2 = set(snap2.graph_state.get("edges", {}).keys())

        diff = {
            "added_nodes": sorted(nodes2 - nodes1),
            "removed_nodes": sorted(nodes1 - nodes2),
            "added_edges": sorted(edges2 - edges1),
            "removed_edges": sorted(edges1 - edges2),
        }

        # Log the diff operation
        self._log_event(
            event_type="memory_snapshot_diff",
            object_ref=snapshot_id2,
            authority_ref="engine",
            evidence={
                "base_snapshot_id": snapshot_id1,
                "target_snapshot_id": snapshot_id2,
                "diff_summary": {
                    "nodes_added": len(diff["added_nodes"]),
                    "nodes_removed": len(diff["removed_nodes"]),
                    "edges_added": len(diff["added_edges"]),
                    "edges_removed": len(diff["removed_edges"]),
                },
            },
            passed=True,
        )
        return diff

    # -----------------------------------------------------------------------
    # Inspection
    # -----------------------------------------------------------------------

    def list_snapshots(self) -> List[str]:
        """Return a list of snapshot IDs currently stored."""
        return sorted(self._snapshots.keys())

    @property
    def snapshot_count(self) -> int:
        return len(self._snapshots)

    # -----------------------------------------------------------------------
    # Authority check
    # -----------------------------------------------------------------------

    def _check_authority(self, capability: Optional[str], operation: str) -> None:
        if self._required_capability:
            if capability != self._required_capability:
                raise AuthorityDeniedError(
                    f"Operation '{operation}' requires capability "
                    f"'{self._required_capability}'"
                )

    # -----------------------------------------------------------------------
    # Ledger helpers
    # -----------------------------------------------------------------------

    def _log_event(
        self,
        event_type: str,
        object_ref: str,
        authority_ref: str,
        evidence: Dict[str, Any],
        passed: bool,
    ) -> None:
        self._ledger.append(
            event_type=event_type,
            actor_id="memory_snapshot_engine",
            intent_id="",
            object_ref=make_object_ref("memory", object_ref),
            authority_ref=authority_ref,
            evidence=evidence,
            passed=passed,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


__all__ = [
    "MemorySnapshot",
    "MemorySnapshotEngine",
    "SnapshotError",
    "InvalidSnapshotError",
    "SnapshotNotFoundError",
    "AuthorityDeniedError",
]
