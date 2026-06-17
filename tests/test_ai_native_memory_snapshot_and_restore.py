"""Tests for memory snapshot and restore module."""

import copy
import json
import pytest

from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    NodeType,
    EdgeType,
    Provenance,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.memory_snapshot_and_restore import (
    MemorySnapshot,
    MemorySnapshotEngine,
    SnapshotNotFoundError,
    AuthorityDeniedError,
    InvalidSnapshotError,
)


# -------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------

@pytest.fixture
def empty_graph():
    return CausalMemoryGraph()


@pytest.fixture
def ledger():
    return CausalLedger()


@pytest.fixture
def provenance():
    return Provenance(
        source="test",
        event_id="evt-001",
        actor_id="actor-1",
        authority_ref="auth://test",
    )


@pytest.fixture
def populated_graph(provenance):
    graph = CausalMemoryGraph()
    node_a = graph.add_node(
        NodeType.OBSERVATION, "Observation A", {"value": 1}, provenance
    )
    node_b = graph.add_node(
        NodeType.BELIEF, "Belief B", {"value": 2}, provenance
    )
    graph.add_edge(
        node_a.node_id, node_b.node_id, EdgeType.SUPPORTS, provenance
    )
    return graph


@pytest.fixture
def engine_no_cap(empty_graph, ledger):
    return MemorySnapshotEngine(empty_graph, ledger)


@pytest.fixture
def engine_with_cap(empty_graph, ledger):
    return MemorySnapshotEngine(empty_graph, ledger, required_capability="admin:memory")


# -------------------------------------------------------------------
# Snapshot creation
# -------------------------------------------------------------------

def test_take_snapshot_creates_record(engine_no_cap):
    snap = engine_no_cap.take_snapshot(label="initial", scope="test")
    assert snap.snapshot_id
    assert snap.label == "initial"
    assert snap.scope == "test"
    assert "nodes" in snap.graph_state
    assert len(snap.graph_state["nodes"]) == 0
    assert engine_no_cap.snapshot_count == 1
    assert snap.snapshot_id in engine_no_cap.list_snapshots()


def test_take_snapshot_captures_graph(populated_graph, ledger):
    engine = MemorySnapshotEngine(populated_graph, ledger)
    snap = engine.take_snapshot()
    state = snap.graph_state
    assert len(state["nodes"]) == 2
    assert len(state["edges"]) == 1


def test_take_snapshot_logs_event(engine_no_cap):
    engine_no_cap.take_snapshot()
    events = engine_no_cap._ledger.replay()
    assert len(events) == 1
    assert events[0].event_type == "memory_snapshot_taken"


# -------------------------------------------------------------------
# Get / Export / Import
# -------------------------------------------------------------------

def test_get_snapshot_raises_if_missing(engine_no_cap):
    with pytest.raises(SnapshotNotFoundError):
        engine_no_cap.get_snapshot("nonexistent")


def test_export_snapshot(engine_no_cap):
    snap = engine_no_cap.take_snapshot(label="export-me")
    exported = engine_no_cap.export_snapshot(snap.snapshot_id)
    assert exported["snapshot_id"] == snap.snapshot_id
    assert exported["graph_state"] == snap.graph_state


def test_import_snapshot_valid(engine_no_cap):
    snap_data = MemorySnapshot(
        snapshot_id="ext-1",
        timestamp="2025-01-01T00:00:00Z",
        label="external",
        scope="ext",
        graph_state={"nodes": {}, "edges": {}},
    ).to_dict()
    imported = engine_no_cap.import_snapshot(snap_data)
    assert imported.snapshot_id == "ext-1"
    assert engine_no_cap.snapshot_count == 1


def test_import_snapshot_invalid(engine_no_cap):
    with pytest.raises(InvalidSnapshotError):
        engine_no_cap.import_snapshot({"bad": "data"})


# -------------------------------------------------------------------
# Restore
# -------------------------------------------------------------------

def test_restore_returns_graph_to_snapshot_state(populated_graph, ledger):
    engine = MemorySnapshotEngine(populated_graph, ledger)
    snap = engine.take_snapshot(label="before-clear")

    # Mutilate the graph
    for node in populated_graph.list_nodes():
        populated_graph.remove_node(node.node_id)
    assert populated_graph.node_count() == 0

    engine.restore_snapshot(snap.snapshot_id)
    assert populated_graph.node_count() == 2
    assert populated_graph.edge_count() == 1


def test_restore_raises_if_missing(engine_no_cap):
    with pytest.raises(SnapshotNotFoundError):
        engine_no_cap.restore_snapshot("no-such-snap")


def test_restore_logs_event(engine_no_cap, populated_graph):
    engine = MemorySnapshotEngine(populated_graph, engine_no_cap._ledger)
    snap = engine.take_snapshot()
    engine.restore_snapshot(snap.snapshot_id)
    events = engine._ledger.replay()
    types = [e.event_type for e in events]
    assert "memory_snapshot_restored" in types


# -------------------------------------------------------------------
# Rollback
# -------------------------------------------------------------------

def test_rollback_restores_graph(populated_graph, ledger):
    engine = MemorySnapshotEngine(populated_graph, ledger)
    snap = engine.take_snapshot(label="pre-rollback")
    for node in populated_graph.list_nodes():
        populated_graph.remove_node(node.node_id)
    engine.rollback_to_snapshot(snap.snapshot_id)
    assert populated_graph.node_count() == 2
    assert populated_graph.edge_count() == 1


def test_rollback_logs_rollback_event(engine_no_cap, populated_graph):
    engine = MemorySnapshotEngine(populated_graph, engine_no_cap._ledger)
    snap = engine.take_snapshot()
    engine.rollback_to_snapshot(snap.snapshot_id)
    events = engine._ledger.replay()
    types = [e.event_type for e in events]
    assert "memory_snapshot_rollback" in types


# -------------------------------------------------------------------
# Authority checks
# -------------------------------------------------------------------

def test_take_snapshot_requires_capability(engine_with_cap):
    with pytest.raises(AuthorityDeniedError):
        engine_with_cap.take_snapshot()


def test_take_snapshot_allows_correct_capability(engine_with_cap):
    snap = engine_with_cap.take_snapshot(capability="admin:memory")
    assert snap is not None


def test_import_snapshot_requires_capability(engine_with_cap):
    data = MemorySnapshot(
        snapshot_id="x",
        timestamp="t",
        label="",
        scope="",
        graph_state={"nodes": {}, "edges": {}},
    ).to_dict()
    with pytest.raises(AuthorityDeniedError):
        engine_with_cap.import_snapshot(data)
    # Should succeed with capability
    engine_with_cap.import_snapshot(data, capability="admin:memory")


def test_restore_requires_capability(engine_with_cap, populated_graph):
    engine = MemorySnapshotEngine(populated_graph, engine_with_cap._ledger,
                                  required_capability="admin:memory")
    snap = engine.take_snapshot(capability="admin:memory")
    with pytest.raises(AuthorityDeniedError):
        engine.restore_snapshot(snap.snapshot_id)


def test_rollback_requires_capability(engine_with_cap, populated_graph):
    engine = MemorySnapshotEngine(populated_graph, engine_with_cap._ledger,
                                  required_capability="admin:memory")
    snap = engine.take_snapshot(capability="admin:memory")
    with pytest.raises(AuthorityDeniedError):
        engine.rollback_to_snapshot(snap.snapshot_id)


def test_diff_requires_capability(engine_with_cap):
    s1 = engine_with_cap.take_snapshot(capability="admin:memory")
    s2 = engine_with_cap.take_snapshot(capability="admin:memory")
    with pytest.raises(AuthorityDeniedError):
        engine_with_cap.diff_snapshots(s1.snapshot_id, s2.snapshot_id)


# -------------------------------------------------------------------
# Diff
# -------------------------------------------------------------------

def test_diff_detects_added_nodes(populated_graph, ledger):
    engine = MemorySnapshotEngine(populated_graph, ledger)
    snap1 = engine.take_snapshot()

    # Add a node
    prov = Provenance("test", "evt-2", "actor-2", "auth://test2")
    populated_graph.add_node(NodeType.PREFERENCE, "Pref", {"x": 1}, prov)
    snap2 = engine.take_snapshot()

    diff = engine.diff_snapshots(snap1.snapshot_id, snap2.snapshot_id)
    assert len(diff["added_nodes"]) == 1
    assert len(diff["removed_nodes"]) == 0
    assert len(diff["added_edges"]) == 0
    assert len(diff["removed_edges"]) == 0


def test_diff_detects_removed_nodes(populated_graph, ledger):
    engine = MemorySnapshotEngine(populated_graph, ledger)
    snap1 = engine.take_snapshot()

    # Remove first node
    node_id = next(iter(populated_graph._nodes.keys()))
    populated_graph.remove_node(node_id)
    snap2 = engine.take_snapshot()

    diff = engine.diff_snapshots(snap1.snapshot_id, snap2.snapshot_id)
    assert len(diff["removed_nodes"]) == 1
    assert len(diff["added_nodes"]) == 0


# -------------------------------------------------------------------
# Serialization
# -------------------------------------------------------------------

def test_snapshot_roundtrip(engine_no_cap):
    snap = engine_no_cap.take_snapshot(label="roundtrip", scope="serde")
    data = snap.to_dict()
    recon = MemorySnapshot.from_dict(data)
    assert recon.snapshot_id == snap.snapshot_id
    assert recon.timestamp == snap.timestamp
    assert recon.graph_state == snap.graph_state
    assert recon.metadata == snap.metadata


# -------------------------------------------------------------------
# Edge cases
# -------------------------------------------------------------------

def test_empty_snapshot_restore(empty_graph, ledger):
    engine = MemorySnapshotEngine(empty_graph, ledger)
    snap = engine.take_snapshot()
    engine.restore_snapshot(snap.snapshot_id)
    assert empty_graph.node_count() == 0


def test_restore_to_nonexistent_raises(engine_no_cap):
    with pytest.raises(SnapshotNotFoundError):
        engine_no_cap.restore_snapshot("ghost-id")


def test_multiple_snapshots_independent(engine_no_cap, populated_graph):
    engine = MemorySnapshotEngine(populated_graph, engine_no_cap._ledger)
    snap1 = engine.take_snapshot()
    populated_graph.add_node(
        NodeType.OUTCOME, "Outcome", {"res": True},
        Provenance("t", "e", "a", "ar")
    )
    snap2 = engine.take_snapshot()

    engine.restore_snapshot(snap1.snapshot_id)
    assert populated_graph.node_count() == 2  # original two

    engine.restore_snapshot(snap2.snapshot_id)
    assert populated_graph.node_count() == 3
