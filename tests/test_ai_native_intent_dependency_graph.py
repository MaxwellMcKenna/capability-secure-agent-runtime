"""
Tests for IntentDependencyGraph module.

Covers:
- Adding nodes and edges (success)
- Edge type validation
- Proof requirement for authority edges (denial/failure)
- Cycle detection (edge case)
- Edge status transitions (resolve, fail, cancel)
- Query methods (dependencies, blockers, ready check)
- Serialization round-trip (to_dict/from_dict)
- Node/edge removal
- Event history
"""

import json

import pytest

from agent_environment_lab.ai_native.intent_dependency_graph import (
    IntentDependencyGraph,
    DependencyNode,
    DependencyEdge,
    DependencyEvent,
    NodeNotFoundError,
    EdgeNotFoundError,
    InvalidEdgeTypeError,
    InvalidEdgeStatusTransitionError,
    CycleDetectedError,
    ProofRequiredError,
    VALID_EDGE_TYPES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def graph():
    """Provide a fresh, in-memory dependency graph whose connection is
    closed automatically after the test completes."""
    g = IntentDependencyGraph(":memory:")
    yield g
    g.close()


@pytest.fixture
def sample_nodes(graph):
    """Create three sample nodes A, B, C."""
    graph.add_node("A")
    graph.add_node("B")
    graph.add_node("C")
    return graph


# ---------------------------------------------------------------------------
# Node tests
# ---------------------------------------------------------------------------

class TestNodeManagement:
    def test_add_node(self, graph):
        node = graph.add_node("intent1")
        assert node.intent_id == "intent1"
        assert node.node_type == "intent"
        assert node.metadata == {}
        assert graph.get_node("intent1") is not None

    def test_add_duplicate_is_idempotent(self, graph):
        graph.add_node("X")
        node2 = graph.add_node("X")
        assert node2.intent_id == "X"
        assert len(graph.list_nodes()) == 1

    def test_remove_node_removes_edges(self, graph):
        graph.add_node("A")
        graph.add_node("B")
        edge = graph.add_edge("A", "B", "dependency")
        assert len(graph.list_edges()) == 1
        graph.remove_node("A")
        assert graph.get_node("A") is None
        assert graph.get_edge(edge.edge_id) is None
        # B still exists
        assert graph.get_node("B") is not None

    def test_get_node_raises(self, graph):
        with pytest.raises(NodeNotFoundError):
            graph.require_node("nonexistent")


# ---------------------------------------------------------------------------
# Edge tests
# ---------------------------------------------------------------------------

class TestEdgeAddition:
    def test_add_valid_dependency_edge(self, sample_nodes):
        edge = sample_nodes.add_edge("A", "B", "dependency")
        assert edge.edge_type == "dependency"
        assert edge.source == "A"
        assert edge.target == "B"
        assert edge.status == "active"
        assert sample_nodes.get_edge(edge.edge_id) is not None

    def test_add_edge_invalid_type_raises(self, sample_nodes):
        with pytest.raises(InvalidEdgeTypeError):
            sample_nodes.add_edge("A", "B", "unknown_type")

    def test_add_edge_missing_node_raises(self, graph):
        graph.add_node("A")
        with pytest.raises(NodeNotFoundError):
            graph.add_edge("A", "Z", "dependency")

    def test_blocker_without_proof_raises(self, sample_nodes):
        with pytest.raises(ProofRequiredError):
            sample_nodes.add_edge("A", "B", "blocker")

    def test_rollback_without_proof_raises(self, sample_nodes):
        with pytest.raises(ProofRequiredError):
            sample_nodes.add_edge("A", "B", "rollback")

    def test_blocker_with_proof_succeeds(self, sample_nodes):
        edge = sample_nodes.add_edge("A", "B", "blocker", proof_ref="proof_1")
        assert edge.edge_type == "blocker"
        assert edge.proof_ref == "proof_1"

    def test_cycle_detection_prevents_edge(self, graph):
        graph.add_node("X")
        graph.add_node("Y")
        graph.add_edge("X", "Y", "dependency")
        with pytest.raises(CycleDetectedError):
            graph.add_edge("Y", "X", "dependency")


# ---------------------------------------------------------------------------
# Edge status transitions
# ---------------------------------------------------------------------------

class TestEdgeTransitions:
    def test_resolve_edge(self, sample_nodes):
        edge = sample_nodes.add_edge("A", "B", "dependency")
        resolved = sample_nodes.resolve_edge(edge.edge_id, actor="test", reason="done")
        assert resolved.status == "resolved"
        events = sample_nodes.events(edge.edge_id)
        assert len(events) == 2  # created, resolved
        assert events[1].to_status == "resolved"
        assert events[1].actor == "test"

    def test_fail_edge(self, sample_nodes):
        edge = sample_nodes.add_edge("A", "B", "dependency")
        failed = sample_nodes.fail_edge(edge.edge_id, reason="error")
        assert failed.status == "failed"

    def test_cancel_edge(self, sample_nodes):
        edge = sample_nodes.add_edge("A", "B", "prerequisite")
        cancelled = sample_nodes.cancel_edge(edge.edge_id)
        assert cancelled.status == "cancelled"
        # Once cancelled, cannot transition further
        with pytest.raises(InvalidEdgeStatusTransitionError):
            sample_nodes.resolve_edge(edge.edge_id)

    def test_invalid_transition_raises(self, sample_nodes):
        edge = sample_nodes.add_edge("A", "B", "dependency")
        sample_nodes.resolve_edge(edge.edge_id)
        # Can't resolve again
        with pytest.raises(InvalidEdgeStatusTransitionError):
            sample_nodes.resolve_edge(edge.edge_id)


# ---------------------------------------------------------------------------
# Query methods
# ---------------------------------------------------------------------------

class TestQueries:
    def test_get_dependencies_returns_outgoing(self, sample_nodes):
        sample_nodes.add_edge("A", "B", "dependency")
        sample_nodes.add_edge("A", "C", "prerequisite")
        deps = sample_nodes.get_dependencies("A")
        assert len(deps) == 2
        assert {e.edge_type for e in deps} == {"dependency", "prerequisite"}

    def test_get_blockers_returns_incoming_blockers(self, sample_nodes):
        sample_nodes.add_edge("A", "C", "blocker", proof_ref="p1")
        blockers = sample_nodes.get_blockers("C")
        assert len(blockers) == 1
        assert blockers[0].source == "A"

    def test_is_ready_true_when_no_deps_or_blockers(self, sample_nodes):
        assert sample_nodes.is_ready("A") == True

    def test_is_ready_false_with_unresolved_prerequisite(self, sample_nodes):
        sample_nodes.add_edge("A", "B", "prerequisite")
        assert sample_nodes.is_ready("A") == False

    def test_is_ready_false_with_active_blocker(self, sample_nodes):
        sample_nodes.add_edge("B", "A", "blocker", proof_ref="p1")
        assert sample_nodes.is_ready("A") == False

    def test_is_ready_true_after_resolving_prereq(self, sample_nodes):
        edge = sample_nodes.add_edge("A", "B", "prerequisite")
        sample_nodes.resolve_edge(edge.edge_id)
        assert sample_nodes.is_ready("A") == True

    def test_rollback_edge_query(self, sample_nodes):
        sample_nodes.add_edge("A", "B", "rollback", proof_ref="p1")
        rollbacks = sample_nodes.get_rollback_targets("A")
        assert len(rollbacks) == 1
        assert rollbacks[0].target == "B"

    def test_artifact_edge_query(self, sample_nodes):
        sample_nodes.add_edge("A", "B", "artifact")
        producers = sample_nodes.get_artifact_producers("B")
        assert len(producers) == 1
        assert producers[0].source == "A"


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_to_dict_and_from_dict_roundtrip(self):
        g = IntentDependencyGraph(":memory:")
        try:
            g.add_node("X")
            g.add_node("Y")
            g.add_edge("X", "Y", "dependency")
            g.add_edge("Y", "X", "prerequisite")
            data = g.to_dict()
            g2 = IntentDependencyGraph.from_dict(data)
            try:
                assert len(g2.list_nodes()) == len(g.list_nodes())
                assert len(g2.list_edges()) == len(g.list_edges())
                # Verify nodes
                names1 = sorted(n.intent_id for n in g.list_nodes())
                names2 = sorted(n.intent_id for n in g2.list_nodes())
                assert names1 == names2
            finally:
                g2.close()
        finally:
            g.close()


# ---------------------------------------------------------------------------
# Edge case: empty graph
# ---------------------------------------------------------------------------

class TestEmptyGraph:
    def test_list_nodes_empty(self):
        g = IntentDependencyGraph(":memory:")
        try:
            assert g.list_nodes() == []
        finally:
            g.close()

    def test_remove_nonexistent_node(self):
        g = IntentDependencyGraph(":memory:")
        try:
            assert g.remove_node("none") == False
        finally:
            g.close()


# ---------------------------------------------------------------------------
# Event history integrity
# ---------------------------------------------------------------------------

class TestEventHistory:
    def test_event_records_status_changes(self, graph):
        graph.add_node("A")
        graph.add_node("B")
        edge = graph.add_edge("A", "B", "dependency")
        events = graph.events(edge.edge_id)
        assert len(events) == 1
        assert events[0].from_status == ""
        assert events[0].to_status == "active"
        graph.resolve_edge(edge.edge_id)
        events = graph.events(edge.edge_id)
        assert len(events) == 2
        assert events[1].to_status == "resolved"
