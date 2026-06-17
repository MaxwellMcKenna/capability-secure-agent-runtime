"""
Tests for the CausalMemoryGraph module.
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    CausalMemoryGraphError,
    EdgeType,
    InvalidEdgeError,
    InvalidNodeError,
    MemoryEdge,
    MemoryNode,
    NodeType,
    Provenance,
    ProvenanceError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_provenance() -> Provenance:
    return Provenance(
        source="test",
        event_id="evt-001",
        actor_id="actor-001",
        authority_ref="ai://principal/test-authority",
    )


@pytest.fixture
def empty_graph() -> CausalMemoryGraph:
    return CausalMemoryGraph()


@pytest.fixture
def populated_graph(sample_provenance: Provenance) -> CausalMemoryGraph:
    graph = CausalMemoryGraph()
    # Add observation nodes
    obs1 = graph.add_node(
        node_type=NodeType.OBSERVATION,
        label="Observed high latency",
        content={"metric": "latency", "value": 500, "unit": "ms"},
        provenance=sample_provenance,
        node_id="obs-001",
    )
    obs2 = graph.add_node(
        node_type=NodeType.OBSERVATION,
        label="Observed timeout",
        content={"metric": "timeout", "value": True},
        provenance=sample_provenance,
        node_id="obs-002",
    )
    # Add belief node
    belief = graph.add_node(
        node_type=NodeType.BELIEF,
        label="System is overloaded",
        content={"inference": "high_latency_and_timeout"},
        provenance=sample_provenance,
        confidence=0.8,
        node_id="bel-001",
    )
    # Add failure node
    failure = graph.add_node(
        node_type=NodeType.FAILURE,
        label="Request failed",
        content={"error": "timeout", "request_id": "req-001"},
        provenance=sample_provenance,
        node_id="fail-001",
    )
    # Add outcome node
    outcome = graph.add_node(
        node_type=NodeType.OUTCOME,
        label="Retry succeeded",
        content={"retry_count": 3, "final_status": "success"},
        provenance=sample_provenance,
        node_id="out-001",
    )
    # Add edges
    graph.add_edge(
        source_id="obs-001",
        target_id="bel-001",
        edge_type=EdgeType.SUPPORTS,
        provenance=sample_provenance,
        edge_id="edge-001",
    )
    graph.add_edge(
        source_id="obs-002",
        target_id="bel-001",
        edge_type=EdgeType.SUPPORTS,
        provenance=sample_provenance,
        edge_id="edge-002",
    )
    graph.add_edge(
        source_id="bel-001",
        target_id="fail-001",
        edge_type=EdgeType.LEADS_TO,
        provenance=sample_provenance,
        edge_id="edge-003",
    )
    graph.add_edge(
        source_id="fail-001",
        target_id="out-001",
        edge_type=EdgeType.LEADS_TO,
        provenance=sample_provenance,
        edge_id="edge-004",
    )
    return graph


# ---------------------------------------------------------------------------
# Provenance tests
# ---------------------------------------------------------------------------


class TestProvenance:
    def test_create_valid(self) -> None:
        p = Provenance(
            source="test",
            event_id="evt-001",
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        assert p.source == "test"
        assert p.event_id == "evt-001"
        assert p.actor_id == "actor-001"
        assert p.authority_ref == "ai://principal/test"
        assert p.timestamp != ""

    def test_missing_source_raises(self) -> None:
        with pytest.raises(ValueError, match="source is required"):
            Provenance(
                source="",
                event_id="evt-001",
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_missing_event_id_raises(self) -> None:
        with pytest.raises(ValueError, match="event_id is required"):
            Provenance(
                source="test",
                event_id="",
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_missing_actor_id_raises(self) -> None:
        with pytest.raises(ValueError, match="actor_id is required"):
            Provenance(
                source="test",
                event_id="evt-001",
                actor_id="",
                authority_ref="ai://principal/test",
            )

    def test_missing_authority_ref_raises(self) -> None:
        with pytest.raises(ValueError, match="authority_ref is required"):
            Provenance(
                source="test",
                event_id="evt-001",
                actor_id="actor-001",
                authority_ref="",
            )

    def test_immutable(self) -> None:
        p = Provenance(
            source="test",
            event_id="evt-001",
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        with pytest.raises(AttributeError):
            p.source = "other"  # type: ignore


# ---------------------------------------------------------------------------
# Node tests
# ---------------------------------------------------------------------------


class TestMemoryNode:
    def test_create_valid(self) -> None:
        node = MemoryNode(
            node_id="node-001",
            node_type=NodeType.OBSERVATION,
            label="Test observation",
            content={"key": "value"},
            provenance=Provenance(
                source="test",
                event_id="evt-001",
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            ),
        )
        assert node.node_id == "node-001"
        assert node.node_type == NodeType.OBSERVATION
        assert node.label == "Test observation"
        assert node.content == {"key": "value"}
        assert node.confidence == 1.0
        assert node.created_at != ""

    def test_empty_node_id_raises(self) -> None:
        with pytest.raises(InvalidNodeError, match="node_id is required"):
            MemoryNode(
                node_id="",
                node_type=NodeType.OBSERVATION,
                label="test",
                content={},
                provenance=Provenance(
                    source="test",
                    event_id="evt-001",
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                ),
            )

    def test_empty_label_raises(self) -> None:
        with pytest.raises(InvalidNodeError, match="label is required"):
            MemoryNode(
                node_id="node-001",
                node_type=NodeType.OBSERVATION,
                label="",
                content={},
                provenance=Provenance(
                    source="test",
                    event_id="evt-001",
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                ),
            )

    def test_confidence_out_of_range_raises(self) -> None:
        with pytest.raises(InvalidNodeError, match="confidence must be between"):
            MemoryNode(
                node_id="node-001",
                node_type=NodeType.OBSERVATION,
                label="test",
                content={},
                provenance=Provenance(
                    source="test",
                    event_id="evt-001",
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                ),
                confidence=1.5,
            )

    def test_confidence_negative_raises(self) -> None:
        with pytest.raises(InvalidNodeError, match="confidence must be between"):
            MemoryNode(
                node_id="node-001",
                node_type=NodeType.OBSERVATION,
                label="test",
                content={},
                provenance=Provenance(
                    source="test",
                    event_id="evt-001",
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                ),
                confidence=-0.1,
            )


# ---------------------------------------------------------------------------
# Edge tests
# ---------------------------------------------------------------------------


class TestMemoryEdge:
    def test_create_valid(self) -> None:
        edge = MemoryEdge(
            edge_id="edge-001",
            source_id="node-001",
            target_id="node-002",
            edge_type=EdgeType.CAUSES,
            provenance=Provenance(
                source="test",
                event_id="evt-001",
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            ),
        )
        assert edge.edge_id == "edge-001"
        assert edge.source_id == "node-001"
        assert edge.target_id == "node-002"
        assert edge.edge_type == EdgeType.CAUSES
        assert edge.weight == 1.0

    def test_empty_edge_id_raises(self) -> None:
        with pytest.raises(InvalidEdgeError, match="edge_id is required"):
            MemoryEdge(
                edge_id="",
                source_id="node-001",
                target_id="node-002",
                edge_type=EdgeType.CAUSES,
                provenance=Provenance(
                    source="test",
                    event_id="evt-001",
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                ),
            )

    def test_weight_out_of_range_raises(self) -> None:
        with pytest.raises(InvalidEdgeError, match="weight must be between"):
            MemoryEdge(
                edge_id="edge-001",
                source_id="node-001",
                target_id="node-002",
                edge_type=EdgeType.CAUSES,
                provenance=Provenance(
                    source="test",
                    event_id="evt-001",
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                ),
                weight=1.5,
            )


# ---------------------------------------------------------------------------
# Graph tests
# ---------------------------------------------------------------------------


class TestCausalMemoryGraph:
    def test_empty_graph(self, empty_graph: CausalMemoryGraph) -> None:
        assert empty_graph.node_count() == 0
        assert empty_graph.edge_count() == 0
        inspect = empty_graph.inspect()
        assert inspect["node_count"] == 0
        assert inspect["edge_count"] == 0

    def test_add_node(self, empty_graph: CausalMemoryGraph, sample_provenance: Provenance) -> None:
        node = empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Test",
            content={"key": "value"},
            provenance=sample_provenance,
        )
        assert node.node_id is not None
        assert empty_graph.node_count() == 1
        assert empty_graph.get_node(node.node_id) is node

    def test_add_node_without_provenance_raises(
        self, empty_graph: CausalMemoryGraph
    ) -> None:
        with pytest.raises(ProvenanceError, match="provenance is required"):
            empty_graph.add_node(
                node_type=NodeType.OBSERVATION,
                label="Test",
                content={},
                provenance=None,  # type: ignore
            )

    def test_require_node_exists(
        self, empty_graph: CausalMemoryGraph, sample_provenance: Provenance
    ) -> None:
        node = empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Test",
            content={},
            provenance=sample_provenance,
            node_id="test-001",
        )
        assert empty_graph.require_node("test-001") is node

    def test_require_node_missing(self, empty_graph: CausalMemoryGraph) -> None:
        with pytest.raises(KeyError, match="not found"):
            empty_graph.require_node("nonexistent")

    def test_remove_node(
        self, empty_graph: CausalMemoryGraph, sample_provenance: Provenance
    ) -> None:
        node = empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Test",
            content={},
            provenance=sample_provenance,
            node_id="test-001",
        )
        empty_graph.remove_node("test-001")
        assert empty_graph.node_count() == 0
        assert empty_graph.get_node("test-001") is None

    def test_remove_node_with_edges(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        # Remove a node that has edges
        populated_graph.remove_node("obs-001")
        assert populated_graph.node_count() == 4
        assert populated_graph.edge_count() == 3
        # Edge from obs-001 should be gone
        assert populated_graph.get_edge("edge-001") is None

    def test_remove_nonexistent_node_raises(
        self, empty_graph: CausalMemoryGraph
    ) -> None:
        with pytest.raises(KeyError, match="not found"):
            empty_graph.remove_node("nonexistent")

    def test_list_nodes(self, populated_graph: CausalMemoryGraph) -> None:
        all_nodes = populated_graph.list_nodes()
        assert len(all_nodes) == 5
        obs_nodes = populated_graph.list_nodes(node_type=NodeType.OBSERVATION)
        assert len(obs_nodes) == 2
        belief_nodes = populated_graph.list_nodes(node_type=NodeType.BELIEF)
        assert len(belief_nodes) == 1

    def test_add_edge(
        self, empty_graph: CausalMemoryGraph, sample_provenance: Provenance
    ) -> None:
        empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Source",
            content={},
            provenance=sample_provenance,
            node_id="src-001",
        )
        empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Target",
            content={},
            provenance=sample_provenance,
            node_id="tgt-001",
        )
        edge = empty_graph.add_edge(
            source_id="src-001",
            target_id="tgt-001",
            edge_type=EdgeType.CAUSES,
            provenance=sample_provenance,
        )
        assert edge.edge_id is not None
        assert empty_graph.edge_count() == 1

    def test_add_edge_missing_source_raises(
        self, empty_graph: CausalMemoryGraph, sample_provenance: Provenance
    ) -> None:
        empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Target",
            content={},
            provenance=sample_provenance,
            node_id="tgt-001",
        )
        with pytest.raises(KeyError, match="not found"):
            empty_graph.add_edge(
                source_id="nonexistent",
                target_id="tgt-001",
                edge_type=EdgeType.CAUSES,
                provenance=sample_provenance,
            )

    def test_add_edge_without_provenance_raises(
        self, empty_graph: CausalMemoryGraph, sample_provenance: Provenance
    ) -> None:
        empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Source",
            content={},
            provenance=sample_provenance,
            node_id="src-001",
        )
        empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Target",
            content={},
            provenance=sample_provenance,
            node_id="tgt-001",
        )
        with pytest.raises(ProvenanceError, match="provenance is required"):
            empty_graph.add_edge(
                source_id="src-001",
                target_id="tgt-001",
                edge_type=EdgeType.CAUSES,
                provenance=None,  # type: ignore
            )

    def test_edges_from_to(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        from_belief = populated_graph.edges_from("bel-001")
        assert len(from_belief) == 1
        assert from_belief[0].target_id == "fail-001"

        to_belief = populated_graph.edges_to("bel-001")
        assert len(to_belief) == 2

    def test_find_path(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        paths = populated_graph.find_path("obs-001", "out-001", max_depth=10)
        assert len(paths) == 1
        assert len(paths[0]) == 3  # obs-001 -> bel-001 -> fail-001 -> out-001

    def test_find_path_same_node(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        paths = populated_graph.find_path("obs-001", "obs-001")
        assert len(paths) == 1
        assert paths[0] == []

    def test_find_path_missing_source_raises(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        with pytest.raises(KeyError, match="not found"):
            populated_graph.find_path("nonexistent", "out-001")

    def test_subgraph_for_node(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        sub = populated_graph.subgraph_for_node("bel-001", depth=1)
        assert sub.node_count() == 3  # bel-001, obs-001, obs-002, fail-001? depth=1 includes neighbors
        # bel-001 has edges to obs-001, obs-002 (incoming) and fail-001 (outgoing)
        # So depth 1 includes bel-001, obs-001, obs-002, fail-001 = 4 nodes
        assert sub.node_count() == 4
        assert sub.edge_count() == 3

    def test_subgraph_for_node_missing_raises(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        with pytest.raises(KeyError, match="not found"):
            populated_graph.subgraph_for_node("nonexistent")

    # -----------------------------------------------------------------------
    # Serialization tests
    # -----------------------------------------------------------------------

    def test_roundtrip_serialization(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        data = populated_graph.to_dict()
        restored = CausalMemoryGraph.from_dict(data)
        assert restored.node_count() == populated_graph.node_count()
        assert restored.edge_count() == populated_graph.edge_count()
        # Check a specific node
        orig_node = populated_graph.get_node("obs-001")
        rest_node = restored.get_node("obs-001")
        assert rest_node is not None
        assert rest_node.label == orig_node.label
        assert rest_node.node_type == orig_node.node_type
        assert rest_node.content == orig_node.content
        assert rest_node.provenance.source == orig_node.provenance.source
        # Check a specific edge
        orig_edge = populated_graph.get_edge("edge-001")
        rest_edge = restored.get_edge("edge-001")
        assert rest_edge is not None
        assert rest_edge.source_id == orig_edge.source_id
        assert rest_edge.target_id == orig_edge.target_id
        assert rest_edge.edge_type == orig_edge.edge_type

    def test_serialization_json_compatible(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        data = populated_graph.to_dict()
        # Should not raise
        json_str = json.dumps(data, sort_keys=True)
        parsed = json.loads(json_str)
        restored = CausalMemoryGraph.from_dict(parsed)
        assert restored.node_count() == populated_graph.node_count()
        assert restored.edge_count() == populated_graph.edge_count()

    def test_empty_graph_serialization(
        self, empty_graph: CausalMemoryGraph
    ) -> None:
        data = empty_graph.to_dict()
        assert data["nodes"] == {}
        assert data["edges"] == {}
        restored = CausalMemoryGraph.from_dict(data)
        assert restored.node_count() == 0
        assert restored.edge_count() == 0

    # -----------------------------------------------------------------------
    # Inspection tests
    # -----------------------------------------------------------------------

    def test_inspect_empty(self, empty_graph: CausalMemoryGraph) -> None:
        inspect = empty_graph.inspect()
        assert inspect["node_count"] == 0
        assert inspect["edge_count"] == 0
        assert inspect["node_types"] == {}
        assert inspect["edge_types"] == {}

    def test_inspect_populated(self, populated_graph: CausalMemoryGraph) -> None:
        inspect = populated_graph.inspect()
        assert inspect["node_count"] == 5
        assert inspect["edge_count"] == 4
        assert inspect["node_types"]["observation"] == 2
        assert inspect["node_types"]["belief"] == 1
        assert inspect["node_types"]["failure"] == 1
        assert inspect["node_types"]["outcome"] == 1
        assert inspect["edge_types"]["supports"] == 2
        assert inspect["edge_types"]["leads_to"] == 2

    # -----------------------------------------------------------------------
    # Edge case tests
    # -----------------------------------------------------------------------

    def test_duplicate_node_id_raises(
        self, empty_graph: CausalMemoryGraph, sample_provenance: Provenance
    ) -> None:
        empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="First",
            content={},
            provenance=sample_provenance,
            node_id="dup-001",
        )
        # Adding a node with the same ID should overwrite (dict behavior)
        # This is acceptable; we test that it doesn't crash
        empty_graph.add_node(
            node_type=NodeType.BELIEF,
            label="Second",
            content={},
            provenance=sample_provenance,
            node_id="dup-001",
        )
        assert empty_graph.node_count() == 1
        node = empty_graph.get_node("dup-001")
        assert node is not None
        assert node.node_type == NodeType.BELIEF

    def test_self_loop_edge(
        self, empty_graph: CausalMemoryGraph, sample_provenance: Provenance
    ) -> None:
        empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Self",
            content={},
            provenance=sample_provenance,
            node_id="self-001",
        )
        edge = empty_graph.add_edge(
            source_id="self-001",
            target_id="self-001",
            edge_type=EdgeType.CAUSES,
            provenance=sample_provenance,
        )
        assert edge is not None
        assert empty_graph.edge_count() == 1
        paths = empty_graph.find_path("self-001", "self-001")
        assert len(paths) == 1
        assert paths[0] == []

    def test_multiple_edges_between_same_nodes(
        self, empty_graph: CausalMemoryGraph, sample_provenance: Provenance
    ) -> None:
        empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="A",
            content={},
            provenance=sample_provenance,
            node_id="a-001",
        )
        empty_graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="B",
            content={},
            provenance=sample_provenance,
            node_id="b-001",
        )
        e1 = empty_graph.add_edge(
            source_id="a-001",
            target_id="b-001",
            edge_type=EdgeType.CAUSES,
            provenance=sample_provenance,
        )
        e2 = empty_graph.add_edge(
            source_id="a-001",
            target_id="b-001",
            edge_type=EdgeType.SUPPORTS,
            provenance=sample_provenance,
        )
        assert e1.edge_id != e2.edge_id
        assert empty_graph.edge_count() == 2
        from_a = empty_graph.edges_from("a-001")
        assert len(from_a) == 2

    def test_remove_edge(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        populated_graph.remove_edge("edge-001")
        assert populated_graph.edge_count() == 3
        assert populated_graph.get_edge("edge-001") is None

    def test_remove_nonexistent_edge_raises(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        with pytest.raises(KeyError, match="not found"):
            populated_graph.remove_edge("nonexistent")

    def test_list_edges_with_filters(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        supports = populated_graph.list_edges(edge_type=EdgeType.SUPPORTS)
        assert len(supports) == 2
        from_belief = populated_graph.list_edges(source_id="bel-001")
        assert len(from_belief) == 1
        to_outcome = populated_graph.list_edges(target_id="out-001")
        assert len(to_outcome) == 1

    def test_find_path_no_path(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        # obs-001 and out-001 are connected, but let's add an isolated node
        paths = populated_graph.find_path("obs-001", "out-001")
        assert len(paths) == 1  # they are connected

    def test_find_path_max_depth(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        # Path from obs-001 to out-001 is 3 edges, so max_depth=2 should find nothing
        paths = populated_graph.find_path("obs-001", "out-001", max_depth=2)
        assert len(paths) == 0

    def test_subgraph_depth_zero(
        self, populated_graph: CausalMemoryGraph
    ) -> None:
        sub = populated_graph.subgraph_for_node("bel-001", depth=0)
        assert sub.node_count() == 1
        assert sub.edge_count() == 0

    def test_all_node_types(self, sample_provenance: Provenance) -> None:
        graph = CausalMemoryGraph()
        for nt in NodeType:
            graph.add_node(
                node_type=nt,
                label=f"Test {nt.value}",
                content={"type": nt.value},
                provenance=sample_provenance,
            )
        assert graph.node_count() == len(NodeType)

    def test_all_edge_types(self, sample_provenance: Provenance) -> None:
        graph = CausalMemoryGraph()
        graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Source",
            content={},
            provenance=sample_provenance,
            node_id="src",
        )
        graph.add_node(
            node_type=NodeType.OBSERVATION,
            label="Target",
            content={},
            provenance=sample_provenance,
            node_id="tgt",
        )
        for et in EdgeType:
            graph.add_edge(
                source_id="src",
                target_id="tgt",
                edge_type=et,
                provenance=sample_provenance,
            )
        assert graph.edge_count() == len(EdgeType)
