"""
Tests for the ReputationGraph module.

Covers:
- Node creation, retrieval, and listing
- Edge creation with all edge types
- Reputation scoring by capability, verifier, domain, and counterparty
- Overall scoring
- Top agents by capability
- Serialization
- Error cases (invalid types, missing nodes)
"""

import json
import os
import tempfile
import pytest

from agent_environment_lab.ai_native.reputation_graph import (
    ReputationGraph,
    ReputationNode,
    ReputationEdge,
    ReputationScore,
    InvalidNodeTypeError,
    InvalidEdgeTypeError,
    NodeNotFoundError,
    NODE_TYPES,
    EDGE_TYPES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def graph() -> ReputationGraph:
    """Create an in-memory ReputationGraph for testing."""
    g = ReputationGraph(":memory:")
    yield g
    g.close()


@pytest.fixture
def populated_graph(graph: ReputationGraph) -> ReputationGraph:
    """Create a graph with some nodes and edges for query tests."""
    # Add agents
    graph.add_node(ReputationNode(node_id="agent_alpha", node_type="agent", label="Alpha"))
    graph.add_node(ReputationNode(node_id="agent_beta", node_type="agent", label="Beta"))
    graph.add_node(ReputationNode(node_id="agent_gamma", node_type="agent", label="Gamma"))

    # Add capabilities
    graph.add_node(ReputationNode(node_id="cap_code_review", node_type="capability", label="Code Review"))
    graph.add_node(ReputationNode(node_id="cap_data_analysis", node_type="capability", label="Data Analysis"))

    # Add verifiers
    graph.add_node(ReputationNode(node_id="verifier_v1", node_type="verifier", label="Verifier V1"))

    # Add domains
    graph.add_node(ReputationNode(node_id="domain_security", node_type="domain", label="Security"))

    # Add counterparties
    graph.add_node(ReputationNode(node_id="counterparty_corp", node_type="counterparty", label="Corp"))

    # Add edges: agent_alpha -> cap_code_review (successes and failures)
    graph.record_success("agent_alpha", "cap_code_review", weight=2.0)
    graph.record_success("agent_alpha", "cap_code_review", weight=1.0)
    graph.record_failure("agent_alpha", "cap_code_review", weight=0.5)

    # agent_beta -> cap_code_review (success only)
    graph.record_success("agent_beta", "cap_code_review", weight=3.0)

    # agent_gamma -> cap_data_analysis (mixed)
    graph.record_success("agent_gamma", "cap_data_analysis", weight=1.0)
    graph.record_failure("agent_gamma", "cap_data_analysis", weight=1.0)

    # verifier_v1 -> agent_alpha (verification pass/fail)
    graph.record_verification_pass("verifier_v1", "agent_alpha", weight=1.0)
    graph.record_verification_fail("verifier_v1", "agent_alpha", weight=0.5)

    # agent_alpha -> domain_security (endorsement)
    graph.record_endorsement("agent_alpha", "domain_security", weight=1.0)

    # agent_alpha -> counterparty_corp (dispute)
    graph.record_dispute("agent_alpha", "counterparty_corp", weight=1.0)

    return graph


# ---------------------------------------------------------------------------
# Node tests
# ---------------------------------------------------------------------------


class TestNodeCreation:
    def test_add_and_get_node(self, graph: ReputationGraph) -> None:
        node = ReputationNode(node_id="agent_1", node_type="agent", label="Agent One")
        graph.add_node(node)
        retrieved = graph.get_node("agent_1")
        assert retrieved is not None
        assert retrieved.node_id == "agent_1"
        assert retrieved.node_type == "agent"
        assert retrieved.label == "Agent One"

    def test_add_node_with_metadata(self, graph: ReputationGraph) -> None:
        node = ReputationNode(
            node_id="agent_2",
            node_type="agent",
            label="Agent Two",
            metadata={"skill": "coding", "level": 5},
        )
        graph.add_node(node)
        retrieved = graph.get_node("agent_2")
        assert retrieved is not None
        assert retrieved.metadata == {"skill": "coding", "level": 5}

    def test_get_node_not_found(self, graph: ReputationGraph) -> None:
        assert graph.get_node("nonexistent") is None

    def test_require_node_not_found(self, graph: ReputationGraph) -> None:
        with pytest.raises(NodeNotFoundError, match="nonexistent"):
            graph.require_node("nonexistent")

    def test_get_or_create_node_existing(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="agent_x", node_type="agent", label="X"))
        node = graph.get_or_create_node("agent_x", "agent", label="Should Not Change")
        assert node.label == "X"

    def test_get_or_create_node_new(self, graph: ReputationGraph) -> None:
        node = graph.get_or_create_node("agent_y", "agent", label="Y")
        assert node.node_id == "agent_y"
        assert node.node_type == "agent"
        assert node.label == "Y"

    def test_list_nodes(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="a1", node_type="agent"))
        graph.add_node(ReputationNode(node_id="c1", node_type="capability"))
        graph.add_node(ReputationNode(node_id="v1", node_type="verifier"))
        all_nodes = graph.list_nodes()
        assert len(all_nodes) == 3
        agents = graph.list_nodes(node_type="agent")
        assert len(agents) == 1
        assert agents[0].node_id == "a1"

    def test_remove_node(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="agent_r", node_type="agent"))
        graph.record_success("agent_r", "agent_r")  # self-edge
        graph.remove_node("agent_r")
        assert graph.get_node("agent_r") is None
        # Edge should also be gone
        assert len(graph.get_edges(source_id="agent_r")) == 0

    def test_invalid_node_type(self) -> None:
        with pytest.raises(InvalidNodeTypeError, match="Invalid node type"):
            ReputationNode(node_id="bad", node_type="invalid_type")

    def test_empty_node_id(self) -> None:
        with pytest.raises(ValueError, match="node_id must be non-empty"):
            ReputationNode(node_id="", node_type="agent")


# ---------------------------------------------------------------------------
# Edge tests
# ---------------------------------------------------------------------------


class TestEdgeCreation:
    def test_add_edge(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="src", node_type="agent"))
        graph.add_node(ReputationNode(node_id="tgt", node_type="capability"))
        edge = graph.add_edge(ReputationEdge(
            source_id="src",
            target_id="tgt",
            edge_type="success",
            weight=1.0,
        ))
        assert edge.source_id == "src"
        assert edge.target_id == "tgt"
        assert edge.edge_type == "success"
        assert edge.weight == 1.0

    def test_add_edge_missing_source(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="tgt", node_type="capability"))
        with pytest.raises(NodeNotFoundError, match="missing_src"):
            graph.add_edge(ReputationEdge(
                source_id="missing_src",
                target_id="tgt",
                edge_type="success",
            ))

    def test_add_edge_missing_target(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="src", node_type="agent"))
        with pytest.raises(NodeNotFoundError, match="missing_tgt"):
            graph.add_edge(ReputationEdge(
                source_id="src",
                target_id="missing_tgt",
                edge_type="success",
            ))

    def test_invalid_edge_type(self) -> None:
        with pytest.raises(InvalidEdgeTypeError, match="Invalid edge type"):
            ReputationEdge(source_id="a", target_id="b", edge_type="invalid_type")

    def test_empty_source_id(self) -> None:
        with pytest.raises(ValueError, match="source_id must be non-empty"):
            ReputationEdge(source_id="", target_id="b", edge_type="success")

    def test_empty_target_id(self) -> None:
        with pytest.raises(ValueError, match="target_id must be non-empty"):
            ReputationEdge(source_id="a", target_id="", edge_type="success")

    def test_all_edge_types(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="a", node_type="agent"))
        graph.add_node(ReputationNode(node_id="b", node_type="agent"))
        for et in EDGE_TYPES:
            edge = ReputationEdge(source_id="a", target_id="b", edge_type=et)
            graph.add_edge(edge)
        edges = graph.get_edges()
        assert len(edges) == len(EDGE_TYPES)

    def test_get_edges_filtered(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="a", node_type="agent"))
        graph.add_node(ReputationNode(node_id="b", node_type="agent"))
        graph.add_node(ReputationNode(node_id="c", node_type="agent"))
        graph.record_success("a", "b")
        graph.record_failure("a", "c")
        graph.record_success("b", "c")

        # Filter by source
        edges = graph.get_edges(source_id="a")
        assert len(edges) == 2

        # Filter by target
        edges = graph.get_edges(target_id="c")
        assert len(edges) == 2

        # Filter by type
        edges = graph.get_edges(edge_type="success")
        assert len(edges) == 2

        # Filter by all three
        edges = graph.get_edges(source_id="a", target_id="b", edge_type="success")
        assert len(edges) == 1


# ---------------------------------------------------------------------------
# Reputation scoring tests
# ---------------------------------------------------------------------------


class TestReputationScoring:
    def test_score_for_agent_by_capability(self, populated_graph: ReputationGraph) -> None:
        score = populated_graph.score_for_agent_by_capability("agent_alpha", "cap_code_review")
        assert score.node_id == "cap_code_review"
        assert score.node_type == "capability"
        # agent_alpha has 2 successes (2+1=3) and 1 failure (0.5) -> total=3.5, positive=3.0, negative=0.5
        assert score.total_weight == 3.5
        assert score.positive_weight == 3.0
        assert score.negative_weight == 0.5
        assert score.score == 2.5
        assert score.edge_count == 3

    def test_score_for_agent_by_verifier(self, populated_graph: ReputationGraph) -> None:
        score = populated_graph.score_for_agent_by_verifier("agent_alpha", "verifier_v1")
        assert score.node_id == "agent_alpha"
        # verifier_v1 -> agent_alpha: 1 pass (1.0) + 1 fail (0.5) -> total=1.5, positive=1.0, negative=0.5
        assert score.total_weight == 1.5
        assert score.positive_weight == 1.0
        assert score.negative_weight == 0.5
        assert score.score == 0.5

    def test_score_for_agent_by_domain(self, populated_graph: ReputationGraph) -> None:
        score = populated_graph.score_for_agent_by_domain("agent_alpha", "domain_security")
        assert score.node_id == "domain_security"
        # agent_alpha -> domain_security: 1 endorsement (1.0)
        assert score.total_weight == 1.0
        assert score.positive_weight == 1.0
        assert score.negative_weight == 0.0
        assert score.score == 1.0

    def test_score_for_agent_by_counterparty(self, populated_graph: ReputationGraph) -> None:
        score = populated_graph.score_for_agent_by_counterparty("agent_alpha", "counterparty_corp")
        assert score.node_id == "counterparty_corp"
        # agent_alpha -> counterparty_corp: 1 dispute (1.0) -> negative
        assert score.total_weight == 1.0
        assert score.positive_weight == 0.0
        assert score.negative_weight == 1.0
        assert score.score == -1.0

    def test_overall_score(self, populated_graph: ReputationGraph) -> None:
        score = populated_graph.overall_score("agent_alpha")
        assert score.node_id == "agent_alpha"
        assert score.node_type == "agent"
        # agent_alpha has outgoing edges: 2 success (3.0), 1 failure (0.5), 1 endorsement (1.0), 1 dispute (1.0)
        # Also incoming edges: 1 verification_pass (1.0), 1 verification_fail (0.5)
        # Outgoing: total=5.5, positive=4.0, negative=1.5
        # Incoming counted in edge_count but not weight
        assert score.edge_count >= 6  # 4 outgoing + 2 incoming
        assert score.total_weight == 5.5
        assert score.positive_weight == 4.0
        assert score.negative_weight == 1.5
        assert score.score == 2.5

    def test_overall_score_no_edges(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="lonely", node_type="agent"))
        score = graph.overall_score("lonely")
        assert score.total_weight == 0.0
        assert score.score == 0.0
        assert score.edge_count == 0

    def test_top_agents_by_capability(self, populated_graph: ReputationGraph) -> None:
        top = populated_graph.top_agents_by_capability("cap_code_review", limit=5)
        assert len(top) == 2
        # agent_beta has 3.0 positive, agent_alpha has 3.0 positive - 0.5 negative = 2.5
        assert top[0].node_id == "agent_beta"
        assert top[0].score == 3.0
        assert top[1].node_id == "agent_alpha"
        assert top[1].score == 2.5

    def test_top_agents_by_capability_empty(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="cap_none", node_type="capability"))
        top = graph.top_agents_by_capability("cap_none")
        assert top == []

    def test_success_rate(self) -> None:
        score = ReputationScore(node_id="test", node_type="agent", total_weight=10.0, positive_weight=7.0, negative_weight=3.0)
        assert score.success_rate == 0.7

    def test_success_rate_zero(self) -> None:
        score = ReputationScore(node_id="test", node_type="agent")
        assert score.success_rate == 0.0


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_dict(self, populated_graph: ReputationGraph) -> None:
        data = populated_graph.to_dict()
        assert data["schema_version"] == "1.0.0"
        assert len(data["nodes"]) == 8  # 3 agents + 2 capabilities + 1 verifier + 1 domain + 1 counterparty
        assert len(data["edges"]) == 8  # as defined in fixture

    def test_to_json(self, populated_graph: ReputationGraph) -> None:
        json_str = populated_graph.to_json()
        data = json.loads(json_str)
        assert data["schema_version"] == "1.0.0"
        assert len(data["nodes"]) == 8
        assert len(data["edges"]) == 8

    def test_clear(self, populated_graph: ReputationGraph) -> None:
        populated_graph.clear()
        assert len(populated_graph.list_nodes()) == 0
        assert len(populated_graph.get_edges()) == 0


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_self_edge(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="self", node_type="agent"))
        edge = graph.record_success("self", "self", weight=1.0)
        assert edge.source_id == "self"
        assert edge.target_id == "self"
        score = graph.overall_score("self")
        assert score.total_weight == 1.0
        assert score.positive_weight == 1.0

    def test_multiple_edges_same_pair(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="a", node_type="agent"))
        graph.add_node(ReputationNode(node_id="b", node_type="agent"))
        graph.record_success("a", "b", weight=1.0)
        graph.record_success("a", "b", weight=2.0)
        graph.record_failure("a", "b", weight=0.5)
        score = graph.score_for_agent_by_counterparty("a", "b")
        assert score.total_weight == 3.5
        assert score.positive_weight == 3.0
        assert score.negative_weight == 0.5
        assert score.edge_count == 3

    def test_no_nodes(self, graph: ReputationGraph) -> None:
        assert graph.list_nodes() == []
        assert graph.get_edges() == []

    def test_remove_nonexistent_node(self, graph: ReputationGraph) -> None:
        # Should not raise
        graph.remove_node("nonexistent")

    def test_negative_weight(self, graph: ReputationGraph) -> None:
        graph.add_node(ReputationNode(node_id="a", node_type="agent"))
        graph.add_node(ReputationNode(node_id="b", node_type="agent"))
        # Negative weight is allowed; it will affect scoring
        edge = graph.record_success("a", "b", weight=-5.0)
        assert edge.weight == -5.0
        score = graph.score_for_agent_by_counterparty("a", "b")
        assert score.total_weight == -5.0
        assert score.positive_weight == -5.0
        assert score.score == -5.0

    def test_large_graph_performance(self, graph: ReputationGraph) -> None:
        """Test that adding many nodes and edges works."""
        n = 100
        for i in range(n):
            graph.add_node(ReputationNode(node_id=f"agent_{i}", node_type="agent"))
        for i in range(n - 1):
            graph.record_success(f"agent_{i}", f"agent_{i+1}", weight=1.0)
        assert len(graph.list_nodes()) == n
        assert len(graph.get_edges()) == n - 1

    def test_serialization_roundtrip(self, populated_graph: ReputationGraph) -> None:
        """Test that to_dict produces consistent output."""
        data1 = populated_graph.to_dict()
        data2 = populated_graph.to_dict()
        assert data1 == data2
