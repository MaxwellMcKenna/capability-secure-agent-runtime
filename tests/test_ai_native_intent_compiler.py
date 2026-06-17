"""
Tests for IntentCompiler module.

Covers:
- Successful compilation of a mission into an intent graph
- Graph structure: node types, edge types, required relationships
- Serialization round-trip (to_dict/from_dict)
- Edge case: mission with no goals (should still have mission node)
- Failure: missing mission_id, name, or owner raises InvalidMissionError
- That authority (owner) is recorded in the mission node
- Proof nodes generated for certain constraint types
"""

import json

import pytest

from agent_environment_lab.ai_native.intent_compiler import (
    IntentCompiler,
    IntentGraph,
    IntentGraphNode,
    IntentGraphEdge,
    IntentCompilerError,
    InvalidMissionError,
)
from agent_environment_lab.ai_native.mission_command_api import (
    Mission,
    Goal,
    Constraint,
    ResourceNeeds,
    StopCondition,
    RiskTolerance,
    ApprovalPolicy,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_sample_mission() -> Mission:
    """Create a well-formed Mission for testing."""
    mission = Mission(
        mission_id="test-mission-1",
        name="Sample Mission",
        description="A test mission",
        owner="agent-1",
        goals=[
            Goal(description="Goal A", priority="high"),
            Goal(description="Goal B", priority="normal"),
        ],
        constraints=[
            Constraint(constraint_type="max_cost", config={"max_cost": 100}, enabled=True),
            Constraint(constraint_type="require_capability", config={"capabilities": ["read", "write"]}, enabled=True),
        ],
        resources=[ResourceNeeds(resource_type="cpu_time", amount=10.0, unit="seconds")],
        stop_conditions=[StopCondition(stop_type="time_limit", target="elapsed", threshold=3600)],
        risk_tolerance=RiskTolerance(max_overall_score=0.5),
        approval_policy=ApprovalPolicy(require_approval_for_start=True),
    )
    return mission


def assert_graph_invariants(graph: IntentGraph) -> None:
    """Check basic graph structure invariants."""
    assert graph.graph_id != ""
    assert graph.nodes
    node_ids = {n.node_id for n in graph.nodes}
    # Every edge must reference existing nodes
    for edge in graph.edges:
        assert edge.source in node_ids, f"Edge source {edge.source} not in nodes"
        assert edge.target in node_ids, f"Edge target {edge.target} not in nodes"
    # No duplicate node IDs
    assert len(node_ids) == len(graph.nodes)
    # All node types are valid
    for node in graph.nodes:
        assert node.node_type in VALID_NODE_TYPES
    # All edge types are valid
    for edge in graph.edges:
        assert edge.edge_type in VALID_EDGE_TYPES


VALID_NODE_TYPES = frozenset({
    "mission", "goal", "constraint", "resource",
    "stop_condition", "approval_policy", "risk_tolerance", "proof",
})
VALID_EDGE_TYPES = frozenset({
    "contains", "depends_on", "requires", "constrains", "governs", "applies_to",
})


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestIntentCompiler:
    """Test suite for IntentCompiler."""

    def test_compile_successful(self):
        """A full mission compiles to a valid graph."""
        mission = make_sample_mission()
        graph = IntentCompiler.compile(mission)
        assert_graph_invariants(graph)
        # Should have at least 1 mission, 2 goals, 2 constraints, 1 resource,
        # 1 stop condition, 1 approval policy, 1 risk tolerance, possibly proofs
        node_types = {n.node_type for n in graph.nodes}
        assert "mission" in node_types
        assert "goal" in node_types
        assert "constraint" in node_types
        assert "resource" in node_types
        assert "stop_condition" in node_types
        assert "approval_policy" in node_types
        assert "risk_tolerance" in node_types
        # Proofs expected because require_capability constraint exists
        # but our current heuristic may not add it if not in enabled list;
        # we'll just assert that proof nodes exist (there should be one for require_capability)
        assert "proof" in node_types

        # Check edges
        edge_types = {e.edge_type for e in graph.edges}
        assert "contains" in edge_types
        assert "constrains" in edge_types
        assert "requires" in edge_types
        assert "applies_to" in edge_types
        assert "governs" in edge_types

    def test_mission_node_contains_authority(self):
        """The mission node records the owner as authority."""
        mission = make_sample_mission()
        graph = IntentCompiler.compile(mission)
        mission_node = next(n for n in graph.nodes if n.node_type == "mission")
        assert mission_node.properties["owner"] == "agent-1"

    def test_empty_goals_allowed(self):
        """A mission with no goals should still compile, with only mission node and meta nodes."""
        mission = Mission(
            mission_id="mg-2",
            name="No Goals",
            description="",
            owner="agent-2",
            goals=[],
        )
        graph = IntentCompiler.compile(mission)
        assert_graph_invariants(graph)
        assert len(graph.nodes) == 1  # only mission node (no resources etc. unless they exist)
        # Actually, if we have no constraints/resources/etc, only mission node.
        assert graph.nodes[0].node_type == "mission"

    def test_missing_mission_id_raises(self):
        """Compilation fails if mission_id is empty."""
        mission = make_sample_mission()
        mission.mission_id = ""
        with pytest.raises(InvalidMissionError, match="mission_id"):
            IntentCompiler.compile(mission)

    def test_missing_name_raises(self):
        """Compilation fails if mission name is empty."""
        mission = make_sample_mission()
        mission.name = "   "
        with pytest.raises(InvalidMissionError, match="name"):
            IntentCompiler.compile(mission)

    def test_missing_owner_raises(self):
        """Compilation fails if owner is empty."""
        mission = make_sample_mission()
        mission.owner = ""
        with pytest.raises(InvalidMissionError, match="owner"):
            IntentCompiler.compile(mission)

    def test_serialization_roundtrip(self):
        """Graph can be serialized to dict and reconstructed."""
        mission = make_sample_mission()
        graph = IntentCompiler.compile(mission)
        data = graph.to_dict()
        graph2 = IntentGraph.from_dict(data)
        assert graph2.graph_id == graph.graph_id
        assert len(graph2.nodes) == len(graph.nodes)
        assert len(graph2.edges) == len(graph.edges)
        # Compare node labels
        labels1 = sorted(n.label for n in graph.nodes)
        labels2 = sorted(n.label for n in graph2.nodes)
        assert labels1 == labels2

    def test_edge_source_missing_raises(self):
        """Adding an edge with a non-existent source raises ValueError."""
        graph = IntentGraph(graph_id="g1")
        node = IntentGraphNode(node_id="n1", node_type="mission", label="x")
        graph.add_node(node)
        with pytest.raises(ValueError, match="source"):
            graph.add_edge(IntentGraphEdge(
                edge_id="e1",
                source="n99",
                target="n1",
                edge_type="contains",
            ))

    def test_edge_target_missing_raises(self):
        """Adding an edge with a non-existent target raises ValueError."""
        graph = IntentGraph(graph_id="g2")
        node = IntentGraphNode(node_id="n1", node_type="mission", label="x")
        graph.add_node(node)
        with pytest.raises(ValueError, match="target"):
            graph.add_edge(IntentGraphEdge(
                edge_id="e2",
                source="n1",
                target="n99",
                edge_type="contains",
            ))

    def test_invalid_node_type_raises(self):
        """Creating a node with an invalid type raises ValueError."""
        with pytest.raises(ValueError):
            IntentGraphNode(node_id="bad", node_type="unknown", label="oops")

    def test_invalid_edge_type_raises(self):
        """Creating an edge with an invalid type raises ValueError."""
        with pytest.raises(ValueError):
            IntentGraphEdge(edge_id="bad", source="s", target="t", edge_type="unknown")


# Additional tests for edge cases not directly covered by class tests

def test_graph_with_only_mission_no_policy():
    """Mission with no risk tolerance or approval policy still compiles."""
    mission = Mission(
        mission_id="minimal",
        name="Minimal",
        description="",
        owner="bot",
        goals=[Goal(description="Do something")],
        risk_tolerance=None,
        approval_policy=None,
    )
    graph = IntentCompiler.compile(mission)
    assert_graph_invariants(graph)
    # No risk tolerance or approval policy nodes
    node_types = {n.node_type for n in graph.nodes}
    assert "risk_tolerance" not in node_types
    assert "approval_policy" not in node_types

def test_proof_nodes_generated_for_require_capability():
    """A constraint of type 'require_capability' generates a proof node."""
    mission = Mission(
        mission_id="proof-test",
        name="Proof Test",
        description="",
        owner="alice",
        goals=[],
        constraints=[Constraint(constraint_type="require_capability", config={"capabilities": ["read"]})],
    )
    graph = IntentCompiler.compile(mission)
    proof_nodes = [n for n in graph.nodes if n.node_type == "proof"]
    assert len(proof_nodes) >= 1
    proof = proof_nodes[0]
    assert proof.properties["constraint_ref"] is not None
    assert proof.properties["verifier_required"] is True
