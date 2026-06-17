"""
Tests for the policy simulation module.

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.constraint_field import ConstraintField
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.policy_simulation import (
    EdgeSimulationResult,
    IntentEdge,
    IntentGraph,
    IntentNode,
    InvalidIntentGraphError,
    NodeSimulationResult,
    PolicySimulator,
    SimulationNotRunError,
    SimulationResult,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    Path(path).unlink(missing_ok=True)


@pytest.fixture
def policy_engine(db_path: str) -> PolicyEngine:
    """Create a PolicyEngine with some test rules."""
    engine = PolicyEngine(db_path=db_path)
    # Add an allow-all rule for the command domain
    engine.add_rule(
        domain="command",
        rule_name="allow_all",
        effect="allow",
        config={},
        description="Allow all command actions",
    )
    # Add a deny-all rule for the commit domain
    engine.add_rule(
        domain="commit",
        rule_name="deny_all",
        effect="deny",
        config={},
        description="Deny all commit actions",
    )
    # Add a deny_action_type rule for market domain
    engine.add_rule(
        domain="market",
        rule_name="deny_action_type",
        effect="deny",
        config={"denied_action_types": ["delete_listing"]},
        description="Deny delete_listing market actions",
    )
    return engine


@pytest.fixture
def constraint_field(db_path: str) -> ConstraintField:
    """Create a ConstraintField with some test rules."""
    cf = ConstraintField(db_path=db_path)
    cf.add_rule(
        rule_type="max_cost",
        config={"max_cost": 100.0},
        description="Max cost is 100",
    )
    cf.add_rule(
        rule_type="require_capability",
        config={"capabilities": ["read", "write"]},
        description="Require read and write capabilities",
    )
    return cf


@pytest.fixture
def simulator(policy_engine: PolicyEngine, constraint_field: ConstraintField) -> PolicySimulator:
    """Create a PolicySimulator with both engines."""
    return PolicySimulator(
        policy_engine=policy_engine,
        constraint_field=constraint_field,
    )


@pytest.fixture
def simulator_no_constraints(policy_engine: PolicyEngine) -> PolicySimulator:
    """Create a PolicySimulator without constraint field."""
    return PolicySimulator(policy_engine=policy_engine)


# ---------------------------------------------------------------------------
# Test: graph construction
# ---------------------------------------------------------------------------


class TestGraphConstruction:
    """Tests for IntentGraph construction helpers."""

    def test_make_node_valid(self, simulator: PolicySimulator) -> None:
        """Test creating a valid IntentNode."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"argv": ["-la"]},
            metadata={"source": "test"},
        )
        assert node.intent_id == "intent-1"
        assert node.action_domain == "command"
        assert node.action_type == "execute"
        assert node.actor == "agent-1"
        assert node.target == "/bin/ls"
        assert node.payload == {"argv": ["-la"]}
        assert node.metadata == {"source": "test"}
        assert node.node_id != ""

    def test_make_node_invalid_domain(self, simulator: PolicySimulator) -> None:
        """Test that an invalid domain raises an error."""
        with pytest.raises(InvalidIntentGraphError, match="Invalid action domain"):
            simulator.make_node(
                intent_id="intent-1",
                action_domain="invalid_domain",
                action_type="execute",
                actor="agent-1",
                target="/bin/ls",
            )

    def test_make_edge(self, simulator: PolicySimulator) -> None:
        """Test creating a valid IntentEdge."""
        edge = simulator.make_edge(
            source_node_id="node-1",
            target_node_id="node-2",
            edge_type="depends_on",
            metadata={"reason": "dependency"},
        )
        assert edge.source_node_id == "node-1"
        assert edge.target_node_id == "node-2"
        assert edge.edge_type == "depends_on"
        assert edge.metadata == {"reason": "dependency"}
        assert edge.edge_id != ""

    def test_make_graph_valid(self, simulator: PolicySimulator) -> None:
        """Test creating a valid IntentGraph."""
        node1 = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
        )
        node2 = simulator.make_node(
            intent_id="intent-2",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/echo",
        )
        edge = simulator.make_edge(
            source_node_id=node1.node_id,
            target_node_id=node2.node_id,
        )
        graph = simulator.make_graph(
            nodes=[node1, node2],
            edges=[edge],
            metadata={"description": "test graph"},
        )
        assert len(graph.nodes) == 2
        assert len(graph.edges) == 1
        assert graph.metadata == {"description": "test graph"}
        assert graph.graph_id != ""

    def test_make_graph_empty_nodes(self, simulator: PolicySimulator) -> None:
        """Test that an empty node list raises an error."""
        with pytest.raises(InvalidIntentGraphError, match="at least one node"):
            simulator.make_graph(nodes=[])

    def test_make_graph_invalid_edge_ref(self, simulator: PolicySimulator) -> None:
        """Test that an edge referencing a non-existent node raises an error."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
        )
        edge = simulator.make_edge(
            source_node_id=node.node_id,
            target_node_id="nonexistent-node",
        )
        with pytest.raises(InvalidIntentGraphError, match="unknown target node"):
            simulator.make_graph(nodes=[node], edges=[edge])


# ---------------------------------------------------------------------------
# Test: simulation success
# ---------------------------------------------------------------------------


class TestSimulationSuccess:
    """Tests for successful policy simulation."""

    def test_single_node_allowed(self, simulator: PolicySimulator) -> None:
        """Test that a single allowed node passes simulation."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={
                "cost": 10.0,
                "risk_score": 0.1,
                "capabilities": ["read", "write"],
            },
        )
        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)

        assert result.allowed is True
        assert len(result.node_results) == 1
        assert result.node_results[0].allowed is True
        assert result.node_results[0].intent_id == "intent-1"
        assert len(result.edge_results) == 0

    def test_multiple_nodes_allowed(self, simulator: PolicySimulator) -> None:
        """Test that multiple allowed nodes pass simulation."""
        node1 = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        node2 = simulator.make_node(
            intent_id="intent-2",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/echo",
            payload={"cost": 5.0, "capabilities": ["read", "write"]},
        )
        graph = simulator.make_graph(nodes=[node1, node2])
        result = simulator.simulate(graph)

        assert result.allowed is True
        assert len(result.node_results) == 2
        assert all(nr.allowed for nr in result.node_results)

    def test_graph_with_edges_allowed(self, simulator: PolicySimulator) -> None:
        """Test that a graph with valid edges passes simulation."""
        node1 = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        node2 = simulator.make_node(
            intent_id="intent-2",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/echo",
            payload={"cost": 5.0, "capabilities": ["read", "write"]},
        )
        edge = simulator.make_edge(
            source_node_id=node1.node_id,
            target_node_id=node2.node_id,
            edge_type="depends_on",
        )
        graph = simulator.make_graph(nodes=[node1, node2], edges=[edge])
        result = simulator.simulate(graph)

        assert result.allowed is True
        assert len(result.node_results) == 2
        assert len(result.edge_results) == 1
        assert result.edge_results[0].allowed is True
        assert result.edge_results[0].edge_type == "depends_on"

    def test_simulation_without_constraints(self, simulator_no_constraints: PolicySimulator) -> None:
        """Test simulation without a constraint field."""
        node = simulator_no_constraints.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
        )
        graph = simulator_no_constraints.make_graph(nodes=[node])
        result = simulator_no_constraints.simulate(graph)

        assert result.allowed is True
        assert len(result.node_results) == 1
        assert result.node_results[0].allowed is True
        # No constraint decisions since no constraint field
        assert len(result.node_results[0].constraint_decisions) == 0


# ---------------------------------------------------------------------------
# Test: simulation denial/failure
# ---------------------------------------------------------------------------


class TestSimulationDenial:
    """Tests for policy simulation denial/failure."""

    def test_deny_by_policy_rule(self, simulator: PolicySimulator) -> None:
        """Test that a node denied by policy rule fails simulation."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="commit",
            action_type="propose",
            actor="agent-1",
            target="proposal-1",
        )
        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)

        assert result.allowed is False
        assert len(result.node_results) == 1
        assert result.node_results[0].allowed is False
        assert "deny_all" in result.node_results[0].reason or "Deny-all" in result.node_results[0].reason

    def test_deny_by_action_type(self, simulator: PolicySimulator) -> None:
        """Test that a node denied by action type rule fails simulation."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="market",
            action_type="delete_listing",
            actor="agent-1",
            target="listing-1",
        )
        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)

        assert result.allowed is False
        assert len(result.node_results) == 1
        assert result.node_results[0].allowed is False
        assert "delete_listing" in result.node_results[0].reason

    def test_deny_by_constraint_max_cost(self, simulator: PolicySimulator) -> None:
        """Test that a node denied by max_cost constraint fails simulation."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={
                "cost": 200.0,  # Exceeds max_cost of 100
                "capabilities": ["read", "write"],
            },
        )
        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)

        assert result.allowed is False
        assert len(result.node_results) == 1
        assert result.node_results[0].allowed is False
        assert "max_cost" in result.node_results[0].reason or "cost" in result.node_results[0].reason

    def test_deny_by_constraint_missing_capability(self, simulator: PolicySimulator) -> None:
        """Test that a node denied by missing capability constraint fails simulation."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={
                "cost": 10.0,
                "capabilities": ["read"],  # Missing "write"
            },
        )
        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)

        assert result.allowed is False
        assert len(result.node_results) == 1
        assert result.node_results[0].allowed is False
        assert "capabilities" in result.node_results[0].reason or "missing" in result.node_results[0].reason

    def test_deny_by_invalid_edge_type(self, simulator: PolicySimulator) -> None:
        """Test that an edge with an invalid type fails simulation."""
        node1 = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        node2 = simulator.make_node(
            intent_id="intent-2",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/echo",
            payload={"cost": 5.0, "capabilities": ["read", "write"]},
        )
        edge = simulator.make_edge(
            source_node_id=node1.node_id,
            target_node_id=node2.node_id,
            edge_type="invalid_edge_type",
        )
        graph = simulator.make_graph(nodes=[node1, node2], edges=[edge])
        result = simulator.simulate(graph)

        assert result.allowed is False
        assert len(result.edge_results) == 1
        assert result.edge_results[0].allowed is False
        assert "Unknown edge type" in result.edge_results[0].reason

    def test_deny_by_block_edge_wrong_domain(self, simulator: PolicySimulator) -> None:
        """Test that a 'blocks' edge from a non-commit/command domain fails."""
        node1 = simulator.make_node(
            intent_id="intent-1",
            action_domain="market",
            action_type="create_listing",
            actor="agent-1",
            target="listing-1",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        node2 = simulator.make_node(
            intent_id="intent-2",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 5.0, "capabilities": ["read", "write"]},
        )
        edge = simulator.make_edge(
            source_node_id=node1.node_id,
            target_node_id=node2.node_id,
            edge_type="blocks",
        )
        graph = simulator.make_graph(nodes=[node1, node2], edges=[edge])
        result = simulator.simulate(graph)

        assert result.allowed is False
        assert len(result.edge_results) == 1
        assert result.edge_results[0].allowed is False
        assert "cannot block" in result.edge_results[0].reason


# ---------------------------------------------------------------------------
# Test: serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for serialization of simulation results and graphs."""

    def test_result_to_dict(self, simulator: PolicySimulator) -> None:
        """Test converting a SimulationResult to a dict."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)
        result_dict = simulator.result_to_dict(result)

        assert result_dict["graph_id"] == graph.graph_id
        assert result_dict["allowed"] is True
        assert isinstance(result_dict["node_results"], list)
        assert len(result_dict["node_results"]) == 1
        assert result_dict["node_results"][0]["intent_id"] == "intent-1"
        assert result_dict["node_results"][0]["allowed"] is True
        assert isinstance(result_dict["edge_results"], list)
        assert isinstance(result_dict["summary"], dict)
        assert result_dict["summary"]["total_nodes"] == 1
        assert result_dict["summary"]["nodes_allowed"] == 1

        # Verify JSON serializability
        json_str = json.dumps(result_dict, default=str)
        assert isinstance(json_str, str)
        parsed = json.loads(json_str)
        assert parsed["graph_id"] == graph.graph_id

    def test_graph_to_dict(self, simulator: PolicySimulator) -> None:
        """Test converting an IntentGraph to a dict."""
        node1 = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
        )
        node2 = simulator.make_node(
            intent_id="intent-2",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/echo",
        )
        edge = simulator.make_edge(
            source_node_id=node1.node_id,
            target_node_id=node2.node_id,
            edge_type="depends_on",
        )
        graph = simulator.make_graph(
            nodes=[node1, node2],
            edges=[edge],
            metadata={"description": "test"},
        )
        graph_dict = simulator.graph_to_dict(graph)

        assert graph_dict["graph_id"] == graph.graph_id
        assert len(graph_dict["nodes"]) == 2
        assert len(graph_dict["edges"]) == 1
        assert graph_dict["metadata"] == {"description": "test"}

        # Verify JSON serializability
        json_str = json.dumps(graph_dict, default=str)
        assert isinstance(json_str, str)
        parsed = json.loads(json_str)
        assert parsed["graph_id"] == graph.graph_id

    def test_denied_result_to_dict(self, simulator: PolicySimulator) -> None:
        """Test converting a denied SimulationResult to a dict."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="commit",
            action_type="propose",
            actor="agent-1",
            target="proposal-1",
        )
        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)
        result_dict = simulator.result_to_dict(result)

        assert result_dict["allowed"] is False
        assert result_dict["node_results"][0]["allowed"] is False
        assert "deny_all" in result_dict["node_results"][0]["reason"] or "Deny-all" in result_dict["node_results"][0]["reason"]

        # Verify JSON serializability
        json_str = json.dumps(result_dict, default=str)
        assert isinstance(json_str, str)
        parsed = json.loads(json_str)
        assert parsed["allowed"] is False


# ---------------------------------------------------------------------------
# Test: edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases in policy simulation."""

    def test_empty_graph_not_allowed(self, simulator: PolicySimulator) -> None:
        """Test that an empty graph (no nodes) raises an error."""
        with pytest.raises(InvalidIntentGraphError, match="at least one node"):
            simulator.make_graph(nodes=[])

    def test_simulation_not_run_error(self, simulator: PolicySimulator) -> None:
        """Test that accessing last_result before simulation raises."""
        with pytest.raises(SimulationNotRunError, match="No simulation has been run"):
            simulator.require_last_result()

    def test_last_result_none_before_simulation(self, simulator: PolicySimulator) -> None:
        """Test that last_result is None before simulation."""
        assert simulator.last_result() is None

    def test_last_result_after_simulation(self, simulator: PolicySimulator) -> None:
        """Test that last_result is set after simulation."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)
        last = simulator.last_result()
        assert last is not None
        assert last.graph_id == result.graph_id
        assert last.allowed == result.allowed

    def test_graph_with_no_edges(self, simulator: PolicySimulator) -> None:
        """Test simulation of a graph with no edges."""
        node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        graph = simulator.make_graph(nodes=[node])
        result = simulator.simulate(graph)
        assert result.allowed is True
        assert len(result.edge_results) == 0

    def test_graph_with_multiple_edges(self, simulator: PolicySimulator) -> None:
        """Test simulation of a graph with multiple edges."""
        node1 = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        node2 = simulator.make_node(
            intent_id="intent-2",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/echo",
            payload={"cost": 5.0, "capabilities": ["read", "write"]},
        )
        node3 = simulator.make_node(
            intent_id="intent-3",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/cat",
            payload={"cost": 3.0, "capabilities": ["read", "write"]},
        )
        edge1 = simulator.make_edge(
            source_node_id=node1.node_id,
            target_node_id=node2.node_id,
            edge_type="depends_on",
        )
        edge2 = simulator.make_edge(
            source_node_id=node2.node_id,
            target_node_id=node3.node_id,
            edge_type="triggers",
        )
        graph = simulator.make_graph(nodes=[node1, node2, node3], edges=[edge1, edge2])
        result = simulator.simulate(graph)

        assert result.allowed is True
        assert len(result.node_results) == 3
        assert len(result.edge_results) == 2
        assert all(er.allowed for er in result.edge_results)

    def test_mixed_allowed_and_denied_nodes(self, simulator: PolicySimulator) -> None:
        """Test simulation with a mix of allowed and denied nodes."""
        allowed_node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        denied_node = simulator.make_node(
            intent_id="intent-2",
            action_domain="commit",
            action_type="propose",
            actor="agent-1",
            target="proposal-1",
        )
        graph = simulator.make_graph(nodes=[allowed_node, denied_node])
        result = simulator.simulate(graph)

        assert result.allowed is False
        assert len(result.node_results) == 2
        # First node should be allowed
        assert result.node_results[0].allowed is True
        # Second node should be denied
        assert result.node_results[1].allowed is False

    def test_summary_counts(self, simulator: PolicySimulator) -> None:
        """Test that summary counts are correct."""
        allowed_node = simulator.make_node(
            intent_id="intent-1",
            action_domain="command",
            action_type="execute",
            actor="agent-1",
            target="/bin/ls",
            payload={"cost": 10.0, "capabilities": ["read", "write"]},
        )
        denied_node = simulator.make_node(
            intent_id="intent-2",
            action_domain="commit",
            action_type="propose",
            actor="agent-1",
            target="proposal-1",
        )
        graph = simulator.make_graph(nodes=[allowed_node, denied_node])
        result = simulator.simulate(graph)

        assert result.summary["total_nodes"] == 2
        assert result.summary["nodes_allowed"] == 1
        assert result.summary["nodes_denied"] == 1
        assert result.summary["total_edges"] == 0
        assert result.summary["edges_allowed"] == 0
        assert result.summary["edges_denied"] == 0
        assert "simulation_timestamp" in result.summary
        assert "schema_version" in result.summary
        assert result.summary["schema_version"] == "1.0.0"
