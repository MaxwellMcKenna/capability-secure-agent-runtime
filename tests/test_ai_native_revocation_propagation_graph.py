"""Tests for the Revocation Propagation Graph module."""

import json
import pytest

from agent_environment_lab.ai_native.revocation_propagation_graph import (
    RevocationPropagationGraph,
    RevocationNode,
    RevocationNodeType,
    EdgeType,
    NodeNotFoundError,
    PermissionDeniedError,
    InvalidNodeError,
    InvalidEdgeError,
)


# ---------------------------------------------------------------------------
# Fixture for a fresh graph with a small delegation tree
# ---------------------------------------------------------------------------


@pytest.fixture
def delegation_graph() -> RevocationPropagationGraph:
    """Build a graph representing a delegation tree.

    token_root (active)
     ├── token_child1 (active)
     │    └── contract_alpha (active)
     └── token_child2 (active)
          └── proof_beta (active)
    """
    g = RevocationPropagationGraph()
    g.add_node("token_root", RevocationNodeType.TOKEN, "root token")
    g.add_node("token_child1", RevocationNodeType.TOKEN, "child1")
    g.add_node("token_child2", RevocationNodeType.TOKEN, "child2")
    g.add_node("contract_alpha", RevocationNodeType.CONTRACT, "contract A")
    g.add_node("proof_beta", RevocationNodeType.PROOF, "proof B")

    # Edges: child depends on root
    g.add_edge("token_child1", "token_root", EdgeType.CHILD_OF)
    g.add_edge("token_child2", "token_root", EdgeType.CHILD_OF)
    # contract depends on child1
    g.add_edge("contract_alpha", "token_child1", EdgeType.DEPENDS_ON)
    # proof depends on child2
    g.add_edge("proof_beta", "token_child2", EdgeType.DEPENDS_ON)
    return g


# ---------------------------------------------------------------------------
# Basic graph operations
# ---------------------------------------------------------------------------


class TestGraphOperations:
    def test_add_node_and_get(self):
        g = RevocationPropagationGraph()
        node = g.add_node("n1", RevocationNodeType.TOKEN)
        assert node.node_id == "n1"
        assert node.status == "active"
        assert g.node_count() == 1
        assert g.get_node("n1") is node
        assert g.get_node("n2") is None

    def test_add_duplicate_node_raises(self):
        g = RevocationPropagationGraph()
        g.add_node("n1", RevocationNodeType.TOKEN)
        with pytest.raises(InvalidNodeError):
            g.add_node("n1", RevocationNodeType.TOKEN)

    def test_add_edge_and_list(self):
        g = RevocationPropagationGraph()
        g.add_node("a", RevocationNodeType.TOKEN)
        g.add_node("b", RevocationNodeType.TOKEN)
        e = g.add_edge("b", "a", EdgeType.DEPENDS_ON)
        assert e.source_id == "b"
        assert e.target_id == "a"
        assert g.dependents_of("a") == ["b"]
        assert g.dependents_of("b") == []

    def test_add_edge_missing_node_raises(self):
        g = RevocationPropagationGraph()
        g.add_node("a", RevocationNodeType.TOKEN)
        with pytest.raises(NodeNotFoundError):
            g.add_edge("b", "a")

    def test_list_edges(self):
        g = RevocationPropagationGraph()
        g.add_node("a", RevocationNodeType.TOKEN)
        g.add_node("b", RevocationNodeType.TOKEN)
        g.add_node("c", RevocationNodeType.TOKEN)
        g.add_edge("b", "a")
        g.add_edge("c", "b")
        assert len(g.list_edges()) == 2
        assert len(g.list_edges(target_id="a")) == 1
        assert len(g.list_edges(source_id="b")) == 1


# ---------------------------------------------------------------------------
# Revocation propagation
# ---------------------------------------------------------------------------


class TestRevocationPropagation:
    def test_revoke_root_propagates_all(self, delegation_graph):
        g = delegation_graph
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        changed = g.propagate_revocation("token_root", "test revoke", auth_ctx)
        # All five nodes should be newly revoked
        assert set(changed) == {
            "token_root",
            "token_child1",
            "token_child2",
            "contract_alpha",
            "proof_beta",
        }
        assert g.is_revoked("token_root")
        assert g.is_revoked("contract_alpha")

    def test_revoke_leaf_does_not_propagate_to_root(self, delegation_graph):
        g = delegation_graph
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        changed = g.propagate_revocation("contract_alpha", "test revoke", auth_ctx)
        assert changed == ["contract_alpha"]
        assert not g.is_revoked("token_root")
        assert not g.is_revoked("token_child1")

    def test_revoke_without_authority_raises(self, delegation_graph):
        g = delegation_graph
        with pytest.raises(PermissionDeniedError):
            g.propagate_revocation("token_root")

    def test_revoke_already_revoked_node_skips(self, delegation_graph):
        g = delegation_graph
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        # First revocation
        g.propagate_revocation("token_root", "first", auth_ctx)
        # Second revocation should return empty list because all already revoked
        changed = g.propagate_revocation("token_root", "second", auth_ctx)
        assert changed == []

    def test_mark_revoked_convenience(self, delegation_graph):
        g = delegation_graph
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        changed = g.mark_revoked("token_child1", "test", propagated_from="token_root", authority_context=auth_ctx)
        # Should revoke token_child1 and contract_alpha (direct dependent)
        assert "token_child1" in changed
        assert "contract_alpha" in changed
        # token_root not revoked
        assert not g.is_revoked("token_root")


# ---------------------------------------------------------------------------
# Propagation chain
# ---------------------------------------------------------------------------


class TestPropagationChain:
    def test_propagation_chain(self, delegation_graph):
        g = delegation_graph
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        g.propagate_revocation("token_root", "test", auth_ctx)
        chain = g.get_propagation_chain("contract_alpha")
        # Should be root -> child1 -> contract_alpha
        ids = [n.node_id for n in chain]
        assert ids == ["token_root", "token_child1", "contract_alpha"]

    def test_chain_for_non_revoked_raises(self, delegation_graph):
        g = delegation_graph
        with pytest.raises(ValueError, match="not revoked"):
            g.get_propagation_chain("token_root")


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_round_trip_preserves_state(self, delegation_graph):
        g = delegation_graph
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        g.propagate_revocation("token_root", "test", auth_ctx)
        data = g.to_dict()
        restored = RevocationPropagationGraph.from_dict(data)
        assert restored.node_count() == g.node_count()
        for nid, node in g._nodes.items():
            rnode = restored.get_node(nid)
            assert rnode is not None
            assert rnode.status == node.status
        assert restored.is_revoked("contract_alpha")
        assert restored.is_revoked("token_root")

    def test_round_trip_empty_graph(self):
        g = RevocationPropagationGraph()
        data = g.to_dict()
        restored = RevocationPropagationGraph.from_dict(data)
        assert restored.node_count() == 0
        assert len(restored.list_edges()) == 0

    def test_round_trip_with_events(self, delegation_graph):
        g = delegation_graph
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        g.propagate_revocation("token_root", "reason1", auth_ctx)
        data = g.to_dict()
        restored = RevocationPropagationGraph.from_dict(data)
        evs = restored.revocation_events()
        assert len(evs) == 1
        assert evs[0].reason == "reason1"

    def test_json_serialization_works(self, delegation_graph):
        g = delegation_graph
        data = g.to_dict()
        json_str = json.dumps(data, indent=2)
        parsed = json.loads(json_str)
        assert "nodes" in parsed
        assert "edges" in parsed


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_revoke_non_existent_node_raises(self):
        g = RevocationPropagationGraph()
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        with pytest.raises(NodeNotFoundError):
            g.propagate_revocation("nonexistent", reason="x", authority_context=auth_ctx)

    def test_revoke_node_with_no_dependents(self):
        g = RevocationPropagationGraph()
        g.add_node("a", RevocationNodeType.TOKEN)
        g.add_node("b", RevocationNodeType.TOKEN)
        g.add_edge("b", "a")  # b depends on a
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        changed = g.propagate_revocation("b", "rev", auth_ctx)
        # only b should be revoked; a not affected
        assert changed == ["b"]
        assert not g.is_revoked("a")

    def test_multiple_independent_branches(self):
        g = RevocationPropagationGraph()
        for i in range(3):
            g.add_node(f"root_{i}", RevocationNodeType.TOKEN)
        # Each root has a child
        for i in range(3):
            g.add_node(f"child_{i}", RevocationNodeType.TOKEN)
            g.add_edge(f"child_{i}", f"root_{i}")
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        changed = g.propagate_revocation("root_1", "rev", auth_ctx)
        assert set(changed) == {"root_1", "child_1"}
        assert not g.is_revoked("root_0")
        assert not g.is_revoked("child_2")

    def test_circular_dependency_is_handled(self):
        """Although circular dependencies imply an invalid graph, the traversal
        uses visited set and should not loop infinitely."""
        g = RevocationPropagationGraph()
        g.add_node("a", RevocationNodeType.TOKEN)
        g.add_node("b", RevocationNodeType.TOKEN)
        g.add_edge("b", "a")
        g.add_edge("a", "b")  # circular
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        changed = g.propagate_revocation("a", "rev", auth_ctx)
        # Both should be revoked, no infinite loop
        assert "a" in changed
        assert "b" in changed

    def test_inspect_returns_summary(self, delegation_graph):
        g = delegation_graph
        info = g.inspect()
        assert info["node_count"] == 5
        assert info["edge_count"] == 4
        assert info["active_nodes"] == 5
        assert info["revoked_nodes"] == 0


# ---------------------------------------------------------------------------
# Authority gating
# ---------------------------------------------------------------------------


class TestAuthorityGating:
    def test_missing_authority_ref_raises(self):
        g = RevocationPropagationGraph()
        g.add_node("n1", RevocationNodeType.TOKEN)
        with pytest.raises(PermissionDeniedError):
            g.propagate_revocation("n1", reason="x", authority_context={})
        with pytest.raises(PermissionDeniedError):
            g.mark_revoked("n1", reason="x", authority_context={})

    def test_authority_context_accepted(self, delegation_graph):
        g = delegation_graph
        # Valid authority context works
        auth_ctx = {"authority_ref": "ai://principal/admin"}
        changed = g.propagate_revocation("token_root", reason="test", authority_context=auth_ctx)
        assert len(changed) == 5
