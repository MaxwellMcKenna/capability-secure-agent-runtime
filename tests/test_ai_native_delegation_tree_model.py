"""
Tests for the delegation tree model.

Covers:
- Root creation
- Delegation with capability attenuation
- Delegation failure when capabilities are expanded
- Revocation propagation
- Expiry
- Proof obligations
- Chain retrieval
- Serialization (to_dict / to_json / from_dict / from_json)
- Edge cases
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone

import pytest

from agent_environment_lab.ai_native.delegation_tree_model import (
    DelegationTreeModel,
    DelegationNode,
    DelegationEdge,
    NodeNotFoundError,
    EdgeNotFoundError,
    InvalidDelegationError,
    InvalidStatusTransitionError,
    NodeNotActiveError,
)


def _future_iso(hours: int = 1) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _past_iso(hours: int = 1) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def model() -> DelegationTreeModel:
    """Create a fresh in-memory model for each test."""
    m = DelegationTreeModel()
    yield m
    m.close()


@pytest.fixture
def root(model: DelegationTreeModel) -> DelegationNode:
    """Create a root node with some capabilities."""
    return model.create_root(
        agent_id="agent-alice",
        capabilities=("read", "write", "execute"),
        actions=("read", "write", "execute", "delegate"),
        constraints=(),
    )


@pytest.fixture
def delegated_chain(model: DelegationTreeModel, root: DelegationNode):
    """Create a root -> delegate -> subdelegate chain."""
    child, edge1 = model.delegate(
        from_node_id=root.node_id,
        to_agent_id="agent-bob",
        capabilities=("read", "write"),
        actions=("read", "write"),
        constraints=("no_delete",),
    )
    grandchild, edge2 = model.delegate(
        from_node_id=child.node_id,
        to_agent_id="agent-carol",
        capabilities=("read",),
        actions=("read",),
        constraints=("no_export",),
        proof_obligations=("verifier-1",),
    )
    return root, child, grandchild, edge1, edge2


# ---------------------------------------------------------------------------
# Tests: Root creation
# ---------------------------------------------------------------------------


class TestRootCreation:
    def test_create_root_basic(self, model):
        root = model.create_root(
            agent_id="agent-alice",
            capabilities=("read", "write"),
            actions=("read", "write"),
        )
        assert root.agent_id == "agent-alice"
        assert root.level == 0
        assert root.status == "active"
        assert root.parent_node_id is None
        assert root.effective_capabilities == ("read", "write")
        assert root.effective_actions == ("read", "write")
        assert root.tree_id == root.node_id

    def test_create_root_with_expiry(self, model):
        expiry = _future_iso(2)
        root = model.create_root(
            agent_id="agent-alice",
            capabilities=("read",),
            actions=("read",),
            expires_at=expiry,
        )
        assert root.expires_at == expiry

    def test_create_root_with_metadata(self, model):
        root = model.create_root(
            agent_id="agent-alice",
            metadata={"department": "engineering", "tier": 1},
        )
        assert root.metadata == {"department": "engineering", "tier": 1}

    def test_create_root_retrievable(self, model):
        root = model.create_root(agent_id="agent-alice")
        retrieved = model.get_node(root.node_id)
        assert retrieved is not None
        assert retrieved.node_id == root.node_id
        assert retrieved.agent_id == "agent-alice"

    def test_create_root_default_actions_wildcard(self, model):
        root = model.create_root(agent_id="agent-alice")
        assert root.effective_actions == ("*",)


# ---------------------------------------------------------------------------
# Tests: Delegation
# ---------------------------------------------------------------------------


class TestDelegation:
    def test_delegate_basic(self, model, root):
        child, edge = model.delegate(
            from_node_id=root.node_id,
            to_agent_id="agent-bob",
            capabilities=("read",),
            actions=("read",),
        )
        assert child.agent_id == "agent-bob"
        assert child.level == 1
        assert child.parent_node_id == root.node_id
        assert child.status == "active"
        assert edge.from_node_id == root.node_id
        assert edge.to_node_id == child.node_id
        assert edge.status == "active"

    def test_delegate_capability_attenuation(self, model, root):
        """Granted capabilities must be a subset of parent's."""
        child, edge = model.delegate(
            from_node_id=root.node_id,
            to_agent_id="agent-bob",
            capabilities=("read", "write"),
            actions=("read", "write"),
        )
        assert set(child.effective_capabilities) == {"read", "write"}

    def test_delegate_capability_expansion_fails(self, model, root):
        """Cannot grant capabilities the parent doesn't have."""
        with pytest.raises(InvalidDelegationError, match="not a subset"):
            model.delegate(
                from_node_id=root.node_id,
                to_agent_id="agent-bob",
                capabilities=("read", "admin"),
                actions=("read",),
            )

    def test_delegate_action_expansion_fails(self, model, root):
        """Cannot grant actions the parent doesn't have."""
        with pytest.raises(InvalidDelegationError, match="not a subset"):
            model.delegate(
                from_node_id=root.node_id,
                to_agent_id="agent-bob",
                capabilities=("read",),
                actions=("read", "sudo"),
            )

    def test_delegate_to_revoked_node_fails(self, model, root):
        """Cannot delegate from a revoked node."""
        model.revoke_node(root.node_id)
        with pytest.raises(NodeNotActiveError):
            model.delegate(
                from_node_id=root.node_id,
                to_agent_id="agent-bob",
                capabilities=("read",),
                actions=("read",),
            )

    def test_delegate_to_expired_node_fails(self, model, root):
        """Cannot delegate from an expired node."""
        past = _past_iso(1)
        root2 = model.create_root(
            agent_id="agent-expired",
            capabilities=("read",),
            actions=("read",),
            expires_at=past,
        )
        with pytest.raises(NodeNotActiveError):
            model.delegate(
                from_node_id=root2.node_id,
                to_agent_id="agent-bob",
                capabilities=("read",),
                actions=("read",),
            )

    def test_delegate_expiry_must_not_exceed_parent(self, model, root):
        """Child expiry must not be later than parent expiry."""
        parent_expiry = _future_iso(2)
        root2 = model.create_root(
            agent_id="agent-limited",
            capabilities=("read",),
            actions=("read",),
            expires_at=parent_expiry,
        )
        child_expiry = _future_iso(5)
        with pytest.raises(InvalidDelegationError, match="exceeds parent expiry"):
            model.delegate(
                from_node_id=root2.node_id,
                to_agent_id="agent-bob",
                capabilities=("read",),
                actions=("read",),
                expires_at=child_expiry,
            )

    def test_delegate_inherits_parent_expiry(self, model, root):
        """Child without explicit expiry inherits parent's."""
        parent_expiry = _future_iso(3)
        root2 = model.create_root(
            agent_id="agent-parent",
            capabilities=("read",),
            actions=("read",),
            expires_at=parent_expiry,
        )
        child, edge = model.delegate(
            from_node_id=root2.node_id,
            to_agent_id="agent-child",
            capabilities=("read",),
            actions=("read",),
        )
        assert child.expires_at == parent_expiry
        assert edge.expires_at == parent_expiry

    def test_delegate_constraints_accumulate(self, model, root):
        """Child's effective constraints include parent's plus new ones."""
        child1, _ = model.delegate(
            from_node_id=root.node_id,
            to_agent_id="agent-bob",
            constraints=("no_delete",),
        )
        assert "no_delete" in child1.effective_constraints

        child2, _ = model.delegate(
            from_node_id=child1.node_id,
            to_agent_id="agent-carol",
            constraints=("no_export",),
        )
        assert "no_delete" in child2.effective_constraints
        assert "no_export" in child2.effective_constraints

    def test_delegate_wildcard_parent_allows_any_child_actions(self, model):
        """Parent with '*' actions can delegate any actions."""
        root2 = model.create_root(
            agent_id="agent-wildcard",
            capabilities=("read", "write", "admin"),
            actions=("*",),
        )
        child, _ = model.delegate(
            from_node_id=root2.node_id,
            to_agent_id="agent-bob",
            capabilities=("admin",),
            actions=("admin",),
        )
        assert child.effective_actions == ("admin",)

    def test_delegate_proof_obligations(self, model, root):
        """Proof obligations are stored on the edge."""
        child, edge = model.delegate(
            from_node_id=root.node_id,
            to_agent_id="agent-bob",
            capabilities=("read",),
            actions=("read",),
            proof_obligations=("verifier-1", "verifier-2"),
        )
        assert edge.proof_obligations == ("verifier-1", "verifier-2")

    def test_delegate_with_capability_token_ref(self, model, root):
        """Capability token reference is stored on the edge."""
        child, edge = model.delegate(
            from_node_id=root.node_id,
            to_agent_id="agent-bob",
            capabilities=("read",),
            actions=("read",),
            capability_token_id="cap_token_123",
        )
        assert edge.capability_token_id == "cap_token_123"


# ---------------------------------------------------------------------------
# Tests: Revocation propagation
# ---------------------------------------------------------------------------


class TestRevocation:
    def test_revoke_root_propagates_to_all(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        model.revoke_node(root.node_id)

        # Root revoked
        r = model.get_node(root.node_id)
        assert r.status == "revoked"

        # Child revoked
        c = model.get_node(child.node_id)
        assert c.status == "revoked"

        # Grandchild revoked
        gc = model.get_node(grandchild.node_id)
        assert gc.status == "revoked"

        # Edges revoked
        edge1 = model.get_edge(e1.edge_id)
        assert edge1.status == "revoked"
        edge2 = model.get_edge(e2.edge_id)
        assert edge2.status == "revoked"

    def test_revoke_middle_node(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        model.revoke_node(child.node_id)

        # Root still active
        r = model.get_node(root.node_id)
        assert r.status == "active"

        # Child revoked
        c = model.get_node(child.node_id)
        assert c.status == "revoked"

        # Grandchild revoked
        gc = model.get_node(grandchild.node_id)
        assert gc.status == "revoked"

    def test_revoke_leaf(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        model.revoke_node(grandchild.node_id)

        # Root and child still active
        assert model.get_node(root.node_id).status == "active"
        assert model.get_node(child.node_id).status == "active"

        # Grandchild revoked
        assert model.get_node(grandchild.node_id).status == "revoked"

    def test_revoke_already_revoked_is_idempotent(self, model, root):
        model.revoke_node(root.node_id)
        # Second revocation should not raise
        result = model.revoke_node(root.node_id)
        assert result.status == "revoked"


# ---------------------------------------------------------------------------
# Tests: Chain retrieval
# ---------------------------------------------------------------------------


class TestChainRetrieval:
    def test_get_chain_root(self, model, root):
        chain = model.get_chain(root.node_id)
        assert len(chain) == 1
        assert chain[0][0].node_id == root.node_id
        assert chain[0][1] is None

    def test_get_chain_deep(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        chain = model.get_chain(grandchild.node_id)
        assert len(chain) == 3
        assert chain[0][0].node_id == root.node_id
        assert chain[0][1] is None
        assert chain[1][0].node_id == child.node_id
        assert chain[1][1].edge_id == e1.edge_id
        assert chain[2][0].node_id == grandchild.node_id
        assert chain[2][1].edge_id == e2.edge_id

    def test_get_chain_nonexistent(self, model):
        with pytest.raises(NodeNotFoundError):
            model.get_chain("nonexistent-id")


# ---------------------------------------------------------------------------
# Tests: Validation
# ---------------------------------------------------------------------------


class TestValidation:
    def test_check_valid_active_node(self, model, root):
        valid, reason = model.check_valid(root.node_id)
        assert valid is True
        assert reason == "ok"

    def test_check_valid_revoked_node(self, model, root):
        model.revoke_node(root.node_id)
        valid, reason = model.check_valid(root.node_id)
        assert valid is False
        assert "revoked" in reason

    def test_check_valid_expired_node(self, model):
        past = _past_iso(1)
        root = model.create_root(
            agent_id="agent-expired",
            capabilities=("read",),
            actions=("read",),
            expires_at=past,
        )
        valid, reason = model.check_valid(root.node_id)
        assert valid is False
        assert "expired" in reason

    def test_check_valid_ancestor_revoked(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        model.revoke_node(child.node_id)
        valid, reason = model.check_valid(grandchild.node_id)
        assert valid is False
        assert "revoked" in reason

    def test_check_valid_with_proof_obligations_met(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        valid, reason = model.check_valid(
            grandchild.node_id,
            proof_results={"verifier-1": True},
        )
        assert valid is True
        assert reason == "ok"

    def test_check_valid_with_proof_obligations_not_met(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        valid, reason = model.check_valid(
            grandchild.node_id,
            proof_results={"verifier-1": False},
        )
        assert valid is False
        assert "Proof obligations not met" in reason

    def test_check_valid_with_proof_obligations_missing(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        valid, reason = model.check_valid(
            grandchild.node_id,
            proof_results={},
        )
        assert valid is False
        assert "Proof obligations not met" in reason

    def test_check_valid_nonexistent_node(self, model):
        valid, reason = model.check_valid("nonexistent")
        assert valid is False
        assert "not found" in reason


# ---------------------------------------------------------------------------
# Tests: Queries
# ---------------------------------------------------------------------------


class TestQueries:
    def test_get_delegates(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        delegates = model.get_delegates(root.node_id)
        assert len(delegates) == 1
        assert delegates[0].node_id == child.node_id

        child_delegates = model.get_delegates(child.node_id)
        assert len(child_delegates) == 1
        assert child_delegates[0].node_id == grandchild.node_id

        gc_delegates = model.get_delegates(grandchild.node_id)
        assert len(gc_delegates) == 0

    def test_get_delegate_edges(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        edges = model.get_delegate_edges(root.node_id)
        assert len(edges) == 1
        assert edges[0].edge_id == e1.edge_id

    def test_get_edge_by_nodes(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        edge = model.get_edge_by_nodes(root.node_id, child.node_id)
        assert edge is not None
        assert edge.edge_id == e1.edge_id

        no_edge = model.get_edge_by_nodes(root.node_id, grandchild.node_id)
        assert no_edge is None

    def test_get_tree(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        tree = model.get_tree(root.tree_id)
        assert len(tree) == 3
        node_ids = {n.node_id for n in tree}
        assert root.node_id in node_ids
        assert child.node_id in node_ids
        assert grandchild.node_id in node_ids

    def test_require_node_raises(self, model):
        with pytest.raises(NodeNotFoundError):
            model.require_node("nonexistent")

    def test_require_edge_raises(self, model):
        with pytest.raises(EdgeNotFoundError):
            model.require_edge("nonexistent")


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_node_to_dict_and_back(self):
        node = DelegationNode(
            node_id="node-1",
            tree_id="tree-1",
            agent_id="agent-alice",
            level=0,
            effective_capabilities=("read", "write"),
            effective_actions=("read", "write"),
            effective_constraints=(),
        )
        d = node.to_dict()
        restored = DelegationNode.from_dict(d)
        assert restored.node_id == node.node_id
        assert restored.agent_id == node.agent_id
        assert restored.effective_capabilities == node.effective_capabilities

    def test_edge_to_dict_and_back(self):
        edge = DelegationEdge(
            edge_id="edge-1",
            tree_id="tree-1",
            from_node_id="node-1",
            to_node_id="node-2",
            granted_capabilities=("read",),
            granted_actions=("read",),
            proof_obligations=("v1",),
        )
        d = edge.to_dict()
        restored = DelegationEdge.from_dict(d)
        assert restored.edge_id == edge.edge_id
        assert restored.proof_obligations == edge.proof_obligations

    def test_model_to_dict_and_back(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        data = model.to_dict()
        assert "nodes" in data
        assert "edges" in data
        assert data["schema_version"] == "1.0.0"
        assert len(data["nodes"]) == 3
        assert len(data["edges"]) == 2

        # Reconstruct
        model2 = DelegationTreeModel.from_dict(data)
        assert len(model2.get_tree_nodes_all()) == 3
        assert len(model2.get_edges_all()) == 2
        model2.close()

    def test_model_to_json_and_back(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        json_str = model.to_json()
        data = json.loads(json_str)
        model2 = DelegationTreeModel.from_dict(data)
        assert len(model2.get_tree_nodes_all()) == 3
        assert len(model2.get_edges_all()) == 2
        model2.close()

    def test_model_from_json(self, model, delegated_chain):
        root, child, grandchild, e1, e2 = delegated_chain
        json_str = model.to_json()
        model2 = DelegationTreeModel.from_json(json_str)
        assert len(model2.get_tree_nodes_all()) == 3
        chain = model2.get_chain(grandchild.node_id)
        assert len(chain) == 3
        model2.close()

    def test_serialization_with_file_backed_db(self, model, delegated_chain):
        """Test that serialization works and can be restored to a file-backed DB."""
        root, child, grandchild, e1, e2 = delegated_chain
        data = model.to_dict()
        fd, db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        model2 = None
        try:
            model2 = DelegationTreeModel.from_dict(data, db_path=db_path)
            assert len(model2.get_tree_nodes_all()) == 3
            # Verify chain integrity
            chain = model2.get_chain(grandchild.node_id)
            assert chain[2][0].effective_capabilities == ("read",)
        finally:
            if model2 is not None:
                model2.close()
            if os.path.exists(db_path):
                os.unlink(db_path)


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_multiple_independent_trees(self, model):
        root1 = model.create_root(agent_id="agent-a", capabilities=("x",))
        root2 = model.create_root(agent_id="agent-b", capabilities=("y",))

        child1, _ = model.delegate(
            from_node_id=root1.node_id,
            to_agent_id="agent-a-child",
            capabilities=("x",),
        )
        child2, _ = model.delegate(
            from_node_id=root2.node_id,
            to_agent_id="agent-b-child",
            capabilities=("y",),
        )

        # Trees are independent
        assert root1.tree_id != root2.tree_id
        assert child1.tree_id == root1.tree_id
        assert child2.tree_id == root2.tree_id

        # Revoking root1 doesn't affect root2's tree
        model.revoke_node(root1.node_id)
        assert model.get_node(child2.node_id).status == "active"
        assert model.get_node(child1.node_id).status == "revoked"

    def test_delegate_with_empty_capabilities_inherits_parent(self, model, root):
        """Empty capabilities defaults to parent's capabilities."""
        child, edge = model.delegate(
            from_node_id=root.node_id,
            to_agent_id="agent-bob",
        )
        assert child.effective_capabilities == root.effective_capabilities
        assert child.effective_actions == root.effective_actions

    def test_delegate_to_nonexistent_parent(self, model):
        with pytest.raises(NodeNotFoundError):
            model.delegate(
                from_node_id="nonexistent",
                to_agent_id="agent-bob",
                capabilities=("read",),
            )

    def test_deep_delegation_chain(self, model, root):
        """Test a deeper chain: root -> a -> b -> c -> d."""
        current_id = root.node_id
        for i, agent in enumerate(["a", "b", "c", "d"], start=1):
            child, _ = model.delegate(
                from_node_id=current_id,
                to_agent_id=f"agent-{agent}",
                capabilities=("read",),
                actions=("read",),
            )
            assert child.level == i
            assert child.effective_capabilities == ("read",)
            current_id = child.node_id

        # Revoke the second node (agent-a) and verify propagation
        a_node = model.get_delegates(root.node_id)[0]
        model.revoke_node(a_node.node_id)

        # Only root should be active
        assert model.get_node(root.node_id).status == "active"
        # All others revoked
        for node in model.get_tree(root.tree_id):
            if node.node_id != root.node_id:
                assert node.status == "revoked"

    def test_root_with_wildcard_actions(self, model):
        root = model.create_root(
            agent_id="agent-wildcard",
            capabilities=("read", "write", "admin"),
            actions=("*",),
        )
        assert root.effective_actions == ("*",)

        # Child can get any action subset
        child, _ = model.delegate(
            from_node_id=root.node_id,
            to_agent_id="agent-bob",
            actions=("admin", "sudo"),
        )
        assert child.effective_actions == ("admin", "sudo")

    def test_get_chain_after_revocation(self, model, delegated_chain):
        """get_chain should still work after revocation (historical record)."""
        root, child, grandchild, e1, e2 = delegated_chain
        model.revoke_node(child.node_id)
        chain = model.get_chain(grandchild.node_id)
        assert len(chain) == 3
        # The chain still returns all nodes, even revoked ones
        assert chain[1][0].status == "revoked"

    def test_expired_node_status_updated_on_check(self, model):
        """check_valid should update status to expired if expired."""
        past = _past_iso(1)
        root = model.create_root(
            agent_id="agent-expired",
            capabilities=("read",),
            actions=("read",),
            expires_at=past,
        )
        valid, reason = model.check_valid(root.node_id)
        assert valid is False

        # After check_valid, the node status should be updated
        updated = model.get_node(root.node_id)
        assert updated.status == "expired"

    def test_expired_edge_updates_on_chain_check(self, model, root):
        """When checking a child of an expired edge, the edge status updates."""
        past = _past_iso(1)
        root2 = model.create_root(
            agent_id="agent-parent",
            capabilities=("read",),
            actions=("read",),
        )
        child, edge = model.delegate(
            from_node_id=root2.node_id,
            to_agent_id="agent-child",
            capabilities=("read",),
            actions=("read",),
            expires_at=past,
        )
        valid, reason = model.check_valid(child.node_id)
        assert valid is False

        # Edge should be marked expired
        updated_edge = model.get_edge(edge.edge_id)
        assert updated_edge.status == "expired"

    def test_status_update_invalid_transition(self, model, root):
        """Direct status manipulation with invalid transition should raise."""
        with pytest.raises(InvalidStatusTransitionError):
            model._update_node_status(root.node_id, "invalid_status")
