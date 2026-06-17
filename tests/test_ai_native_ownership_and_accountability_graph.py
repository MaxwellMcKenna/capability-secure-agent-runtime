"""
Tests for ownership_and_accountability_graph module.
"""

import json
import pytest

from agent_environment_lab.ai_native.ownership_and_accountability_graph import (
    OwnershipAndAccountabilityGraph,
    GraphNode,
    GraphEdge,
    NodeType,
    EdgeType,
    NodeState,
    EdgeState,
    NodeAlreadyExistsError,
    NodeNotFoundError,
    EdgeAlreadyExistsError,
    EdgeNotFoundError,
    InvalidNodeTypeError,
    InvalidEdgeTypeError,
    InvalidStateTransitionError,
    PolicyDeniedError,
    CircularReferenceError,
    get_all_principals,
    get_instruments_of_principal,
    get_verifiers_of_instrument,
    get_policies_enforcing_instrument,
    get_approvals_required,
)


# -------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------

@pytest.fixture
def graph():
    """Return a fresh graph for each test."""
    return OwnershipAndAccountabilityGraph()


@pytest.fixture
def populated_graph(graph):
    """Create a graph with typical nodes and edges for integration tests."""
    # Principals
    principal = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    delegate = graph.add_node(NodeType.DELEGATE, "bob", node_id="delegate_bob")
    # Instruments
    instrument_a = graph.add_node(NodeType.INSTRUMENT, "test-suite-a", node_id="instr_a")
    instrument_b = graph.add_node(NodeType.INSTRUMENT, "deploy-b", node_id="instr_b")
    # Verifiers
    verifier = graph.add_node(NodeType.VERIFIER, "lint-verifier", node_id="verifier_1")
    # Policies
    policy = graph.add_node(NodeType.POLICY, "deploy-policy", authority_ref="ai://proof/2")
    # Approvals
    approval = graph.add_node(NodeType.APPROVAL, "manager-approval", authority_ref="ai://proof/3")
    # Side effects
    side_effect = graph.add_node(NodeType.SIDE_EFFECT, "log-deployment", node_id="se_log")

    # Edges
    graph.add_edge(EdgeType.OWNS, principal.node_id, instrument_a.node_id, authority_ref="ai://cap/1")
    graph.add_edge(EdgeType.DELEGATES_TO, principal.node_id, delegate.node_id, authority_ref="ai://cap/2")
    graph.add_edge(EdgeType.EXECUTES, delegate.node_id, instrument_b.node_id, authority_ref="ai://cap/3")
    graph.add_edge(EdgeType.VERIFIES, verifier.node_id, instrument_a.node_id)
    graph.add_edge(EdgeType.ENFORCES, policy.node_id, instrument_b.node_id, authority_ref="ai://cap/4")
    graph.add_edge(EdgeType.APPROVES, approval.node_id, instrument_b.node_id, authority_ref="ai://cap/5")
    graph.add_edge(EdgeType.CAUSES, instrument_b.node_id, side_effect.node_id, authority_ref="ai://cap/6")
    return graph


# -------------------------------------------------------------------
# Node addition tests
# -------------------------------------------------------------------

def test_add_principal_requires_authority_ref(graph):
    with pytest.raises(PolicyDeniedError, match="authority_ref"):
        graph.add_node(NodeType.PRINCIPAL, "alice")


def test_add_principal_with_authority_ref(graph):
    node = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    assert node.node_type == NodeType.PRINCIPAL
    assert node.label == "alice"
    assert node.state == NodeState.ACTIVE


def test_add_instrument_no_authority_ref_allowed(graph):
    node = graph.add_node(NodeType.INSTRUMENT, "test-suite")
    assert node.node_type == NodeType.INSTRUMENT
    assert node.state == NodeState.ACTIVE


def test_duplicate_node_raises(graph):
    graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    with pytest.raises(NodeAlreadyExistsError):
        graph.add_node(NodeType.PRINCIPAL, "alice", node_id=graph.list_nodes()[0].node_id, authority_ref="ai://proof/1")


def test_invalid_node_type_raises(graph):
    with pytest.raises(InvalidNodeTypeError):
        graph.add_node("invalid_type", "foo")


# -------------------------------------------------------------------
# Node state transitions
# -------------------------------------------------------------------

def test_node_state_transition_valid(graph):
    node = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    updated = graph.update_node_state(node.node_id, NodeState.INACTIVE, authority_ref="ai://proof/2")
    assert updated.state == NodeState.INACTIVE


def test_node_state_transition_invalid(graph):
    node = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    graph.update_node_state(node.node_id, NodeState.REVOKED, authority_ref="ai://proof/3")
    # Revoked cannot transition further
    with pytest.raises(InvalidStateTransitionError):
        graph.update_node_state(node.node_id, NodeState.ACTIVE, authority_ref="ai://proof/4")


def test_node_state_transition_missing_authority_ref(graph):
    node = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    with pytest.raises(PolicyDeniedError, match="authority_ref"):
        graph.update_node_state(node.node_id, NodeState.INACTIVE)


# -------------------------------------------------------------------
# Edge addition tests
# -------------------------------------------------------------------

def test_add_edge_requires_authority_ref_for_authoritative_type(graph):
    p = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    instr = graph.add_node(NodeType.INSTRUMENT, "test")
    with pytest.raises(PolicyDeniedError, match="authority_ref"):
        graph.add_edge(EdgeType.OWNS, p.node_id, instr.node_id)


def test_add_edge_with_authority_ref(graph):
    p = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    instr = graph.add_node(NodeType.INSTRUMENT, "test")
    edge = graph.add_edge(EdgeType.OWNS, p.node_id, instr.node_id, authority_ref="ai://cap/1")
    assert edge.edge_type == EdgeType.OWNS
    assert edge.from_node == p.node_id
    assert edge.to_node == instr.node_id
    assert edge.authority_ref == "ai://cap/1"


def test_add_edge_missing_nodes_raises(graph):
    p = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    with pytest.raises(NodeNotFoundError):
        graph.add_edge(EdgeType.OWNS, p.node_id, "non_existent", authority_ref="ai://cap/1")


def test_duplicate_edge_raises(graph):
    p = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    instr = graph.add_node(NodeType.INSTRUMENT, "test")
    edge = graph.add_edge(EdgeType.OWNS, p.node_id, instr.node_id, authority_ref="ai://cap/1")
    with pytest.raises(EdgeAlreadyExistsError):
        graph.add_edge(EdgeType.OWNS, p.node_id, instr.node_id, edge_id=edge.edge_id, authority_ref="ai://cap/1")


def test_invalid_edge_type_raises(graph):
    p = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    with pytest.raises(InvalidEdgeTypeError):
        graph.add_edge("invalid_edge", p.node_id, p.node_id)


# -------------------------------------------------------------------
# Edge state transitions
# -------------------------------------------------------------------

def test_edge_state_transition_valid(graph):
    p = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    instr = graph.add_node(NodeType.INSTRUMENT, "test")
    edge = graph.add_edge(EdgeType.OWNS, p.node_id, instr.node_id, authority_ref="ai://cap/1")
    updated = graph.update_edge_state(edge.edge_id, EdgeState.REVOKED, authority_ref="ai://cap/2")
    assert updated.state == EdgeState.REVOKED


def test_edge_state_transition_invalid(graph):
    p = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    instr = graph.add_node(NodeType.INSTRUMENT, "test")
    edge = graph.add_edge(EdgeType.OWNS, p.node_id, instr.node_id, authority_ref="ai://cap/1")
    graph.update_edge_state(edge.edge_id, EdgeState.REVOKED, authority_ref="ai://cap/2")
    with pytest.raises(InvalidStateTransitionError):
        graph.update_edge_state(edge.edge_id, EdgeState.ACTIVE, authority_ref="ai://cap/3")


def test_edge_state_transition_missing_authority_ref(graph):
    p = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    instr = graph.add_node(NodeType.INSTRUMENT, "test")
    edge = graph.add_edge(EdgeType.OWNS, p.node_id, instr.node_id, authority_ref="ai://cap/1")
    with pytest.raises(PolicyDeniedError, match="authority_ref"):
        graph.update_edge_state(edge.edge_id, EdgeState.REVOKED)


# -------------------------------------------------------------------
# Query methods
# -------------------------------------------------------------------

def test_accountability_chain(graph):
    alice = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    delegate = graph.add_node(NodeType.DELEGATE, "bob")
    instr = graph.add_node(NodeType.INSTRUMENT, "test")
    graph.add_edge(EdgeType.OWNS, alice.node_id, instr.node_id, authority_ref="ai://cap/1")
    graph.add_edge(EdgeType.DELEGATES_TO, alice.node_id, delegate.node_id, authority_ref="ai://cap/2")
    graph.add_edge(EdgeType.EXECUTES, delegate.node_id, instr.node_id, authority_ref="ai://cap/3")
    chain = graph.accountability_chain(alice.node_id)
    edges = {(e.from_node, e.to_node, e.edge_type) for e in chain}
    assert (alice.node_id, instr.node_id, EdgeType.OWNS) in edges
    assert (alice.node_id, delegate.node_id, EdgeType.DELEGATES_TO) in edges
    assert (delegate.node_id, instr.node_id, EdgeType.EXECUTES) in edges


def test_resolve_side_effects(graph):
    instr = graph.add_node(NodeType.INSTRUMENT, "deploy")
    se1 = graph.add_node(NodeType.SIDE_EFFECT, "log-deploy")
    se2 = graph.add_node(NodeType.SIDE_EFFECT, "notify")
    graph.add_edge(EdgeType.CAUSES, instr.node_id, se1.node_id, authority_ref="ai://cap/1")
    graph.add_edge(EdgeType.CAUSES, se1.node_id, se2.node_id, authority_ref="ai://cap/2")
    side_effects = graph.resolve_side_effects(instr.node_id)
    to_nodes = [e.to_node for e in side_effects]
    assert se1.node_id in to_nodes
    assert se2.node_id in to_nodes


def test_verify_edge_with_proof(graph):
    alice = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    instr = graph.add_node(NodeType.INSTRUMENT, "test")
    edge = graph.add_edge(EdgeType.OWNS, alice.node_id, instr.node_id, authority_ref="ai://cap/1")
    # Proof matches
    assert graph.verify_edge(edge.edge_id, ["ai://cap/1"]) is True
    # Proof doesn't match
    assert graph.verify_edge(edge.edge_id, ["ai://cap/2"]) is False
    # No authority_ref on edge (e.g., VERIFIES edge)
    verifier = graph.add_node(NodeType.VERIFIER, "lint")
    edge2 = graph.add_edge(EdgeType.VERIFIES, verifier.node_id, instr.node_id)
    assert graph.verify_edge(edge2.edge_id, []) is False


# -------------------------------------------------------------------
# Convenience query functions
# -------------------------------------------------------------------

def test_convenience_queries(populated_graph):
    graph = populated_graph
    principals = get_all_principals(graph)
    assert len(principals) == 1
    assert principals[0].label == "alice"

    instruments = get_instruments_of_principal(graph, principals[0].node_id)
    assert len(instruments) == 1
    assert instruments[0].node_id == "instr_a"

    verifiers = get_verifiers_of_instrument(graph, "instr_a")
    assert len(verifiers) == 1
    assert verifiers[0].label == "lint-verifier"

    policies = get_policies_enforcing_instrument(graph, "instr_b")
    assert len(policies) == 1
    assert policies[0].label == "deploy-policy"

    approvals = get_approvals_required(graph, "instr_b")
    assert len(approvals) == 1
    assert approvals[0].label == "manager-approval"


# -------------------------------------------------------------------
# Serialization tests
# -------------------------------------------------------------------

def test_serialization_roundtrip(populated_graph):
    data = populated_graph.to_dict()
    restored = OwnershipAndAccountabilityGraph.from_dict(data)
    # Check nodes
    for nid, node in populated_graph._nodes.items():
        restored_node = restored.get_node(nid)
        assert restored_node.label == node.label
        assert restored_node.node_type == node.node_type
        assert restored_node.state == node.state
    # Check edges
    for eid, edge in populated_graph._edges.items():
        restored_edge = restored.get_edge(eid)
        assert restored_edge.edge_type == edge.edge_type
        assert restored_edge.from_node == edge.from_node
        assert restored_edge.to_node == edge.to_node
        assert restored_edge.authority_ref == edge.authority_ref
    # Full JSON roundtrip
    json_str = populated_graph.to_json()
    restored2 = OwnershipAndAccountabilityGraph.from_json(json_str)
    assert len(restored2._nodes) == len(populated_graph._nodes)
    assert len(restored2._edges) == len(populated_graph._edges)


def test_serialization_empty_graph():
    graph = OwnershipAndAccountabilityGraph()
    json_str = graph.to_json()
    restored = OwnershipAndAccountabilityGraph.from_json(json_str)
    assert len(restored._nodes) == 0
    assert len(restored._edges) == 0


# -------------------------------------------------------------------
# Edge case: attempt to create self-referencing edge
# -------------------------------------------------------------------

def test_self_referencing_edge(graph):
    alice = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    # Self-delegation might be allowed? We'll allow it (no explicit circular check
    # but could be logical; test passes as no policy forbids it)
    edge = graph.add_edge(EdgeType.DELEGATES_TO, alice.node_id, alice.node_id, authority_ref="ai://cap/1")
    assert edge.from_node == alice.node_id
    assert edge.to_node == alice.node_id


def test_circular_delegation_is_not_prevented_but_graph_still_works(graph):
    alice = graph.add_node(NodeType.PRINCIPAL, "alice", authority_ref="ai://proof/1")
    bob = graph.add_node(NodeType.DELEGATE, "bob")
    graph.add_edge(EdgeType.DELEGATES_TO, alice.node_id, bob.node_id, authority_ref="ai://cap/1")
    # circular: bob delegates back to alice
    graph.add_edge(EdgeType.DELEGATES_TO, bob.node_id, alice.node_id, authority_ref="ai://cap/2")
    # accountability chain should still compute and include both edges
    chain = graph.accountability_chain(alice.node_id)
    assert len(chain) == 2
