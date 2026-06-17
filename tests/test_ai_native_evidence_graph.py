"""Tests for evidence_graph module."""

import json
import os
import tempfile
from unittest.mock import patch

import pytest

from agent_environment_lab.ai_native.evidence_graph import (
    ClaimStatus,
    EdgeType,
    EvidenceGraph,
    EvidenceNode,
    EvidenceEdge,
    NodeType,
    _now_iso,
)


def test_create_claim():
    g = EvidenceGraph()
    node = g.create_node(
        NodeType.CLAIM.value,
        claim_text="Code is safe to merge",
        authority_ref="ai://principal/alice",
    )
    assert node.node_type == NodeType.CLAIM.value
    assert node.claim_text == "Code is safe to merge"
    assert node.authority_ref == "ai://principal/alice"
    assert g.get_node(node.node_id) == node
    g.close()


def test_create_evidence_and_support():
    g = EvidenceGraph()
    claim = g.create_node(
        NodeType.CLAIM.value,
        claim_text="Code has no vulnerabilities",
        authority_ref="ai://principal/alice",
    )
    evidence = g.create_node(
        NodeType.EVIDENCE.value,
        object_ref="ai://proof/proof-001",
        authority_ref="ai://principal/bob",
    )
    edge = g.create_edge(
        source_node_id=evidence.node_id,
        target_node_id=claim.node_id,
        edge_type=EdgeType.SUPPORTS.value,
        weight=0.9,
        authority_ref="ai://principal/bob",
    )
    assert edge.weight == 0.9
    assert g.compute_support_score(claim.node_id) == 0.9
    g.close()


def test_contradict_reduces_score():
    g = EvidenceGraph()
    claim = g.create_node(NodeType.CLAIM.value, claim_text="X is true", authority_ref="a")
    ev1 = g.create_node(NodeType.EVIDENCE.value, object_ref="ai://proof/p1", authority_ref="a")
    ev2 = g.create_node(NodeType.EVIDENCE.value, object_ref="ai://proof/p2", authority_ref="a")
    g.create_edge(ev1.node_id, claim.node_id, EdgeType.SUPPORTS.value, weight=0.8)
    g.create_edge(ev2.node_id, claim.node_id, EdgeType.CONTRADICTS.value, weight=0.3)
    assert g.compute_support_score(claim.node_id) == 0.5
    g.close()


def test_claim_status_transitions():
    g = EvidenceGraph()
    claim = g.create_node(NodeType.CLAIM.value, claim_text="something", authority_ref="a")
    assert g.get_claim_status(claim.node_id) == ClaimStatus.UNVERIFIED

    # Transition to SUPPORTED
    g.set_claim_status(claim.node_id, ClaimStatus.SUPPORTED, reason="sufficient evidence", authority_ref="a")
    assert g.get_claim_status(claim.node_id) == ClaimStatus.SUPPORTED

    # Transition to DISPUTED
    g.set_claim_status(claim.node_id, ClaimStatus.DISPUTED, reason="new evidence", authority_ref="a")
    assert g.get_claim_status(claim.node_id) == ClaimStatus.DISPUTED

    # Transition to RESOLVED
    g.set_claim_status(claim.node_id, ClaimStatus.RESOLVED, reason="dispute settled", authority_ref="a")
    assert g.get_claim_status(claim.node_id) == ClaimStatus.RESOLVED
    g.close()


def test_invalid_transition_raises():
    g = EvidenceGraph()
    claim = g.create_node(NodeType.CLAIM.value, claim_text="test", authority_ref="a")
    with pytest.raises(ValueError, match="Invalid claim status transition"):
        g.set_claim_status(claim.node_id, ClaimStatus.RESOLVED, reason="jump")
    g.close()


def test_dispute_link_puts_claim_in_disputed():
    g = EvidenceGraph()
    claim = g.create_node(NodeType.CLAIM.value, claim_text="claim", authority_ref="a")
    g.set_claim_status(claim.node_id, ClaimStatus.SUPPORTED, reason="evidence", authority_ref="a")

    dispute = g.create_node(NodeType.DISPUTE.value, object_ref="ai://dispute/case-1", authority_ref="a")
    g.link_dispute(dispute.node_id, claim.node_id, authority_ref="a")
    assert g.get_claim_status(claim.node_id) == ClaimStatus.DISPUTED
    g.close()


def test_resolve_claim_from_dispute():
    g = EvidenceGraph()
    claim = g.create_node(NodeType.CLAIM.value, claim_text="claim", authority_ref="a")
    g.set_claim_status(claim.node_id, ClaimStatus.SUPPORTED, reason="x", authority_ref="a")
    dispute = g.create_node(NodeType.DISPUTE.value, object_ref="ai://dispute/case-2", authority_ref="a")
    g.link_dispute(dispute.node_id, claim.node_id, authority_ref="a")
    g.resolve_claim_from_dispute(claim.node_id, outcome="upheld", reason="settled", authority_ref="a")
    assert g.get_claim_status(claim.node_id) == ClaimStatus.RESOLVED
    node = g.require_node(claim.node_id)
    assert node.payload.get("resolution_outcome") == "upheld"
    g.close()


def test_export_import_roundtrip():
    g = EvidenceGraph()
    claim = g.create_node(NodeType.CLAIM.value, claim_text="original", authority_ref="a")
    ev = g.create_node(NodeType.EVIDENCE.value, object_ref="ai://proof/1", authority_ref="a")
    g.create_edge(ev.node_id, claim.node_id, EdgeType.SUPPORTS.value, weight=1.0)

    exported = g.export_graph()
    g.close()

    # Import into new graph
    g2 = EvidenceGraph()
    g2.import_graph(exported)
    reloaded_claim = g2.require_node(claim.node_id)
    assert reloaded_claim.claim_text == "original"
    assert len(g2.list_nodes()) == 2
    assert len(g2.list_edges()) == 1
    g2.close()


def test_verifier_node_links():
    g = EvidenceGraph()
    claim = g.create_node(NodeType.CLAIM.value, claim_text="verified claim", authority_ref="a")
    verifier = g.create_node(NodeType.VERIFIER_OUTPUT.value, object_ref="ai://verifier/1", authority_ref="a")
    g.create_edge(verifier.node_id, claim.node_id, EdgeType.VERIFIES.value, weight=1.0)
    edges = g.get_verifier_edges(claim.node_id)
    assert len(edges) == 1
    assert edges[0].edge_type == EdgeType.VERIFIES.value
    g.close()


def test_list_nodes_and_edges():
    g = EvidenceGraph()
    n1 = g.create_node(NodeType.CLAIM.value, authority_ref="a")
    n2 = g.create_node(NodeType.EVIDENCE.value, authority_ref="a")
    g.create_edge(n2.node_id, n1.node_id, EdgeType.SUPPORTS.value)

    assert len(g.list_nodes()) == 2
    assert len(g.list_nodes(node_type=NodeType.CLAIM.value)) == 1
    assert len(g.list_edges(source_node_id=n2.node_id)) == 1
    g.close()


def test_error_on_missing_node_for_edge():
    g = EvidenceGraph()
    n1 = g.create_node(NodeType.CLAIM.value, authority_ref="a")
    with pytest.raises(KeyError):
        g.create_edge("nonexistent", n1.node_id, EdgeType.SUPPORTS.value)
    g.close()


def test_authority_recorded():
    g = EvidenceGraph()
    node = g.create_node(NodeType.CLAIM.value, claim_text="audit me", authority_ref="ai://principal/auditor")
    assert node.authority_ref == "ai://principal/auditor"
    edge = g.create_edge(node.node_id, node.node_id, EdgeType.REFERENCES.value, authority_ref="ai://principal/auditor")
    assert edge.authority_ref == "ai://principal/auditor"
    g.close()
