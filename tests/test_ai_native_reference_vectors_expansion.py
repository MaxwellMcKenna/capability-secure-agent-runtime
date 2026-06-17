"""
Tests for reference vectors expansion module.

Exercises success, denial/failure, serialization, and edge cases for
object, envelope, signature, bundle, proof, memory, mesh, and economy vectors.
"""

from __future__ import annotations

import json
import math
import pytest

from agent_environment_lab.ai_native.reference_vectors_expansion import (
    get_object_vectors,
    get_envelope_vectors,
    get_signature_vectors,
    get_bundle_vectors,
    get_proof_vectors,
    get_memory_vectors,
    get_mesh_vectors,
    get_economy_vectors,
    get_all_expanded_vectors,
)
from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    is_object_ref,
    InvalidObjectRefError,
    UnknownKindError,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_from_dict,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
    InvalidStateTransitionError,
)
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    NodeType,
    EdgeType,
    Provenance,
    MemoryNode,
    MemoryEdge,
)
from agent_environment_lab.ai_native.peer_discovery import (
    create_card,
    verify_card,
)
from agent_environment_lab.ai_native.escrow import EscrowHold, EscrowLedger
from agent_environment_lab.ai_native.dispute import (
    DisputeCase,
    DisputeOutcome,
)
from agent_environment_lab.ai_native.schemas import schema_for, canonicalize_object
from agent_environment_lab.ai_native.bundle import AINativeBundle, bundle_hash, bundle_to_dict, create_bundle


class TestReferenceVectorsExpansion:
    """Test suite for expanded reference vectors."""

    # ----------------------------------------------------------------
    # Object vectors
    # ----------------------------------------------------------------
    def test_object_vectors_valid(self) -> None:
        vectors = get_object_vectors()
        for v in vectors:
            if "kind" in v:
                ref = make_object_ref(v["kind"], v["object_id"])
                assert ref == v["expected_ref"], f"Mismatch for {v}"
            elif "ref" in v:
                parsed = parse_object_ref(v["ref"])
                assert parsed.kind == v["expected_kind"]
                assert parsed.object_id == v["expected_object_id"]

    def test_object_vector_invalid_raises(self) -> None:
        # Not covered by get_object_vectors, but we can test edge cases manually
        with pytest.raises(UnknownKindError):
            make_object_ref("unknown", "id")
        with pytest.raises(ValueError):
            make_object_ref("agent", "")
        with pytest.raises(InvalidObjectRefError):
            parse_object_ref("ai://agent/../secret")

    def test_object_serialization_roundtrip(self) -> None:
        ref = make_object_ref("agent", "test")
        parsed = parse_object_ref(ref)
        assert str(parsed) == ref
        assert is_object_ref(ref)

    # ----------------------------------------------------------------
    # Envelope vectors
    # ----------------------------------------------------------------
    def test_envelope_vectors_all_protocols(self) -> None:
        all_envs = get_envelope_vectors()
        from agent_environment_lab.ai_native.protocol_envelope import VALID_PROTOCOLS
        for protocol in sorted(VALID_PROTOCOLS):
            data = all_envs[protocol]
            # Reconstruct and verify
            env = envelope_from_dict(data["envelope"])
            secret = bytes.fromhex(data["secret_hex"])
            assert verify_envelope(env, secret) == data["expected_verify_true"]
            wrong_secret = b"wrong-secret-32-bytes-long-for-hmac!"
            assert verify_envelope(env, wrong_secret) == data["expected_verify_false_with_wrong_key"]
            assert env.signature == data["expected_signature"]

    def test_envelope_unsigned_fails(self) -> None:
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={},
        )
        assert not verify_envelope(env, b"any")

    def test_envelope_tampered_payload_fails(self) -> None:
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={"test": True},
        )
        secret = b"secret-32-bytes-long-for-hmac!!"
        signed = sign_envelope(env, secret)
        tampered = envelope_from_dict(signed.to_dict())
        tampered.body = {"test": False}
        tampered.signature = signed.signature  # reuse old signature
        assert not verify_envelope(tampered, secret)

    # ----------------------------------------------------------------
    # Signature vectors
    # ----------------------------------------------------------------
    def test_signature_vectors(self) -> None:
        vectors = get_signature_vectors()
        # correct
        data = vectors["correct_signature"]
        env = envelope_from_dict(data["envelope"])
        secret = bytes.fromhex(data["secret_hex"])
        assert verify_envelope(env, secret) == data["verifies"]

        # wrong secret
        data = vectors["wrong_secret"]
        env = envelope_from_dict(data["envelope"])
        secret = bytes.fromhex(data["secret_hex"])
        assert verify_envelope(env, secret) == data["verifies"]

        # unsigned
        data = vectors["unsigned"]
        env = envelope_from_dict(data["envelope"])
        secret = bytes.fromhex(data["secret_hex"])
        assert verify_envelope(env, secret) == data["verifies"]

        # tampered
        data = vectors["tampered_payload"]
        env = envelope_from_dict(data["envelope"])
        secret = bytes.fromhex(data["secret_hex"])
        assert verify_envelope(env, secret) == data["verifies"]

    # ----------------------------------------------------------------
    # Bundle vectors
    # ----------------------------------------------------------------
    def test_bundle_vector_hash_consistency(self) -> None:
        vec = get_bundle_vectors()
        bundle_dict = vec["bundle"]
        expected_hash = vec["expected_hash"]
        bundle = AINativeBundle.from_dict(bundle_dict)
        h = bundle_hash(bundle)
        assert h == expected_hash

    def test_bundle_contains_all_kinds(self) -> None:
        vec = get_bundle_vectors()
        bundle = AINativeBundle.from_dict(vec["bundle"])
        expected_kinds = set(schema_for(k).kind for k in sample_objects().keys())
        found_kinds = set()
        for ref in bundle.objects:
            # extract kind from ref like ai://kind/id
            kind = ref.split("/")[-2]
            found_kinds.add(kind)
        # At least the three primary ones are present; may miss some if sample_objects returns all
        for kind in expected_kinds:
            assert kind in found_kinds, f"Kind {kind} missing from bundle"

    # ----------------------------------------------------------------
    # Proof vectors
    # ----------------------------------------------------------------
    def test_proof_vectors_transitions(self) -> None:
        vec = get_proof_vectors()
        transitions = vec["transitions"]

        # passed
        t = transitions["passed"]
        assert t["after_pass"] == ProofState.PASSED.value
        assert t["confidence"] >= 0.0

        # failed
        t = transitions["failed"]
        assert t["after_fail"] == ProofState.FAILED.value
        assert t["confidence"] == 0.0

        # expired
        t = transitions["expired"]
        assert t["after_expire"] == ProofState.EXPIRED.value

        # revoked
        t = transitions["revoked"]
        assert t["after_revoke"] == ProofState.REVOKED.value

    def test_proof_invalid_transition_raises(self) -> None:
        proof = create_proof(claim="test")
        with pytest.raises(InvalidStateTransitionError):
            proof.mark_passed()  # cannot go from pending to passed directly

    def test_proof_verifier_aggregation(self) -> None:
        vec = get_proof_vectors()
        agg = vec["verifier_aggregation"]
        confidence = agg["confidence"]
        expected = agg["expected_confidence"]
        assert math.isclose(confidence, expected, abs_tol=0.001)

    def test_proof_serialization_roundtrip(self) -> None:
        vec = get_proof_vectors()
        proof_dict = vec["proof"]
        p = Proof.from_dict(proof_dict)
        assert p.proof_id == proof_dict["proof_id"]
        assert p.claim == proof_dict["claim"]
        assert p.state == proof_dict["state"]
        assert len(p.evidence) == len(proof_dict["evidence"])

    # ----------------------------------------------------------------
    # Memory vectors
    # ----------------------------------------------------------------
    def test_memory_vectors_valid_graph(self) -> None:
        vec = get_memory_vectors()
        graph = CausalMemoryGraph.from_dict(vec["graph"])
        assert graph.node_count() == vec["node_count"]
        assert graph.edge_count() == vec["edge_count"]

        # Verify node types
        for nid, expected_type in vec["expected_node_types"].items():
            node = graph.require_node(nid)
            assert node.node_type == NodeType(expected_type)

        # Verify edge types
        for eid, expected_type in vec["expected_edge_types"].items():
            edge = graph.require_edge(eid)
            assert edge.edge_type == EdgeType(expected_type)

    def test_memory_subgraph(self) -> None:
        vec = get_memory_vectors()
        sub_dict = vec["subgraph_for_belief"]
        sub = CausalMemoryGraph.from_dict(sub_dict)
        # Should contain the belief node and its neighbors within depth 1
        assert sub.node_count() > 0
        # The subgraph should contain node-bel-001
        assert sub.get_node("node-bel-001") is not None

    def test_memory_path_finding(self) -> None:
        vec = get_memory_vectors()
        paths_edges_ids = vec["paths_from_observation_to_procedure"]
        # There should be at least one path
        assert len(paths_edges_ids) > 0
        # The path should be from node-obs-001 to node-proc-001
        graph = CausalMemoryGraph.from_dict(vec["graph"])
        paths = graph.find_path("node-obs-001", "node-proc-001")
        assert len(paths) > 0

    def test_memory_confidence_bounds(self) -> None:
        # Confidence must be between 0 and 1
        vec = get_memory_vectors()
        graph = CausalMemoryGraph.from_dict(vec["graph"])
        for node in graph.list_nodes():
            assert 0.0 <= node.confidence <= 1.0, f"{node.node_id} confidence out of range"

    def test_memory_invalid_node_confidence(self) -> None:
        # Edge case: confidence > 1 should raise
        with pytest.raises(Exception):
            MemoryNode(
                node_id="n1",
                node_type=NodeType.OBSERVATION,
                label="bad",
                content={},
                provenance=Provenance(
                    source="test",
                    event_id="ev-1",
                    actor_id="a",
                    authority_ref="ai://principal/p",
                ),
                confidence=1.5,
            )

    # ----------------------------------------------------------------
    # Mesh vectors
    # ----------------------------------------------------------------
    def test_mesh_peer_card_signatures(self) -> None:
        vec = get_mesh_vectors()
        from agent_environment_lab.ai_native.peer_discovery import card_from_dict
        alice_card = card_from_dict(vec["alice_card"])
        bob_card = card_from_dict(vec["bob_card"])
        secret = b"peer-secret-for-sdk-testing-0123456789"
        assert verify_card(alice_card, secret)
        assert verify_card(bob_card, secret)
        assert vec["alice_signature_valid"]

    def test_mesh_peer_card_invalid_signature(self) -> None:
        vec = get_mesh_vectors()
        from agent_environment_lab.ai_native.peer_discovery import card_from_dict
        alice_card = card_from_dict(vec["alice_card"])
        # Tamper the card
        alice_card.display_name = "Eve"
        alice_card.signature = vec["alice_card"]["signature"]
        secret = b"peer-secret-for-sdk-testing-0123456789"
        assert not verify_card(alice_card, secret)

    def test_mesh_route_decision(self) -> None:
        vec = get_mesh_vectors()
        decision = vec["route_decision"]
        assert decision["accepted"] is True
        assert decision["candidate_agent_id"] == "agent-alice"
        assert decision["candidate_rank_score"] == 7.0
        assert "Selected peer agent-alice" in decision["reason"]

    def test_mesh_route_candidates_ranking(self) -> None:
        vec = get_mesh_vectors()
        candidates = vec["candidates"]
        # Alice should rank higher than Bob
        assert candidates[0]["rank_score"] > candidates[1]["rank_score"]

    # ----------------------------------------------------------------
    # Economy vectors
    # ----------------------------------------------------------------
    def test_economy_accounts(self) -> None:
        vec = get_economy_vectors()
        accounts = vec["accounts"]
        assert accounts["agent-alice"]["balance"] == 1000
        assert accounts["agent-bob"]["balance"] == 500

    def test_economy_escrow_hold(self) -> None:
        vec = get_economy_vectors()
        hold = vec["escrow_hold"]
        assert hold["buyer"] == "agent-alice"
        assert hold["seller"] == "agent-bob"
        assert hold["amount"] == 200
        assert hold["state"] == "held"

    def test_economy_escrow_invalid_transition(self) -> None:
        # Release an already released hold should raise
        ledger = EscrowLedger()
        # Manually create a hold and release, then try to release again
        ledger.create_account("alice", 1000)
        ledger.create_account("bob", 500)
        hold_id = ledger.hold_escrow("alice", "bob", 200, "contract-1")
        ledger.release_escrow(hold_id)  # first release
        with pytest.raises(Exception):  # should be InvalidStateTransitionError
            ledger.release_escrow(hold_id)

    def test_economy_dispute_resolution(self) -> None:
        vec = get_economy_vectors()
        dispute = vec["dispute"]
        assert dispute["state"] == "open"
        resolution = vec["resolution"]
        assert resolution["outcome"] == DisputeOutcome.REFUND_BUYER.value
        assert resolution["release_to"] == "agent-alice"

    # ----------------------------------------------------------------
    # All vectors integrity
    # ----------------------------------------------------------------
    def test_get_all_expanded_vectors_returns_all_keys(self) -> None:
        all_vec = get_all_expanded_vectors()
        expected_keys = {
            "objects", "envelopes", "signatures",
            "bundles", "proofs", "memory", "mesh", "economy",
        }
        assert set(all_vec.keys()) == expected_keys

    def test_no_missing_fields(self) -> None:
        all_vec = get_all_expanded_vectors()
        for key, value in all_vec.items():
            assert value is not None, f"{key} is None"
            if isinstance(value, dict):
                for subkey, subval in value.items():
                    assert subval is not None, f"{key}.{subkey} is None"
            elif isinstance(value, list):
                for i, item in enumerate(value):
                    assert item is not None, f"{key}[{i}] is None"

    # ----------------------------------------------------------------
    # Edge case: empty inputs produce expected results
    # ----------------------------------------------------------------
    def test_empty_bundle_is_not_hashed_zero(self) -> None:
        empty = AINativeBundle(
            bundle_id="empty",
            schema_version="1.0.0",
            created_at="2025-01-01T00:00:00Z",
            objects={},
            metadata={},
        )
        h = bundle_hash(empty)
        # Hash should be a non-empty hex string
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_proof_empty_transition_denied(self) -> None:
        proof = Proof(state=ProofState.REVOKED.value)
        with pytest.raises(InvalidStateTransitionError):
            proof.revoke()  # already revoked

    def test_memory_empty_graph_serialization(self) -> None:
        g = CausalMemoryGraph()
        d = g.to_dict()
        restored = CausalMemoryGraph.from_dict(d)
        assert restored.node_count() == 0
        assert restored.edge_count() == 0

    def test_mesh_peer_card_empty_capabilities(self) -> None:
        card = create_card(
            agent_id="empty",
            display_name="Empty",
            endpoint="",
            capabilities=[],
            secret=b"secret",
        )
        assert card.capabilities == []
        assert verify_card(card, b"secret")


def sample_objects():
    """Helper to provide sample objects for this test module."""
    from agent_environment_lab.ai_native.schema_conformance import sample_objects as _so
    return _so()
