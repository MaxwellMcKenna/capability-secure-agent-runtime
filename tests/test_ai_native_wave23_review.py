"""
Tests for wave 23: verify that the mesh reduces SaaS/API gravity.

Exercises a multi‑peer scenario that demonstrates no central node is required
for discovery, delegation, routing, escrow, and reconciliation. Also tests
denial when a peer tries to act as a central authority without the proper
capabilities, and an edge case with partition rejoin.

Success: 3 peers perform capability delegation, route a request, and the system
         continues after one peer becomes unreachable without a central orchestrator.

Denial: A peer without the required capability cannot issue a cross‑peer delegation.

Serialization: RouteDecision and CrossPeerSettlementBundle policy round‑trip.

Edge case: After a partition, rejoin reconciles stale events and flushed queued work.
"""

import json
import secrets
import tempfile
import uuid

import pytest

from agent_environment_lab.ai_native.multi_peer_mesh_simulator import (
    MultiPeerMeshSimulator,
    PeerConfig,
    InsufficientCapabilityError,
    RoutingFailedError,
)
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card, verify_card
from agent_environment_lab.ai_native.mesh_router import RouteRequest as MeshRouteRequest
from agent_environment_lab.ai_native.mesh_observability import MeshObservability
from agent_environment_lab.ai_native.quorum_revocation import (
    RevocationService,
    RevocationPolicy,
    RevocationPolicyType,
)
from agent_environment_lab.ai_native.signed_identity import SignedIdentityStore
from agent_environment_lab.ai_native.partition_and_rejoin_protocol import (
    InMemoryStateStore,
    EventReconciliation,
    PartitionAndRejoinProtocol,
)
from agent_environment_lab.ai_native.cross_peer_proof_and_settlement_bundle import (
    CrossPeerSettlementBundle,
    CrossPeerPolicy,
    SettlementState,
)
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore
from agent_environment_lab.ai_native.proof_model import Proof, create_proof
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


@pytest.fixture
def mesh_sim():
    return MultiPeerMeshSimulator()


@pytest.fixture
def peer_registry():
    return PeerRegistry(db_path=":memory:")


@pytest.fixture
def identity_store():
    store = SignedIdentityStore()
    # create identities that later tests may use
    store.create_identity("alice", "Alice")
    store.create_identity("bob", "Bob")
    store.create_identity("carol", "Carol")
    return store


# ---------------------------------------------------------------------------
# Success: no central orchestrator required
# ---------------------------------------------------------------------------

def test_mesh_operates_without_central_service(mesh_sim):
    """
    Three peers delegate a capability, route a request, and continue after
    one peer is marked unreachable – all without a central scheduler.
    """
    # create peers
    alice = mesh_sim.create_peer(
        PeerConfig("alice", "Alice", "domain-a", initial_capabilities=["read", "write"]),
        secret_seed=secrets.token_bytes(32),
    )
    bob = mesh_sim.create_peer(
        PeerConfig("bob", "Bob", "domain-a", initial_capabilities=["read"]),
        secret_seed=secrets.token_bytes(32),
    )
    carol = mesh_sim.create_peer(
        PeerConfig("carol", "Carol", "domain-a", initial_capabilities=["compute"]),
        secret_seed=secrets.token_bytes(32),
    )

    # Alice delegates 'read' to Bob
    proof = mesh_sim.sign_action("alice", "delegate", "read", "bob")
    mesh_sim.delegate_capability("alice", "bob", "read", proof)
    assert "read" in mesh_sim.get_peer("bob").capabilities

    # Route a 'read' request from Carol (should find Alice or Bob)
    route_proof = mesh_sim.sign_action("carol", "route", "read", "*")
    decision = mesh_sim.route_request("read", "domain-a", "carol", route_proof)
    assert decision.details["selected_peer"] in ("alice", "bob")

    # Mark Alice unreachable, routing should now go to Bob
    mesh_sim.mark_unreachable("alice")
    decision2 = mesh_sim.route_request("read", "domain-a", "carol", route_proof)
    assert decision2.details["selected_peer"] == "bob"


# ---------------------------------------------------------------------------
# Denial: peer without required capability cannot delegate
# ---------------------------------------------------------------------------

def test_delegation_denied_missing_capability(mesh_sim):
    mesh_sim.create_peer(
        PeerConfig("alice", "Alice", "domain-a", initial_capabilities=["read"]),
    )
    mesh_sim.create_peer(
        PeerConfig("bob", "Bob", "domain-a", initial_capabilities=["read"]),
    )
    # Alice tries to delegate 'write' which she does not possess
    proof = mesh_sim.sign_action("alice", "delegate", "write", "bob")
    with pytest.raises(InsufficientCapabilityError):
        mesh_sim.delegate_capability("alice", "bob", "write", proof)


# ---------------------------------------------------------------------------
# Denial: invalid proof for revocation
# ---------------------------------------------------------------------------

def test_revocation_denied_invalid_proof(mesh_sim):
    mesh_sim.create_peer(
        PeerConfig("alice", "Alice", "domain-a", initial_capabilities=["read"]),
    )
    mesh_sim.create_peer(
        PeerConfig("bob", "Bob", "domain-a", initial_capabilities=["read"]),
    )
    # create delegation first
    proof_del = mesh_sim.sign_action("alice", "delegate", "read", "bob")
    mesh_sim.delegate_capability("alice", "bob", "read", proof_del)

    # tampered proof (wrong action)
    bad_proof = mesh_sim.sign_action("alice", "route", "read", "bob")
    with pytest.raises(InvalidProofError):
        mesh_sim.revoke_capability("alice", "bob", "read", bad_proof)


# ---------------------------------------------------------------------------
# Serialization: route decision round-trip
# ---------------------------------------------------------------------------

def test_route_decision_serialization():
    from agent_environment_lab.ai_native.mesh_router import RouteDecision, RouteCandidate
    candidate = RouteCandidate(
        agent_id="peer1",
        display_name="Peer One",
        endpoint="endpoint/1",
        capability="storage",
        reputation_score=7.0,
        listing_price=3.0,
        reachable=True,
        rank_score=67.0,
        explanation="test",
    )
    decision = RouteDecision(accepted=True, candidate=candidate, reason="selected", request_id="req1")
    as_dict = decision.to_dict() if hasattr(decision, "to_dict") else decision.__dict__  # RouteDecision is a dataclass
    # ensure we can recreate from dict
    restored = RouteDecision(
        accepted=as_dict["accepted"],
        candidate=RouteCandidate(**as_dict["candidate"]) if as_dict["candidate"] else None,
        reason=as_dict["reason"],
        request_id=as_dict["request_id"],
    )
    assert restored.accepted == decision.accepted
    assert restored.candidate.agent_id == "peer1"


# ---------------------------------------------------------------------------
# Serialization: CrossPeerPolicy round-trip
# ---------------------------------------------------------------------------

def test_cross_peer_policy_serialization():
    policy = CrossPeerPolicy(
        required_capabilities=["basic_trade"],
        verifier_ids=["v1", "v2"],
        verifier_secrets={"v1": b"123456", "v2": b"789012"},
        dispute_authority="disputer",
        resolve_authority="resolver",
    )
    # ensure dict round-trip
    as_dict = {
        "required_capabilities": policy.required_capabilities,
        "verifier_ids": policy.verifier_ids,
        "verifier_secrets": policy.verifier_secrets,
        "dispute_authority": policy.dispute_authority,
        "resolve_authority": policy.resolve_authority,
        "additional_policy": {},
    }
    restored = CrossPeerPolicy(
        required_capabilities=as_dict["required_capabilities"],
        verifier_ids=as_dict["verifier_ids"],
        verifier_secrets=as_dict["verifier_secrets"],
        dispute_authority=as_dict["dispute_authority"],
        resolve_authority=as_dict["resolve_authority"],
    )
    assert restored.required_capabilities == policy.required_capabilities
    assert restored.verifier_secrets == policy.verifier_secrets


# ---------------------------------------------------------------------------
# Edge case: partition rejoin reconciles stale state and flushes queued work
# ---------------------------------------------------------------------------

def test_partition_rejoin_flushes_queued_work(mesh_sim):
    """
    Simulate a partition between two peers, queue work during separation,
    and verify that rejoin flushes the work and reconciles capsule changes.
    """
    alice_state = mesh_sim.create_peer(
        PeerConfig("alice", "Alice", "test-dom", initial_capabilities=["read"]),
    )
    bob_state = mesh_sim.create_peer(
        PeerConfig("bob", "Bob", "test-dom", initial_capabilities=["read"]),
    )

    # Setup protocol handlers for both peers (simulate PartitionAndRejoinProtocol)
    from agent_environment_lab.ai_native.signed_identity import SignedIdentityStore
    from agent_environment_lab.ai_native.partition_and_rejoin_protocol import (
        InMemoryStateStore,
        EventReconciliation,
        PartitionAndRejoinProtocol,
    )

    alice_store = InMemoryStateStore("alice")
    bob_store = InMemoryStateStore("bob")
    # Bootstrap a shared object
    capsule_id = f"capsule:{uuid.uuid4().hex[:8]}"
    alice_store.put(capsule_id, {"value": 1})
    bob_store.put(capsule_id, {"value": 1})

    # Identity stores
    alice_id_store = SignedIdentityStore()
    bob_id_store = SignedIdentityStore()
    # Copy the existing keys from the mesh simulator
    alice_identity = mesh_sim.get_identity("alice")
    bob_identity = mesh_sim.get_identity("bob")
    alice_id_store.create_identity(
        "alice", "Alice", trust_domain="test-dom",
        seed=alice_identity.key_material.private_key,
    )
    bob_id_store.create_identity(
        "bob", "Bob", trust_domain="test-dom",
        seed=bob_identity.key_material.private_key,
    )

    alice_proto = PartitionAndRejoinProtocol(
        agent_id="alice",
        identity_store=alice_id_store,
        state_store=alice_store,
        event_reconciler=EventReconciliation(),
        db_path=":memory:",
    )
    bob_proto = PartitionAndRejoinProtocol(
        agent_id="bob",
        identity_store=bob_id_store,
        state_store=bob_store,
        event_reconciler=EventReconciliation(),
        db_path=":memory:",
    )

    # Start partition
    alice_proto.start_partition("bob", reason="network split")

    # Queue work for Bob during partition
    alice_proto.queue_work("bob", "update_capsule", {"key": "new_value"})

    # Bob modifies the capsule during partition
    bob_store.put(capsule_id, {"value": 2, "editor": "bob"})

    # End partition via rejoin from Alice's side
    req = alice_proto.create_rejoin_request("bob")
    resp = bob_proto.process_rejoin_request(req)
    result = alice_proto.apply_rejoin_response(resp, peer_id="bob")

    assert result.accepted, f"Rejoin failed: {result.reason}"
    # Queued work should be flushed
    flushed = alice_proto.flush_queued_work("bob")
    assert len(flushed) >= 1
    # The capsule should now contain Bob's edit and potentially the queued item effect
    final_data = alice_store.get(capsule_id)
    assert final_data is not None
    # at minimum 'value' should have been updated
    assert final_data.get("editor") == "bob"  # Bob's concurrent edit kept
