"""
Tests for cross_mesh_identity_bridge module.

Covers success, denial, state transitions, serialization, and edge cases.
"""

import pytest
from unittest.mock import MagicMock

from agent_environment_lab.ai_native.cross_mesh_identity_bridge import (
    BridgeState,
    BridgePolicy,
    BridgeRequest,
    CrossMeshIdentityBridgeManager,
    CrossMeshBridgeError,
    BridgeNotFoundError,
    InvalidBridgeStateError,
    MissingSignatureError,
    MissingProofError,
    TrustDomainDeniedError,
    AuthorizationDeniedError,
    DuplicateBridgeError,
)
from agent_environment_lab.ai_native.trust_domain_topology import (
    TrustDomainTopology,
    DomainType,
    DelegationPolicy,
)
from agent_environment_lab.ai_native.signed_identity import SignedIdentityStore
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestation,
    sign_attestation,
    create_attestation,
    verify_attestation,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def identity_store():
    """Create an in‑memory identity store and seed with two agents."""
    store = SignedIdentityStore()
    # Agent source
    source_identity = store.create_identity(
        agent_id="ai://agent/source",
        display_name="Source Agent",
        trust_domain="personal",
        metadata={},
    )
    # Agent target
    target_identity = store.create_identity(
        agent_id="ai://agent/target",
        display_name="Target Agent",
        trust_domain="team",
        metadata={},
    )
    return store

@pytest.fixture
def topology():
    """Default trust topology (from trust_domain_topology)."""
    return TrustDomainTopology()

@pytest.fixture
def manager(identity_store, topology):
    """Default bridge manager."""
    mgr = CrossMeshIdentityBridgeManager(
        identity_store=identity_store,
        topology=topology,
        verifier_secret=b"test-verifier-secret",
    )
    return mgr

@pytest.fixture
def source_id():
    return "ai://agent/source"

@pytest.fixture
def target_id():
    return "ai://agent/target"

@pytest.fixture
def policy():
    return BridgePolicy(
        required_proof_refs=frozenset(["ai://proof/proof-1"]),
        min_trust_level=1,
        allow_chain_delegation=False,
    )

@pytest.fixture
def signed_bridge_request(identity_store, source_id, target_id, policy):
    """Create a bridge request with valid signatures from source and target."""
    bridge = BridgeRequest(
        source_identity_ref=source_id,
        target_identity_ref=target_id,
        source_domain="personal",
        target_domain="team",
        policy=policy,
        state=BridgeState.PROPOSED,
    )
    # Sign with identities
    source_identity = identity_store.get(source_id)
    target_identity = identity_store.get(target_id)
    bridge = replace(bridge,
                     source_signature=source_identity.sign(bridge.signing_payload),
                     target_signature=target_identity.sign(bridge.signing_payload))
    return bridge

# Helper
def replace(elem, **kwargs):
    """Simple replace function for dataclass (not frozen in this module)."""
    return dataclasses.replace(elem, **kwargs)

import dataclasses

# Sign helper
def sign_bridge(bridge, identity):
    payload = bridge.signing_payload
    return identity.sign(payload)

# ---------------------------------------------------------------------------
# Tests: BridgeRequest creation and signatures
# ---------------------------------------------------------------------------

class TestBridgeRequestCreation:
    def test_create_with_valid_signatures(self, manager, signed_bridge_request):
        bridge = signed_bridge_request
        # Try adding to manager via create_bridge
        created = manager.create_bridge(
            source_identity_ref=bridge.source_identity_ref,
            target_identity_ref=bridge.target_identity_ref,
            source_domain=bridge.source_domain,
            target_domain=bridge.target_domain,
            policy=bridge.policy,
            source_signature_hex=bridge.source_signature,
            target_signature_hex=bridge.target_signature,
        )
        assert created.bridge_id is not None
        assert created.state == BridgeState.PROPOSED

    def test_missing_source_signature_raises(self, manager, signed_bridge_request, source_id, target_id, policy):
        with pytest.raises(MissingSignatureError):
            manager.create_bridge(
                source_identity_ref=source_id,
                target_identity_ref=target_id,
                source_domain="personal",
                target_domain="team",
                policy=policy,
                source_signature_hex="",
                target_signature_hex=signed_bridge_request.target_signature,
            )

    def test_invalid_source_signature_raises(self, manager, signed_bridge_request, source_id, target_id, policy):
        bad_sig = "00" * 64
        with pytest.raises(MissingSignatureError):
            manager.create_bridge(
                source_identity_ref=source_id,
                target_identity_ref=target_id,
                source_domain="personal",
                target_domain="team",
                policy=policy,
                source_signature_hex=bad_sig,
                target_signature_hex=signed_bridge_request.target_signature,
            )

    def test_create_duplicate_raises(self, manager, signed_bridge_request):
        manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        with pytest.raises(DuplicateBridgeError):
            manager.create_bridge(
                source_identity_ref=signed_bridge_request.source_identity_ref,
                target_identity_ref=signed_bridge_request.target_identity_ref,
                source_domain=signed_bridge_request.source_domain,
                target_domain=signed_bridge_request.target_domain,
                policy=signed_bridge_request.policy,
                source_signature_hex=signed_bridge_request.source_signature,
                target_signature_hex=signed_bridge_request.target_signature,
            )

# ---------------------------------------------------------------------------
# Tests: State transitions
# ---------------------------------------------------------------------------

class TestBridgeStateTransitions:
    def test_happy_path(self, manager, signed_bridge_request, identity_store, source_id, target_id):
        # Create bridge
        bridge = manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        bid = bridge.bridge_id

        # Add required proof
        # Create a valid attestation for proof_ref
        attestation = create_attestation(
            verifier_id="verifier-1",
            verifier_name="Test Verifier",
            object_ref="ai://proof/proof-1",
            state_hash="dummy",
            passed=True,
            confidence=1.0,
            evidence={},
        )
        sign_attestation(attestation, b"test-verifier-secret")
        manager.add_proof(bid, attestation)

        # Submit verification
        manager.submit_verification(bid)
        # Verify (should pass)
        manager.verify(bid)
        bridge = manager.get(bid)
        assert bridge.state == BridgeState.VERIFIED

        # Approve
        manager.approve(bid)
        bridge = manager.get(bid)
        assert bridge.state == BridgeState.APPROVED

        # Activate
        manager.activate(bid)
        bridge = manager.get(bid)
        assert bridge.state == BridgeState.ACTIVE

    def test_reject_from_proposed(self, manager, signed_bridge_request):
        bridge = manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        manager.reject(bridge.bridge_id, "test rejection")
        b = manager.get(bridge.bridge_id)
        assert b.state == BridgeState.REJECTED

    def test_expire_from_verified(self, manager, signed_bridge_request):
        bridge = manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        # Add required proof
        attestation = create_attestation(
            verifier_id="v1", verifier_name="v", object_ref="ai://proof/proof-1",
            state_hash="dummy", passed=True, confidence=1.0,
        )
        sign_attestation(attestation, b"test-verifier-secret")
        manager.add_proof(bridge.bridge_id, attestation)
        manager.submit_verification(bridge.bridge_id)
        manager.verify(bridge.bridge_id)
        # Now expire
        manager.expire(bridge.bridge_id)
        b = manager.get(bridge.bridge_id)
        assert b.state == BridgeState.EXPIRED

    def test_revocation_by_source(self, manager, signed_bridge_request, identity_store, source_id):
        bridge = manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        # Add proof and activate
        attestation = create_attestation(
            verifier_id="v1", verifier_name="v", object_ref="ai://proof/proof-1",
            state_hash="dummy", passed=True, confidence=1.0,
        )
        sign_attestation(attestation, b"test-verifier-secret")
        manager.add_proof(bridge.bridge_id, attestation)
        manager.submit_verification(bridge.bridge_id)
        manager.verify(bridge.bridge_id)
        manager.approve(bridge.bridge_id)
        manager.activate(bridge.bridge_id)

        # Revoke by source
        revoke_payload = {"action": "revoke_bridge", "bridge_id": bridge.bridge_id,
                          "revoker_identity_ref": source_id}
        source_identity = identity_store.get(source_id)
        sig = source_identity.sign(revoke_payload)
        manager.revoke(bridge.bridge_id, source_id, sig)
        b = manager.get(bridge.bridge_id)
        assert b.state == BridgeState.REVOKED

    def test_revocation_requires_signature(self, manager, signed_bridge_request, source_id):
        bridge = manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        # Activate
        attestation = create_attestation(
            verifier_id="v1", verifier_name="v", object_ref="ai://proof/proof-1",
            state_hash="dummy", passed=True, confidence=1.0,
        )
        sign_attestation(attestation, b"test-verifier-secret")
        manager.add_proof(bridge.bridge_id, attestation)
        manager.submit_verification(bridge.bridge_id)
        manager.verify(bridge.bridge_id)
        manager.approve(bridge.bridge_id)
        manager.activate(bridge.bridge_id)

        with pytest.raises(MissingSignatureError):
            manager.revoke(bridge.bridge_id, source_id, "bad-sig")

    def test_invalid_state_transition_raises(self, manager, signed_bridge_request):
        bridge = manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        # Cannot activate directly from PROPOSED
        with pytest.raises(InvalidBridgeStateError):
            manager.activate(bridge.bridge_id)

# ---------------------------------------------------------------------------
# Tests: Trust domain denial
# ---------------------------------------------------------------------------

class TestDomainDelegationDenial:
    def test_personal_to_public_denied(self, manager, signed_bridge_request, source_id, target_id):
        # Override domains to something not allowed by default topology
        policy = BridgePolicy()
        bridge = BridgeRequest(
            source_identity_ref=source_id,
            target_identity_ref=target_id,
            source_domain="personal",
            target_domain="public",  # default topology does not allow personal->public
            policy=policy,
            state=BridgeState.PROPOSED,
        )
        source_identity = manager._identity_store.get(source_id)
        target_identity = manager._identity_store.get(target_id)
        bridge = replace(bridge,
                         source_signature=source_identity.sign(bridge.signing_payload),
                         target_signature=target_identity.sign(bridge.signing_payload))
        manager._bridges = {}  # bypass duplicate check
        bridge = manager.create_bridge(
            source_identity_ref=source_id,
            target_identity_ref=target_id,
            source_domain="personal",
            target_domain="public",
            policy=policy,
            source_signature_hex=bridge.source_signature,
            target_signature_hex=bridge.target_signature,
        )
        manager.submit_verification(bridge.bridge_id)
        result = manager.verify(bridge.bridge_id)
        # Verify should reject
        assert result.state == BridgeState.REJECTED

# ---------------------------------------------------------------------------
# Tests: Proof checks
# ---------------------------------------------------------------------------

class TestProofRequirements:
    def test_missing_proof_rejects(self, manager, signed_bridge_request):
        bridge = manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        manager.submit_verification(bridge.bridge_id)
        result = manager.verify(bridge.bridge_id)
        assert result.state == BridgeState.REJECTED
        assert "missing/invalid proofs" in result.metadata.get("rejection_reason", "").lower()

    def test_invalid_proof_signature_rejects(self, manager, signed_bridge_request):
        bridge = manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        # Create an attestation with wrong secret
        bad_attestation = create_attestation(
            verifier_id="v1", verifier_name="v", object_ref="ai://proof/proof-1",
            state_hash="dummy", passed=True, confidence=1.0,
        )
        sign_attestation(bad_attestation, b"wrong-secret")
        with pytest.raises(MissingProofError):
            manager.add_proof(bridge.bridge_id, bad_attestation)

# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_bridge_request_roundtrip(self, signed_bridge_request):
        d = signed_bridge_request.to_dict()
        restored = BridgeRequest.from_dict(d)
        assert restored.bridge_id == signed_bridge_request.bridge_id
        assert restored.source_signature == signed_bridge_request.source_signature
        assert restored.state == signed_bridge_request.state
        # policy roundtrip
        assert restored.policy.required_proof_refs == signed_bridge_request.policy.required_proof_refs

    def test_bridge_policy_roundtrip(self):
        policy = BridgePolicy(
            required_proof_refs=frozenset(["ai://proof/a", "ai://proof/b"]),
            required_capability_refs=frozenset(["ai://capability/c1"]),
            min_trust_level=5,
            allow_chain_delegation=True,
            expiration_policy="P30D",
        )
        d = policy.to_dict()
        restored = BridgePolicy.from_dict(d)
        assert restored == policy

# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_bridge_not_found(self, manager):
        with pytest.raises(BridgeNotFoundError):
            manager.get("nonexistent")

    def test_cannot_add_proof_to_active_bridge(self, manager, signed_bridge_request):
        # Activate a bridge fully
        bridge = manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        att = create_attestation("v1", "v", "ai://proof/proof-1", "dummy", True)
        sign_attestation(att, b"test-verifier-secret")
        manager.add_proof(bridge.bridge_id, att)
        manager.submit_verification(bridge.bridge_id)
        manager.verify(bridge.bridge_id)
        manager.approve(bridge.bridge_id)
        manager.activate(bridge.bridge_id)
        # Now try to add another proof
        with pytest.raises(InvalidBridgeStateError):
            manager.add_proof(bridge.bridge_id, att)

    def test_export_state(self, manager, signed_bridge_request):
        manager.create_bridge(
            source_identity_ref=signed_bridge_request.source_identity_ref,
            target_identity_ref=signed_bridge_request.target_identity_ref,
            source_domain=signed_bridge_request.source_domain,
            target_domain=signed_bridge_request.target_domain,
            policy=signed_bridge_request.policy,
            source_signature_hex=signed_bridge_request.source_signature,
            target_signature_hex=signed_bridge_request.target_signature,
        )
        exported = manager.export_state()
        assert len(exported["bridges"]) == 1
