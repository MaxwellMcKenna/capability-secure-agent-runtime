"""
Tests for identity continuity proof module.
"""
import json
import pytest

from agent_environment_lab.ai_native.identity_continuity_proof import (
    ContinuityProof,
    ContinuityProofStore,
    IdentityContinuityProver,
    IdentityContinuityVerifier,
    ProofState,
    ProofNotFoundError,
    InvalidProofStateError,
    IdentityNotFoundError,
    SignatureVerificationError,
    CapabilityDeniedError,
    AttestationRequiredError,
    PolicyViolationError,
    VerificationFailureError,
    compute_resume_state_hash,
)
from agent_environment_lab.agent_identity import (
    AgentIdentity,
    AgentIdentityStore,
    AttestationRecord,
    create_card,
    verify_card,
)
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.capabilities import CapabilityGate


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_agent_identity(agent_id: str, with_private: bool = True):
    from agent_environment_lab._vendored_ed25519 import public_key_from_seed
    import secrets
    private = secrets.token_bytes(32)
    public = public_key_from_seed(private)
    return AgentIdentity(
        agent_id=agent_id,
        display_name=agent_id,
        public_key=public,
        private_key=private if with_private else b"",
        default_subject=agent_id,
    )


def _make_identity_store_with(alice: AgentIdentity, bob: AgentIdentity | None = None) -> AgentIdentityStore:
    # Use a temp file
    import tempfile, os
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl")
    path = tmp.name
    tmp.close()
    store = AgentIdentityStore(path)
    store._agents[alice.agent_id] = alice
    store._append("upsert", alice.to_dict(), {"action": "identity:create", "agent_id": alice.agent_id})
    if bob:
        store._agents[bob.agent_id] = bob
        store._append("upsert", bob.to_dict(), {"action": "identity:create", "agent_id": bob.agent_id})
    return store


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def alice_identity():
    return _make_agent_identity("alice", with_private=True)

@pytest.fixture
def bob_identity():
    return _make_agent_identity("bob", with_private=True)

@pytest.fixture
def identity_store(alice_identity, bob_identity):
    return _make_identity_store_with(alice_identity, bob_identity)

@pytest.fixture
def intent_store():
    store = IntentCellStore(":memory:")
    store.create(owner="alice", goal="test intent", budget=100, intent_id="int-1")
    store.create(owner="bob", goal="another", intent_id="int-2")
    return store

@pytest.fixture
def proof_store():
    return ContinuityProofStore(":memory:")

@pytest.fixture
def capability_gate():
    # A simple gate: grant 'intent:resume' to alice, deny to others
    from agent_environment_lab.capabilities import CapabilityGate
    gate = CapabilityGate()
    gate._capabilities = {}  # reset for test
    # We'll mock authorize_action
    class MockGate(CapabilityGate):
        def authorize_action(self, action, subject_id, context, capability_id):
            from agent_environment_lab.capabilities import GateDecision
            if action.kind == "intent:resume" and subject_id == "alice":
                return GateDecision(allowed=True, reason="ok")
            return GateDecision(allowed=False, reason="denied")
    return MockGate()

@pytest.fixture
def verifier_mesh():
    mesh = VerifierMesh(":memory:")
    mesh.register(VerifierSpec(verifier_id="v1", name="always_pass", verifier_type="static_check", check_data="ok"))
    mesh.register(VerifierSpec(verifier_id="v2", name="always_fail", verifier_type="static_check", check_data=""))
    return mesh


# ---------------------------------------------------------------------------
# Tests – Proof Data
# ---------------------------------------------------------------------------

def test_proof_roundtrip():
    p = ContinuityProof(
        agent_ref="ai://agent/alice",
        intent_ref="ai://intent/int-1",
        resume_state_hash="abc123",
        constraints=[{"type": "capability", "target": "intent:resume"}],
        signature="deadbeef",
        state="pending",
    )
    d = p.to_dict()
    p2 = ContinuityProof.from_dict(d)
    assert p2.proof_id == p.proof_id
    assert p2.agent_ref == p.agent_ref
    assert p2.constraints == p.constraints
    assert p2.signature == p.signature
    assert p2.state == p.state

    js = p.to_json()
    p3 = ContinuityProof.from_json(js)
    assert p3.resume_state_hash == p.resume_state_hash


def test_signing_payload_excludes_signature_and_state():
    p = ContinuityProof(
        agent_ref="ai://agent/alice",
        intent_ref="ai://intent/int-1",
        resume_state_hash="hash",
        constraints=[{"type": "capability", "target": "resume"}],
        signature="sig",
        state="verified",
    )
    payload = p._signing_payload()
    assert "signature" not in payload
    assert "state" not in payload
    assert payload["agent_ref"] == "ai://agent/alice"


def test_state_transitions():
    p = ContinuityProof(state=ProofState.PENDING.value)
    # pending -> verifying
    p.state = ProofState.VERIFYING.value
    # verifying -> verified
    p.state = ProofState.VERIFIED.value
    # verified -> revoked
    p.state = ProofState.REVOKED.value
    # try an invalid transition -> raises
    with pytest.raises(InvalidProofStateError):
        from agent_environment_lab.ai_native.identity_continuity_proof import _assert_transition
        _assert_transition(ProofState.REVOKED, ProofState.VERIFIED)


def test_store_create_and_get(proof_store):
    p = ContinuityProof(
        agent_ref="ai://agent/alice",
        intent_ref="ai://intent/int-1",
        resume_state_hash="testhash",
    )
    proof_store.create(p)
    retrieved = proof_store.get(p.proof_id)
    assert retrieved is not None
    assert retrieved.agent_ref == p.agent_ref
    assert retrieved.intent_ref == p.intent_ref


def test_store_require_missing(proof_store):
    with pytest.raises(ProofNotFoundError):
        proof_store.require("nonexistent")


def test_store_list_filters(proof_store):
    p1 = ContinuityProof(agent_ref="ai://agent/alice", intent_ref="ai://intent/int-1", resume_state_hash="h1", state="pending")
    p2 = ContinuityProof(agent_ref="ai://agent/bob", intent_ref="ai://intent/int-2", resume_state_hash="h2", state="verified")
    proof_store.create(p1)
    proof_store.create(p2)
    assert len(proof_store.list(agent_ref="ai://agent/alice")) == 1
    assert len(proof_store.list(state="verified")) == 1
    assert len(proof_store.list(intent_ref="ai://intent/int-1")) == 1


# ---------------------------------------------------------------------------
# Tests – Prover
# ---------------------------------------------------------------------------

def test_prover_create_and_sign(intent_store, alice_identity):
    prover = IdentityContinuityProver(identity_store=None, intent_store=intent_store)
    proof = prover.create_proof(
        agent_ref="ai://agent/alice",
        intent_ref="ai://intent/int-1",
        resume_state_hash="hash1",
        constraints=[{"type": "capability", "target": "intent:resume"}],
    )
    assert proof.state == "pending"
    assert proof.signature == ""

    # Sign
    signed = prover.sign_proof(proof, alice_identity)
    assert signed.signature
    assert signed.state == "pending"


def test_prover_missing_intent(intent_store):
    prover = IdentityContinuityProver(identity_store=None, intent_store=intent_store)
    with pytest.raises(IdentityNotFoundError):
        prover.create_proof("ai://agent/alice", "ai://intent/nonexistent", "hash")


def test_prover_sign_without_private_key():
    identity = _make_agent_identity("alice", with_private=False)
    prover = IdentityContinuityProver()
    proof = ContinuityProof(agent_ref="ai://agent/alice", intent_ref="ai://intent/int-1", resume_state_hash="h")
    with pytest.raises(Exception):
        prover.sign_proof(proof, identity)


# ---------------------------------------------------------------------------
# Tests – Verifier
# ---------------------------------------------------------------------------

def test_verify_success(alice_identity, identity_store, intent_store, capability_gate):
    prover = IdentityContinuityProver(identity_store=identity_store, intent_store=intent_store)
    proof = prover.create_proof(
        agent_ref="ai://agent/alice",
        intent_ref="ai://intent/int-1",
        resume_state_hash="hash",
        constraints=[{"requirement_type": "capability", "target": "intent:resume"}],
    )
    signed = prover.sign_proof(proof, alice_identity)
    assert signed.signature

    verifier = IdentityContinuityVerifier(
        identity_store=identity_store,
        capability_gate=capability_gate,
        verifier_mesh=None,
    )
    verified = verifier.verify(signed)
    assert verified.state == ProofState.VERIFIED.value


def test_verify_signature_fails(alice_identity, bob_identity, identity_store):
    prover = IdentityContinuityProver(identity_store=identity_store)
    proof = prover.create_proof("ai://agent/alice", "ai://intent/int-1", "hash")
    # Sign with bob's key, but agent_ref is alice -> signature mismatch
    signed = prover.sign_proof(proof, bob_identity)
    verifier = IdentityContinuityVerifier(identity_store=identity_store)
    with pytest.raises(SignatureVerificationError):
        verifier.verify(signed)


def test_verify_capability_denied(alice_identity, identity_store, intent_store):
    # No capability gate -> denied
    prover = IdentityContinuityProver(identity_store=identity_store, intent_store=intent_store)
    proof = prover.create_proof(
        "ai://agent/alice",
        "ai://intent/int-1",
        "hash",
        constraints=[{"requirement_type": "capability", "target": "intent:resume"}],
    )
    signed = prover.sign_proof(proof, alice_identity)
    verifier = IdentityContinuityVerifier(identity_store=identity_store, capability_gate=None)
    with pytest.raises(CapabilityDeniedError):
        verifier.verify(signed)


def test_verify_attestation_required(alice_identity, identity_store, intent_store, capability_gate):
    prover = IdentityContinuityProver(identity_store=identity_store, intent_store=intent_store)
    proof = prover.create_proof(
        "ai://agent/alice",
        "ai://intent/int-1",
        "hash",
        constraints=[{"requirement_type": "attestation", "target": "ai://agent/bob"}],
    )
    signed = prover.sign_proof(proof, alice_identity)
    verifier = IdentityContinuityVerifier(identity_store=identity_store, capability_gate=capability_gate)
    with pytest.raises(AttestationRequiredError):
        verifier.verify(signed)


def test_verify_with_attestation(alice_identity, bob_identity, identity_store, intent_store, capability_gate):
    # Bob attests to alice
    identity_store.attest(
        attester_id=bob_identity.agent_id,
        attestee_id=alice_identity.agent_id,
        claim="trust",
    )
    prover = IdentityContinuityProver(identity_store=identity_store, intent_store=intent_store)
    proof = prover.create_proof(
        "ai://agent/alice",
        "ai://intent/int-1",
        "hash",
        constraints=[{"requirement_type": "attestation", "target": "ai://agent/bob"}],
    )
    signed = prover.sign_proof(proof, alice_identity)
    verifier = IdentityContinuityVerifier(identity_store=identity_store, capability_gate=capability_gate)
    verified = verifier.verify(signed)
    assert verified.state == ProofState.VERIFIED.value


def test_verify_verifier_pass(alice_identity, identity_store, intent_store, capability_gate, verifier_mesh):
    prover = IdentityContinuityProver(identity_store=identity_store, intent_store=intent_store)
    proof = prover.create_proof(
        "ai://agent/alice",
        "ai://intent/int-1",
        "hash",
        constraints=[{"requirement_type": "verifier", "target": "v1"}],
    )
    signed = prover.sign_proof(proof, alice_identity)
    verifier = IdentityContinuityVerifier(
        identity_store=identity_store,
        capability_gate=capability_gate,
        verifier_mesh=verifier_mesh,
    )
    verified = verifier.verify(signed)
    assert verified.state == ProofState.VERIFIED.value


def test_verify_verifier_fail(alice_identity, identity_store, intent_store, capability_gate, verifier_mesh):
    prover = IdentityContinuityProver(identity_store=identity_store, intent_store=intent_store)
    proof = prover.create_proof(
        "ai://agent/alice",
        "ai://intent/int-1",
        "hash",
        constraints=[{"requirement_type": "verifier", "target": "v2"}],
    )
    signed = prover.sign_proof(proof, alice_identity)
    verifier = IdentityContinuityVerifier(
        identity_store=identity_store,
        capability_gate=capability_gate,
        verifier_mesh=verifier_mesh,
    )
    with pytest.raises(VerificationFailureError):
        verifier.verify(signed)
    # After failure, state should be FAILED
    assert signed.state == ProofState.FAILED.value


def test_verify_policy_denied(alice_identity, identity_store, intent_store, capability_gate):
    def policy(rule_ctx):
        return False
    prover = IdentityContinuityProver(identity_store=identity_store, intent_store=intent_store)
    proof = prover.create_proof(
        "ai://agent/alice",
        "ai://intent/int-1",
        "hash",
        constraints=[{"requirement_type": "policy", "target": "dummy_policy"}],
    )
    signed = prover.sign_proof(proof, alice_identity)
    verifier = IdentityContinuityVerifier(
        identity_store=identity_store,
        capability_gate=capability_gate,
        policy_evaluator=policy,
    )
    with pytest.raises(PolicyViolationError):
        verifier.verify(signed)


def test_verify_twice_raises(alice_identity, identity_store, intent_store, capability_gate):
    prover = IdentityContinuityProver(identity_store=identity_store, intent_store=intent_store)
    proof = prover.create_proof("ai://agent/alice", "ai://intent/int-1", "hash")
    signed = prover.sign_proof(proof, alice_identity)
    verifier = IdentityContinuityVerifier(identity_store=identity_store, capability_gate=capability_gate)
    verifier.verify(signed)
    with pytest.raises(InvalidProofStateError):
        verifier.verify(signed)


def test_revoke(proof_store, alice_identity, identity_store, intent_store, capability_gate):
    prover = IdentityContinuityProver(identity_store=identity_store, intent_store=intent_store)
    proof = prover.create_proof("ai://agent/alice", "ai://intent/int-1", "hash")
    signed = prover.sign_proof(proof, alice_identity)
    verifier = IdentityContinuityVerifier(identity_store=identity_store, capability_gate=capability_gate)
    verified = verifier.verify(signed)
    assert verified.state == ProofState.VERIFIED.value
    verifier.revoke(verified)
    assert verified.state == ProofState.REVOKED.value


def test_compute_resume_state_hash():
    state = {"key": "value", "list": [1, 2, 3]}
    h = compute_resume_state_hash(state)
    assert isinstance(h, str)
    assert len(h) == 64


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_verify_missing_agent(identity_store, capability_gate):
    # point to agent not in store
    prover = IdentityContinuityProver()
    proof = ContinuityProof(
        agent_ref="ai://agent/unknown",
        intent_ref="ai://intent/int-1",
        resume_state_hash="h",
        state=ProofState.PENDING.value,
    )
    verifier = IdentityContinuityVerifier(identity_store=identity_store, capability_gate=capability_gate)
    # signature verification will fail because unknown agent
    with pytest.raises(SignatureVerificationError):
        verifier.verify(proof)


def test_store_update(proof_store):
    p = ContinuityProof(
        agent_ref="ai://agent/alice",
        intent_ref="ai://intent/int-1",
        resume_state_hash="initial",
    )
    proof_store.create(p)
    p.resume_state_hash = "updated"
    p.state = ProofState.VERIFIED.value
    proof_store.update(p)
    retrieved = proof_store.get(p.proof_id)
    assert retrieved.resume_state_hash == "updated"
    assert retrieved.state == ProofState.VERIFIED.value
