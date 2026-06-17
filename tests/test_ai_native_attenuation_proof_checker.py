"""
Tests for attenuation_proof_checker.

Exercises success, denial/failure, and edge cases.
"""

import pytest
from datetime import datetime, timedelta, timezone

from agent_environment_lab.ai_native.capability_token import (
    create_token,
    issue_token,
    attenuate_token,
)
from agent_environment_lab.ai_native.attenuation_proof_checker import (
    verify_attenuation,
    verify_chain,
    sign_proof,
    verify_proof_signature,
)

SECRET = b"test-secret-32-bytes-long-for-hmac!!"


def make_token(**kwargs):
    """Helper to create an unsigned token with default fields."""
    defaults = {
        "issuer": "ai://principal/alice",
        "subject": "ai://agent/bob",
        "audience": "ai://gate/main",
        "allowed_actions": ("read", "write"),
        "alg": "HS256",
        "ttl_seconds": 3600,
    }
    defaults.update(kwargs)
    token = create_token(**defaults)
    # sign it for realism; verification does not check signature by default
    return token


def test_verify_valid_attenuation():
    """Success case: child is a strict subset of parent."""
    parent = make_token(allowed_actions=("read", "write", "delete"))
    child = make_token(
        allowed_actions=("read", "write"),
        parent_id=parent.token_id,
        caveats=("no_external_communication",),
    )
    proof = verify_attenuation(parent, child)
    assert proof.valid, proof.reason
    assert proof.parent_token_id == parent.token_id
    assert proof.child_token_id == child.token_id


def test_verify_expanded_actions_denied():
    """Child must not expand allowed_actions beyond parent."""
    parent = make_token(allowed_actions=("read",))
    child = make_token(
        allowed_actions=("read", "write"),
        parent_id=parent.token_id,
    )
    proof = verify_attenuation(parent, child)
    assert not proof.valid
    assert "subset" in proof.reason


def test_verify_expanded_capabilities_denied():
    """Child must not expand granted_capabilities beyond parent."""
    parent = make_token(granted_capabilities=("view",))
    child = make_token(
        allowed_actions=parent.allowed_actions,
        granted_capabilities=("view", "edit"),
        parent_id=parent.token_id,
    )
    proof = verify_attenuation(parent, child)
    assert not proof.valid
    assert "subset" in proof.reason


def test_verify_missing_parent_caveats_denied():
    """Child must keep all parent caveats."""
    parent = make_token(caveats=("no_irreversible", "no_external_communication"))
    child = make_token(
        allowed_actions=parent.allowed_actions,
        caveats=("no_irreversible",),  # dropped no_external_communication
        parent_id=parent.token_id,
    )
    proof = verify_attenuation(parent, child)
    assert not proof.valid
    assert "no_external_communication" in proof.reason


def test_verify_child_expiry_later_than_parent_denied():
    """Child expiry must not be later than parent expiry."""
    parent = make_token(expiry="2099-01-01T00:00:00Z")
    child = make_token(
        allowed_actions=parent.allowed_actions,
        parent_id=parent.token_id,
        expiry="2100-01-01T00:00:00Z",
    )
    proof = verify_attenuation(parent, child)
    assert not proof.valid
    assert "expiry" in proof.reason


def test_verify_child_caveats_added_valid():
    """Addition of extra caveats is allowed."""
    parent = make_token(caveats=("no_irreversible",))
    child = make_token(
        allowed_actions=parent.allowed_actions,
        parent_id=parent.token_id,
        caveats=("no_irreversible", "deny_action:delete"),
    )
    proof = verify_attenuation(parent, child)
    assert proof.valid


def test_verify_target_ids_subset():
    """Child target_ids must be a subset of parent target_ids."""
    parent = make_token(target_ids=("a", "b", "c"))
    child = make_token(
        allowed_actions=parent.allowed_actions,
        parent_id=parent.token_id,
        target_ids=("b",),
    )
    proof = verify_attenuation(parent, child)
    assert proof.valid

    child2 = make_token(
        allowed_actions=parent.allowed_actions,
        parent_id=parent.token_id,
        target_ids=("a", "d"),
    )
    proof2 = verify_attenuation(parent, child2)
    assert not proof2.valid
    assert "subset" in proof2.reason


def test_verify_target_ids_none_to_some_denied():
    """If parent targets is None, child must not specify targets."""
    parent = make_token(target_ids=None)
    child = make_token(
        allowed_actions=parent.allowed_actions,
        parent_id=parent.token_id,
        target_ids=("some_id",),
    )
    proof = verify_attenuation(parent, child)
    assert not proof.valid
    assert "no restriction" in proof.reason


def test_verify_parent_lineage_mismatch():
    """Child parent_id must match parent token_id."""
    parent = make_token()
    child = make_token(
        allowed_actions=parent.allowed_actions,
        parent_id="wrong-id",
    )
    proof = verify_attenuation(parent, child)
    assert not proof.valid
    assert "parent_id" in proof.reason


def test_verify_chain_valid():
    """Verify a chain of three tokens, each valid attenuation."""
    parent = make_token(allowed_actions=("read", "write", "delete"))
    child1 = make_token(
        allowed_actions=("read", "write"),
        parent_id=parent.token_id,
        caveats=("added_caveat",),
    )
    child2 = make_token(
        allowed_actions=("read",),
        parent_id=child1.token_id,
        caveats=("added_caveat", "another_caveat"),
    )
    proofs = verify_chain([parent, child1, child2])
    assert len(proofs) == 2
    assert all(p.valid for p in proofs)


def test_verify_chain_stops_on_failure():
    """Chain verification short-circuits on first invalid attenuation."""
    parent = make_token(allowed_actions=("read",))
    child_bad = make_token(
        allowed_actions=("read", "write"),
        parent_id=parent.token_id,
    )
    child_ok = make_token(
        allowed_actions=("read",),
        parent_id=child_bad.token_id,
    )
    proofs = verify_chain([parent, child_bad, child_ok])
    assert len(proofs) == 1
    assert not proofs[0].valid


def test_verify_parent_expired_denied():
    """Expired parent token rejects any child."""
    parent = make_token(ttl_seconds=-1)  # already expired
    child = make_token(
        allowed_actions=parent.allowed_actions,
        parent_id=parent.token_id,
    )
    proof = verify_attenuation(parent, child)
    assert not proof.valid
    assert "expired" in proof.reason.lower()


def test_verify_malformed_parent_expiry_denied():
    """Parent with malformed expiry string fails immediately."""
    parent = make_token(expiry="not-a-date")
    child = make_token(
        allowed_actions=parent.allowed_actions,
        parent_id=parent.token_id,
    )
    proof = verify_attenuation(parent, child)
    assert not proof.valid
    assert "malformed" in proof.reason


def test_verify_malformed_child_expiry_denied():
    """Child with malformed expiry string fails."""
    parent = make_token()
    child = make_token(
        allowed_actions=parent.allowed_actions,
        parent_id=parent.token_id,
        expiry="not-a-date",
    )
    proof = verify_attenuation(parent, child)
    assert not proof.valid
    assert "malformed" in proof.reason


def test_wildcard_parent_actions_allow_any_child_actions():
    """If parent has '*', child can have any allowed_actions."""
    parent = make_token(allowed_actions=("*",))
    child = make_token(
        allowed_actions=("anything", "goes"),
        parent_id=parent.token_id,
    )
    proof = verify_attenuation(parent, child)
    assert proof.valid


def test_wildcard_parent_actions_allow_any_granted_capabilities():
    """Wildcard parent allows child to have any granted capabilities."""
    parent = make_token(allowed_actions=("*",))
    child = make_token(
        allowed_actions=("read",),
        granted_capabilities=("admin", "power"),
        parent_id=parent.token_id,
    )
    proof = verify_attenuation(parent, child)
    assert proof.valid


def test_sign_and_verify_proof():
    """Proof signing round-trip."""
    parent = make_token()
    child = make_token(allowed_actions=parent.allowed_actions, parent_id=parent.token_id)
    proof = verify_attenuation(parent, child)
    assert proof.valid
    signed = sign_proof(proof, SECRET)
    assert signed.signature
    assert verify_proof_signature(signed, SECRET)
    assert not verify_proof_signature(signed, b"wrong-key-32-bytes-long-for-test!!")


def test_unsigned_proof_fails_signature_check():
    """Unsigned proof should not verify."""
    proof = verify_attenuation(make_token(), make_token())
    proof.signature = ""
    assert not verify_proof_signature(proof, SECRET)
