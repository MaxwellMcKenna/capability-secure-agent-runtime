"""Tests for challenge-response verifier protocol (DS-327)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from agent_environment_lab.ai_native.challenge_response_verifier_protocol import (
    ChallengeResponseVerifierProtocol,
    ChallengeState,
    Challenge,
    ChallengeResponse,
    AuthorityRequiredError,
    InvalidStateTransitionError,
    ChallengeNotFoundError,
    DeadlinePassedError,
)


def future_iso(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


def past_iso(seconds: int) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()


@pytest.fixture
def protocol():
    p = ChallengeResponseVerifierProtocol(db_path=":memory:")
    yield p
    p.close()


@pytest.fixture
def auth():
    return "auth-token"


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------

def test_create_challenge_success(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/test",
        challenger_ref="ai://agent/challenger1",
        reason="Suspicious proof",
        deadline=future_iso(3600),
        authority_token=auth,
    )
    assert ch.state == ChallengeState.PENDING.value
    assert ch.claim_ref == "ai://claim/test"
    assert ch.challenge_id


def test_create_challenge_missing_authority_raises(protocol):
    with pytest.raises(AuthorityRequiredError):
        protocol.create_challenge(
            claim_ref="ai://claim/x",
            challenger_ref="alice",
            reason="no auth",
            deadline=future_iso(3600),
            authority_token="",
        )


def test_create_challenge_empty_claim_ref_raises(protocol, auth):
    with pytest.raises(ValueError):
        protocol.create_challenge(
            claim_ref="",
            challenger_ref="alice",
            reason="no claim",
            deadline=future_iso(3600),
            authority_token=auth,
        )


def test_create_challenge_past_deadline_raises(protocol, auth):
    with pytest.raises(ValueError, match="deadline must be in the future"):
        protocol.create_challenge(
            claim_ref="ai://claim/y",
            challenger_ref="bob",
            reason="late",
            deadline=past_iso(10),
            authority_token=auth,
        )


# ---------------------------------------------------------------------------
# Response
# ---------------------------------------------------------------------------

def test_respond_success(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/1",
        challenger_ref="alice",
        reason="doubts",
        deadline=future_iso(300),
        authority_token=auth,
    )
    updated = protocol.respond(
        challenge_id=ch.challenge_id,
        responder_ref="bob",
        evidence_refs=["ai://proof/p1"],
        explanation="Here is proof",
        authority_token=auth,
    )
    assert updated.state == ChallengeState.RESPONDED.value
    assert updated.response is not None
    assert updated.response.explanation == "Here is proof"
    assert updated.response.responder_ref == "bob"


def test_respond_missing_authority_raises(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/2",
        challenger_ref="alice",
        reason="test",
        deadline=future_iso(300),
        authority_token=auth,
    )
    with pytest.raises(AuthorityRequiredError):
        protocol.respond(
            challenge_id=ch.challenge_id,
            responder_ref="bob",
            evidence_refs=[],
            explanation="no auth",
            authority_token="",
        )


def test_respond_after_expire_raises(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/3",
        challenger_ref="alice",
        reason="late",
        deadline=future_iso(300),
        authority_token=auth,
    )
    protocol.expire_challenge(ch.challenge_id, authority_token=auth)
    with pytest.raises(InvalidStateTransitionError):
        protocol.respond(
            challenge_id=ch.challenge_id,
            responder_ref="bob",
            evidence_refs=[],
            explanation="late",
            authority_token=auth,
        )


def test_respond_twice_raises(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/4",
        challenger_ref="alice",
        reason="test",
        deadline=future_iso(300),
        authority_token=auth,
    )
    protocol.respond(ch.challenge_id, "bob", ["ai://proof/p1"], "ok", authority_token=auth)
    with pytest.raises(InvalidStateTransitionError):
        protocol.respond(ch.challenge_id, "bob", ["ai://proof/p2"], "again", authority_token=auth)


# ---------------------------------------------------------------------------
# Accept / Reject
# ---------------------------------------------------------------------------

def test_accept_challenge(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/5",
        challenger_ref="alice",
        reason="invalid",
        deadline=future_iso(300),
        authority_token=auth,
    )
    protocol.respond(ch.challenge_id, "bob", ["ai://proof/p3"], "I did my best", authority_token=auth)
    accepted = protocol.accept_challenge(ch.challenge_id, authority_token=auth, reason="response insufficient")
    assert accepted.state == ChallengeState.ACCEPTED.value
    assert accepted.resolution_reason == "response insufficient"


def test_accept_before_response_raises(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/6",
        challenger_ref="alice",
        reason="test",
        deadline=future_iso(300),
        authority_token=auth,
    )
    with pytest.raises(InvalidStateTransitionError):
        protocol.accept_challenge(ch.challenge_id, authority_token=auth)


def test_reject_challenge(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/7",
        challenger_ref="alice",
        reason="test",
        deadline=future_iso(300),
        authority_token=auth,
    )
    protocol.respond(ch.challenge_id, "bob", ["ai://proof/p4"], "all good", authority_token=auth)
    rejected = protocol.reject_challenge(ch.challenge_id, authority_token=auth, reason="enough evidence")
    assert rejected.state == ChallengeState.REJECTED.value


def test_reject_missing_authority_raises(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/8",
        challenger_ref="charlie",
        reason="test",
        deadline=future_iso(300),
        authority_token=auth,
    )
    protocol.respond(ch.challenge_id, "dave", [], "explained", authority_token=auth)
    with pytest.raises(AuthorityRequiredError):
        protocol.reject_challenge(ch.challenge_id, authority_token="")


# ---------------------------------------------------------------------------
# Expiration and Cancel
# ---------------------------------------------------------------------------

def test_expire_pending_challenge(protocol, auth):
    deadline = future_iso(1)
    ch = protocol.create_challenge(
        claim_ref="ai://claim/9",
        challenger_ref="alice",
        reason="test",
        deadline=deadline,
        authority_token=auth,
    )
    time.sleep(0.15)  # ensure deadline passes
    expired = protocol.expire_challenge(ch.challenge_id, authority_token=auth)
    assert expired.state == ChallengeState.EXPIRED.value


def test_expire_non_pending_fails_if_not_overdue(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/10",
        challenger_ref="alice",
        reason="test",
        deadline=future_iso(3600),
        authority_token=auth,
    )
    protocol.respond(ch.challenge_id, "bob", [], "responded", authority_token=auth)
    with pytest.raises(InvalidStateTransitionError):
        protocol.expire_challenge(ch.challenge_id, authority_token=auth)


def test_cancel_challenge(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/11",
        challenger_ref="alice",
        reason="withdrawn",
        deadline=future_iso(3600),
        authority_token=auth,
    )
    cancelled = protocol.cancel_challenge(ch.challenge_id, authority_token=auth)
    assert cancelled.state == ChallengeState.CANCELLED.value


# ---------------------------------------------------------------------------
# Rollback / evidence graph integration
# ---------------------------------------------------------------------------

def test_accept_updates_evidence_graph_if_provided():
    mock_eg = MagicMock()
    mock_eg.ClaimStatus = MagicMock()
    mock_eg.ClaimStatus.DISPUTED = MagicMock(value="disputed")
    protocol = ChallengeResponseVerifierProtocol(db_path=":memory:", evidence_graph=mock_eg)
    ch = protocol.create_challenge(
        claim_ref="ai://claim/12",
        challenger_ref="alice",
        reason="invalid",
        deadline=future_iso(3600),
        authority_token="auth",
    )
    protocol.respond(ch.challenge_id, "bob", [], "resp", authority_token="auth")
    protocol.accept_challenge(ch.challenge_id, authority_token="auth", reason="invalid")
    mock_eg.set_claim_status.assert_called_once()
    call_kwargs = mock_eg.set_claim_status.call_args.kwargs
    assert call_kwargs["claim_node_id"] == "ai://claim/12"
    assert call_kwargs["new_status"] == mock_eg.ClaimStatus.DISPUTED
    assert call_kwargs["authority_ref"] == "alice"
    protocol.close()


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def test_challenge_to_dict_and_back(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/13",
        challenger_ref="alice",
        reason="serial",
        deadline=future_iso(3600),
        required_evidence_types=["proof", "attestation"],
        authority_token=auth,
        metadata={"priority": 1},
    )
    d = ChallengeResponseVerifierProtocol.challenge_to_dict(ch)
    restored = ChallengeResponseVerifierProtocol.challenge_from_dict(d)
    assert restored.claim_ref == ch.claim_ref
    assert restored.challenger_ref == ch.challenger_ref
    assert restored.state == ch.state
    assert restored.required_evidence_types == ch.required_evidence_types
    assert restored.metadata == ch.metadata
    assert restored.response is None


def test_response_serialization(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/14",
        challenger_ref="alice",
        reason="resp",
        deadline=future_iso(3600),
        authority_token=auth,
    )
    updated = protocol.respond(
        ch.challenge_id, "bob", ["ai://proof/x"], "explained", authority_token=auth,
    )
    d = ChallengeResponseVerifierProtocol.challenge_to_dict(updated)
    assert d["response"] is not None
    assert d["response"]["explanation"] == "explained"
    restored = ChallengeResponseVerifierProtocol.challenge_from_dict(d)
    assert restored.response is not None
    assert restored.response.explanation == "explained"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_get_nonexistent_challenge_returns_none(protocol):
    assert protocol.get_challenge("doesnotexist") is None


def test_require_nonexistent_raises(protocol):
    with pytest.raises(ChallengeNotFoundError):
        protocol.require_challenge("nonexistent")


def test_create_challenge_with_required_evidence_types(protocol, auth):
    ch = protocol.create_challenge(
        claim_ref="ai://claim/req",
        challenger_ref="alice",
        reason="need types",
        deadline=future_iso(3600),
        required_evidence_types=["hash", "attestation"],
        authority_token=auth,
    )
    assert ch.required_evidence_types == ["hash", "attestation"]


def test_expire_overdue_challenges(protocol, auth):
    deadline1 = future_iso(1)
    deadline2 = future_iso(3600)
    protocol.create_challenge(
        claim_ref="ai://claim/a", challenger_ref="x", reason="",
        deadline=deadline1, authority_token=auth)
    protocol.create_challenge(
        claim_ref="ai://claim/b", challenger_ref="x", reason="",
        deadline=deadline2, authority_token=auth)
    time.sleep(0.2)
    expired = protocol.expire_overdue_challenges(authority_token=auth)
    assert len(expired) == 1


def test_challenge_claim_ref_validation(protocol, auth):
    # Ensure that claim_ref is simply stored; we don't require ai:// format in this module
    ch = protocol.create_challenge(
        claim_ref="simple-string",
        challenger_ref="alice",
        reason="test",
        deadline=future_iso(300),
        authority_token=auth,
    )
    assert ch.claim_ref == "simple-string"
