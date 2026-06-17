"""
Tests for quorum_revocation module.

Covers:
- single_issuer policy (success and denial)
- quorum policy (vote collection, threshold, denial, duplicate)
- domain_owner policy (success and failure)
- emergency_stop policy
- state transitions, serialization, edge cases
"""

import json
import pytest

from agent_environment_lab.ai_native.quorum_revocation import (
    RevocationPolicy,
    RevocationRequest,
    RevocationVote,
    RevocationRequestState,
    RevocationPolicyType,
    RevocationService,
    InvalidPolicyError,
    UnauthorizedRevocationError,
    InvalidTransitionError,
    DuplicateVoteError,
    InvalidProofError,
    QuorumNotMetError,
    UnknownRevocationRequestError,
    RequestExpiredError,
)


# ---------------------------------------------------------------------------
# Helpers for signature verification (mock)
# ---------------------------------------------------------------------------

def _mock_verify(principal_id: str, payload: dict, signature: str) -> bool:
    """Simple mock: signature must equal 'valid_sig_for_' + principal_id."""
    return signature == f"valid_sig_{principal_id}"


def _domain_owner_check(principal_id: str, domain: str) -> bool:
    return principal_id == f"owner-of-{domain}"


def _emergency_check(principal_id: str) -> bool:
    return principal_id == "emergency-master"


@pytest.fixture
def service():
    return RevocationService(
        verify_signature=_mock_verify,
        is_domain_owner=_domain_owner_check,
        is_emergency_authority=_emergency_check,
    )


# ---------------------------------------------------------------------------
# Test single_issuer policy
# ---------------------------------------------------------------------------

class TestSingleIssuer:
    def test_issuer_can_rescind(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.SINGLE_ISSUER,
            issuer_id="alice",
        )
        req = service.create_request("grant-1", policy, initiator_id="alice")
        assert req.state == RevocationRequestState.PENDING

        result = service.rescind(
            req.request_id,
            principal_id="alice",
            signature_hex="valid_sig_alice",
        )
        assert result.state == RevocationRequestState.APPROVED

    def test_non_issuer_denied(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.SINGLE_ISSUER,
            issuer_id="alice",
        )
        req = service.create_request("grant-2", policy, initiator_id="bob")
        with pytest.raises(UnauthorizedRevocationError):
            service.rescind(
                req.request_id,
                principal_id="bob",
                signature_hex="valid_sig_bob",
            )

    def test_invalid_signature_denied(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.SINGLE_ISSUER,
            issuer_id="alice",
        )
        req = service.create_request("grant-3", policy, initiator_id="alice")
        with pytest.raises(InvalidProofError):
            service.rescind(
                req.request_id,
                principal_id="alice",
                signature_hex="bad_sig",
            )

    def test_cannot_rescind_twice(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.SINGLE_ISSUER,
            issuer_id="alice",
        )
        req = service.create_request("grant-4", policy, initiator_id="alice")
        service.rescind(req.request_id, "alice", "valid_sig_alice")
        with pytest.raises(InvalidTransitionError):
            service.rescind(req.request_id, "alice", "valid_sig_alice")


# ---------------------------------------------------------------------------
# Test quorum policy
# ---------------------------------------------------------------------------

class TestQuorum:
    def test_quorum_success(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a", "b", "c"}),
            quorum_threshold=2,
        )
        req = service.create_request("grant-5", policy, initiator_id="a")
        assert req.state == RevocationRequestState.COLLECTING

        # vote by a
        req = service.cast_vote(req.request_id, "a", True, "valid_sig_a")
        assert req.state == RevocationRequestState.COLLECTING
        assert len(req.votes) == 1

        # vote by b -> triggers quorum
        req = service.cast_vote(req.request_id, "b", True, "valid_sig_b")
        assert req.state == RevocationRequestState.APPROVED
        assert len(req.votes) == 2

    def test_quorum_not_met_stays_collecting(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a", "b", "c"}),
            quorum_threshold=3,
        )
        req = service.create_request("grant-6", policy, initiator_id="a")
        service.cast_vote(req.request_id, "a", True, "valid_sig_a")
        service.cast_vote(req.request_id, "b", True, "valid_sig_b")
        req = service.get_request(req.request_id)
        assert req.state == RevocationRequestState.COLLECTING

    def test_unauthorized_voter_denied(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a", "b"}),
            quorum_threshold=1,
        )
        req = service.create_request("grant-7", policy, initiator_id="a")
        with pytest.raises(UnauthorizedRevocationError):
            service.cast_vote(req.request_id, "z", True, "valid_sig_z")

    def test_duplicate_vote_denied(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a", "b"}),
            quorum_threshold=2,
        )
        req = service.create_request("grant-8", policy, initiator_id="a")
        service.cast_vote(req.request_id, "a", True, "valid_sig_a")
        with pytest.raises(DuplicateVoteError):
            service.cast_vote(req.request_id, "a", True, "valid_sig_a")

    def test_invalid_vote_signature_denied(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a"}),
            quorum_threshold=1,
        )
        req = service.create_request("grant-9", policy, initiator_id="a")
        with pytest.raises(InvalidProofError):
            service.cast_vote(req.request_id, "a", True, "bad")

    def test_reject_after_collecting(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a", "b"}),
            quorum_threshold=2,
        )
        req = service.create_request("grant-10", policy, initiator_id="a")
        req = service.reject(req.request_id)
        assert req.state == RevocationRequestState.REJECTED
        # cannot vote after rejection
        with pytest.raises(InvalidTransitionError):
            service.cast_vote(req.request_id, "a", True, "valid_sig_a")

    def test_expire_then_cannot_vote(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a"}),
            quorum_threshold=1,
        )
        req = service.create_request("grant-11", policy, initiator_id="a")
        req = service.expire(req.request_id)
        assert req.state == RevocationRequestState.EXPIRED
        with pytest.raises(InvalidTransitionError):
            service.cast_vote(req.request_id, "a", True, "valid_sig_a")


# ---------------------------------------------------------------------------
# Test domain_owner policy
# ---------------------------------------------------------------------------

class TestDomainOwner:
    def test_domain_owner_can_rescind(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.DOMAIN_OWNER,
            domain="org-x",
        )
        req = service.create_request("grant-12", policy, initiator_id="any")
        result = service.rescind(
            req.request_id,
            principal_id="owner-of-org-x",
            signature_hex="valid_sig_owner-of-org-x",
        )
        assert result.state == RevocationRequestState.APPROVED

    def test_non_owner_denied(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.DOMAIN_OWNER,
            domain="org-x",
        )
        req = service.create_request("grant-13", policy, initiator_id="any")
        with pytest.raises(UnauthorizedRevocationError):
            service.rescind(
                req.request_id,
                principal_id="random",
                signature_hex="valid_sig_random",
            )

    def test_invalid_signature_domain(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.DOMAIN_OWNER,
            domain="org-x",
        )
        req = service.create_request("grant-14", policy, initiator_id="any")
        with pytest.raises(InvalidProofError):
            service.rescind(
                req.request_id,
                principal_id="owner-of-org-x",
                signature_hex="bad",
            )


# ---------------------------------------------------------------------------
# Test emergency_stop policy
# ---------------------------------------------------------------------------

class TestEmergencyStop:
    def test_emergency_authority_can_rescind(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.EMERGENCY_STOP,
            emergency_authority="emergency-master",
        )
        req = service.create_request("grant-15", policy, initiator_id="any")
        result = service.rescind(
            req.request_id,
            principal_id="emergency-master",
            signature_hex="valid_sig_emergency-master",
        )
        assert result.state == RevocationRequestState.APPROVED

    def test_non_emergency_denied(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.EMERGENCY_STOP,
            emergency_authority="emergency-master",
        )
        req = service.create_request("grant-16", policy, initiator_id="any")
        with pytest.raises(UnauthorizedRevocationError):
            service.rescind(
                req.request_id,
                principal_id="alice",
                signature_hex="valid_sig_alice",
            )


# ---------------------------------------------------------------------------
# Test serialization roundtrips
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_policy_roundtrip(self):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a", "b"}),
            quorum_threshold=2,
        )
        data = policy.to_dict()
        restored = RevocationPolicy.from_dict(data)
        assert restored.policy_type == policy.policy_type
        assert restored.authorized_principals == policy.authorized_principals
        assert restored.quorum_threshold == policy.quorum_threshold

    def test_request_roundtrip(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"x", "y"}),
            quorum_threshold=2,
        )
        req = service.create_request("target-1", policy, initiator_id="x")
        service.cast_vote(req.request_id, "x", True, "valid_sig_x")
        req = service.get_request(req.request_id)
        data = req.to_dict()
        restored = RevocationRequest.from_dict(data)
        assert restored.request_id == req.request_id
        assert restored.target_id == req.target_id
        assert restored.state == req.state
        assert len(restored.votes) == 1


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_unknown_request_raises(self, service):
        with pytest.raises(UnknownRevocationRequestError):
            service.require_request("nonexistent")

    def test_invalid_policy_creation(self):
        # quorum without principals
        with pytest.raises(InvalidPolicyError):
            RevocationPolicy(
                policy_type=RevocationPolicyType.QUORUM,
                authorized_principals=frozenset(),
                quorum_threshold=0,
            )
        # single_issuer without issuer
        with pytest.raises(InvalidPolicyError):
            RevocationPolicy(policy_type=RevocationPolicyType.SINGLE_ISSUER)

    def test_list_requests_by_state(self, service):
        policy1 = RevocationPolicy(
            policy_type=RevocationPolicyType.SINGLE_ISSUER,
            issuer_id="alice",
        )
        policy2 = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a", "b"}),
            quorum_threshold=1,
        )
        r1 = service.create_request("g1", policy1, "alice")
        r2 = service.create_request("g2", policy2, "a")
        # approve first
        service.rescind(r1.request_id, "alice", "valid_sig_alice")
        # second still collecting
        approved = service.list_requests(state=RevocationRequestState.APPROVED)
        collecting = service.list_requests(state=RevocationRequestState.COLLECTING)
        assert len(approved) == 1
        assert len(collecting) == 1

    def test_vote_against_does_not_trigger_approval(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a", "b"}),
            quorum_threshold=1,
        )
        req = service.create_request("grant-17", policy, initiator_id="a")
        # a votes against
        req = service.cast_vote(req.request_id, "a", False, "valid_sig_a")
        assert req.state == RevocationRequestState.COLLECTING  # not approved
        # b approves, but still no quorum because only one approve
        req = service.cast_vote(req.request_id, "b", True, "valid_sig_b")
        assert req.state == RevocationRequestState.APPROVED  # now 1 approve >= threshold

    def test_rescind_not_allowed_for_quorum(self, service):
        policy = RevocationPolicy(
            policy_type=RevocationPolicyType.QUORUM,
            authorized_principals=frozenset({"a"}),
            quorum_threshold=1,
        )
        req = service.create_request("grant-18", policy, initiator_id="a")
        with pytest.raises(InvalidPolicyError):
            service.rescind(req.request_id, "a", "valid_sig_a")
