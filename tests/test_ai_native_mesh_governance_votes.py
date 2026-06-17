"""Tests for mesh_governance_votes module."""

import unittest
from typing import Any, Dict

from agent_environment_lab.ai_native.mesh_governance_votes import (
    GovernanceProposalType,
    GovernanceProposalState,
    GovernanceProposal,
    GovernanceVote,
    GovernanceVoteService,
    DuplicateVoteError,
    UnauthorizedVoterError,
    InvalidTransitionError,
    InvalidVoteError,
    UnknownProposalError,
    default_mesh_governance_voters,
)


# ---------------------------------------------------------------------------
# Helper: simple mock signature verifier
# ---------------------------------------------------------------------------

def always_pass_signature(principal_id: str, payload: dict, sig: str) -> bool:
    return True


def always_fail_signature(principal_id: str, payload: dict, sig: str) -> bool:
    return False


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGovernanceVoteCreation(unittest.TestCase):
    def setUp(self):
        self.voters = frozenset(["alice", "bob", "carol"])
        self.service = GovernanceVoteService(verify_signature=always_pass_signature)

    def test_create_proposal_success(self):
        proposal = self.service.create_proposal(
            proposal_type=GovernanceProposalType.POLICY_CHANGE,
            title="Update retention policy",
            description="Reduce log retention to 30 days",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=2,
        )
        self.assertEqual(proposal.proposal_type, GovernanceProposalType.POLICY_CHANGE)
        self.assertEqual(proposal.state, GovernanceProposalState.ACTIVE)
        self.assertEqual(proposal.author_id, "alice")
        self.assertEqual(len(proposal.allowed_voters), 3)

    def test_create_proposal_invalid_approvals(self):
        with self.assertRaises(Exception):  # GovernanceVoteError
            self.service.create_proposal(
                proposal_type=GovernanceProposalType.PEER_ADMISSION,
                title="Admit new peer",
                description="Add peer dave",
                author_id="alice",
                allowed_voters=self.voters,
                required_approvals=5,  # more than voters
            )

    def test_create_proposal_empty_voters(self):
        with self.assertRaises(Exception):
            self.service.create_proposal(
                proposal_type=GovernanceProposalType.PROTOCOL_UPGRADE,
                title="Upgrade to v2",
                description="Protocol upgrade",
                author_id="alice",
                allowed_voters=frozenset(),
                required_approvals=1,
            )


class TestGovernanceVoting(unittest.TestCase):
    def setUp(self):
        self.voters = frozenset(["alice", "bob", "carol"])
        self.service = GovernanceVoteService(verify_signature=always_pass_signature)
        self.proposal = self.service.create_proposal(
            proposal_type=GovernanceProposalType.EMERGENCY_ACTION,
            title="Emergency shutdown",
            description="Shutdown all peers",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=2,
        )

    def test_cast_approve_vote(self):
        updated = self.service.cast_vote(
            proposal_id=self.proposal.proposal_id,
            voter_id="alice",
            approve=True,
            signature_hex="mock_sig",
        )
        self.assertEqual(len(updated.votes), 1)
        self.assertTrue(updated.votes["alice"].approve)

    def test_cast_against_vote(self):
        updated = self.service.cast_vote(
            proposal_id=self.proposal.proposal_id,
            voter_id="alice",
            approve=False,
            signature_hex="mock_sig",
        )
        self.assertFalse(updated.votes["alice"].approve)

    def test_quorum_met_approves(self):
        # First vote
        self.service.cast_vote(
            proposal_id=self.proposal.proposal_id,
            voter_id="alice",
            approve=True,
            signature_hex="mock_sig",
        )
        # Second vote reaches threshold
        updated = self.service.cast_vote(
            proposal_id=self.proposal.proposal_id,
            voter_id="bob",
            approve=True,
            signature_hex="mock_sig",
        )
        self.assertEqual(updated.state, GovernanceProposalState.APPROVED)
        self.assertIsNotNone(updated.resolved_at)

    def test_quorum_not_met_stays_active(self):
        self.service.cast_vote(
            proposal_id=self.proposal.proposal_id,
            voter_id="alice",
            approve=True,
            signature_hex="mock_sig",
        )
        # Only one approval, threshold is 2
        proposal = self.service.get_proposal(self.proposal.proposal_id)
        self.assertEqual(proposal.state, GovernanceProposalState.ACTIVE)

    def test_duplicate_vote_raises(self):
        self.service.cast_vote(
            proposal_id=self.proposal.proposal_id,
            voter_id="alice",
            approve=True,
            signature_hex="mock_sig",
        )
        with self.assertRaises(DuplicateVoteError):
            self.service.cast_vote(
                proposal_id=self.proposal.proposal_id,
                voter_id="alice",
                approve=False,
                signature_hex="mock_sig",
            )

    def test_unauthorized_voter_raises(self):
        with self.assertRaises(UnauthorizedVoterError):
            self.service.cast_vote(
                proposal_id=self.proposal.proposal_id,
                voter_id="eve",  # not in allowed set
                approve=True,
                signature_hex="mock_sig",
            )

    def test_invalid_signature_raises(self):
        strict_service = GovernanceVoteService(verify_signature=always_fail_signature)
        proposal = strict_service.create_proposal(
            proposal_type=GovernanceProposalType.PEER_ADMISSION,
            title="Add peer dave",
            description="",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=1,
        )
        with self.assertRaises(InvalidVoteError):
            strict_service.cast_vote(
                proposal_id=proposal.proposal_id,
                voter_id="alice",
                approve=True,
                signature_hex="invalid",
            )

    def test_vote_on_non_active_proposal_raises(self):
        # Expire proposal first
        self.service.expire(self.proposal.proposal_id)
        with self.assertRaises(InvalidTransitionError):
            self.service.cast_vote(
                proposal_id=self.proposal.proposal_id,
                voter_id="alice",
                approve=True,
                signature_hex="mock_sig",
            )


class TestGovernanceLifecycle(unittest.TestCase):
    def setUp(self):
        self.voters = frozenset(["alice", "bob", "carol"])
        self.service = GovernanceVoteService(verify_signature=always_pass_signature)

    def test_expire_proposal(self):
        proposal = self.service.create_proposal(
            proposal_type=GovernanceProposalType.POLICY_CHANGE,
            title="Change policy",
            description="",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=2,
        )
        expired = self.service.expire(proposal.proposal_id)
        self.assertEqual(expired.state, GovernanceProposalState.EXPIRED)

    def test_reject_proposal(self):
        proposal = self.service.create_proposal(
            proposal_type=GovernanceProposalType.POLICY_CHANGE,
            title="Change policy",
            description="",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=2,
        )
        rejected = self.service.reject(proposal.proposal_id)
        self.assertEqual(rejected.state, GovernanceProposalState.REJECTED)

    def test_cannot_expire_resolved_proposal(self):
        proposal = self.service.create_proposal(
            proposal_type=GovernanceProposalType.PEER_ADMISSION,
            title="Add peer",
            description="",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=2,
        )
        # Approve via quorum
        self.service.cast_vote(proposal.proposal_id, "alice", True, "sig")
        self.service.cast_vote(proposal.proposal_id, "bob", True, "sig")
        with self.assertRaises(InvalidTransitionError):
            self.service.expire(proposal.proposal_id)

    def test_cannot_reject_expired_proposal(self):
        proposal = self.service.create_proposal(
            proposal_type=GovernanceProposalType.PEER_ADMISSION,
            title="Add peer",
            description="",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=2,
        )
        self.service.expire(proposal.proposal_id)
        with self.assertRaises(InvalidTransitionError):
            self.service.reject(proposal.proposal_id)


class TestGovernanceSerialization(unittest.TestCase):
    def setUp(self):
        self.voters = frozenset(["alice", "bob"])
        self.service = GovernanceVoteService(verify_signature=always_pass_signature)

    def test_proposal_to_from_dict(self):
        proposal = self.service.create_proposal(
            proposal_type=GovernanceProposalType.PROTOCOL_UPGRADE,
            title="Upgrade protocol",
            description="v1 -> v2",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=1,
        )
        d = proposal.to_dict()
        restored = GovernanceProposal.from_dict(d)
        self.assertEqual(restored.proposal_id, proposal.proposal_id)
        self.assertEqual(restored.state, proposal.state)
        self.assertEqual(restored.allowed_voters, proposal.allowed_voters)

    def test_vote_to_from_dict(self):
        vote = GovernanceVote(
            proposal_id="p1",
            voter_id="alice",
            approve=True,
            signature="abc123",
            timestamp="2025-01-01T00:00:00Z",
        )
        d = vote.to_dict()
        restored = GovernanceVote.from_dict(d)
        self.assertEqual(restored.voter_id, vote.voter_id)
        self.assertEqual(restored.approve, vote.approve)

    def test_export_import(self):
        self.service.create_proposal(
            proposal_type=GovernanceProposalType.POLICY_CHANGE,
            title="Policy A",
            description="details",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=1,
        )
        exported = self.service.export_all()
        self.assertEqual(len(exported), 1)
        # Import into a new service
        new_service = GovernanceVoteService(verify_signature=always_pass_signature)
        new_service.import_proposal(exported[0])
        imported = new_service.get_proposal(exported[0]["proposal_id"])
        self.assertIsNotNone(imported)
        self.assertEqual(imported.proposal_type, GovernanceProposalType.POLICY_CHANGE)


class TestGovernanceAuditLog(unittest.TestCase):
    def setUp(self):
        self.voters = frozenset(["alice", "bob"])
        self.service = GovernanceVoteService(verify_signature=always_pass_signature)

    def test_audit_log_entries(self):
        proposal = self.service.create_proposal(
            proposal_type=GovernanceProposalType.EMERGENCY_ACTION,
            title="Stop everything",
            description="",
            author_id="alice",
            allowed_voters=self.voters,
            required_approvals=2,
        )
        log = self.service.get_audit_log()
        self.assertGreaterEqual(len(log), 1)
        self.assertEqual(log[0]["action"], "create_proposal")

        self.service.cast_vote(proposal.proposal_id, "alice", True, "sig")
        log = self.service.get_audit_log()
        self.assertEqual(len(log), 2)
        self.assertEqual(log[1]["action"], "cast_vote")

        self.service.cast_vote(proposal.proposal_id, "bob", True, "sig")
        log = self.service.get_audit_log()
        self.assertEqual(len(log), 4)  # cast_vote + proposal_approved


class TestGovernanceDefaultHelpers(unittest.TestCase):
    def test_default_mesh_governance_voters(self):
        peers = ["node-1", "node-2"]
        voters = default_mesh_governance_voters(peers)
        self.assertEqual(voters, frozenset(peers))


if __name__ == "__main__":
    unittest.main()
