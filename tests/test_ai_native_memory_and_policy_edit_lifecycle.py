"""Tests for memory_and_policy_edit_lifecycle module."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from agent_environment_lab.ai_native.memory_and_policy_edit_lifecycle import (
    AuthorityDeniedError,
    EditExecutor,
    EditLifecycleManager,
    EditProposal,
    EditState,
    EditTarget,
    InvalidStateTransitionError,
    ProposalNotFoundError,
)
from agent_environment_lab.ai_native.capability_wallet import WalletGrant


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _active_grant(grant_id: str, actions: tuple[str, ...] | None = None) -> WalletGrant:
    """Create an active grant with given allowed actions."""
    expires = (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
    return WalletGrant(
        grant_id=grant_id,
        intent_id="intent-1",
        subject="test-subject",
        adapter="test",
        allowed_actions=actions or ("*",),
        granted_capabilities=(),
        target_ids=None,
        caveats=(),
        token_id="tok",
        expires_at=expires,
        status="active",
        parent_grant_id=None,
        created_at="",
        metadata={},
    )


class FakeWallet:
    """Simplified in‑memory wallet for testing authority checks."""

    def __init__(self) -> None:
        self._grants: dict[str, WalletGrant] = {}

    def require(self, grant_id: str) -> WalletGrant:
        g = self._grants.get(grant_id)
        if g is None:
            raise KeyError(grant_id)
        return g

    def add(self, grant: WalletGrant) -> None:
        self._grants[grant.grant_id] = grant


class RecordingExecutor(EditExecutor):
    """Executor that records which proposals were applied or rolled back."""

    def __init__(self) -> None:
        self.applied: list[str] = []
        self.rolled_back: list[str] = []

    def apply(self, proposal: EditProposal) -> None:
        self.applied.append(proposal.proposal_id)

    def rollback(self, proposal: EditProposal) -> None:
        self.rolled_back.append(proposal.proposal_id)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestEditProposalSerialization:
    def test_round_trip(self) -> None:
        p = EditProposal(
            proposal_id="p1",
            target_type=EditTarget.MEMORY,
            target_id="mem-1",
            proposed_content={"key": "val", "nested": {"a": 1}},
            state=EditState.PROPOSED,
            proposer="alice",
            metadata={"intent_id": "i1"},
        )
        d = p.to_dict()
        p2 = EditProposal.from_dict(d)
        assert p2.proposal_id == p.proposal_id
        assert p2.target_type == EditTarget.MEMORY
        assert p2.target_id == "mem-1"
        assert p2.proposed_content == p.proposed_content
        assert p2.state == EditState.PROPOSED
        assert p2.proposer == "alice"
        assert p2.metadata == {"intent_id": "i1"}

    def test_to_json(self) -> None:
        p = EditProposal(
            proposal_id="p2",
            target_type=EditTarget.POLICY,
            target_id="pol-1",
            proposed_content={"effect": "allow"},
        )
        j = json.dumps(p.to_dict(), sort_keys=True, default=str)
        d = json.loads(j)
        p2 = EditProposal.from_dict(d)
        assert p2.proposal_id == p.proposal_id


class TestEditLifecycleManager:
    def setup_method(self) -> None:
        self.executor = RecordingExecutor()
        self.manager = EditLifecycleManager(executor=self.executor)

    # --- Success path ---

    def test_successful_lifecycle(self) -> None:
        p = self.manager.submit(
            EditTarget.MEMORY, "mem-1", {"k": "v"}, proposer="alice"
        )
        assert p.state == EditState.PROPOSED

        self.manager.review(p.proposal_id)
        assert p.state == EditState.IN_REVIEW

        self.manager.approve(p.proposal_id, reviewer="bob")
        assert p.state == EditState.APPROVED
        assert p.reviewer == "bob"

        self.manager.apply(p.proposal_id)
        assert p.state == EditState.APPLIED
        assert self.executor.applied == [p.proposal_id]

        self.manager.rollback(p.proposal_id)
        assert p.state == EditState.ROLLED_BACK
        assert self.executor.rolled_back == [p.proposal_id]

    def test_rejection_and_resubmit(self) -> None:
        p = self.manager.submit(EditTarget.POLICY, "pol-1", {"x": 1}, proposer="alice")
        self.manager.review(p.proposal_id)
        self.manager.reject(p.proposal_id, reviewer="bob", reason="not needed")
        assert p.state == EditState.REJECTED

        self.manager.resubmit(p.proposal_id)
        assert p.state == EditState.PROPOSED

    # --- Failure / invalid transitions ---

    def test_cannot_approve_if_not_in_review(self) -> None:
        p = self.manager.submit(EditTarget.MEMORY, "m", {}, proposer="alice")
        # state is PROPOSED, cannot approve
        with pytest.raises(InvalidStateTransitionError):
            self.manager.approve(p.proposal_id)

    def test_cannot_apply_until_approved(self) -> None:
        p = self.manager.submit(EditTarget.PREFERENCE, "p", {}, proposer="alice")
        self.manager.review(p.proposal_id)
        with pytest.raises(InvalidStateTransitionError):
            self.manager.apply(p.proposal_id)  # IN_REVIEW → APPLIED not allowed

    def test_cannot_rollback_no_apply(self) -> None:
        p = self.manager.submit(EditTarget.MEMORY, "m", {}, proposer="alice")
        self.manager.review(p.proposal_id)
        self.manager.approve(p.proposal_id)
        with pytest.raises(InvalidStateTransitionError):
            self.manager.rollback(p.proposal_id)  # APPROVED → ROLLED_BACK not allowed

    def test_cannot_rollback_twice(self) -> None:
        p = self.manager.submit(EditTarget.MEMORY, "m", {}, proposer="alice")
        self.manager.review(p.proposal_id)
        self.manager.approve(p.proposal_id)
        self.manager.apply(p.proposal_id)
        self.manager.rollback(p.proposal_id)
        with pytest.raises(InvalidStateTransitionError):
            self.manager.rollback(p.proposal_id)  # already ROLLED_BACK

    def test_cannot_resubmit_if_not_rejected(self) -> None:
        p = self.manager.submit(EditTarget.MEMORY, "m", {}, proposer="alice")
        with pytest.raises(InvalidStateTransitionError):
            self.manager.resubmit(p.proposal_id)

    def test_get_nonexistent_raises(self) -> None:
        with pytest.raises(ProposalNotFoundError):
            self.manager.get("nonexistent")

    # --- Authority checks ---

    def test_authority_denied_missing_grant(self) -> None:
        wallet = FakeWallet()
        mgr = EditLifecycleManager(wallet=wallet, executor=self.executor)
        p = mgr.submit(EditTarget.MEMORY, "m", {}, proposer="alice")
        with pytest.raises(AuthorityDeniedError, match="not found"):
            mgr.review(p.proposal_id, grant_id="missing-grant")

    def test_authority_denied_wrong_action(self) -> None:
        wallet = FakeWallet()
        wallet.add(_active_grant("g1", ("edit:review",)))
        mgr = EditLifecycleManager(wallet=wallet, executor=self.executor)
        p = mgr.submit(EditTarget.MEMORY, "m", {}, proposer="alice")
        mgr.review(p.proposal_id, grant_id="g1")  # ok
        with pytest.raises(AuthorityDeniedError, match="Action not in allowed"):
            mgr.approve(p.proposal_id, reviewer="bob", grant_id="g1")

    def test_authority_denied_inactive_grant(self) -> None:
        wallet = FakeWallet()
        # create an inactive grant
        g = _active_grant("g2", ("*",))
        # cheat status
        g = WalletGrant(
            grant_id=g.grant_id,
            intent_id=g.intent_id,
            subject=g.subject,
            adapter=g.adapter,
            allowed_actions=g.allowed_actions,
            granted_capabilities=g.granted_capabilities,
            target_ids=g.target_ids,
            caveats=g.caveats,
            token_id=g.token_id,
            expires_at=g.expires_at,
            status="revoked",
            parent_grant_id=g.parent_grant_id,
            created_at=g.created_at,
            metadata=g.metadata,
        )
        wallet.add(g)
        mgr = EditLifecycleManager(wallet=wallet, executor=self.executor)
        p = mgr.submit(EditTarget.MEMORY, "m", {}, proposer="alice")
        with pytest.raises(AuthorityDeniedError, match="status is 'revoked'"):
            mgr.review(p.proposal_id, grant_id="g2")

    def test_authority_denied_expired_grant(self) -> None:
        wallet = FakeWallet()
        # expired grant
        g = _active_grant("g3", ("*",))
        g = WalletGrant(
            grant_id=g.grant_id,
            intent_id=g.intent_id,
            subject=g.subject,
            adapter=g.adapter,
            allowed_actions=g.allowed_actions,
            granted_capabilities=g.granted_capabilities,
            target_ids=g.target_ids,
            caveats=g.caveats,
            token_id=g.token_id,
            expires_at=(datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
            status="active",
            parent_grant_id=g.parent_grant_id,
            created_at=g.created_at,
            metadata=g.metadata,
        )
        wallet.add(g)
        mgr = EditLifecycleManager(wallet=wallet, executor=self.executor)
        p = mgr.submit(EditTarget.MEMORY, "m", {}, proposer="alice")
        with pytest.raises(AuthorityDeniedError, match="Grant expired"):
            mgr.review(p.proposal_id, grant_id="g3")

    def test_no_authority_required_if_no_grant(self) -> None:
        """Without a grant_id, authority checks are skipped even if wallet exists."""
        wallet = FakeWallet()
        mgr = EditLifecycleManager(wallet=wallet, executor=self.executor)
        p = mgr.submit(EditTarget.MEMORY, "m", {}, proposer="alice")
        # should succeed without raising AuthorityDeniedError
        mgr.review(p.proposal_id)  # no grant_id
        assert p.state == EditState.IN_REVIEW

    # --- Listing and filtering ---

    def test_list_filtering(self) -> None:
        p1 = self.manager.submit(EditTarget.MEMORY, "a", {}, proposer="x")
        p2 = self.manager.submit(EditTarget.POLICY, "b", {}, proposer="y")
        self.manager.review(p1.proposal_id)

        all_proposals = self.manager.list()
        assert len(all_proposals) == 2

        mem = self.manager.list(target_type=EditTarget.MEMORY)
        assert len(mem) == 1
        assert mem[0].proposal_id == p1.proposal_id

        reviewed = self.manager.list(state=EditState.IN_REVIEW)
        assert len(reviewed) == 1
        assert reviewed[0].proposal_id == p1.proposal_id

        pol = self.manager.list(target_type=EditTarget.POLICY, state=EditState.PROPOSED)
        assert len(pol) == 1
        assert pol[0].proposal_id == p2.proposal_id

    # --- Edge case: executor can be None ---

    def test_apply_without_executor(self) -> None:
        mgr = EditLifecycleManager(executor=None)
        p = mgr.submit(EditTarget.MEMORY, "m", {}, proposer="a")
        mgr.review(p.proposal_id)
        mgr.approve(p.proposal_id)
        mgr.apply(p.proposal_id)  # no executor, should not raise
        assert p.state == EditState.APPLIED
        mgr.rollback(p.proposal_id)
        assert p.state == EditState.ROLLED_BACK
