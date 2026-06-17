"""Tests for governance simulation replay module."""

import json
import pytest

from agent_environment_lab.ai_native.governance_simulation_replay import (
    AppealFiled,
    AuthorizationError,
    EmergencyAction,
    GovernanceEvent,
    GovernanceReplayEngine,
    GovernanceState,
    IllegalStateError,
    InvalidEventError,
    ProposalCreated,
    ProposalStatusChange,
    RollbackInitiated,
    VoteCast,
    governance_events_from_json,
    governance_events_to_json,
    governance_state_from_json,
    governance_state_to_json,
)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _make_engine(always_allow: bool = True) -> GovernanceReplayEngine:
    class _MockPolicyChecker:
        def authorize(self, actor, action, target, metadata):
            return True
    return GovernanceReplayEngine(policy_checker=_MockPolicyChecker() if always_allow else None)


# --------------------------------------------------------------------------
# Success scenarios
# --------------------------------------------------------------------------

def test_basic_proposal_lifecycle():
    """Full success: propose, vote, accept, execute, rollback."""
    engine = _make_engine()
    events = [
        ProposalCreated(
            proposal_id="p1",
            title="Test Proposal",
            proposed_by="alice",
        ),
        VoteCast(proposal_id="p1", vote="for", voter="bob", weight=1),
        VoteCast(proposal_id="p1", vote="for", voter="carol", weight=2),
        ProposalStatusChange(proposal_id="p1", new_status="accepted", actor="admin"),
        ProposalStatusChange(proposal_id="p1", new_status="executed", actor="admin"),
        RollbackInitiated(target_proposal_id="p1", rollback_reason="bug", initiated_by="admin"),
    ]
    state = engine.replay(events)
    assert state.proposals["p1"]["status"] == "rolled_back"
    assert len(state.rollbacks) == 1
    assert len(state.votes["p1"]) == 2


def test_emergency_action():
    """Emergency action is recorded correctly."""
    engine = _make_engine()
    events = [
        EmergencyAction(reason="Critical bug", parameters={"apply": "patch1"}, actor="admin"),
    ]
    state = engine.replay(events)
    assert len(state.emergency_actions) == 1
    assert state.emergency_actions[0]["reason"] == "Critical bug"


def test_appeal_filed_after_rejection():
    """Appeal can only be filed against a rejected proposal."""
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", title="Prop", proposed_by="alice"),
        VoteCast(proposal_id="p1", vote="against", voter="bob"),
        ProposalStatusChange(proposal_id="p1", new_status="rejected", actor="admin"),
        AppealFiled(target_proposal_id="p1", appeal_reason="unfair", filed_by="alice"),
    ]
    state = engine.replay(events)
    assert state.proposals["p1"]["status"] == "appealed"
    assert len(state.appeals) == 1


def test_deterministic_replay():
    """Replaying the same events twice yields identical state."""
    events = [
        ProposalCreated(proposal_id="p1", title="A", proposed_by="x"),
        VoteCast(proposal_id="p1", vote="for", voter="y"),
        ProposalStatusChange(proposal_id="p1", new_status="accepted", actor="admin"),
    ]
    engine1 = _make_engine()
    state1 = engine1.replay(events)
    engine2 = _make_engine()
    state2 = engine2.replay(events)
    assert state1.to_dict() == state2.to_dict()


# --------------------------------------------------------------------------
# Serialization
# --------------------------------------------------------------------------

def test_events_json_roundtrip():
    """Events survive JSON round-trip."""
    original = [
        ProposalCreated(proposal_id="p1", title="T", proposed_by="alice"),
        VoteCast(proposal_id="p1", vote="for", voter="bob"),
        EmergencyAction(reason="urgent", actor="admin"),
    ]
    js = governance_events_to_json(original)
    restored = governance_events_from_json(js)
    # Compare by type and key fields; timestamps may differ in original (assigned on creation) but should be preserved.
    original_dicts = [e.to_dict() for e in original]
    restored_dicts = [e.to_dict() for e in restored]
    assert len(original_dicts) == len(restored_dicts)
    for o, r in zip(original_dicts, restored_dicts):
        # Event IDs may differ if not set explicitly, but we compare others.
        assert o["event_type"] == r["event_type"]
        assert o["actor"] == r["actor"]
        # For proposal: check proposal_id, title, proposed_by
    # More thorough: just check the restored list can be replayed and yields same state as original.
    engine1 = _make_engine()
    state_orig = engine1.replay(original)
    engine2 = _make_engine()
    state_restored = engine2.replay(restored)
    assert state_orig.to_dict() == state_restored.to_dict()


def test_state_json_roundtrip():
    """GovernanceState survives JSON round-trip."""
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", title="T", proposed_by="a"),
        VoteCast(proposal_id="p1", vote="for", voter="b"),
    ]
    state = engine.replay(events)
    js = governance_state_to_json(state)
    restored = governance_state_from_json(js)
    assert restored.to_dict() == state.to_dict()


def test_proposal_status_transitions_valid():
    """Verify valid transitions."""
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="x"),
        VoteCast(proposal_id="p1", vote="for", voter="y"),
        ProposalStatusChange(proposal_id="p1", new_status="accepted", actor="admin"),
    ]
    state = engine.replay(events)
    assert state.proposals["p1"]["status"] == "accepted"


# --------------------------------------------------------------------------
# Denial / failure scenarios
# --------------------------------------------------------------------------

def test_vote_on_missing_proposal():
    """VoteCast on non-existent proposal raises InvalidEventError."""
    engine = _make_engine()
    with pytest.raises(InvalidEventError):
        engine.replay([VoteCast(proposal_id="no-such", vote="for", voter="x")])


def test_invalid_status_transition():
    """ProposalStatusChange with illegal transition raises IllegalStateError."""
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="x"),
        VoteCast(proposal_id="p1", vote="for", voter="y"),
        # Try to go directly from 'voting' to 'rolled_back' without accepted/executed
        ProposalStatusChange(proposal_id="p1", new_status="rolled_back", actor="admin"),
    ]
    with pytest.raises(IllegalStateError):
        engine.replay(events)


def test_appeal_on_non_rejected():
    """Appeal filed on non-rejected proposal raises IllegalStateError."""
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="x"),
        VoteCast(proposal_id="p1", vote="for", voter="y"),
        ProposalStatusChange(proposal_id="p1", new_status="accepted", actor="admin"),
        AppealFiled(target_proposal_id="p1", appeal_reason="unfair", filed_by="x"),
    ]
    with pytest.raises(IllegalStateError):
        engine.replay(events)


def test_duplicate_proposal():
    """Creating a proposal with an existing ID raises InvalidEventError."""
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="x"),
        ProposalCreated(proposal_id="p1", proposed_by="y"),
    ]
    with pytest.raises(InvalidEventError):
        engine.replay(events)


def test_rollback_on_non_accepted_executed():
    """Rollback against a proposal in an unrollbackable state raises IllegalStateError."""
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="x"),
        RollbackInitiated(target_proposal_id="p1", rollback_reason="test", initiated_by="admin"),
    ]
    with pytest.raises(IllegalStateError):
        engine.replay(events)


# --------------------------------------------------------------------------
# Authorization checks
# --------------------------------------------------------------------------

def test_authorization_denial_blocks_proposal():
    """Policy checker that denies proposal creation raises AuthorizationError."""
    class DenyPolicyChecker:
        def authorize(self, actor, action, target, metadata):
            if action == "propose":
                return False
            return True
    engine = GovernanceReplayEngine(policy_checker=DenyPolicyChecker())
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="alice"),
    ]
    with pytest.raises(AuthorizationError):
        engine.replay(events)


def test_authorization_denial_blocks_vote():
    """Policy checker that denies voting raises AuthorizationError."""
    class DenyVotePolicyChecker:
        def authorize(self, actor, action, target, metadata):
            if action == "vote":
                return False
            return True
    engine = GovernanceReplayEngine(policy_checker=DenyVotePolicyChecker())
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="admin"),
        VoteCast(proposal_id="p1", vote="for", voter="alice"),
    ]
    with pytest.raises(AuthorizationError):
        engine.replay(events)


def test_authorization_denial_blocks_emergency():
    """Policy checker that denies emergency raises AuthorizationError."""
    class DenyEmergencyPolicyChecker:
        def authorize(self, actor, action, target, metadata):
            if action == "emergency":
                return False
            return True
    engine = GovernanceReplayEngine(policy_checker=DenyEmergencyPolicyChecker())
    events = [
        EmergencyAction(reason="urgent", actor="admin"),
    ]
    with pytest.raises(AuthorizationError):
        engine.replay(events)


# --------------------------------------------------------------------------
# Edge cases
# --------------------------------------------------------------------------

def test_empty_event_list():
    """Replaying an empty list yields an empty state."""
    engine = _make_engine()
    state = engine.replay([])
    assert state.proposals == {}
    assert state.votes == {}
    assert state.emergency_actions == []
    assert state.appeals == {}
    assert state.rollbacks == []
    assert state.event_log == []


def test_multiple_proposals_and_votes():
    """Multiple proposals with interleaved votes and status changes."""
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="a"),
        ProposalCreated(proposal_id="p2", proposed_by="b"),
        VoteCast(proposal_id="p1", vote="for", voter="c"),
        VoteCast(proposal_id="p2", vote="against", voter="c"),
        ProposalStatusChange(proposal_id="p1", new_status="accepted", actor="admin"),
        ProposalStatusChange(proposal_id="p2", new_status="rejected", actor="admin"),
    ]
    state = engine.replay(events)
    assert state.proposals["p1"]["status"] == "accepted"
    assert state.proposals["p2"]["status"] == "rejected"


def test_replay_idempotency():
    """Replay is deterministic even when events have timestamp randomness."""
    import copy
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="a"),
        VoteCast(proposal_id="p1", vote="for", voter="b"),
        EmergencyAction(reason="urgent", actor="admin"),
    ]
    engine = _make_engine()
    state1 = engine.replay(copy.deepcopy(events))
    state2 = engine.replay(copy.deepcopy(events))
    # Since timestamps are fixed per event, they should be identical
    assert state1.to_dict() == state2.to_dict()


def test_proposal_without_votes():
    """Proposal that never receives votes stays in 'proposed' status."""
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="a"),
    ]
    state = engine.replay(events)
    assert state.proposals["p1"]["status"] == "proposed"
    assert state.votes["p1"] == []


def test_unknown_event_type():
    """Unknown event type is ignored (forward compat)."""
    class UnknownEvent(GovernanceEvent):
        event_type = "unknown.future"
    engine = _make_engine()
    events = [
        ProposalCreated(proposal_id="p1", proposed_by="a"),
        UnknownEvent(),
        VoteCast(proposal_id="p1", vote="for", voter="b"),
    ]
    state = engine.replay(events)
    assert state.proposals["p1"]["status"] == "voting"
    assert len(state.event_log) == 3  # unknown event still logged
