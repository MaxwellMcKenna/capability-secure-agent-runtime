"""
Tests for IntentStateMachine: transitions, authority/proof/policy gates,
serialization, and edge cases.
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.intent_state_machine import (
    IntentStateMachine,
    InvalidStateError,
    InvalidTransitionError,
    MissingAuthorityError,
    MissingProofError,
    MissingPolicyError,
    TransitionEvent,
)


class TestHappyPath:
    """Exercise a typical successful lifecycle."""

    def test_planned_to_committed_then_rolled_back(self):
        sm = IntentStateMachine()
        assert sm.state == "planned"

        sm.transition("ready", reason="preconditions met")
        assert sm.state == "ready"

        sm.transition("running", reason="dispatched")
        assert sm.state == "running"

        sm.transition(
            "committed",
            reason="work completed",
            authority="grant-1",
            proof="verif-hash",
            policy="commit-policy",
        )
        assert sm.state == "committed"

        # Rollback requires authority + proof + policy
        with pytest.raises(MissingAuthorityError):
            sm.transition("rolled-back")

        with pytest.raises(MissingProofError):
            sm.transition("rolled-back", authority="grant-2")

        with pytest.raises(MissingPolicyError):
            sm.transition("rolled-back", authority="grant-2", proof="rollback-proof")

        sm.transition(
            "rolled-back",
            reason="defect found",
            authority="grant-2",
            proof="rollback-proof",
            policy="rollback-policy",
        )
        assert sm.state == "rolled-back"

        # Events recorded in sequence
        events = sm.event_log()
        assert len(events) == 4
        assert events[0].to_state == "ready"
        assert events[1].to_state == "running"
        assert events[2].to_state == "committed"
        assert events[3].to_state == "rolled-back"
        assert sm.verify_sequence() is True

    def test_reviewing_path(self):
        """Alternate path: planned -> ready -> running -> reviewing -> committed."""
        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        sm.transition("reviewing", reason="under verification")
        assert sm.state == "reviewing"

        # Committing from reviewing requires authority, proof, policy
        with pytest.raises(MissingAuthorityError):
            sm.transition("committed")

        sm.transition(
            "committed",
            authority="grant-3",
            proof="review-hash",
            policy="commit-policy",
        )
        assert sm.state == "committed"

    def test_cancellation_requires_authority(self):
        sm = IntentStateMachine()
        sm.transition("ready")
        with pytest.raises(MissingAuthorityError):
            sm.transition("cancelled")
        sm.transition("cancelled", authority="admin-grant")
        assert sm.state == "cancelled"

        # Further transitions are forbidden (cancelled is terminal here)
        with pytest.raises(InvalidTransitionError):
            sm.transition("planned")


class TestInvalidTransitions:
    def test_bogus_state_raises(self):
        sm = IntentStateMachine()
        with pytest.raises(InvalidStateError):
            sm.transition("nonexistent")

    def test_disallowed_jump(self):
        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        # running -> ready is not allowed
        with pytest.raises(InvalidTransitionError):
            sm.transition("ready")

        # blocked -> running (but we are not blocked)
        with pytest.raises(InvalidTransitionError):
            sm.transition("running")

    def test_retry_after_failure(self):
        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        sm.transition("failed", reason="crash", authority="fail-authority")
        assert sm.state == "failed"

        # Failure allows retry back to planned
        sm.transition("planned", reason="retry")
        assert sm.state == "planned"

        # And then normal flow
        sm.transition("ready")
        assert sm.state == "ready"

    def test_blocked_unblock(self):
        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        sm.transition("blocked", reason="dependency missing")
        assert sm.state == "blocked"

        # Unblock to ready
        sm.transition("ready")
        sm.transition("running")
        assert sm.state == "running"

    def test_waiting_resume(self):
        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        sm.transition("waiting", reason="human approval")
        assert sm.state == "waiting"
        sm.transition("running", reason="approved")
        assert sm.state == "running"


class TestSerialization:
    def test_round_trip(self):
        sm = IntentStateMachine()
        sm.transition("ready", reason="init")
        sm.transition("running")
        sm.transition("waiting", reason="hold on")
        sm.transition("running")
        sm.transition(
            "committed",
            authority="grant-abc",
            proof="hash-xyz",
            policy="p-123",
            metadata={"score": 0.95},
        )

        data = sm.to_dict()
        restored = IntentStateMachine.from_dict(data)

        assert restored.state == sm.state
        assert len(restored.event_log()) == len(sm.event_log())
        for orig, restored_ev in zip(sm.event_log(), restored.event_log()):
            assert orig.to_dict() == restored_ev.to_dict()

        assert restored.verify_sequence() is True

    def test_verify_sequence_detects_gap(self):
        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        # Manually corrupt an event's from_state (simulate tampering)
        sm._events[0].from_state = "running"  # should be 'planned'
        assert sm.verify_sequence() is False

    def test_empty_sequence_is_valid(self):
        sm = IntentStateMachine()
        assert sm.verify_sequence() is True


class TestEdgeCases:
    def test_authority_required_for_failure(self):
        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        with pytest.raises(MissingAuthorityError):
            sm.transition("failed")

    def test_policy_required_for_rollback(self):
        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        sm.transition(
            "committed",
            authority="g",
            proof="p",
            policy="pol",
        )
        with pytest.raises(MissingPolicyError):
            sm.transition("rolled-back", authority="g", proof="p")

    def test_proof_required_for_commit_from_running(self):
        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        with pytest.raises(MissingProofError):
            sm.transition("committed", authority="g")

    def test_initial_state_validation(self):
        with pytest.raises(InvalidStateError):
            IntentStateMachine(initial_state="foobar")

    def test_replay_output(self):
        sm = IntentStateMachine()
        sm.transition("ready", reason="go")
        sm.transition("cancelled", authority="cancel-grant")
        replay = sm.replay()
        assert isinstance(replay, list)
        assert len(replay) == 2
        assert replay[0]["to_state"] == "ready"
        assert replay[1]["to_state"] == "cancelled"
