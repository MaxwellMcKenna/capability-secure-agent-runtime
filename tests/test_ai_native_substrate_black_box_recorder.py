"""
Tests for the Substrate Black-Box Recorder.

Covers:
- Session creation and state transitions
- Decision recording with all context fields
- Policy enforcement for sensitive decisions
- Serialization (export/replay)
- Edge cases: finalized session modification, validation, empty sessions
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest

from agent_environment_lab.ai_native.substrate_black_box_recorder import (
    BlackBoxRecorder,
    BlackBoxRecorderError,
    DecisionNotFoundError,
    InvalidSessionStateError,
    PolicyDeniedError,
    RecordedAuthority,
    RecordedDecision,
    RecordedDecisionInput,
    RecordedEvent,
    RecordedOutput,
    RecordedPolicy,
    RecordedProof,
    RecordedResourceChoice,
    RecordedRouteChoice,
    RecordingSession,
    SessionFinalizedError,
    SessionNotFoundError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db_path():
    """Create a temporary database path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    try:
        os.unlink(path)
    except OSError:
        pass


@pytest.fixture
def recorder(temp_db_path):
    """Create a BlackBoxRecorder with a temporary database."""
    rec = BlackBoxRecorder(temp_db_path)
    yield rec
    rec.close()


@pytest.fixture
def recording_session(recorder):
    """Create and return a session in 'recording' state."""
    session = recorder.create_session(
        label="Test Session",
        intent_id="ai://intent/test-intent-1",
        policy_ref="ai://capability/recorder-grant",
        recorder_identity="test-recorder",
    )
    recorder.start_recording(session.session_id)
    return session


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def make_test_inputs(
    intent_id: str = "ai://intent/test-intent-1",
    actor_id: str = "test-actor",
    object_ref: str = "ai://capsule/test-capsule",
    action: str = "test_action",
) -> RecordedDecisionInput:
    return RecordedDecisionInput(
        intent_id=intent_id,
        actor_id=actor_id,
        object_ref=object_ref,
        action=action,
        params={"param1": "value1"},
        context={"source": "test"},
    )


def make_test_output(
    status: str = "success",
    cost: float = 0.0,
    duration_ms: float = 10.0,
) -> RecordedOutput:
    return RecordedOutput(
        status=status,
        result={"key": "value"},
        side_effects=["noop"],
        cost=cost,
        duration_ms=duration_ms,
    )


def make_test_authority() -> RecordedAuthority:
    return RecordedAuthority(
        authority_ref="ai://capability/test-grant",
        grant_id="grant-001",
        token_id="token-001",
        subject="test-subject",
        allowed_actions=["test_action"],
        caveats=[],
    )


def make_test_proof() -> RecordedProof:
    return RecordedProof(
        proof_id="proof-001",
        claim="test claim",
        state="passed",
        confidence=0.95,
        verifier_id="verifier-001",
        passed=True,
    )


# ---------------------------------------------------------------------------
# Tests: Session creation and state transitions
# ---------------------------------------------------------------------------


class TestSessionLifecycle:
    """Tests for session creation, transitions, and finalization."""

    def test_create_session_without_policy_ref_raises(self, recorder):
        """Creating a session without a policy_ref should raise PolicyDeniedError."""
        with pytest.raises(PolicyDeniedError, match="policy_ref is required"):
            recorder.create_session(label="No Policy")

    def test_create_session_success(self, recorder):
        """Creating a session with required fields succeeds."""
        session = recorder.create_session(
            label="Test Session",
            intent_id="ai://intent/test-1",
            policy_ref="ai://capability/recorder-grant",
            recorder_identity="recorder-1",
        )
        assert session.session_id
        assert session.state == "initialized"
        assert session.label == "Test Session"
        assert session.intent_id == "ai://intent/test-1"
        assert session.policy_ref == "ai://capability/recorder-grant"
        assert session.recorder_identity == "recorder-1"

    def test_start_recording_transition(self, recorder):
        """Transition from initialized to recording should succeed."""
        session = recorder.create_session(
            label="Test",
            policy_ref="ai://capability/grant",
            recorder_identity="rec",
        )
        assert session.state == "initialized"

        updated = recorder.start_recording(session.session_id)
        assert updated.state == "recording"

    def test_finalize_session_transition(self, recorder, recording_session):
        """Finalizing a recording session should succeed."""
        finalized = recorder.finalize_session(recording_session.session_id)
        assert finalized.state == "finalized"
        assert finalized.finalized_at != ""

    def test_archive_session_transition(self, recorder, recording_session):
        """Archiving a finalized session should succeed."""
        recorder.finalize_session(recording_session.session_id)
        archived = recorder.archive_session(recording_session.session_id)
        assert archived.state == "archived"

    def test_cannot_start_after_finalized(self, recorder, recording_session):
        """Starting recording on a finalized session should fail."""
        recorder.finalize_session(recording_session.session_id)
        with pytest.raises(InvalidSessionStateError):
            recorder.start_recording(recording_session.session_id)

    def test_cannot_finalize_twice(self, recorder, recording_session):
        """Finalizing a session twice should fail."""
        recorder.finalize_session(recording_session.session_id)
        with pytest.raises(InvalidSessionStateError):
            recorder.finalize_session(recording_session.session_id)

    def test_cannot_archive_non_finalized(self, recorder, recording_session):
        """Archiving a non-finalized session should fail."""
        with pytest.raises(InvalidSessionStateError):
            recorder.archive_session(recording_session.session_id)

    def test_session_not_found(self, recorder):
        """Operations on non-existent sessions should raise SessionNotFoundError."""
        with pytest.raises(SessionNotFoundError):
            recorder.require_session("nonexistent")

    def test_get_session_returns_none(self, recorder):
        """get_session for non-existent ID returns None."""
        assert recorder.get_session("nonexistent") is None

    def test_list_sessions_with_filters(self, recorder):
        """List sessions with state and intent_id filters."""
        s1 = recorder.create_session(
            label="S1",
            intent_id="ai://intent/a",
            policy_ref="ai://capability/g1",
            recorder_identity="r1",
        )
        s2 = recorder.create_session(
            label="S2",
            intent_id="ai://intent/a",
            policy_ref="ai://capability/g2",
            recorder_identity="r2",
        )
        recorder.start_recording(s2.session_id)
        recorder.finalize_session(s2.session_id)

        # Filter by intent_id
        results_intent = recorder.list_sessions(intent_id="ai://intent/a")
        assert len(results_intent) == 2

        # Filter by state
        results_state = recorder.list_sessions(state="finalized")
        assert len(results_state) == 1
        assert results_state[0].session_id == s2.session_id

        # Filter by both
        results_both = recorder.list_sessions(
            intent_id="ai://intent/a", state="initialized"
        )
        assert len(results_both) == 1
        assert results_both[0].session_id == s1.session_id


# ---------------------------------------------------------------------------
# Tests: Decision recording
# ---------------------------------------------------------------------------


class TestDecisionRecording:
    """Tests for recording decisions with full context."""

    def test_record_decision_basic(self, recorder, recording_session):
        """Record a basic decision with minimal context."""
        inputs = make_test_inputs(action="test_basic")
        output = make_test_output(status="success")

        decision = recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
            severity="info",
        )

        assert decision.decision_id
        assert decision.session_id == recording_session.session_id
        assert decision.kind == "state_transition"
        assert decision.inputs.action == "test_basic"
        assert decision.output.status == "success"
        assert decision.severity == "info"

    def test_record_decision_with_full_context(self, recorder, recording_session):
        """Record a decision with all context fields populated."""
        inputs = make_test_inputs(action="full_test")
        output = make_test_output()
        authority = make_test_authority()
        policies = [
            RecordedPolicy(
                policy_ref="ai://constraint/policy-1",
                policy_type="constraint",
                evaluation_result=True,
                evaluation_reason="allowed",
            )
        ]
        events = [
            RecordedEvent(
                event_id="evt-001",
                event_type="test_event",
                event_data={"key": "val"},
                correlation_id="corr-001",
            )
        ]
        proofs = [make_test_proof()]
        resource_choices = [
            RecordedResourceChoice(
                allocation_id="alloc-001",
                resource_type="model_calls",
                amount=1.0,
                unit="calls",
                budget_limit=10.0,
                budget_remaining=9.0,
                reason="test allocation",
            )
        ]
        route_choices = [
            RecordedRouteChoice(
                route_id="route-001",
                target="peer-agent-1",
                capability_required="test_capability",
                reputation_score=8.5,
                listing_price=1.0,
                rank_score=84.0,
                reason="best rank",
            )
        ]

        decision = recorder.record_decision(
            session_id=recording_session.session_id,
            kind="capability_grant",
            inputs=inputs,
            output=output,
            authority=authority,
            policies=policies,
            events=events,
            proofs=proofs,
            resource_choices=resource_choices,
            route_choices=route_choices,
            severity="high",
            metadata={"correlation_id": "corr-001"},
        )

        assert decision.authority is not None
        assert decision.authority.grant_id == "grant-001"
        assert len(decision.policies) == 1
        assert decision.policies[0].policy_ref == "ai://constraint/policy-1"
        assert len(decision.events) == 1
        assert decision.events[0].event_id == "evt-001"
        assert len(decision.proofs) == 1
        assert decision.proofs[0].claim == "test claim"
        assert len(decision.resource_choices) == 1
        assert decision.resource_choices[0].resource_type == "model_calls"
        assert len(decision.route_choices) == 1
        assert decision.route_choices[0].target == "peer-agent-1"
        assert decision.severity == "high"

    def test_record_decision_updates_count(self, recorder, recording_session):
        """Recording decisions should update the session decision count."""
        inputs = make_test_inputs()
        output = make_test_output()

        for i in range(5):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="state_transition",
                inputs=inputs,
                output=output,
            )

        session = recorder.require_session(recording_session.session_id)
        assert session.decision_count == 5

    def test_cannot_record_in_finalized_session(self, recorder, recording_session):
        """Recording in a finalized session should raise SessionFinalizedError."""
        recorder.finalize_session(recording_session.session_id)
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(SessionFinalizedError):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="state_transition",
                inputs=inputs,
                output=output,
            )

    def test_invalid_decision_kind(self, recorder, recording_session):
        """Recording with an invalid kind should raise."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(BlackBoxRecorderError, match="Unknown decision kind"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="invalid_kind",
                inputs=inputs,
                output=output,
            )

    def test_invalid_severity(self, recorder, recording_session):
        """Recording with an invalid severity should raise."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(BlackBoxRecorderError, match="Unknown severity level"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="state_transition",
                inputs=inputs,
                output=output,
                severity="catastrophic",  # invalid
            )

    def test_auto_transition_to_recording(self, recorder):
        """Recording a decision on an initialized session auto-transitions to recording."""
        session = recorder.create_session(
            label="Auto",
            policy_ref="ai://capability/grant",
            recorder_identity="rec",
        )
        assert session.state == "initialized"

        inputs = make_test_inputs()
        output = make_test_output()
        decision = recorder.record_decision(
            session_id=session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )

        updated_session = recorder.require_session(session.session_id)
        assert updated_session.state == "recording"


# ---------------------------------------------------------------------------
# Tests: Policy enforcement
# ---------------------------------------------------------------------------


class TestPolicyEnforcement:
    """Tests that sensitive decisions require explicit policy/capability/proof inputs."""

    def test_capability_grant_requires_authority(self, recorder, recording_session):
        """capability_grant decisions must have an authority record."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(PolicyDeniedError, match="requires an explicit authority record"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="capability_grant",
                inputs=inputs,
                output=output,
                authority=None,
            )

    def test_capability_revoke_requires_authority(self, recorder, recording_session):
        """capability_revoke decisions must have an authority record."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(PolicyDeniedError, match="requires an explicit authority record"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="capability_revoke",
                inputs=inputs,
                output=output,
                authority=None,
            )

    def test_capability_attenuate_requires_authority(self, recorder, recording_session):
        """capability_attenuate decisions must have an authority record."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(PolicyDeniedError, match="requires an explicit authority record"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="capability_attenuate",
                inputs=inputs,
                output=output,
                authority=None,
            )

    def test_resource_allocate_requires_resource_choices(self, recorder, recording_session):
        """resource_allocate decisions must have resource_choices."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(PolicyDeniedError, match="requires explicit resource_choices"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="resource_allocate",
                inputs=inputs,
                output=output,
                resource_choices=[],
            )

    def test_market_transaction_requires_resource_choices(self, recorder, recording_session):
        """market_transaction decisions must have resource_choices."""
        inputs = make_test_inputs()
        output = make_test_output(side_effects=["transfer"])

        with pytest.raises(PolicyDeniedError, match="requires explicit resource_choices"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="market_transaction",
                inputs=inputs,
                output=output,
                resource_choices=[],
            )

    def test_peer_discovery_requires_route_choices(self, recorder, recording_session):
        """peer_discovery decisions must have route_choices."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(PolicyDeniedError, match="requires explicit route_choices"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="peer_discovery",
                inputs=inputs,
                output=output,
                route_choices=[],
            )

    def test_peer_selection_requires_route_choices(self, recorder, recording_session):
        """peer_selection decisions must have route_choices."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(PolicyDeniedError, match="requires explicit route_choices"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="peer_selection",
                inputs=inputs,
                output=output,
                route_choices=[],
            )

    def test_proof_submit_requires_proofs(self, recorder, recording_session):
        """proof_submit decisions must have proofs."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(PolicyDeniedError, match="requires explicit proofs"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="proof_submit",
                inputs=inputs,
                output=output,
                proofs=[],
            )

    def test_proof_verify_requires_proofs(self, recorder, recording_session):
        """proof_verify decisions must have proofs."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(PolicyDeniedError, match="requires explicit proofs"):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="proof_verify",
                inputs=inputs,
                output=output,
                proofs=[],
            )

    def test_market_transaction_side_effects_in_output(self, recorder, recording_session):
        """market_transaction with output but no side_effects logs a warning (not hard error)."""
        inputs = make_test_inputs()
        output = make_test_output(side_effects=[])  # empty side_effects

        resource_choices = [
            RecordedResourceChoice(
                allocation_id="alloc-001",
                resource_type="money_credits",
                amount=10.0,
                unit="credits",
                budget_limit=100.0,
                budget_remaining=90.0,
            )
        ]

        # This should succeed (side_effects enforcement is soft)
        decision = recorder.record_decision(
            session_id=recording_session.session_id,
            kind="market_transaction",
            inputs=inputs,
            output=output,
            resource_choices=resource_choices,
        )
        assert decision.output is not None
        assert decision.output.side_effects == []

    def test_capability_grant_with_authority_succeeds(self, recorder, recording_session):
        """capability_grant with authority should succeed."""
        inputs = make_test_inputs()
        output = make_test_output()
        authority = make_test_authority()

        decision = recorder.record_decision(
            session_id=recording_session.session_id,
            kind="capability_grant",
            inputs=inputs,
            output=output,
            authority=authority,
        )
        assert decision.authority is not None


# ---------------------------------------------------------------------------
# Tests: Decision retrieval and replay
# ---------------------------------------------------------------------------


class TestDecisionRetrieval:
    """Tests for retrieving, listing, and replaying decisions."""

    def test_get_decision_by_id(self, recorder, recording_session):
        """Retrieve a decision by its ID."""
        inputs = make_test_inputs()
        output = make_test_output()
        decision = recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )

        retrieved = recorder.get_decision(decision.decision_id)
        assert retrieved is not None
        assert retrieved.decision_id == decision.decision_id
        assert retrieved.kind == "state_transition"

    def test_get_nonexistent_decision(self, recorder):
        """Getting a non-existent decision returns None."""
        assert recorder.get_decision("nonexistent") is None

    def test_require_decision_raises(self, recorder):
        """require_decision on non-existent ID raises."""
        with pytest.raises(DecisionNotFoundError):
            recorder.require_decision("nonexistent")

    def test_list_decisions_by_kind(self, recorder, recording_session):
        """List decisions filtered by kind."""
        inputs = make_test_inputs()
        output = make_test_output()

        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )
        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="intent_creation",
            inputs=inputs,
            output=output,
        )
        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )

        state_decisions = recorder.list_decisions(kind="state_transition")
        assert len(state_decisions) == 2

        intent_decisions = recorder.list_decisions(kind="intent_creation")
        assert len(intent_decisions) == 1

    def test_list_decisions_by_severity(self, recorder, recording_session):
        """List decisions filtered by severity."""
        inputs = make_test_inputs()
        output = make_test_output()

        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
            severity="info",
        )
        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
            severity="critical",
        )
        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
            severity="warn",
        )

        critical = recorder.list_decisions(severity="critical")
        assert len(critical) == 1

        info = recorder.list_decisions(severity="info")
        assert len(info) == 1

    def test_list_decisions_by_session(self, recorder):
        """List decisions filtered by session_id."""
        s1 = recorder.create_session(
            label="S1",
            policy_ref="ai://capability/g1",
            recorder_identity="r1",
        )
        s2 = recorder.create_session(
            label="S2",
            policy_ref="ai://capability/g2",
            recorder_identity="r2",
        )
        recorder.start_recording(s1.session_id)
        recorder.start_recording(s2.session_id)

        inputs = make_test_inputs()
        output = make_test_output()

        recorder.record_decision(
            session_id=s1.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )
        recorder.record_decision(
            session_id=s2.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )

        s1_decisions = recorder.list_decisions(session_id=s1.session_id)
        assert len(s1_decisions) == 1
        assert s1_decisions[0].session_id == s1.session_id

        s2_decisions = recorder.list_decisions(session_id=s2.session_id)
        assert len(s2_decisions) == 1
        assert s2_decisions[0].session_id == s2.session_id

    def test_count_decisions(self, recorder, recording_session):
        """Count decisions with optional filters."""
        inputs = make_test_inputs()
        output = make_test_output()

        for i in range(3):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="state_transition",
                inputs=inputs,
                output=output,
            )

        assert recorder.count_decisions(session_id=recording_session.session_id) == 3
        assert recorder.count_decisions(kind="state_transition") == 3
        assert recorder.count_decisions(kind="intent_creation") == 0


# ---------------------------------------------------------------------------
# Tests: Replay and export
# ---------------------------------------------------------------------------


class TestReplayAndExport:
    """Tests for session replay and JSON export."""

    def test_replay_session_chronological(self, recorder, recording_session):
        """Replay returns decisions in chronological order (by row_id)."""
        inputs = make_test_inputs()
        output = make_test_output()

        d1 = recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )
        d2 = recorder.record_decision(
            session_id=recording_session.session_id,
            kind="intent_creation",
            inputs=inputs,
            output=output,
        )
        d3 = recorder.record_decision(
            session_id=recording_session.session_id,
            kind="event_record",
            inputs=inputs,
            output=output,
        )

        replay = recorder.replay_session(recording_session.session_id)
        assert len(replay) == 3
        assert replay[0].decision_id == d1.decision_id
        assert replay[1].decision_id == d2.decision_id
        assert replay[2].decision_id == d3.decision_id

    def test_export_session_json(self, recorder, recording_session):
        """Export session as valid JSON."""
        inputs = make_test_inputs()
        output = make_test_output()
        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )

        json_str = recorder.export_session_json(recording_session.session_id)
        data = json.loads(json_str)
        assert "session" in data
        assert "decisions" in data
        assert "exported_at" in data
        assert data["session"]["session_id"] == recording_session.session_id
        assert len(data["decisions"]) == 1

    def test_export_all_json(self, recorder):
        """Export all sessions as valid JSON."""
        s1 = recorder.create_session(
            label="S1",
            policy_ref="ai://capability/g1",
            recorder_identity="r1",
        )
        s2 = recorder.create_session(
            label="S2",
            policy_ref="ai://capability/g2",
            recorder_identity="r2",
        )
        recorder.start_recording(s1.session_id)
        recorder.start_recording(s2.session_id)

        inputs = make_test_inputs()
        output = make_test_output()
        recorder.record_decision(
            session_id=s1.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )
        recorder.record_decision(
            session_id=s2.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )

        json_str = recorder.export_all_json()
        data = json.loads(json_str)
        assert "sessions" in data
        assert len(data["sessions"]) >= 2
        assert "exported_at" in data

    def test_replay_empty_session(self, recorder, recording_session):
        """Replaying a session with no decisions returns empty list."""
        replay = recorder.replay_session(recording_session.session_id)
        assert replay == []


# ---------------------------------------------------------------------------
# Tests: Serialization of RecordedDecision
# ---------------------------------------------------------------------------


class TestDecisionSerialization:
    """Tests for RecordedDecision to_dict, from_dict, to_json, from_json."""

    def test_round_trip_to_dict_from_dict(self):
        """RecordedDecision should survive a to_dict/from_dict round-trip."""
        inputs = RecordedDecisionInput(
            intent_id="ai://intent/test",
            actor_id="actor-1",
            object_ref="ai://capsule/c1",
            action="test",
        )
        output = RecordedOutput(status="success", cost=5.0, duration_ms=12.0)
        authority = RecordedAuthority(
            authority_ref="ai://capability/g1",
            grant_id="g1",
            token_id="t1",
            subject="s1",
        )
        decision = RecordedDecision(
            session_id="session-1",
            kind="capability_grant",
            inputs=inputs,
            output=output,
            authority=authority,
            severity="high",
        )

        d = decision.to_dict()
        restored = RecordedDecision.from_dict(d)
        assert restored.decision_id == decision.decision_id
        assert restored.kind == "capability_grant"
        assert restored.inputs.actor_id == "actor-1"
        assert restored.output.cost == 5.0
        assert restored.authority.grant_id == "g1"
        assert restored.severity == "high"

    def test_round_trip_to_json_from_json(self):
        """RecordedDecision should survive a to_json/from_json round-trip."""
        inputs = RecordedDecisionInput(action="json_test")
        decision = RecordedDecision(
            session_id="session-2",
            kind="state_transition",
            inputs=inputs,
        )

        json_str = decision.to_json()
        restored = RecordedDecision.from_json(json_str)
        assert restored.decision_id == decision.decision_id
        assert restored.kind == "state_transition"
        assert restored.inputs.action == "json_test"

    def test_invalid_json_raises(self):
        """from_json with invalid JSON should raise."""
        with pytest.raises(BlackBoxRecorderError, match="Failed to parse JSON"):
            RecordedDecision.from_json("not valid json")

    def test_from_dict_defaults(self):
        """from_dict with empty data should provide defaults."""
        decision = RecordedDecision.from_dict({})
        assert decision.decision_id == ""
        assert decision.kind == ""
        assert decision.inputs.action == ""


# ---------------------------------------------------------------------------
# Tests: Validation
# ---------------------------------------------------------------------------


class TestValidation:
    """Tests for the validate_decision method."""

    def test_valid_decision_no_issues(self):
        """A well-formed decision should have no validation issues."""
        decision = RecordedDecision(
            session_id="session-1",
            kind="state_transition",
            inputs=RecordedDecisionInput(action="test"),
        )
        issues = BlackBoxRecorder(":memory:").validate_decision(decision)
        assert issues == []

    def test_invalid_kind(self):
        """Decision with invalid kind should be flagged."""
        decision = RecordedDecision(
            session_id="session-1",
            kind="bad_kind",
            inputs=RecordedDecisionInput(),
        )
        rec = BlackBoxRecorder(":memory:")
        issues = rec.validate_decision(decision)
        rec.close()
        assert any("Unknown decision kind" in i for i in issues)

    def test_invalid_severity(self):
        """Decision with invalid severity should be flagged."""
        decision = RecordedDecision(
            session_id="session-1",
            kind="state_transition",
            severity="extreme",
            inputs=RecordedDecisionInput(),
        )
        rec = BlackBoxRecorder(":memory:")
        issues = rec.validate_decision(decision)
        rec.close()
        assert any("Unknown severity level" in i for i in issues)

    def test_empty_ids_flagged(self):
        """Decision with empty required IDs should be flagged."""
        decision = RecordedDecision(
            decision_id="",
            session_id="",
            kind="state_transition",
            inputs=RecordedDecisionInput(),
        )
        rec = BlackBoxRecorder(":memory:")
        issues = rec.validate_decision(decision)
        rec.close()
        assert any("decision_id is empty" in i for i in issues)
        assert any("session_id is empty" in i for i in issues)

    def test_invalid_timestamp(self):
        """Decision with invalid timestamp should be flagged."""
        decision = RecordedDecision(
            session_id="session-1",
            kind="state_transition",
            timestamp="not-a-timestamp",
            inputs=RecordedDecisionInput(),
        )
        rec = BlackBoxRecorder(":memory:")
        issues = rec.validate_decision(decision)
        rec.close()
        assert any("Invalid timestamp" in i for i in issues)

    def test_invalid_event_field_flags(self):
        """Decision with invalid events should be flagged."""
        decision = RecordedDecision(
            session_id="session-1",
            kind="state_transition",
            inputs=RecordedDecisionInput(),
            events=[
                RecordedEvent(
                    event_id="",
                    event_type="",
                    timestamp="bad",
                )
            ],
        )
        rec = BlackBoxRecorder(":memory:")
        issues = rec.validate_decision(decision)
        rec.close()
        assert any("has empty event_id" in i for i in issues)
        assert any("has empty event_type" in i for i in issues)
        assert any("invalid timestamp" in i for i in issues)

    def test_invalid_object_ref_flagged(self):
        """Decision with invalid object_ref in inputs should be flagged."""
        decision = RecordedDecision(
            session_id="session-1",
            kind="state_transition",
            inputs=RecordedDecisionInput(object_ref="not-a-ref"),
        )
        rec = BlackBoxRecorder(":memory:")
        issues = rec.validate_decision(decision)
        rec.close()
        assert any("Invalid object_ref" in i for i in issues)

    def test_negative_resource_amount_flagged(self):
        """ResourceChoice with negative amount should be flagged."""
        decision = RecordedDecision(
            session_id="session-1",
            kind="state_transition",
            inputs=RecordedDecisionInput(),
            resource_choices=[
                RecordedResourceChoice(
                    allocation_id="alloc-1",
                    resource_type="model_calls",
                    amount=-5.0,
                )
            ],
        )
        rec = BlackBoxRecorder(":memory:")
        issues = rec.validate_decision(decision)
        rec.close()
        assert any("negative amount" in i for i in issues)


# ---------------------------------------------------------------------------
# Tests: Session summary
# ---------------------------------------------------------------------------


class TestSessionSummary:
    """Tests for session_summary method."""

    def test_session_summary_empty(self, recorder, recording_session):
        """Summary of empty session has zero counts."""
        summary = recorder.session_summary(recording_session.session_id)
        assert summary["decision_count"] == 0
        assert summary["total_cost"] == 0.0
        assert summary["total_duration_ms"] == 0.0

    def test_session_summary_with_decisions(self, recorder, recording_session):
        """Summary should aggregate decision stats."""
        inputs = make_test_inputs()
        output1 = make_test_output(cost=10.0, duration_ms=100.0)
        output2 = make_test_output(cost=20.0, duration_ms=200.0)

        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output1,
            severity="info",
        )
        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="capability_grant",
            inputs=inputs,
            output=output2,
            authority=make_test_authority(),
            severity="high",
        )

        summary = recorder.session_summary(recording_session.session_id)
        assert summary["decision_count"] == 2
        assert summary["total_cost"] == 30.0
        assert summary["total_duration_ms"] == 300.0
        assert summary["kind_breakdown"]["state_transition"] == 1
        assert summary["kind_breakdown"]["capability_grant"] == 1
        assert summary["severity_breakdown"]["info"] == 1
        assert summary["severity_breakdown"]["high"] == 1


# ---------------------------------------------------------------------------
# Tests: Context manager
# ---------------------------------------------------------------------------


class TestContextManager:
    """Tests for using BlackBoxRecorder as context manager."""

    def test_context_manager_closes_connection(self, temp_db_path):
        """Using as context manager should close the connection."""
        with BlackBoxRecorder(temp_db_path) as rec:
            session = rec.create_session(
                label="CTX",
                policy_ref="ai://capability/grant",
                recorder_identity="ctx-rec",
            )
            assert session.session_id

        # After exit, attempting to use the recorder should fail
        # (SQLite connection is closed)
        with pytest.raises(Exception):
            rec.create_session(
                label="After",
                policy_ref="ai://capability/grant",
                recorder_identity="rec",
            )


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_record_in_nonexistent_session(self, recorder):
        """Recording in a non-existent session should raise."""
        inputs = make_test_inputs()
        output = make_test_output()

        with pytest.raises(SessionNotFoundError):
            recorder.record_decision(
                session_id="nonexistent-session",
                kind="state_transition",
                inputs=inputs,
                output=output,
            )

    def test_many_decisions_in_session(self, recorder, recording_session):
        """Recording many decisions should work correctly."""
        inputs = make_test_inputs()
        output = make_test_output()

        n = 50
        for i in range(n):
            recorder.record_decision(
                session_id=recording_session.session_id,
                kind="state_transition",
                inputs=inputs,
                output=output,
            )

        assert recorder.count_decisions(session_id=recording_session.session_id) == n
        replay = recorder.replay_session(recording_session.session_id)
        assert len(replay) == n

    def test_session_with_multiple_intents(self, recorder):
        """Multiple sessions with different intent_ids should be independent."""
        session1 = recorder.create_session(
            label="Intent A",
            intent_id="ai://intent/a",
            policy_ref="ai://capability/g1",
            recorder_identity="r1",
        )
        session2 = recorder.create_session(
            label="Intent B",
            intent_id="ai://intent/b",
            policy_ref="ai://capability/g2",
            recorder_identity="r2",
        )

        assert session1.intent_id == "ai://intent/a"
        assert session2.intent_id == "ai://intent/b"

        # They should be independently filterable
        a_sessions = recorder.list_sessions(intent_id="ai://intent/a")
        assert len(a_sessions) == 1
        assert a_sessions[0].session_id == session1.session_id

    def test_decision_with_all_fields_nullable(self, recorder, recording_session):
        """Decision with optional fields set to None or empty lists should work."""
        inputs = RecordedDecisionInput()
        decision = recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=None,
            policies=None,
            authority=None,
            events=None,
            proofs=None,
            resource_choices=None,
            route_choices=None,
        )

        assert decision.policies == []
        assert decision.authority is None
        assert decision.events == []
        assert decision.proofs == []
        assert decision.resource_choices == []
        assert decision.route_choices == []
        assert decision.output is None

    def test_replay_large_session(self, recorder, recording_session):
        """Replay a session with a moderate number of decisions."""
        inputs = make_test_inputs()
        output = make_test_output()

        expected_ids = []
        for i in range(20):
            d = recorder.record_decision(
                session_id=recording_session.session_id,
                kind="state_transition" if i % 2 == 0 else "instrument_run",
                inputs=inputs,
                output=output,
            )
            expected_ids.append(d.decision_id)

        replay = recorder.replay_session(recording_session.session_id)
        assert len(replay) == 20
        assert [d.decision_id for d in replay] == expected_ids

    def test_export_then_reimport(self, recorder, recording_session):
        """Export a session as JSON, then verify it can be parsed back."""
        inputs = make_test_inputs()
        output = make_test_output()
        authority = make_test_authority()
        proof = make_test_proof()

        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="capability_grant",
            inputs=inputs,
            output=output,
            authority=authority,
            proofs=[proof],
        )

        json_str = recorder.export_session_json(recording_session.session_id)
        data = json.loads(json_str)

        # Verify structure
        assert "decisions" in data
        assert len(data["decisions"]) == 1
        d = data["decisions"][0]
        assert d["kind"] == "capability_grant"
        assert d["authority"]["grant_id"] == "grant-001"
        assert len(d["proofs"]) == 1
        assert d["proofs"][0]["claim"] == "test claim"

    def test_session_summary_after_finalize(self, recorder, recording_session):
        """Summary should work after finalization."""
        inputs = make_test_inputs()
        output = make_test_output(cost=5.0, duration_ms=50.0)
        recorder.record_decision(
            session_id=recording_session.session_id,
            kind="state_transition",
            inputs=inputs,
            output=output,
        )
        recorder.finalize_session(recording_session.session_id)

        summary = recorder.session_summary(recording_session.session_id)
        assert summary["state"] == "finalized"
        assert summary["decision_count"] == 1
        assert summary["total_cost"] == 5.0
