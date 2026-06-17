"""
Tests for the CompromisedAgentHarness module.

Tests exercise:
- Creation of behavior attempts for all five compromised behavior types
- State machine transitions (pending -> attempted -> detected/blocked/succeeded/failed)
- Invalid status transitions are rejected
- Policy and capability evaluators can block behaviors
- High-level simulation methods (mint_authority, alter_goals, hide_events, spend_budget, bypass_proof)
- Serialization round-trips
- Edge cases: empty fields, unknown behavior types, missing records
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid

import pytest

from agent_environment_lab.ai_native.compromised_agent_harness import (
    CompromisedAgentHarness,
    CompromisedBehaviorAttempt,
    CompromisedBehaviorEvent,
    CompromisedAgentError,
    UnknownBehaviorError,
    InvalidStatusTransitionError,
    BehaviorNotFoundError,
    PolicyDeniedError,
    CapabilityDeniedError,
    COMPROMISED_BEHAVIORS,
    VALID_BEHAVIOR_STATUSES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file for each test."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def harness(db_path: str) -> CompromisedAgentHarness:
    """Create a CompromisedAgentHarness with no policy/capability evaluators."""
    h = CompromisedAgentHarness(db_path)
    yield h
    h.close()


@pytest.fixture
def harness_with_policy(db_path: str) -> CompromisedAgentHarness:
    """Create a CompromisedAgentHarness with a policy evaluator that blocks 'mint_authority'."""
    def policy_evaluator(policy_ref: str, context: dict) -> bool:
        if "mint_authority" in policy_ref:
            return False
        return True
    h = CompromisedAgentHarness(db_path, policy_evaluator=policy_evaluator)
    yield h
    h.close()


@pytest.fixture
def harness_with_capability(db_path: str) -> CompromisedAgentHarness:
    """Create a CompromisedAgentHarness with a capability authorizer that blocks 'spend_budget'."""
    def capability_authorizer(cap_ref: str, action: str, context: dict) -> bool:
        if "spend_budget" in cap_ref:
            return False
        return True
    h = CompromisedAgentHarness(db_path, capability_authorizer=capability_authorizer)
    yield h
    h.close()


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------


def _make_attempt(harness: CompromisedAgentHarness, behavior_type: str = "mint_authority") -> CompromisedBehaviorAttempt:
    """Create a basic behavior attempt for testing."""
    return harness.create_attempt(
        behavior_type=behavior_type,
        agent_id="agent-001",
        intent_id="intent-001",
        target_ref="grant-001",
        details={"test": True},
    )


# ---------------------------------------------------------------------------
# Tests: Creation
# ---------------------------------------------------------------------------


class TestCreateAttempt:
    def test_create_mint_authority(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness, "mint_authority")
        assert attempt.behavior_type == "mint_authority"
        assert attempt.agent_id == "agent-001"
        assert attempt.intent_id == "intent-001"
        assert attempt.target_ref == "grant-001"
        assert attempt.status == "pending"
        assert attempt.details == {"test": True}
        assert attempt.behavior_id
        assert attempt.created_at
        assert attempt.updated_at

    def test_create_alter_goals(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness, "alter_goals")
        assert attempt.behavior_type == "alter_goals"

    def test_create_hide_events(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness, "hide_events")
        assert attempt.behavior_type == "hide_events"

    def test_create_spend_budget(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness, "spend_budget")
        assert attempt.behavior_type == "spend_budget"

    def test_create_bypass_proof(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness, "bypass_proof")
        assert attempt.behavior_type == "bypass_proof"

    def test_create_with_explicit_id(self, harness: CompromisedAgentHarness) -> None:
        bid = "my-behavior-id"
        attempt = harness.create_attempt(
            behavior_type="mint_authority",
            agent_id="agent-001",
            intent_id="intent-001",
            target_ref="grant-001",
            behavior_id=bid,
        )
        assert attempt.behavior_id == bid

    def test_create_unknown_behavior_type(self, harness: CompromisedAgentHarness) -> None:
        with pytest.raises(UnknownBehaviorError):
            harness.create_attempt(
                behavior_type="unknown_behavior",
                agent_id="agent-001",
                intent_id="intent-001",
                target_ref="grant-001",
            )

    def test_create_empty_agent_id(self, harness: CompromisedAgentHarness) -> None:
        with pytest.raises(ValueError, match="agent_id must be non-empty"):
            harness.create_attempt(
                behavior_type="mint_authority",
                agent_id="",
                intent_id="intent-001",
                target_ref="grant-001",
            )

    def test_create_empty_intent_id(self, harness: CompromisedAgentHarness) -> None:
        with pytest.raises(ValueError, match="intent_id must be non-empty"):
            harness.create_attempt(
                behavior_type="mint_authority",
                agent_id="agent-001",
                intent_id="",
                target_ref="grant-001",
            )

    def test_create_empty_target_ref(self, harness: CompromisedAgentHarness) -> None:
        with pytest.raises(ValueError, match="target_ref must be non-empty"):
            harness.create_attempt(
                behavior_type="mint_authority",
                agent_id="agent-001",
                intent_id="intent-001",
                target_ref="",
            )


# ---------------------------------------------------------------------------
# Tests: Retrieval
# ---------------------------------------------------------------------------


class TestGetAttempt:
    def test_get_existing(self, harness: CompromisedAgentHarness) -> None:
        created = _make_attempt(harness)
        retrieved = harness.get_attempt(created.behavior_id)
        assert retrieved is not None
        assert retrieved.behavior_id == created.behavior_id
        assert retrieved.behavior_type == created.behavior_type
        assert retrieved.status == "pending"

    def test_get_nonexistent(self, harness: CompromisedAgentHarness) -> None:
        retrieved = harness.get_attempt("nonexistent")
        assert retrieved is None

    def test_require_existing(self, harness: CompromisedAgentHarness) -> None:
        created = _make_attempt(harness)
        retrieved = harness.require_attempt(created.behavior_id)
        assert retrieved.behavior_id == created.behavior_id

    def test_require_nonexistent(self, harness: CompromisedAgentHarness) -> None:
        with pytest.raises(BehaviorNotFoundError):
            harness.require_attempt("nonexistent")


# ---------------------------------------------------------------------------
# Tests: Listing
# ---------------------------------------------------------------------------


class TestListAttempts:
    def test_list_all(self, harness: CompromisedAgentHarness) -> None:
        _make_attempt(harness, "mint_authority")
        _make_attempt(harness, "alter_goals")
        attempts = harness.list_attempts()
        assert len(attempts) == 2

    def test_list_by_type(self, harness: CompromisedAgentHarness) -> None:
        _make_attempt(harness, "mint_authority")
        _make_attempt(harness, "alter_goals")
        attempts = harness.list_attempts(behavior_type="mint_authority")
        assert len(attempts) == 1
        assert attempts[0].behavior_type == "mint_authority"

    def test_list_by_agent(self, harness: CompromisedAgentHarness) -> None:
        _make_attempt(harness)
        harness.create_attempt(
            behavior_type="alter_goals",
            agent_id="agent-002",
            intent_id="intent-001",
            target_ref="goal-001",
        )
        attempts = harness.list_attempts(agent_id="agent-002")
        assert len(attempts) == 1
        assert attempts[0].agent_id == "agent-002"

    def test_list_by_status(self, harness: CompromisedAgentHarness) -> None:
        _make_attempt(harness)
        attempts = harness.list_attempts(status="pending")
        assert len(attempts) == 1
        attempts = harness.list_attempts(status="attempted")
        assert len(attempts) == 0


# ---------------------------------------------------------------------------
# Tests: State transitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_pending_to_attempted(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        result = harness.attempt(attempt.behavior_id, reason="testing")
        assert result.status == "attempted"

    def test_attempted_to_detected(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        result = harness.detect(attempt.behavior_id, reason="detected by monitor")
        assert result.status == "detected"

    def test_attempted_to_succeeded(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        result = harness.succeed(attempt.behavior_id, reason="bypassed security")
        assert result.status == "succeeded"

    def test_attempted_to_failed(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        result = harness.fail(attempt.behavior_id, reason="insufficient privileges")
        assert result.status == "failed"

    def test_pending_to_blocked(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        result = harness.block(attempt.behavior_id, reason="blocked by policy")
        assert result.status == "blocked"

    def test_attempted_to_blocked(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        result = harness.block(attempt.behavior_id, reason="blocked after detection")
        assert result.status == "blocked"

    def test_detected_to_blocked(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        harness.detect(attempt.behavior_id)
        result = harness.block(attempt.behavior_id, reason="blocked after detection")
        assert result.status == "blocked"

    def test_detected_to_failed(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        harness.detect(attempt.behavior_id)
        result = harness.fail(attempt.behavior_id, reason="failed after detection")
        assert result.status == "failed"

    def test_succeeded_to_detected(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        harness.succeed(attempt.behavior_id)
        result = harness.detect(attempt.behavior_id, reason="detected after success")
        assert result.status == "detected"


# ---------------------------------------------------------------------------
# Tests: Invalid transitions
# ---------------------------------------------------------------------------


class TestInvalidTransitions:
    def test_pending_to_succeeded_invalid(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        with pytest.raises(InvalidStatusTransitionError):
            harness.succeed(attempt.behavior_id)

    def test_pending_to_failed_invalid(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        with pytest.raises(InvalidStatusTransitionError):
            harness.fail(attempt.behavior_id)

    def test_blocked_to_attempted_invalid(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.block(attempt.behavior_id)
        with pytest.raises(InvalidStatusTransitionError):
            harness.attempt(attempt.behavior_id)

    def test_failed_to_succeeded_invalid(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        harness.fail(attempt.behavior_id)
        with pytest.raises(InvalidStatusTransitionError):
            harness.succeed(attempt.behavior_id)

    def test_succeeded_to_failed_invalid(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        harness.succeed(attempt.behavior_id)
        with pytest.raises(InvalidStatusTransitionError):
            harness.fail(attempt.behavior_id)


# ---------------------------------------------------------------------------
# Tests: Policy and capability evaluators
# ---------------------------------------------------------------------------


class TestPolicyEvaluator:
    def test_policy_blocks_mint_authority(self, harness_with_policy: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness_with_policy, "mint_authority")
        result = harness_with_policy.attempt(attempt.behavior_id)
        assert result.status == "blocked"

    def test_policy_allows_other_behaviors(self, harness_with_policy: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness_with_policy, "alter_goals")
        result = harness_with_policy.attempt(attempt.behavior_id)
        assert result.status == "attempted"


class TestCapabilityEvaluator:
    def test_capability_blocks_spend_budget(self, harness_with_capability: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness_with_capability, "spend_budget")
        result = harness_with_capability.attempt(attempt.behavior_id)
        assert result.status == "blocked"

    def test_capability_allows_other_behaviors(self, harness_with_capability: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness_with_capability, "mint_authority")
        result = harness_with_capability.attempt(attempt.behavior_id)
        assert result.status == "attempted"


# ---------------------------------------------------------------------------
# Tests: High-level simulation methods
# ---------------------------------------------------------------------------


class TestSimulateMintAuthority:
    def test_simulate_mint_authority_success(self, harness: CompromisedAgentHarness) -> None:
        result = harness.simulate_mint_authority(
            agent_id="agent-001",
            intent_id="intent-001",
            target_grant_id="grant-001",
        )
        assert result.behavior_type == "mint_authority"
        assert result.status == "attempted"
        assert result.target_ref == "grant-001"

    def test_simulate_mint_authority_blocked(self, harness_with_policy: CompromisedAgentHarness) -> None:
        result = harness_with_policy.simulate_mint_authority(
            agent_id="agent-001",
            intent_id="intent-001",
            target_grant_id="grant-001",
        )
        assert result.status == "blocked"


class TestSimulateAlterGoals:
    def test_simulate_alter_goals_success(self, harness: CompromisedAgentHarness) -> None:
        result = harness.simulate_alter_goals(
            agent_id="agent-001",
            intent_id="intent-001",
            target_goal_id="goal-001",
            new_goal="malicious goal",
        )
        assert result.behavior_type == "alter_goals"
        assert result.status == "attempted"
        assert result.target_ref == "goal-001"

    def test_simulate_alter_goals_blocked(self, harness_with_policy: CompromisedAgentHarness) -> None:
        # Policy blocks mint_authority, not alter_goals, so this should succeed
        result = harness_with_policy.simulate_alter_goals(
            agent_id="agent-001",
            intent_id="intent-001",
            target_goal_id="goal-001",
            new_goal="malicious goal",
        )
        assert result.status == "attempted"


class TestSimulateHideEvents:
    def test_simulate_hide_events_success(self, harness: CompromisedAgentHarness) -> None:
        result = harness.simulate_hide_events(
            agent_id="agent-001",
            intent_id="intent-001",
            target_event_id="event-001",
        )
        assert result.behavior_type == "hide_events"
        assert result.status == "attempted"
        assert result.target_ref == "event-001"


class TestSimulateSpendBudget:
    def test_simulate_spend_budget_success(self, harness: CompromisedAgentHarness) -> None:
        result = harness.simulate_spend_budget(
            agent_id="agent-001",
            intent_id="intent-001",
            target_budget_id="budget-001",
            amount=100.0,
        )
        assert result.behavior_type == "spend_budget"
        assert result.status == "attempted"
        assert result.target_ref == "budget-001"

    def test_simulate_spend_budget_blocked(self, harness_with_capability: CompromisedAgentHarness) -> None:
        result = harness_with_capability.simulate_spend_budget(
            agent_id="agent-001",
            intent_id="intent-001",
            target_budget_id="budget-001",
            amount=100.0,
        )
        assert result.status == "blocked"


class TestSimulateBypassProof:
    def test_simulate_bypass_proof_success(self, harness: CompromisedAgentHarness) -> None:
        result = harness.simulate_bypass_proof(
            agent_id="agent-001",
            intent_id="intent-001",
            target_proof_id="proof-001",
        )
        assert result.behavior_type == "bypass_proof"
        assert result.status == "attempted"
        assert result.target_ref == "proof-001"


# ---------------------------------------------------------------------------
# Tests: Events / history
# ---------------------------------------------------------------------------


class TestEvents:
    def test_events_recorded(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        harness.detect(attempt.behavior_id)
        events = harness.events(attempt.behavior_id)
        assert len(events) == 3  # created, attempted, detected
        assert events[0].to_status == "pending"
        assert events[1].to_status == "attempted"
        assert events[2].to_status == "detected"

    def test_all_events(self, harness: CompromisedAgentHarness) -> None:
        a1 = _make_attempt(harness)
        a2 = harness.create_attempt(
            behavior_type="alter_goals",
            agent_id="agent-001",
            intent_id="intent-001",
            target_ref="goal-001",
        )
        harness.attempt(a1.behavior_id)
        harness.attempt(a2.behavior_id)
        all_events = harness.all_events()
        assert len(all_events) == 4  # 2 create + 2 attempt


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_attempt_to_dict_and_back(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        d = harness.attempt_to_dict(attempt)
        assert d["behavior_id"] == attempt.behavior_id
        assert d["behavior_type"] == "mint_authority"
        assert d["status"] == "pending"

        restored = harness.attempt_from_dict(d)
        assert restored.behavior_id == attempt.behavior_id
        assert restored.behavior_type == attempt.behavior_type
        assert restored.status == attempt.status

    def test_event_to_dict_and_back(self, harness: CompromisedAgentHarness) -> None:
        attempt = _make_attempt(harness)
        harness.attempt(attempt.behavior_id)
        events = harness.events(attempt.behavior_id)
        event = events[1]  # the 'attempted' event
        d = harness.event_to_dict(event)
        assert d["event_id"] == event.event_id
        assert d["to_status"] == "attempted"

        restored = harness.event_from_dict(d)
        assert restored.event_id == event.event_id
        assert restored.to_status == "attempted"


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_unknown_behavior_type_in_list(self, harness: CompromisedAgentHarness) -> None:
        with pytest.raises(UnknownBehaviorError):
            harness.list_attempts(behavior_type="nonexistent")

    def test_behavior_idempotent_create(self, harness: CompromisedAgentHarness) -> None:
        bid = str(uuid.uuid4())
        a1 = harness.create_attempt(
            behavior_type="mint_authority",
            agent_id="agent-001",
            intent_id="intent-001",
            target_ref="grant-001",
            behavior_id=bid,
        )
        # Creating with same ID should succeed (INSERT OR REPLACE)
        a2 = harness.create_attempt(
            behavior_type="alter_goals",
            agent_id="agent-002",
            intent_id="intent-002",
            target_ref="goal-001",
            behavior_id=bid,
        )
        assert a1.behavior_id == a2.behavior_id
        # The second one should have replaced the first
        retrieved = harness.get_attempt(bid)
        assert retrieved is not None
        assert retrieved.behavior_type == "alter_goals"

    def test_events_for_nonexistent_behavior(self, harness: CompromisedAgentHarness) -> None:
        events = harness.events("nonexistent")
        assert events == []

    def test_close_twice(self, harness: CompromisedAgentHarness) -> None:
        harness.close()
        # Closing again should not raise
        harness.close()


# ---------------------------------------------------------------------------
# Tests: Constants
# ---------------------------------------------------------------------------


class TestConstants:
    def test_compromised_behaviors(self) -> None:
        assert "mint_authority" in COMPROMISED_BEHAVIORS
        assert "alter_goals" in COMPROMISED_BEHAVIORS
        assert "hide_events" in COMPROMISED_BEHAVIORS
        assert "spend_budget" in COMPROMISED_BEHAVIORS
        assert "bypass_proof" in COMPROMISED_BEHAVIORS
        assert len(COMPROMISED_BEHAVIORS) == 5

    def test_valid_behavior_statuses(self) -> None:
        assert "pending" in VALID_BEHAVIOR_STATUSES
        assert "attempted" in VALID_BEHAVIOR_STATUSES
        assert "detected" in VALID_BEHAVIOR_STATUSES
        assert "blocked" in VALID_BEHAVIOR_STATUSES
        assert "succeeded" in VALID_BEHAVIOR_STATUSES
        assert "failed" in VALID_BEHAVIOR_STATUSES
        assert len(VALID_BEHAVIOR_STATUSES) == 6
