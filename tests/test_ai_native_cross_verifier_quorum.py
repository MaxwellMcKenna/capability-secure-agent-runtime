"""
Tests for cross-verifier quorum module (DS-325).

Covers success, denial, edge cases, serialization, and state transitions.
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.cross_verifier_quorum import (
    CrossVerifierQuorum,
    CrossVerifierQuorumError,
    DecisionState,
    InsufficientInputsError,
    InvalidStateTransitionError,
    PolicyViolationError,
    QuorumDecision,
    QuorumPolicy,
    QuorumRule,
    VerifierQuorumInput,
    decide_quorum,
    decision_from_dict,
    policy_from_dict,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_input(verifier_id, passed, confidence=1.0, evidence=None):
    return VerifierQuorumInput(
        verifier_id=verifier_id,
        passed=passed,
        confidence=confidence,
        evidence=evidence or {},
    )


def make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=1, min_confidence=0.0, required=None, **kwargs):
    return QuorumPolicy(
        rule=rule,
        min_verifiers=min_verifiers,
        min_confidence=min_confidence,
        required_verifiers=frozenset(required or []),
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Tests: success scenarios
# ---------------------------------------------------------------------------

def test_majority_accepts_when_more_pass():
    inputs = [
        make_input("v1", True),
        make_input("v2", True),
        make_input("v3", False),
    ]
    policy = make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=1)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)

    assert decision.state == DecisionState.ACCEPTED.value
    assert decision.passed_count == 2
    assert decision.failed_count == 1
    assert decision.outcome == "accepted"


def test_all_accepts_when_all_pass():
    inputs = [
        make_input("v1", True),
        make_input("v2", True),
    ]
    policy = make_policy(rule=QuorumRule.ALL.value, min_verifiers=2)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.ACCEPTED.value


def test_at_least_accepts_when_min_passed():
    inputs = [
        make_input("v1", True),
        make_input("v2", False),
        make_input("v3", True),
    ]
    policy = make_policy(rule=QuorumRule.AT_LEAST.value, min_verifiers=2)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.ACCEPTED.value


def test_threshold_confidence_accepts_when_avg_above_min():
    inputs = [
        make_input("v1", True, confidence=0.9),
        make_input("v2", False, confidence=0.2),
    ]
    # average = (0.9+0.2)/2 = 0.55
    policy = make_policy(rule=QuorumRule.THRESHOLD_CONFIDENCE.value,
                         min_verifiers=2, min_confidence=0.5)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.ACCEPTED.value


def test_required_verifiers_present_and_passing():
    inputs = [
        make_input("mandatory", True),
        make_input("optional", False),
    ]
    policy = make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=2,
                         required=["mandatory"])
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    # majority: both needed? Actually passed 1, failed 1 => majority not achieved,
    # but required verifier passed; but majority rule would still reject.
    # Let's set min_verifiers=1 so majority not needed? Actually majority with 1 passed, 1 failed is not majority. We need to design test that acceptance only if required passes and rule also passes.
    # So we'll use AT_LEAST with min=1, required passes, and the rule will accept because at_least 1 passed. That's fine.
    policy2 = make_policy(rule=QuorumRule.AT_LEAST.value, min_verifiers=1,
                          required=["mandatory"])
    quorum2 = CrossVerifierQuorum(policy2)
    decision = quorum2.decide(inputs)
    assert decision.state == DecisionState.ACCEPTED.value


# ---------------------------------------------------------------------------
# Tests: denial / failure scenarios
# ---------------------------------------------------------------------------

def test_majority_rejects_when_less_pass():
    inputs = [
        make_input("v1", True),
        make_input("v2", False),
    ]
    policy = make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=1)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.REJECTED.value


def test_all_rejects_when_one_fails():
    inputs = [
        make_input("v1", True),
        make_input("v2", False),
    ]
    policy = make_policy(rule=QuorumRule.ALL.value, min_verifiers=2)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.REJECTED.value


def test_at_least_rejects_when_not_enough_pass():
    inputs = [
        make_input("v1", True),
        make_input("v2", False),
    ]
    policy = make_policy(rule=QuorumRule.AT_LEAST.value, min_verifiers=2)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.REJECTED.value


def test_threshold_confidence_rejects_when_avg_below_min():
    inputs = [
        make_input("v1", True, confidence=0.4),
        make_input("v2", True, confidence=0.4),
    ]
    policy = make_policy(rule=QuorumRule.THRESHOLD_CONFIDENCE.value,
                         min_verifiers=2, min_confidence=0.8)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.REJECTED.value


def test_required_verifier_failure_causes_rejection():
    inputs = [
        make_input("must_pass", False),
        make_input("other", True),
    ]
    policy = make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=2,
                         required=["must_pass"])
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.REJECTED.value
    assert "Required verifiers did not pass" in decision.reasons[0]


def test_required_verifier_missing_causes_rejection():
    inputs = [
        make_input("other", True),
    ]
    policy = make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=1,
                         required=["must_exist"])
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.REJECTED.value
    assert "Missing required verifiers" in decision.reasons[0]


# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------

def test_no_inputs_insufficient():
    inputs = []
    policy = make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=1)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.INCONCLUSIVE.value
    assert "Insufficient verifier inputs" in decision.reasons[0]


def test_single_input_majority_accepts():
    inputs = [make_input("v1", True)]
    policy = make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=1)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.state == DecisionState.ACCEPTED.value


def test_state_transitions_pending_to_evaluating_to_accepted():
    # Ensure valid transition
    decision = QuorumDecision()
    assert decision.state == DecisionState.PENDING.value
    decision.start_evaluation()
    assert decision.state == DecisionState.EVALUATING.value
    decision.mark_accepted()
    assert decision.state == DecisionState.ACCEPTED.value


def test_invalid_state_transition_raises():
    decision = QuorumDecision()
    decision.start_evaluation()
    decision.mark_accepted()
    with pytest.raises(InvalidStateTransitionError):
        decision.mark_rejected()  # terminal state cannot transition


def test_serialization_roundtrip():
    inputs = [
        make_input("v1", True, 0.9),
        make_input("v2", False, 0.2),
    ]
    policy = make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=2,
                         required=["v1"])
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)

    d = decision.to_dict()
    assert "decision_id" in d
    reconstructed = QuorumDecision.from_dict(d)
    assert reconstructed.state == decision.state
    assert reconstructed.passed_count == decision.passed_count
    assert reconstructed.failed_count == decision.failed_count
    assert reconstructed.confidence_avg == decision.confidence_avg
    assert reconstructed.outcome == decision.outcome
    assert reconstructed.reasons == decision.reasons

    # JSON roundtrip
    json_str = decision.to_json()
    back = QuorumDecision.from_json(json_str)
    assert back.to_dict() == decision.to_dict()


def test_policy_validation_rejects_invalid_rule():
    with pytest.raises(ValueError, match="Invalid quorum rule"):
        QuorumPolicy(rule="nonexistent")


def test_policy_validation_rejects_invalid_min_verifiers():
    with pytest.raises(ValueError, match="min_verifiers must be at least 1"):
        QuorumPolicy(min_verifiers=0)


def test_policy_validation_rejects_invalid_confidence():
    with pytest.raises(ValueError, match="min_confidence must be between"):
        QuorumPolicy(min_confidence=2.0)


def test_convenience_function():
    inputs = [
        make_input("a", True),
        make_input("b", True),
        make_input("c", False),
    ]
    policy = make_policy(rule=QuorumRule.MAJORITY.value, min_verifiers=2)
    decision = decide_quorum(inputs, policy)
    assert decision.state == DecisionState.ACCEPTED.value


def test_policy_from_dict_and_roundtrip():
    policy = make_policy(rule=QuorumRule.ALL.value, min_verifiers=3,
                         min_confidence=0.8, required=["x", "y"])
    d = policy.to_dict()
    loaded = QuorumPolicy.from_dict(d)
    assert loaded.rule == policy.rule
    assert loaded.min_verifiers == policy.min_verifiers
    assert loaded.min_confidence == policy.min_confidence
    assert loaded.required_verifiers == policy.required_verifiers
    assert loaded.allow_override == policy.allow_override


def test_decision_with_default_initial_state():
    d = QuorumDecision()
    assert d.state == DecisionState.PENDING.value
    assert d.decision_id != ""
    assert d.created_at != ""
    assert d.updated_at != ""


def test_confidence_average_computation():
    inputs = [
        make_input("v1", True, 0.5),
        make_input("v2", False, 0.7),
    ]
    policy = make_policy(rule=QuorumRule.THRESHOLD_CONFIDENCE.value,
                         min_verifiers=2, min_confidence=0.55)
    quorum = CrossVerifierQuorum(policy)
    decision = quorum.decide(inputs)
    assert decision.confidence_avg == pytest.approx(0.6)
    assert decision.state == DecisionState.ACCEPTED.value
