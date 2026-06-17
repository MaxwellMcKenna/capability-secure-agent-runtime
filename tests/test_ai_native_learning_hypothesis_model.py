"""Tests for learning_hypothesis_model."""

from datetime import datetime, timedelta, timezone
import json

import pytest

from agent_environment_lab.ai_native.learning_hypothesis_model import (
    InsufficientEvidenceError,
    InvalidTransitionError,
    HypothesisScope,
    HypothesisState,
    LearnedHypothesis,
    MissingAuthorityError,
    create_hypothesis,
)


# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------


@pytest.fixture
def sample_hypothesis() -> LearnedHypothesis:
    return create_hypothesis(
        claim="Tests improve code quality",
        scope=HypothesisScope.LOCAL,
    )


@pytest.fixture
def hypothesis_with_evidence() -> LearnedHypothesis:
    hyp = create_hypothesis(
        claim="Evidence-backed claim",
        scope=HypothesisScope.LOCAL,
    )
    hyp.add_evidence({"source": "test_run_1", "result": "pass"}, authority_ref="tester")
    hyp.add_evidence({"source": "test_run_2", "result": "pass"}, authority_ref="tester")
    hyp.add_counterexample({"source": "test_run_3", "result": "fail"}, authority_ref="reviewer")
    return hyp


# -----------------------------------------------------------------------
# Creation
# -----------------------------------------------------------------------


def test_create_hypothesis_defaults():
    hyp = create_hypothesis(claim="A", scope=HypothesisScope.LOCAL)
    assert hyp.hypothesis_id
    assert hyp.claim == "A"
    assert hyp.scope == HypothesisScope.LOCAL
    assert hyp.state == HypothesisState.PROPOSED
    assert hyp.confidence == 0.0
    assert hyp.evidence == []
    assert hyp.counterexamples == []
    assert hyp.expiry is None
    assert hyp.transitions == []
    assert isinstance(hyp.created_at, datetime)


def test_create_hypothesis_custom():
    now = datetime.now(timezone.utc) + timedelta(days=1)
    hyp = create_hypothesis(
        claim="B",
        scope=HypothesisScope.GLOBAL,
        evidence=[{"k": "v"}],
        counterexamples=[{"k2": "v2"}],
        confidence=0.5,
        expiry=now,
        metadata={"author": "alice"},
        hypothesis_id="custom-id",
    )
    assert hyp.hypothesis_id == "custom-id"
    assert hyp.evidence == [{"k": "v"}]
    assert hyp.counterexamples == [{"k2": "v2"}]
    assert hyp.confidence == 0.5
    assert hyp.expiry == now
    assert hyp.metadata == {"author": "alice"}


# -----------------------------------------------------------------------
# State transitions – success paths
# -----------------------------------------------------------------------


def test_propose_already_proposed_does_nothing(sample_hypothesis):
    # Already PROPOSED; calling propose with authority should not error
    sample_hypothesis.propose(authority_ref="tester")
    assert sample_hypothesis.state == HypothesisState.PROPOSED


def test_start_experiment(sample_hypothesis):
    sample_hypothesis.start_experiment(authority_ref="tester")
    assert sample_hypothesis.state == HypothesisState.EXPERIMENTAL
    assert len(sample_hypothesis.transitions) == 1
    t = sample_hypothesis.transitions[0]
    assert t.from_state == HypothesisState.PROPOSED
    assert t.to_state == HypothesisState.EXPERIMENTAL
    assert t.authority_ref == "tester"


def test_accept(sample_hypothesis):
    sample_hypothesis.start_experiment(authority_ref="tester")
    sample_hypothesis.accept(authority_ref="manager")
    assert sample_hypothesis.state == HypothesisState.ACCEPTED
    assert len(sample_hypothesis.transitions) == 2


def test_reject_from_proposed(sample_hypothesis):
    sample_hypothesis.reject(authority_ref="reviewer")
    assert sample_hypothesis.state == HypothesisState.REJECTED


def test_supersede(sample_hypothesis):
    sample_hypothesis.start_experiment(authority_ref="tester")
    sample_hypothesis.accept(authority_ref="manager")
    sample_hypothesis.supersede(authority_ref="manager", superseding_hypothesis_id="new-1")
    assert sample_hypothesis.state == HypothesisState.SUPERSEDED
    t = sample_hypothesis.transitions[-1]
    assert t.metadata.get("superseded_by") == "new-1"


def test_expiry_automatic_transition():
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    hyp = create_hypothesis(claim="Old", scope=HypothesisScope.LOCAL, expiry=past)
    # start experiment then accept ... but expiry overrides
    hyp.start_experiment(authority_ref="tester")
    assert hyp.state == HypothesisState.EXPERIMENTAL
    assert hyp.check_expiry() is True
    assert hyp.state == HypothesisState.EXPIRED
    # now check_expiry returns False as already expired
    assert hyp.check_expiry() is False


def test_expiry_without_authority_does_not_require_authority():
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    hyp = create_hypothesis(claim="Old", scope=HypothesisScope.LOCAL, expiry=past)
    # Should be able to expire even from proposed without authority
    assert hyp.check_expiry() is True
    assert hyp.state == HypothesisState.EXPIRED


def test_reject_from_experimental(sample_hypothesis):
    hyp = sample_hypothesis
    hyp.start_experiment(authority_ref="tester")
    hyp.reject(authority_ref="reviewer")
    assert hyp.state == HypothesisState.REJECTED


def test_re_accept_from_rejected(sample_hypothesis):
    hyp = sample_hypothesis
    hyp.reject(authority_ref="r")
    hyp.accept(authority_ref="manager")
    assert hyp.state == HypothesisState.ACCEPTED


# -----------------------------------------------------------------------
# State transitions – denied / failure cases
# -----------------------------------------------------------------------


def test_invalid_transition_proposed_to_accepted(sample_hypothesis):
    with pytest.raises(InvalidTransitionError):
        sample_hypothesis.accept(authority_ref="manager")


def test_invalid_transition_accepted_to_experimental(sample_hypothesis):
    hyp = sample_hypothesis
    hyp.start_experiment(authority_ref="tester")
    hyp.accept(authority_ref="manager")
    with pytest.raises(InvalidTransitionError):
        hyp.transition_to(HypothesisState.EXPERIMENTAL, authority_ref="tester")


def test_transition_without_authority_except_expiry(sample_hypothesis):
    with pytest.raises(MissingAuthorityError):
        sample_hypothesis.start_experiment(authority_ref="")
    # but expiry works without authority
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    hyp = create_hypothesis(claim="X", scope=HypothesisScope.LOCAL, expiry=past)
    hyp.check_expiry()  # should not raise
    assert hyp.state == HypothesisState.EXPIRED


def test_supersede_from_proposed_denied(sample_hypothesis):
    with pytest.raises(InvalidTransitionError):
        sample_hypothesis.supersede(authority_ref="manager", superseding_hypothesis_id="x")


# -----------------------------------------------------------------------
# Evidence and counterexamples
# -----------------------------------------------------------------------


def test_add_evidence_updates_timestamp(sample_hypothesis):
    before = sample_hypothesis.updated_at
    sample_hypothesis.add_evidence({"a": 1}, authority_ref="tester")
    assert sample_hypothesis.updated_at > before
    assert len(sample_hypothesis.evidence) == 1


def test_add_counterexample_updates_timestamp(sample_hypothesis):
    before = sample_hypothesis.updated_at
    sample_hypothesis.add_counterexample({"b": 1}, authority_ref="tester")
    assert sample_hypothesis.updated_at > before
    assert len(sample_hypothesis.counterexamples) == 1


def test_add_evidence_without_authority_raises(sample_hypothesis):
    with pytest.raises(MissingAuthorityError):
        sample_hypothesis.add_evidence({"x": 1}, authority_ref="")


def test_add_counterexample_without_authority_raises(sample_hypothesis):
    with pytest.raises(MissingAuthorityError):
        sample_hypothesis.add_counterexample({"x": 1}, authority_ref="")


# -----------------------------------------------------------------------
# Confidence computation
# -----------------------------------------------------------------------


def test_compute_confidence_insufficient_data():
    hyp = create_hypothesis(claim="Empty", scope=HypothesisScope.LOCAL)
    with pytest.raises(InsufficientEvidenceError):
        hyp.compute_confidence()


def test_confidence_default_ratio(hypothesis_with_evidence):
    hyp = hypothesis_with_evidence
    # default fn: len(e) / (len(e) + len(ce) + 1)
    expected = 2.0 / (2 + 1 + 1)  # = 2/4 = 0.5
    assert hyp.compute_confidence() == pytest.approx(expected)


def test_update_confidence_sets_field(hypothesis_with_evidence):
    hyp = hypothesis_with_evidence
    hyp.update_confidence()
    assert hyp.confidence == pytest.approx(0.5)
    assert hyp.confidence > 0.0


def test_confidence_custom_fn():
    evidence = [{"passed": True}]
    counterexamples = []
    hyp = create_hypothesis(claim="C", scope=HypothesisScope.LOCAL, evidence=evidence)
    # custom fn that always returns 0.9
    result = hyp.compute_confidence(confidence_fn=lambda e, ce: 0.9)
    assert result == 0.9


def test_confidence_all_counterexamples():
    hyp = create_hypothesis(
        claim="counterheavy",
        scope=HypothesisScope.LOCAL,
        counterexamples=[{"fail": True}, {"fail": True}],
    )
    # e=0, ce=2 => 0/(0+2+1) = 0.0
    assert hyp.compute_confidence() == 0.0


# -----------------------------------------------------------------------
# Expiry checks
# -----------------------------------------------------------------------


def test_expiry_check_without_expiry(sample_hypothesis):
    assert sample_hypothesis.is_expired() is False
    assert sample_hypothesis.check_expiry() is False


def test_expiry_check_future(sample_hypothesis):
    sample_hypothesis.expiry = datetime.now(timezone.utc) + timedelta(days=365)
    assert sample_hypothesis.is_expired() is False
    assert sample_hypothesis.check_expiry() is False


def test_expiry_past_with_no_transition_if_already_expired():
    past = datetime.now(timezone.utc) - timedelta(hours=1)
    hyp = create_hypothesis(claim="Old", scope=HypothesisScope.LOCAL, expiry=past)
    assert hyp.check_expiry() is True
    assert hyp.state == HypothesisState.EXPIRED
    assert hyp.check_expiry() is False
    assert len(hyp.transitions) == 1  # only the first expiry recorded


# -----------------------------------------------------------------------
# Serialization round-trip
# -----------------------------------------------------------------------


def test_serialization_round_trip(sample_hypothesis):
    sample_hypothesis.add_evidence({"src": "t"}, authority_ref="a")
    sample_hypothesis.add_counterexample({"src": "f"}, authority_ref="a")
    sample_hypothesis.start_experiment(authority_ref="a")
    sample_hypothesis.accept(authority_ref="m")
    sample_hypothesis.expiry = datetime.now(timezone.utc) + timedelta(days=10)
    sample_hypothesis.metadata["note"] = "important"

    d = sample_hypothesis.to_dict()
    restored = LearnedHypothesis.from_dict(d)

    assert restored.hypothesis_id == sample_hypothesis.hypothesis_id
    assert restored.claim == sample_hypothesis.claim
    assert restored.scope == sample_hypothesis.scope
    assert restored.evidence == sample_hypothesis.evidence
    assert restored.counterexamples == sample_hypothesis.counterexamples
    assert restored.confidence == sample_hypothesis.confidence
    assert restored.expiry == sample_hypothesis.expiry
    assert restored.state == sample_hypothesis.state
    assert restored.metadata == sample_hypothesis.metadata
    assert len(restored.transitions) == len(sample_hypothesis.transitions)
    for orig, copy in zip(sample_hypothesis.transitions, restored.transitions):
        assert copy.transition_id == orig.transition_id
        assert copy.from_state == orig.from_state
        assert copy.to_state == orig.to_state
        assert copy.authority_ref == orig.authority_ref
        assert copy.metadata == orig.metadata


def test_serialization_json_round_trip_stable():
    hyp = create_hypothesis(
        claim="json-safe",
        scope=HypothesisScope.GLOBAL,
        evidence=[{"k": "v"}],
        counterexamples=[{"k": "v"}],
        metadata={"author": "bot"},
    )
    hyp2 = LearnedHypothesis.from_dict(hyp.to_dict())
    assert hyp2.to_dict() == hyp.to_dict()


# -----------------------------------------------------------------------
# Edge cases
# -----------------------------------------------------------------------


def test_empty_evidence_and_counterexamples_round_trip():
    hyp = create_hypothesis(claim="NoData", scope=HypothesisScope.SESSION)
    d = hyp.to_dict()
    restored = LearnedHypothesis.from_dict(d)
    assert restored.evidence == []
    assert restored.counterexamples == []


def test_expiry_none_in_dict():
    hyp = create_hypothesis(claim="NoExpiry", scope=HypothesisScope.LOCAL)
    d = hyp.to_dict()
    assert d["expiry"] is None
    restored = LearnedHypothesis.from_dict(d)
    assert restored.expiry is None


def test_propose_requires_authority_when_initial():
    # propose with empty authority on a fresh hypothesis is allowed but
    # should still enforce. Our propose implementation just checks authority
    # but doesn't change state; it checks that authority is non-empty.
    hyp = create_hypothesis(claim="C", scope=HypothesisScope.LOCAL)
    with pytest.raises(MissingAuthorityError):
        hyp.propose(authority_ref="")


def test_transition_history_grows():
    hyp = create_hypothesis(claim="Multi", scope=HypothesisScope.LOCAL)
    hyp.start_experiment(authority_ref="a")
    hyp.accept(authority_ref="b")
    hyp.supersede(authority_ref="b", superseding_hypothesis_id="x")
    assert len(hyp.transitions) == 3
    # Expiry from superseded
    hyp.expiry = datetime.now(timezone.utc) - timedelta(hours=1)
    assert hyp.check_expiry() is True
    assert len(hyp.transitions) == 4


def test_supersede_metadata():
    hyp = create_hypothesis(claim="Old", scope=HypothesisScope.LOCAL)
    hyp.start_experiment(authority_ref="a")
    hyp.accept(authority_ref="b")
    hyp.supersede(authority_ref="b", superseding_hypothesis_id="new-42")
    t = hyp.transitions[-1]
    assert t.metadata.get("superseded_by") == "new-42"


def test_custom_confidence_fn_with_insufficient_data_raises():
    hyp = create_hypothesis(claim="X", scope=HypothesisScope.LOCAL)
    # custom fn that doesn't handle empty raises
    with pytest.raises(ValueError):
        hyp.compute_confidence(confidence_fn=lambda e, ce: e[0] / (e[0] + ce[0]))
    # but the default function raises it's own InsufficientEvidenceError
    with pytest.raises(InsufficientEvidenceError):
        hyp.compute_confidence()
