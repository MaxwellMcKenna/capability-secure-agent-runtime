"""Tests for adapter_risk_classifier."""

import json
import pytest
from agent_environment_lab.ai_native.adapter_risk_classifier import (
    AffordanceRiskClassifier,
    AffordanceRiskProfile,
    InvalidAffordanceError,
    InvalidStateTransitionError,
    ClassificationNotFoundError,
    ProofRejectedError,
    OldworldAffordance,
    VALID_AFFORDANCE_KINDS,
    VALID_CLASSIFICATION_STATES,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _valid_affordance(**overrides) -> OldworldAffordance:
    defaults = {
        "affordance_id": "fs-read",
        "kind": "filesystem",
        "description": "Read files",
        "authority_level": "low",
        "reversible": True,
        "privacy_sensitivity": "medium",
        "cost_model": {"estimated_cost": 0.1},
        "nondeterminism": "deterministic",
        "proof_difficulty": "easy",
    }
    defaults.update(overrides)
    return OldworldAffordance(**defaults)


def _always_pass_verifier(profile: AffordanceRiskProfile, proof: dict) -> bool:
    return True


def _always_fail_verifier(profile: AffordanceRiskProfile, proof: dict) -> bool:
    return False


# ---------------------------------------------------------------------------
# Construction and validation
# ---------------------------------------------------------------------------


def test_oldworld_affordance_valid():
    aff = _valid_affordance()
    assert aff.kind in VALID_AFFORDANCE_KINDS


def test_oldworld_affordance_invalid_kind_raises():
    with pytest.raises(InvalidAffordanceError):
        OldworldAffordance(
            affordance_id="x",
            kind="bogus",
            description="",
            authority_level="low",
            reversible=True,
            privacy_sensitivity="none",
            nondeterminism="deterministic",
            proof_difficulty="easy",
        )


def test_oldworld_affordance_invalid_authority_raises():
    with pytest.raises(InvalidAffordanceError):
        OldworldAffordance(
            affordance_id="x",
            kind="command",
            description="",
            authority_level="super",
            reversible=True,
            privacy_sensitivity="none",
            nondeterminism="deterministic",
            proof_difficulty="easy",
        )


def test_affordance_risk_profile_auto_id():
    profile = AffordanceRiskProfile(
        classification_id="",
        affordance_id="abc",
        authority_risk=0.5,
        reversibility_risk=0.5,
        privacy_risk=0.5,
        cost_risk=0.5,
        nondeterminism_risk=0.5,
        proof_risk=0.5,
        overall_risk=0.5,
    )
    assert profile.classification_id
    assert profile.risk_level == "medium"


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def test_score_low_risk_affordance():
    classifier = AffordanceRiskClassifier()
    aff = _valid_affordance()
    profile = classifier.classify(aff)
    assert profile.state == "scored"
    # All risks should be relatively low
    assert profile.authority_risk <= 0.2
    assert profile.reversibility_risk <= 0.2
    assert profile.privacy_risk == 0.5  # medium
    assert profile.cost_risk <= 0.2
    assert profile.nondeterminism_risk == 0.0
    assert profile.proof_risk <= 0.2
    assert profile.risk_level == "low"
    assert profile.overall_risk < 0.4


def test_score_high_risk_affordance():
    classifier = AffordanceRiskClassifier()
    aff = _valid_affordance(
        authority_level="critical",
        reversible=False,
        privacy_sensitivity="critical",
        cost_model={"estimated_cost": 5000},
        nondeterminism="highly_variable",
        proof_difficulty="impossible",
    )
    profile = classifier.classify(aff)
    assert profile.risk_level == "critical"
    assert profile.overall_risk > 0.8
    assert profile.authority_risk == 1.0
    assert profile.reversibility_risk == 0.9
    assert profile.privacy_risk == 1.0
    assert profile.cost_risk == 1.0
    assert profile.nondeterminism_risk == 1.0
    assert profile.proof_risk == 1.0


def test_score_unknown_cost_defaults():
    classifier = AffordanceRiskClassifier()
    aff = _valid_affordance(cost_model={})
    profile = classifier.classify(aff)
    assert 0.2 <= profile.cost_risk <= 0.4  # default 0.3


# ---------------------------------------------------------------------------
# State transitions – success path
# ---------------------------------------------------------------------------


def test_approve_from_scored():
    classifier = AffordanceRiskClassifier(verifier=_always_pass_verifier)
    aff = _valid_affordance()
    profile = classifier.classify(aff)
    approved = classifier.approve(profile.classification_id, proof={"ok": True})
    assert approved.state == "approved"


def test_reject_from_scored():
    classifier = AffordanceRiskClassifier()
    aff = _valid_affordance()
    profile = classifier.classify(aff)
    rejected = classifier.reject(profile.classification_id, reason="too risky")
    assert rejected.state == "rejected"
    assert rejected.metadata["rejection_reason"] == "too risky"


# ---------------------------------------------------------------------------
# State transitions – failure / denial
# ---------------------------------------------------------------------------


def test_approve_already_approved_raises():
    classifier = AffordanceRiskClassifier(verifier=_always_pass_verifier)
    aff = _valid_affordance()
    profile = classifier.classify(aff)
    classifier.approve(profile.classification_id, proof={"ok": True})
    with pytest.raises(InvalidStateTransitionError):
        classifier.approve(profile.classification_id, proof={"ok": True})


def test_reject_already_approved_raises():
    classifier = AffordanceRiskClassifier(verifier=_always_pass_verifier)
    aff = _valid_affordance()
    profile = classifier.classify(aff)
    classifier.approve(profile.classification_id, proof={"ok": True})
    with pytest.raises(InvalidStateTransitionError):
        classifier.reject(profile.classification_id, reason="oops")


def test_approve_unknown_classification_raises():
    classifier = AffordanceRiskClassifier()
    with pytest.raises(ClassificationNotFoundError):
        classifier.approve("nonexistent", proof={"ok": True})


def test_proof_rejected():
    classifier = AffordanceRiskClassifier(verifier=_always_fail_verifier)
    aff = _valid_affordance()
    profile = classifier.classify(aff)
    with pytest.raises(ProofRejectedError):
        classifier.approve(profile.classification_id, proof={"bad": True})


def test_reject_with_proof_failure():
    classifier = AffordanceRiskClassifier(verifier=_always_fail_verifier)
    aff = _valid_affordance()
    profile = classifier.classify(aff)
    with pytest.raises(ProofRejectedError):
        classifier.reject(
            profile.classification_id, reason="bad", proof={"bad": True}
        )


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_profile_to_dict_and_back():
    classifier = AffordanceRiskClassifier()
    aff = _valid_affordance()
    profile = classifier.classify(aff)
    d = profile.to_dict()
    # Ensure JSON serializable
    json.dumps(d)
    restored = AffordanceRiskProfile.from_dict(d)
    assert restored.classification_id == profile.classification_id
    assert restored.affordance_id == profile.affordance_id
    assert restored.authority_risk == profile.authority_risk
    assert restored.state == "scored"


# ---------------------------------------------------------------------------
# Edge case – extreme values, missing fields
# ---------------------------------------------------------------------------


def test_edge_cost_zero_and_empty_description():
    classifier = AffordanceRiskClassifier()
    aff = OldworldAffordance(
        affordance_id="edge1",
        kind="browser",
        description="",
        authority_level="low",
        reversible=True,
        privacy_sensitivity="none",
        cost_model={"estimated_cost": 0.0},
        nondeterminism="deterministic",
        proof_difficulty="easy",
    )
    profile = classifier.classify(aff)
    # cost should be low
    assert profile.cost_risk <= 0.2
    assert profile.risk_level == "low"


def test_edge_max_risk_beyond_1_clipped():
    # Ensure all risk values are clipped to at most 1.0
    profile = AffordanceRiskProfile(
        classification_id="edge-clip",
        affordance_id="x",
        authority_risk=999,
        reversibility_risk=999,
        privacy_risk=999,
        cost_risk=999,
        nondeterminism_risk=999,
        proof_risk=999,
        overall_risk=999,
    )
    assert profile.authority_risk == 1.0
    assert profile.overall_risk == 1.0
    assert profile.risk_level == "critical"


def test_classifier_weights_impact():
    custom_weights = {
        "authority": 0.0,
        "reversibility": 0.0,
        "privacy": 0.0,
        "cost": 0.5,
        "nondeterminism": 0.0,
        "proof": 0.5,
    }
    classifier = AffordanceRiskClassifier(weights=custom_weights)
    aff = _valid_affordance(
        authority_level="critical",  # high but weight 0
        cost_model={"estimated_cost": 10000},  # high + weight 0.5
        proof_difficulty="impossible",  # high + weight 0.5
    )
    profile = classifier.classify(aff)
    # overall should be dominated by cost and proof
    assert profile.cost_risk == 1.0
    assert profile.proof_risk == 1.0
    assert profile.overall_risk == 1.0  # both are 1.0
    # authority should be ignored
    assert profile.authority_risk == 1.0  # scoring still happens, but overall not affected
    # verify that overall is near (cost_weight*cost_risk + proof_weight*proof_risk) / (0.5+0.5) = 1.0
    assert 0.99 <= profile.overall_risk <= 1.01
