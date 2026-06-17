"""
Tests for improvement ROI accounting module.

Covers success, denial/failure, serialization, and edge cases.
"""

import json
import uuid
import pytest

from agent_environment_lab.ai_native.improvement_roi_accounting import (
    ImprovementROIMeasurement,
    ImprovementROIEngine,
    ImprovementROIStore,
    ROIAuthorization,
    compute_net_roi,
    AuthorizationDeniedError,
    InvalidStateTransitionError,
    InvalidROIMeasurementError,
    ROIState,
    _now_iso,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _valid_auth() -> ROIAuthorization:
    return ROIAuthorization(
        authority_ref="ai://principal/test",
        proof_ref="ai://proof/test",
    )


def _valid_measurement(**overrides) -> ImprovementROIMeasurement:
    """Create a valid measurement with typical values, overridable."""
    defaults = {
        "improvement_type": "instrument_promotion",
        "value_estimate": 100.0,
        "compute_cost": 10.0,
        "proof_cost": 5.0,
        "human_attention_cost": 2.0,
        "failure_risk": 0.1,
        "rollback_risk": 0.05,
    }
    defaults.update(overrides)
    return ImprovementROIMeasurement(**defaults)


# ---------------------------------------------------------------------------
# compute_net_roi
# ---------------------------------------------------------------------------


def test_compute_net_roi_positive():
    m = _valid_measurement()
    roi = compute_net_roi(m)
    # manually: 100 - (10+5+2) - 100*0.1*1 - 100*0.05*1 = 100 - 17 - 10 - 5 = 68
    assert roi == 68.0


def test_compute_net_roi_negative():
    m = _valid_measurement(value_estimate=10, compute_cost=20)
    roi = compute_net_roi(m)
    assert roi < 0


def test_compute_net_roi_zero_value():
    m = _valid_measurement(value_estimate=0)
    roi = compute_net_roi(m)
    assert roi == -17.0


def test_compute_net_roi_no_costs():
    m = _valid_measurement(
        compute_cost=0, proof_cost=0, human_attention_cost=0,
        failure_risk=0, rollback_risk=0,
    )
    roi = compute_net_roi(m)
    assert roi == 100.0


# ---------------------------------------------------------------------------
# Authorization validation
# ---------------------------------------------------------------------------


def test_authorization_without_authority_raises():
    with pytest.raises(ValueError, match="authority_ref is required"):
        ROIAuthorization(authority_ref="")


def test_authorization_invalid_ref_raises():
    with pytest.raises(ValueError, match="not a valid ai:// reference"):
        ROIAuthorization(authority_ref="bad_ref")


def test_authorization_optional_refs_validated():
    with pytest.raises(ValueError, match="not a valid ai:// reference"):
        ROIAuthorization(authority_ref="ai://principal/test", proof_ref="bad")


# ---------------------------------------------------------------------------
# Engine evaluation – success
# ---------------------------------------------------------------------------


def test_engine_evaluate_approves_positive_roi():
    engine = ImprovementROIEngine()
    m = _valid_measurement()
    auth = _valid_auth()
    result = engine.evaluate(m, auth)
    assert result.state == ROIState.APPROVED.value
    assert result.net_roi > 0
    assert result.authority_ref == auth.authority_ref


def test_engine_evaluate_rejects_negative_roi():
    engine = ImprovementROIEngine()
    m = _valid_measurement(value_estimate=1.0, compute_cost=10.0)
    auth = _valid_auth()
    result = engine.evaluate(m, auth)
    assert result.state == ROIState.REJECTED.value
    assert result.net_roi < 0


# ---------------------------------------------------------------------------
# Engine evaluation – authorization failures
# ---------------------------------------------------------------------------


def test_engine_requires_proof_when_costs_present():
    engine = ImprovementROIEngine()
    m = _valid_measurement()
    auth = ROIAuthorization(authority_ref="ai://principal/test")  # no proof
    with pytest.raises(AuthorizationDeniedError, match="proof_ref or capability_ref is required"):
        engine.evaluate(m, auth)


def test_engine_requires_proof_when_value_positive():
    engine = ImprovementROIEngine()
    m = _valid_measurement(value_estimate=1.0)
    auth = ROIAuthorization(authority_ref="ai://principal/test")
    with pytest.raises(AuthorizationDeniedError, match="proof_ref or capability_ref is required"):
        engine.evaluate(m, auth)


def test_engine_allows_without_proof_if_no_costs():
    engine = ImprovementROIEngine()
    m = _valid_measurement(
        value_estimate=0, compute_cost=0, proof_cost=0,
        human_attention_cost=0, failure_risk=0, rollback_risk=0,
    )
    auth = ROIAuthorization(authority_ref="ai://principal/test")
    result = engine.evaluate(m, auth)
    assert result.state == ROIState.APPROVED.value  # net_roi 0 considered approved


def test_engine_authority_provider_denies():
    def deny(measurement, auth):
        return False
    engine = ImprovementROIEngine(authority_provider=deny)
    m = _valid_measurement()
    auth = _valid_auth()
    with pytest.raises(AuthorizationDeniedError, match="external authority provider denied"):
        engine.evaluate(m, auth)
    assert m.state == ROIState.FAILED.value


def test_engine_authority_provider_allows():
    def allow(measurement, auth):
        return True
    engine = ImprovementROIEngine(authority_provider=allow)
    m = _valid_measurement()
    auth = _valid_auth()
    result = engine.evaluate(m, auth)
    assert result.state == ROIState.APPROVED.value


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------


def test_valid_transitions():
    m = _valid_measurement()
    m.transition_to(ROIState.EVALUATING)
    assert m.state == ROIState.EVALUATING.value
    m.transition_to(ROIState.APPROVED)
    assert m.state == ROIState.APPROVED.value


def test_invalid_transition_raises():
    m = _valid_measurement()
    m.transition_to(ROIState.EVALUATING)
    m.transition_to(ROIState.APPROVED)
    with pytest.raises(InvalidStateTransitionError):
        m.transition_to(ROIState.REJECTED)


def test_evaluate_must_be_pending():
    engine = ImprovementROIEngine()
    m = _valid_measurement()
    m.transition_to(ROIState.EVALUATING)
    with pytest.raises(InvalidROIMeasurementError, match="must be PENDING"):
        engine.evaluate(m, _valid_auth())


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


def test_store_save_and_retrieve():
    store = ImprovementROIStore()
    m = _valid_measurement()
    store.save(m)
    retrieved = store.get(m.improvement_id)
    assert retrieved.improvement_id == m.improvement_id
    assert retrieved.net_roi == m.net_roi


def test_store_list_by_state():
    store = ImprovementROIStore()
    m1 = _valid_measurement()
    m1.transition_to(ROIState.APPROVED)
    m2 = _valid_measurement(improvement_id=str(uuid.uuid4()))
    m2.transition_to(ROIState.FAILED)
    store.save(m1)
    store.save(m2)
    approved = store.list_by_state(ROIState.APPROVED.value)
    failed = store.list_by_state(ROIState.FAILED.value)
    assert len(approved) == 1
    assert approved[0].improvement_id == m1.improvement_id
    assert len(failed) == 1


def test_store_remove():
    store = ImprovementROIStore()
    m = _valid_measurement()
    store.save(m)
    assert store.remove(m.improvement_id) is True
    with pytest.raises(KeyError):
        store.get(m.improvement_id)
    assert store.remove("nonexistent") is False


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_to_dict_and_from_dict():
    m = _valid_measurement(net_roi=68.0, state=ROIState.APPROVED.value)
    d = m.to_dict()
    d["custom"] = "extra_field"  # ensure from_dict ignores unknown
    m2 = ImprovementROIMeasurement.from_dict(d)
    assert m2.improvement_id == m.improvement_id
    assert m2.improvement_type == m.improvement_type
    assert m2.value_estimate == m.value_estimate
    assert m2.net_roi == m.net_roi
    assert m2.state == m.state
    assert m2.authority_ref == m.authority_ref
    assert m2.metadata == m.metadata


def test_serialization_edge_risk_clamping():
    m = ImprovementROIMeasurement(
        improvement_type="test",
        value_estimate=100,
        failure_risk=1.5,
        rollback_risk=-0.2,
    )
    assert m.failure_risk == 1.0
    assert m.rollback_risk == 0.0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_compute_net_roi_negative_value():
    m = _valid_measurement(value_estimate=-10)
    roi = compute_net_roi(m)
    assert roi < 0


def test_compute_net_roi_high_risk_eats_value():
    m = _valid_measurement(failure_risk=1.0, rollback_risk=1.0)
    roi = compute_net_roi(m)
    assert roi <= 0
