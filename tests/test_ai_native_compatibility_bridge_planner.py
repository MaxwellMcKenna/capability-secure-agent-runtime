"""
Tests for the compatibility bridge planner module.
"""

import uuid
from copy import deepcopy

import pytest

from agent_environment_lab.ai_native.compatibility_bridge_planner import (
    BridgePlannerError,
    BridgeStateError,
    InvalidBridgeStatusError,
    AuthorizationError,
    PolicyRequiredError,
    ProtocolSpec,
    BridgePlan,
    plan_bridge,
    CAP_PLAN_BRIDGE,
    CAP_SUBMIT_FOR_REVIEW,
    CAP_APPROVE,
    CAP_REJECT,
)
from agent_environment_lab.ai_native.reference_adapter_interface import (
    PolicyInput,
)


# -------------------------------------------------------------------
# Fixtures
# -------------------------------------------------------------------

@pytest.fixture
def basic_policy() -> PolicyInput:
    """Policy with the planning capability."""
    return PolicyInput(capabilities=(CAP_PLAN_BRIDGE,))


@pytest.fixture
def full_policy() -> PolicyInput:
    """Policy with all bridge-related capabilities."""
    return PolicyInput(
        capabilities=(
            CAP_PLAN_BRIDGE,
            CAP_SUBMIT_FOR_REVIEW,
            CAP_APPROVE,
            CAP_REJECT,
        )
    )


@pytest.fixture
def source_spec() -> ProtocolSpec:
    return ProtocolSpec(
        protocol_name="agent_port",
        version="2.1.0",
        required_capabilities=frozenset({"capsule.transfer", "mesh.route"}),
        required_verifiers=frozenset({"verifier.signature"}),
    )


@pytest.fixture
def compatible_target() -> ProtocolSpec:
    return ProtocolSpec(
        protocol_name="agent_port",
        version="2.1.0",
        required_capabilities=frozenset({"capsule.transfer", "mesh.route"}),
        required_verifiers=frozenset({"verifier.signature"}),
    )


@pytest.fixture
def slightly_different_target() -> ProtocolSpec:
    return ProtocolSpec(
        protocol_name="agent_port",
        version="2.2.0",
        required_capabilities=frozenset({"capsule.transfer", "mesh.route"}),
        required_verifiers=frozenset({"verifier.signature"}),
    )


@pytest.fixture
def missing_cap_target() -> ProtocolSpec:
    return ProtocolSpec(
        protocol_name="agent_port",
        version="2.0.0",
        required_capabilities=frozenset({"capsule.transfer"}),
        required_verifiers=frozenset({"verifier.signature"}),
    )


@pytest.fixture
def major_break_target() -> ProtocolSpec:
    return ProtocolSpec(
        protocol_name="agent_port",
        version="1.0.0",
        required_capabilities=frozenset({}),
        required_verifiers=frozenset({}),
    )


# -------------------------------------------------------------------
# ProtocolSpec tests
# -------------------------------------------------------------------

def test_protocol_spec_creation():
    spec = ProtocolSpec("test", "1.0")
    assert spec.protocol_name == "test"
    assert spec.version == "1.0"
    assert spec.required_capabilities == frozenset()
    assert spec.required_verifiers == frozenset()
    assert spec.metadata == {}


def test_protocol_spec_roundtrip():
    spec = ProtocolSpec(
        "demo",
        "3.5",
        required_capabilities=frozenset({"a", "b"}),
        required_verifiers=frozenset({"v1"}),
        metadata={"note": "test"},
    )
    d = spec.to_dict()
    restored = ProtocolSpec.from_dict(d)
    assert restored == spec


# -------------------------------------------------------------------
# BridgePlan creation (plan_bridge)
# -------------------------------------------------------------------

def test_plan_bridge_success(basic_policy, source_spec, compatible_target):
    plan = plan_bridge(source_spec, compatible_target, basic_policy)
    assert plan.status == "DRAFT"
    assert plan.source == source_spec
    assert plan.target == compatible_target
    assert plan.risk_score == 0.0
    assert plan.risk_reasons == []
    assert "Run compatibility test suite" in plan.migration_steps[0]
    # required capabilities should be union of both
    assert plan.required_capabilities == (
        source_spec.required_capabilities | compatible_target.required_capabilities
    )


def test_plan_bridge_detects_missing_cap(basic_policy, source_spec, missing_cap_target):
    plan = plan_bridge(source_spec, missing_cap_target, basic_policy)
    assert plan.risk_score > 0.0
    reasons = plan.risk_reasons
    assert any("missing capabilities" in r.lower() for r in reasons)
    assert any("mesh.route" in r for r in reasons)


def test_plan_bridge_detects_version_break(basic_policy, source_spec, major_break_target):
    plan = plan_bridge(source_spec, major_break_target, basic_policy)
    assert plan.risk_score >= 0.5, f"expected high risk, got {plan.risk_score}"
    assert any("major version" in r.lower() for r in plan.risk_reasons)
    assert any("missing capabilities" in r.lower() for r in plan.risk_reasons)
    assert any("missing verifiers" in r.lower() for r in plan.risk_reasons)


def test_plan_bridge_risk_score_capped(basic_policy, source_spec, major_break_target):
    plan = plan_bridge(source_spec, major_break_target, basic_policy)
    assert 0.0 <= plan.risk_score <= 1.0


def test_plan_bridge_generates_migration_steps(basic_policy, source_spec, missing_cap_target):
    plan = plan_bridge(source_spec, missing_cap_target, basic_policy)
    steps = plan.migration_steps
    assert any("bridge capability: mesh.route" in s for s in steps)
    assert any("compatibility test suite" in s for s in steps)


# -------------------------------------------------------------------
# Policy enforcement
# -------------------------------------------------------------------

def test_plan_bridge_requires_policy_input(source_spec, compatible_target):
    with pytest.raises(PolicyRequiredError):
        plan_bridge(source_spec, compatible_target, None)


def test_plan_bridge_requires_correct_capability(source_spec, compatible_target):
    policy = PolicyInput(capabilities=("wrong",))
    with pytest.raises(AuthorizationError):
        plan_bridge(source_spec, compatible_target, policy)


# -------------------------------------------------------------------
# State transitions
# -------------------------------------------------------------------

def test_draft_to_review_and_reject(full_policy, source_spec, compatible_target):
    plan = plan_bridge(source_spec, compatible_target, full_policy)
    assert plan.status == "DRAFT"
    plan.submit_for_review(full_policy)
    assert plan.status == "REVIEW"
    plan.reject(full_policy)
    assert plan.status == "REJECTED"


def test_draft_to_review_and_approve(full_policy, source_spec, compatible_target):
    plan = plan_bridge(source_spec, compatible_target, full_policy)
    plan.submit_for_review(full_policy)
    plan.approve(full_policy)
    assert plan.status == "APPROVED"


def test_submit_invalid_state_raises(full_policy, source_spec, compatible_target):
    plan = plan_bridge(source_spec, compatible_target, full_policy)
    plan.submit_for_review(full_policy)
    plan.approve(full_policy)
    with pytest.raises(BridgeStateError):
        plan.submit_for_review(full_policy)  # already APPROVED


def test_approve_from_draft_raises(full_policy, source_spec, compatible_target):
    plan = plan_bridge(source_spec, compatible_target, full_policy)
    with pytest.raises(BridgeStateError):
        plan.approve(full_policy)


def test_reject_from_draft_raises(full_policy, source_spec, compatible_target):
    plan = plan_bridge(source_spec, compatible_target, full_policy)
    with pytest.raises(BridgeStateError):
        plan.reject(full_policy)


def test_submit_requires_capability(basic_policy, source_spec, compatible_target):
    plan = plan_bridge(source_spec, compatible_target, basic_policy)
    # basic_policy lacks CAP_SUBMIT_FOR_REVIEW
    with pytest.raises(AuthorizationError):
        plan.submit_for_review(basic_policy)


def test_approve_requires_capability(basic_policy, source_spec, compatible_target, full_policy):
    plan = plan_bridge(source_spec, compatible_target, full_policy)
    plan.submit_for_review(full_policy)
    with pytest.raises(AuthorizationError):
        plan.approve(basic_policy)  # no approve capability


def test_reject_requires_capability(basic_policy, source_spec, compatible_target, full_policy):
    plan = plan_bridge(source_spec, compatible_target, full_policy)
    plan.submit_for_review(full_policy)
    with pytest.raises(AuthorizationError):
        plan.reject(basic_policy)  # no reject capability


# -------------------------------------------------------------------
# Serialization (BridgePlan)
# -------------------------------------------------------------------

def test_bridge_plan_serialization_roundtrip(full_policy, source_spec, missing_cap_target):
    plan = plan_bridge(source_spec, missing_cap_target, full_policy)
    plan.submit_for_review(full_policy)
    plan.approve(full_policy)
    d = plan.to_dict()
    restored = BridgePlan.from_dict(d)
    assert restored.plan_id == plan.plan_id
    assert restored.source == plan.source
    assert restored.target == plan.target
    assert restored.status == plan.status
    assert restored.risk_score == plan.risk_score
    assert restored.risk_reasons == plan.risk_reasons
    assert restored.migration_steps == plan.migration_steps
    assert restored.required_capabilities == plan.required_capabilities
    assert restored.required_verifiers == plan.required_verifiers


def test_bridge_plan_from_dict_invalid_status_raises():
    with pytest.raises(InvalidBridgeStatusError):
        BridgePlan.from_dict({
            "plan_id": "x",
            "source": {
                "protocol_name": "a",
                "version": "1.0",
                "required_capabilities": [],
                "required_verifiers": [],
                "metadata": {},
            },
            "target": {
                "protocol_name": "a",
                "version": "1.0",
                "required_capabilities": [],
                "required_verifiers": [],
                "metadata": {},
            },
            "status": "INVALID",
        })


# -------------------------------------------------------------------
# Edge cases
# -------------------------------------------------------------------

def test_identical_specs_zero_risk(basic_policy, source_spec):
    plan = plan_bridge(source_spec, source_spec, basic_policy)
    assert plan.risk_score == 0.0
    assert plan.migration_steps  # still includes generic steps


def test_version_parsing_failure_increases_risk(basic_policy):
    src = ProtocolSpec("a", "x.y.z")
    tgt = ProtocolSpec("a", "1.2.3")
    plan = plan_bridge(src, tgt, basic_policy)
    assert plan.risk_score > 0.0
    assert any("could not be parsed" in r.lower() for r in plan.risk_reasons)


def test_empty_caps_and_verifiers(basic_policy):
    src = ProtocolSpec("x", "1.0")
    tgt = ProtocolSpec("x", "1.1")
    plan = plan_bridge(src, tgt, basic_policy)
    assert plan.risk_score == 0.0  # only minor difference
    assert "minor version difference" in plan.risk_reasons[0].lower() if plan.risk_reasons else True


def test_plan_bridge_deterministic(basic_policy, source_spec, missing_cap_target):
    plan1 = plan_bridge(source_spec, missing_cap_target, basic_policy)
    plan2 = plan_bridge(source_spec, missing_cap_target, basic_policy)
    # plan_id will differ, but risk and steps should be equal
    assert plan1.risk_score == plan2.risk_score
    assert plan1.risk_reasons == plan2.risk_reasons
    assert plan1.migration_steps == plan2.migration_steps
    assert plan1.required_capabilities == plan2.required_capabilities
    assert plan1.required_verifiers == plan2.required_verifiers
