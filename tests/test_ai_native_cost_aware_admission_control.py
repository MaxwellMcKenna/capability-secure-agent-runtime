"""
Tests for cost-aware admission control.

Covers:
- Successful admission (ADMIT)
- Denial due to risk
- Denial due to cost
- Denial due to model calls
- Denial due to wall time
- Deferral due to attention
- Split suggestion
- Route suggestion
- admit_only() mode
- Serialization round-trips
- Integration with ResourceAllocator budgets
- Integration with CausalLedger
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.cost_aware_admission_control import (
    AdmissionControlError,
    AdmissionDecision,
    AdmissionRequest,
    AdmissionResult,
    AdmissionThresholds,
    CostAwareAdmissionController,
    InvalidDecisionError,
    admission_request_from_dict,
    admission_request_to_dict,
    admission_result_from_dict,
    admission_result_to_dict,
)
from agent_environment_lab.ai_native.cost_model import CostEstimate, RiskEstimate
from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    BudgetExhaustedError,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def low_risk_request() -> AdmissionRequest:
    """A low-risk, low-cost request that should be admitted."""
    return AdmissionRequest(
        request_id="req-001",
        intent_id="intent-001",
        actor_id="agent-1",
        goal="Summarize document",
        estimated_cost=CostEstimate(total_cost=5.0, currency="credits"),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=1.0,
        required_wall_time_seconds=10.0,
        required_attention=0.0,
        priority=5,
    )


@pytest.fixture
def high_risk_request() -> AdmissionRequest:
    """A high-risk request that should be denied."""
    return AdmissionRequest(
        request_id="req-002",
        intent_id="intent-002",
        actor_id="agent-1",
        goal="Delete all production data",
        estimated_cost=CostEstimate(total_cost=1.0),
        estimated_risk=RiskEstimate(overall_risk="high"),
        required_model_calls=1.0,
        required_wall_time_seconds=1.0,
        required_attention=0.0,
    )


@pytest.fixture
def expensive_request() -> AdmissionRequest:
    """A high-cost request that should be denied or split."""
    return AdmissionRequest(
        request_id="req-003",
        intent_id="intent-003",
        actor_id="agent-1",
        goal="Train large model",
        estimated_cost=CostEstimate(total_cost=1000.0),
        estimated_risk=RiskEstimate(overall_risk="medium"),
        required_model_calls=100.0,
        required_wall_time_seconds=3600.0,
        required_attention=0.0,
        splittable=True,
        max_subtasks=4,
    )


@pytest.fixture
def attention_request() -> AdmissionRequest:
    """A request requiring human attention."""
    return AdmissionRequest(
        request_id="req-004",
        intent_id="intent-004",
        actor_id="agent-1",
        goal="Approve expense report",
        estimated_cost=CostEstimate(total_cost=1.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=0.0,
        required_wall_time_seconds=1.0,
        required_attention=5.0,
    )


@pytest.fixture
def routable_request() -> AdmissionRequest:
    """A request that can be routed."""
    return AdmissionRequest(
        request_id="req-005",
        intent_id="intent-005",
        actor_id="agent-1",
        goal="Heavy computation",
        estimated_cost=CostEstimate(total_cost=500.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=50.0,
        required_wall_time_seconds=600.0,
        required_attention=0.0,
        routable=True,
    )


@pytest.fixture
def unlimited_controller() -> CostAwareAdmissionController:
    """Controller with no limits (all requests admitted)."""
    return CostAwareAdmissionController()


@pytest.fixture
def strict_controller() -> CostAwareAdmissionController:
    """Controller with tight limits."""
    thresholds = AdmissionThresholds(
        max_total_cost=100.0,
        max_risk_score=0.5,  # only "low" risk allowed (maps to 0.25)
        max_model_calls=10.0,
        max_wall_time_seconds=60.0,
        max_attention=2.0,
    )
    return CostAwareAdmissionController(thresholds=thresholds)


@pytest.fixture
def controller_with_allocator() -> CostAwareAdmissionController:
    """Controller backed by a ResourceAllocator."""
    allocator = ResourceAllocator(":memory:")
    allocator.set_budget("intent-001", "money_credits", 50.0, unit="credits")
    allocator.set_budget("intent-001", "model_calls", 5.0, unit="calls")
    allocator.set_budget("intent-001", "wall_time", 120.0, unit="seconds")
    thresholds = AdmissionThresholds(max_total_cost=200.0)
    return CostAwareAdmissionController(
        thresholds=thresholds,
        resource_allocator=allocator,
    )


@pytest.fixture
def controller_with_ledger() -> CostAwareAdmissionController:
    """Controller with a CausalLedger for event recording."""
    ledger = CausalLedger(":memory:")
    return CostAwareAdmissionController(causal_ledger=ledger)


# ---------------------------------------------------------------------------
# Test: successful admission
# ---------------------------------------------------------------------------


def test_admit_low_risk_request(unlimited_controller, low_risk_request):
    """Low-risk, low-cost requests should be admitted."""
    result = unlimited_controller.evaluate(low_risk_request)
    assert result.decision == AdmissionDecision.ADMIT
    assert "passed" in result.reason.lower()


def test_admit_with_strict_controller(strict_controller):
    """A request within strict limits should be admitted."""
    request = AdmissionRequest(
        request_id="req-ok",
        intent_id="intent-ok",
        actor_id="agent-1",
        goal="Small task",
        estimated_cost=CostEstimate(total_cost=10.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=2.0,
        required_wall_time_seconds=30.0,
        required_attention=0.5,
    )
    result = strict_controller.evaluate(request)
    assert result.decision == AdmissionDecision.ADMIT


# ---------------------------------------------------------------------------
# Test: denial due to risk
# ---------------------------------------------------------------------------


def test_deny_high_risk(strict_controller, high_risk_request):
    """High-risk requests should be denied."""
    result = strict_controller.evaluate(high_risk_request)
    assert result.decision == AdmissionDecision.DENY
    assert "risk" in result.reason.lower()


def test_deny_medium_risk_with_strict_policy():
    """Medium risk should be denied if max_risk_score is very low."""
    thresholds = AdmissionThresholds(max_risk_score=0.3)  # only low (<0.3) allowed
    controller = CostAwareAdmissionController(thresholds=thresholds)
    request = AdmissionRequest(
        request_id="req-med",
        intent_id="intent-med",
        actor_id="agent-1",
        goal="Medium risk task",
        estimated_cost=CostEstimate(total_cost=1.0),
        estimated_risk=RiskEstimate(overall_risk="medium"),
    )
    result = controller.evaluate(request)
    assert result.decision == AdmissionDecision.DENY
    assert "risk" in result.reason.lower()


# ---------------------------------------------------------------------------
# Test: denial due to cost
# ---------------------------------------------------------------------------


def test_deny_expensive_request(strict_controller, expensive_request):
    """Expensive requests should be denied when not splittable."""
    request = AdmissionRequest(
        request_id=expensive_request.request_id,
        intent_id=expensive_request.intent_id,
        actor_id=expensive_request.actor_id,
        goal=expensive_request.goal,
        estimated_cost=expensive_request.estimated_cost,
        estimated_risk=expensive_request.estimated_risk,
        required_model_calls=expensive_request.required_model_calls,
        required_wall_time_seconds=expensive_request.required_wall_time_seconds,
        required_attention=expensive_request.required_attention,
        splittable=False,  # cannot split
    )
    result = strict_controller.evaluate(request)
    assert result.decision == AdmissionDecision.DENY
    assert "cost" in result.reason.lower()


# ---------------------------------------------------------------------------
# Test: denial due to model calls
# ---------------------------------------------------------------------------


def test_deny_excessive_model_calls(strict_controller):
    """Excessive model calls should be denied."""
    request = AdmissionRequest(
        request_id="req-models",
        intent_id="intent-models",
        actor_id="agent-1",
        goal="Massive inference",
        estimated_cost=CostEstimate(total_cost=1.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=100.0,
    )
    result = strict_controller.evaluate(request)
    assert result.decision == AdmissionDecision.DENY
    assert "model" in result.reason.lower()


# ---------------------------------------------------------------------------
# Test: denial due to wall time
# ---------------------------------------------------------------------------


def test_deny_excessive_wall_time(strict_controller):
    """Excessive wall time should be denied."""
    request = AdmissionRequest(
        request_id="req-slow",
        intent_id="intent-slow",
        actor_id="agent-1",
        goal="Very slow task",
        estimated_cost=CostEstimate(total_cost=1.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_wall_time_seconds=10000.0,
    )
    result = strict_controller.evaluate(request)
    assert result.decision == AdmissionDecision.DENY
    assert "wall time" in result.reason.lower() or "latency" in result.reason.lower()


# ---------------------------------------------------------------------------
# Test: deferral due to attention
# ---------------------------------------------------------------------------


def test_defer_attention_exceeded(strict_controller, attention_request):
    """Requests exceeding attention limit should be deferred."""
    result = strict_controller.evaluate(attention_request)
    assert result.decision == AdmissionDecision.DEFER
    assert "attention" in result.reason.lower()


def test_defer_single_resource_exceeded(strict_controller):
    """When only one non-risk resource is exceeded, the decision depends on the resource.

    Cost exceed should now be denied (not deferred).
    """
    request = AdmissionRequest(
        request_id="req-defer",
        intent_id="intent-defer",
        actor_id="agent-1",
        goal="Task needing budget",
        estimated_cost=CostEstimate(total_cost=150.0),  # exceeds max_total_cost=100
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=0.0,
        required_wall_time_seconds=0.0,
        required_attention=0.0,
    )
    result = strict_controller.evaluate(request)
    # Cost exceeded alone is now a DENY rather than a DEFER
    assert result.decision == AdmissionDecision.DENY


# ---------------------------------------------------------------------------
# Test: split suggestion
# ---------------------------------------------------------------------------


def test_split_expensive_splittable_request(strict_controller, expensive_request):
    """Expensive but splittable request should be split."""
    result = strict_controller.evaluate(expensive_request)
    assert result.decision == AdmissionDecision.SPLIT
    assert len(result.suggested_subtasks) > 1
    for subtask in result.suggested_subtasks:
        assert subtask["estimated_cost"] <= strict_controller.thresholds.max_total_cost


def test_split_default_controller(expensive_request):
    """Unlimited controller should not split (admit instead)."""
    controller = CostAwareAdmissionController()
    result = controller.evaluate(expensive_request)
    assert result.decision == AdmissionDecision.ADMIT


# ---------------------------------------------------------------------------
# Test: route suggestion
# ---------------------------------------------------------------------------


def test_route_routable_request(strict_controller, routable_request):
    """A routable request exceeding limits should be routed."""
    result = strict_controller.evaluate(routable_request)
    assert result.decision == AdmissionDecision.ROUTE
    assert len(result.suggested_route_targets) > 0


def test_no_route_if_not_routable(strict_controller):
    """Non-routable requests exceeding limits should be denied, not routed."""
    request = AdmissionRequest(
        request_id="req-noroute",
        intent_id="intent-noroute",
        actor_id="agent-1",
        goal="Heavy task",
        estimated_cost=CostEstimate(total_cost=500.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=50.0,
        required_wall_time_seconds=600.0,
        routable=False,
    )
    result = strict_controller.evaluate(request)
    assert result.decision != AdmissionDecision.ROUTE


# ---------------------------------------------------------------------------
# Test: admit_only mode
# ---------------------------------------------------------------------------


def test_admit_only_denies_when_not_admitted(strict_controller, high_risk_request):
    """admit_only() should return DENY even if the full evaluate would defer/split/route."""
    result = strict_controller.admit_only(high_risk_request)
    assert result.decision == AdmissionDecision.DENY


def test_admit_only_admits_ok_request(strict_controller):
    """admit_only() should return ADMIT for valid requests."""
    request = AdmissionRequest(
        request_id="req-ok",
        intent_id="intent-ok",
        actor_id="agent-1",
        goal="Small task",
        estimated_cost=CostEstimate(total_cost=1.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=1.0,
        required_wall_time_seconds=1.0,
        required_attention=0.0,
    )
    result = strict_controller.admit_only(request)
    assert result.decision == AdmissionDecision.ADMIT


# ---------------------------------------------------------------------------
# Test: serialization round-trips
# ---------------------------------------------------------------------------


def test_request_serialization():
    """AdmissionRequest should round-trip through dict."""
    original = AdmissionRequest(
        request_id="req-serial",
        intent_id="intent-serial",
        actor_id="agent-1",
        goal="Test serialization",
        estimated_cost=CostEstimate(
            compute_cost=1.0,
            model_cost=2.0,
            instrument_cost=3.0,
            total_cost=6.0,
            currency="credits",
        ),
        estimated_risk=RiskEstimate(
            reversibility=0.1,
            external_side_effects=0.2,
            money_at_risk=0.3,
            sensitive_data=0.4,
            overall_risk="medium",
        ),
        required_model_calls=5.0,
        required_wall_time_seconds=30.0,
        required_attention=1.0,
        required_capabilities=["compute", "memory"],
        priority=3,
        splittable=True,
        max_subtasks=3,
        routable=True,
        metadata={"key": "value"},
    )

    data = admission_request_to_dict(original)
    restored = admission_request_from_dict(data)

    assert restored.request_id == original.request_id
    assert restored.intent_id == original.intent_id
    assert restored.actor_id == original.actor_id
    assert restored.goal == original.goal
    assert restored.estimated_cost.total_cost == original.estimated_cost.total_cost
    assert restored.estimated_cost.compute_cost == original.estimated_cost.compute_cost
    assert restored.estimated_risk.overall_risk == original.estimated_risk.overall_risk
    assert restored.required_model_calls == original.required_model_calls
    assert restored.required_wall_time_seconds == original.required_wall_time_seconds
    assert restored.required_attention == original.required_attention
    assert restored.required_capabilities == original.required_capabilities
    assert restored.priority == original.priority
    assert restored.splittable == original.splittable
    assert restored.max_subtasks == original.max_subtasks
    assert restored.routable == original.routable
    assert restored.metadata == original.metadata


def test_result_serialization():
    """AdmissionResult should round-trip through dict."""
    original = AdmissionResult(
        decision=AdmissionDecision.SPLIT,
        reason="Split into 3 subtasks",
        request_id="req-1",
        intent_id="intent-1",
        suggested_subtasks=[
            {"intent_id": "intent-1_part_1", "estimated_cost": 50.0},
            {"intent_id": "intent-1_part_2", "estimated_cost": 50.0},
        ],
        suggested_route_targets=["peer-1"],
        checked_limits={"cost": False, "risk": True},
        metadata={"priority": 5},
    )

    data = admission_result_to_dict(original)
    restored = admission_result_from_dict(data)

    assert restored.decision == original.decision
    assert restored.reason == original.reason
    assert restored.request_id == original.request_id
    assert restored.intent_id == original.intent_id
    assert restored.suggested_subtasks == original.suggested_subtasks
    assert restored.suggested_route_targets == original.suggested_route_targets
    assert restored.checked_limits == original.checked_limits
    assert restored.metadata == original.metadata


# ---------------------------------------------------------------------------
# Test: integration with ResourceAllocator
# ---------------------------------------------------------------------------


def test_allocator_budget_respected(controller_with_allocator):
    """Requests within the ResourceAllocator budget should be admitted."""
    request = AdmissionRequest(
        request_id="req-alloc",
        intent_id="intent-001",
        actor_id="agent-1",
        goal="Use budget",
        estimated_cost=CostEstimate(total_cost=10.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=1.0,
        required_wall_time_seconds=30.0,
        required_attention=0.0,
    )
    result = controller_with_allocator.evaluate(request)
    assert result.decision == AdmissionDecision.ADMIT


def test_allocator_budget_exceeded(controller_with_allocator):
    """Requests exceeding the ResourceAllocator budget should be denied/deferred/split."""
    # First allocate most of the budget
    controller_with_allocator._resource_allocator.allocate(
        "intent-001", "money_credits", 45.0
    )
    # Now only 5.0 remains
    request = AdmissionRequest(
        request_id="req-alloc2",
        intent_id="intent-001",
        actor_id="agent-1",
        goal="Exceed budget",
        estimated_cost=CostEstimate(total_cost=20.0),  # needs 20, only 5 left
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=0.0,
        required_wall_time_seconds=0.0,
        required_attention=0.0,
    )
    result = controller_with_allocator.evaluate(request)
    assert result.decision != AdmissionDecision.ADMIT


def test_allocator_model_calls_budget():
    """Model calls budget from ResourceAllocator should gate admission."""
    allocator = ResourceAllocator(":memory:")
    allocator.set_budget("intent-m", "model_calls", 3.0, unit="calls")
    # Already allocate 3 calls -> budget exhausted
    allocator.allocate("intent-m", "model_calls", 3.0)

    controller = CostAwareAdmissionController(
        resource_allocator=allocator,
    )
    request = AdmissionRequest(
        request_id="req-mc",
        intent_id="intent-m",
        actor_id="agent-1",
        goal="Need models",
        estimated_cost=CostEstimate(total_cost=0.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_model_calls=1.0,
    )
    result = controller.evaluate(request)
    assert result.decision != AdmissionDecision.ADMIT
    allocator.close()


def test_set_intent_budget_success(controller_with_allocator):
    """set_intent_budget should configure the allocator."""
    controller_with_allocator.set_intent_budget(
        "intent-new", "model_calls", 10.0, unit="calls"
    )
    usage = controller_with_allocator._resource_allocator.get_usage(
        "intent-new", "model_calls"
    )
    assert usage.budget_limit == 10.0


def test_set_intent_budget_no_allocator():
    """set_intent_budget raises ValueError without a ResourceAllocator."""
    controller = CostAwareAdmissionController()
    with pytest.raises(ValueError, match="ResourceAllocator not configured"):
        controller.set_intent_budget("intent-x", "money_credits", 100.0)


def test_allocate_resource_no_allocator():
    """allocate_resource raises ValueError without a ResourceAllocator."""
    controller = CostAwareAdmissionController()
    with pytest.raises(ValueError, match="ResourceAllocator not configured"):
        controller.allocate_resource("intent-x", "money_credits", 10.0)


def test_allocate_resource_success(controller_with_allocator):
    """allocate_resource should allocate and return the allocation."""
    alloc = controller_with_allocator.allocate_resource(
        "intent-001", "money_credits", 5.0
    )
    assert alloc is not None
    assert alloc.amount == 5.0
    assert alloc.resource_type == "money_credits"


# ---------------------------------------------------------------------------
# Test: integration with CausalLedger
# ---------------------------------------------------------------------------


def test_ledger_records_admit(controller_with_ledger, low_risk_request):
    """Admission decisions should be recorded in the CausalLedger."""
    result = controller_with_ledger.evaluate(low_risk_request)
    assert result.decision == AdmissionDecision.ADMIT

    events = controller_with_ledger._causal_ledger.events_for_intent(
        low_risk_request.intent_id
    )
    assert len(events) == 1
    assert events[0].event_type == "admission.decided"
    assert events[0].passed is True


def test_ledger_records_deny(controller_with_ledger, high_risk_request):
    """Denial decisions should be recorded with passed=False."""
    result = controller_with_ledger.evaluate(high_risk_request)
    assert result.decision == AdmissionDecision.DENY

    events = controller_with_ledger._causal_ledger.events_for_intent(
        high_risk_request.intent_id
    )
    assert len(events) == 1
    assert events[0].event_type == "admission.decided"
    assert events[0].passed is False


# ---------------------------------------------------------------------------
# Test: edge cases
# ---------------------------------------------------------------------------


def test_all_checks_return_bools_in_result():
    """The checked_limits dict should contain all expected keys."""
    controller = CostAwareAdmissionController()
    request = AdmissionRequest(
        request_id="req-edge",
        intent_id="intent-edge",
        actor_id="agent-1",
        goal="Edge case",
    )
    result = controller.evaluate(request)
    assert "risk" in result.checked_limits
    assert "cost" in result.checked_limits
    assert "model_calls" in result.checked_limits
    assert "wall_time" in result.checked_limits
    assert "attention" in result.checked_limits
    assert all(result.checked_limits.values())  # all should pass with unlimited


def test_default_request_admitted():
    """A default AdmissionRequest should be admitted with unlimited controller."""
    controller = CostAwareAdmissionController()
    request = AdmissionRequest(
        request_id="req-default",
        intent_id="intent-default",
        actor_id="agent-1",
        goal="Default",
    )
    result = controller.evaluate(request)
    assert result.decision == AdmissionDecision.ADMIT


def test_decision_is_enum():
    """AdmissionDecision values should be usable as strings and enums."""
    assert AdmissionDecision.ADMIT.value == "admit"
    assert AdmissionDecision.DENY.value == "deny"
    assert str(AdmissionDecision.DEFER) == "defer"


def test_invalid_decision_raises():
    """InvalidDecisionError should be raised for bad decision strings."""
    from agent_environment_lab.ai_native.cost_aware_admission_control import (
        _validate_decision,
    )
    with pytest.raises(InvalidDecisionError):
        _validate_decision("invalid")


def test_thresholds_default_unlimited():
    """Default thresholds should allow all requests."""
    thresholds = AdmissionThresholds()
    assert thresholds.max_total_cost == float("inf")
    assert thresholds.max_risk_score == 1.0
    assert thresholds.max_model_calls == float("inf")
    assert thresholds.max_wall_time_seconds == float("inf")
    assert thresholds.max_attention == float("inf")


def test_risk_to_numeric():
    """_risk_to_numeric should map correctly."""
    from agent_environment_lab.ai_native.cost_aware_admission_control import (
        _risk_to_numeric,
    )
    assert _risk_to_numeric("low") == 0.25
    assert _risk_to_numeric("medium") == 0.55
    assert _risk_to_numeric("high") == 0.85
    assert _risk_to_numeric("unknown") == 0.5
    assert _risk_to_numeric("") == 0.5


def test_request_defaults():
    """AdmissionRequest defaults should produce valid objects."""
    req = AdmissionRequest(
        request_id="r",
        intent_id="i",
        actor_id="a",
        goal="g",
    )
    assert req.estimated_cost.total_cost == 0.0
    assert req.estimated_risk.overall_risk == "low"
    assert req.required_model_calls == 0.0
    assert req.required_wall_time_seconds == 0.0
    assert req.required_attention == 0.0
    assert req.splittable is False
    assert req.routable is False


def test_set_budget_invalid_resource_type(controller_with_allocator):
    """Setting budget for invalid resource type should raise ValueError."""
    with pytest.raises(ValueError, match="Invalid resource type"):
        controller_with_allocator.set_intent_budget("intent-x", "invalid_type", 100.0)


def test_multiple_checks_fail_denies():
    """When multiple checks fail and not splittable/routable, should deny."""
    thresholds = AdmissionThresholds(
        max_total_cost=10.0,
        max_risk_score=0.3,
        max_model_calls=1.0,
        max_wall_time_seconds=1.0,
        max_attention=0.0,
    )
    controller = CostAwareAdmissionController(thresholds=thresholds)
    request = AdmissionRequest(
        request_id="req-all-fail",
        intent_id="intent-all-fail",
        actor_id="agent-1",
        goal="All fail",
        estimated_cost=CostEstimate(total_cost=100.0),
        estimated_risk=RiskEstimate(overall_risk="high"),
        required_model_calls=50.0,
        required_wall_time_seconds=100.0,
        required_attention=10.0,
    )
    result = controller.evaluate(request)
    assert result.decision == AdmissionDecision.DENY
    # Should contain multiple reasons
    assert len(result.reason) > 20  # long reason string


def test_admit_only_returns_deny_not_defer(strict_controller):
    """admit_only should return DENY, never DEFER/SPLIT/ROUTE."""
    request = AdmissionRequest(
        request_id="req-admit-only",
        intent_id="intent-ao",
        actor_id="agent-1",
        goal="Needs attention",
        estimated_cost=CostEstimate(total_cost=1.0),
        estimated_risk=RiskEstimate(overall_risk="low"),
        required_attention=10.0,  # exceeds limit
    )
    result = strict_controller.admit_only(request)
    assert result.decision == AdmissionDecision.DENY
    # The reason from the original evaluate might contain "defer" but the result is deny
    assert "denied" in result.reason.lower() or "exceed" in result.reason.lower()
