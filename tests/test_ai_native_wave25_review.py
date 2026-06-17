"""
Tests that resource economics change execution decisions, not just report numbers.
Focuses on CostAwareAdmissionController, ResourceAllocator, and budget gating.
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.cost_aware_admission_control import (
    AdmissionDecision,
    AdmissionRequest,
    AdmissionThresholds,
    CostAwareAdmissionController,
)
from agent_environment_lab.ai_native.cost_model import CostEstimate, RiskEstimate
from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    BudgetExhaustedError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_request(
    intent_id="intent-1",
    total_cost=1.0,
    risk="low",
    model_calls=0.0,
    wall_time=1.0,
    attention=0.0,
    splittable=False,
    routable=False,
    **kwargs,
) -> AdmissionRequest:
    return AdmissionRequest(
        request_id=f"req-{intent_id}",
        intent_id=intent_id,
        actor_id="test-actor",
        goal="test",
        estimated_cost=CostEstimate(total_cost=total_cost),
        estimated_risk=RiskEstimate(overall_risk=risk),
        required_model_calls=model_calls,
        required_wall_time_seconds=wall_time,
        required_attention=attention,
        splittable=splittable,
        routable=routable,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Tests that show economics gate execution
# ---------------------------------------------------------------------------

class TestResourceAllocatorGatesAllocation:

    def test_allocate_within_budget_allowed(self):
        allocator = ResourceAllocator(":memory:")
        allocator.set_budget("intent-1", "money_credits", 10.0)
        alloc = allocator.allocate("intent-1", "money_credits", 5.0)
        assert alloc.status == "active"
        allocator.close()

    def test_allocate_exceeding_budget_raises_and_blocks(self):
        allocator = ResourceAllocator(":memory:")
        allocator.set_budget("intent-1", "money_credits", 5.0)
        allocator.allocate("intent-1", "money_credits", 3.0)
        with pytest.raises(BudgetExhaustedError):
            allocator.allocate("intent-1", "money_credits", 3.0)
        # Verify usage did not increase further
        usage = allocator.get_usage("intent-1", "money_credits")
        assert usage.total_used == 3.0
        allocator.close()

    def test_no_budget_allows_allocation(self):
        allocator = ResourceAllocator(":memory:")
        # no budget set
        alloc = allocator.allocate("intent-1", "money_credits", 100.0)
        assert alloc.status == "active"
        allocator.close()


class TestAdmissionControllerGatesExecution:

    def test_unlimited_controller_admits_everything(self):
        controller = CostAwareAdmissionController()
        req = make_request()
        result = controller.evaluate(req)
        assert result.decision == AdmissionDecision.ADMIT

    def test_strict_budget_causes_denial(self):
        controller = CostAwareAdmissionController(
            thresholds=AdmissionThresholds(max_total_cost=5.0)
        )
        req = make_request(total_cost=6.0)
        result = controller.evaluate(req)
        assert result.decision == AdmissionDecision.DENY
        assert "cost" in result.reason.lower()

    def test_high_risk_causes_denial(self):
        controller = CostAwareAdmissionController(
            thresholds=AdmissionThresholds(max_risk_score=0.4)
        )
        req = make_request(risk="high")
        result = controller.evaluate(req)
        assert result.decision == AdmissionDecision.DENY
        assert "risk" in result.reason.lower()

    def test_exceeded_attention_causes_deferral(self):
        controller = CostAwareAdmissionController(
            thresholds=AdmissionThresholds(max_attention=2.0)
        )
        req = make_request(attention=5.0)
        result = controller.evaluate(req)
        assert result.decision == AdmissionDecision.DEFER
        assert "attention" in result.reason.lower()

    def test_splittable_intent_is_split_when_cost_exceeded(self):
        controller = CostAwareAdmissionController(
            thresholds=AdmissionThresholds(max_total_cost=10.0)
        )
        req = make_request(total_cost=50.0, splittable=True, max_subtasks=3)
        result = controller.evaluate(req)
        assert result.decision == AdmissionDecision.SPLIT
        assert len(result.suggested_subtasks) > 1

    def test_routable_intent_is_routed_when_local_limit_exceeded(self):
        controller = CostAwareAdmissionController(
            thresholds=AdmissionThresholds(max_total_cost=10.0)
        )
        req = make_request(total_cost=50.0, routable=True, splittable=False)
        result = controller.evaluate(req)
        assert result.decision == AdmissionDecision.ROUTE

    def test_admit_only_returns_deny_on_any_failure(self):
        controller = CostAwareAdmissionController(
            thresholds=AdmissionThresholds(max_total_cost=5.0)
        )
        req = make_request(total_cost=10.0)
        result = controller.admit_only(req)
        assert result.decision == AdmissionDecision.DENY

    def test_resource_allocator_integration_blocks_admission(self):
        allocator = ResourceAllocator(":memory:")
        allocator.set_budget("intent-1", "money_credits", 5.0)
        # Pre-consume budget
        allocator.allocate("intent-1", "money_credits", 4.0)

        controller = CostAwareAdmissionController(
            thresholds=AdmissionThresholds(max_total_cost=100.0),
            resource_allocator=allocator,
        )
        req = make_request(total_cost=2.0, intent_id="intent-1")
        result = controller.evaluate(req)
        # Only 1.0 credit remains, so 2.0 should be denied/deferred/split
        assert result.decision != AdmissionDecision.ADMIT
        allocator.close()

    def test_without_budget_limits_admission_passes(self):
        controller = CostAwareAdmissionController()
        req = make_request(total_cost=1000.0, risk="medium")
        result = controller.evaluate(req)
        # Even medium risk passes because default max_risk_score is 1.0
        assert result.decision == AdmissionDecision.ADMIT

    def test_multiple_checks_fail_and_produces_denial(self):
        controller = CostAwareAdmissionController(
            thresholds=AdmissionThresholds(
                max_total_cost=5.0,
                max_risk_score=0.3,
                max_model_calls=1.0,
                max_wall_time_seconds=1.0,
                max_attention=0.0,
            )
        )
        req = make_request(
            total_cost=10.0,
            risk="high",
            model_calls=2.0,
            wall_time=10.0,
            attention=5.0,
        )
        result = controller.evaluate(req)
        assert result.decision == AdmissionDecision.DENY
        # Should contain multiple reasons
        assert len(result.reason) > 50


# ---------------------------------------------------------------------------
# Tests that show state transitions are recorded
# ---------------------------------------------------------------------------

class TestStateTransitionsRecorded:

    def test_admission_denial_recorded_in_causal_ledger(self):
        from agent_environment_lab.ai_native.causal_ledger import CausalLedger
        ledger = CausalLedger(":memory:")
        controller = CostAwareAdmissionController(
            thresholds=AdmissionThresholds(max_total_cost=1.0),
            causal_ledger=ledger,
        )
        req = make_request(total_cost=5.0)
        result = controller.evaluate(req)
        assert result.decision == AdmissionDecision.DENY
        events = ledger.events_for_intent("intent-1")
        assert len(events) == 1
        assert events[0].event_type == "admission.decided"
        assert events[0].passed is False
        ledger.close()

    def test_resource_allocation_transitions_recorded(self):
        allocator = ResourceAllocator(":memory:")
        allocator.set_budget("intent-1", "money_credits", 10.0)
        alloc = allocator.allocate("intent-1", "money_credits", 3.0)
        events = allocator.allocation_events(allocation_id=alloc.allocation_id)
        assert len(events) == 1
        assert events[0].to_status == "active"
        allocator.close()
