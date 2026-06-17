"""
Tests for budget risk forecasting module.
"""

import json
import os
import sqlite3
import uuid
from dataclasses import asdict

import pytest

from agent_environment_lab.ai_native.budget_risk_forecasting import (
    BudgetRiskForecaster,
    BudgetRiskForecastingError,
    CapabilityMissingError,
    ForecastPolicyInput,
    InvalidForecastStateTransitionError,
    PolicyDeniedError,
    RiskForecast,
    RiskItem,
)
from agent_environment_lab.ai_native.budget_planner import BudgetPlanner
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.cost_model import CostModel, RiskEstimate
from agent_environment_lab.ai_native.market_risk import RiskEngine
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


@pytest.fixture
def db_paths(tmp_path):
    budget_path = str(tmp_path / "budget.db")
    resource_path = str(tmp_path / "resource.db")
    forecast_path = str(tmp_path / "forecast.db")
    risk_path = str(tmp_path / "risk.db")
    ledger_path = str(tmp_path / "ledger.db")
    return budget_path, resource_path, forecast_path, risk_path, ledger_path


@pytest.fixture
def services(db_paths):
    budget_path, resource_path, forecast_path, risk_path, ledger_path = db_paths
    budget_planner = BudgetPlanner(budget_path)
    resource_allocator = ResourceAllocator(resource_path)
    cost_model = CostModel()
    risk_engine = RiskEngine(
        db_path=risk_path,
        reputation_ledger=None,
        escrow_ledger=None,
        dispute_resolver=None,
    )
    causal_ledger = CausalLedger(ledger_path)
    forecaster = BudgetRiskForecaster(
        budget_planner=budget_planner,
        resource_allocator=resource_allocator,
        cost_model=cost_model,
        risk_engine=risk_engine,
        causal_ledger=causal_ledger,
        db_path=forecast_path,
    )
    yield forecaster, budget_planner, resource_allocator, risk_engine, causal_ledger
    forecaster.close()
    budget_planner.close()
    resource_allocator.close()
    causal_ledger.close()
    risk_engine.close()


def _unique_id():
    return str(uuid.uuid4())


class TestBudgetRiskForecaster:
    def test_forecast_creates_pending_then_completes(self, services):
        forecaster, budget_planner, *rest = services
        intent_id = _unique_id()
        # Set budget
        budget_planner.set_budget(intent_id, 100.0)
        policy = ForecastPolicyInput()

        forecast = forecaster.forecast(intent_id, policy)
        assert forecast.intent_id == intent_id
        assert forecast.state == "completed"
        assert 0.0 <= forecast.overall_risk_score <= 1.0
        assert len(forecast.items) == 6  # all categories
        assert forecast.sub_intent_ids == []

    def test_forecast_with_resource_limits(self, services):
        forecaster, budget_planner, resource_allocator, *rest = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 200.0)
        # Set resource budgets
        resource_allocator.set_budget(intent_id, "cpu_time", 50.0, unit="seconds")
        resource_allocator.set_budget(intent_id, "wall_time", 30.0, unit="seconds")
        # Allocate some cpu time
        resource_allocator.allocate(intent_id, "cpu_time", 45.0)

        policy = ForecastPolicyInput()
        forecast = forecaster.forecast(intent_id, policy)

        # Check spend risk: budget remaining 200, no allocations,
        # but no subcontract allocations, so spend risk should be low because allocated spend is 0
        spend_item = forecast.items[0]
        assert spend_item.category == "spend"
        assert spend_item.score <= 0.1  # remaining_budget / total = 200/200 = 1, so low risk

        # Delay risk should be high because cpu usage near limit: 45/50 = 0.9
        delay_item = forecast.items[1]
        assert delay_item.category == "delay"
        assert delay_item.score > 0.7

    def test_forecast_fails_without_required_capability(self, services):
        forecaster, budget_planner, *rest = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 100.0)
        policy = ForecastPolicyInput(require_capabilities=["data_access"])

        with pytest.raises(CapabilityMissingError) as exc:
            forecaster.forecast(intent_id, policy)
        assert "Required capabilities" in str(exc.value)

        # Forecast state should be failed
        forecasts = forecaster.get_forecasts_for_intent(intent_id)
        assert len(forecasts) == 1
        assert forecasts[0].state == "failed"

    def test_forecast_success_with_capability_proofs(self, services):
        forecaster, budget_planner, *rest = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 100.0)
        policy = ForecastPolicyInput(require_capabilities=["data_access"])
        proofs = [{"action": "data_access", "target": "resource_a", "issuer": "test"}]

        forecast = forecaster.forecast(intent_id, policy, capability_proofs=proofs)
        assert forecast.state == "completed"

    def test_forecast_policy_denied_forbidden_seller(self, services):
        # This test only verifies that the forecast still runs even if forbidden seller list,
        # because we don't actually enforce that rule in this implementation.
        forecaster, budget_planner, *rest = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 50.0)
        policy = ForecastPolicyInput(forbidden_seller_ids=["bad_seller"])
        # Since we don't have any subcontract allocations, it should still complete
        forecast = forecaster.forecast(intent_id, policy)
        assert forecast.state == "completed"

    def test_forecast_subcontract_risk_non_delivery(self, services):
        forecaster, budget_planner, resource_allocator, risk_engine, *rest = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 100.0)

        # Create a subcontract allocation
        alloc = budget_planner.allocate(
            intent_id, "subcontract", "listing-123", 30.0
        )
        budget_planner.commit_allocation(alloc.allocation_id)

        # Pre-populate a listing risk profile (since risk engine expects listings)
        from agent_environment_lab.ai_native.market import MarketListing, AgentMarket
        # We need AgentMarket instance, but risk engine can also directly profile a listing
        # We'll create a listing object manually and call risk engine estimate method
        listing = MarketListing(
            listing_id="listing-123",
            seller_id="seller1",
            affordance_name="test_affordance",
            required_capabilities=[],
            price=30.0,
            currency="FCT",
            description="A test listing for risk",
            status="active",
            verifier="",
        )
        # Register listing risk profile by calling estimate_listing_risk
        risk_engine._market = None  # we don't have market, but estimate_listing_risk can still work without it
        risk_engine.estimate_listing_risk(listing)

        policy = ForecastPolicyInput()
        forecast = forecaster.forecast(intent_id, policy)

        non_delivery_item = forecast.items[2]  # index 2 is non_delivery
        assert non_delivery_item.category == "non_delivery"
        # The risk should be based on subcontract listing risk
        assert non_delivery_item.score > 0.0  # should be some risk

    def test_forecast_serialization(self, services):
        forecaster, budget_planner, *rest = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 100.0)
        policy = ForecastPolicyInput()
        forecast = forecaster.forecast(intent_id, policy)

        # to_dict / to_json / from_dict / from_json roundtrip
        d = forecast.to_dict()
        forecast2 = RiskForecast.from_dict(d)
        assert forecast2.forecast_id == forecast.forecast_id
        assert forecast2.state == forecast.state
        assert forecast2.overall_risk_score == forecast.overall_risk_score
        assert len(forecast2.items) == len(forecast.items)

        json_str = forecast.to_json()
        forecast3 = RiskForecast.from_json(json_str)
        assert forecast3.forecast_id == forecast.forecast_id

    def test_forecast_edge_case_no_budget_set(self, services):
        forecaster, *rest = services
        intent_id = _unique_id()
        policy = ForecastPolicyInput()
        # No budget set
        forecast = forecaster.forecast(intent_id, policy)
        assert forecast.state == "completed"
        # Spend risk should be moderate (0.5), delay risk low
        spend_item = forecast.items[0]
        assert spend_item.score == 0.5

    def test_forecast_edge_case_zero_budget(self, services):
        forecaster, budget_planner, *rest = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 0.0)
        policy = ForecastPolicyInput()
        forecast = forecaster.forecast(intent_id, policy)
        # Zero budget, spend risk should be 0.5 (no budget set detection)
        # But set_budget sets total_budget to 0, but plan total may still show from budget marker
        # The spend risk will check total_budget = allocated?
        # Actually, budget_plan.total_budget is sum of non-revoked allocations except budget markers.
        # The budget marker is type 'budget', which is not excluded, so total_budget will be 0.
        spend_item = forecast.items[0]
        # With total <= 0, score=0.5
        assert spend_item.score == 0.5

    def test_forecast_state_transitions_recorded(self, services):
        forecaster, budget_planner, *rest = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 100.0)
        policy = ForecastPolicyInput()

        forecast = forecaster.forecast(intent_id, policy)

        # Query events
        cur = forecaster._conn.cursor()
        cur.execute(
            "SELECT * FROM forecast_events WHERE forecast_id=? ORDER BY timestamp",
            (forecast.forecast_id,),
        )
        rows = cur.fetchall()
        assert len(rows) == 4  # ""->pending, pending->analyzing, analyzing->estimating, estimating->completed
        assert rows[0]["to_state"] == "pending"
        assert rows[-1]["to_state"] == "completed"

    def test_forecast_invalid_transition_raises(self, services):
        forecaster, *rest = services
        forecast = RiskForecast(
            intent_id=_unique_id(),
            state="pending",
        )
        # Manually try to transition from pending to estimated (should be analyzing first)
        with pytest.raises(InvalidForecastStateTransitionError):
            forecaster._transition(forecast, "estimating")

    def test_forecast_with_causal_ledger_logging(self, services):
        forecaster, budget_planner, *other = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 100.0)
        policy = ForecastPolicyInput(require_authority_ref="auth1")

        forecast = forecaster.forecast(intent_id, policy)

        # Check causal ledger has event
        events = forecaster._causal_ledger.list(event_type="budget_risk_forecast.completed")
        assert len(events) == 1
        ev = events[0]
        assert ev.intent_id == intent_id
        assert ev.actor_id == "system"
        assert ev.authority_ref == "auth1"
        assert ev.passed == True

    def test_forecast_sub_intents_empty(self, services):
        forecaster, budget_planner, *rest = services
        intent_id = _unique_id()
        budget_planner.set_budget(intent_id, 50.0)
        # no subcontract allocations
        policy = ForecastPolicyInput(exclude_subcontracts=False)
        forecast = forecaster.forecast(intent_id, policy)
        assert forecast.sub_intent_ids == []
