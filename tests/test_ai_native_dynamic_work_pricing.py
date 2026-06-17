"""Tests for dynamic work pricing module."""

import json
import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

from agent_environment_lab.ai_native.dynamic_work_pricing import (
    DynamicWorkPricing,
    PricingFactors,
    PricingQuote,
    PricingError,
    InvalidStateTransitionError,
)
from agent_environment_lab.ai_native.cost_model import CostModel
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_risk import RiskEngine


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _future_iso(hours: float = 1.0) -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()


def _past_iso(hours: float = 1.0) -> str:
    return (datetime.now(timezone.utc) - timedelta(hours=hours)).isoformat()


# ---------------------------------------------------------------------------
# PricingFactor tests
# ---------------------------------------------------------------------------

class TestPricingFactors:
    def test_default_values(self):
        pf = PricingFactors()
        assert pf.base_cost == 0.0
        assert pf.risk_score == 0.5

    def test_custom_values(self):
        pf = PricingFactors(base_cost=10.0, risk_score=0.8)
        assert pf.base_cost == 10.0
        assert pf.risk_score == 0.8


# ---------------------------------------------------------------------------
# PricingQuote state machine
# ---------------------------------------------------------------------------

class TestPricingQuote:
    """Test explicit state transitions."""

    @pytest.fixture
    def quote(self):
        return PricingQuote(
            quote_id="test-1",
            request={},
            price=100.0,
            currency="credits",
            factors=PricingFactors(),
        )

    def test_initial_state(self, quote):
        assert quote.state == "DRAFT"

    def test_propose(self, quote):
        quote.propose()
        assert quote.state == "PROPOSED"

    def test_accept(self, quote):
        quote.propose()
        quote.accept()
        assert quote.state == "ACCEPTED"

    def test_reject(self, quote):
        quote.reject()
        assert quote.state == "REJECTED"

    def test_commit(self, quote):
        quote.propose()
        quote.accept()
        quote.commit()
        assert quote.state == "COMMITTED"

    def test_settle(self, quote):
        quote.propose()
        quote.accept()
        quote.commit()
        quote.settle()
        assert quote.state == "SETTLED"

    def test_invalid_transition(self, quote):
        with pytest.raises(InvalidStateTransitionError):
            quote.accept()  # cannot accept DRAFT directly

    def test_terminal_state_no_op(self, quote):
        quote.reject()
        with pytest.raises(InvalidStateTransitionError):
            quote.accept()

    def test_serialization(self, quote):
        quote.propose()
        data = quote.to_dict()
        assert data["state"] == "PROPOSED"
        q2 = PricingQuote.from_dict(data)
        assert q2.quote_id == quote.quote_id
        assert q2.state == "PROPOSED"
        assert q2.price == quote.price

    def test_roundtrip_json(self, quote):
        quote.accept()
        data = json.dumps(quote.to_dict())
        raw = json.loads(data)
        q2 = PricingQuote.from_dict(raw)
        assert q2.state == "ACCEPTED"


# ---------------------------------------------------------------------------
# Price computation (isolated)
# ---------------------------------------------------------------------------

class TestComputePrice:
    def test_base_only(self):
        engine = DynamicWorkPricing()
        factors = PricingFactors(base_cost=50.0, risk_score=0.0, urgency=0.0,
                                 proof_strength=0.0, privacy_level=0.0,
                                 scarcity=0.0, reputation=1.0, delivery_success_rate=1.0)
        price = engine.compute_price(factors)
        # All multipliers are 1.0 → price = base
        assert price == 50.0

    def test_all_neutral(self):
        engine = DynamicWorkPricing()
        factors = PricingFactors(base_cost=100.0, risk_score=0.5, urgency=0.5,
                                 proof_strength=0.5, privacy_level=0.5,
                                 scarcity=0.5, reputation=0.5, delivery_success_rate=0.5)
        price = engine.compute_price(factors)
        # Each multiplier > 1, so price > base
        assert price > 100.0

    def test_extreme_high_price(self):
        engine = DynamicWorkPricing()
        factors = PricingFactors(base_cost=10.0, risk_score=1.0, urgency=1.0,
                                 proof_strength=1.0, privacy_level=1.0,
                                 scarcity=1.0, reputation=0.0, delivery_success_rate=0.0)
        price = engine.compute_price(factors)
        # All multipliers are at maximum: (1+1.2)=2.2; (1+0.8)=1.8; (1+0.5)=1.5; (1+0.3)=1.3; (1+0.6)=1.6; (1+0.4)=1.4; (1+0.5)=1.5
        # product = 2.2 * 1.8 * 1.5 * 1.3 * 1.6 * 1.4 * 1.5 ≈ 40.7; times 10 ≈ 407
        assert price > 400.0

    def test_zero_base_cost(self):
        engine = DynamicWorkPricing()
        factors = PricingFactors(base_cost=0.0, risk_score=0.5)
        price = engine.compute_price(factors)
        assert price == 0.0


# ---------------------------------------------------------------------------
# Quote creation with integration mocks
# ---------------------------------------------------------------------------

class TestQuoteCreation:
    def test_minimal_request(self):
        engine = DynamicWorkPricing()
        quote = engine.create_quote({"required_capabilities": ["test"], "proof_confidence": 0.2})
        assert quote.state == "DRAFT"
        assert quote.price >= 0.0
        assert quote.factors.proof_strength == 0.2

    def test_request_triggers_scarcity(self):
        # Provide a market with a few listings
        market = AgentMarket(":memory:")
        market.create_listing(seller_id="alice", affordance_name="d", required_capabilities=["compute"])
        market.create_listing(seller_id="bob", affordance_name="d", required_capabilities=["compute"])
        engine = DynamicWorkPricing(market=market)
        quote = engine.create_quote({"required_capabilities": ["compute"]})
        # Scarcity = 1/(1+2) = 0.333...
        assert abs(quote.factors.scarcity - 0.333333) < 0.01
        market.close()

    def test_request_with_deadline(self):
        engine = DynamicWorkPricing()
        urgent = engine.create_quote({
            "required_capabilities": ["x"],
            "deadline_iso": _past_iso(hours=-0.1),  # already past
        })
        assert urgent.factors.urgency == 1.0

        far = engine.create_quote({
            "required_capabilities": ["x"],
            "deadline_iso": _future_iso(hours=100.0),
        })
        assert far.factors.urgency < 0.1

    def test_request_accept_and_settle(self):
        engine = DynamicWorkPricing()
        quote = engine.create_quote({"required_capabilities": ["save"]})
        engine.propose(quote)
        engine.accept(quote)
        engine.commit(quote)
        engine.settle(quote)
        assert quote.state == "SETTLED"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_negative_base_cost_not_allowed_but_price_capped(self):
        engine = DynamicWorkPricing()
        factors = PricingFactors(base_cost=-50.0)
        price = engine.compute_price(factors)
        assert price == 0.0

    def test_missing_deadline_yields_urgency_zero(self):
        engine = DynamicWorkPricing()
        quote = engine.create_quote({"required_capabilities": ["a"]})
        assert quote.factors.urgency == 0.0

    def test_invalid_state_transition_raises(self):
        quote = PricingQuote(quote_id="x", request={}, price=1.0, currency="credits", factors=PricingFactors())
        with pytest.raises(InvalidStateTransitionError):
            quote.commit()  # state is DRAFT, can't commit

    def test_serialization_for_terminal_state(self):
        quote = PricingQuote(quote_id="term", request={}, price=1.0, currency="credits", factors=PricingFactors())
        quote.reject()
        data = quote.to_dict()
        q2 = PricingQuote.from_dict(data)
        assert q2.state == "REJECTED"
        with pytest.raises(InvalidStateTransitionError):
            q2.accept()
