"""Tests for proof_cost_optimizer module."""

import pytest

from agent_environment_lab.ai_native.proof_cost_optimizer import (
    ProofCostOptimizer,
    ProofOptimizationContext,
    OptimizationDecision,
    VerificationDepth,
    PolicyDeniedError,
    InsufficientBudgetError,
)
from agent_environment_lab.ai_native.cost_model import RiskEstimate, CostModel
from agent_environment_lab.ai_native.constraint_field import ConstraintField
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_risk(overall: str = "low") -> RiskEstimate:
    """Create a simple RiskEstimate for testing."""
    if overall == "low":
        return RiskEstimate(
            reversibility=0.1,
            external_side_effects=0.0,
            money_at_risk=0.0,
            sensitive_data=0.0,
            overall_risk="low",
        )
    elif overall == "medium":
        return RiskEstimate(
            reversibility=0.4,
            external_side_effects=0.3,
            money_at_risk=0.2,
            sensitive_data=0.1,
            overall_risk="medium",
        )
    else:  # high
        return RiskEstimate(
            reversibility=0.7,
            external_side_effects=0.6,
            money_at_risk=0.5,
            sensitive_data=0.4,
            overall_risk="high",
        )


def make_context(
    value=100.0,
    risk="low",
    trust=0.0,
    budget=10.0,
    constrain: bool = False,
    policy_pass: bool = True,
) -> ProofOptimizationContext:
    field = None
    if constrain:
        field = ConstraintField(":memory:")
        if policy_pass:
            # Add a trivial rule that passes
            field.add_rule(
                rule_type="max_cost",
                config={"max_cost": 100.0},
            )
        else:
            field.add_rule(
                rule_type="max_cost",
                config={"max_cost": 0.0},  # will deny anything >0
            )
    return ProofOptimizationContext(
        value_at_stake=value,
        risk_estimate=make_risk(risk),
        trust_score=trust,
        available_budget=budget,
        action="commit",
        actor="test-agent",
        intent_id="test-intent-1",
        constraint_field=field,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestProofCostOptimizer:
    def test_low_risk_high_trust_low_value_gives_none(self):
        optimizer = ProofCostOptimizer()
        ctx = make_context(value=5.0, risk="low", trust=6.0, budget=10.0)
        decision = optimizer.optimize(ctx)
        assert decision.depth == VerificationDepth.NONE
        assert decision.estimated_cost == 0.0
        assert decision.passed is True

    def test_medium_risk_moderate_value_gives_standard(self):
        optimizer = ProofCostOptimizer()
        ctx = make_context(value=150.0, risk="medium", trust=2.0, budget=10.0)
        decision = optimizer.optimize(ctx)
        assert decision.depth == VerificationDepth.STANDARD
        # cost should be 2.0 (default)
        assert decision.estimated_cost == 2.0
        assert decision.passed

    def test_high_risk_demands_deep_unless_high_trust(self):
        optimizer = ProofCostOptimizer()
        # high risk, low trust -> deep
        ctx = make_context(value=200.0, risk="high", trust=1.0, budget=15.0)
        decision = optimizer.optimize(ctx)
        assert decision.depth == VerificationDepth.DEEP

        # high risk, very high trust -> still standard (threshold >6)
        ctx2 = make_context(value=200.0, risk="high", trust=7.0, budget=15.0)
        assert optimizer.optimize(ctx2).depth == VerificationDepth.STANDARD

    def test_budget_constraint_downgrades_depth(self):
        optimizer = ProofCostOptimizer()
        # Want deep (cost 10) but only have 3 -> downgrade to standard (cost 2)
        ctx = make_context(value=1000.0, risk="high", trust=0.0, budget=3.0)
        decision = optimizer.optimize(ctx)
        assert decision.depth == VerificationDepth.STANDARD
        assert decision.estimated_cost == 2.0
        assert decision.passed

    def test_insufficient_budget_for_any_depth_raises(self):
        optimizer = ProofCostOptimizer()
        ctx = make_context(value=100.0, risk="medium", trust=2.0, budget=0.3)
        # BASIC costs 0.5, NONE costs 0.0, but we have budget 0.3 < 0.5, but NONE is 0.0 so it should pick NONE.
        # To trigger InsufficientBudgetError we need to set a custom cost map where NONE costs > budget.
        expensive_costs = {
            VerificationDepth.NONE: 1.0,
            VerificationDepth.BASIC: 2.0,
        }
        optimizer = ProofCostOptimizer(depth_costs=expensive_costs)
        ctx = make_context(value=5.0, risk="low", trust=6.0, budget=0.5)
        with pytest.raises(InsufficientBudgetError):
            optimizer.optimize(ctx)

    def test_policy_denies_and_raises(self):
        optimizer = ProofCostOptimizer()
        ctx = make_context(value=10.0, risk="low", trust=8.0, budget=10.0,
                           constrain=True, policy_pass=False)
        with pytest.raises(PolicyDeniedError):
            optimizer.optimize(ctx)

    def test_policy_allows_when_ok(self):
        optimizer = ProofCostOptimizer()
        ctx = make_context(value=10.0, risk="low", trust=8.0, budget=10.0,
                           constrain=True, policy_pass=True)
        decision = optimizer.optimize(ctx)
        assert decision.passed

    def test_decision_persists_to_causal_ledger(self, tmp_path):
        ledger_path = tmp_path / "test.db"
        ledger = CausalLedger(str(ledger_path))
        optimizer = ProofCostOptimizer(causal_ledger=ledger)
        ctx = make_context(value=200.0, risk="high", trust=0.0, budget=15.0)
        decision = optimizer.optimize(ctx)
        # Check that an event was appended
        events = ledger.read(reverse=False)
        assert any("proof_cost_optimization" in e.event_type for e in events)

    def test_serialization_of_decision(self):
        decision = OptimizationDecision(
            decision_id="dec-1",
            depth=VerificationDepth.STANDARD,
            estimated_cost=2.0,
            reasoning="test",
            passed=True,
        )
        # Basic round-trip: just ensure fields are accessible
        assert decision.depth == VerificationDepth.STANDARD
        assert decision.estimated_cost == 2.0
        # to_dict not required, but we can test we can access fields

    def test_all_depths_are_covered(self):
        # Verify that all depth enums can be produced at some budget
        optimizer = ProofCostOptimizer()
        # NONE
        ctx = make_context(value=5.0, risk="low", trust=6.0, budget=10.0)
        assert optimizer.optimize(ctx).depth == VerificationDepth.NONE
        # BASIC
        ctx2 = make_context(value=50.0, risk="low", trust=5.0, budget=10.0)
        assert optimizer.optimize(ctx2).depth == VerificationDepth.BASIC
        # STANDARD
        ctx3 = make_context(value=150.0, risk="medium", trust=2.0, budget=10.0)
        assert optimizer.optimize(ctx3).depth == VerificationDepth.STANDARD
        # DEEP
        ctx4 = make_context(value=1000.0, risk="high", trust=1.0, budget=15.0)
        assert optimizer.optimize(ctx4).depth == VerificationDepth.DEEP
