"""
Tests for the economic operating acceptance suite (DS-339).

Exercises each scenario individually and the full suite runner.
Ensures that authority, money, side effects, and cross-component
operations behave correctly and that risky cases fail closed.
"""

import pytest
from agent_environment_lab.ai_native.economic_operating_acceptance_suite import (
    EconomicOperatingScenarioRunner,
    ScenarioResult,
    run_suite_and_collect,
)

from agent_environment_lab.ai_native.resource_portfolio_model import (
    ResourcePortfolioModel,
    InsufficientPortfolioResourceError,
    AuthorityDeniedError as PortfolioAuthorityDeniedError,
)
from agent_environment_lab.ai_native.proof_cost_optimizer import PolicyDeniedError
from agent_environment_lab.ai_native.reputation_liquidity_model import AuthorityDeniedError
from agent_environment_lab.ai_native.settlement_risk_reserve import (
    InsufficientReserveError,
    MissingProofError,
)
from agent_environment_lab.ai_native.market_stress_replay import VerifierOutageError


# ---------------------------------------------------------------------------
# Tests for each scenario (they can run independently)
# ---------------------------------------------------------------------------

class TestPortfolioScenario:
    def test_run_portfolio(self):
        runner = EconomicOperatingScenarioRunner()
        res = runner.scenario_portfolio_allocations()
        assert res.passed, res.message

    def test_insufficient_allocation_denied(self):
        runner = EconomicOperatingScenarioRunner()
        runner.register_agent("agent-p", balance=1000)
        runner.create_portfolio("pf-x", "agent-p", intent_id="i1",
                                budget=100.0, compute=0.0)
        model = runner.portfolio_model
        model.activate_portfolio("pf-x", "suite")
        # Attempt to allocate more than allowed
        with pytest.raises(InsufficientPortfolioResourceError):
            model.allocate("pf-x", "budget", 200.0, proof_ref="p1",
                           capability_proof="suite")


class TestPricingScenario:
    def test_run_pricing(self):
        runner = EconomicOperatingScenarioRunner()
        res = runner.scenario_pricing_quote_workflow()
        assert res.passed, res.message

    def test_pricing_state_machine_enforced(self):
        runner = EconomicOperatingScenarioRunner()
        runner.register_agent("buyer", 100)
        runner.register_agent("seller", 0)
        runner.market.create_listing(seller_id="seller", affordance_name="x", price=1.0)
        quote = runner.pricing_engine.create_quote({
            "required_capabilities": [],
            "seller_id": "seller",
        })
        # Jump directly to commit without accept -> should fail
        from agent_environment_lab.ai_native.dynamic_work_pricing import InvalidStateTransitionError
        with pytest.raises(InvalidStateTransitionError):
            runner.pricing_engine.commit(quote)


class TestProofCostScenario:
    def test_run_proof_cost(self):
        runner = EconomicOperatingScenarioRunner()
        res = runner.scenario_proof_cost_decision()
        assert res.passed, res.message

    def test_policy_denies_deep_if_constrained(self):
        from agent_environment_lab.ai_native.cost_model import RiskEstimate
        from agent_environment_lab.ai_native.proof_cost_optimizer import (
            ProofCostOptimizer,
            ProofOptimizationContext,
        )
        from agent_environment_lab.ai_native.constraint_field import ConstraintField

        field = ConstraintField(":memory:")
        field.add_rule(rule_type="max_cost", config={"max_cost": 0.0})  # deny any cost
        optimizer = ProofCostOptimizer()
        ctx = ProofOptimizationContext(
            value_at_stake=500.0,
            risk_estimate=RiskEstimate(overall_risk="medium"),
            trust_score=5.0,
            available_budget=100.0,
            constraint_field=field,
        )
        with pytest.raises(PolicyDeniedError):
            optimizer.optimize(ctx)


class TestReputationScenario:
    def test_run_reputation(self):
        runner = EconomicOperatingScenarioRunner()
        res = runner.scenario_reputation_impacts_market()
        assert res.passed, res.message

    def test_policy_denies_reputation_query(self):
        from agent_environment_lab.ai_native.reputation_liquidity_model import ReputationLiquidityModel
        from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
        graph = ReputationGraph(":memory:")
        graph.add_node(ReputationNode("a", "agent", "A"))
        model = ReputationLiquidityModel(graph, policy_check=lambda a, agent, proof: False)
        with pytest.raises(AuthorityDeniedError):
            model.route_selection_weight("a", "cap-code")


class TestAntiSybilScenario:
    def test_run_anti_sybil(self):
        runner = EconomicOperatingScenarioRunner()
        res = runner.scenario_anti_sybil_detection()
        assert res.passed, res.message

    def test_no_sybil_cluster_without_data(self):
        from agent_environment_lab.ai_native.anti_sybil_reputation_checks import AntiSybilReputationChecker
        from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
        graph = ReputationGraph(":memory:")
        graph.add_node(ReputationNode("x", "agent", "X"))
        graph.add_node(ReputationNode("y", "agent", "Y"))
        checker = AntiSybilReputationChecker(reputation_graph=graph)
        clusters = checker.detect_sybil_clusters()
        assert clusters == []


class TestReserveScenario:
    def test_run_reserve(self):
        runner = EconomicOperatingScenarioRunner()
        res = runner.scenario_settlement_risk_reserve()
        assert res.passed, res.message

    def test_allocate_without_proof_fails(self):
        runner = EconomicOperatingScenarioRunner()
        runner.reserve.initialize(100.0)
        with pytest.raises(MissingProofError):
            runner.reserve.allocate("dispute", 10.0, proof={})


class TestStressReplayScenario:
    def test_run_stress(self):
        runner = EconomicOperatingScenarioRunner()
        res = runner.scenario_stress_replay_integration()
        assert res.passed, res.message

    def test_outage_blocks_bid(self):
        runner = EconomicOperatingScenarioRunner()
        sr = runner.stress_replay
        sr.add_agent("s", balance=10)
        li = sr.create_listing("s", "t", price=5.0, verifier="v")
        sr.add_agent("b", balance=5)
        sr.simulate_verifier_outage("v", down=True)
        with pytest.raises(VerifierOutageError):
            sr.place_bid("b", li.listing_id)


# ---------------------------------------------------------------------------
# Full suite runner
# ---------------------------------------------------------------------------

class TestFullSuite:
    def test_run_all_passes(self):
        runner = EconomicOperatingScenarioRunner()
        results = runner.run_all()
        for name, res in results.items():
            assert res.passed, f"Scenario {name} failed: {res.message}"

    def test_collect_fn_returns_dict(self):
        summary = run_suite_and_collect()
        assert isinstance(summary, dict)
        assert "portfolio" in summary
        assert summary["portfolio"]["passed"] is True
