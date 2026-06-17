"""
Economic Operating Acceptance Suite (DS-339)

Integrated acceptance tests that exercise portfolios, pricing, incentives,
proof-cost choices, reputation, anti-sybil checks, settlement risk reserves,
and stress replay together.  Demonstrates that compute, proof, attention,
money, trust, and reputation can be allocated like operating resources.

All authority-bearing, money-moving, or side-effect-causing operations
require explicit policy/capability/proof inputs so that later waves can
inspect, replay, or verify every state transition.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .resource_portfolio_model import ResourcePortfolioModel, create_full_portfolio
from .dynamic_work_pricing import DynamicWorkPricing, PricingQuote
from .incentive_alignment_simulator import IncentiveAlignmentSimulator
from .proof_cost_optimizer import (
    ProofCostOptimizer,
    ProofOptimizationContext,
    OptimizationDecision,
)
from .reputation_liquidity_model import ReputationLiquidityModel
from .reputation_graph import ReputationGraph, ReputationNode
from .anti_sybil_reputation_checks import AntiSybilReputationChecker
from .settlement_risk_reserve import SettlementRiskReserve
from .market_stress_replay import MarketStressReplay
from .escrow import EscrowLedger
from .market import AgentMarket
from .dispute import DisputeResolver
from .reputation import ReputationLedger
from .contract import ContractStore
from .verifier_attestation import VerifierAttestationStore
from .causal_ledger import CausalLedger
from .cost_model import RiskEstimate, CostModel


# ---------------------------------------------------------------------------
# Local constants
# ---------------------------------------------------------------------------

CAPABILITY_DUMMY = {"grant_id": "economic-suite", "action": "any"}


# ---------------------------------------------------------------------------
# Runner dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ScenarioStep:
    """A single step in an acceptance scenario."""
    action: str
    params: Dict[str, Any] = field(default_factory=dict)
    expects_success: bool = True


@dataclass
class ScenarioResult:
    """Outcome of a scenario."""
    passed: bool
    message: str
    events: List[Dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# EconomicOperatingScenarioRunner
# ---------------------------------------------------------------------------


class EconomicOperatingScenarioRunner:
    """
    Runs end-to-end acceptance scenarios against the complete economic
    operating layer.  All side-effecting operations receive explicit
    capability/proof inputs.
    """

    def __init__(self) -> None:
        # In-memory stores for each subsystem
        self.escrow = EscrowLedger(":memory:")
        self.market = AgentMarket(":memory:")
        self.disputes = DisputeResolver(":memory:")
        self.reputation = ReputationLedger(":memory:")
        self.contracts = ContractStore(":memory:")
        self.attestation_store = VerifierAttestationStore(":memory:")
        self.causal = CausalLedger(":memory:")

        # Compound modules
        self.portfolio_model = ResourcePortfolioModel(":memory:")
        self.pricing_engine = DynamicWorkPricing(market=self.market, reputation_ledger=self.reputation)
        self.incentive_sim = IncentiveAlignmentSimulator(
            escrow_ledger=self.escrow,
            contract_store=self.contracts,
            dispute_resolver=self.disputes,
            reputation_ledger=self.reputation,
            causal_ledger=self.causal,
        )
        self.reputation_graph = ReputationGraph(":memory:")
        self.reputation_liquidity = ReputationLiquidityModel(
            self.reputation_graph, causal_ledger=self.causal
        )
        self.anti_sybil = AntiSybilReputationChecker(
            reputation_graph=self.reputation_graph,
            attestation_store=self.attestation_store,
            contract_store=self.contracts,
            escrow_ledger=self.escrow,
            market=self.market,
        )
        self.reserve = SettlementRiskReserve(":memory:")
        self.stress_replay = MarketStressReplay(
            self.market, self.escrow, self.disputes,
            reputation=self.reputation, causal=self.causal,
        )

        # Known agent accounts for quick lookups
        self.agent_balances: Dict[str, int] = {}

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def register_agent(self, agent_id: str, balance: int = 0) -> None:
        """Create an agent with an initial balance across all subsystems."""
        self.incentive_sim.register_agent(
            agent_id, initial_balance=balance,
            capability_proof=CAPABILITY_DUMMY,
        )
        # Also add to escrow ledger for stress replay / liquidity
        self.stress_replay.add_agent(agent_id, balance, capability_proof=CAPABILITY_DUMMY)
        self.agent_balances[agent_id] = balance
        # Add a reputation graph node for the agent
        self.reputation_graph.add_node(ReputationNode(agent_id, "agent", agent_id))

    def create_portfolio(
        self,
        portfolio_id: str,
        owner_id: str,
        intent_id: str = "",
        budget: float = 0.0,
        compute: float = 0.0,
        latency: float = 0.0,
        proof_spend: float = 0.0,
        attention: float = 0.0,
        privacy_risk: float = 0.0,
        market_capital: float = 0.0,
    ) -> None:
        """Create and activate a portfolio for an agent."""
        pf = create_full_portfolio(
            self.portfolio_model,
            owner_id=owner_id,
            intent_id=intent_id,
            budget=budget,
            compute=compute,
            latency_budget=latency,
            proof_spend=proof_spend,
            attention=attention,
            privacy_risk=privacy_risk,
            market_capital=market_capital,
            capability_proof=CAPABILITY_DUMMY.get("grant_id", "suite"),
        )
        self.portfolio_model.activate_portfolio(portfolio_id, CAPABILITY_DUMMY.get("grant_id", "suite"), reason="scenario")

    # ------------------------------------------------------------------
    # Economic flow scenarios
    # ------------------------------------------------------------------

    def scenario_portfolio_allocations(self) -> ScenarioResult:
        """Create a portfolio, allocate, commit, and settle."""
        self.register_agent("agent-port", balance=1000)
        self.create_portfolio("pf-1", "agent-port", intent_id="intent-1",
                              budget=500.0, compute=100.0, proof_spend=200.0)

        model = self.portfolio_model
        pid = "pf-1"

        # Allocate budget
        alloc1 = model.allocate(pid, "budget", 100.0, target_ref="contract-1",
                                proof_ref="proof-alloc-1",
                                capability_proof=CAPABILITY_DUMMY.get("grant_id", "suite"))
        model.commit_allocation(alloc1.allocation_id,
                                capability_proof=CAPABILITY_DUMMY.get("grant_id", "suite"))
        model.settle_allocation(alloc1.allocation_id,
                                capability_proof=CAPABILITY_DUMMY.get("grant_id", "suite"))

        # Allocate compute
        alloc2 = model.allocate(pid, "compute", 50.0, target_ref="route-2",
                                proof_ref="proof-alloc-2",
                                capability_proof=CAPABILITY_DUMMY.get("grant_id", "suite"))
        model.commit_allocation(alloc2.allocation_id,
                                capability_proof=CAPABILITY_DUMMY.get("grant_id", "suite"))

        summary = model.get_portfolio_summary(pid)
        if summary["budget_remaining"] != 400.0 or summary["compute_remaining"] != 50.0:
            return ScenarioResult(False, "Portfolio remaining mismatch")
        return ScenarioResult(True, "Portfolio allocations correct")

    def scenario_pricing_quote_workflow(self) -> ScenarioResult:
        """Create a pricing quote, propose, accept, commit, settle."""
        self.register_agent("buyer-1", 1000)
        self.register_agent("seller-1", 0)
        # Add a market listing for cost base
        self.market.create_listing(seller_id="seller-1",
                                   affordance_name="codegen",
                                   price=50.0,
                                   required_capabilities=["code"])

        query = self.pricing_engine.create_quote({
            "required_capabilities": ["code"],
            "seller_id": "seller-1",
            "proof_confidence": 0.8,
        })
        if query.price < 50.0:
            return ScenarioResult(False, "Quote price too low")

        self.pricing_engine.propose(query)
        self.pricing_engine.accept(query)
        self.pricing_engine.commit(query)
        self.pricing_engine.settle(query)
        if query.state != "SETTLED":
            return ScenarioResult(False, f"Quote state {query.state}")
        return ScenarioResult(True, "Pricing quote settled")

    def scenario_proof_cost_decision(self) -> ScenarioResult:
        """Optimize proof depth given risk, value, trust."""
        optimizer = ProofCostOptimizer()
        risk = RiskEstimate(
            reversibility=0.9, external_side_effects=0.8,
            money_at_risk=0.7, sensitive_data=0.9, overall_risk="high",
        )
        ctx = ProofOptimizationContext(
            value_at_stake=5000.0,
            risk_estimate=risk,
            trust_score=2.0,
            available_budget=12.0,
            action="commit",
            actor="agent-port",
            intent_id="intent-1",
            constraint_field=None,
        )
        decision = optimizer.optimize(ctx)
        if decision.depth.value != "deep":
            return ScenarioResult(False, f"Expected deep, got {decision.depth.value}")
        if decision.passed and decision.estimated_cost <= 12.0:
            return ScenarioResult(True, "Deep proof chosen within budget")
        return ScenarioResult(False, "Budget or pass mismatch")

    def scenario_reputation_impacts_market(self) -> ScenarioResult:
        """Reputation liquidity should influence route weight and market access."""
        self.register_agent("high-rep", balance=100)
        self.register_agent("low-rep", balance=100)
        graph = self.reputation_graph
        high = "high-rep"
        low = "low-rep"
        # Build strong reputation for high-rep
        graph.record_success(high, "cap-code", weight=10.0)
        graph.record_endorsement("low", high, weight=5.0)
        # Low-rep gets negative
        graph.record_failure(low, "cap-code", weight=8.0)

        liq = self.reputation_liquidity
        high_weight = liq.route_selection_weight(high, "cap-code")
        low_weight = liq.route_selection_weight(low, "cap-code")
        if not (high_weight > 1.0 and low_weight < 0.5):
            return ScenarioResult(False, "Reputation weights not as expected")

        # Market access
        if not liq.market_access(high) or liq.market_access(low):
            return ScenarioResult(False, "Market access check failed")

        return ScenarioResult(True, "Reputation works for routing and access")

    def scenario_anti_sybil_detection(self) -> ScenarioResult:
        """A sybil cluster should be detected after reciprocal endorsements."""
        graph = self.reputation_graph
        # Add suspicious cluster
        for a in ["alice", "bob", "carol"]:
            graph.add_node(ReputationNode(a, "agent", a))
        # Thick mutual endorsements
        for a, b in [("alice","bob"), ("bob","alice"), ("alice","carol"), ("carol","alice"), ("bob","carol"), ("carol","bob")]:
            graph.record_endorsement(a, b, weight=0.95)
        clusters = self.anti_sybil.detect_sybil_clusters(min_cluster_size=2)
        if not clusters or clusters[0].severity not in ("medium", "high"):
            return ScenarioResult(False, "Sybil cluster not detected or low severity")
        return ScenarioResult(True, "Sybil cluster detected")

    def scenario_settlement_risk_reserve(self) -> ScenarioResult:
        """Use reserve for dispute and refund."""
        self.reserve.initialize(500.0)
        alloc = self.reserve.allocate("dispute", 100.0, proof={"grant": "suite"}, intent_id="i1")
        self.reserve.commit(alloc.allocation_id, proof={"grant": "suite"})
        # Refund half
        self.reserve.refund(alloc.allocation_id, proof={"grant": "suite"})
        # Allocate for retry
        alloc2 = self.reserve.allocate("retry", 50.0, proof={"grant": "suite"}, intent_id="i2")
        self.reserve.commit(alloc2.allocation_id, proof={"grant": "suite"})
        self.reserve.release(alloc2.allocation_id, proof={"grant": "suite"})
        remaining = self.reserve.remaining
        # After refund of 100, reserve returns to 500, then retry allocated 50, committed then released: 50 spent (released means not refunded but counted as spent? Actually released reduces allocated (since no longer reserved). After release, allocated should drop. So remaining = 500 - 0 = 500? Let's verify logic: after refund alloc1, alloc1 is refunded and not counted in allocated. Alloc2 released, also not counted. Remaining = 500. So check that.
        if remaining != 500.0:
            return ScenarioResult(False, f"Reserve remaining expected 500, got {remaining}")
        return ScenarioResult(True, "Reserve lifecycle correct")

    def scenario_stress_replay_integration(self) -> ScenarioResult:
        """Execute a stress replay scenario and verify event log."""
        sr = self.stress_replay
        sr.add_agent("host", balance=500)
        listing = sr.create_listing("host", "task", price=50.0, verifier="v1")
        sr.add_agent("guest", balance=200)
        # Verifier outage
        sr.simulate_verifier_outage("v1", down=True)
        try:
            sr.place_bid("guest", listing.listing_id)
        except Exception:
            pass
        sr.simulate_verifier_outage("v1", down=False)
        bid = sr.place_bid("guest", listing.listing_id)
        sr.accept_bid(bid.bid_id, "host")
        sr.complete_bid(bid.bid_id, success=True)
        events = sr.export_events()
        # Verify there is at least one failure event for the blocked bid
        failures = [e for e in events if "failure" in e["result"]]
        if not failures:
            return ScenarioResult(False, "No failure events recorded during outage")
        return ScenarioResult(True, "Stress replay event chain valid")

    # ------------------------------------------------------------------
    # Full acceptance suite
    # ------------------------------------------------------------------

    def run_all(self) -> Dict[str, ScenarioResult]:
        """Run every acceptance scenario and return a mapping of name -> result."""
        scenarios = {
            "portfolio": self.scenario_portfolio_allocations,
            "pricing": self.scenario_pricing_quote_workflow,
            "proof_cost": self.scenario_proof_cost_decision,
            "reputation": self.scenario_reputation_impacts_market,
            "anti_sybil": self.scenario_anti_sybil_detection,
            "reserve": self.scenario_settlement_risk_reserve,
            "stress": self.scenario_stress_replay_integration,
        }
        results: Dict[str, ScenarioResult] = {}
        for name, func in scenarios.items():
            try:
                results[name] = func()
            except Exception as e:
                results[name] = ScenarioResult(False, f"Scenario raised: {e}")
        return results


# ---------------------------------------------------------------------------
# Standalone helper for direct result serialization
# ---------------------------------------------------------------------------

def run_suite_and_collect() -> Dict[str, Any]:
    """Run the acceptance suite and return a JSON-serializable summary."""
    runner = EconomicOperatingScenarioRunner()
    raw = runner.run_all()
    summary = {}
    for name, res in raw.items():
        summary[name] = {
            "passed": res.passed,
            "message": res.message,
            "events": res.events,
        }
    return summary
