"""
Tests for reputation liquidity model (DS-335).

Covers:
- route_selection_weight (high reputation agent vs. low)
- pricing_multiplier
- dispute_outcome_weight
- market_access threshold
- policy denial
- query logging and serialization
- edge cases (agent not found)
"""

import pytest
from unittest.mock import MagicMock

from agent_environment_lab.ai_native.reputation_liquidity_model import (
    ReputationLiquidityModel,
    AuthorityDeniedError,
    LiquidityQueryRecord,
)
from agent_environment_lab.ai_native.reputation_graph import (
    ReputationGraph,
    ReputationNode,
    ReputationScore,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_graph(with_agents: bool = True) -> ReputationGraph:
    """Create a fresh ReputationGraph and optionally add some agent nodes."""
    g = ReputationGraph(":memory:")
    if with_agents:
        g.add_node(ReputationNode("agent-a", "agent", "Agent A"))
        g.add_node(ReputationNode("agent-b", "agent", "Agent B"))
        g.add_node(ReputationNode("agent-c", "agent", "Agent C"))
        # Add capability node
        g.add_node(ReputationNode("cap-code", "capability", "Code Generation"))
    return g


def _add_edges_for_high_reputation(graph: ReputationGraph, agent_id: str, capability_id: str):
    """Give the agent high reputation for a capability."""
    graph.record_success(agent_id, capability_id, weight=5.0)
    graph.record_endorsement("agent-b", agent_id, weight=3.0)
    graph.record_verification_pass("verifier-1", agent_id, weight=4.0)


def _add_edges_for_low_reputation(graph: ReputationGraph, agent_id: str, capability_id: str):
    """Give the agent low reputation for a capability."""
    graph.record_failure(agent_id, capability_id, weight=3.0)
    graph.record_dispute("agent-c", agent_id, weight=2.0)


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def graph():
    return _create_graph()


@pytest.fixture
def model(graph):
    return ReputationLiquidityModel(graph)


# ---------------------------------------------------------------------------
# Tests: route_selection_weight
# ---------------------------------------------------------------------------

class TestRouteSelectionWeight:
    def test_high_reputation_agent_gets_high_weight(self, graph, model):
        _add_edges_for_high_reputation(graph, "agent-a", "cap-code")
        weight = model.route_selection_weight("agent-a", "cap-code")
        # With high reputation score, weight should be > 1.5 likely
        assert weight > 1.5

    def test_low_reputation_agent_gets_low_weight(self, graph, model):
        _add_edges_for_low_reputation(graph, "agent-c", "cap-code")
        weight = model.route_selection_weight("agent-c", "cap-code")
        # Low reputation -> weight < 1.0
        assert weight < 1.0

    def test_unknown_agent_returns_neutral(self, model):
        weight = model.route_selection_weight("unknown", "cap-code")
        assert 0.9 <= weight <= 1.1

    def test_missing_capability_node_returns_neutral(self, graph, model):
        weight = model.route_selection_weight("agent-a", "nonexistent-cap")
        assert 0.9 <= weight <= 1.1


# ---------------------------------------------------------------------------
# Tests: pricing_multiplier
# ---------------------------------------------------------------------------

class TestPricingMultiplier:
    def test_high_reputation_discounts_price(self, graph, model):
        # Give agent-a high overall reputation
        graph.record_success("agent-a", "cap-code", weight=10.0)
        graph.record_endorsement("agent-b", "agent-a", weight=5.0)
        multiplier = model.pricing_multiplier("agent-a")
        # multiplier should be < 1.0 (discount)
        assert multiplier < 1.0

    def test_low_reputation_premium(self, graph, model):
        graph.record_failure("agent-c", "cap-code", weight=8.0)
        graph.record_dispute("agent-b", "agent-c", weight=4.0)
        multiplier = model.pricing_multiplier("agent-c")
        assert multiplier > 1.0

    def test_neutral_agent_medium_multiplier(self, model):
        mult = model.pricing_multiplier("agent-b")
        assert 0.5 <= mult <= 2.0


# ---------------------------------------------------------------------------
# Tests: dispute_outcome_weight
# ---------------------------------------------------------------------------

class TestDisputeOutcomeWeight:
    def test_claimant_higher_reputation_wins(self, graph, model):
        graph.record_success("agent-a", "cap-code", weight=5.0)
        graph.record_success("verifier-1", "agent-a", weight=4.0)
        weight = model.dispute_outcome_weight("agent-a", "agent-c")
        assert weight > 0.5

    def test_respondent_higher_reputation_loses(self, graph, model):
        graph.record_success("agent-c", "cap-code", weight=5.0)
        weight = model.dispute_outcome_weight("agent-b", "agent-c")
        assert weight < 0.5

    def test_with_history_bi_directional(self, graph, model):
        # Give good bidirectional interaction
        graph.record_success("agent-a", "agent-b", weight=3.0)
        graph.record_success("agent-b", "agent-a", weight=3.0)
        weight = model.dispute_outcome_weight("agent-a", "agent-b")
        # Should lean slightly toward claimant because of good bilateral history
        assert weight >= 0.5

    def test_with_failed_history(self, graph, model):
        graph.record_failure("agent-a", "agent-b", weight=5.0)
        weight = model.dispute_outcome_weight("agent-a", "agent-b")
        assert weight <= 0.5


# ---------------------------------------------------------------------------
# Tests: market_access
# ---------------------------------------------------------------------------

class TestMarketAccess:
    def test_high_reputation_grants_access(self, graph, model):
        graph.record_success("agent-a", "cap-code", weight=10.0)
        assert model.market_access("agent-a") is True

    def test_low_reputation_denies_access(self, graph, model):
        # Set very negative reputation
        graph.record_failure("agent-c", "cap-code", weight=20.0)
        assert model.market_access("agent-c") is False

    def test_custom_threshold(self, graph):
        model_custom = ReputationLiquidityModel(
            graph,
            market_reputation_threshold=0.8,
        )
        # By default, agent-b has no edges -> score 0 -> norm 0.5, not enough
        assert model_custom.market_access("agent-b") is False
        # Boost agent-b
        graph.record_success("agent-b", "cap-code", weight=20.0)
        assert model_custom.market_access("agent-b") is True


# ---------------------------------------------------------------------------
# Tests: policy enforcement
# ---------------------------------------------------------------------------

class TestPolicyEnforcement:
    def test_deny_all_policy_raises(self, graph):
        def deny_all(action, agent, proof):
            return False
        model = ReputationLiquidityModel(graph, policy_check=deny_all)
        with pytest.raises(AuthorityDeniedError):
            model.route_selection_weight("agent-a", "cap-code")

    def test_allow_all_policy(self, graph):
        def allow_all(action, agent, proof):
            return True
        model = ReputationLiquidityModel(graph, policy_check=allow_all)
        # Should not raise
        weight = model.route_selection_weight("agent-a", "cap-code")
        assert 0.0 <= weight <= 2.0


# ---------------------------------------------------------------------------
# Tests: query logging
# ---------------------------------------------------------------------------

class TestQueryLogging:
    def test_queries_are_recorded(self, model):
        model.route_selection_weight("agent-a", "cap-code")
        model.pricing_multiplier("agent-a")
        log = model.query_log()
        assert len(log) == 2
        assert log[0].action == "route_selection"
        assert log[1].action == "pricing"
        assert log[0].agent_id == "agent-a"

    def test_query_record_to_dict(self, model):
        model.market_access("agent-a")
        log = model.query_log()
        d = log[0].to_dict()
        assert d["action"] == "market_access"
        assert d["agent_id"] == "agent-a"
        assert isinstance(d["result"], bool)

    def test_query_record_roundtrip(self, model):
        model.dispute_outcome_weight("agent-a", "agent-b")
        log = model.query_log()
        rec = log[0]
        d = rec.to_dict()
        rec2 = LiquidityQueryRecord.from_dict(d)
        assert rec2.agent_id == rec.agent_id
        assert rec2.result == rec.result

    def test_clear_query_log(self, model):
        model.route_selection_weight("agent-a", "cap-code")
        assert len(model.query_log()) == 1
        model.clear_query_log()
        assert len(model.query_log()) == 0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_agent_not_in_graph_does_not_crash(self, model):
        weight = model.route_selection_weight("ghost", "cap-code")
        assert 0.0 <= weight <= 2.0
        assert model.pricing_multiplier("ghost") == pytest.approx(1.25)  # neutral norm 0.5 -> mult=2-0.75=1.25
        assert model.market_access("ghost") is False  # norm 0.0 < threshold 0.3

    def test_dispute_with_unknown_opponent(self, model):
        weight = model.dispute_outcome_weight("agent-a", "unknown")
        assert 0.0 <= weight <= 1.0

    def test_max_weight_bounds(self, graph, model):
        # Force extremely high reputation
        graph.record_success("agent-a", "cap-code", weight=100.0)
        graph.record_success("agent-a", "cap-code", weight=100.0)
        weight = model.route_selection_weight("agent-a", "cap-code")
        assert weight == pytest.approx(2.0)  # capped at 2.0

    def test_min_weight_bounds(self, graph, model):
        # Extremely negative reputation
        graph.record_failure("agent-c", "cap-code", weight=100.0)
        weight = model.route_selection_weight("agent-c", "cap-code")
        assert weight == pytest.approx(0.0)

    def test_multiple_queries_same_agent(self, graph, model):
        model.route_selection_weight("agent-a", "cap-code")
        model.route_selection_weight("agent-a", "cap-code")
        assert len(model.query_log()) == 2
        # The second call should still record a new entry
