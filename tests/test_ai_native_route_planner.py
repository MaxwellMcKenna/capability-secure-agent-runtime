"""
Tests for the RoutePlanner module.

Covers:
- Successful routing with all criteria
- Denial when no peers match capability
- Denial when cost exceeds max_cost
- Denial when reputation below min_reputation
- Denial when privacy zone mismatch
- Denial when availability below min_availability
- Denial when proof strength below min_proof_strength
- Edge case: empty peer registry
- Edge case: all peers filtered out
- Serialization of decisions
"""

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import pytest

from agent_environment_lab.ai_native.route_planner import (
    RoutePlanner,
    RouteRequest,
    RouteCandidate,
    RouteDecision,
)


# ---------------------------------------------------------------------------
# Mock helpers
# ---------------------------------------------------------------------------


class MockAgentCard:
    """Minimal mock for AgentCard."""

    def __init__(
        self,
        agent_id: str,
        display_name: str,
        endpoint: str,
        capabilities: List[str],
        public_metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.agent_id = agent_id
        self.display_name = display_name
        self.endpoint = endpoint
        self.capabilities = capabilities
        self.public_metadata = public_metadata or {}


class MockPeerRegistry:
    """Mock PeerRegistry that returns cards from a list."""

    def __init__(self, cards: Optional[List[MockAgentCard]] = None) -> None:
        self._cards = cards or []

    def find_by_capability(self, capability: str) -> List[MockAgentCard]:
        return [c for c in self._cards if capability in c.capabilities]


class MockReputationLedger:
    """Mock ReputationLedger with configurable scores and summaries."""

    def __init__(self) -> None:
        self._scores: Dict[str, float] = {}
        self._summaries: Dict[str, Dict[str, Any]] = {}

    def set_score(self, agent_id: str, score: float) -> None:
        self._scores[agent_id] = score

    def score(self, agent_id: str) -> float:
        return self._scores.get(agent_id, 0.0)

    def set_summary(self, agent_id: str, summary: Dict[str, Any]) -> None:
        self._summaries[agent_id] = summary

    def summarize(self, agent_id: str) -> Dict[str, Any]:
        return self._summaries.get(agent_id, {"score": 0.0, "successes": 0, "failures": 0, "total_events": 0})


class MockAgentMarket:
    """Mock AgentMarket with configurable listings."""

    def __init__(self) -> None:
        self._listings: Dict[str, List[Any]] = {}

    def set_listings(self, seller_id: str, listings: List[Any]) -> None:
        self._listings[seller_id] = listings

    def list_listings(self, status: str = "active", seller_id: Optional[str] = None) -> List[Any]:
        if seller_id is not None:
            return self._listings.get(seller_id, [])
        result = []
        for lst in self._listings.values():
            result.extend(lst)
        return result


class MockListing:
    """Minimal mock for a market listing."""

    def __init__(
        self,
        price: float,
        required_capabilities: List[str],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.price = price
        self.required_capabilities = required_capabilities
        self.metadata = metadata or {}


class MockCostModel:
    """Mock CostModel with configurable cost estimates."""

    def __init__(self) -> None:
        self._costs: Dict[str, float] = {}

    def set_cost(self, capability: str, agent_id: str, cost: float) -> None:
        self._costs[(capability, agent_id)] = cost

    def estimate_cost(self, capability: str, agent_id: str) -> float:
        return self._costs.get((capability, agent_id), 0.0)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Return a temporary database path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def peer_registry() -> MockPeerRegistry:
    """Return a mock peer registry with some test peers."""
    cards = [
        MockAgentCard(
            agent_id="agent-alpha",
            display_name="Alpha",
            endpoint="http://alpha:8080",
            capabilities=["compute", "storage"],
            public_metadata={"privacy_zone": "public"},
        ),
        MockAgentCard(
            agent_id="agent-beta",
            display_name="Beta",
            endpoint="http://beta:8080",
            capabilities=["compute", "ml"],
            public_metadata={"privacy_zone": "private"},
        ),
        MockAgentCard(
            agent_id="agent-gamma",
            display_name="Gamma",
            endpoint="http://gamma:8080",
            capabilities=["storage", "ml"],
            public_metadata={"privacy_zone": "public"},
        ),
        MockAgentCard(
            agent_id="agent-delta",
            display_name="Delta",
            endpoint="http://delta:8080",
            capabilities=["compute"],
            public_metadata={"privacy_zone": "restricted"},
        ),
    ]
    return MockPeerRegistry(cards)


@pytest.fixture
def reputation_ledger() -> MockReputationLedger:
    """Return a mock reputation ledger with scores."""
    ledger = MockReputationLedger()
    ledger.set_score("agent-alpha", 8.0)
    ledger.set_score("agent-beta", 9.0)
    ledger.set_score("agent-gamma", 7.0)
    ledger.set_score("agent-delta", 6.0)

    ledger.set_summary("agent-alpha", {"score": 8.0, "successes": 80, "failures": 20, "total_events": 100})
    ledger.set_summary("agent-beta", {"score": 9.0, "successes": 90, "failures": 10, "total_events": 100})
    ledger.set_summary("agent-gamma", {"score": 7.0, "successes": 70, "failures": 30, "total_events": 100})
    ledger.set_summary("agent-delta", {"score": 6.0, "successes": 60, "failures": 40, "total_events": 100})
    return ledger


@pytest.fixture
def agent_market() -> MockAgentMarket:
    """Return a mock agent market with listings."""
    market = MockAgentMarket()
    market.set_listings("agent-alpha", [
        MockListing(price=5.0, required_capabilities=["compute"], metadata={"availability": 0.95}),
        MockListing(price=3.0, required_capabilities=["storage"], metadata={"availability": 0.90}),
    ])
    market.set_listings("agent-beta", [
        MockListing(price=8.0, required_capabilities=["compute"], metadata={"availability": 0.99}),
        MockListing(price=10.0, required_capabilities=["ml"], metadata={"availability": 0.85}),
    ])
    market.set_listings("agent-gamma", [
        MockListing(price=2.0, required_capabilities=["storage"], metadata={"availability": 0.80}),
        MockListing(price=6.0, required_capabilities=["ml"], metadata={"availability": 0.75}),
    ])
    market.set_listings("agent-delta", [
        MockListing(price=4.0, required_capabilities=["compute"], metadata={"availability": 0.70}),
    ])
    return market


@pytest.fixture
def cost_model() -> MockCostModel:
    """Return a mock cost model with estimates."""
    model = MockCostModel()
    model.set_cost("compute", "agent-alpha", 5.0)
    model.set_cost("compute", "agent-beta", 8.0)
    model.set_cost("compute", "agent-delta", 4.0)
    model.set_cost("storage", "agent-alpha", 3.0)
    model.set_cost("storage", "agent-gamma", 2.0)
    model.set_cost("ml", "agent-beta", 10.0)
    model.set_cost("ml", "agent-gamma", 6.0)
    return model


@pytest.fixture
def planner(
    db_path: str,
    peer_registry: MockPeerRegistry,
    reputation_ledger: MockReputationLedger,
    agent_market: MockAgentMarket,
    cost_model: MockCostModel,
) -> RoutePlanner:
    """Return a RoutePlanner with mocked dependencies."""
    return RoutePlanner(
        peer_registry=peer_registry,
        reputation_ledger=reputation_ledger,
        agent_market=agent_market,
        cost_model=cost_model,
        db_path=db_path,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRoutePlanner:
    """Tests for RoutePlanner."""

    def test_route_success_compute(self, planner: RoutePlanner) -> None:
        """Test successful routing for compute capability."""
        request = RouteRequest(required_capability="compute")
        decision = planner.route(request)

        assert decision.accepted is True
        assert decision.candidate is not None
        assert decision.candidate.capability == "compute"
        # agent-alpha should rank highest: rep=8.0, cost=5.0, avail=0.95, proof=0.8
        # rank = 80 - 5 + 4.75 + 2.4 = 82.15
        # agent-beta: rep=9.0, cost=8.0, avail=0.99, proof=0.9
        # rank = 90 - 8 + 4.95 + 2.7 = 89.65
        # agent-delta: rep=6.0, cost=4.0, avail=0.7, proof=0.6
        # rank = 60 - 4 + 3.5 + 1.8 = 61.3
        # So agent-beta should win
        assert decision.candidate.agent_id == "agent-beta"
        assert decision.request_id == request.request_id

    def test_route_success_storage(self, planner: RoutePlanner) -> None:
        """Test successful routing for storage capability."""
        request = RouteRequest(required_capability="storage")
        decision = planner.route(request)

        assert decision.accepted is True
        assert decision.candidate is not None
        assert decision.candidate.capability == "storage"
        # agent-alpha: rep=8.0, cost=3.0, avail=0.9, proof=0.8
        # rank = 80 - 3 + 4.5 + 2.4 = 83.9
        # agent-gamma: rep=7.0, cost=2.0, avail=0.8, proof=0.7
        # rank = 70 - 2 + 4.0 + 2.1 = 74.1
        # So agent-alpha should win
        assert decision.candidate.agent_id == "agent-alpha"

    def test_route_success_ml(self, planner: RoutePlanner) -> None:
        """Test successful routing for ml capability."""
        request = RouteRequest(required_capability="ml")
        decision = planner.route(request)

        assert decision.accepted is True
        assert decision.candidate is not None
        assert decision.candidate.capability == "ml"
        # agent-beta: rep=9.0, cost=10.0, avail=0.85, proof=0.9
        # rank = 90 - 10 + 4.25 + 2.7 = 86.95
        # agent-gamma: rep=7.0, cost=6.0, avail=0.75, proof=0.7
        # rank = 70 - 6 + 3.75 + 2.1 = 69.85
        # So agent-beta should win
        assert decision.candidate.agent_id == "agent-beta"

    def test_route_no_matching_capability(self, planner: RoutePlanner) -> None:
        """Test denial when no peer has the required capability."""
        request = RouteRequest(required_capability="nonexistent")
        decision = planner.route(request)

        assert decision.accepted is False
        assert decision.candidate is None
        assert "No matching peer found" in decision.reason

    def test_route_cost_exceeds_max(self, planner: RoutePlanner) -> None:
        """Test denial when all peers exceed max_cost."""
        request = RouteRequest(required_capability="compute", max_cost=3.0)
        decision = planner.route(request)

        assert decision.accepted is False
        assert decision.candidate is None
        assert "No matching peer found" in decision.reason

    def test_route_reputation_below_min(self, planner: RoutePlanner) -> None:
        """Test denial when all peers have reputation below min_reputation."""
        request = RouteRequest(required_capability="compute", min_reputation=9.5)
        decision = planner.route(request)

        assert decision.accepted is False
        assert decision.candidate is None
        assert "No matching peer found" in decision.reason

    def test_route_privacy_zone_mismatch(self, planner: RoutePlanner) -> None:
        """Test denial when no peer matches required privacy zone."""
        request = RouteRequest(
            required_capability="compute",
            required_privacy_zone="secret",
        )
        decision = planner.route(request)

        assert decision.accepted is False
        assert decision.candidate is None
        assert "No matching peer found" in decision.reason

    def test_route_privacy_zone_match(self, planner: RoutePlanner) -> None:
        """Test successful routing with privacy zone filter."""
        request = RouteRequest(
            required_capability="compute",
            required_privacy_zone="private",
        )
        decision = planner.route(request)

        assert decision.accepted is True
        assert decision.candidate is not None
        assert decision.candidate.privacy_zone == "private"
        assert decision.candidate.agent_id == "agent-beta"

    def test_route_availability_below_min(self, planner: RoutePlanner) -> None:
        """Test denial when all peers have availability below min_availability."""
        request = RouteRequest(required_capability="compute", min_availability=1.0)
        decision = planner.route(request)

        assert decision.accepted is False
        assert decision.candidate is None
        assert "No matching peer found" in decision.reason

    def test_route_proof_strength_below_min(self, planner: RoutePlanner) -> None:
        """Test denial when all peers have proof strength below min_proof_strength."""
        request = RouteRequest(required_capability="compute", min_proof_strength=0.95)
        decision = planner.route(request)

        assert decision.accepted is False
        assert decision.candidate is None
        assert "No matching peer found" in decision.reason

    def test_route_empty_peer_registry(self, db_path: str) -> None:
        """Test routing with an empty peer registry."""
        empty_registry = MockPeerRegistry([])
        ledger = MockReputationLedger()
        market = MockAgentMarket()
        cost = MockCostModel()

        planner = RoutePlanner(
            peer_registry=empty_registry,
            reputation_ledger=ledger,
            agent_market=market,
            cost_model=cost,
            db_path=db_path,
        )

        request = RouteRequest(required_capability="compute")
        decision = planner.route(request)

        assert decision.accepted is False
        assert decision.candidate is None
        assert "No matching peer found" in decision.reason

        planner.close()

    def test_route_all_filtered_out(self, planner: RoutePlanner) -> None:
        """Test denial when all peers are filtered out by combined constraints."""
        request = RouteRequest(
            required_capability="compute",
            max_cost=1.0,
            min_reputation=10.0,
        )
        decision = planner.route(request)

        assert decision.accepted is False
        assert decision.candidate is None
        assert "No matching peer found" in decision.reason

    def test_decision_history(self, planner: RoutePlanner) -> None:
        """Test that decisions are stored and retrievable."""
        request1 = RouteRequest(required_capability="compute")
        request2 = RouteRequest(required_capability="nonexistent")

        decision1 = planner.route(request1)
        decision2 = planner.route(request2)

        history = planner.get_decision_history(limit=10)
        assert len(history) >= 2

        # Check that both decisions are in history
        decision_ids = [h["decision_id"] for h in history]
        assert decision1.decision_id in decision_ids
        assert decision2.decision_id in decision_ids

        # Check that the accepted decision has candidate data
        accepted = [h for h in history if h["accepted"] == 1]
        assert len(accepted) >= 1
        assert accepted[0]["agent_id"] is not None

    def test_decision_serialization(self, planner: RoutePlanner) -> None:
        """Test that RouteDecision can be serialized to dict and back."""
        request = RouteRequest(required_capability="compute")
        decision = planner.route(request)

        # Convert to dict (simulating JSON serialization)
        decision_dict = {
            "accepted": decision.accepted,
            "candidate": {
                "agent_id": decision.candidate.agent_id,
                "display_name": decision.candidate.display_name,
                "endpoint": decision.candidate.endpoint,
                "capability": decision.candidate.capability,
                "reputation_score": decision.candidate.reputation_score,
                "cost_estimate": decision.candidate.cost_estimate,
                "availability": decision.candidate.availability,
                "proof_strength": decision.candidate.proof_strength,
                "privacy_zone": decision.candidate.privacy_zone,
                "reachable": decision.candidate.reachable,
                "rank_score": decision.candidate.rank_score,
                "explanation": decision.candidate.explanation,
            } if decision.candidate else None,
            "reason": decision.reason,
            "request_id": decision.request_id,
            "decision_id": decision.decision_id,
            "created_at": decision.created_at,
        }

        # Verify round-trip through JSON
        json_str = json.dumps(decision_dict, sort_keys=True)
        restored = json.loads(json_str)

        assert restored["accepted"] == decision.accepted
        assert restored["reason"] == decision.reason
        assert restored["request_id"] == decision.request_id
        assert restored["decision_id"] == decision.decision_id
        assert restored["candidate"]["agent_id"] == decision.candidate.agent_id
        assert restored["candidate"]["rank_score"] == decision.candidate.rank_score

    def test_route_deterministic(self, planner: RoutePlanner) -> None:
        """Test that routing is deterministic for the same inputs."""
        request = RouteRequest(required_capability="compute")

        decision1 = planner.route(request)
        decision2 = planner.route(request)

        assert decision1.accepted == decision2.accepted
        if decision1.candidate and decision2.candidate:
            assert decision1.candidate.agent_id == decision2.candidate.agent_id
            assert decision1.candidate.rank_score == decision2.candidate.rank_score

    def test_route_with_all_constraints(self, planner: RoutePlanner) -> None:
        """Test routing with all constraints set."""
        request = RouteRequest(
            required_capability="compute",
            max_cost=10.0,
            min_reputation=5.0,
            required_privacy_zone="public",
            min_availability=0.5,
            min_proof_strength=0.5,
        )
        decision = planner.route(request)

        assert decision.accepted is True
        assert decision.candidate is not None
        # Only agent-alpha and agent-delta have compute + public/restricted
        # agent-alpha: public, rep=8.0, cost=5.0, avail=0.95, proof=0.8 -> rank=82.15
        # agent-delta: restricted, so filtered out by privacy zone
        # So agent-alpha should win
        assert decision.candidate.agent_id == "agent-alpha"
        assert decision.candidate.privacy_zone == "public"

    def test_close(self, planner: RoutePlanner) -> None:
        """Test that close() does not raise."""
        planner.close()  # Should not raise

    def test_route_candidate_fields(self, planner: RoutePlanner) -> None:
        """Test that RouteCandidate has all expected fields."""
        request = RouteRequest(required_capability="compute")
        decision = planner.route(request)

        assert decision.candidate is not None
        candidate = decision.candidate

        # All fields should be populated
        assert candidate.agent_id
        assert candidate.display_name
        assert candidate.endpoint
        assert candidate.capability == "compute"
        assert isinstance(candidate.reputation_score, float)
        assert isinstance(candidate.cost_estimate, float)
        assert isinstance(candidate.availability, float)
        assert isinstance(candidate.proof_strength, float)
        assert candidate.privacy_zone
        assert candidate.reachable is True
        assert isinstance(candidate.rank_score, float)
        assert candidate.explanation

    def test_route_decision_fields(self, planner: RoutePlanner) -> None:
        """Test that RouteDecision has all expected fields."""
        request = RouteRequest(required_capability="compute")
        decision = planner.route(request)

        assert decision.accepted is True
        assert decision.candidate is not None
        assert decision.reason
        assert decision.request_id == request.request_id
        assert decision.decision_id
        assert decision.created_at

        # Denied decision
        request2 = RouteRequest(required_capability="nonexistent")
        decision2 = planner.route(request2)

        assert decision2.accepted is False
        assert decision2.candidate is None
        assert decision2.reason
        assert decision2.request_id == request2.request_id
        assert decision2.decision_id
        assert decision2.created_at
