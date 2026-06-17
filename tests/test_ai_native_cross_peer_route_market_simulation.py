"""Tests for cross_peer_route_market_simulation module."""

import json
import uuid

import pytest

from agent_environment_lab.ai_native.cross_peer_route_market_simulation import (
    DEFAULT_RANKING_WEIGHTS,
    OfferStatus,
    PeerConfig,
    RouteMarketDecision,
    RouteMarketEvent,
    RouteMarketRequest,
    RouteOffer,
    run_route_market,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_peer(
    agent_id: str,
    capabilities: list[str],
    base_cost: float = 10.0,
    reputation: float = 5.0,
    proof_strength: float = 0.8,
    privacy_zone: str = "public",
    availability: float = 1.0,
    latency: float = 20.0,
) -> PeerConfig:
    return PeerConfig(
        agent_id=agent_id,
        display_name=agent_id,
        endpoint=f"endpoint/{agent_id}",
        capabilities=capabilities,
        base_cost=base_cost,
        reputation_score=reputation,
        proof_strength=proof_strength,
        privacy_zone=privacy_zone,
        availability=availability,
        latency_ms=latency,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestRouteMarketSimulation:
    def test_successful_selection(self):
        """Best peer is selected when multiple peers are eligible."""
        p1 = _make_peer("a", ["storage"], base_cost=5.0, reputation=8.0, latency=10.0)
        p2 = _make_peer("b", ["storage"], base_cost=3.0, reputation=4.0, latency=50.0)
        p3 = _make_peer("c", ["storage"], base_cost=7.0, reputation=9.0, latency=5.0)
        req = RouteMarketRequest(required_capability="storage")

        decision = run_route_market(req, [p1, p2, p3])
        assert decision.accepted is True
        assert decision.selected_offer is not None
        # With default weights: rep*10 - cost*1 + avail*5 + proof*3 - latency*0.001
        # p1: 8*10 -5 +1*5 +0.8*3 -10*0.001 = 80 -5 +5 +2.4 -0.01 = 82.39
        # p2: 4*10 -3 +5 +2.4 -0.05 = 40 -3 +5 +2.4 -0.05 = 44.35
        # p3: 9*10 -7 +5 +2.4 -0.005 = 90 -7 +5 +2.4 -0.005 = 90.395
        assert decision.selected_offer.peer_id == "c"
        assert len(decision.all_offers) == 3
        assert decision.all_offers[0].status == OfferStatus.ACCEPTED
        assert decision.all_offers[1].status == OfferStatus.REJECTED
        assert decision.all_offers[2].status == OfferStatus.REJECTED
        # Check events: 3 created, 3 evaluated, 1 decision
        event_types = [e.event_type for e in decision.events]
        assert event_types.count("offer_created") == 3
        assert event_types.count("offer_evaluated") == 3
        assert event_types.count("decision_made") == 1

    def test_no_matching_capability(self):
        """If no peer has the required capability, decision is denied."""
        p1 = _make_peer("a", ["compute"])
        req = RouteMarketRequest(required_capability="storage")
        decision = run_route_market(req, [p1])
        assert decision.accepted is False
        assert decision.selected_offer is None
        assert len(decision.all_offers) == 0
        assert "No valid offers" in decision.reason

    def test_denial_due_to_constraints(self):
        """A peer with matching capability is rejected by max_cost."""
        p1 = _make_peer("a", ["storage"], base_cost=100.0)
        req = RouteMarketRequest(required_capability="storage", max_cost=50.0)
        decision = run_route_market(req, [p1])
        assert decision.accepted is False
        assert len(decision.all_offers) == 0

    def test_privacy_zone_filter(self):
        """Peers not in the required privacy zone are excluded."""
        p1 = _make_peer("a", ["storage"], privacy_zone="private")
        req = RouteMarketRequest(required_capability="storage", required_privacy_zone="private")
        decision = run_route_market(req, [p1])
        assert decision.accepted is True
        req2 = RouteMarketRequest(required_capability="storage", required_privacy_zone="public")
        decision2 = run_route_market(req2, [p1])
        assert decision2.accepted is False
        assert len(decision2.all_offers) == 0

    def test_proof_strength_minimum(self):
        """Peer with low proof_strength is skipped."""
        p_strong = _make_peer("a", ["storage"], proof_strength=0.95)
        p_weak = _make_peer("b", ["storage"], proof_strength=0.2)
        req = RouteMarketRequest(required_capability="storage", min_proof_strength=0.5)
        decision = run_route_market(req, [p_strong, p_weak])
        assert decision.accepted is True
        assert len(decision.all_offers) == 1
        assert decision.all_offers[0].peer_id == "a"

    def test_latency_filter(self):
        """High-latency peer is excluded when max_latency_ms is set."""
        p_fast = _make_peer("a", ["storage"], latency=10.0)
        p_slow = _make_peer("b", ["storage"], latency=500.0)
        req = RouteMarketRequest(required_capability="storage", max_latency_ms=100.0)
        decision = run_route_market(req, [p_fast, p_slow])
        assert decision.accepted is True
        assert len(decision.all_offers) == 1
        assert decision.all_offers[0].peer_id == "a"

    def test_empty_peers(self):
        """An empty peers list leads to denial."""
        req = RouteMarketRequest(required_capability="storage")
        decision = run_route_market(req, [])
        assert decision.accepted is False
        assert len(decision.all_offers) == 0

    def test_tie_breaking(self):
        """Deterministic tie-breaking by peer_id when scores are equal."""
        p1 = _make_peer("b", ["storage"], base_cost=5.0, reputation=1.0, proof_strength=0.0,
                        availability=0.0, latency=0.0)
        p2 = _make_peer("a", ["storage"], base_cost=5.0, reputation=1.0, proof_strength=0.0,
                        availability=0.0, latency=0.0)
        req = RouteMarketRequest(required_capability="storage")
        decision = run_route_market(req, [p1, p2])
        assert decision.accepted is True
        assert decision.selected_offer.peer_id == "a"  # lexicographically lower

    def test_serialization_roundtrip(self):
        """A decision with offers and events should survive a to_dict/from_dict round-trip."""
        p1 = _make_peer("peer1", ["storage"], base_cost=1.0, reputation=10.0)
        req = RouteMarketRequest(required_capability="storage")
        decision = run_route_market(req, [p1])
        serialized = decision.to_dict()
        # Verify that serialized is JSON-serializable
        json_str = json.dumps(serialized, sort_keys=True, default=str)
        reloaded = json.loads(json_str)
        new_decision = RouteMarketDecision.from_dict(reloaded)
        assert new_decision.accepted == decision.accepted
        assert new_decision.request_id == decision.request_id
        assert new_decision.reason == decision.reason
        assert new_decision.selected_offer is not None
        assert new_decision.selected_offer.offer_id == decision.selected_offer.offer_id
        assert new_decision.selected_offer.peer_id == decision.selected_offer.peer_id
        assert new_decision.selected_offer.status == decision.selected_offer.status
        assert len(new_decision.all_offers) == len(decision.all_offers)
        assert len(new_decision.events) == len(decision.events)

    def test_custom_ranking_function(self):
        """A user-supplied ranking_fn overrides the default scoring."""
        p1 = _make_peer("a", ["storage"], base_cost=10.0, reputation=1.0, proof_strength=0.0,
                        availability=0.0, latency=0.0)
        p2 = _make_peer("b", ["storage"], base_cost=100.0, reputation=100.0, proof_strength=1.0,
                        availability=1.0, latency=1000.0)
        req = RouteMarketRequest(required_capability="storage")
        # Custom function: always prefer lowest cost
        decision = run_route_market(req, [p1, p2], ranking_fn=lambda o: -o.cost)
        assert decision.accepted is True
        assert decision.selected_offer.peer_id == "a"

    def test_policy_weights_override(self):
        """Weights from request.policy.ranking_weights override defaults."""
        p1 = _make_peer("a", ["storage"], base_cost=5.0, reputation=1.0, proof_strength=0.0,
                        availability=0.0, latency=0.0)
        p2 = _make_peer("b", ["storage"], base_cost=15.0, reputation=10.0, proof_strength=1.0,
                        availability=1.0, latency=100.0)
        req = RouteMarketRequest(
            required_capability="storage",
            policy={"ranking_weights": {"cost": -1.0, "reputation": 0.0,
                                        "availability": 0.0, "proof_strength": 0.0,
                                        "latency": 0.0}},
        )
        decision = run_route_market(req, [p1, p2])
        # Under cost-only weights, p1 should win
        assert decision.selected_offer.peer_id == "a"

    def test_invalid_request_raises(self):
        """A request without a required_capability should raise ValueError."""
        with pytest.raises(ValueError):
            run_route_market(RouteMarketRequest(required_capability=""), [])

    def test_offer_serialization(self):
        """RouteOffer can be serialized and deserialized."""
        offer = RouteOffer(
            offer_id="off-1",
            peer_id="peer-x",
            required_capability="test",
            cost=1.0,
            proof_strength=0.5,
            privacy_zone="public",
            reputation_score=3.0,
            availability=0.9,
            latency_ms=10.0,
            status=OfferStatus.ACCEPTED,
            score=100.0,
            explanation="great",
            metadata={"k": "v"},
        )
        data = offer.to_dict()
        new_offer = RouteOffer.from_dict(data)
        assert new_offer.offer_id == offer.offer_id
        assert new_offer.status == OfferStatus.ACCEPTED
        assert new_offer.score == 100.0
        assert new_offer.metadata == {"k": "v"}
