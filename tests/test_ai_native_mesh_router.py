"""
Tests for MeshRouter: peer selection by capability/reputation/cost.
"""

import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from src.agent_environment_lab.ai_native.mesh_router import (
    MeshRouter,
    RouteRequest,
    RouteCandidate,
    RouteDecision,
)
from src.agent_environment_lab.ai_native.peer_discovery import (
    AgentCard,
    PeerRegistry,
    create_card,
)
from src.agent_environment_lab.ai_native.reputation import ReputationLedger
from src.agent_environment_lab.ai_native.market import AgentMarket


class TestMeshRouter(unittest.TestCase):
    """Test suite for MeshRouter."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.peer_db = os.path.join(self.tmpdir, "peers.db")
        self.rep_db = os.path.join(self.tmpdir, "reputation.db")
        self.market_db = os.path.join(self.tmpdir, "market.db")
        self.router_db = os.path.join(self.tmpdir, "router.db")

        self.peer_registry = PeerRegistry(self.peer_db)
        self.reputation_ledger = ReputationLedger(self.rep_db)
        self.agent_market = AgentMarket(self.market_db)

        self.router = MeshRouter(
            peer_registry=self.peer_registry,
            reputation_ledger=self.reputation_ledger,
            agent_market=self.agent_market,
            db_path=self.router_db,
        )

        # Create test peers
        self.card_a = create_card(
            agent_id="agent_a",
            display_name="Agent A",
            endpoint="http://localhost:8001",
            capabilities=["text_generation", "summarization"],
        )
        self.card_b = create_card(
            agent_id="agent_b",
            display_name="Agent B",
            endpoint="http://localhost:8002",
            capabilities=["text_generation", "translation"],
        )
        self.card_c = create_card(
            agent_id="agent_c",
            display_name="Agent C",
            endpoint="http://localhost:8003",
            capabilities=["image_generation"],
        )

        # Publish cards
        self.peer_registry.publish_card(self.card_a)
        self.peer_registry.publish_card(self.card_b)
        self.peer_registry.publish_card(self.card_c)

        # Set reputation scores
        self.reputation_ledger.record("agent_a", "task_completed", 5.0)
        self.reputation_ledger.record("agent_b", "task_completed", 3.0)
        self.reputation_ledger.record("agent_c", "task_completed", 4.0)

        # Create market listings
        self.agent_market.create_listing(
            seller_id="agent_a",
            affordance_name="text_gen_service",
            description="Text generation service",
            price=10.0,
            required_capabilities=["text_generation"],
        )
        self.agent_market.create_listing(
            seller_id="agent_b",
            affordance_name="text_gen_service",
            description="Text generation service",
            price=5.0,
            required_capabilities=["text_generation"],
        )
        self.agent_market.create_listing(
            seller_id="agent_c",
            affordance_name="image_gen_service",
            description="Image generation service",
            price=8.0,
            required_capabilities=["image_generation"],
        )

    def tearDown(self):
        self.router.close()
        self.peer_registry.close()
        self.reputation_ledger.close()
        self.agent_market.close()

    def test_best_peer_chosen(self):
        """Test that the best peer (highest rank_score) is selected."""
        request = RouteRequest(required_capability="text_generation")
        decision = self.router.route(request)

        self.assertTrue(decision.accepted)
        self.assertIsNotNone(decision.candidate)
        # agent_a: reputation=5.0, price=10.0 => rank = 5*10 - 10 = 40
        # agent_b: reputation=3.0, price=5.0  => rank = 3*10 - 5 = 25
        # agent_a should be chosen
        self.assertEqual(decision.candidate.agent_id, "agent_a")
        self.assertIn("rank_score", decision.candidate.explanation)

    def test_unreachable_peer_skipped(self):
        """Test that unreachable peers are not considered."""
        # Mark agent_a as unreachable
        self.peer_registry.mark_unreachable("agent_a")

        request = RouteRequest(required_capability="text_generation")
        decision = self.router.route(request)

        self.assertTrue(decision.accepted)
        self.assertIsNotNone(decision.candidate)
        # Only agent_b is reachable with text_generation
        self.assertEqual(decision.candidate.agent_id, "agent_b")

    def test_no_match_returns_denied(self):
        """Test that no matching peer returns a denied decision."""
        request = RouteRequest(required_capability="code_review")
        decision = self.router.route(request)

        self.assertFalse(decision.accepted)
        self.assertIsNone(decision.candidate)
        self.assertEqual(decision.reason, "No matching peer found")

    def test_max_price_filter(self):
        """Test that peers with listing price above max_price are excluded."""
        # agent_a price=10, agent_b price=5
        request = RouteRequest(required_capability="text_generation", max_price=6.0)
        decision = self.router.route(request)

        self.assertTrue(decision.accepted)
        self.assertIsNotNone(decision.candidate)
        # agent_b is the only one within budget
        self.assertEqual(decision.candidate.agent_id, "agent_b")

    def test_min_reputation_filter(self):
        """Test that peers below min_reputation are excluded."""
        # agent_a reputation=5.0, agent_b reputation=3.0
        request = RouteRequest(required_capability="text_generation", min_reputation=4.0)
        decision = self.router.route(request)

        self.assertTrue(decision.accepted)
        self.assertIsNotNone(decision.candidate)
        # Only agent_a meets min_reputation
        self.assertEqual(decision.candidate.agent_id, "agent_a")

    def test_deterministic_ranking(self):
        """Test that ranking is deterministic (same input -> same output)."""
        request = RouteRequest(required_capability="text_generation")
        decision1 = self.router.route(request)
        decision2 = self.router.route(request)

        self.assertEqual(decision1.accepted, decision2.accepted)
        if decision1.candidate and decision2.candidate:
            self.assertEqual(decision1.candidate.agent_id, decision2.candidate.agent_id)
            self.assertEqual(decision1.candidate.rank_score, decision2.candidate.rank_score)

    def test_explainable_scores(self):
        """Test that the explanation contains relevant score information."""
        request = RouteRequest(required_capability="text_generation")
        decision = self.router.route(request)

        self.assertTrue(decision.accepted)
        self.assertIsNotNone(decision.candidate)
        explanation = decision.candidate.explanation
        self.assertIn("capability=", explanation)
        self.assertIn("reputation=", explanation)
        self.assertIn("price=", explanation)
        self.assertIn("rank_score=", explanation)

    def test_decision_history(self):
        """Test that decisions are stored and retrievable."""
        request1 = RouteRequest(required_capability="text_generation")
        request2 = RouteRequest(required_capability="image_generation")
        self.router.route(request1)
        self.router.route(request2)

        history = self.router.get_decision_history()
        self.assertEqual(len(history), 2)
        # Most recent first
        self.assertEqual(history[0]["request_id"], request2.request_id)
        self.assertEqual(history[1]["request_id"], request1.request_id)

    def test_route_with_no_listings(self):
        """Test routing when no market listings exist for a capability."""
        # Create a peer with a capability but no listing
        card_d = create_card(
            agent_id="agent_d",
            display_name="Agent D",
            endpoint="http://localhost:8004",
            capabilities=["data_analysis"],
        )
        self.peer_registry.publish_card(card_d)
        self.reputation_ledger.record("agent_d", "task_completed", 2.0)

        request = RouteRequest(required_capability="data_analysis")
        decision = self.router.route(request)

        # Should still route with price=0.0 (no listing found)
        self.assertTrue(decision.accepted)
        self.assertIsNotNone(decision.candidate)
        self.assertEqual(decision.candidate.agent_id, "agent_d")
        self.assertEqual(decision.candidate.listing_price, 0.0)


if __name__ == "__main__":
    unittest.main()
