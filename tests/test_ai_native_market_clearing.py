"""
Tests for market clearing and matching engine.
"""

import os
import tempfile
import unittest

from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market_clearing import (
    MatchRequest,
    MatchResult,
    MarketClearingEngine,
)


class TestMarketClearingEngine(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._market_db = os.path.join(self._tmpdir, "market.db")
        self._rep_db = os.path.join(self._tmpdir, "rep.db")
        self.market = AgentMarket(self._market_db)
        self.reputation = ReputationLedger(self._rep_db)
        self.engine = MarketClearingEngine(self.market, self.reputation)

        # Create some listings
        self.listing_a = self.market.create_listing(
            seller_id="seller_1",
            affordance_name="compute",
            description="Basic compute",
            price=10.0,
            required_capabilities=["cpu"],
            verifier="verifier_1",
        )
        self.listing_b = self.market.create_listing(
            seller_id="seller_2",
            affordance_name="compute_gpu",
            description="GPU compute",
            price=20.0,
            required_capabilities=["cpu", "gpu"],
            verifier="",
        )
        self.listing_c = self.market.create_listing(
            seller_id="seller_3",
            affordance_name="storage",
            description="Storage service",
            price=5.0,
            required_capabilities=["storage"],
            verifier="verifier_2",
        )

        # Give seller_1 high reputation, seller_2 low, seller_3 neutral
        self.reputation.record("seller_1", "success", 5.0, "good work")
        self.reputation.record("seller_2", "failure", -3.0, "bad work")
        self.reputation.record("seller_3", "neutral", 0.0, "neutral")

    def tearDown(self) -> None:
        self.market.close()
        self.reputation.close()
        import shutil
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def test_chooses_cheapest_among_equal_rep(self) -> None:
        """When reputation is equal, the cheapest listing should be chosen."""
        # seller_1 and seller_3 both have rep >= 0; listing_a (10) vs listing_c (5)
        # Both have verifier, but we don't prefer verifier here.
        request = MatchRequest(
            buyer_id="buyer_1",
            required_capabilities=["cpu", "storage"],
            max_price=100.0,
            prefer_verifier=False,
        )
        result = self.engine.find_best_listing(request)
        self.assertTrue(result.success, f"Expected success, got: {result.reason}")
        self.assertIsNotNone(result.listing)
        # listing_c (storage, price=5) should be cheaper than listing_a (cpu, price=10)
        # But listing_c only has storage, listing_a only has cpu.
        # Since request requires both cpu and storage, neither fully matches.
        # Actually, the filter requires at least one overlap, so both pass.
        # The ranking will favor listing_c because it's cheaper and has same rep.
        # However, listing_a has a verifier, but we don't prefer verifier.
        # So listing_c should win.
        self.assertEqual(result.listing.listing_id, self.listing_c.listing_id)

    def test_chooses_higher_rep_when_configured(self) -> None:
        """When prefer_verifier is False but reputation differs, higher rep wins."""
        # seller_1 has rep 5, seller_2 has rep -3.
        # Both have cpu capability.
        request = MatchRequest(
            buyer_id="buyer_2",
            required_capabilities=["cpu"],
            max_price=100.0,
            prefer_verifier=False,
        )
        result = self.engine.find_best_listing(request)
        self.assertTrue(result.success, f"Expected success, got: {result.reason}")
        self.assertIsNotNone(result.listing)
        # listing_a (seller_1, rep 5) should beat listing_b (seller_2, rep -3)
        self.assertEqual(result.listing.listing_id, self.listing_a.listing_id)

    def test_no_listing_returns_failure(self) -> None:
        """When no listing matches, the result should be failure."""
        request = MatchRequest(
            buyer_id="buyer_3",
            required_capabilities=["quantum_computing"],
            max_price=100.0,
        )
        result = self.engine.find_best_listing(request)
        self.assertFalse(result.success)
        self.assertIsNone(result.listing)
        self.assertIn("No listings match required capabilities", result.reason)

    def test_auto_bid_places_bid(self) -> None:
        """auto_bid should place a bid on the best listing."""
        request = MatchRequest(
            buyer_id="buyer_auto",
            required_capabilities=["cpu"],
            max_price=100.0,
        )
        result = self.engine.auto_bid(request)
        self.assertTrue(result.success, f"Expected success, got: {result.reason}")
        self.assertIsNotNone(result.listing)
        self.assertIsNotNone(result.bid_id)
        # Verify the bid exists in the market
        bid = self.market._get_bid(result.bid_id)
        self.assertIsNotNone(bid)
        self.assertEqual(bid.buyer_id, "buyer_auto")
        self.assertEqual(bid.listing_id, result.listing.listing_id)

    def test_auto_bid_fails_when_no_listing(self) -> None:
        """auto_bid should return failure when no listing matches."""
        request = MatchRequest(
            buyer_id="buyer_fail",
            required_capabilities=["nonexistent"],
            max_price=100.0,
        )
        result = self.engine.auto_bid(request)
        self.assertFalse(result.success)
        self.assertIsNone(result.bid_id)

    def test_ranking_with_verifier_preference(self) -> None:
        """When prefer_verifier is True, listings with verifiers get a bonus."""
        # listing_a has verifier, listing_b does not.
        request = MatchRequest(
            buyer_id="buyer_verifier",
            required_capabilities=["cpu"],
            max_price=100.0,
            prefer_verifier=True,
        )
        result = self.engine.find_best_listing(request)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.listing)
        # listing_a (verifier present) should beat listing_b (no verifier)
        self.assertEqual(result.listing.listing_id, self.listing_a.listing_id)

    def test_min_reputation_filter(self) -> None:
        """Listings below min_reputation should be excluded."""
        request = MatchRequest(
            buyer_id="buyer_rep",
            required_capabilities=["cpu"],
            max_price=100.0,
            min_reputation=0.0,
        )
        result = self.engine.find_best_listing(request)
        self.assertTrue(result.success)
        self.assertIsNotNone(result.listing)
        # seller_2 has rep -3, should be excluded; only seller_1 remains
        self.assertEqual(result.listing.listing_id, self.listing_a.listing_id)

    def test_no_listings_available(self) -> None:
        """When there are no active listings at all, return failure."""
        # Create a fresh market with no listings
        empty_db = os.path.join(self._tmpdir, "empty_market.db")
        empty_market = AgentMarket(empty_db)
        empty_engine = MarketClearingEngine(empty_market, self.reputation)
        request = MatchRequest(
            buyer_id="buyer_empty",
            required_capabilities=["cpu"],
            max_price=100.0,
        )
        result = empty_engine.find_best_listing(request)
        self.assertFalse(result.success)
        self.assertIn("No active listings", result.reason)
        empty_market.close()


if __name__ == "__main__":
    unittest.main()
