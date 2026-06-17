"""
Tests for AgentMarket (fake-credit market).
"""

import os
import tempfile
import unittest

from src.agent_environment_lab.ai_native.market import AgentMarket, MarketListing, MarketBid


class TestAgentMarket(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self._tmp.close()
        self.market = AgentMarket(self._tmp.name)

    def tearDown(self) -> None:
        self.market.close()
        os.unlink(self._tmp.name)

    def test_create_and_get_listing(self) -> None:
        listing = self.market.create_listing(
            seller_id="agent-1",
            affordance_name="compute",
            description="GPU compute for AI training",
            price=100.0,
            currency="FCT",
            required_capabilities=["gpu", "cuda"],
            verifier="verifier-1",
            metadata={"region": "us-east"},
        )
        self.assertEqual(listing.seller_id, "agent-1")
        self.assertEqual(listing.affordance_name, "compute")
        self.assertEqual(listing.price, 100.0)
        self.assertEqual(listing.currency, "FCT")
        self.assertEqual(listing.required_capabilities, ["gpu", "cuda"])
        self.assertEqual(listing.verifier, "verifier-1")
        self.assertEqual(listing.status, "active")
        self.assertEqual(listing.metadata, {"region": "us-east"})

        fetched = self.market.get_listing(listing.listing_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.listing_id, listing.listing_id)
        self.assertEqual(fetched.seller_id, "agent-1")

    def test_list_listings(self) -> None:
        self.market.create_listing(seller_id="agent-1", affordance_name="compute", price=50.0)
        self.market.create_listing(seller_id="agent-2", affordance_name="storage", price=30.0)
        all_listings = self.market.list_listings()
        self.assertEqual(len(all_listings), 2)

        agent1_listings = self.market.list_listings(seller_id="agent-1")
        self.assertEqual(len(agent1_listings), 1)
        self.assertEqual(agent1_listings[0].affordance_name, "compute")

    def test_bid_lifecycle(self) -> None:
        listing = self.market.create_listing(
            seller_id="seller-1",
            affordance_name="compute",
            price=100.0,
        )
        bid = self.market.place_bid(
            listing_id=listing.listing_id,
            buyer_id="buyer-1",
            price=90.0,
            currency="FCT",
            metadata={"priority": "high"},
        )
        self.assertEqual(bid.status, "placed")
        self.assertEqual(bid.price, 90.0)
        self.assertEqual(bid.buyer_id, "buyer-1")
        self.assertEqual(bid.metadata, {"priority": "high"})

        accepted = self.market.accept_bid(bid.bid_id)
        self.assertEqual(accepted.status, "accepted")

        completed = self.market.complete_bid(bid.bid_id, proof={"result": "success"}, passed=True)
        self.assertEqual(completed.status, "completed")

        listing_after = self.market.get_listing(listing.listing_id)
        self.assertEqual(listing_after.status, "completed")

    def test_reject_path(self) -> None:
        listing = self.market.create_listing(
            seller_id="seller-1",
            affordance_name="compute",
            price=100.0,
        )
        bid = self.market.place_bid(
            listing_id=listing.listing_id,
            buyer_id="buyer-1",
        )
        rejected = self.market.reject_bid(bid.bid_id, reason="not interested")
        self.assertEqual(rejected.status, "rejected")

        listing_after = self.market.get_listing(listing.listing_id)
        self.assertEqual(listing_after.status, "active")

    def test_persistence_across_restart(self) -> None:
        listing = self.market.create_listing(
            seller_id="agent-persist",
            affordance_name="compute",
            price=200.0,
        )
        bid = self.market.place_bid(
            listing_id=listing.listing_id,
            buyer_id="buyer-persist",
        )
        self.market.accept_bid(bid.bid_id)
        self.market.complete_bid(bid.bid_id, passed=True)
        self.market.close()

        market2 = AgentMarket(self._tmp.name)
        try:
            fetched_listing = market2.get_listing(listing.listing_id)
            self.assertIsNotNone(fetched_listing)
            self.assertEqual(fetched_listing.status, "completed")

            events = market2.events(listing.listing_id)
            self.assertGreaterEqual(len(events), 3)
            kinds = [e.kind for e in events]
            self.assertIn("listing.created", kinds)
            self.assertIn("bid.placed", kinds)
            self.assertIn("bid.accepted", kinds)
            self.assertIn("bid.completed", kinds)
        finally:
            market2.close()

    def test_events(self) -> None:
        listing = self.market.create_listing(
            seller_id="seller-events",
            affordance_name="compute",
            price=50.0,
        )
        events = self.market.events(listing.listing_id)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].kind, "listing.created")


if __name__ == "__main__":
    unittest.main()
