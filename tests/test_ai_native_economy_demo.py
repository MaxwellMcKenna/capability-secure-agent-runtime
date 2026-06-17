#!/usr/bin/env python3
"""
Tests for DS-035: Agent economy demo.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver, DisputeOutcome


class TestEconomyDemo(unittest.TestCase):
    """Test the fake-credit economy demo components."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.market_db = os.path.join(self.tmpdir.name, "market.db")
        self.rep_db = os.path.join(self.tmpdir.name, "reputation.db")
        self.escrow_db = os.path.join(self.tmpdir.name, "escrow.db")
        self.dispute_db = os.path.join(self.tmpdir.name, "dispute.db")

        self.market = AgentMarket(self.market_db)
        self.rep = ReputationLedger(self.rep_db)
        self.escrow = EscrowLedger(self.escrow_db)
        self.dispute = DisputeResolver(self.dispute_db)

        self.buyer = "buyer_test"
        self.seller = "seller_test"
        self.escrow.create_account(self.buyer, balance=1000)
        self.escrow.create_account(self.seller, balance=500)

    def tearDown(self) -> None:
        self.market.close()
        self.rep.close()
        self.escrow.close()
        self.dispute.close()
        self.tmpdir.cleanup()

    def test_successful_path(self) -> None:
        """Test a successful market bid with escrow and reputation update."""
        listing = self.market.create_listing(
            seller_id=self.seller,
            affordance_name="test_service",
            description="Test service",
            price=200,
            currency="FCT",
            required_capabilities=["test"],
            verifier="verifier_test",
        )
        bid = self.market.place_bid(listing.listing_id, self.buyer, price=200)
        self.market.accept_bid(bid.bid_id)
        hold = self.escrow.hold(self.buyer, self.seller, 200, listing.listing_id)
        self.assertEqual(hold.status, "held")
        self.assertEqual(self.escrow.balance(self.buyer), 800)
        self.assertEqual(self.escrow.balance(self.seller), 500)

        self.market.complete_bid(bid.bid_id, proof={"result": "ok"}, passed=True)
        released = self.escrow.release(hold.hold_id)
        self.assertEqual(released.status, "released")
        self.assertEqual(self.escrow.balance(self.buyer), 800)
        self.assertEqual(self.escrow.balance(self.seller), 700)

        self.rep.record(self.seller, "task_completed", 10.0, "Success", listing.listing_id)
        self.rep.record(self.buyer, "payment_made", 5.0, "Paid", listing.listing_id)
        self.assertEqual(self.rep.score(self.seller), 10.0)
        self.assertEqual(self.rep.score(self.buyer), 5.0)

    def test_failed_path_refund(self) -> None:
        """Test a failed bid that gets refunded."""
        listing = self.market.create_listing(
            seller_id=self.seller,
            affordance_name="test_service2",
            description="Test service 2",
            price=100,
            currency="FCT",
            required_capabilities=["test"],
            verifier="verifier_test",
        )
        bid = self.market.place_bid(listing.listing_id, self.buyer, price=100)
        self.market.accept_bid(bid.bid_id)
        hold = self.escrow.hold(self.buyer, self.seller, 100, listing.listing_id)
        self.assertEqual(self.escrow.balance(self.buyer), 900)
        self.assertEqual(self.escrow.balance(self.seller), 500)

        self.market.complete_bid(bid.bid_id, proof={"error": "fail"}, passed=False)
        refunded = self.escrow.refund(hold.hold_id)
        self.assertEqual(refunded.status, "refunded")
        self.assertEqual(self.escrow.balance(self.buyer), 1000)
        self.assertEqual(self.escrow.balance(self.seller), 500)

        self.rep.record(self.seller, "task_failed", -5.0, "Failed", listing.listing_id)
        self.assertEqual(self.rep.score(self.seller), -5.0)

    def test_dispute_resolution(self) -> None:
        """Test dispute case opening and resolution."""
        case = self.dispute.open_case(
            ref="ref_test",
            claimant=self.buyer,
            respondent=self.seller,
            claim="Service not delivered",
            evidence=["No output"],
        )
        self.assertFalse(case.resolved)
        self.assertEqual(case.claimant, self.buyer)
        self.assertEqual(case.respondent, self.seller)

        resolution = self.dispute.resolve(
            case_id=case.case_id,
            outcome=DisputeOutcome.CLAIMANT_WINS.value,
            reason="Seller failed to deliver",
            release_to=self.buyer,
        )
        self.assertEqual(resolution.outcome, "claimant_wins")
        self.assertEqual(resolution.release_to, self.buyer)

        resolved_case = self.dispute.get_case(case.case_id)
        self.assertIsNotNone(resolved_case)
        self.assertTrue(resolved_case.resolved)

    def test_balances_and_reputation(self) -> None:
        """Test final balances and reputation after mixed paths."""
        # Successful path
        listing1 = self.market.create_listing(
            seller_id=self.seller,
            affordance_name="service_a",
            description="Service A",
            price=150,
            currency="FCT",
            required_capabilities=["a"],
            verifier="v1",
        )
        bid1 = self.market.place_bid(listing1.listing_id, self.buyer, price=150)
        self.market.accept_bid(bid1.bid_id)
        hold1 = self.escrow.hold(self.buyer, self.seller, 150, listing1.listing_id)
        self.market.complete_bid(bid1.bid_id, proof={"ok": True}, passed=True)
        self.escrow.release(hold1.hold_id)
        self.rep.record(self.seller, "completed", 10.0, "ok", listing1.listing_id)
        self.rep.record(self.buyer, "paid", 5.0, "ok", listing1.listing_id)

        # Failed path
        listing2 = self.market.create_listing(
            seller_id=self.seller,
            affordance_name="service_b",
            description="Service B",
            price=50,
            currency="FCT",
            required_capabilities=["b"],
            verifier="v2",
        )
        bid2 = self.market.place_bid(listing2.listing_id, self.buyer, price=50)
        self.market.accept_bid(bid2.bid_id)
        hold2 = self.escrow.hold(self.buyer, self.seller, 50, listing2.listing_id)
        self.market.complete_bid(bid2.bid_id, proof={"error": "fail"}, passed=False)
        self.escrow.refund(hold2.hold_id)
        self.rep.record(self.seller, "failed", -5.0, "fail", listing2.listing_id)

        # Dispute for failed path
        case = self.dispute.open_case(
            ref=listing2.listing_id,
            claimant=self.buyer,
            respondent=self.seller,
            claim="Failed delivery",
            evidence=["timeout"],
        )
        self.dispute.resolve(
            case_id=case.case_id,
            outcome=DisputeOutcome.CLAIMANT_WINS.value,
            reason="Seller failed",
            release_to=self.buyer,
        )

        # Buyer initial 1000, hold1 -150 = 850, hold2 -50 = 800,
        # refund2 +50 = 850. Seller initial 500, release1 +150 = 650.
        self.assertEqual(self.escrow.balance(self.buyer), 850)
        self.assertEqual(self.escrow.balance(self.seller), 650)
        self.assertEqual(self.rep.score(self.seller), 5.0)  # 10 -5 = 5
        self.assertEqual(self.rep.score(self.buyer), 5.0)

    def test_run_demo_function(self) -> None:
        """Test the run_demo function from the demo module."""
        from run_ai_native_economy_demo import run_demo
        result = run_demo()
        self.assertIn("buyer_balance_final", result)
        self.assertIn("seller_balance_final", result)
        self.assertIn("buyer_reputation", result)
        self.assertIn("seller_reputation", result)
        self.assertIn("completed_holds", result)
        self.assertIn("refunded_holds", result)
        self.assertIn("dispute_resolved", result)
        self.assertEqual(result["buyer_balance_final"], 800)
        self.assertEqual(result["seller_balance_final"], 700)
        self.assertEqual(result["buyer_reputation"], 5.0)
        self.assertEqual(result["seller_reputation"], 5.0)
        self.assertEqual(result["completed_holds"], 1)
        self.assertEqual(result["refunded_holds"], 1)
        self.assertTrue(result["dispute_resolved"])


if __name__ == "__main__":
    unittest.main()
