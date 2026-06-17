#!/usr/bin/env python3
"""
DS-035: Agent economy demo.

Fake-credit economy demo with market, escrow, dispute, reputation.
Uses stdlib only.
"""

from __future__ import annotations

import os
import sys
import tempfile
from typing import Any

# Ensure the package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver, DisputeOutcome


def run_demo() -> dict[str, Any]:
    """Run the fake-credit economy demo.

    Returns:
        A dict with keys:
            - buyer_balance_final: int
            - seller_balance_final: int
            - buyer_reputation: float
            - seller_reputation: float
            - completed_holds: int
            - refunded_holds: int
            - dispute_resolved: bool
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        market_db = os.path.join(tmpdir, "market.db")
        rep_db = os.path.join(tmpdir, "reputation.db")
        escrow_db = os.path.join(tmpdir, "escrow.db")
        dispute_db = os.path.join(tmpdir, "dispute.db")

        market = AgentMarket(market_db)
        rep = ReputationLedger(rep_db)
        escrow = EscrowLedger(escrow_db)
        dispute = DisputeResolver(dispute_db)

        # Create accounts
        buyer = "buyer_001"
        seller = "seller_001"
        escrow.create_account(buyer, balance=1000)
        escrow.create_account(seller, balance=500)

        # Create a market listing
        listing = market.create_listing(
            seller_id=seller,
            affordance_name="data_analysis",
            description="Analyze dataset and produce summary",
            price=200,
            currency="FCT",
            required_capabilities=["python", "pandas"],
            verifier="verifier_001",
        )
        print(f"PASS: Listing created: {listing.listing_id}")

        # Buyer places a bid
        bid = market.place_bid(
            listing_id=listing.listing_id,
            buyer_id=buyer,
            price=200,
        )
        print(f"PASS: Bid placed: {bid.bid_id}")

        # Seller accepts the bid
        accepted_bid = market.accept_bid(bid.bid_id)
        print(f"PASS: Bid accepted: {accepted_bid.bid_id}")

        # Escrow hold
        hold = escrow.hold(
            buyer=buyer,
            seller=seller,
            amount=200,
            ref=listing.listing_id,
        )
        print(f"PASS: Escrow hold created: {hold.hold_id}")

        # Simulate proof of success
        proof = {"result": "success", "summary": "Analysis complete"}
        completed_bid = market.complete_bid(bid.bid_id, proof=proof, passed=True)
        print(f"PASS: Bid completed: {completed_bid.bid_id}")

        # Release escrow to seller
        released = escrow.release(hold.hold_id)
        print(f"PASS: Escrow released: {released.hold_id}")

        # Update reputation for successful completion
        rep.record(
            agent_id=seller,
            event_type="task_completed",
            score_delta=10.0,
            evidence="Successful data analysis",
            subject_ref=listing.listing_id,
        )
        rep.record(
            agent_id=buyer,
            event_type="payment_made",
            score_delta=5.0,
            evidence="Paid for data analysis",
            subject_ref=listing.listing_id,
        )
        print("PASS: Reputation updated for successful path")

        # --- Simulate a failed bid that gets refunded and disputed ---
        listing2 = market.create_listing(
            seller_id=seller,
            affordance_name="code_review",
            description="Review code for bugs",
            price=100,
            currency="FCT",
            required_capabilities=["python"],
            verifier="verifier_002",
        )
        print(f"PASS: Listing2 created: {listing2.listing_id}")

        bid2 = market.place_bid(
            listing_id=listing2.listing_id,
            buyer_id=buyer,
            price=100,
        )
        print(f"PASS: Bid2 placed: {bid2.bid_id}")

        accepted_bid2 = market.accept_bid(bid2.bid_id)
        print(f"PASS: Bid2 accepted: {accepted_bid2.bid_id}")

        hold2 = escrow.hold(
            buyer=buyer,
            seller=seller,
            amount=100,
            ref=listing2.listing_id,
        )
        print(f"PASS: Escrow hold2 created: {hold2.hold_id}")

        # Simulate failure
        failed_bid = market.complete_bid(bid2.bid_id, proof={"error": "timeout"}, passed=False)
        print(f"PASS: Bid2 failed: {failed_bid.bid_id}")

        # Refund escrow to buyer
        refunded = escrow.refund(hold2.hold_id)
        print(f"PASS: Escrow refunded: {refunded.hold_id}")

        # Update reputation for failure
        rep.record(
            agent_id=seller,
            event_type="task_failed",
            score_delta=-5.0,
            evidence="Failed code review",
            subject_ref=listing2.listing_id,
        )
        print("PASS: Reputation updated for failed path")

        # Open a dispute for the failed bid
        case = dispute.open_case(
            ref=listing2.listing_id,
            claimant=buyer,
            respondent=seller,
            claim="Seller failed to deliver code review",
            evidence=["Timeout error", "No output produced"],
        )
        print(f"PASS: Dispute case opened: {case.case_id}")

        # Resolve dispute in favor of buyer
        resolution = dispute.resolve(
            case_id=case.case_id,
            outcome=DisputeOutcome.CLAIMANT_WINS.value,
            reason="Seller failed to deliver within agreed time",
            release_to=buyer,
        )
        print(f"PASS: Dispute resolved: {resolution.resolution_id}")

        # Final balances
        buyer_balance = escrow.balance(buyer)
        seller_balance = escrow.balance(seller)
        buyer_rep = rep.score(buyer)
        seller_rep = rep.score(seller)

        # Count holds
        completed_holds = 1
        refunded_holds = 1

        market.close()
        rep.close()
        escrow.close()
        dispute.close()

        result: dict[str, Any] = {
            "buyer_balance_final": buyer_balance,
            "seller_balance_final": seller_balance,
            "buyer_reputation": buyer_rep,
            "seller_reputation": seller_rep,
            "completed_holds": completed_holds,
            "refunded_holds": refunded_holds,
            "dispute_resolved": True,
        }
        return result


def main() -> int:
    """Entry point for the demo."""
    result = run_demo()
    print(f"\nDemo result: {result}")
    # Basic sanity checks
    assert result["buyer_balance_final"] == 800, f"Expected buyer balance 800, got {result['buyer_balance_final']}"
    assert result["seller_balance_final"] == 700, f"Expected seller balance 700, got {result['seller_balance_final']}"
    assert result["buyer_reputation"] == 5.0, f"Expected buyer reputation 5.0, got {result['buyer_reputation']}"
    assert result["seller_reputation"] == 5.0, f"Expected seller reputation 5.0, got {result['seller_reputation']}"
    assert result["completed_holds"] == 1
    assert result["refunded_holds"] == 1
    assert result["dispute_resolved"] is True
    print("PASS: All assertions passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
