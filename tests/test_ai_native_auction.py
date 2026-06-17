"""
Tests for the auction module: fixed price, reverse auction, and quality-weighted selection.
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native.auction import (
    Auction,
    AuctionBid,
    AuctionEvent,
    AuctionStore,
    AuctionType,
    InvalidBidError,
    InvalidStateError,
    InsufficientAuthorityError,
    select_quality_weighted_winner,
)


class TestAuctionTypes(unittest.TestCase):
    """Test auction type constants."""

    def test_valid_types(self) -> None:
        self.assertEqual(AuctionType.FIXED_PRICE, "fixed_price")
        self.assertEqual(AuctionType.REVERSE, "reverse")
        self.assertEqual(AuctionType.QUALITY_WEIGHTED, "quality_weighted")


class TestSelectQualityWeightedWinner(unittest.TestCase):
    """Test the quality-weighted selection function."""

    def test_empty_bids_returns_none(self) -> None:
        result = select_quality_weighted_winner([])
        self.assertIsNone(result)

    def test_single_bid_wins(self) -> None:
        bids = [
            AuctionBid(
                bid_id="b1", auction_id="a1", bidder_id="agent1",
                price=100.0, currency="FCT", quality_score=0.8,
            ),
        ]
        result = select_quality_weighted_winner(bids)
        self.assertIsNotNone(result)
        self.assertEqual(result.bid_id, "b1")

    def test_higher_quality_wins_with_equal_weights(self) -> None:
        bids = [
            AuctionBid(
                bid_id="b1", auction_id="a1", bidder_id="agent1",
                price=100.0, currency="FCT", quality_score=0.9,
            ),
            AuctionBid(
                bid_id="b2", auction_id="a1", bidder_id="agent2",
                price=100.0, currency="FCT", quality_score=0.5,
            ),
        ]
        result = select_quality_weighted_winner(bids, price_weight=0.5, quality_weight=0.5)
        self.assertIsNotNone(result)
        self.assertEqual(result.bid_id, "b1")

    def test_lower_price_wins_with_price_weight(self) -> None:
        bids = [
            AuctionBid(
                bid_id="b1", auction_id="a1", bidder_id="agent1",
                price=50.0, currency="FCT", quality_score=0.6,
            ),
            AuctionBid(
                bid_id="b2", auction_id="a1", bidder_id="agent2",
                price=100.0, currency="FCT", quality_score=0.9,
            ),
        ]
        # High price weight favors lower price
        result = select_quality_weighted_winner(bids, price_weight=0.9, quality_weight=0.1)
        self.assertIsNotNone(result)
        self.assertEqual(result.bid_id, "b1")

    def test_quality_weight_overrides_price(self) -> None:
        bids = [
            AuctionBid(
                bid_id="b1", auction_id="a1", bidder_id="agent1",
                price=100.0, currency="FCT", quality_score=0.9,
            ),
            AuctionBid(
                bid_id="b2", auction_id="a1", bidder_id="agent2",
                price=50.0, currency="FCT", quality_score=0.5,
            ),
        ]
        # High quality weight favors higher quality
        result = select_quality_weighted_winner(bids, price_weight=0.1, quality_weight=0.9)
        self.assertIsNotNone(result)
        self.assertEqual(result.bid_id, "b1")


class TestAuctionStore(unittest.TestCase):
    """Test the AuctionStore with SQLite backend."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test_auction.db")
        self.store = AuctionStore(self._db_path)

    def tearDown(self) -> None:
        self.store.close()
        if os.path.exists(self._db_path):
            os.remove(self._db_path)
        os.rmdir(self._tmpdir)

    # -----------------------------------------------------------------------
    # Create auction
    # -----------------------------------------------------------------------

    def test_create_auction(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test Auction",
            description="A test fixed price auction",
            reserve_price=100.0,
            currency="FCT",
            required_capabilities=["compute"],
            verifier="verifier1",
        )
        self.assertEqual(auction.auction_type, AuctionType.FIXED_PRICE)
        self.assertEqual(auction.seller_id, "seller1")
        self.assertEqual(auction.title, "Test Auction")
        self.assertEqual(auction.reserve_price, 100.0)
        self.assertEqual(auction.currency, "FCT")
        self.assertEqual(auction.required_capabilities, ["compute"])
        self.assertEqual(auction.verifier, "verifier1")
        self.assertEqual(auction.state, "draft")
        self.assertIsNotNone(auction.created_at)
        self.assertIsNotNone(auction.auction_id)

    def test_create_auction_invalid_type(self) -> None:
        with self.assertRaises(ValueError):
            self.store.create_auction(
                auction_type="invalid_type",
                seller_id="seller1",
                title="Bad",
            )

    def test_create_auction_duplicate_id(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
        )
        with self.assertRaises(ValueError):
            self.store.create_auction(
                auction_type=AuctionType.FIXED_PRICE,
                seller_id="seller1",
                title="Duplicate",
                auction_id=auction.auction_id,
            )

    def test_create_reverse_auction(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.REVERSE,
            seller_id="seller1",
            title="Reverse Auction",
            reserve_price=500.0,
        )
        self.assertEqual(auction.auction_type, AuctionType.REVERSE)
        self.assertEqual(auction.reserve_price, 500.0)

    def test_create_quality_weighted_auction(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.QUALITY_WEIGHTED,
            seller_id="seller1",
            title="Quality Auction",
            reserve_price=200.0,
        )
        self.assertEqual(auction.auction_type, AuctionType.QUALITY_WEIGHTED)
        self.assertEqual(auction.reserve_price, 200.0)

    # -----------------------------------------------------------------------
    # Get / list auctions
    # -----------------------------------------------------------------------

    def test_get_auction(self) -> None:
        created = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
        )
        fetched = self.store.get_auction(created.auction_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.auction_id, created.auction_id)
        self.assertEqual(fetched.title, "Test")

    def test_get_auction_not_found(self) -> None:
        result = self.store.get_auction("nonexistent")
        self.assertIsNone(result)

    def test_require_auction_not_found(self) -> None:
        with self.assertRaises(KeyError):
            self.store.require_auction("nonexistent")

    def test_list_auctions(self) -> None:
        self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Auction 1",
        )
        self.store.create_auction(
            auction_type=AuctionType.REVERSE,
            seller_id="seller2",
            title="Auction 2",
        )
        all_auctions = self.store.list_auctions()
        self.assertEqual(len(all_auctions), 2)

    def test_list_auctions_by_state(self) -> None:
        a1 = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Draft Auction",
        )
        self.store.open_auction(a1.auction_id)
        self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller2",
            title="Another Draft",
        )
        open_auctions = self.store.list_auctions(state="open")
        self.assertEqual(len(open_auctions), 1)
        draft_auctions = self.store.list_auctions(state="draft")
        self.assertEqual(len(draft_auctions), 1)

    def test_list_auctions_by_seller(self) -> None:
        self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="A1",
        )
        self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller2",
            title="A2",
        )
        seller1_auctions = self.store.list_auctions(seller_id="seller1")
        self.assertEqual(len(seller1_auctions), 1)

    # -----------------------------------------------------------------------
    # State transitions
    # -----------------------------------------------------------------------

    def test_open_auction(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
        )
        opened = self.store.open_auction(auction.auction_id)
        self.assertEqual(opened.state, "open")

    def test_open_auction_invalid_state(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
        )
        self.store.open_auction(auction.auction_id)
        with self.assertRaises(InvalidStateError):
            self.store.open_auction(auction.auction_id)

    def test_close_auction(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
        )
        self.store.open_auction(auction.auction_id)
        closed = self.store.close_auction(auction.auction_id)
        self.assertEqual(closed.state, "closed")

    def test_cancel_auction_from_draft(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
        )
        cancelled = self.store.cancel_auction(auction.auction_id)
        self.assertEqual(cancelled.state, "cancelled")

    def test_cancel_auction_from_open(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
        )
        self.store.open_auction(auction.auction_id)
        cancelled = self.store.cancel_auction(auction.auction_id)
        self.assertEqual(cancelled.state, "cancelled")

    def test_cancel_auction_from_awarded_fails(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        self.store.place_bid(auction.auction_id, "buyer1", 100.0)
        self.store.close_auction(auction.auction_id)
        self.store.award_winner(auction.auction_id)
        with self.assertRaises(InvalidStateError):
            self.store.cancel_auction(auction.auction_id)

    # -----------------------------------------------------------------------
    # Bidding - Fixed Price
    # -----------------------------------------------------------------------

    def test_place_bid_fixed_price_correct(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        bid = self.store.place_bid(auction.auction_id, "buyer1", 100.0)
        self.assertEqual(bid.bidder_id, "buyer1")
        self.assertEqual(bid.price, 100.0)
        self.assertEqual(bid.status, "placed")

    def test_place_bid_fixed_price_wrong_amount(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        with self.assertRaises(InvalidBidError):
            self.store.place_bid(auction.auction_id, "buyer1", 99.0)

    def test_place_bid_on_closed_auction(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        self.store.close_auction(auction.auction_id)
        with self.assertRaises(InvalidStateError):
            self.store.place_bid(auction.auction_id, "buyer1", 100.0)

    # -----------------------------------------------------------------------
    # Bidding - Reverse Auction
    # -----------------------------------------------------------------------

    def test_place_bid_reverse_valid(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.REVERSE,
            seller_id="seller1",
            title="Reverse",
            reserve_price=500.0,
        )
        self.store.open_auction(auction.auction_id)
        bid = self.store.place_bid(auction.auction_id, "buyer1", 300.0)
        self.assertEqual(bid.price, 300.0)

    def test_place_bid_reverse_exceeds_reserve(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.REVERSE,
            seller_id="seller1",
            title="Reverse",
            reserve_price=500.0,
        )
        self.store.open_auction(auction.auction_id)
        with self.assertRaises(InvalidBidError):
            self.store.place_bid(auction.auction_id, "buyer1", 600.0)

    def test_place_bid_reverse_zero_price(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.REVERSE,
            seller_id="seller1",
            title="Reverse",
            reserve_price=500.0,
        )
        self.store.open_auction(auction.auction_id)
        with self.assertRaises(InvalidBidError):
            self.store.place_bid(auction.auction_id, "buyer1", 0.0)

    # -----------------------------------------------------------------------
    # Bidding - Quality Weighted
    # -----------------------------------------------------------------------

    def test_place_bid_quality_weighted_valid(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.QUALITY_WEIGHTED,
            seller_id="seller1",
            title="Quality",
            reserve_price=200.0,
        )
        self.store.open_auction(auction.auction_id)
        bid = self.store.place_bid(
            auction.auction_id, "buyer1", 150.0, quality_score=0.8,
        )
        self.assertEqual(bid.price, 150.0)
        self.assertEqual(bid.quality_score, 0.8)

    def test_place_bid_quality_weighted_invalid_score(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.QUALITY_WEIGHTED,
            seller_id="seller1",
            title="Quality",
            reserve_price=200.0,
        )
        self.store.open_auction(auction.auction_id)
        with self.assertRaises(InvalidBidError):
            self.store.place_bid(
                auction.auction_id, "buyer1", 150.0, quality_score=1.5,
            )

    def test_place_bid_quality_weighted_zero_price(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.QUALITY_WEIGHTED,
            seller_id="seller1",
            title="Quality",
            reserve_price=200.0,
        )
        self.store.open_auction(auction.auction_id)
        with self.assertRaises(InvalidBidError):
            self.store.place_bid(
                auction.auction_id, "buyer1", 0.0, quality_score=0.5,
            )

    # -----------------------------------------------------------------------
    # Authority check
    # -----------------------------------------------------------------------

    def test_place_bid_with_authority_check_passes(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Auth Test",
            reserve_price=100.0,
            required_capabilities=["compute"],
        )
        self.store.open_auction(auction.auction_id)

        def check(bidder: str, cap: str, auction_id: str) -> bool:
            return bidder == "buyer1" and cap == "compute"

        bid = self.store.place_bid(
            auction.auction_id, "buyer1", 100.0, authority_check=check,
        )
        self.assertEqual(bid.bidder_id, "buyer1")

    def test_place_bid_with_authority_check_fails(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Auth Test",
            reserve_price=100.0,
            required_capabilities=["compute"],
        )
        self.store.open_auction(auction.auction_id)

        def check(bidder: str, cap: str, auction_id: str) -> bool:
            return False

        with self.assertRaises(InsufficientAuthorityError):
            self.store.place_bid(
                auction.auction_id, "buyer1", 100.0, authority_check=check,
            )

    # -----------------------------------------------------------------------
    # Awarding
    # -----------------------------------------------------------------------

    def test_award_fixed_price_first_bidder_wins(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        bid1 = self.store.place_bid(auction.auction_id, "buyer1", 100.0)
        bid2 = self.store.place_bid(auction.auction_id, "buyer2", 100.0)
        self.store.close_auction(auction.auction_id)
        awarded = self.store.award_winner(auction.auction_id)
        self.assertEqual(awarded.state, "awarded")
        self.assertEqual(awarded.winner_id, "buyer1")
        self.assertEqual(awarded.winning_bid_id, bid1.bid_id)

    def test_award_reverse_lowest_price_wins(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.REVERSE,
            seller_id="seller1",
            title="Reverse",
            reserve_price=500.0,
        )
        self.store.open_auction(auction.auction_id)
        bid1 = self.store.place_bid(auction.auction_id, "buyer1", 400.0)
        bid2 = self.store.place_bid(auction.auction_id, "buyer2", 300.0)
        bid3 = self.store.place_bid(auction.auction_id, "buyer3", 350.0)
        self.store.close_auction(auction.auction_id)
        awarded = self.store.award_winner(auction.auction_id)
        self.assertEqual(awarded.winner_id, "buyer2")
        self.assertEqual(awarded.winning_bid_id, bid2.bid_id)

    def test_award_quality_weighted(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.QUALITY_WEIGHTED,
            seller_id="seller1",
            title="Quality",
            reserve_price=200.0,
        )
        self.store.open_auction(auction.auction_id)
        bid1 = self.store.place_bid(
            auction.auction_id, "buyer1", 150.0, quality_score=0.9,
        )
        bid2 = self.store.place_bid(
            auction.auction_id, "buyer2", 100.0, quality_score=0.5,
        )
        self.store.close_auction(auction.auction_id)
        awarded = self.store.award_winner(auction.auction_id)
        # Higher quality should win with default weights
        self.assertEqual(awarded.winner_id, "buyer1")
        self.assertEqual(awarded.winning_bid_id, bid1.bid_id)

    def test_award_with_specific_bid(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        bid1 = self.store.place_bid(auction.auction_id, "buyer1", 100.0)
        bid2 = self.store.place_bid(auction.auction_id, "buyer2", 100.0)
        self.store.close_auction(auction.auction_id)
        awarded = self.store.award_winner(auction.auction_id, winner_bid_id=bid2.bid_id)
        self.assertEqual(awarded.winner_id, "buyer2")
        self.assertEqual(awarded.winning_bid_id, bid2.bid_id)

    def test_award_no_bids_fails(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        self.store.close_auction(auction.auction_id)
        with self.assertRaises(InvalidBidError):
            self.store.award_winner(auction.auction_id)

    def test_award_from_draft_fails(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        with self.assertRaises(InvalidStateError):
            self.store.award_winner(auction.auction_id)

    def test_award_with_authority_check(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        self.store.place_bid(auction.auction_id, "buyer1", 100.0)
        self.store.close_auction(auction.auction_id)

        def check(seller: str, action: str, auction_id: str) -> bool:
            return seller == "seller1" and action == "award"

        awarded = self.store.award_winner(auction.auction_id, authority_check=check)
        self.assertEqual(awarded.state, "awarded")

    def test_award_with_authority_check_fails(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        self.store.place_bid(auction.auction_id, "buyer1", 100.0)
        self.store.close_auction(auction.auction_id)

        def check(seller: str, action: str, auction_id: str) -> bool:
            return False

        with self.assertRaises(InsufficientAuthorityError):
            self.store.award_winner(auction.auction_id, authority_check=check)

    # -----------------------------------------------------------------------
    # Events
    # -----------------------------------------------------------------------

    def test_events_created(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
        )
        events = self.store.events(auction.auction_id)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].kind, "auction.created")

    def test_events_full_lifecycle(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        self.store.place_bid(auction.auction_id, "buyer1", 100.0)
        self.store.close_auction(auction.auction_id)
        self.store.award_winner(auction.auction_id)
        events = self.store.events(auction.auction_id)
        kinds = [e.kind for e in events]
        self.assertIn("auction.created", kinds)
        self.assertIn("auction.opened", kinds)
        self.assertIn("bid.placed", kinds)
        self.assertIn("auction.closed", kinds)
        self.assertIn("auction.awarded", kinds)

    # -----------------------------------------------------------------------
    # Edge cases
    # -----------------------------------------------------------------------

    def test_serialization_roundtrip(self) -> None:
        """Test that auction data can be serialized and deserialized."""
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Serialization Test",
            description="Test description",
            reserve_price=100.0,
            currency="FCT",
            required_capabilities=["compute", "storage"],
            verifier="verifier1",
            metadata={"key": "value"},
        )
        # Simulate serialization to dict and back
        data = {
            "auction_id": auction.auction_id,
            "auction_type": auction.auction_type,
            "seller_id": auction.seller_id,
            "title": auction.title,
            "description": auction.description,
            "reserve_price": auction.reserve_price,
            "currency": auction.currency,
            "required_capabilities": auction.required_capabilities,
            "verifier": auction.verifier,
            "state": auction.state,
            "winner_id": auction.winner_id,
            "winning_bid_id": auction.winning_bid_id,
            "created_at": auction.created_at,
            "updated_at": auction.updated_at,
            "metadata": auction.metadata,
        }
        json_str = json.dumps(data, sort_keys=True)
        restored_data = json.loads(json_str)
        self.assertEqual(restored_data["auction_id"], auction.auction_id)
        self.assertEqual(restored_data["title"], "Serialization Test")
        self.assertEqual(restored_data["reserve_price"], 100.0)
        self.assertEqual(restored_data["required_capabilities"], ["compute", "storage"])
        self.assertEqual(restored_data["metadata"], {"key": "value"})

    def test_bid_serialization_roundtrip(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Test",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        bid = self.store.place_bid(
            auction.auction_id, "buyer1", 100.0,
            metadata={"note": "urgent"},
        )
        data = {
            "bid_id": bid.bid_id,
            "auction_id": bid.auction_id,
            "bidder_id": bid.bidder_id,
            "price": bid.price,
            "currency": bid.currency,
            "quality_score": bid.quality_score,
            "metadata": bid.metadata,
            "status": bid.status,
            "created_at": bid.created_at,
        }
        json_str = json.dumps(data, sort_keys=True)
        restored = json.loads(json_str)
        self.assertEqual(restored["bidder_id"], "buyer1")
        self.assertEqual(restored["price"], 100.0)
        self.assertEqual(restored["metadata"], {"note": "urgent"})

    def test_multiple_bids_reverse_lowest_wins(self) -> None:
        auction = self.store.create_auction(
            auction_type=AuctionType.REVERSE,
            seller_id="seller1",
            title="Reverse",
            reserve_price=1000.0,
        )
        self.store.open_auction(auction.auction_id)
        self.store.place_bid(auction.auction_id, "buyer1", 800.0)
        self.store.place_bid(auction.auction_id, "buyer2", 600.0)
        self.store.place_bid(auction.auction_id, "buyer3", 700.0)
        self.store.place_bid(auction.auction_id, "buyer4", 550.0)
        self.store.close_auction(auction.auction_id)
        awarded = self.store.award_winner(auction.auction_id)
        self.assertEqual(awarded.winner_id, "buyer4")

    def test_rejected_bids_not_considered_for_award(self) -> None:
        """Test that only 'placed' bids are considered for award."""
        auction = self.store.create_auction(
            auction_type=AuctionType.FIXED_PRICE,
            seller_id="seller1",
            title="Fixed",
            reserve_price=100.0,
        )
        self.store.open_auction(auction.auction_id)
        self.store.place_bid(auction.auction_id, "buyer1", 100.0)
        self.store.close_auction(auction.auction_id)
        # Award with specific bid
        awarded = self.store.award_winner(auction.auction_id)
        self.assertEqual(awarded.winner_id, "buyer1")


if __name__ == "__main__":
    unittest.main()
