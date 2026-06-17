"""
Tests for market_stress_replay module.
"""

import pytest
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market_stress_replay import (
    MarketStressReplay,
    StressEvent,
    InsufficientAuthorityError,
    VerifierOutageError,
    AgentNotFoundError,
    ListingNotFoundError,
    BidNotFoundError,
)


@pytest.fixture
def components():
    """Create fresh in-memory instances."""
    market = AgentMarket(":memory:")
    escrow = EscrowLedger(":memory:")
    disputes = DisputeResolver(":memory:")
    rep = ReputationLedger(":memory:")
    return market, escrow, disputes, rep


class TestMarketStressReplayHappyPath:
    """Test normal market operations sequence."""

    def test_create_agent_and_listing(self, components):
        market, escrow, disputes, rep = components
        r = MarketStressReplay(market, escrow, disputes, rep)
        acct = r.add_agent("alice", balance=1000)
        assert acct.balance == 1000
        listing = r.create_listing("alice", "compute", price=10.0, verifier="v1")
        assert listing.price == 10.0
        assert listing.seller_id == "alice"

    def test_full_happy_path(self, components):
        market, escrow, disputes, rep = components
        r = MarketStressReplay(market, escrow, disputes, rep)
        # Setup
        r.add_agent("alice", balance=1000)
        li = r.create_listing("alice", "compute", price=50.0, verifier="v1")
        r.add_agent("bob", balance=500)
        # Bob places bid
        bid = r.place_bid("bob", li.listing_id)
        assert bid.status == "placed"
        assert escrow.balance("bob") == 450  # 500 - 50
        # Alice accepts
        r.accept_bid(bid.bid_id, "alice")
        # Complete successfully
        r.complete_bid(bid.bid_id, success=True)
        # Balances updated
        assert escrow.balance("alice") == 1050
        assert escrow.balance("bob") == 450
        assert len(r.get_events()) == 6  # add_agent alice, create_listing, add_agent bob, place_bid, accept, complete


class TestPolicyDenial:
    """Test that policy denial raises and records failure."""

    def test_policy_denial_listing(self, components):
        market, escrow, disputes, rep = components
        r = MarketStressReplay(market, escrow, disputes, rep,
                               policy_check=lambda action, agent, proof: agent != "mallory")
        r.add_agent("alice", balance=100)
        with pytest.raises(InsufficientAuthorityError):
            r.create_listing("mallory", "bad", capability_proof={"token": "x"})
        # Check that a failure event was recorded
        events = r.get_events()
        assert len(events) == 2  # add_agent alice success, create_listing failure
        failure_event = [e for e in events if e.result.startswith("failure")][0]
        assert failure_event.action == "create_listing"
        assert failure_event.agent_id == "mallory"


class TestSerialization:
    """Test event serialization and replay via import/export."""

    def test_export_import_replay(self, components):
        market, escrow, disputes, rep = components
        r = MarketStressReplay(market, escrow, disputes, rep)
        r.add_agent("alice", 1000)
        r.create_listing("alice", "cpu", price=10.0)
        events_export = r.export_events()
        # Simulate another instance and replay exported events
        market2 = AgentMarket(":memory:")
        escrow2 = EscrowLedger(":memory:")
        disputes2 = DisputeResolver(":memory:")
        rep2 = ReputationLedger(":memory:")
        r2 = MarketStressReplay(market2, escrow2, disputes2, rep2)
        r2.import_events(events_export)
        # Replay should not raise
        # Re-execute the actions from imported events
        # We need to replay the original actions, but we can't directly replay from StressEvent objects; we need the original param dicts.
        # Instead we can capture the param dicts and use replay_events. We'll test that by storing actions separately.
        # For now, test that import/export round-trips.
        assert len(r2.get_events()) == len(events_export)
        assert r2.get_events()[0].action == "add_agent"
        # Replay the exported events by reconstructing action dicts
        actions = [
            {"action": e.action, **e.params}
            for e in r.get_events()
        ]
        r2.replay_events(actions)
        # verify balances match original
        assert escrow2.balance("alice") == escrow.balance("alice")


class TestEdgeCases:
    """Test verifier outage and malicious counterparty."""

    def test_verifier_outage_blocks_bid(self, components):
        market, escrow, disputes, rep = components
        r = MarketStressReplay(market, escrow, disputes, rep)
        r.add_agent("seller", 100)
        li = r.create_listing("seller", "task", price=10.0, verifier="v1")
        r.add_agent("buyer", 100)
        # Mark verifier down
        r.simulate_verifier_outage("v1", down=True)
        with pytest.raises(VerifierOutageError):
            r.place_bid("buyer", li.listing_id)
        # After restoring verifier, bid succeeds
        r.simulate_verifier_outage("v1", down=False)
        bid = r.place_bid("buyer", li.listing_id)
        assert bid.status == "placed"

    def test_malicious_counterparty_creates_dispute(self, components):
        market, escrow, disputes, rep = components
        r = MarketStressReplay(market, escrow, disputes, rep)
        r.add_agent("honest", 1000)
        li = r.create_listing("honest", "task", price=50.0)
        r.add_agent("malicious", 500)
        r.simulate_malicious_counterparty("malicious", li.listing_id)
        events = r.get_events()
        # Should have at least one dispute case event
        dispute_events = [e for e in events if e.action == "simulate_malicious_counterparty" and "dispute" in e.result]
        assert len(dispute_events) >= 1
        # Also check that escrow still holds money
        # The malicious agent's bid should have been placed and then completed as failure, so escrow holds 50.
        # Expect that the dispute was filed by honest seller.
        # Verify that the dispute resolver has a case
        # We'll check that there is a case in the dispute resolver
        assert len(disputes.list_cases()) >= 1

    def test_peer_failure_records_event(self, components):
        market, escrow, disputes, rep = components
        r = MarketStressReplay(market, escrow, disputes, rep)
        r.add_agent("peer", 100)
        r.simulate_peer_failure("peer")
        events = r.get_events()
        failure = [e for e in events if e.action == "simulate_peer_failure"][0]
        assert failure.result == "success"
        # Check internal peer status
        assert r._peer_status["peer"] == False
