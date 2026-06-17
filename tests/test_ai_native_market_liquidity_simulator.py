"""
Tests for market liquidity simulator (DS-206).

Covers: supply/demand flow, failed delivery + dispute, liquidity shock,
policy denial, serialisation, and edge cases.
"""

import sys
import os
import json

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_environment_lab.ai_native.market_liquidity_simulator import (
    AgentNotFoundError,
    BidNotFoundError,
    EscrowError,
    InsufficientAuthorityError,
    ListingNotFoundError,
    MarketLiquiditySimulator,
    MarketSimulatorError,
    SimulationEvent,
    InvalidActionError,
)

from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


@pytest.fixture
def simulator():
    """Return a fresh MarketLiquiditySimulator with in-memory backends."""
    escrow = EscrowLedger(":memory:")
    market = AgentMarket(":memory:")
    disputes = DisputeResolver(":memory:")
    return MarketLiquiditySimulator(escrow, market, disputes)


@pytest.fixture
def simulator_with_policy():
    """Simulator with a policy check that denies 'liquidity_shock' for non-admin agents."""
    escrow = EscrowLedger(":memory:")
    market = AgentMarket(":memory:")
    disputes = DisputeResolver(":memory:")

    def policy(action, agent_id, proof):
        if action == "liquidity_shock" and agent_id != "admin":
            return False
        return True

    return MarketLiquiditySimulator(
        escrow, market, disputes, policy_check=policy
    )


# -------------------------------------------------------------------
# Basic supply and demand flow
# -------------------------------------------------------------------

def test_add_agent(simulator):
    acc = simulator.add_agent("alice", 100)
    assert acc.balance == 100
    assert simulator.get_balance("alice") == 100


def test_create_listing(simulator):
    simulator.add_agent("alice", 200)
    listing = simulator.create_listing("alice", "text_service", price=50.0)
    assert listing.seller_id == "alice"
    assert listing.price == 50.0
    assert listing.status == "active"


def test_place_bid_success(simulator):
    simulator.add_agent("alice", 200)
    simulator.add_agent("bob", 100)
    listing = simulator.create_listing("alice", "task", price=30.0)
    bid = simulator.place_bid("bob", listing.listing_id)
    assert bid.status == "placed"
    # Escrow holds the amount
    assert simulator.get_balance("bob") == 100 - 30
    # Listing still active until accepted
    assert simulator.market.get_listing(listing.listing_id).status == "active"


def test_place_bid_insufficient_funds(simulator):
    simulator.add_agent("alice", 200)
    simulator.add_agent("bob", 5)
    listing = simulator.create_listing("alice", "task", price=30.0)
    with pytest.raises(EscrowError):
        simulator.place_bid("bob", listing.listing_id)


def test_accept_and_complete_bid_success(simulator):
    simulator.add_agent("seller", 0)
    simulator.add_agent("buyer", 100)
    listing = simulator.create_listing("seller", "work", price=40.0)
    bid = simulator.place_bid("buyer", listing.listing_id)

    simulator.accept_bid(bid.bid_id)
    # after acceptance, listing becomes in_progress
    assert simulator.market.get_listing(listing.listing_id).status == "in_progress"

    simulator.complete_bid(bid.bid_id, success=True)
    # Escrow released to seller: buyer had 60, seller 0; after: buyer 60, seller 40
    assert simulator.get_balance("buyer") == 60
    assert simulator.get_balance("seller") == 40
    # Listing completed
    assert simulator.market.get_listing(listing.listing_id).status == "completed"


def test_failed_delivery_and_dispute_refund(simulator):
    simulator.add_agent("seller", 0)
    simulator.add_agent("buyer", 100)
    listing = simulator.create_listing("seller", "work", price=60.0)
    bid = simulator.place_bid("buyer", listing.listing_id)
    simulator.accept_bid(bid.bid_id)
    # Fail the delivery
    simulator.complete_bid(bid.bid_id, success=False)

    # file dispute
    case = simulator.file_dispute(bid.bid_id, "buyer", "work not delivered")
    assert case.resolved is False

    # resolve in claimant's favour
    res = simulator.resolve_dispute(case.case_id, "claimant_wins", "no delivery")
    # Escrow refund to buyer
    assert simulator.get_balance("buyer") == 100
    assert simulator.get_balance("seller") == 0
    # case resolved
    assert simulator.dispute_cases[case.case_id].resolved is True


def test_dispute_respondent_wins(simulator):
    simulator.add_agent("seller", 0)
    simulator.add_agent("buyer", 100)
    listing = simulator.create_listing("seller", "work", price=60.0)
    bid = simulator.place_bid("buyer", listing.listing_id)
    simulator.accept_bid(bid.bid_id)
    simulator.complete_bid(bid.bid_id, success=False)
    case = simulator.file_dispute(bid.bid_id, "buyer", "bad work")
    res = simulator.resolve_dispute(case.case_id, "respondent_wins", "work was fine")
    # Seller gets the funds
    assert simulator.get_balance("seller") == 60
    assert simulator.get_balance("buyer") == 40


# -------------------------------------------------------------------
# Liquidity shocks
# -------------------------------------------------------------------

def test_inject_liquidity(simulator):
    simulator.add_agent("alice", 0)
    simulator.liquidity_shock("alice", 500, "inject")
    assert simulator.get_balance("alice") == 500


def test_withdraw_liquidity(simulator):
    simulator.add_agent("alice", 200)
    simulator.liquidity_shock("alice", 100, "withdraw")
    assert simulator.get_balance("alice") == 100
    with pytest.raises(EscrowError):
        simulator.liquidity_shock("alice", 200, "withdraw")


def test_liquidity_shock_denied_by_policy(simulator_with_policy):
    simulator_with_policy.add_agent("alice", 0)
    with pytest.raises(InsufficientAuthorityError):
        simulator_with_policy.liquidity_shock("alice", 100, "inject", capability_proof={"agent": "alice"})
    # admin can inject
    simulator_with_policy.add_agent("admin", 0)
    simulator_with_policy.liquidity_shock("admin", 100, "inject")
    assert simulator_with_policy.get_balance("admin") == 100


# -------------------------------------------------------------------
# Repricing
# -------------------------------------------------------------------

def test_reprice_listings(simulator):
    simulator.add_agent("a", 100)
    simulator.add_agent("b", 100)
    l1 = simulator.create_listing("a", "task1", price=50.0)
    l2 = simulator.create_listing("a", "task2", price=80.0)
    # no bids yet, demand < supply -> prices should decrease
    simulator.reprice_listings(elasticity=0.5)
    # after reprice, both prices should be lower
    updated1 = simulator.market.get_listing(l1.listing_id)
    updated2 = simulator.market.get_listing(l2.listing_id)
    assert updated1.price < 50.0
    assert updated2.price < 80.0

    # place a bid on first listing -> demand/supply = 1/2 => adjustment factor 1 -0.5*1/2 = 0.75
    simulator.place_bid("b", l1.listing_id, price=50.0)
    simulator.reprice_listings(elasticity=0.5)
    final1 = simulator.market.get_listing(l1.listing_id)
    final2 = simulator.market.get_listing(l2.listing_id)
    # after a bid placed, demand increased -> prices increase slightly from previous low
    assert final1.price > updated1.price
    assert final2.price > updated2.price


# -------------------------------------------------------------------
# Simulate step sequence
# -------------------------------------------------------------------

def test_simulate_success_sequence(simulator):
    steps = [
        {"action": "add_agent", "agent_id": "seller", "balance": 0},
        {"action": "add_agent", "agent_id": "buyer", "balance": 200},
        {"action": "create_listing", "seller_id": "seller", "affordance_name": "work", "price": 100.0},
        {"action": "place_bid", "buyer_id": "buyer", "listing_id": "__auto__"},  # will fail because listing_id unknown; we need to capture
    ]
    # For sequence, we need to refer to listing/bid ids. We'll demonstrate with a simpler test:
    simulator.add_agent("seller", 0)
    simulator.add_agent("buyer", 200)
    listing = simulator.create_listing("seller", "work", 100.0)
    steps = [
        {"action": "place_bid", "buyer_id": "buyer", "listing_id": listing.listing_id, "price": 100.0},
        {"action": "accept_bid", "bid_id": "__auto__"},  # can't get bid_id without knowing
    ]
    # We'll test a full sequence manually using step dicts that return events.
    bid = simulator.place_bid("buyer", listing.listing_id, 100.0)
    seq = [
        {"action": "accept_bid", "bid_id": bid.bid_id},
        {"action": "complete_bid", "bid_id": bid.bid_id, "success": True},
    ]
    events = simulator.simulate(seq)
    assert events[0].result == "success"
    assert events[1].result == "success"
    assert simulator.get_balance("seller") == 100
    assert simulator.get_balance("buyer") == 100


def test_simulate_failure_in_sequence(simulator):
    simulator.add_agent("seller", 0)
    simulator.add_agent("buyer", 10)
    listing = simulator.create_listing("seller", "work", 100.0)
    # Place bid that will fail due to insufficient funds
    events = simulator.simulate([
        {"action": "place_bid", "buyer_id": "buyer", "listing_id": listing.listing_id, "price": 100.0},
    ])
    assert len(events) == 1
    assert "failure" in events[0].result
    # Balances unchanged
    assert simulator.get_balance("buyer") == 10


# -------------------------------------------------------------------
# Serialisation / audit events
# -------------------------------------------------------------------

def test_events_recorded(simulator):
    simulator.add_agent("a", 100)
    listing = simulator.create_listing("a", "deliver", 10.0)
    # events list should contain two success events
    assert len(simulator.events) == 2
    for ev in simulator.events:
        assert isinstance(ev, SimulationEvent)
        assert ev.result == "success"

    # simulate a failure step
    events = simulator.simulate([
        {"action": "place_bid", "buyer_id": "a", "listing_id": listing.listing_id, "price": 999},
    ])
    assert len(events) == 1
    assert "failure" in events[0].result


def test_causal_ledger_integration(simulator):
    causal = CausalLedger(":memory:")
    sim = MarketLiquiditySimulator(
        EscrowLedger(":memory:"),
        AgentMarket(":memory:"),
        DisputeResolver(":memory:"),
        causal_ledger=causal,
    )
    sim.add_agent("alice", 100)
    sim.add_agent("bob", 100)
    listing = sim.create_listing("alice", "task", price=1.0)  # positive price required
    bid = sim.place_bid("bob", listing.listing_id)
    sim.accept_bid(bid.bid_id)
    sim.complete_bid(bid.bid_id, success=True)
    # Check that causal events were appended
    evs = causal.replay()
    assert len(evs) >= 4  # add_agent, create_listing, place_bid, accept, complete, etc.


# -------------------------------------------------------------------
# Edge cases
# -------------------------------------------------------------------

def test_double_agent_creation_raises(simulator):
    simulator.add_agent("a", 0)
    with pytest.raises(MarketSimulatorError):
        simulator.add_agent("a", 0)


def test_place_bid_on_non_active_listing_raises(simulator):
    simulator.add_agent("a", 100)
    simulator.add_agent("b", 100)
    listing = simulator.create_listing("a", "task")
    # directly cancel the listing through market
    sim_market = simulator.market
    # there's no cancel in AgentMarket; we can manually set status?
    cur = sim_market._conn.cursor()
    cur.execute("UPDATE market_listings SET status = 'cancelled' WHERE listing_id = ?", (listing.listing_id,))
    sim_market._conn.commit()
    # update internal cache
    simulator.active_listings[listing.listing_id] = sim_market.get_listing(listing.listing_id)
    with pytest.raises(InvalidActionError):
        simulator.place_bid("b", listing.listing_id)


def test_dispute_on_successful_bid_raises(simulator):
    simulator.add_agent("seller", 0)
    simulator.add_agent("buyer", 100)
    listing = simulator.create_listing("seller", "work")
    bid = simulator.place_bid("buyer", listing.listing_id)
    simulator.accept_bid(bid.bid_id)
    simulator.complete_bid(bid.bid_id, success=True)
    with pytest.raises(InvalidActionError):
        simulator.file_dispute(bid.bid_id, "buyer", "should not allow")


def test_reprice_no_active_listings(simulator):
    simulator.reprice_listings()  # should not raise


def test_liquidity_shock_on_nonexistent_agent_raises(simulator):
    with pytest.raises(AgentNotFoundError):
        simulator.liquidity_shock("ghost", 10)


def test_policy_deny_create_listing(simulator_with_policy):
    # policy only denies liquidity_shock for non-admin, create_listing should be allowed
    simulator_with_policy.add_agent("alice", 100)
    # should succeed
    listing = simulator_with_policy.create_listing("alice", "task")
    assert listing is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
