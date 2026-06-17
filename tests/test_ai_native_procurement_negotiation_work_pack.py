"""
Tests for ProcurementNegotiationWorkPack.
"""

import json
import time

import pytest

from agent_environment_lab.ai_native.procurement_negotiation_work_pack import (
    ProcurementNegotiationWorkPack,
    ProcurementNegotiationContext,
    ProcurementRecord,
    ProcurementState,
    AuthorityDeniedError,
    InvalidStateError,
    WorkPackNotFoundError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def wallet():
    w = CapabilityWallet(db_path=":memory:")
    # Create a default "buyer" agent with a grant that allows all procurement actions
    grant = w.create_grant(
        name="buyer_grant",
        allowed_actions=[
            "procurement:create_requirement",
            "procurement:discover_offers",
            "procurement:negotiate",
            "procurement:accept_offer",
            "procurement:fund_escrow",
            "procurement:start_work",
            "procurement:deliver_work",
            "procurement:verify_delivery",
            "procurement:release_payment",
            "procurement:raise_dispute",
            "procurement:resolve_dispute",
            "procurement:complete",
            "procurement:cancel",
        ],
        status="active",
    )
    # Also need a "seller" agent? Later steps use buyer grant for all actions;
    # in real life seller would have different grant, but we simplify.
    return w


@pytest.fixture
def market():
    return AgentMarket(db_path=":memory:")


@pytest.fixture
def escrow():
    return EscrowLedger(db_path=":memory:")


@pytest.fixture
def dispute_resolver():
    return DisputeResolver(db_path=":memory:")


@pytest.fixture
def reputation():
    return ReputationLedger(db_path=":memory:")


@pytest.fixture
def verifier_mesh():
    return VerifierMesh(db_path=":memory:")


@pytest.fixture
def ledger():
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def attestation_store():
    return VerifierAttestationStore(db_path=":memory:")


@pytest.fixture
def grant_id(wallet):
    # Return the grant id of the pre-created grant
    return wallet.list_grants()[0].grant_id


@pytest.fixture
def context(wallet, market, escrow, dispute_resolver, reputation, verifier_mesh, ledger):
    return ProcurementNegotiationContext(
        wallet=wallet,
        market=market,
        escrow=escrow,
        dispute_resolver=dispute_resolver,
        reputation=reputation,
        verifier_mesh=verifier_mesh,
        ledger=ledger,
    )


@pytest.fixture
def work_pack(context):
    return ProcurementNegotiationWorkPack(context)


# ---------------------------------------------------------------------------
# Helper: create a listing in the market
# ---------------------------------------------------------------------------

def create_active_listing(market: AgentMarket, seller_id: str, price: float = 100.0) -> str:
    listing = market.create_listing(
        seller_id=seller_id,
        affordance_name="Test service",
        price=price,
        currency="FCT",
        required_capabilities=["procurement:accept_offer"],
    )
    return listing.listing_id


# ---------------------------------------------------------------------------
# Happy-path tests
# ---------------------------------------------------------------------------

class TestProcurementHappyPath:

    def test_full_flow_from_creation_to_completion(self, work_pack, grant_id, market, escrow):
        # Setup: seller must exist in escrow ledger; register seller account with some balance (0)
        escrow.create_account("seller", balance=0)
        # Also buyer account must be created with sufficient funds; we will create later
        escrow.create_account("buyer", balance=200)

        pack = work_pack.create_requirement(
            intent_id="intent_1",
            buyer="buyer",
            grant_id=grant_id,
            requirement_description="Need a widget",
            price_budget=100.0,
        )
        assert pack.state == "requirement_created"

        # Create a listing
        listing_id = create_active_listing(market, "seller", 80.0)

        # Discover offers
        offers = work_pack.discover_offers(pack.pack_id, grant_id, max_price=100.0)
        assert len(offers) == 1
        assert pack.state == "offers_discovered"

        # Accept offer
        pack = work_pack.accept_offer(pack.pack_id, grant_id, listing_id)
        assert pack.state == "offer_accepted"
        assert pack.seller == "seller"
        assert pack.price == 80.0

        # Fund escrow
        pack = work_pack.fund_escrow(pack.pack_id, grant_id)
        assert pack.state == "escrow_funded"

        # Start work
        pack = work_pack.start_work(pack.pack_id, grant_id)
        assert pack.state == "work_in_progress"

        # Deliver work
        pack = work_pack.deliver_work(pack.pack_id, grant_id, {"result": "widget done"})
        assert pack.state == "delivery_proven"

        # Verify delivery (with no verifier, assumes pass)
        pack, proof = work_pack.verify_delivery(pack.pack_id, grant_id)
        assert proof is not None
        assert proof.state == "passed"  # because we marked passed due to no verifier? In code we do proof.mark_passed() without verifier. Yes.

        # Release payment
        pack = work_pack.release_payment(pack.pack_id, grant_id)
        assert pack.state == "payment_released"

        # Complete
        pack = work_pack.complete(pack.pack_id, grant_id)
        assert pack.state == "completed"

        # Check reputation
        rep = work_pack._context.reputation
        assert rep.score("buyer") > 0
        assert rep.score("seller") > 0

    def test_negotiation_happy_path(self, work_pack, grant_id, market, escrow):
        escrow.create_account("seller", 0)
        escrow.create_account("buyer", 200)
        pack = work_pack.create_requirement("intent_1", "buyer", grant_id, "req", 100.0)
        listing_id = create_active_listing(market, "seller", 150.0)  # above budget
        offers = work_pack.discover_offers(pack.pack_id, grant_id, max_price=200)
        assert len(offers) == 1

        # Negotiate: propose lower price
        pack = work_pack.negotiate(pack.pack_id, grant_id, "Can we do 120?", proposed_price=120.0)
        assert pack.state == "negotiating"
        assert pack.price == 120.0

        # accept offer (still at 120, but listing price is 150; accept_offer uses listing price, not pack.price)
        # We'll need to create a listing with 120 or modify; but accept_offer takes listing_id and uses its price.
        # So we'll create a new listing at 120 after negotiation (simulated)
        new_listing_id = create_active_listing(market, "seller", 120.0)
        pack = work_pack.accept_offer(pack.pack_id, grant_id, new_listing_id)
        assert pack.state == "offer_accepted"
        assert pack.price == 120.0


# ---------------------------------------------------------------------------
# Error and edge-case tests
# ---------------------------------------------------------------------------

class TestProcurementErrors:

    def test_unauthorized_action(self, work_pack, wallet, grant_id):
        # Create a grant with limited actions (no discover_offers)
        limited_grant = wallet.create_grant(
            name="limited",
            allowed_actions=["procurement:create_requirement"],
            status="active",
        )
        pack = work_pack.create_requirement(
            "int", "buyer", limited_grant.grant_id, "req", 100
        )
        with pytest.raises(AuthorityDeniedError):
            work_pack.discover_offers(pack.pack_id, limited_grant.grant_id)

    def test_invalid_state_transition(self, work_pack, grant_id):
        pack = work_pack.create_requirement("int", "buyer", grant_id, "req", 100)
        # try to accept offer without discovering offers
        with pytest.raises(InvalidStateError):
            work_pack.accept_offer(pack.pack_id, grant_id, "nonexistent")

    def test_escrow_insufficient_balance(self, work_pack, grant_id, market, escrow):
        escrow.create_account("buyer", balance=10)  # less than price
        escrow.create_account("seller", 0)
        pack = work_pack.create_requirement("int", "buyer", grant_id, "req", 100)
        listing_id = create_active_listing(market, "seller", 80)
        work_pack.discover_offers(pack.pack_id, grant_id)
        pack = work_pack.accept_offer(pack.pack_id, grant_id, listing_id)
        with pytest.raises(ProcurementWorkPackError):
            work_pack.fund_escrow(pack.pack_id, grant_id)

    def test_dispute_flow(self, work_pack, grant_id, market, escrow):
        escrow.create_account("buyer", 200)
        escrow.create_account("seller", 0)
        pack = work_pack.create_requirement("int", "buyer", grant_id, "req", 100)
        listing_id = create_active_listing(market, "seller", 80)
        work_pack.discover_offers(pack.pack_id, grant_id)
        pack = work_pack.accept_offer(pack.pack_id, grant_id, listing_id)
        # raise dispute before funding escrow
        pack = work_pack.raise_dispute(pack.pack_id, grant_id, "Bad service")
        assert pack.state == "disputed"
        # resolve dispute
        pack = work_pack.resolve_dispute(pack.pack_id, grant_id, "claimant_wins", "resolved")
        assert pack.state == "resolved"

    def test_serialization_roundtrip(self, work_pack, grant_id):
        pack = work_pack.create_requirement("int", "buyer", grant_id, "req", 100)
        data = pack.to_dict()
        new_pack = ProcurementRecord.from_dict(data)
        assert new_pack.pack_id == pack.pack_id
        assert new_pack.state == pack.state

    def test_work_pack_not_found(self, work_pack):
        with pytest.raises(WorkPackNotFoundError):
            work_pack.get_record("nonexistent")

    def test_cancel_after_requirement(self, work_pack, grant_id):
        pack = work_pack.create_requirement("int", "buyer", grant_id, "req", 100)
        pack = work_pack.cancel(pack.pack_id, grant_id, "no longer needed")
        assert pack.state == "cancelled"


# ---------------------------------------------------------------------------
# Additional edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:

    def test_complete_without_delivery(self, work_pack, grant_id, escrow):
        escrow.create_account("buyer", 200)
        escrow.create_account("seller", 0)
        pack = work_pack.create_requirement("int", "buyer", grant_id, "req", 100)
        with pytest.raises(InvalidStateError):
            work_pack.complete(pack.pack_id, grant_id)

    def test_release_payment_without_escrow(self, work_pack, grant_id):
        pack = work_pack.create_requirement("int", "buyer", grant_id, "req", 100)
        # Cannot release without escrow
        with pytest.raises(InvalidStateError):
            work_pack.release_payment(pack.pack_id, grant_id)

    def test_verify_delivery_without_proof(self, work_pack, grant_id, market, escrow):
        escrow.create_account("buyer", 200)
        escrow.create_account("seller", 0)
        pack = work_pack.create_requirement("int", "buyer", grant_id, "req", 100)
        listing_id = create_active_listing(market, "seller", 80)
        work_pack.discover_offers(pack.pack_id, grant_id)
        pack = work_pack.accept_offer(pack.pack_id, grant_id, listing_id)
        pack = work_pack.fund_escrow(pack.pack_id, grant_id)
        pack = work_pack.start_work(pack.pack_id, grant_id)
        # No deliver yet => proof_id None
        with pytest.raises(ProcurementWorkPackError):
            work_pack.verify_delivery(pack.pack_id, grant_id)
