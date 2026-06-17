"""
Tests for the MarketDashboard module.

Exercises:
- Read-only queries (listings, contracts, disputes, reputation)
- Snapshot generation
- Authority-gated operations (require policy/capability/proof)
- Edge cases: empty stores, missing items, invalid inputs
"""

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Generator

import pytest

from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market_dashboard import (
    DashboardFilter,
    DashboardSnapshot,
    MarketDashboard,
    PolicyRequiredError,
    CapabilityRequiredError,
    ProofRequiredError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> Generator[str, None, None]:
    """Create a temporary database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def market(db_path: str) -> AgentMarket:
    return AgentMarket(db_path)


@pytest.fixture
def contract_store(db_path: str) -> ContractStore:
    return ContractStore(db_path)


@pytest.fixture
def dispute_resolver(db_path: str) -> DisputeResolver:
    return DisputeResolver(db_path)


@pytest.fixture
def reputation_ledger(db_path: str) -> ReputationLedger:
    return ReputationLedger(db_path)


@pytest.fixture
def dashboard(
    market: AgentMarket,
    contract_store: ContractStore,
    dispute_resolver: DisputeResolver,
    reputation_ledger: ReputationLedger,
) -> MarketDashboard:
    return MarketDashboard(market, contract_store, dispute_resolver, reputation_ledger)


@pytest.fixture
def populated_market(market: AgentMarket) -> AgentMarket:
    """Create a market with some listings and bids."""
    listing1 = market.create_listing(
        seller_id="agent_a",
        affordance_name="data_analysis",
        description="Analyze CSV data",
        price=100.0,
        currency="FCT",
        required_capabilities=["data_read", "compute"],
        verifier="verifier_1",
    )
    listing2 = market.create_listing(
        seller_id="agent_b",
        affordance_name="text_summarization",
        description="Summarize text documents",
        price=50.0,
        currency="FCT",
        required_capabilities=["text_read", "nlp"],
        verifier="verifier_2",
    )
    # Place a bid on listing1
    market.place_bid(
        listing_id=listing1.listing_id,
        buyer_id="agent_c",
        price=100.0,
    )
    return market


@pytest.fixture
def populated_contract_store(contract_store: ContractStore) -> ContractStore:
    """Create a contract store with some contracts."""
    contract_store.create_draft(
        requester_id="agent_a",
        provider_id="agent_b",
        task="Analyze sales data",
        price=200.0,
        currency="FCT",
        verifier="verifier_1",
    )
    contract_store.create_draft(
        requester_id="agent_c",
        provider_id="agent_d",
        task="Generate report",
        price=150.0,
        currency="FCT",
        verifier="verifier_2",
    )
    return contract_store


@pytest.fixture
def populated_dispute_resolver(dispute_resolver: DisputeResolver) -> DisputeResolver:
    """Create a dispute resolver with some cases."""
    dispute_resolver.open_case(
        ref="contract_1",
        claimant="agent_a",
        respondent="agent_b",
        claim="Work not completed on time",
        evidence=["email_1", "log_1"],
    )
    return dispute_resolver


@pytest.fixture
def populated_reputation_ledger(reputation_ledger: ReputationLedger) -> ReputationLedger:
    """Create a reputation ledger with some records."""
    reputation_ledger.record("agent_a", "contract_completed", 2.0, evidence="contract_1")
    reputation_ledger.record("agent_b", "contract_failed", -1.0, evidence="contract_2")
    reputation_ledger.record("agent_a", "dispute_won", 1.0, evidence="dispute_1")
    return reputation_ledger


@pytest.fixture
def populated_dashboard(
    populated_market: AgentMarket,
    populated_contract_store: ContractStore,
    populated_dispute_resolver: DisputeResolver,
    populated_reputation_ledger: ReputationLedger,
) -> MarketDashboard:
    return MarketDashboard(
        populated_market,
        populated_contract_store,
        populated_dispute_resolver,
        populated_reputation_ledger,
    )


# ---------------------------------------------------------------------------
# Helper: create a dummy policy/capability/proof
# ---------------------------------------------------------------------------


class _DummyPolicy:
    """A dummy policy object for testing authority-gated operations."""
    pass


class _DummyCapability:
    """A dummy capability object for testing authority-gated operations."""
    pass


class _DummyProof:
    """A dummy proof object for testing authority-gated operations."""
    pass


# ---------------------------------------------------------------------------
# Tests: Listings
# ---------------------------------------------------------------------------


class TestListings:
    def test_get_listings_empty(self, dashboard: MarketDashboard) -> None:
        listings = dashboard.get_listings()
        assert listings == []

    def test_get_listings_populated(self, populated_dashboard: MarketDashboard) -> None:
        listings = populated_dashboard.get_listings()
        assert len(listings) == 2
        assert listings[0]["affordance_name"] == "data_analysis"
        assert listings[1]["affordance_name"] == "text_summarization"

    def test_get_listings_filter_by_status(self, populated_dashboard: MarketDashboard) -> None:
        listings = populated_dashboard.get_listings(DashboardFilter(status="active"))
        assert len(listings) == 2

        listings = populated_dashboard.get_listings(DashboardFilter(status="completed"))
        assert len(listings) == 0

    def test_get_listings_filter_by_agent(self, populated_dashboard: MarketDashboard) -> None:
        listings = populated_dashboard.get_listings(DashboardFilter(agent_id="agent_a"))
        assert len(listings) == 1
        assert listings[0]["seller_id"] == "agent_a"

        listings = populated_dashboard.get_listings(DashboardFilter(agent_id="nonexistent"))
        assert len(listings) == 0

    def test_get_listings_filter_by_price(self, populated_dashboard: MarketDashboard) -> None:
        listings = populated_dashboard.get_listings(DashboardFilter(min_price=75.0))
        assert len(listings) == 1
        assert listings[0]["price"] == 100.0

        listings = populated_dashboard.get_listings(DashboardFilter(max_price=75.0))
        assert len(listings) == 1
        assert listings[0]["price"] == 50.0

    def test_get_listings_filter_by_ref(self, populated_dashboard: MarketDashboard) -> None:
        all_listings = populated_dashboard.get_listings()
        ref = all_listings[0]["listing_id"]
        listings = populated_dashboard.get_listings(DashboardFilter(ref=ref))
        assert len(listings) == 1
        assert listings[0]["listing_id"] == ref

        listings = populated_dashboard.get_listings(DashboardFilter(ref="nonexistent"))
        assert len(listings) == 0

    def test_get_listing_by_id(self, populated_dashboard: MarketDashboard) -> None:
        all_listings = populated_dashboard.get_listings()
        listing_id = all_listings[0]["listing_id"]
        listing = populated_dashboard.get_listing(listing_id)
        assert listing is not None
        assert listing["listing_id"] == listing_id

    def test_get_listing_nonexistent(self, dashboard: MarketDashboard) -> None:
        listing = dashboard.get_listing("nonexistent")
        assert listing is None


# ---------------------------------------------------------------------------
# Tests: Bids
# ---------------------------------------------------------------------------


class TestBids:
    def test_get_bids_empty(self, dashboard: MarketDashboard) -> None:
        bids = dashboard.get_bids()
        assert bids == []

    def test_get_bids_populated(self, populated_dashboard: MarketDashboard) -> None:
        # Note: AgentMarket does not have a list_bids method, so this
        # returns empty for now. We test that it doesn't crash.
        bids = populated_dashboard.get_bids()
        assert bids == []


# ---------------------------------------------------------------------------
# Tests: Contracts
# ---------------------------------------------------------------------------


class TestContracts:
    def test_get_contracts_empty(self, dashboard: MarketDashboard) -> None:
        contracts = dashboard.get_contracts()
        assert contracts == []

    def test_get_contracts_populated(self, populated_dashboard: MarketDashboard) -> None:
        contracts = populated_dashboard.get_contracts()
        assert len(contracts) == 2

    def test_get_contracts_filter_by_state(self, populated_dashboard: MarketDashboard) -> None:
        contracts = populated_dashboard.get_contracts(DashboardFilter(status="draft"))
        assert len(contracts) == 2

        contracts = populated_dashboard.get_contracts(DashboardFilter(status="settled"))
        assert len(contracts) == 0

    def test_get_contracts_filter_by_agent(self, populated_dashboard: MarketDashboard) -> None:
        contracts = populated_dashboard.get_contracts(DashboardFilter(agent_id="agent_a"))
        assert len(contracts) == 1
        assert contracts[0]["requester_id"] == "agent_a"

        contracts = populated_dashboard.get_contracts(DashboardFilter(agent_id="nonexistent"))
        assert len(contracts) == 0

    def test_get_contracts_filter_by_price(self, populated_dashboard: MarketDashboard) -> None:
        contracts = populated_dashboard.get_contracts(DashboardFilter(min_price=175.0))
        assert len(contracts) == 1
        assert contracts[0]["price"] == 200.0

        contracts = populated_dashboard.get_contracts(DashboardFilter(max_price=175.0))
        assert len(contracts) == 1
        assert contracts[0]["price"] == 150.0

    def test_get_contract_by_id(self, populated_dashboard: MarketDashboard) -> None:
        contracts = populated_dashboard.get_contracts()
        contract_id = contracts[0]["contract_id"]
        contract = populated_dashboard.get_contract(contract_id)
        assert contract is not None
        assert contract["contract_id"] == contract_id

    def test_get_contract_nonexistent(self, dashboard: MarketDashboard) -> None:
        contract = dashboard.get_contract("nonexistent")
        assert contract is None


# ---------------------------------------------------------------------------
# Tests: Disputes
# ---------------------------------------------------------------------------


class TestDisputes:
    def test_get_disputes_empty(self, dashboard: MarketDashboard) -> None:
        disputes = dashboard.get_disputes()
        assert disputes == []

    def test_get_disputes_populated(self, populated_dashboard: MarketDashboard) -> None:
        # DisputeResolver does not have a list method, so we can only
        # get by ref. We test that it doesn't crash.
        disputes = populated_dashboard.get_disputes()
        assert disputes == []

    def test_get_dispute_by_ref(self, populated_dashboard: MarketDashboard) -> None:
        disputes = populated_dashboard.get_disputes(DashboardFilter(ref="contract_1"))
        assert len(disputes) == 1
        assert disputes[0]["ref"] == "contract_1"

    def test_get_dispute_by_id(self, populated_dashboard: MarketDashboard) -> None:
        # First get the case by ref to find its ID
        disputes = populated_dashboard.get_disputes(DashboardFilter(ref="contract_1"))
        assert len(disputes) == 1
        case_id = disputes[0]["case_id"]
        case = populated_dashboard.get_dispute(case_id)
        assert case is not None
        assert case["case_id"] == case_id

    def test_get_dispute_nonexistent(self, dashboard: MarketDashboard) -> None:
        case = dashboard.get_dispute("nonexistent")
        assert case is None

    def test_get_dispute_resolution(self, populated_dashboard: MarketDashboard) -> None:
        # No resolution yet
        disputes = populated_dashboard.get_disputes(DashboardFilter(ref="contract_1"))
        assert len(disputes) == 1
        case_id = disputes[0]["case_id"]
        resolution = populated_dashboard.get_dispute_resolution(case_id)
        assert resolution is None

    def test_get_dispute_resolution_nonexistent(self, dashboard: MarketDashboard) -> None:
        resolution = dashboard.get_dispute_resolution("nonexistent")
        assert resolution is None


# ---------------------------------------------------------------------------
# Tests: Reputation
# ---------------------------------------------------------------------------


class TestReputation:
    def test_get_reputation_score_empty(self, dashboard: MarketDashboard) -> None:
        score = dashboard.get_reputation_score("agent_a")
        assert score == 0.0

    def test_get_reputation_score_populated(self, populated_dashboard: MarketDashboard) -> None:
        score = populated_dashboard.get_reputation_score("agent_a")
        assert score == 3.0  # 2.0 + 1.0

        score = populated_dashboard.get_reputation_score("agent_b")
        assert score == -1.0

    def test_get_reputation_summary(self, populated_dashboard: MarketDashboard) -> None:
        summary = populated_dashboard.get_reputation_summary("agent_a")
        assert summary["score"] == 3.0
        assert summary["successes"] == 2
        assert summary["failures"] == 0
        assert summary["total_events"] == 2

    def test_get_reputation_scores(self, populated_dashboard: MarketDashboard) -> None:
        scores = populated_dashboard.get_reputation_scores(["agent_a", "agent_b"])
        assert scores["agent_a"] == 3.0
        assert scores["agent_b"] == -1.0

    def test_get_reputation_scores_empty_list(self, dashboard: MarketDashboard) -> None:
        scores = dashboard.get_reputation_scores([])
        assert scores == {}

    def test_get_reputation_scores_nonexistent(self, dashboard: MarketDashboard) -> None:
        scores = dashboard.get_reputation_scores(["nonexistent"])
        assert scores["nonexistent"] == 0.0


# ---------------------------------------------------------------------------
# Tests: Snapshot
# ---------------------------------------------------------------------------


class TestSnapshot:
    def test_snapshot_empty(self, dashboard: MarketDashboard) -> None:
        snapshot = dashboard.snapshot()
        assert isinstance(snapshot, DashboardSnapshot)
        assert snapshot.timestamp is not None
        assert snapshot.dashboard_version == "1.0.0"
        assert snapshot.listings == []
        assert snapshot.bids == []
        assert snapshot.contracts == []
        assert snapshot.disputes == []
        assert snapshot.reputation_scores == {}
        assert snapshot.summary["total_listings"] == 0
        assert snapshot.summary["total_bids"] == 0
        assert snapshot.summary["total_contracts"] == 0
        assert snapshot.summary["total_disputes"] == 0

    def test_snapshot_populated(self, populated_dashboard: MarketDashboard) -> None:
        snapshot = populated_dashboard.snapshot()
        assert len(snapshot.listings) == 2
        assert len(snapshot.contracts) == 2
        assert len(snapshot.disputes) == 0  # No list method
        assert "agent_a" in snapshot.reputation_scores
        assert "agent_b" in snapshot.reputation_scores
        assert snapshot.summary["total_listings"] == 2
        assert snapshot.summary["total_contracts"] == 2
        assert snapshot.summary["agents_tracked"] == 4  # agent_a, agent_b, agent_c, agent_d

    def test_snapshot_with_filter(self, populated_dashboard: MarketDashboard) -> None:
        snapshot = populated_dashboard.snapshot(DashboardFilter(agent_id="agent_a"))
        assert len(snapshot.listings) == 1
        assert snapshot.listings[0]["seller_id"] == "agent_a"

    def test_snapshot_to_dict(self, dashboard: MarketDashboard) -> None:
        snapshot = dashboard.snapshot()
        d = snapshot.to_dict()
        assert d["dashboard_version"] == "1.0.0"
        assert d["listings"] == []
        assert d["summary"]["total_listings"] == 0

    def test_snapshot_to_json(self, dashboard: MarketDashboard) -> None:
        snapshot = dashboard.snapshot()
        json_str = snapshot.to_json()
        d = json.loads(json_str)
        assert d["dashboard_version"] == "1.0.0"
        assert d["summary"]["total_listings"] == 0


# ---------------------------------------------------------------------------
# Tests: Authority-gated operations
# ---------------------------------------------------------------------------


class TestAuthorityGatedOperations:
    def test_place_bid_requires_policy(self, populated_dashboard: MarketDashboard) -> None:
        listings = populated_dashboard.get_listings()
        listing_id = listings[0]["listing_id"]
        with pytest.raises(PolicyRequiredError, match="Policy input is required"):
            populated_dashboard.place_bid(
                listing_id=listing_id,
                buyer_id="agent_x",
                price=100.0,
            )

    def test_place_bid_requires_capability(self, populated_dashboard: MarketDashboard) -> None:
        listings = populated_dashboard.get_listings()
        listing_id = listings[0]["listing_id"]
        with pytest.raises(CapabilityRequiredError, match="Capability input is required"):
            populated_dashboard.place_bid(
                listing_id=listing_id,
                buyer_id="agent_x",
                price=100.0,
                policy=_DummyPolicy(),
            )

    def test_place_bid_success(self, populated_dashboard: MarketDashboard) -> None:
        listings = populated_dashboard.get_listings()
        listing_id = listings[0]["listing_id"]
        bid = populated_dashboard.place_bid(
            listing_id=listing_id,
            buyer_id="agent_x",
            price=100.0,
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        assert bid["listing_id"] == listing_id
        assert bid["buyer_id"] == "agent_x"
        assert bid["price"] == 100.0
        assert bid["status"] == "placed"

    def test_accept_bid_requires_policy(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(PolicyRequiredError, match="Policy input is required"):
            populated_dashboard.accept_bid(bid_id="some_bid")

    def test_accept_bid_requires_capability(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(CapabilityRequiredError, match="Capability input is required"):
            populated_dashboard.accept_bid(
                bid_id="some_bid",
                policy=_DummyPolicy(),
            )

    def test_accept_bid_success(self, populated_dashboard: MarketDashboard) -> None:
        # First place a bid
        listings = populated_dashboard.get_listings()
        listing_id = listings[0]["listing_id"]
        bid = populated_dashboard.place_bid(
            listing_id=listing_id,
            buyer_id="agent_x",
            price=100.0,
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        # Now accept it
        accepted = populated_dashboard.accept_bid(
            bid_id=bid["bid_id"],
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        assert accepted["status"] == "accepted"

    def test_reject_bid_requires_policy(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(PolicyRequiredError, match="Policy input is required"):
            populated_dashboard.reject_bid(bid_id="some_bid")

    def test_reject_bid_requires_capability(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(CapabilityRequiredError, match="Capability input is required"):
            populated_dashboard.reject_bid(
                bid_id="some_bid",
                policy=_DummyPolicy(),
            )

    def test_reject_bid_success(self, populated_dashboard: MarketDashboard) -> None:
        # First place a bid
        listings = populated_dashboard.get_listings()
        listing_id = listings[0]["listing_id"]
        bid = populated_dashboard.place_bid(
            listing_id=listing_id,
            buyer_id="agent_x",
            price=100.0,
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        # Now reject it
        rejected = populated_dashboard.reject_bid(
            bid_id=bid["bid_id"],
            reason="Not interested",
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        assert rejected["status"] == "rejected"

    def test_complete_bid_requires_policy(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(PolicyRequiredError, match="Policy input is required"):
            populated_dashboard.complete_bid(bid_id="some_bid")

    def test_complete_bid_requires_capability(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(CapabilityRequiredError, match="Capability input is required"):
            populated_dashboard.complete_bid(
                bid_id="some_bid",
                policy=_DummyPolicy(),
            )

    def test_complete_bid_requires_proof(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(ProofRequiredError, match="Proof input is required"):
            populated_dashboard.complete_bid(
                bid_id="some_bid",
                policy=_DummyPolicy(),
                capability=_DummyCapability(),
            )

    def test_complete_bid_success(self, populated_dashboard: MarketDashboard) -> None:
        # First place and accept a bid
        listings = populated_dashboard.get_listings()
        listing_id = listings[0]["listing_id"]
        bid = populated_dashboard.place_bid(
            listing_id=listing_id,
            buyer_id="agent_x",
            price=100.0,
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        populated_dashboard.accept_bid(
            bid_id=bid["bid_id"],
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        # Now complete it
        completed = populated_dashboard.complete_bid(
            bid_id=bid["bid_id"],
            proof=_DummyProof(),
            passed=True,
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        assert completed["status"] == "completed"

    def test_open_dispute_requires_policy(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(PolicyRequiredError, match="Policy input is required"):
            populated_dashboard.open_dispute(
                ref="contract_1",
                claimant="agent_a",
                respondent="agent_b",
                claim="Test claim",
            )

    def test_open_dispute_requires_capability(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(CapabilityRequiredError, match="Capability input is required"):
            populated_dashboard.open_dispute(
                ref="contract_1",
                claimant="agent_a",
                respondent="agent_b",
                claim="Test claim",
                policy=_DummyPolicy(),
            )

    def test_open_dispute_success(self, populated_dashboard: MarketDashboard) -> None:
        case = populated_dashboard.open_dispute(
            ref="contract_2",
            claimant="agent_c",
            respondent="agent_d",
            claim="Work quality issues",
            evidence=["log_2"],
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        assert case["ref"] == "contract_2"
        assert case["claimant"] == "agent_c"
        assert case["respondent"] == "agent_d"
        assert case["resolved"] is False

    def test_resolve_dispute_requires_policy(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(PolicyRequiredError, match="Policy input is required"):
            populated_dashboard.resolve_dispute(
                case_id="some_case",
                outcome="claimant_wins",
                reason="Evidence supports claimant",
            )

    def test_resolve_dispute_requires_capability(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(CapabilityRequiredError, match="Capability input is required"):
            populated_dashboard.resolve_dispute(
                case_id="some_case",
                outcome="claimant_wins",
                reason="Evidence supports claimant",
                policy=_DummyPolicy(),
            )

    def test_resolve_dispute_requires_proof(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(ProofRequiredError, match="Proof input is required"):
            populated_dashboard.resolve_dispute(
                case_id="some_case",
                outcome="claimant_wins",
                reason="Evidence supports claimant",
                policy=_DummyPolicy(),
                capability=_DummyCapability(),
            )

    def test_resolve_dispute_success(self, populated_dashboard: MarketDashboard) -> None:
        # First open a dispute
        case = populated_dashboard.open_dispute(
            ref="contract_3",
            claimant="agent_e",
            respondent="agent_f",
            claim="Non-delivery",
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
        )
        # Now resolve it
        resolution = populated_dashboard.resolve_dispute(
            case_id=case["case_id"],
            outcome="claimant_wins",
            reason="Provider failed to deliver",
            release_to="agent_e",
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
            proof=_DummyProof(),
        )
        assert resolution["case_id"] == case["case_id"]
        assert resolution["outcome"] == "claimant_wins"
        assert resolution["release_to"] == "agent_e"

    def test_record_reputation_event_requires_policy(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(PolicyRequiredError, match="Policy input is required"):
            populated_dashboard.record_reputation_event(
                agent_id="agent_a",
                event_type="test",
                score_delta=1.0,
            )

    def test_record_reputation_event_requires_capability(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(CapabilityRequiredError, match="Capability input is required"):
            populated_dashboard.record_reputation_event(
                agent_id="agent_a",
                event_type="test",
                score_delta=1.0,
                policy=_DummyPolicy(),
            )

    def test_record_reputation_event_requires_proof(self, populated_dashboard: MarketDashboard) -> None:
        with pytest.raises(ProofRequiredError, match="Proof input is required"):
            populated_dashboard.record_reputation_event(
                agent_id="agent_a",
                event_type="test",
                score_delta=1.0,
                policy=_DummyPolicy(),
                capability=_DummyCapability(),
            )

    def test_record_reputation_event_success(self, populated_dashboard: MarketDashboard) -> None:
        record = populated_dashboard.record_reputation_event(
            agent_id="agent_z",
            event_type="test_event",
            score_delta=5.0,
            evidence="test evidence",
            subject_ref="test_ref",
            policy=_DummyPolicy(),
            capability=_DummyCapability(),
            proof=_DummyProof(),
        )
        assert record["agent_id"] == "agent_z"
        assert record["event_type"] == "test_event"
        assert record["score_delta"] == 5.0
        assert record["evidence"] == "test evidence"
        assert record["subject_ref"] == "test_ref"

        # Verify the score was updated
        score = populated_dashboard.get_reputation_score("agent_z")
        assert score == 5.0


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_dashboard_operations(self, dashboard: MarketDashboard) -> None:
        """All read operations should work on an empty dashboard."""
        assert dashboard.get_listings() == []
        assert dashboard.get_bids() == []
        assert dashboard.get_contracts() == []
        assert dashboard.get_disputes() == []
        assert dashboard.get_reputation_score("anyone") == 0.0
        snapshot = dashboard.snapshot()
        assert snapshot.summary["total_listings"] == 0

    def test_nonexistent_items(self, dashboard: MarketDashboard) -> None:
        """Getting nonexistent items should return None."""
        assert dashboard.get_listing("nonexistent") is None
        assert dashboard.get_contract("nonexistent") is None
        assert dashboard.get_dispute("nonexistent") is None
        assert dashboard.get_dispute_resolution("nonexistent") is None

    def test_invalid_filter_values(self, populated_dashboard: MarketDashboard) -> None:
        """Filters with invalid values should return empty results."""
        listings = populated_dashboard.get_listings(DashboardFilter(status="invalid_status"))
        assert listings == []

        contracts = populated_dashboard.get_contracts(DashboardFilter(status="invalid_status"))
        assert contracts == []

    def test_snapshot_serialization_roundtrip(self, dashboard: MarketDashboard) -> None:
        """Snapshot should serialize and deserialize cleanly."""
        snapshot = dashboard.snapshot()
        d = snapshot.to_dict()
        assert d["dashboard_version"] == "1.0.0"
        assert d["timestamp"] is not None
        assert d["summary"]["total_listings"] == 0

        json_str = snapshot.to_json()
        d2 = json.loads(json_str)
        assert d2["dashboard_version"] == "1.0.0"
        assert d2["summary"]["total_listings"] == 0

    def test_authority_gated_operations_fail_closed(self, dashboard: MarketDashboard) -> None:
        """Authority-gated operations should fail closed when policy/capability/proof is missing."""
        with pytest.raises(PolicyRequiredError):
            dashboard.place_bid(listing_id="x", buyer_id="y", price=1.0)
        with pytest.raises(PolicyRequiredError):
            dashboard.accept_bid(bid_id="x")
        with pytest.raises(PolicyRequiredError):
            dashboard.reject_bid(bid_id="x")
        with pytest.raises(PolicyRequiredError):
            dashboard.complete_bid(bid_id="x")
        with pytest.raises(PolicyRequiredError):
            dashboard.open_dispute(ref="x", claimant="a", respondent="b", claim="c")
        with pytest.raises(PolicyRequiredError):
            dashboard.resolve_dispute(case_id="x", outcome="claimant_wins", reason="r")
        with pytest.raises(PolicyRequiredError):
            dashboard.record_reputation_event(agent_id="a", event_type="t", score_delta=1.0)
