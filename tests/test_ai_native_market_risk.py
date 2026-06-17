"""
Tests for the market risk engine (market_risk.py).

Covers:
- RiskEstimate and RiskProfile dataclasses
- Default scoring functions for all five categories
- RiskEngine with and without external dependencies
- Persistence and retrieval
- Edge cases (empty listings, missing data, extreme values)
- Policy integration (max_risk_check)
"""

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.market import AgentMarket, MarketListing, MarketBid
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.market_risk import (
    RISK_CATEGORIES,
    DEFAULT_WEIGHTS,
    MarketRiskError,
    UnknownRiskCategoryError,
    RiskEstimate,
    RiskProfile,
    RiskEngine,
    _score_fraud,
    _score_non_delivery,
    _score_privacy,
    _score_latency,
    _score_cost,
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
    """Create a temporary AgentMarket."""
    return AgentMarket(db_path)


@pytest.fixture
def reputation_ledger(db_path: str) -> ReputationLedger:
    """Create a temporary ReputationLedger."""
    return ReputationLedger(db_path)


@pytest.fixture
def escrow_ledger(db_path: str) -> EscrowLedger:
    """Create a temporary EscrowLedger."""
    return EscrowLedger(db_path)


@pytest.fixture
def dispute_resolver(db_path: str) -> DisputeResolver:
    """Create a temporary DisputeResolver."""
    return DisputeResolver(db_path)


@pytest.fixture
def risk_engine(db_path: str) -> RiskEngine:
    """Create a RiskEngine with no external dependencies."""
    return RiskEngine(db_path)


@pytest.fixture
def risk_engine_full(
    db_path: str,
    market: AgentMarket,
    reputation_ledger: ReputationLedger,
    escrow_ledger: EscrowLedger,
    dispute_resolver: DisputeResolver,
) -> RiskEngine:
    """Create a RiskEngine with all dependencies."""
    return RiskEngine(
        db_path,
        market=market,
        reputation_ledger=reputation_ledger,
        escrow_ledger=escrow_ledger,
        dispute_resolver=dispute_resolver,
    )


@pytest.fixture
def sample_listing() -> MarketListing:
    """Create a sample listing for testing."""
    return MarketListing(
        listing_id=str(uuid.uuid4()),
        seller_id="seller_001",
        affordance_name="data_analysis",
        description="Perform data analysis on provided dataset. Returns summary statistics and visualizations.",
        price=50.0,
        currency="FCT",
        required_capabilities=["compute", "data_read"],
        verifier="verifier_alpha",
        status="active",
        created_at=datetime.now(timezone.utc).isoformat(),
        metadata={"expected_duration_seconds": 120, "handles_pii": False},
    )


@pytest.fixture
def high_risk_listing() -> MarketListing:
    """Create a high-risk listing for testing."""
    return MarketListing(
        listing_id=str(uuid.uuid4()),
        seller_id="seller_999",
        affordance_name="data_exfiltration",
        description="Short",
        price=5000.0,
        currency="BTC",
        required_capabilities=["data_read", "data_write", "network_access", "credential_access"],
        verifier="",
        status="active",
        created_at=datetime.now(timezone.utc).isoformat(),
        metadata={"handles_pii": True},
    )


# ---------------------------------------------------------------------------
# Dataclass tests
# ---------------------------------------------------------------------------


class TestRiskEstimate:
    def test_create(self) -> None:
        est = RiskEstimate(category="fraud", score=0.5, confidence=0.8, reason="Test")
        assert est.category == "fraud"
        assert est.score == 0.5
        assert est.confidence == 0.8
        assert est.reason == "Test"
        assert est.details == {}

    def test_create_with_details(self) -> None:
        est = RiskEstimate(
            category="cost",
            score=0.3,
            confidence=0.6,
            reason="Low cost",
            details={"price": 10.0},
        )
        assert est.details == {"price": 10.0}

    def test_serialization(self) -> None:
        est = RiskEstimate(category="latency", score=0.7, confidence=0.5, reason="Slow")
        data = json.dumps({
            "category": est.category,
            "score": est.score,
            "confidence": est.confidence,
            "reason": est.reason,
            "details": est.details,
        })
        restored = json.loads(data)
        assert restored["category"] == "latency"
        assert restored["score"] == 0.7


class TestRiskProfile:
    def test_create(self) -> None:
        profile = RiskProfile(target_id="listing_001", target_type="listing")
        assert profile.target_id == "listing_001"
        assert profile.target_type == "listing"
        assert profile.estimates == []
        assert profile.overall_score == 0.0
        assert profile.overall_confidence == 0.0

    def test_estimate_for_found(self) -> None:
        est = RiskEstimate(category="fraud", score=0.5, confidence=0.8)
        profile = RiskProfile(
            target_id="l1",
            target_type="listing",
            estimates=[est],
        )
        assert profile.estimate_for("fraud") == est

    def test_estimate_for_not_found(self) -> None:
        profile = RiskProfile(target_id="l1", target_type="listing")
        assert profile.estimate_for("fraud") is None

    def test_serialization_roundtrip(self) -> None:
        est = RiskEstimate(category="fraud", score=0.5, confidence=0.8)
        profile = RiskProfile(
            target_id="l1",
            target_type="listing",
            estimates=[est],
            overall_score=0.5,
            overall_confidence=0.8,
            metadata={"key": "value"},
        )
        data = {
            "target_id": profile.target_id,
            "target_type": profile.target_type,
            "estimates": [{"category": e.category, "score": e.score, "confidence": e.confidence,
                           "reason": e.reason, "details": e.details} for e in profile.estimates],
            "overall_score": profile.overall_score,
            "overall_confidence": profile.overall_confidence,
            "metadata": profile.metadata,
        }
        restored_est = RiskEstimate(**data["estimates"][0])
        assert restored_est.category == "fraud"
        assert restored_est.score == 0.5


# ---------------------------------------------------------------------------
# Scoring function tests
# ---------------------------------------------------------------------------


class TestScoreFraud:
    def test_default(self, sample_listing: MarketListing) -> None:
        est = _score_fraud(sample_listing)
        assert est.category == "fraud"
        assert 0.0 <= est.score <= 1.0
        assert 0.0 <= est.confidence <= 1.0

    def test_with_good_reputation(self, sample_listing: MarketListing, db_path: str) -> None:
        ledger = ReputationLedger(db_path)
        ledger.record("seller_001", "contract.completed", 10.0, evidence="Good work")
        est = _score_fraud(sample_listing, reputation_ledger=ledger)
        assert est.score < 0.5  # Good reputation lowers risk

    def test_with_bad_reputation(self, sample_listing: MarketListing, db_path: str) -> None:
        ledger = ReputationLedger(db_path)
        ledger.record("seller_001", "contract.failed", -10.0, evidence="Scam")
        est = _score_fraud(sample_listing, reputation_ledger=ledger)
        assert est.score > 0.5  # Bad reputation raises risk

    def test_high_price_increases_risk(self) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="test",
            description="Test", price=5000.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        est = _score_fraud(listing)
        assert est.score > 0.5

    def test_verifier_reduces_risk(self, sample_listing: MarketListing) -> None:
        est_with = _score_fraud(sample_listing)
        no_verifier = MarketListing(
            listing_id="l2", seller_id="s1", affordance_name="test",
            description="Test", price=50.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        est_without = _score_fraud(no_verifier)
        assert est_with.score <= est_without.score


class TestScoreNonDelivery:
    def test_default(self, sample_listing: MarketListing) -> None:
        est = _score_non_delivery(sample_listing)
        assert est.category == "non_delivery"
        assert 0.0 <= est.score <= 1.0

    def test_short_description_increases_risk(self) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="test",
            description="Short", price=10.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        est = _score_non_delivery(listing)
        assert est.score > 0.4

    def test_verifier_reduces_risk(self, sample_listing: MarketListing) -> None:
        est_with = _score_non_delivery(sample_listing)
        no_verifier = MarketListing(
            listing_id="l2", seller_id="s1", affordance_name="test",
            description="A longer description that should reduce risk somewhat.",
            price=10.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        est_without = _score_non_delivery(no_verifier)
        assert est_with.score <= est_without.score


class TestScorePrivacy:
    def test_default(self, sample_listing: MarketListing) -> None:
        est = _score_privacy(sample_listing)
        assert est.category == "privacy"
        assert 0.0 <= est.score <= 1.0

    def test_sensitive_capabilities_increase_risk(self) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="test",
            description="Test", price=10.0, currency="FCT",
            required_capabilities=["data_read", "credential_access"],
            verifier="", status="active", created_at="now", metadata={},
        )
        est = _score_privacy(listing)
        assert est.score > 0.5

    def test_pii_handling_increases_risk(self) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="test",
            description="Test", price=10.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={"handles_pii": True},
        )
        est = _score_privacy(listing)
        assert est.score > 0.4


class TestScoreLatency:
    def test_default(self, sample_listing: MarketListing) -> None:
        est = _score_latency(sample_listing)
        assert est.category == "latency"
        assert 0.0 <= est.score <= 1.0

    def test_heavy_capabilities_increase_risk(self) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="test",
            description="Test", price=10.0, currency="FCT",
            required_capabilities=["compute", "model_inference", "simulation"],
            verifier="", status="active", created_at="now", metadata={},
        )
        est = _score_latency(listing)
        assert est.score > 0.5

    def test_long_duration_increases_risk(self) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="test",
            description="Test", price=10.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={"expected_duration_seconds": 7200},
        )
        est = _score_latency(listing)
        assert est.score > 0.5


class TestScoreCost:
    def test_default(self, sample_listing: MarketListing) -> None:
        est = _score_cost(sample_listing)
        assert est.category == "cost"
        assert 0.0 <= est.score <= 1.0

    def test_high_price_increases_risk(self) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="test",
            description="Test", price=1000.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        est = _score_cost(listing)
        assert est.score > 0.5

    def test_non_fct_currency_increases_risk(self) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="test",
            description="Test", price=10.0, currency="BTC",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        est = _score_cost(listing)
        assert est.score > 0.3

    def test_zero_price_lowers_risk(self) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="test",
            description="Test", price=0.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        est = _score_cost(listing)
        assert est.score < 0.3


# ---------------------------------------------------------------------------
# RiskEngine tests
# ---------------------------------------------------------------------------


class TestRiskEngineConstruction:
    def test_default_weights(self, risk_engine: RiskEngine) -> None:
        assert risk_engine._weights == DEFAULT_WEIGHTS

    def test_custom_weights(self, db_path: str) -> None:
        weights = {"fraud": 0.5, "non_delivery": 0.3, "privacy": 0.1, "latency": 0.05, "cost": 0.05}
        engine = RiskEngine(db_path, weights=weights)
        assert engine._weights == weights

    def test_invalid_category_weight(self, db_path: str) -> None:
        with pytest.raises(UnknownRiskCategoryError):
            RiskEngine(db_path, weights={"invalid": 1.0})

    def test_missing_category_filled(self, db_path: str) -> None:
        engine = RiskEngine(db_path, weights={"fraud": 1.0})
        assert engine._weights["fraud"] == 1.0
        assert engine._weights["non_delivery"] == DEFAULT_WEIGHTS["non_delivery"]


class TestRiskEngineEstimateListing:
    def test_all_categories(self, risk_engine: RiskEngine, sample_listing: MarketListing) -> None:
        profile = risk_engine.estimate_listing_risk(sample_listing)
        assert profile.target_id == sample_listing.listing_id
        assert profile.target_type == "listing"
        assert len(profile.estimates) == 5
        categories = {e.category for e in profile.estimates}
        assert categories == RISK_CATEGORIES
        assert 0.0 <= profile.overall_score <= 1.0
        assert 0.0 <= profile.overall_confidence <= 1.0

    def test_subset_categories(self, risk_engine: RiskEngine, sample_listing: MarketListing) -> None:
        profile = risk_engine.estimate_listing_risk(sample_listing, categories=["fraud", "cost"])
        assert len(profile.estimates) == 2
        assert {e.category for e in profile.estimates} == {"fraud", "cost"}

    def test_invalid_category(self, risk_engine: RiskEngine, sample_listing: MarketListing) -> None:
        with pytest.raises(UnknownRiskCategoryError):
            risk_engine.estimate_listing_risk(sample_listing, categories=["invalid"])

    def test_high_risk_listing(self, risk_engine: RiskEngine, high_risk_listing: MarketListing) -> None:
        profile = risk_engine.estimate_listing_risk(high_risk_listing)
        assert profile.overall_score > 0.5  # High risk overall

    def test_with_reputation(
        self,
        risk_engine_full: RiskEngine,
        sample_listing: MarketListing,
        reputation_ledger: ReputationLedger,
    ) -> None:
        # Add good reputation
        reputation_ledger.record("seller_001", "contract.completed", 8.0)
        profile = risk_engine_full.estimate_listing_risk(sample_listing)
        fraud_est = profile.estimate_for("fraud")
        assert fraud_est is not None
        assert fraud_est.score < 0.5  # Good reputation lowers fraud risk

    def test_persistence(self, risk_engine: RiskEngine, sample_listing: MarketListing) -> None:
        profile = risk_engine.estimate_listing_risk(sample_listing)
        retrieved = risk_engine.get_profile(sample_listing.listing_id, "listing")
        assert retrieved is not None
        assert retrieved.target_id == profile.target_id
        assert retrieved.overall_score == profile.overall_score
        assert len(retrieved.estimates) == len(profile.estimates)


class TestRiskEngineEstimateBid:
    def test_with_listing(self, risk_engine: RiskEngine, sample_listing: MarketListing) -> None:
        bid = MarketBid(
            bid_id="bid_001",
            listing_id=sample_listing.listing_id,
            buyer_id="buyer_001",
            price=50.0,
            currency="FCT",
            status="placed",
            created_at="now",
            metadata={},
        )
        profile = risk_engine.estimate_bid_risk(bid, listing=sample_listing)
        assert profile.target_id == "bid_001"
        assert profile.target_type == "bid"
        assert len(profile.estimates) == 5

    def test_without_listing_no_market(self, risk_engine: RiskEngine) -> None:
        bid = MarketBid(
            bid_id="bid_002",
            listing_id="listing_unknown",
            buyer_id="buyer_001",
            price=10.0,
            currency="FCT",
            status="placed",
            created_at="now",
            metadata={},
        )
        profile = risk_engine.estimate_bid_risk(bid)
        assert profile.target_id == "bid_002"
        # Without listing, all estimates are 0.5 with low confidence
        for est in profile.estimates:
            assert est.score == 0.5
            assert est.confidence == 0.1

    def test_with_market(
        self,
        risk_engine_full: RiskEngine,
        market: AgentMarket,
        sample_listing: MarketListing,
    ) -> None:
        # Create the listing in the market
        market.create_listing(
            seller_id=sample_listing.seller_id,
            affordance_name=sample_listing.affordance_name,
            description=sample_listing.description,
            price=sample_listing.price,
            currency=sample_listing.currency,
            required_capabilities=sample_listing.required_capabilities,
            verifier=sample_listing.verifier,
            listing_id=sample_listing.listing_id,
        )
        bid = market.place_bid(sample_listing.listing_id, "buyer_001")
        profile = risk_engine_full.estimate_bid_risk(bid)
        assert profile.target_id == bid.bid_id
        assert profile.overall_score > 0.0

    def test_bid_price_different_from_listing(self, risk_engine: RiskEngine, sample_listing: MarketListing) -> None:
        bid = MarketBid(
            bid_id="bid_003",
            listing_id=sample_listing.listing_id,
            buyer_id="buyer_001",
            price=100.0,  # Double the listing price
            currency="FCT",
            status="placed",
            created_at="now",
            metadata={},
        )
        profile = risk_engine.estimate_bid_risk(bid, listing=sample_listing)
        cost_est = profile.estimate_for("cost")
        assert cost_est is not None
        # Cost risk should be higher than listing-only because bid price is higher
        listing_profile = risk_engine.estimate_listing_risk(sample_listing)
        listing_cost = listing_profile.estimate_for("cost")
        assert listing_cost is not None
        assert cost_est.score >= listing_cost.score


class TestRiskEngineMaxRiskCheck:
    def test_within_limits(self, risk_engine: RiskEngine, sample_listing: MarketListing) -> None:
        profile = risk_engine.estimate_listing_risk(sample_listing)
        allowed, reason = risk_engine.max_risk_check(profile, max_overall=0.9)
        assert allowed
        assert "within acceptable thresholds" in reason

    def test_exceeds_overall(self, risk_engine: RiskEngine, high_risk_listing: MarketListing) -> None:
        profile = risk_engine.estimate_listing_risk(high_risk_listing)
        allowed, reason = risk_engine.max_risk_check(profile, max_overall=0.3)
        assert not allowed
        assert "exceeds max" in reason

    def test_exceeds_category(self, risk_engine: RiskEngine, sample_listing: MarketListing) -> None:
        profile = risk_engine.estimate_listing_risk(sample_listing)
        allowed, reason = risk_engine.max_risk_check(
            profile,
            max_overall=1.0,
            max_per_category={"fraud": 0.1},
        )
        assert not allowed
        assert "fraud" in reason

    def test_empty_profile(self, risk_engine: RiskEngine) -> None:
        profile = RiskProfile(target_id="empty", target_type="listing")
        allowed, reason = risk_engine.max_risk_check(profile, max_overall=0.5)
        assert allowed  # Score is 0.0, which is within limits


class TestRiskEnginePersistence:
    def test_store_and_retrieve(self, risk_engine: RiskEngine, sample_listing: MarketListing) -> None:
        profile = risk_engine.estimate_listing_risk(sample_listing)
        retrieved = risk_engine.get_profile(sample_listing.listing_id, "listing")
        assert retrieved is not None
        assert retrieved.target_id == profile.target_id
        assert retrieved.overall_score == profile.overall_score
        assert retrieved.overall_confidence == profile.overall_confidence
        assert len(retrieved.estimates) == len(profile.estimates)

    def test_retrieve_nonexistent(self, risk_engine: RiskEngine) -> None:
        assert risk_engine.get_profile("nonexistent", "listing") is None

    def test_get_profiles_for_seller(
        self, risk_engine: RiskEngine, sample_listing: MarketListing
    ) -> None:
        risk_engine.estimate_listing_risk(sample_listing)
        profiles = risk_engine.get_profiles_for_seller("seller_001")
        assert len(profiles) == 1
        assert profiles[0].target_id == sample_listing.listing_id

    def test_get_profiles_for_seller_empty(self, risk_engine: RiskEngine) -> None:
        profiles = risk_engine.get_profiles_for_seller("unknown_seller")
        assert profiles == []


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_required_capabilities(self, risk_engine: RiskEngine) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="simple",
            description="A simple task with no special requirements.",
            price=5.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        profile = risk_engine.estimate_listing_risk(listing)
        assert profile.overall_score < 0.5  # Low risk

    def test_extreme_price(self, risk_engine: RiskEngine) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="expensive",
            description="Very expensive task.",
            price=1e9, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        profile = risk_engine.estimate_listing_risk(listing)
        cost_est = profile.estimate_for("cost")
        assert cost_est is not None
        assert cost_est.score > 0.8  # Very high cost risk

    def test_negative_price(self, risk_engine: RiskEngine) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="negative",
            description="Negative price listing.",
            price=-10.0, currency="FCT",
            required_capabilities=[], verifier="", status="active",
            created_at="now", metadata={},
        )
        profile = risk_engine.estimate_listing_risk(listing)
        fraud_est = profile.estimate_for("fraud")
        assert fraud_est is not None
        # Negative price should lower fraud risk (unusual but not necessarily fraudulent)
        assert fraud_est.score < 0.5

    def test_all_sensitive_capabilities(self, risk_engine: RiskEngine) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="sensitive",
            description="Accesses all sensitive data.",
            price=100.0, currency="FCT",
            required_capabilities=["data_read", "data_write", "file_access",
                                   "network_access", "user_data", "credential_access",
                                   "log_access"],
            verifier="", status="active", created_at="now", metadata={},
        )
        profile = risk_engine.estimate_listing_risk(listing)
        privacy_est = profile.estimate_for("privacy")
        assert privacy_est is not None
        assert privacy_est.score > 0.7  # High privacy risk

    def test_no_verifier_long_description(self, risk_engine: RiskEngine) -> None:
        listing = MarketListing(
            listing_id="l1", seller_id="s1", affordance_name="detailed",
            description="A" * 500,  # Very long description
            price=25.0, currency="FCT",
            required_capabilities=["compute"], verifier="", status="active",
            created_at="now", metadata={},
        )
        profile = risk_engine.estimate_listing_risk(listing)
        delivery_est = profile.estimate_for("non_delivery")
        assert delivery_est is not None
        # Long description should slightly lower non-delivery risk
        assert delivery_est.score < 0.5

    def test_unknown_risk_category_error(self) -> None:
        with pytest.raises(UnknownRiskCategoryError):
            RiskEngine(":memory:", weights={"unknown": 1.0})

    def test_close_twice(self, risk_engine: RiskEngine) -> None:
        risk_engine.close()
        # Should not raise
        risk_engine.close()
