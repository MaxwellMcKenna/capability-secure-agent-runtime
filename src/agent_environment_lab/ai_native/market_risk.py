"""
Market Risk Engine: estimate fraud, non-delivery, privacy, latency, and cost risk.

Provides dataclasses for risk estimates and a RiskEngine that computes
risk scores for market listings, bids, and contracts using configurable
scoring functions and policy inputs.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.market import AgentMarket, MarketListing, MarketBid
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RISK_CATEGORIES = frozenset({
    "fraud",
    "non_delivery",
    "privacy",
    "latency",
    "cost",
})

DEFAULT_WEIGHTS: dict[str, float] = {
    "fraud": 0.25,
    "non_delivery": 0.25,
    "privacy": 0.15,
    "latency": 0.15,
    "cost": 0.20,
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MarketRiskError(Exception):
    """Base exception for market risk engine errors."""
    pass


class UnknownRiskCategoryError(MarketRiskError):
    """Raised when an unknown risk category is used."""

    def __init__(self, category: str) -> None:
        self.category = category
        super().__init__(f"Unknown risk category: {category!r}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskEstimate:
    """A risk estimate for a single category."""
    category: str
    score: float  # 0.0 (low risk) to 1.0 (high risk)
    confidence: float  # 0.0 (low) to 1.0 (high)
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RiskProfile:
    """Aggregated risk profile for a listing, bid, or contract."""
    target_id: str
    target_type: str  # "listing", "bid", "contract"
    estimates: list[RiskEstimate] = field(default_factory=list)
    overall_score: float = 0.0
    overall_confidence: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def estimate_for(self, category: str) -> Optional[RiskEstimate]:
        """Return the estimate for a given category, or None."""
        for e in self.estimates:
            if e.category == category:
                return e
        return None


# ---------------------------------------------------------------------------
# Default scoring functions
# ---------------------------------------------------------------------------


def _score_fraud(
    listing: MarketListing,
    reputation_ledger: Optional[ReputationLedger] = None,
    dispute_resolver: Optional[DisputeResolver] = None,
) -> RiskEstimate:
    """Estimate fraud risk based on seller reputation and dispute history.

    Factors:
    - Seller reputation score (lower reputation -> higher risk)
    - Number of resolved disputes against seller
    - Whether listing has a verifier (reduces risk)
    """
    score = 0.5  # default moderate
    confidence = 0.3  # low confidence without data
    reasons: list[str] = []
    details: dict[str, Any] = {}

    if reputation_ledger is not None:
        rep = reputation_ledger.score(listing.seller_id)
        details["seller_reputation"] = rep
        # Reputation ranges: negative -> higher risk, positive -> lower risk
        if rep < -5:
            score = min(1.0, score + 0.3)
            reasons.append("Very low seller reputation")
        elif rep < -2:
            score = min(1.0, score + 0.15)
            reasons.append("Low seller reputation")
        elif rep > 5:
            score = max(0.0, score - 0.2)
            reasons.append("High seller reputation")
        elif rep > 2:
            score = max(0.0, score - 0.1)
            reasons.append("Good seller reputation")
        confidence = min(1.0, confidence + 0.2)

    if dispute_resolver is not None:
        # Count disputes where seller is respondent
        # (We can't easily query by respondent without extending DisputeResolver,
        #  so we use a simplified heuristic: if there are any disputes, risk increases)
        # For now, we rely on reputation ledger which captures dispute outcomes.
        pass

    if listing.verifier:
        score = max(0.0, score - 0.15)
        reasons.append("Listing has verifier")
        confidence = min(1.0, confidence + 0.1)

    if listing.price <= 0:
        score = max(0.0, score - 0.1)
        reasons.append("Zero or negative price (likely test/low-stakes)")
    elif listing.price > 1000:
        score = min(1.0, score + 0.1)
        reasons.append("High price listing")

    details["factors"] = reasons
    return RiskEstimate(
        category="fraud",
        score=round(score, 4),
        confidence=round(confidence, 4),
        reason="; ".join(reasons) if reasons else "Default moderate risk",
        details=details,
    )


def _score_non_delivery(
    listing: MarketListing,
    reputation_ledger: Optional[ReputationLedger] = None,
) -> RiskEstimate:
    """Estimate non-delivery risk.

    Factors:
    - Seller reputation (delivery history)
    - Listing has verifier (reduces risk)
    - Listing description length (very short descriptions may indicate low effort)
    """
    score = 0.4
    confidence = 0.3
    reasons: list[str] = []
    details: dict[str, Any] = {}

    if reputation_ledger is not None:
        rep = reputation_ledger.score(listing.seller_id)
        details["seller_reputation"] = rep
        if rep < -3:
            score = min(1.0, score + 0.25)
            reasons.append("Poor seller delivery history")
        elif rep > 3:
            score = max(0.0, score - 0.15)
            reasons.append("Good seller delivery history")
        confidence = min(1.0, confidence + 0.2)

    if listing.verifier:
        score = max(0.0, score - 0.2)
        reasons.append("Verifier ensures delivery proof")
        confidence = min(1.0, confidence + 0.1)

    if len(listing.description.strip()) < 20:
        score = min(1.0, score + 0.1)
        reasons.append("Very short description")
    elif len(listing.description.strip()) > 200:
        score = max(0.0, score - 0.05)
        reasons.append("Detailed description")

    details["factors"] = reasons
    return RiskEstimate(
        category="non_delivery",
        score=round(score, 4),
        confidence=round(confidence, 4),
        reason="; ".join(reasons) if reasons else "Default moderate risk",
        details=details,
    )


def _score_privacy(
    listing: MarketListing,
) -> RiskEstimate:
    """Estimate privacy risk.

    Factors:
    - Required capabilities that imply data access
    - Seller metadata indicating data handling
    - Verifier presence (reduces risk if verifier checks privacy)
    """
    score = 0.3
    confidence = 0.4
    reasons: list[str] = []
    details: dict[str, Any] = {}

    sensitive_caps = {"data_read", "data_write", "file_access", "network_access",
                      "user_data", "credential_access", "log_access"}
    caps = set(listing.required_capabilities)
    sensitive_overlap = caps & sensitive_caps
    if sensitive_overlap:
        score = min(1.0, score + 0.2 * len(sensitive_overlap))
        reasons.append(f"Requires sensitive capabilities: {sorted(sensitive_overlap)}")
        confidence = min(1.0, confidence + 0.1)

    if listing.verifier:
        score = max(0.0, score - 0.1)
        reasons.append("Verifier may enforce privacy constraints")
        confidence = min(1.0, confidence + 0.1)

    # Check metadata for privacy-related flags
    meta = listing.metadata
    if meta.get("handles_pii"):
        score = min(1.0, score + 0.2)
        reasons.append("Listing indicates PII handling")
    if meta.get("privacy_policy"):
        score = max(0.0, score - 0.1)
        reasons.append("Privacy policy provided")

    details["factors"] = reasons
    return RiskEstimate(
        category="privacy",
        score=round(score, 4),
        confidence=round(confidence, 4),
        reason="; ".join(reasons) if reasons else "Default low risk",
        details=details,
    )


def _score_latency(
    listing: MarketListing,
) -> RiskEstimate:
    """Estimate latency risk.

    Factors:
    - Listing metadata for expected duration
    - Required capabilities that imply heavy computation
    - Verifier presence (may add latency)
    """
    score = 0.3
    confidence = 0.3
    reasons: list[str] = []
    details: dict[str, Any] = {}

    heavy_caps = {"compute", "model_inference", "large_data", "batch_process",
                  "simulation", "rendering"}
    caps = set(listing.required_capabilities)
    heavy_overlap = caps & heavy_caps
    if heavy_overlap:
        score = min(1.0, score + 0.15 * len(heavy_overlap))
        reasons.append(f"Requires heavy capabilities: {sorted(heavy_overlap)}")
        confidence = min(1.0, confidence + 0.1)

    meta = listing.metadata
    expected_duration = meta.get("expected_duration_seconds")
    if expected_duration is not None:
        details["expected_duration_seconds"] = expected_duration
        if expected_duration > 3600:
            score = min(1.0, score + 0.2)
            reasons.append("Expected duration > 1 hour")
        elif expected_duration > 300:
            score = min(1.0, score + 0.1)
            reasons.append("Expected duration > 5 minutes")
        elif expected_duration < 10:
            score = max(0.0, score - 0.1)
            reasons.append("Expected duration < 10 seconds")
        confidence = min(1.0, confidence + 0.2)

    if listing.verifier:
        score = min(1.0, score + 0.05)
        reasons.append("Verification may add latency")

    details["factors"] = reasons
    return RiskEstimate(
        category="latency",
        score=round(score, 4),
        confidence=round(confidence, 4),
        reason="; ".join(reasons) if reasons else "Default low risk",
        details=details,
    )


def _score_cost(
    listing: MarketListing,
) -> RiskEstimate:
    """Estimate cost risk.

    Factors:
    - Price relative to market average
    - Currency volatility (simplified: non-FCT currencies are higher risk)
    - Required capabilities that imply additional cost
    """
    score = 0.3
    confidence = 0.3
    reasons: list[str] = []
    details: dict[str, Any] = {}

    if listing.price <= 0:
        score = max(0.0, score - 0.1)
        reasons.append("Zero or negative price (no cost risk)")
    elif listing.price > 500:
        score = min(1.0, score + 0.2)
        reasons.append(f"High price: {listing.price}")
    elif listing.price > 100:
        score = min(1.0, score + 0.1)
        reasons.append(f"Moderate price: {listing.price}")

    if listing.currency != "FCT":
        score = min(1.0, score + 0.1)
        reasons.append(f"Non-standard currency: {listing.currency}")
        confidence = min(1.0, confidence + 0.1)

    heavy_caps = {"compute", "model_inference", "large_data", "batch_process"}
    caps = set(listing.required_capabilities)
    heavy_overlap = caps & heavy_caps
    if heavy_overlap:
        score = min(1.0, score + 0.1 * len(heavy_overlap))
        reasons.append(f"Costly capabilities: {sorted(heavy_overlap)}")

    details["factors"] = reasons
    return RiskEstimate(
        category="cost",
        score=round(score, 4),
        confidence=round(confidence, 4),
        reason="; ".join(reasons) if reasons else "Default low risk",
        details=details,
    )


# ---------------------------------------------------------------------------
# RiskEngine
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class RiskEngine:
    """
    Market risk engine that computes risk profiles for listings, bids, and contracts.

    Uses configurable scoring functions per risk category and supports
    weighted aggregation, persistence, and policy integration.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        market: Optional[AgentMarket] = None,
        reputation_ledger: Optional[ReputationLedger] = None,
        escrow_ledger: Optional[EscrowLedger] = None,
        dispute_resolver: Optional[DisputeResolver] = None,
        weights: Optional[dict[str, float]] = None,
    ) -> None:
        self._db_path = db_path
        self._market = market
        self._reputation_ledger = reputation_ledger
        self._escrow_ledger = escrow_ledger
        self._dispute_resolver = dispute_resolver
        self._weights = weights or dict(DEFAULT_WEIGHTS)

        # Validate weights
        for cat in self._weights:
            if cat not in RISK_CATEGORIES:
                raise UnknownRiskCategoryError(cat)
        # Ensure all categories have a weight
        for cat in RISK_CATEGORIES:
            if cat not in self._weights:
                self._weights[cat] = DEFAULT_WEIGHTS[cat]

        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS risk_profiles (
                profile_id TEXT PRIMARY KEY,
                target_id TEXT NOT NULL,
                target_type TEXT NOT NULL,
                overall_score REAL NOT NULL,
                overall_confidence REAL NOT NULL,
                estimates_json TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_risk_profiles_target
            ON risk_profiles(target_id, target_type)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def estimate_listing_risk(
        self,
        listing: MarketListing,
        categories: Optional[list[str]] = None,
    ) -> RiskProfile:
        """Compute a full risk profile for a market listing.

        Args:
            listing: The listing to evaluate.
            categories: Optional subset of categories to evaluate (default: all).

        Returns:
            A RiskProfile with per-category estimates and overall score.
        """
        cats = categories or sorted(RISK_CATEGORIES)
        for c in cats:
            if c not in RISK_CATEGORIES:
                raise UnknownRiskCategoryError(c)

        estimates: list[RiskEstimate] = []
        for cat in cats:
            if cat == "fraud":
                est = _score_fraud(listing, self._reputation_ledger, self._dispute_resolver)
            elif cat == "non_delivery":
                est = _score_non_delivery(listing, self._reputation_ledger)
            elif cat == "privacy":
                est = _score_privacy(listing)
            elif cat == "latency":
                est = _score_latency(listing)
            elif cat == "cost":
                est = _score_cost(listing)
            else:
                raise UnknownRiskCategoryError(cat)
            estimates.append(est)

        overall_score, overall_confidence = self._aggregate(estimates)

        profile = RiskProfile(
            target_id=listing.listing_id,
            target_type="listing",
            estimates=estimates,
            overall_score=overall_score,
            overall_confidence=overall_confidence,
            metadata={
                "seller_id": listing.seller_id,
                "affordance_name": listing.affordance_name,
                "price": listing.price,
                "currency": listing.currency,
            },
        )

        self._store_profile(profile)
        return profile

    def estimate_bid_risk(
        self,
        bid: MarketBid,
        listing: Optional[MarketListing] = None,
        categories: Optional[list[str]] = None,
    ) -> RiskProfile:
        """Compute a risk profile for a market bid.

        If listing is not provided, attempts to fetch from the market.
        """
        if listing is None and self._market is not None:
            listing = self._market.get_listing(bid.listing_id)
        if listing is None:
            # Cannot compute risk without a listing; return a minimal profile
            estimates: list[RiskEstimate] = []
            for cat in (categories or sorted(RISK_CATEGORIES)):
                estimates.append(RiskEstimate(
                    category=cat,
                    score=0.5,
                    confidence=0.1,
                    reason="No listing data available",
                ))
            overall_score, overall_confidence = self._aggregate(estimates)
            profile = RiskProfile(
                target_id=bid.bid_id,
                target_type="bid",
                estimates=estimates,
                overall_score=overall_score,
                overall_confidence=overall_confidence,
                metadata={"listing_id": bid.listing_id, "buyer_id": bid.buyer_id},
            )
            self._store_profile(profile)
            return profile

        # Delegate to listing risk, but adjust for bid-specific factors
        listing_profile = self.estimate_listing_risk(listing, categories=categories)
        estimates = list(listing_profile.estimates)

        # Adjust for bid price if different from listing price
        if bid.price != listing.price:
            for i, est in enumerate(estimates):
                if est.category == "cost":
                    price_ratio = bid.price / listing.price if listing.price > 0 else 1.0
                    if price_ratio > 1.5:
                        new_score = min(1.0, est.score + 0.1)
                        estimates[i] = RiskEstimate(
                            category="cost",
                            score=new_score,
                            confidence=est.confidence,
                            reason=f"Bid price {bid.price} is {price_ratio:.1f}x listing price",
                            details={**est.details, "bid_price": bid.price, "listing_price": listing.price},
                        )
                    elif price_ratio < 0.5:
                        new_score = max(0.0, est.score - 0.1)
                        estimates[i] = RiskEstimate(
                            category="cost",
                            score=new_score,
                            confidence=est.confidence,
                            reason=f"Bid price {bid.price} is below listing price",
                            details={**est.details, "bid_price": bid.price, "listing_price": listing.price},
                        )

        overall_score, overall_confidence = self._aggregate(estimates)
        profile = RiskProfile(
            target_id=bid.bid_id,
            target_type="bid",
            estimates=estimates,
            overall_score=overall_score,
            overall_confidence=overall_confidence,
            metadata={
                "listing_id": bid.listing_id,
                "buyer_id": bid.buyer_id,
                "bid_price": bid.price,
                "listing_price": listing.price,
            },
        )
        self._store_profile(profile)
        return profile

    def _aggregate(self, estimates: list[RiskEstimate]) -> tuple[float, float]:
        """Aggregate per-category estimates into overall score and confidence.

        Uses weighted average for score, and average confidence.
        """
        if not estimates:
            return (0.0, 0.0)

        total_weight = sum(self._weights.get(e.category, 0.0) for e in estimates)
        if total_weight <= 0:
            total_weight = 1.0

        weighted_score = sum(
            e.score * self._weights.get(e.category, 0.0) for e in estimates
        ) / total_weight

        avg_confidence = sum(e.confidence for e in estimates) / len(estimates)

        return (round(weighted_score, 4), round(avg_confidence, 4))

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _store_profile(self, profile: RiskProfile) -> None:
        """Persist a risk profile to the database."""
        profile_id = _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO risk_profiles
               (profile_id, target_id, target_type, overall_score, overall_confidence,
                estimates_json, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                profile_id,
                profile.target_id,
                profile.target_type,
                profile.overall_score,
                profile.overall_confidence,
                json.dumps([asdict(e) for e in profile.estimates], default=str),
                json.dumps(profile.metadata, default=str),
                now,
            ),
        )
        self._conn.commit()

    def get_profile(self, target_id: str, target_type: str) -> Optional[RiskProfile]:
        """Retrieve the most recent risk profile for a target."""
        cur = self._conn.cursor()
        cur.execute(
            """SELECT * FROM risk_profiles
               WHERE target_id = ? AND target_type = ?
               ORDER BY created_at DESC LIMIT 1""",
            (target_id, target_type),
        )
        row = cur.fetchone()
        if row is None:
            return None
        estimates = [
            RiskEstimate(**e) for e in json.loads(row["estimates_json"])
        ]
        return RiskProfile(
            target_id=row["target_id"],
            target_type=row["target_type"],
            estimates=estimates,
            overall_score=row["overall_score"],
            overall_confidence=row["overall_confidence"],
            metadata=json.loads(row["metadata"]),
        )

    def get_profiles_for_seller(
        self, seller_id: str, limit: int = 100
    ) -> list[RiskProfile]:
        """Retrieve risk profiles for all listings by a seller."""
        cur = self._conn.cursor()
        cur.execute(
            """SELECT * FROM risk_profiles
               WHERE target_type = 'listing'
               AND json_extract(metadata, '$.seller_id') = ?
               ORDER BY created_at DESC LIMIT ?""",
            (seller_id, limit),
        )
        results: list[RiskProfile] = []
        for row in cur.fetchall():
            estimates = [
                RiskEstimate(**e) for e in json.loads(row["estimates_json"])
            ]
            results.append(RiskProfile(
                target_id=row["target_id"],
                target_type=row["target_type"],
                estimates=estimates,
                overall_score=row["overall_score"],
                overall_confidence=row["overall_confidence"],
                metadata=json.loads(row["metadata"]),
            ))
        return results

    # ------------------------------------------------------------------
    # Policy integration
    # ------------------------------------------------------------------

    def max_risk_check(
        self,
        profile: RiskProfile,
        max_overall: float = 0.7,
        max_per_category: Optional[dict[str, float]] = None,
    ) -> tuple[bool, str]:
        """Check if a risk profile is within acceptable thresholds.

        Args:
            profile: The risk profile to check.
            max_overall: Maximum acceptable overall risk score.
            max_per_category: Optional dict of category -> max score.

        Returns:
            (allowed, reason) tuple.
        """
        if profile.overall_score > max_overall:
            return (False, f"Overall risk {profile.overall_score:.2f} exceeds max {max_overall:.2f}")

        if max_per_category:
            for est in profile.estimates:
                cat_max = max_per_category.get(est.category)
                if cat_max is not None and est.score > cat_max:
                    return (False, f"Risk category '{est.category}' score {est.score:.2f} exceeds max {cat_max:.2f}")

        return (True, "Risk profile within acceptable thresholds")

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
