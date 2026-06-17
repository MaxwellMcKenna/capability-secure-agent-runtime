"""
Market clearing and matching engine.

Ranks listings by capability match, price, verifier presence, and reputation.
Supports auto-placing bids on selected listings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .market import AgentMarket, MarketListing
from .reputation import ReputationLedger


@dataclass
class MatchRequest:
    """Request to match a buyer with suitable listings."""
    buyer_id: str
    required_capabilities: list[str]
    max_price: float = float("inf")
    currency: str = "FCT"
    prefer_verifier: bool = False
    min_reputation: float = float("-inf")
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class MatchResult:
    """Result of a matching attempt."""
    success: bool
    listing: MarketListing | None = None
    reason: str = ""
    score: float = 0.0
    bid_id: str | None = None


class MarketClearingEngine:
    """Matches buyers to listings using capability, price, verifier, and reputation ranking."""

    def __init__(
        self,
        market: AgentMarket,
        reputation_ledger: ReputationLedger | None = None,
        ranking_fn: Callable[[MarketListing, MatchRequest], float] | None = None,
    ) -> None:
        self._market = market
        self._reputation_ledger = reputation_ledger
        self._ranking_fn = ranking_fn or self._default_ranking

    def _get_reputation_score(self, seller_id: str) -> float:
        if self._reputation_ledger is None:
            return 0.0
        return self._reputation_ledger.score(seller_id)

    def _default_ranking(self, listing: MarketListing, request: MatchRequest) -> float:
        """Compute a ranking score for a listing given a match request.

        Higher score = better match.
        Factors (weights):
        - Capability overlap (0-1): fraction of required capabilities present
        - Price score (0-1): lower is better inside the buyer's max price
        - Verifier bonus (+0.2 if listing has a verifier and request prefers verifier)
        - Reputation score (scaled to 0-1 via sigmoid-like clamp)
        """
        score = 0.0

        # Capability match (weight 0.45)
        if request.required_capabilities:
            listing_caps = set(listing.required_capabilities)
            required = set(request.required_capabilities)
            if not required:
                cap_score = 1.0
            else:
                overlap = len(required & listing_caps)
                cap_score = overlap / len(required)
        else:
            cap_score = 1.0
        score += 0.45 * cap_score

        # Price score (weight 0.5). Listings are already filtered to max_price,
        # so this rewards the cheapest acceptable provider instead of flattening
        # every in-budget listing to the same score.
        if request.max_price == float("inf"):
            eligible_prices = [
                l.price for l in self._market.list_listings(status="active")
                if l.price >= 0
            ]
            max_price = max(eligible_prices) if eligible_prices else listing.price
        else:
            max_price = request.max_price
        if max_price <= 0:
            price_score = 0.0
        else:
            price_score = max(0.0, min(1.0, 1.0 - (listing.price / max_price)))
        score += 0.5 * price_score

        # Verifier bonus (weight 0.1)
        if request.prefer_verifier and listing.verifier:
            score += 0.1

        # Reputation (weight 0.05)
        rep = self._get_reputation_score(listing.seller_id)
        # Clamp reputation to [-10, 10] and normalize to [0, 1]
        rep_clamped = max(-10.0, min(10.0, rep))
        rep_norm = (rep_clamped + 10.0) / 20.0
        score += 0.05 * rep_norm

        return score

    def find_best_listing(self, request: MatchRequest) -> MatchResult:
        """Find the best listing for a match request.

        Returns a MatchResult with the best listing and its score,
        or a failure result if no suitable listing is found.
        """
        listings = self._market.list_listings(status="active")
        if not listings:
            return MatchResult(success=False, reason="No active listings available")

        # Filter by required capabilities (must have at least one overlap)
        if request.required_capabilities:
            required_set = set(request.required_capabilities)
            listings = [
                l for l in listings
                if required_set & set(l.required_capabilities)
            ]
            if not listings:
                return MatchResult(
                    success=False,
                    reason="No listings match required capabilities",
                )

        # Filter by max price
        listings = [l for l in listings if l.price <= request.max_price]
        if not listings:
            return MatchResult(
                success=False,
                reason="No listings within price range",
            )

        # Filter by minimum reputation
        if request.min_reputation > float("-inf"):
            listings = [
                l for l in listings
                if self._get_reputation_score(l.seller_id) >= request.min_reputation
            ]
            if not listings:
                return MatchResult(
                    success=False,
                    reason="No listings meet minimum reputation requirement",
                )

        # Rank and pick best. Lower price is the deterministic tiebreaker.
        best_listing = max(
            listings,
            key=lambda l: (self._ranking_fn(l, request), -l.price, l.listing_id),
        )
        best_score = self._ranking_fn(best_listing, request)

        return MatchResult(
            success=True,
            listing=best_listing,
            score=best_score,
            reason="Best match found",
        )

    def auto_bid(self, request: MatchRequest) -> MatchResult:
        """Find the best listing and automatically place a bid.

        Returns a MatchResult with the bid_id if successful.
        """
        match = self.find_best_listing(request)
        if not match.success or match.listing is None:
            return match

        try:
            bid = self._market.place_bid(
                listing_id=match.listing.listing_id,
                buyer_id=request.buyer_id,
                price=match.listing.price,
                currency=request.currency,
                metadata=request.metadata,
            )
            match.bid_id = bid.bid_id
            match.reason = f"Bid placed on listing {match.listing.listing_id}"
        except (ValueError, KeyError) as e:
            return MatchResult(
                success=False,
                reason=f"Failed to place bid: {e}",
            )

        return match
