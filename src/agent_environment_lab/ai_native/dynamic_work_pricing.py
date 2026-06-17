"""
Dynamic work pricing: price work by capability, risk, deadline, proof strength,
privacy, scarcity, reputation, and historical delivery.

Provides PricingQuote with explicit state transitions: DRAFT -> PROPOSED -> ACCEPTED/REJECTED -> COMMITTED -> SETTLED.
All computations are deterministic given the same inputs and provider state.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.cost_model import CostEstimate, CostModel
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market import AgentMarket, MarketListing
from agent_environment_lab.ai_native.market_risk import RiskEngine, RiskProfile
from agent_environment_lab.ai_native.proof_model import Proof, ProofState


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

KNOWN_STATES = frozenset({"DRAFT", "PROPOSED", "ACCEPTED", "REJECTED", "COMMITTED", "SETTLED"})

# Valid state transitions
VALID_TRANSITIONS: dict[str, set[str]] = {
    "DRAFT": {"PROPOSED", "REJECTED"},
    "PROPOSED": {"ACCEPTED", "REJECTED"},
    "ACCEPTED": {"COMMITTED"},
    "REJECTED": set(),               # terminal
    "COMMITTED": {"SETTLED"},
    "SETTLED": set(),                # terminal
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PricingError(Exception):
    """Base exception for dynamic pricing errors."""
    pass


class InvalidStateTransitionError(PricingError):
    """Raised when an invalid state transition is attempted."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class PricingFactors:
    """Factors used to compute a dynamic work price.

    All values are in normalised ranges (0.0–1.0 unless otherwise stated).
    """
    base_cost: float = 0.0               # base cost from capability / listing
    risk_score: float = 0.5               # 0.0 (low) – 1.0 (high)
    urgency: float = 0.0                 # 0.0 (far deadline) – 1.0 (immediate)
    proof_strength: float = 0.0          # required confidence 0.0–1.0
    privacy_level: float = 0.0           # 0.0 (public) – 1.0 (highly private)
    scarcity: float = 0.5                # 0.0 (abundant) – 1.0 (scarce)
    reputation: float = 0.5             # 0.0 (worst) – 1.0 (best)
    delivery_success_rate: float = 0.5   # 0.0 (never delivers) – 1.0 (perfect)
    # Additional metadata
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class PricingQuote:
    """A priced work quote that moves through explicit states.

    The quote is the core transactional object.  It can be serialized and
    deserialized so later waves can inspect, replay, or verify it.
    """
    quote_id: str
    request: dict[str, Any]               # original request parameters
    price: float
    currency: str
    factors: PricingFactors
    state: str = "DRAFT"
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def transition(self, new_state: str) -> None:
        """Move the quote to *new_state* if allowed, otherwise raise error."""
        if new_state not in KNOWN_STATES:
            raise InvalidStateTransitionError(f"Unknown state: {new_state!r}")
        allowed = VALID_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot move from {self.state!r} to {new_state!r}"
            )
        self.state = new_state
        self.updated_at = _now_iso()

    def propose(self) -> None:
        self.transition("PROPOSED")

    def accept(self) -> None:
        self.transition("ACCEPTED")

    def reject(self) -> None:
        self.transition("REJECTED")

    def commit(self) -> None:
        self.transition("COMMITTED")

    def settle(self) -> None:
        self.transition("SETTLED")

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict."""
        d = asdict(self)
        d["factors"] = asdict(self.factors)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PricingQuote:
        """Rehydrate a PricingQuote from a dict."""
        factors_raw = data.get("factors", {})
        factors = PricingFactors(
            base_cost=factors_raw.get("base_cost", 0.0),
            risk_score=factors_raw.get("risk_score", 0.5),
            urgency=factors_raw.get("urgency", 0.0),
            proof_strength=factors_raw.get("proof_strength", 0.0),
            privacy_level=factors_raw.get("privacy_level", 0.0),
            scarcity=factors_raw.get("scarcity", 0.5),
            reputation=factors_raw.get("reputation", 0.5),
            delivery_success_rate=factors_raw.get("delivery_success_rate", 0.5),
            details=factors_raw.get("details", {}),
        )
        return cls(
            quote_id=data.get("quote_id", ""),
            request=data.get("request", {}),
            price=data.get("price", 0.0),
            currency=data.get("currency", "credits"),
            factors=factors,
            state=data.get("state", "DRAFT"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Pricing engine
# ---------------------------------------------------------------------------


class DynamicWorkPricing:
    """
    Dynamic pricing engine that combines capability cost, risk, deadline,
    proof strength, privacy, scarcity, reputation, and historical delivery
    into a single price.

    It can be wired with existing modules so that factor values are
    derived automatically from a request.  When a module is not provided
    a sensible default is used, making the class testable in isolation.
    """

    def __init__(
        self,
        market: Optional[AgentMarket] = None,
        reputation_ledger: Optional[ReputationLedger] = None,
        risk_engine: Optional[RiskEngine] = None,
        cost_model: Optional[CostModel] = None,
    ) -> None:
        self._market = market
        self._reputation = reputation_ledger
        self._risk_engine = risk_engine
        self._cost_model = cost_model or CostModel()

    # ------------------------------------------------------------------
    # Quote lifecycle
    # ------------------------------------------------------------------

    def create_quote(
        self,
        request: dict[str, Any],
    ) -> PricingQuote:
        """Create a DRAFT quote for the given request.

        The *request* dict may contain:
            - required_capabilities: list[str]
            - seller_id: str               (optional, for reputation / delivery history)
            - deadline_iso: str            (ISO 8601, optional)
            - proof_confidence: float      (0.0..1.0)
            - privacy_level: float         (0.0..1.0)
            - base_cost_override: float    (optional)
            - ... (extra metadata)
        """
        factors = self._derive_factors(request)
        price = self._compute_price(factors)
        quote = PricingQuote(
            quote_id=_generate_id(),
            request=request,
            price=price,
            currency="credits",
            factors=factors,
        )
        return quote

    def propose(self, quote: PricingQuote) -> PricingQuote:
        """Move a DRAFT quote to PROPOSED state."""
        quote.propose()
        return quote

    def accept(self, quote: PricingQuote) -> PricingQuote:
        """Accept a PROPOSED quote."""
        quote.accept()
        return quote

    def reject(self, quote: PricingQuote) -> PricingQuote:
        """Reject a quote."""
        quote.reject()
        return quote

    def commit(self, quote: PricingQuote) -> PricingQuote:
        """Commit an ACCEPTED quote."""
        quote.commit()
        return quote

    def settle(self, quote: PricingQuote) -> PricingQuote:
        """Mark a COMMITTED quote as SETTLED."""
        quote.settle()
        return quote

    # ------------------------------------------------------------------
    # Price computation
    # ------------------------------------------------------------------

    def compute_price(self, factors: PricingFactors) -> float:
        """Compute the price from *factors* according to a deterministic formula."""
        return self._compute_price(factors)

    def _compute_price(self, factors: PricingFactors) -> float:
        """
        Deterministic price formula:

        price = base_cost
              * (1 + risk_score * 1.2)
              * (1 + urgency * 0.8)
              * (1 + proof_strength * 0.5)
              * (1 + privacy_level * 0.3)
              * (1 + scarcity * 0.6)
              * (1 + (1 - reputation) * 0.4)
              * (1 + (1 - delivery_success_rate) * 0.5)

        All multipliers are >= 1.0, so price is never lower than base_cost.
        """
        multiplier = (
            (1.0 + factors.risk_score * 1.2)
            * (1.0 + factors.urgency * 0.8)
            * (1.0 + factors.proof_strength * 0.5)
            * (1.0 + factors.privacy_level * 0.3)
            * (1.0 + factors.scarcity * 0.6)
            * (1.0 + (1.0 - factors.reputation) * 0.4)
            * (1.0 + (1.0 - factors.delivery_success_rate) * 0.5)
        )
        price = round(factors.base_cost * multiplier, 6)
        return max(0.0, price)

    # ------------------------------------------------------------------
    # Factor derivation helpers
    # ------------------------------------------------------------------

    def _derive_factors(self, request: dict[str, Any]) -> PricingFactors:
        """Build a PricingFactors instance from a request dict.

        Uses the injected modules when available, otherwise defaults to
        neutral values so the engine remains testable without dependencies.
        """
        # --- base cost ---
        base_cost = request.get("base_cost_override", None)
        if base_cost is None:
            # Try to get base cost from capability listing price
            capabilities = request.get("required_capabilities", [])
            base_cost = self._estimate_base_cost(capabilities)

        # --- risk ---
        risk_score = 0.5
        if self._risk_engine is not None and self._market is not None:
            seller_id = request.get("seller_id")
            if seller_id:
                # Create a minimal listing for risk estimation
                listing = self._make_minimal_listing(
                    seller_id=seller_id,
                    capabilities=request.get("required_capabilities", []),
                    price=base_cost,
                )
                profile: RiskProfile = self._risk_engine.estimate_listing_risk(listing)
                risk_score = profile.overall_score

        # --- urgency ---
        deadline_iso = request.get("deadline_iso")
        urgency = self._compute_urgency(deadline_iso)

        # --- proof strength ---
        proof_confidence = request.get("proof_confidence", 0.0)
        proof_confidence = max(0.0, min(1.0, float(proof_confidence)))

        # --- privacy ---
        privacy_level = request.get("privacy_level", 0.0)
        privacy_level = max(0.0, min(1.0, float(privacy_level)))

        # --- scarcity ---
        scarcity = self._compute_scarcity(request.get("required_capabilities", []))

        # --- reputation & delivery history ---
        reputation, delivery_success_rate = self._derive_reputation(request)

        return PricingFactors(
            base_cost=base_cost,
            risk_score=risk_score,
            urgency=urgency,
            proof_strength=proof_confidence,
            privacy_level=privacy_level,
            scarcity=scarcity,
            reputation=reputation,
            delivery_success_rate=delivery_success_rate,
            details={
                "capabilities": request.get("required_capabilities", []),
                "deadline": deadline_iso,
            },
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _estimate_base_cost(self, capabilities: list[str]) -> float:
        """Estimate a base cost from market listings or the cost model."""
        if not capabilities:
            return 0.0
        # If a market is provided, use the cheapest active listing for the first capability
        if self._market is not None:
            active = self._market.list_listings(status="active")
            # Filter to those matching the first capability (crude match)
            if capabilities and active:
                cap = capabilities[0]
                matching = [
                    l for l in active if cap in l.required_capabilities or not l.required_capabilities
                ]
                if matching:
                    return min(l.price for l in matching)
        # Fallback: cost model rough estimate
        est = self._cost_model.estimate_compute(60.0)  # 1 CPU-minute base
        return est.total_cost

    def _compute_urgency(self, deadline_iso: Optional[str]) -> float:
        """Convert a deadline into a 0.0 (far) → 1.0 (immediate) urgency."""
        if not deadline_iso:
            return 0.0
        try:
            deadline = datetime.fromisoformat(deadline_iso.replace("Z", "+00:00"))
            # Ensure tz-aware
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=timezone.utc)
            remaining = (deadline - datetime.now(timezone.utc)).total_seconds()
        except (ValueError, TypeError):
            return 0.0
        if remaining <= 0:
            return 1.0
        # Exponential decay: urgency = exp(-remaining / half_life_sec)
        # half_life_sec controls how quickly urgency drops.
        half_life_sec = 3600.0  # 1 hour
        urgency = max(0.0, min(1.0, 2.0 ** (-remaining / half_life_sec)))
        return urgency

    def _compute_scarcity(self, capabilities: list[str]) -> float:
        """Calculate scarcity (0.0 = abundant, 1.0 = very scarce)."""
        if not capabilities or self._market is None:
            return 0.5
        active = self._market.list_listings(status="active")
        # Count listings that include any of the capabilities
        cap_set = set(capabilities)
        count = sum(
            1 for l in active if cap_set & set(l.required_capabilities) or not l.required_capabilities
        )
        if count == 0:
            return 1.0
        # scarcity = 1 / (1 + count) (diminishing returns)
        scarcity = 1.0 / (1.0 + count)
        return scarcity

    def _derive_reputation(self, request: dict[str, Any]) -> tuple[float, float]:
        """Return (reputation_norm, delivery_success_rate) both in [0, 1]."""
        seller_id = request.get("seller_id")
        if seller_id and self._reputation is not None:
            raw = self._reputation.score(seller_id)
            # raw ∈ [-10, 10] → norm_rep ∈ [0, 1]
            norm_rep = (max(-10.0, min(10.0, raw)) + 10.0) / 20.0
        else:
            norm_rep = 0.5

        # Delivery success rate from reputation records if available
        if seller_id and self._reputation is not None:
            # Try to get delivery success rate from reputation records
            # This is a simplification: we check for "delivery_success" records.
            # Normally this data would come from ReputationGraph or contract history.
            success_rate = 0.5
            records = self._reputation.list(seller_id)
            if records is not None:
                total = 0
                success = 0
                for r in records:
                    if r.subject_kind == "delivery":
                        total += 1
                        if r.score > 0:
                            success += 1
                if total > 0:
                    success_rate = success / total
            return norm_rep, success_rate
        return norm_rep, 0.5

    def _make_minimal_listing(
        self,
        seller_id: str,
        capabilities: list[str],
        price: float,
    ) -> MarketListing:
        """Create a MarketListing-like object for risk estimation without persisting."""
        # We bypass the market's creation to avoid side-effects.
        listing_id = f"pricing_minimal_{uuid.uuid4().hex[:8]}"
        return MarketListing(
            listing_id=listing_id,
            seller_id=seller_id,
            affordance_name="dynamic_work",
            description="",
            price=price,
            currency="credits",
            required_capabilities=capabilities,
            verifier="",
            status="active",
            created_at=_now_iso(),
            metadata={},
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())
