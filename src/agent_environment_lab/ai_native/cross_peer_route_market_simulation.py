"""
Cross-peer route market simulation.

Simulates a route market where multiple peer agents submit offers to handle a
routing request. The best offer is selected based on capability, cost, proof
strength, privacy zone, reputation, availability, and latency.

All state transitions (PENDING → EVALUATED → ACCEPTED/REJECTED) are explicitly
recorded as events, making the simulation inspectable, replayable, and verifiable.
"""

from __future__ import annotations

import dataclasses
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_RANKING_WEIGHTS: Dict[str, float] = {
    "reputation": 10.0,
    "cost": -1.0,
    "availability": 5.0,
    "proof_strength": 3.0,
    "latency": -0.001,  # negative weight because lower latency is better
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RouteMarketError(Exception):
    """Base exception for route market simulation errors."""

    pass


class InvalidOfferError(RouteMarketError):
    """Raised when an offer fails validation."""

    pass


class NoValidOffersError(RouteMarketError):
    """Raised when no valid offers exist for a request."""

    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class OfferStatus(Enum):
    PENDING = "pending"
    EVALUATED = "evaluated"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class PeerConfig:
    """Configuration of a peer agent participating in the route market."""

    agent_id: str
    display_name: str
    endpoint: str
    capabilities: List[str] = field(default_factory=list)
    base_cost: float = 0.0
    reputation_score: float = 0.0
    proof_strength: float = 0.0  # 0.0 – 1.0
    privacy_zone: str = "public"
    availability: float = 1.0  # 0.0 – 1.0
    latency_ms: float = 0.0  # lower is better
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RouteOffer:
    """An offer from a peer to handle a routing request."""

    offer_id: str
    peer_id: str
    required_capability: str
    cost: float
    proof_strength: float
    privacy_zone: str
    reputation_score: float
    availability: float
    latency_ms: float
    status: OfferStatus = OfferStatus.PENDING
    score: float = 0.0
    explanation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "offer_id": self.offer_id,
            "peer_id": self.peer_id,
            "required_capability": self.required_capability,
            "cost": self.cost,
            "proof_strength": self.proof_strength,
            "privacy_zone": self.privacy_zone,
            "reputation_score": self.reputation_score,
            "availability": self.availability,
            "latency_ms": self.latency_ms,
            "status": self.status.value,
            "score": self.score,
            "explanation": self.explanation,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RouteOffer:
        status = OfferStatus(data.get("status", OfferStatus.PENDING.value))
        return cls(
            offer_id=data["offer_id"],
            peer_id=data["peer_id"],
            required_capability=data["required_capability"],
            cost=data["cost"],
            proof_strength=data["proof_strength"],
            privacy_zone=data["privacy_zone"],
            reputation_score=data["reputation_score"],
            availability=data["availability"],
            latency_ms=data["latency_ms"],
            status=status,
            score=data.get("score", 0.0),
            explanation=data.get("explanation", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class RouteMarketRequest:
    """A request for a routing market with constraints and optional policy."""

    required_capability: str
    max_cost: float = float("inf")
    min_reputation: float = float("-inf")
    min_proof_strength: float = 0.0
    required_privacy_zone: Optional[str] = None
    min_availability: float = 0.0
    max_latency_ms: float = float("inf")
    policy: Dict[str, Any] = field(default_factory=dict)
    request_id: str = field(default_factory=_generate_id)


@dataclass
class RouteMarketEvent:
    """A discrete event in the market simulation lifecycle."""

    event_type: str
    timestamp: str
    data: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RouteMarketDecision:
    """Result of a route market simulation."""

    request_id: str
    accepted: bool
    selected_offer: Optional[RouteOffer] = None
    all_offers: List[RouteOffer] = field(default_factory=list)
    reason: str = ""
    events: List[RouteMarketEvent] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "accepted": self.accepted,
            "selected_offer": self.selected_offer.to_dict() if self.selected_offer else None,
            "all_offers": [o.to_dict() for o in self.all_offers],
            "reason": self.reason,
            "events": [
                {"event_type": e.event_type, "timestamp": e.timestamp, "data": e.data}
                for e in self.events
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RouteMarketDecision:
        selected = data.get("selected_offer")
        selected_offer = RouteOffer.from_dict(selected) if selected else None
        all_offers = [RouteOffer.from_dict(o) for o in data.get("all_offers", [])]
        events = [
            RouteMarketEvent(
                event_type=e["event_type"],
                timestamp=e["timestamp"],
                data=e.get("data", {}),
            )
            for e in data.get("events", [])
        ]
        return cls(
            request_id=data["request_id"],
            accepted=data["accepted"],
            selected_offer=selected_offer,
            all_offers=all_offers,
            reason=data.get("reason", ""),
            events=events,
        )


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------


def _compute_score(
    offer: RouteOffer,
    weights: Dict[str, float],
    policy: Dict[str, Any],
) -> float:
    """Compute a ranking score using the supplied weight vector."""
    score = 0.0
    score += offer.reputation_score * weights.get("reputation", 0.0)
    score += offer.cost * weights.get("cost", 0.0)
    score += offer.availability * weights.get("availability", 0.0)
    score += offer.proof_strength * weights.get("proof_strength", 0.0)
    score += offer.latency_ms * weights.get("latency", 0.0)
    return score


# ---------------------------------------------------------------------------
# Simulation
# ---------------------------------------------------------------------------


def run_route_market(
    request: RouteMarketRequest,
    peers: Sequence[PeerConfig],
    ranking_fn: Optional[Callable[[RouteOffer], float]] = None,
) -> RouteMarketDecision:
    """
    Simulate a cross-peer route market.

    Steps:
    1. For each peer, if the peer has the required capability and meets all
       constraints (privacy zone, cost, reputation, proof strength, availability,
       latency), create a PENDING offer.
    2. Evaluate every PENDING offer: compute a score, transition to EVALUATED.
    3. Select the EVALUATED offer with the highest score (deterministic tie-break
       by peer_id). Transition the winner to ACCEPTED and others to REJECTED.
    4. Return a RouteMarketDecision with the result and a full event log.

    Args:
        request: The market request with constraints.
        peers: Available peer configurations.
        ranking_fn: Optional custom scoring function. If omitted, the default
            weights from `request.policy` (or the module default) are used.
            The function receives a RouteOffer and must return a float (higher
            is better).

    Returns:
        A RouteMarketDecision containing the outcome, offers, and event history.

    Raises:
        ValueError: If the request has invalid fields (e.g., missing required_capability).
    """
    if not request.required_capability:
        raise ValueError("request.required_capability must be non-empty")

    events: List[RouteMarketEvent] = []
    offers: List[RouteOffer] = []

    # Determine ranking weights from policy, falling back to defaults
    weights: Dict[str, float] = {}
    policy_weights = request.policy.get("ranking_weights")
    if isinstance(policy_weights, dict):
        weights = {**DEFAULT_RANKING_WEIGHTS, **policy_weights}
    else:
        weights = dict(DEFAULT_RANKING_WEIGHTS)

    # Step 1: Create PENDING offers for eligible peers
    for peer in peers:
        # Capability check
        if request.required_capability not in peer.capabilities:
            events.append(
                RouteMarketEvent(
                    event_type="offer_skipped",
                    timestamp=_now_iso(),
                    data={
                        "peer_id": peer.agent_id,
                        "reason": f"missing capability {request.required_capability}",
                    },
                )
            )
            continue

        # Privacy zone
        if (
            request.required_privacy_zone is not None
            and peer.privacy_zone != request.required_privacy_zone
        ):
            events.append(
                RouteMarketEvent(
                    event_type="offer_skipped",
                    timestamp=_now_iso(),
                    data={
                        "peer_id": peer.agent_id,
                        "reason": f"privacy zone {peer.privacy_zone} != required {request.required_privacy_zone}",
                    },
                )
            )
            continue

        # Cost
        if peer.base_cost > request.max_cost:
            events.append(
                RouteMarketEvent(
                    event_type="offer_skipped",
                    timestamp=_now_iso(),
                    data={
                        "peer_id": peer.agent_id,
                        "reason": f"cost {peer.base_cost} > max_cost {request.max_cost}",
                    },
                )
            )
            continue

        # Reputation
        if peer.reputation_score < request.min_reputation:
            events.append(
                RouteMarketEvent(
                    event_type="offer_skipped",
                    timestamp=_now_iso(),
                    data={
                        "peer_id": peer.agent_id,
                        "reason": f"reputation {peer.reputation_score} < min_reputation {request.min_reputation}",
                    },
                )
            )
            continue

        # Proof strength
        if peer.proof_strength < request.min_proof_strength:
            events.append(
                RouteMarketEvent(
                    event_type="offer_skipped",
                    timestamp=_now_iso(),
                    data={
                        "peer_id": peer.agent_id,
                        "reason": f"proof_strength {peer.proof_strength} < min {request.min_proof_strength}",
                    },
                )
            )
            continue

        # Availability
        if peer.availability < request.min_availability:
            events.append(
                RouteMarketEvent(
                    event_type="offer_skipped",
                    timestamp=_now_iso(),
                    data={
                        "peer_id": peer.agent_id,
                        "reason": f"availability {peer.availability} < min {request.min_availability}",
                    },
                )
            )
            continue

        # Latency
        if peer.latency_ms > request.max_latency_ms:
            events.append(
                RouteMarketEvent(
                    event_type="offer_skipped",
                    timestamp=_now_iso(),
                    data={
                        "peer_id": peer.agent_id,
                        "reason": f"latency {peer.latency_ms} > max_latency {request.max_latency_ms}",
                    },
                )
            )
            continue

        # All checks passed – create PENDING offer
        offer = RouteOffer(
            offer_id=_generate_id(),
            peer_id=peer.agent_id,
            required_capability=request.required_capability,
            cost=peer.base_cost,
            proof_strength=peer.proof_strength,
            privacy_zone=peer.privacy_zone,
            reputation_score=peer.reputation_score,
            availability=peer.availability,
            latency_ms=peer.latency_ms,
            status=OfferStatus.PENDING,
            metadata=peer.metadata,
        )
        offers.append(offer)
        events.append(
            RouteMarketEvent(
                event_type="offer_created",
                timestamp=_now_iso(),
                data={"offer_id": offer.offer_id, "peer_id": offer.peer_id},
            )
        )

    # Step 2: Evaluate all PENDING offers
    for offer in offers:
        if ranking_fn is not None:
            score = ranking_fn(offer)
        else:
            score = _compute_score(offer, weights, request.policy)
        offer.score = score
        offer.status = OfferStatus.EVALUATED
        offer.explanation = (
            f"score={score:.4f} cap={offer.required_capability} "
            f"cost={offer.cost} rep={offer.reputation_score} "
            f"proof={offer.proof_strength} avail={offer.availability} "
            f"lat={offer.latency_ms}ms"
        )
        events.append(
            RouteMarketEvent(
                event_type="offer_evaluated",
                timestamp=_now_iso(),
                data={"offer_id": offer.offer_id, "score": offer.score},
            )
        )

    # Step 3: Select best offer
    if not offers:
        decision = RouteMarketDecision(
            request_id=request.request_id,
            accepted=False,
            reason="No valid offers",
            all_offers=[],
            events=events,
        )
        return decision

    # Sort by score descending, then by peer_id ascending for determinism
    offers.sort(key=lambda o: (-o.score, o.peer_id))
    best = offers[0]
    best.status = OfferStatus.ACCEPTED
    for i in range(1, len(offers)):
        offers[i].status = OfferStatus.REJECTED

    events.append(
        RouteMarketEvent(
            event_type="decision_made",
            timestamp=_now_iso(),
            data={
                "selected_offer_id": best.offer_id,
                "selected_peer_id": best.peer_id,
                "score": best.score,
            },
        )
    )

    decision = RouteMarketDecision(
        request_id=request.request_id,
        accepted=True,
        selected_offer=best,
        all_offers=offers,
        reason=f"Selected peer {best.peer_id} with score {best.score:.4f}",
        events=events,
    )
    return decision
