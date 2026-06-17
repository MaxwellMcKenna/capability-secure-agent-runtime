"""
Instrument marketplace acceptance: publish, discover, install, run, revoke,
dispute, and reputation paths for instruments.

Provides a MarketAcceptanceService that ties together the InstrumentRegistry,
AgentMarket, ReputationLedger, EscrowLedger, and DisputeResolver to manage
the full lifecycle of instruments in the AI-native marketplace.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from .instrument import InstrumentManifest, InstrumentRegistry, InstrumentRun
from .market import AgentMarket, MarketListing, MarketBid
from .reputation import ReputationLedger, ReputationRecord
from .escrow import EscrowLedger, EscrowHold
from .dispute import DisputeResolver, DisputeCase, DisputeResolution, DisputeOutcome


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

class AssignmentStatus(str, Enum):
    REQUESTED = "requested"
    ACTIVE = "active"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    DISPUTED = "disputed"
    REVOKED = "revoked"


VALID_ASSIGNMENT_STATUSES = set(s.value for s in AssignmentStatus)

_VALID_TRANSITIONS: Dict[AssignmentStatus, set[AssignmentStatus]] = {
    AssignmentStatus.REQUESTED: {AssignmentStatus.ACTIVE, AssignmentStatus.REVOKED},
    AssignmentStatus.ACTIVE: {AssignmentStatus.RUNNING, AssignmentStatus.DISPUTED, AssignmentStatus.REVOKED},
    AssignmentStatus.RUNNING: {AssignmentStatus.COMPLETED, AssignmentStatus.FAILED, AssignmentStatus.REVOKED},
    AssignmentStatus.COMPLETED: {AssignmentStatus.DISPUTED, AssignmentStatus.REVOKED},
    AssignmentStatus.FAILED: {AssignmentStatus.DISPUTED, AssignmentStatus.REVOKED},
    AssignmentStatus.DISPUTED: {AssignmentStatus.REVOKED},
    AssignmentStatus.REVOKED: set(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MarketplaceAcceptanceError(Exception):
    """Base exception for marketplace acceptance errors."""
    pass


class InvalidStateError(MarketplaceAcceptanceError):
    """Raised when an operation is invalid for the current state."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Cannot transition from {current!r} to {target!r}")


class AuthorizationError(MarketplaceAcceptanceError):
    """Raised when the caller lacks authority."""

    def __init__(self, actor: str, action: str, reason: str = "") -> None:
        self.actor = actor
        self.action = action
        super().__init__(f"Actor {actor!r} not authorized for {action!r}: {reason}")


class NotFoundError(MarketplaceAcceptanceError):
    """Raised when a required entity is not found."""
    pass


# ---------------------------------------------------------------------------
# Instrument Assignment
# ---------------------------------------------------------------------------


@dataclass
class InstrumentAssignment:
    """Tracks a buyer's acquisition and use of an instrument from a listing."""
    assignment_id: str
    instrument_id: str
    listing_id: str
    buyer_id: str
    seller_id: str
    price: float
    status: str
    bid_id: str
    escrow_hold_id: Optional[int] = None
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# MarketAcceptanceService
# ---------------------------------------------------------------------------


RunResult = Tuple[Any, bool, float]  # output, passed, cost

RunFunction = Callable[[str, Dict[str, Any]], RunResult]
"""Callback that executes an instrument: (instrument_id, input) -> (output, passed, cost)."""


class MarketAcceptanceService:
    """Orchestrates the full marketplace acceptance lifecycle for instruments."""

    def __init__(
        self,
        registry: InstrumentRegistry,
        market: AgentMarket,
        reputation: ReputationLedger,
        escrow: Optional[EscrowLedger] = None,
        dispute_resolver: Optional[DisputeResolver] = None,
        run_fn: Optional[RunFunction] = None,
    ) -> None:
        self._registry = registry
        self._market = market
        self._reputation = reputation
        self._escrow = escrow
        self._dispute_resolver = dispute_resolver
        self._run_fn = run_fn or (lambda iid, inp: (None, False, 0.0))
        self._assignments: Dict[str, InstrumentAssignment] = {}
        self._revoked_instruments: set[str] = set()

    # ------------------------------------------------------------------
    # Publishing
    # ------------------------------------------------------------------

    def publish_instrument(
        self,
        instrument_id: str,
        seller_id: str,
        price: float = 0.0,
        currency: str = "FCT",
        description: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MarketListing:
        """Publish an existing instrument as a marketplace listing.

        Requires that the instrument exists in the registry and has a verifier.
        """
        if self._is_revoked(instrument_id):
            raise InvalidStateError("revoked", "publish")

        manifest = self._registry.get(instrument_id)
        if manifest is None:
            raise NotFoundError(f"Instrument {instrument_id} not found in registry")
        if not manifest.verifier or not manifest.verifier.strip():
            raise ValueError(f"Instrument {instrument_id} must have a non-empty verifier to be published")

        listing = self._market.create_listing(
            seller_id=seller_id,
            affordance_name=f"instrument:{instrument_id}",
            description=description or manifest.description,
            price=price,
            currency=currency,
            required_capabilities=list(manifest.required_capabilities),
            verifier=manifest.verifier,
            metadata=metadata or {},
        )
        return listing

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def discover_instruments(
        self,
        required_capabilities: Optional[List[str]] = None,
        max_price: float = float("inf"),
        min_reputation: float = float("-inf"),
        verifier_required: bool = False,
    ) -> List[MarketListing]:
        """Return active instrument listings matching criteria."""
        all_listings = self._market.list_listings(status="active")
        result = []
        for listing in all_listings:
            if not listing.affordance_name.startswith("instrument:"):
                continue
            instrument_id = listing.affordance_name[len("instrument:"):]
            if self._is_revoked(instrument_id):
                continue
            if required_capabilities:
                if not set(required_capabilities).issubset(set(listing.required_capabilities)):
                    continue
            if listing.price > max_price:
                continue
            rep_score = self._reputation.score(instrument_id)
            if rep_score < min_reputation:
                continue
            if verifier_required and not listing.verifier:
                continue
            result.append(listing)
        return result

    # ------------------------------------------------------------------
    # Request / Acquire
    # ------------------------------------------------------------------

    def request_instrument(
        self,
        listing_id: str,
        buyer_id: str,
    ) -> InstrumentAssignment:
        """Place a bid (request) for an instrument listing. Creates an assignment."""
        listing = self._market.require_listing(listing_id)
        if listing.status != "active":
            raise InvalidStateError(listing.status, "requested")
        if not listing.affordance_name.startswith("instrument:"):
            raise ValueError(f"Listing {listing_id} is not an instrument listing")

        instrument_id = listing.affordance_name[len("instrument:"):]
        if self._is_revoked(instrument_id):
            raise InvalidStateError("revoked", "requested")

        try:
            bid = self._market.place_bid(
                listing_id=listing_id,
                buyer_id=buyer_id,
                price=listing.price,
                currency=listing.currency,
            )
        except ValueError as e:
            raise MarketplaceAcceptanceError(f"Failed to place bid: {e}") from e

        assignment = InstrumentAssignment(
            assignment_id=bid.bid_id,
            instrument_id=instrument_id,
            listing_id=listing_id,
            buyer_id=buyer_id,
            seller_id=listing.seller_id,
            price=listing.price,
            status=AssignmentStatus.REQUESTED.value,
            bid_id=bid.bid_id,
            created_at=_now_iso(),
            updated_at=_now_iso(),
        )
        self._assignments[assignment.assignment_id] = assignment
        return assignment

    # ------------------------------------------------------------------
    # Accept
    # ------------------------------------------------------------------

    def accept_request(
        self,
        assignment_id: str,
        acceptor_id: str,
    ) -> InstrumentAssignment:
        """Seller accepts a request, transitioning it to active. Holds escrow if available."""
        assignment = self._get_assignment(assignment_id)
        if self._is_revoked(assignment.instrument_id):
            raise InvalidStateError(assignment.status, AssignmentStatus.ACTIVE.value)
        _validate_transition(assignment.status, AssignmentStatus.ACTIVE.value)

        if assignment.seller_id != acceptor_id:
            raise AuthorizationError(
                acceptor_id, "accept_request",
                f"only seller {assignment.seller_id} can accept"
            )

        try:
            self._market.accept_bid(assignment.bid_id)
        except ValueError as e:
            raise MarketplaceAcceptanceError(f"Failed to accept bid: {e}") from e

        escrow_hold_id = None
        if self._escrow:
            try:
                hold = self._escrow.hold(
                    buyer=assignment.buyer_id,
                    seller=assignment.seller_id,
                    amount=int(assignment.price),
                    ref=f"assignment:{assignment.assignment_id}",
                )
                escrow_hold_id = hold.hold_id
            except ValueError as e:
                raise MarketplaceAcceptanceError(f"Escrow hold failed: {e}") from e

        assignment.status = AssignmentStatus.ACTIVE.value
        assignment.escrow_hold_id = escrow_hold_id
        assignment.updated_at = _now_iso()
        self._assignments[assignment_id] = assignment
        return assignment

    # ------------------------------------------------------------------
    # Run
    # ------------------------------------------------------------------

    def run_instrument(
        self,
        assignment_id: str,
        input_data: Dict[str, Any],
        executor_id: Optional[str] = None,
        grant_id: Optional[str] = None,
    ) -> InstrumentRun:
        """Execute the instrument for an active assignment and record the run."""
        assignment = self._get_assignment(assignment_id)
        if self._is_revoked(assignment.instrument_id):
            raise InvalidStateError(assignment.status, AssignmentStatus.RUNNING.value)
        _validate_transition(assignment.status, AssignmentStatus.RUNNING.value)

        if executor_id and executor_id != assignment.buyer_id:
            raise AuthorizationError(executor_id, "run_instrument", "only buyer can run")

        assignment.status = AssignmentStatus.RUNNING.value
        assignment.updated_at = _now_iso()
        self._assignments[assignment_id] = assignment

        try:
            output, passed, cost = self._run_fn(assignment.instrument_id, input_data)
        except Exception:
            output = None
            passed = False
            cost = 0.0

        run_record = self._registry.record_run(
            instrument_id=assignment.instrument_id,
            input_data=json.dumps(input_data, sort_keys=True, default=str),
            output_data=json.dumps(output, sort_keys=True, default=str),
            passed=passed,
            cost=cost,
        )

        rep_delta = +5.0 if passed else -10.0
        self._reputation.record(
            agent_id=assignment.instrument_id,
            event_type="instrument_run",
            score_delta=rep_delta,
            subject_ref=f"assignment:{assignment_id}",
        )
        seller_delta = +1.0 if passed else -2.0
        self._reputation.record(
            agent_id=assignment.seller_id,
            event_type="instrument_sale",
            score_delta=seller_delta,
            subject_ref=f"assignment:{assignment_id}",
        )

        new_status = AssignmentStatus.COMPLETED.value if passed else AssignmentStatus.FAILED.value
        try:
            self._market.complete_bid(assignment.bid_id, passed=passed)
        except ValueError:
            pass

        if self._escrow and assignment.escrow_hold_id is not None:
            if passed:
                self._escrow.release(assignment.escrow_hold_id)
            else:
                self._escrow.refund(assignment.escrow_hold_id)

        assignment.status = new_status
        assignment.updated_at = _now_iso()
        self._assignments[assignment_id] = assignment
        return run_record

    # ------------------------------------------------------------------
    # Revoke
    # ------------------------------------------------------------------

    def revoke_instrument(
        self,
        instrument_id: str,
        requester_id: str,
    ) -> bool:
        """Revoke an instrument listing, blocking future use.

        Only the seller who published the instrument can revoke.
        All active listings of this instrument are cancelled.
        Associated assignments are marked revoked.
        """
        instrument_prefix = f"instrument:{instrument_id}"
        listings = self._market.list_listings(status="active")
        affected = [
            l for l in listings
            if l.affordance_name == instrument_prefix
        ]
        if not affected:
            return False

        if requester_id != affected[0].seller_id:
            raise AuthorizationError(
                requester_id, "revoke_instrument",
                f"only seller {affected[0].seller_id} can revoke"
            )

        self._revoked_instruments.add(instrument_id)

        # Mark all non-terminal assignments as revoked
        for assignment in self._assignments.values():
            if assignment.instrument_id == instrument_id and assignment.status not in (
                AssignmentStatus.COMPLETED.value,
                AssignmentStatus.FAILED.value,
                AssignmentStatus.REVOKED.value,
            ):
                assignment.status = AssignmentStatus.REVOKED.value
                assignment.updated_at = _now_iso()

        return True

    def _is_revoked(self, instrument_id: str) -> bool:
        return instrument_id in self._revoked_instruments

    # ------------------------------------------------------------------
    # Dispute
    # ------------------------------------------------------------------

    def dispute_run(
        self,
        assignment_id: str,
        claimant_id: str,
        claim: str,
        evidence: Optional[List[str]] = None,
    ) -> DisputeCase:
        """Open a dispute for a completed or failed run."""
        assignment = self._get_assignment(assignment_id)
        allowed_statuses = {AssignmentStatus.COMPLETED.value, AssignmentStatus.FAILED.value}
        if assignment.status not in allowed_statuses:
            raise InvalidStateError(assignment.status, "disputed")
        if claimant_id != assignment.buyer_id:
            raise AuthorizationError(
                claimant_id, "dispute_run",
                "only the buyer can dispute a run"
            )

        if self._dispute_resolver is None:
            raise MarketplaceAcceptanceError("DisputeResolver not configured")

        case = self._dispute_resolver.open_case(
            ref=f"assignment:{assignment_id}",
            claimant=claimant_id,
            respondent=assignment.seller_id,
            claim=claim,
            evidence=evidence or [],
        )
        assignment.status = AssignmentStatus.DISPUTED.value
        assignment.updated_at = _now_iso()
        self._assignments[assignment_id] = assignment
        return case

    def resolve_dispute(
        self,
        case_id: str,
        outcome: str,
        reason: str,
        resolver_id: Optional[str] = None,
    ) -> DisputeResolution:
        """Resolve a dispute case. Updates escrow and reputation based on outcome."""
        if self._dispute_resolver is None:
            raise MarketplaceAcceptanceError("DisputeResolver not configured")

        case = self._dispute_resolver.get_case(case_id)
        if case is None:
            raise NotFoundError(f"Dispute case {case_id} not found")

        resolution = self._dispute_resolver.resolve(
            case_id=case_id,
            outcome=outcome,
            reason=reason,
        )

        if case.ref.startswith("assignment:"):
            assignment_id = case.ref[len("assignment:"):]
            assignment = self._assignments.get(assignment_id)
            if assignment:
                if outcome == DisputeOutcome.CLAIMANT_WINS.value:
                    self._reputation.record(
                        agent_id=assignment.instrument_id,
                        event_type="dispute_lost",
                        score_delta=-15.0,
                        subject_ref=f"dispute:{case_id}",
                    )
                    self._reputation.record(
                        agent_id=assignment.seller_id,
                        event_type="dispute_lost",
                        score_delta=-5.0,
                        subject_ref=f"dispute:{case_id}",
                    )
                    if self._escrow and assignment.escrow_hold_id is not None:
                        try:
                            self._escrow.refund(assignment.escrow_hold_id)
                        except ValueError:
                            pass
                elif outcome == DisputeOutcome.RESPONDENT_WINS.value:
                    self._reputation.record(
                        agent_id=assignment.buyer_id,
                        event_type="dispute_lost",
                        score_delta=-3.0,
                        subject_ref=f"dispute:{case_id}",
                    )
                    if self._escrow and assignment.escrow_hold_id is not None:
                        try:
                            self._escrow.release(assignment.escrow_hold_id)
                        except ValueError:
                            pass
                elif outcome == DisputeOutcome.SPLIT.value:
                    self._reputation.record(
                        agent_id=assignment.instrument_id,
                        event_type="dispute_split",
                        score_delta=-2.0,
                        subject_ref=f"dispute:{case_id}",
                    )

        return resolution

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def get_assignment(self, assignment_id: str) -> Optional[InstrumentAssignment]:
        return self._assignments.get(assignment_id)

    def _get_assignment(self, assignment_id: str) -> InstrumentAssignment:
        a = self._assignments.get(assignment_id)
        if a is None:
            raise NotFoundError(f"Assignment {assignment_id} not found")
        return a

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def assignment_to_dict(self, assignment: InstrumentAssignment) -> Dict[str, Any]:
        return asdict(assignment)

    def assignment_from_dict(self, data: Dict[str, Any]) -> InstrumentAssignment:
        return InstrumentAssignment(**data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _validate_transition(current: str, target: str) -> None:
    current_state = AssignmentStatus(current)
    target_state = AssignmentStatus(target)
    allowed = _VALID_TRANSITIONS.get(current_state, set())
    if target_state not in allowed:
        raise InvalidStateError(current, target)
