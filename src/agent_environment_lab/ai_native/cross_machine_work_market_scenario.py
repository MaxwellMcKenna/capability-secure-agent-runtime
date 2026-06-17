"""Cross-machine work market scenario.

Simulates agents buying, selling, verifying, settling, disputing,
and learning from work across peers.

Models explicit state transitions for later inspection, replay, or
verification.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from .dispute import DisputeCase, DisputeResolver
from .escrow import Account, EscrowHold, EscrowLedger
from .market import AgentMarket, MarketBid, MarketListing
from .reputation import ReputationLedger, ReputationRecord
from .verifier_mesh import VerifierMesh, VerifierRun, VerifierSpec


# ---------------------------------------------------------------------------
# Scenario state enumeration
# ---------------------------------------------------------------------------

class ScenarioState(Enum):
    CREATED = "created"
    LISTING_ACTIVE = "listing_active"
    BID_PLACED = "bid_placed"
    BID_ACCEPTED = "bid_accepted"
    ESCROW_FUNDED = "escrow_funded"
    WORK_SUBMITTED = "work_submitted"
    VERIFICATION_PASSED = "verification_passed"
    VERIFICATION_FAILED = "verification_failed"
    SETTLED = "settled"
    DISPUTED = "disputed"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


# Valid transitions
_VALID_TRANSITIONS: Dict[ScenarioState, set[ScenarioState]] = {
    ScenarioState.CREATED: {ScenarioState.LISTING_ACTIVE},
    ScenarioState.LISTING_ACTIVE: {ScenarioState.BID_PLACED, ScenarioState.CANCELLED},
    ScenarioState.BID_PLACED: {ScenarioState.BID_ACCEPTED, ScenarioState.CANCELLED},
    ScenarioState.BID_ACCEPTED: {ScenarioState.ESCROW_FUNDED, ScenarioState.CANCELLED},
    ScenarioState.ESCROW_FUNDED: {ScenarioState.WORK_SUBMITTED, ScenarioState.CANCELLED},
    ScenarioState.WORK_SUBMITTED: {ScenarioState.VERIFICATION_PASSED, ScenarioState.VERIFICATION_FAILED},
    ScenarioState.VERIFICATION_PASSED: {ScenarioState.SETTLED},
    ScenarioState.VERIFICATION_FAILED: {ScenarioState.DISPUTED, ScenarioState.SETTLED},
    ScenarioState.SETTLED: {ScenarioState.COMPLETED},
    ScenarioState.DISPUTED: {ScenarioState.COMPLETED},
    ScenarioState.COMPLETED: set(),
    ScenarioState.CANCELLED: set(),
}


# ---------------------------------------------------------------------------
# Event dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScenarioEvent:
    event_type: str
    timestamp: str
    payload: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# WorkMarketScenario
# ---------------------------------------------------------------------------

@dataclass
class WorkMarketScenario:
    scenario_id: str
    buyer_id: str
    task_description: str
    price: float
    currency: str = "FCT"
    state: ScenarioState = ScenarioState.CREATED
    listing_id: Optional[str] = None
    bid_id: Optional[str] = None
    seller_id: Optional[str] = None
    escrow_hold_id: Optional[str] = None
    verifier_id: Optional[str] = None
    proof_data: Optional[Dict[str, Any]] = None
    dispute_case_id: Optional[str] = None
    events: List[ScenarioEvent] = field(default_factory=list)

    def _transition(self, new_state: ScenarioState) -> None:
        allowed = _VALID_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise ValueError(
                f"Cannot transition from {self.state.value} to {new_state.value}"
            )
        self.state = new_state

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "buyer_id": self.buyer_id,
            "task_description": self.task_description,
            "price": self.price,
            "currency": self.currency,
            "state": self.state.value,
            "listing_id": self.listing_id,
            "bid_id": self.bid_id,
            "seller_id": self.seller_id,
            "escrow_hold_id": self.escrow_hold_id,
            "verifier_id": self.verifier_id,
            "proof_data": self.proof_data,
            "dispute_case_id": self.dispute_case_id,
            "events": [
                {
                    "event_type": e.event_type,
                    "timestamp": e.timestamp,
                    "payload": e.payload,
                }
                for e in self.events
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "WorkMarketScenario":
        events = [
            ScenarioEvent(e["event_type"], e["timestamp"], e["payload"])
            for e in data.get("events", [])
        ]
        return cls(
            scenario_id=data["scenario_id"],
            buyer_id=data["buyer_id"],
            task_description=data["task_description"],
            price=data.get("price", 0.0),
            currency=data.get("currency", "FCT"),
            state=ScenarioState(data["state"]),
            listing_id=data.get("listing_id"),
            bid_id=data.get("bid_id"),
            seller_id=data.get("seller_id"),
            escrow_hold_id=data.get("escrow_hold_id"),
            verifier_id=data.get("verifier_id"),
            proof_data=data.get("proof_data"),
            dispute_case_id=data.get("dispute_case_id"),
            events=events,
        )


# ---------------------------------------------------------------------------
# Scenario runner
# ---------------------------------------------------------------------------

class CrossMachineWorkMarketRunner:
    """Orchestrates the cross-machine work market scenario using concrete services."""

    def __init__(
        self,
        market: AgentMarket,
        escrow: EscrowLedger,
        verifier_mesh: VerifierMesh,
        dispute_resolver: DisputeResolver,
        reputation: ReputationLedger,
    ) -> None:
        self._market = market
        self._escrow = escrow
        self._verifier_mesh = verifier_mesh
        self._dispute = dispute_resolver
        self._reputation = reputation
        # Internal registry mapping task descriptions to verifier_ids
        self._verifier_specs: Dict[str, str] = {}

    def setup_accounts(self, buyer_id: str, seller_id: str, initial_funds: float) -> None:
        """Create buyer and seller accounts with initial funds."""
        self._escrow.deposit(buyer_id, initial_funds, "FCT")
        self._escrow.deposit(seller_id, 0.0, "FCT")

    def register_verifier(self, task_description: str, spec: VerifierSpec) -> str:
        """Register a verifier for a task description."""
        verifier_id = self._verifier_mesh.register(spec)
        self._verifier_specs[task_description] = verifier_id
        return verifier_id

    def start_scenario(
        self,
        buyer_id: str,
        task_description: str,
        price: float,
        currency: str = "FCT",
    ) -> WorkMarketScenario:
        scenario_id = str(uuid.uuid4())
        return WorkMarketScenario(
            scenario_id=scenario_id,
            buyer_id=buyer_id,
            task_description=task_description,
            price=price,
            currency=currency,
        )

    def create_listing(self, scenario: WorkMarketScenario) -> WorkMarketScenario:
        """Create a market listing for the task."""
        scenario._transition(ScenarioState.LISTING_ACTIVE)
        listing = self._market.create_listing(
            seller_id=scenario.buyer_id,
            affordance_name=scenario.task_description,
            description=scenario.task_description,
            price=scenario.price,
            currency=scenario.currency,
            required_capabilities=[],
            verifier="",
        )
        scenario.listing_id = listing.listing_id
        scenario.events.append(
            ScenarioEvent("listing_created", "", {"listing_id": listing.listing_id})
        )
        return scenario

    def place_bid(self, scenario: WorkMarketScenario, seller_id: str) -> WorkMarketScenario:
        """A seller places a bid on the listing."""
        if scenario.state != ScenarioState.LISTING_ACTIVE:
            raise ValueError("Listing must be active to place bid")
        scenario._transition(ScenarioState.BID_PLACED)
        bid = self._market.place_bid(
            listing_id=scenario.listing_id,
            buyer_id=seller_id,
        )
        scenario.bid_id = bid.bid_id
        scenario.seller_id = seller_id
        scenario.events.append(
            ScenarioEvent("bid_placed", "", {"bid_id": bid.bid_id, "seller_id": seller_id})
        )
        return scenario

    def accept_bid(self, scenario: WorkMarketScenario) -> WorkMarketScenario:
        """Buyer accepts the bid, locking the seller."""
        if scenario.state != ScenarioState.BID_PLACED:
            raise ValueError("Must be in bid_placed state")
        self._market.accept_bid(scenario.bid_id)
        scenario._transition(ScenarioState.BID_ACCEPTED)
        scenario.events.append(
            ScenarioEvent("bid_accepted", "", {"bid_id": scenario.bid_id})
        )
        return scenario

    def fund_escrow(self, scenario: WorkMarketScenario) -> WorkMarketScenario:
        """Buyer deposits the price into escrow."""
        if scenario.state != ScenarioState.BID_ACCEPTED:
            raise ValueError("Must be in bid_accepted state")
        hold = self._escrow.create_hold(
            buyer_id=scenario.buyer_id,
            seller_id=scenario.seller_id,
            amount=scenario.price,
            currency=scenario.currency,
            description=f"Work market: {scenario.task_description}",
        )
        scenario.escrow_hold_id = hold.hold_id
        scenario._transition(ScenarioState.ESCROW_FUNDED)
        scenario.events.append(
            ScenarioEvent(
                "escrow_funded",
                "",
                {"hold_id": hold.hold_id, "amount": scenario.price},
            )
        )
        return scenario

    def submit_work(self, scenario: WorkMarketScenario, proof_data: Dict[str, Any]) -> WorkMarketScenario:
        """Seller submits work with proof."""
        if scenario.state != ScenarioState.ESCROW_FUNDED:
            raise ValueError("Must be in escrow_funded state")
        scenario.proof_data = proof_data
        scenario._transition(ScenarioState.WORK_SUBMITTED)
        scenario.events.append(
            ScenarioEvent("work_submitted", "", {"proof": proof_data})
        )
        return scenario

    def verify_work(self, scenario: WorkMarketScenario) -> WorkMarketScenario:
        """Run verifier (if registered) on the submitted proof."""
        if scenario.state != ScenarioState.WORK_SUBMITTED:
            raise ValueError("Must be in work_submitted state")
        verifier_id = self._verifier_specs.get(scenario.task_description)
        if verifier_id is None:
            passed = True
            result_info = {"result": "no verifier, auto-pass"}
        else:
            run_result = self._verifier_mesh.run(verifier_id)
            passed = run_result.passed
            result_info = {
                "stdout": run_result.stdout,
                "stderr": run_result.stderr,
                "returncode": run_result.returncode,
            }

        if passed:
            scenario._transition(ScenarioState.VERIFICATION_PASSED)
        else:
            scenario._transition(ScenarioState.VERIFICATION_FAILED)
        scenario.events.append(
            ScenarioEvent("work_verified", "", {"passed": passed, "info": result_info})
        )
        return scenario

    def settle(self, scenario: WorkMarketScenario) -> WorkMarketScenario:
        """Release payment to seller if verification passed, else refund buyer."""
        if scenario.state == ScenarioState.VERIFICATION_PASSED:
            self._escrow.release(scenario.escrow_hold_id)
            scenario._transition(ScenarioState.SETTLED)
            scenario.events.append(
                ScenarioEvent("settled", "", {"status": "released"})
            )
        elif scenario.state == ScenarioState.VERIFICATION_FAILED:
            self._escrow.refund(scenario.escrow_hold_id)
            scenario._transition(ScenarioState.SETTLED)
            scenario.events.append(
                ScenarioEvent("settled", "", {"status": "refunded"})
            )
        else:
            raise ValueError(f"Cannot settle from state {scenario.state.value}")
        scenario._transition(ScenarioState.COMPLETED)
        return scenario

    def dispute(self, scenario: WorkMarketScenario, reason: str) -> WorkMarketScenario:
        """Initiate a dispute on verification failure."""
        if scenario.state != ScenarioState.VERIFICATION_FAILED:
            raise ValueError("Can only dispute after verification failure")
        dispute_case = self._dispute.create_case(
            initiator_id=scenario.buyer_id,
            contract_ref=scenario.scenario_id,
            evidence=scenario.proof_data or {},
            description=f"Dispute on task: {scenario.task_description}. Reason: {reason}",
        )
        scenario.dispute_case_id = dispute_case.case_id
        scenario._transition(ScenarioState.DISPUTED)
        scenario.events.append(
            ScenarioEvent(
                "dispute_opened",
                "",
                {"case_id": dispute_case.case_id, "reason": reason},
            )
        )
        return scenario

    def resolve_dispute(
        self,
        scenario: WorkMarketScenario,
        outcome: str,
        resolution_evidence: Dict[str, Any],
    ) -> WorkMarketScenario:
        """Resolve a dispute and finalize escrow."""
        if scenario.state != ScenarioState.DISPUTED:
            raise ValueError("Must be in disputed state")
        self._dispute.resolve(scenario.dispute_case_id, outcome, resolution_evidence)
        if outcome == "release":
            self._escrow.release(scenario.escrow_hold_id)
        else:
            self._escrow.refund(scenario.escrow_hold_id)
        scenario._transition(ScenarioState.COMPLETED)
        scenario.events.append(
            ScenarioEvent("dispute_resolved", "", {"outcome": outcome})
        )
        return scenario

    def learn(self, scenario: WorkMarketScenario) -> None:
        """Update reputation of participants based on scenario outcome."""
        if scenario.state not in (ScenarioState.COMPLETED, ScenarioState.CANCELLED):
            raise ValueError("Can only learn after completion")
        settled_event = next(
            (e for e in scenario.events if e.event_type == "settled"), None
        )
        if settled_event and settled_event.payload.get("status") == "released":
            self._reputation.record(
                scenario.buyer_id,
                "work_buy",
                0.5,
                evidence=f"Task: {scenario.task_description}",
            )
            self._reputation.record(
                scenario.seller_id,
                "work_sell",
                1.0,
                evidence=f"Task: {scenario.task_description}",
            )
        else:
            self._reputation.record(
                scenario.seller_id,
                "work_fail",
                -1.0,
                evidence=f"Task: {scenario.task_description}",
            )
            self._reputation.record(
                scenario.buyer_id,
                "work_buy",
                0.0,
                evidence=f"Task: {scenario.task_description}",
            )

    def cancel(
        self, scenario: WorkMarketScenario, reason: str = ""
    ) -> WorkMarketScenario:
        """Cancel scenario before completion."""
        if scenario.state in (ScenarioState.COMPLETED, ScenarioState.CANCELLED):
            raise ValueError("Already final")
        scenario._transition(ScenarioState.CANCELLED)
        scenario.events.append(ScenarioEvent("cancelled", "", {"reason": reason}))
        return scenario
