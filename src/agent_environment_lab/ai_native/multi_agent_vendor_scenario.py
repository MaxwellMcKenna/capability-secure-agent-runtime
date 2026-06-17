"""
Multi-agent vendor scenario: simulate a human mission fulfilled by
multiple agent vendors, verifiers, settlement, memory, and reputation.

Models explicit state transitions for inspection/replay/verification.
Requires explicit policy/capability/proof inputs for authority, money,
side effects, memory, and cross-peer communication.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.contract import ContractStore, Contract
from agent_environment_lab.ai_native.agent_port import AgentPort, SignedEnvelope, AgentPortMessage
from agent_environment_lab.ai_native.escrow import EscrowLedger, EscrowHold
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierRun
from agent_environment_lab.ai_native.reputation import ReputationLedger, ReputationRecord
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ScenarioError(Exception):
    """Base exception for multi-agent vendor scenario errors."""
    pass


class InvalidStateTransitionError(ScenarioError):
    """Raised when an invalid state transition is attempted."""
    pass


class CapabilityDeniedError(ScenarioError):
    """Raised when a capability requirement is not met."""
    pass


class InsufficientFundsError(ScenarioError):
    """Raised when buyer (human principal) has insufficient balance."""
    pass


class VendorNotFoundError(ScenarioError):
    """Raised when a vendor ID is unknown."""
    pass


class BidRejectedError(ScenarioError):
    """Raised when a bid does not meet requirements."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ScenarioState(Enum):
    """States of the multi-agent vendor scenario."""
    CREATED = "created"
    BIDDING = "bidding"
    SELECTED = "selected"
    CONTRACTED = "contracted"
    ESCROW_HELD = "escrow_held"
    EXECUTING = "executing"
    PROOF_SUBMITTED = "proof_submitted"
    VERIFIED = "verified"
    SETTLED = "settled"
    COMPLETED = "completed"
    FAILED = "failed"
    DISPUTED = "disputed"
    CANCELLED = "cancelled"


# Legal transitions
_VALID_TRANSITIONS: Dict[ScenarioState, Set[ScenarioState]] = {
    ScenarioState.CREATED: {ScenarioState.BIDDING, ScenarioState.CANCELLED},
    ScenarioState.BIDDING: {ScenarioState.SELECTED, ScenarioState.CANCELLED},
    ScenarioState.SELECTED: {ScenarioState.CONTRACTED, ScenarioState.CANCELLED},
    ScenarioState.CONTRACTED: {ScenarioState.ESCROW_HELD, ScenarioState.CANCELLED},
    ScenarioState.ESCROW_HELD: {ScenarioState.EXECUTING, ScenarioState.CANCELLED, ScenarioState.FAILED},
    ScenarioState.EXECUTING: {ScenarioState.PROOF_SUBMITTED, ScenarioState.FAILED},
    ScenarioState.PROOF_SUBMITTED: {ScenarioState.VERIFIED, ScenarioState.DISPUTED, ScenarioState.FAILED},
    ScenarioState.VERIFIED: {ScenarioState.SETTLED, ScenarioState.DISPUTED},
    ScenarioState.SETTLED: {ScenarioState.COMPLETED},
    ScenarioState.COMPLETED: set(),
    ScenarioState.FAILED: set(),
    ScenarioState.DISPUTED: {ScenarioState.FAILED, ScenarioState.CANCELLED, ScenarioState.SETTLED},
    ScenarioState.CANCELLED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class VendorProfile:
    """Profile of a vendor agent participating in the scenario."""
    vendor_id: str
    capabilities: frozenset[str]
    reputation: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScenarioConfig:
    """Configuration for a multi-agent vendor scenario.

    All authority/money/side effects require explicit inputs.
    """
    scenario_id: str
    human_principal: str                        # The human agent ID
    human_secret: bytes                          # For agent port signing
    intent_id: str                              # Intent ref
    task: str                                   # Mission description
    required_capabilities: frozenset[str]       # Capabilities required by vendor
    budget: int                                 # In fake credit units (smallest unit)
    currency: str = "FCT"
    deadline: str = ""                          # ISO 8601
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Optional overrides
    reputation_bonus: float = 0.1
    reputation_penalty: float = -0.2


@dataclass
class Bid:
    """A bid submitted by a vendor."""
    bid_id: str
    vendor_id: str
    amount: int
    capabilities_proof: Dict[str, Any]  # Evidence of possessing required capabilities
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.bid_id:
            self.bid_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class ScenarioRecord:
    """Runtime state of a scenario."""
    scenario_id: str
    state: str = ScenarioState.CREATED.value
    config: Optional[ScenarioConfig] = None
    vendors: Dict[str, VendorProfile] = field(default_factory=dict)
    bids: Dict[str, Bid] = field(default_factory=dict)
    selected_vendor_id: str = ""
    contract_id: str = ""
    escrow_hold_id: int = 0
    proof_data: Dict[str, Any] = field(default_factory=dict)
    verifier_run: Optional[Dict[str, Any]] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.scenario_id:
            self.scenario_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # Convert config back to dict
        if self.config:
            d["config"] = asdict(self.config)
            # Convert config.required_capabilities to list for JSON
            d["config"]["required_capabilities"] = sorted(self.config.required_capabilities)
        return d


# ---------------------------------------------------------------------------
# Scenario orchestrator
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class MultiAgentVendorScenario:
    """Orchestrates a human mission fulfilled by multiple agent vendors.

    Explicit state machine ensures later waves can inspect/replay/verify.
    Requires explicit policy/capability/proof inputs at each sensitive step.
    """

    def __init__(
        self,
        contract_store: ContractStore,
        agent_port: AgentPort,
        escrow_ledger: EscrowLedger,
        verifier_mesh: VerifierMesh,
        reputation_ledger: ReputationLedger,
        causal_ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._contract_store = contract_store
        self._agent_port = agent_port
        self._escrow_ledger = escrow_ledger
        self._verifier_mesh = verifier_mesh
        self._reputation = reputation_ledger
        self._ledger = causal_ledger

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _require_state(record: ScenarioRecord, expected: ScenarioState) -> None:
        if ScenarioState(record.state) != expected:
            raise InvalidStateTransitionError(
                f"Expected state '{expected.value}', current is '{record.state}'"
            )

    def _transition(self, record: ScenarioRecord, new_state: ScenarioState, reason: str = "") -> None:
        current = ScenarioState(record.state)
        allowed = _VALID_TRANSITIONS.get(current, set())
        if new_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition from '{current.value}' to '{new_state.value}'. "
                f"Allowed: {sorted(s.value for s in allowed)}"
            )
        old = record.state
        record.state = new_state.value
        record.updated_at = _now_iso()
        event = {"from": old, "to": new_state.value, "reason": reason, "timestamp": record.updated_at}
        record.events.append(event)
        if self._ledger is not None:
            self._ledger.append(
                event_type=f"scenario.{new_state.value}",
                actor_id=record.config.human_principal if record.config else "",
                intent_id=record.config.intent_id if record.config else "",
                object_ref=f"scenario/{record.scenario_id}",
                authority_ref=record.config.human_principal if record.config else "",
                evidence=event,
            )

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def create_scenario(self, config: ScenarioConfig) -> ScenarioRecord:
        """Create a new scenario in CREATED state."""
        if config.budget <= 0:
            raise ValueError("Budget must be positive")
        # Register human and vendors in agent port (if not already)
        try:
            self._agent_port.register_agent(config.human_principal, config.human_secret)
        except Exception:
            pass  # already registered is fine for tests
        record = ScenarioRecord(
            scenario_id=config.scenario_id,
            config=config,
        )
        # Register vendors (they are participants)
        # (registration will happen when adding vendors)
        return record

    def add_vendor(self, record: ScenarioRecord, vendor: VendorProfile, secret: bytes) -> None:
        """Add a vendor to the scenario. Must be in CREATED state."""
        self._require_state(record, ScenarioState.CREATED)
        if vendor.vendor_id in record.vendors:
            raise ScenarioError(f"Vendor '{vendor.vendor_id}' already added")
        # Register vendor in agent port
        try:
            self._agent_port.register_agent(vendor.vendor_id, secret)
        except Exception:
            pass
        record.vendors[vendor.vendor_id] = vendor
        # Ensure reputation record exists (initial value)
        try:
            self._reputation.get(vendor.vendor_id)
        except (Exception, KeyError):
            self._reputation.record(vendor.vendor_id, vendor.reputation, "Initial reputation", ref=record.scenario_id)

    # ------------------------------------------------------------------
    # Phase transitions
    # ------------------------------------------------------------------

    def start_bidding(self, record: ScenarioRecord) -> None:
        """Open the bidding phase. Requires CREATED state."""
        self._require_state(record, ScenarioState.CREATED)
        self._transition(record, ScenarioState.BIDDING, "Bidding phase opened")

    def place_bid(
        self,
        record: ScenarioRecord,
        vendor_id: str,
        amount: int,
        capabilities_proof: Dict[str, Any],
    ) -> Bid:
        """A vendor submits a bid. Must be in BIDDING state."""
        self._require_state(record, ScenarioState.BIDDING)
        if vendor_id not in record.vendors:
            raise VendorNotFoundError(f"Vendor '{vendor_id}' not registered")
        vendor = record.vendors[vendor_id]
        # Validate capabilities: the proof must demonstrate each required capability
        missing = [cap for cap in record.config.required_capabilities if cap not in capabilities_proof.get("held", [])]
        if missing:
            raise CapabilityDeniedError(
                f"Vendor '{vendor_id}' missing required capabilities: {missing}"
            )
        bid = Bid(
            vendor_id=vendor_id,
            amount=amount,
            capabilities_proof=capabilities_proof,
        )
        record.bids[bid.bid_id] = bid
        # Record event
        if self._ledger is not None:
            self._ledger.append(
                event_type="scenario.bid_placed",
                actor_id=vendor_id,
                intent_id=record.config.intent_id,
                object_ref=f"bid/{bid.bid_id}",
                authority_ref=record.config.human_principal,
                evidence={"bid_amount": amount, "vendor_id": vendor_id},
            )
        return bid

    def select_vendor(
        self,
        record: ScenarioRecord,
        vendor_id: str,
        authority_proof: Dict[str, Any],  # human's authority to select
    ) -> None:
        """Human principal selects a winning bid. Requires BIDDING state."""
        self._require_state(record, ScenarioState.BIDDING)
        if vendor_id not in record.vendors:
            raise VendorNotFoundError(f"Vendor '{vendor_id}' not registered")
        # Check that vendor has at least one bid (implicitly they must have placed one if selected)
        # For simplicity we allow selection even if no explicit bid, but we could require.
        if not authority_proof.get("granted", False):
            raise ScenarioError("Human authority proof required for vendor selection")
        record.selected_vendor_id = vendor_id
        self._transition(record, ScenarioState.SELECTED, f"Vendor {vendor_id} selected")

    def create_contract(
        self,
        record: ScenarioRecord,
        contract_details: Dict[str, Any],
        contract_proof: Dict[str, Any],  # e.g., digital signature
    ) -> str:
        """Create a contract between human and selected vendor. Requires SELECTED state."""
        self._require_state(record, ScenarioState.SELECTED)
        if not record.selected_vendor_id:
            raise ScenarioError("No vendor selected")
        if not contract_proof.get("valid", False):
            raise ScenarioError("Contract proof required")
        contract = self._contract_store.create_draft(
            requester_id=record.config.human_principal,
            provider_id=record.selected_vendor_id,
            task=record.config.task,
            price=record.config.budget,  # budget is total; could be negotiable
            currency=record.config.currency,
            authority_grant_id="scenario_authority",
            verifier="embedded",  # will use verifier mesh later
            deadline=record.config.deadline,
            metadata=contract_details,
        )
        record.contract_id = contract.contract_id
        self._contract_store.offer(record.contract_id)
        self._contract_store.accept(record.contract_id)
        self._transition(record, ScenarioState.CONTRACTED, "Contract created, offered, accepted")

        if self._ledger is not None:
            self._ledger.append(
                event_type="scenario.contract_created",
                actor_id=record.config.human_principal,
                intent_id=record.config.intent_id,
                object_ref=f"contract/{record.contract_id}",
                authority_ref=record.config.human_principal,
                evidence={"provider": record.selected_vendor_id},
            )
        return record.contract_id

    def hold_escrow(
        self,
        record: ScenarioRecord,
        fund_proof: Dict[str, Any],  # proof that human has enough balance
    ) -> EscrowHold:
        """Place escrow hold from human to vendor. Requires CONTRACTED state."""
        self._require_state(record, ScenarioState.CONTRACTED)
        # Ensure human has account with sufficient balance
        try:
            balance = self._escrow_ledger.balance(record.config.human_principal)
        except ValueError:
            # Create account with budget
            self._escrow_ledger.create_account(record.config.human_principal, record.config.budget)
            balance = record.config.budget
        if balance < record.config.budget:
            raise InsufficientFundsError(
                f"Human '{record.config.human_principal}' has balance {balance}, need {record.config.budget}"
            )
        if not fund_proof.get("sufficient", False):
            raise ScenarioError("Fund proof required")
        # Create vendor account if needed
        try:
            self._escrow_ledger.balance(record.selected_vendor_id)
        except ValueError:
            self._escrow_ledger.create_account(record.selected_vendor_id, 0)
        hold = self._escrow_ledger.hold(
            buyer=record.config.human_principal,
            seller=record.selected_vendor_id,
            amount=record.config.budget,
            ref=f"contract:{record.contract_id}",
        )
        record.escrow_hold_id = hold.hold_id
        self._transition(record, ScenarioState.ESCROW_HELD, f"Escrow held, hold_id={hold.hold_id}")

        if self._ledger is not None:
            self._ledger.append(
                event_type="scenario.escrow_held",
                actor_id=record.config.human_principal,
                intent_id=record.config.intent_id,
                object_ref=f"escrow_hold/{hold.hold_id}",
                authority_ref=record.config.human_principal,
                evidence={"amount": record.config.budget},
            )
        return hold

    def execute_work(
        self,
        record: ScenarioRecord,
        execution_proof: Dict[str, Any],  # vendor's proof of capability to execute
    ) -> None:
        """Simulate work execution by selected vendor. Requires ESCROW_HELD state."""
        self._require_state(record, ScenarioState.ESCROW_HELD)
        if not execution_proof.get("executable", False):
            raise CapabilityDeniedError("Vendor must provide execution capability proof")
        self._transition(record, ScenarioState.EXECUTING, "Work execution simulated")

    def submit_proof(
        self,
        record: ScenarioRecord,
        proof_data: Dict[str, Any],
        submitter_id: str,
    ) -> None:
        """Vendor submits a proof of work completed. Requires EXECUTING state."""
        self._require_state(record, ScenarioState.EXECUTING)
        if submitter_id != record.selected_vendor_id:
            raise ScenarioError("Only selected vendor can submit proof")
        record.proof_data = proof_data
        self._transition(record, ScenarioState.PROOF_SUBMITTED, "Proof of work submitted")

    def verify_proof(
        self,
        record: ScenarioRecord,
        verifier_id: str,
        verifier_proof: Dict[str, Any] = None,
    ) -> VerifierRun:
        """Verify the submitted proof using VerifierMesh. Requires PROOF_SUBMITTED state."""
        self._require_state(record, ScenarioState.PROOF_SUBMITTED)
        if verifier_proof is not None and not verifier_proof.get("authorized", True):
            raise ScenarioError("Verifier not authorized")
        try:
            run = self._verifier_mesh.run(verifier_id, input_data=json.dumps(record.proof_data))
        except Exception as e:
            run = VerifierRun(
                verifier_id=verifier_id,
                stdout="",
                stderr=str(e),
                passed=False,
                duration=0.0,
            )
        record.verifier_run = asdict(run)
        if run.passed:
            self._transition(record, ScenarioState.VERIFIED, "Proof verified")
        else:
            self._transition(record, ScenarioState.FAILED, "Proof verification failed")

        if self._ledger is not None:
            self._ledger.append(
                event_type="scenario.verification",
                actor_id="verifier",
                intent_id=record.config.intent_id,
                object_ref=f"verifier_run/{run.run_id}",
                authority_ref=verifier_id,
                evidence=asdict(run),
                passed=run.passed,
            )
        return run

    def settle(
        self,
        record: ScenarioRecord,
        settlement_proof: Dict[str, Any],
    ) -> None:
        """Settle the contract: release escrow, update reputation. Requires VERIFIED state."""
        self._require_state(record, ScenarioState.VERIFIED)
        if not settlement_proof.get("authorized", False):
            raise ScenarioError("Settlement proof required")
        # Release escrow
        self._escrow_ledger.release(record.escrow_hold_id)
        # Update reputations
        # Human gets small bonus? No, vendors get bonus.
        vendor_id = record.selected_vendor_id
        try:
            old_rep = self._reputation.get(vendor_id)
            new_rep = old_rep.reputation + record.config.reputation_bonus
        except (Exception, KeyError):
            # No previous record, use initial
            vendor = record.vendors[vendor_id]
            new_rep = vendor.reputation + record.config.reputation_bonus
        self._reputation.record(vendor_id, new_rep, "Mission completed successfully", ref=record.scenario_id)
        self._transition(record, ScenarioState.SETTLED, "Escrow released, reputation updated")

    def complete(self, record: ScenarioRecord) -> None:
        """Mark scenario as completed. Requires SETTLED state."""
        self._require_state(record, ScenarioState.SETTLED)
        self._transition(record, ScenarioState.COMPLETED, "Scenario completed")

    def dispute(
        self,
        record: ScenarioRecord,
        dispute_initiator: str,
        dispute_reason: str,
        dispute_proof: Dict[str, Any],
    ) -> None:
        """Raise a dispute. Requires PROOF_SUBMITTED or VERIFIED state."""
        current = ScenarioState(record.state)
        if current not in (ScenarioState.PROOF_SUBMITTED, ScenarioState.VERIFIED):
            raise InvalidStateTransitionError(
                f"Cannot dispute from state '{current.value}'"
            )
        if not dispute_proof.get("valid", False):
            raise ScenarioError("Dispute proof required")
        self._transition(record, ScenarioState.DISPUTED, f"Dispute by {dispute_initiator}: {dispute_reason}")

    def resolve_dispute(
        self,
        record: ScenarioRecord,
        outcome: str,  # 'claimant_wins' or 'respondent_wins' etc.
        resolution_proof: Dict[str, Any],
    ) -> None:
        """Resolve a dispute. Requires DISPUTED state."""
        self._require_state(record, ScenarioState.DISPUTED)
        if not resolution_proof.get("authorized", False):
            raise ScenarioError("Resolution proof required")
        # If outcome is to pay vendor, we settle; otherwise fail or cancel
        if outcome == "claimant_wins":
            self._transition(record, ScenarioState.CANCELLED, "Dispute resolved in favor of claimant; scenario cancelled")
            # Refund escrow if still held
            try:
                self._escrow_ledger.refund(record.escrow_hold_id)
            except Exception:
                pass
        elif outcome == "respondent_wins":
            # proceed to settle as if verified
            self._transition(record, ScenarioState.SETTLED, "Dispute resolved in favor of respondent; proceeding to settlement")
            try:
                self._escrow_ledger.release(record.escrow_hold_id)
            except Exception:
                pass
        else:
            self._transition(record, ScenarioState.CANCELLED, f"Dispute resolved with outcome {outcome}; scenario cancelled")

    def cancel_scenario(
        self,
        record: ScenarioRecord,
        cancel_proof: Dict[str, Any],
    ) -> None:
        """Cancel scenario at any cancellable state. Requires appropriate authorization."""
        if not cancel_proof.get("authorized", False):
            raise ScenarioError("Cancel proof required")
        current = ScenarioState(record.state)
        if ScenarioState.CANCELLED in _VALID_TRANSITIONS.get(current, set()):
            # Refund escrow if needed
            if current in (ScenarioState.ESCROW_HELD, ScenarioState.EXECUTING, ScenarioState.PROOF_SUBMITTED):
                try:
                    self._escrow_ledger.refund(record.escrow_hold_id)
                except Exception:
                    pass
            self._transition(record, ScenarioState.CANCELLED, "Scenario cancelled")
        else:
            raise InvalidStateTransitionError(f"Cannot cancel from state '{current.value}'")

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def record_to_dict(self, record: ScenarioRecord) -> Dict[str, Any]:
        return record.to_dict()

    @staticmethod
    def record_from_dict(data: Dict[str, Any]) -> ScenarioRecord:
        # Reconstruct config
        config_dict = data.get("config")
        config = None
        if config_dict:
            config = ScenarioConfig(
                scenario_id=config_dict["scenario_id"],
                human_principal=config_dict["human_principal"],
                human_secret=config_dict.get("human_secret", b""),
                intent_id=config_dict["intent_id"],
                task=config_dict["task"],
                required_capabilities=frozenset(config_dict.get("required_capabilities", [])),
                budget=config_dict["budget"],
                currency=config_dict.get("currency", "FCT"),
                deadline=config_dict.get("deadline", ""),
                metadata=config_dict.get("metadata", {}),
                reputation_bonus=config_dict.get("reputation_bonus", 0.1),
                reputation_penalty=config_dict.get("reputation_penalty", -0.2),
            )
        # Reconstruct vendors
        vendors: Dict[str, VendorProfile] = {}
        for vid, vdict in data.get("vendors", {}).items():
            vendors[vid] = VendorProfile(
                vendor_id=vid,
                capabilities=frozenset(vdict.get("capabilities", [])),
                reputation=vdict.get("reputation", 0.0),
                metadata=vdict.get("metadata", {}),
            )
        # Reconstruct bids
        bids: Dict[str, Bid] = {}
        for bid_id, bdict in data.get("bids", {}).items():
            bids[bid_id] = Bid(
                bid_id=bid_id,
                vendor_id=bdict["vendor_id"],
                amount=bdict["amount"],
                capabilities_proof=bdict["capabilities_proof"],
                timestamp=bdict.get("timestamp", ""),
            )
        record = ScenarioRecord(
            scenario_id=data["scenario_id"],
            state=data.get("state", ScenarioState.CREATED.value),
            config=config,
            vendors=vendors,
            bids=bids,
            selected_vendor_id=data.get("selected_vendor_id", ""),
            contract_id=data.get("contract_id", ""),
            escrow_hold_id=data.get("escrow_hold_id", 0),
            proof_data=data.get("proof_data", {}),
            verifier_run=data.get("verifier_run"),
            events=data.get("events", []),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )
        return record

    @staticmethod
    def scenario_from_json(json_str: str) -> ScenarioRecord:
        data = json.loads(json_str)
        return MultiAgentVendorScenario.record_from_dict(data)

    @staticmethod
    def scenario_to_json(record: ScenarioRecord) -> str:
        return json.dumps(record.to_dict(), indent=2, default=str)
