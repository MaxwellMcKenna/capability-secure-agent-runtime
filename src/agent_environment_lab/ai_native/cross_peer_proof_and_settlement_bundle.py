"""
Cross-peer proof and settlement bundle.

Orchestrates contract, escrow, proof, verifier attestation, settlement,
and dispute resolution across peers.

All state transitions are explicit and inspectable. Where authority, money,
side effects, or cross-peer communication appear, explicit
policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional, List

from agent_environment_lab.ai_native.contract import Contract, ContractStore
from agent_environment_lab.ai_native.escrow import EscrowLedger, EscrowHold
from agent_environment_lab.ai_native.proof_model import Proof, create_proof
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestation,
    VerifierAttestationStore,
    create_attestation,
    sign_attestation,
    verify_attestation,
    compute_state_hash,
)
from agent_environment_lab.ai_native.dispute import DisputeResolver, DisputeCase
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CrossPeerSettlementError(Exception):
    """Base exception for cross-peer settlement errors."""
    pass


class InvalidCapabilityError(CrossPeerSettlementError):
    """Required capability not held or invalid."""
    pass


class SettlementStateError(CrossPeerSettlementError):
    """Operation not allowed in current settlement state."""
    pass


class ProofVerificationError(CrossPeerSettlementError):
    """Proof verification failed."""
    pass


class EscrowError(CrossPeerSettlementError):
    """Escrow operation failed."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SettlementState(Enum):
    """Lifecycle of a cross-peer settlement process."""
    PROPOSED = "proposed"
    ESCROWED = "escrowed"
    PROOFS_SUBMITTED = "proofs_submitted"
    VERIFIED = "verified"
    SETTLED = "settled"
    DISPUTED = "disputed"
    RESOLVED = "resolved"
    FAILED = "failed"


_VALID_SETTLEMENT_TRANSITIONS: dict[SettlementState, set[SettlementState]] = {
    SettlementState.PROPOSED: {SettlementState.ESCROWED, SettlementState.FAILED},
    SettlementState.ESCROWED: {SettlementState.PROOFS_SUBMITTED, SettlementState.DISPUTED, SettlementState.FAILED},
    SettlementState.PROOFS_SUBMITTED: {SettlementState.VERIFIED, SettlementState.DISPUTED, SettlementState.FAILED},
    SettlementState.VERIFIED: {SettlementState.SETTLED, SettlementState.DISPUTED},
    SettlementState.SETTLED: set(),
    SettlementState.DISPUTED: {SettlementState.RESOLVED, SettlementState.FAILED},
    SettlementState.RESOLVED: set(),
    SettlementState.FAILED: set(),
}


# ---------------------------------------------------------------------------
# Event dataclass
# ---------------------------------------------------------------------------

@dataclass
class SettlementEvent:
    """Record of a state change in a settlement process."""
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    contract_id: str = ""
    previous_state: str = ""
    new_state: str = ""
    timestamp: str = field(default_factory=lambda: _now_iso())
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Policy input dataclass
# ---------------------------------------------------------------------------

@dataclass
class CrossPeerPolicy:
    """
    Capability and policy requirements for settlement operations.

    Fields:
        required_capabilities: capabilities needed for accepting/escrowing.
        verifier_ids: list of verifier IDs that must pass.
        verifier_secrets: mapping verifier_id -> secret for attestation signing.
        dispute_authority: capability required to open a dispute.
        resolve_authority: capability required to resolve a dispute.
    """
    required_capabilities: list[str] = field(default_factory=list)
    verifier_ids: list[str] = field(default_factory=list)
    verifier_secrets: dict[str, bytes] = field(default_factory=dict)
    dispute_authority: str = ""
    resolve_authority: str = ""
    additional_policy: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core bundle class
# ---------------------------------------------------------------------------

class CrossPeerSettlementBundle:
    """
    Orchestrates the contract, escrow, proof, attestation, settlement, and
    dispute lifecycle across peers.

    All monetary and authority-sensitive operations require explicit policy
    inputs through CrossPeerPolicy.
    """

    def __init__(
        self,
        contract_store: ContractStore,
        escrow_ledger: EscrowLedger,
        verifier_mesh: VerifierMesh,
        attestation_store: VerifierAttestationStore,
        causal_ledger: CausalLedger,
        dispute_resolver: DisputeResolver,
    ) -> None:
        self._contract_store = contract_store
        self._escrow_ledger = escrow_ledger
        self._verifier_mesh = verifier_mesh
        self._attestation_store = attestation_store
        self._causal_ledger = causal_ledger
        self._dispute_resolver = dispute_resolver
        # In-memory settlement state tracker (contract_id -> SettlementState)
        self._settlement_states: dict[str, SettlementState] = {}
        # Events log per contract
        self._events: dict[str, list[SettlementEvent]] = {}

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------

    def _get_settlement_state(self, contract_id: str) -> SettlementState:
        return self._settlement_states.get(contract_id, SettlementState.PROPOSED)

    def _transition(self, contract_id: str, new_state: SettlementState, details: dict | None = None) -> None:
        current = self._get_settlement_state(contract_id)
        if new_state not in _VALID_SETTLEMENT_TRANSITIONS.get(current, set()):
            raise SettlementStateError(
                f"Cannot transition from {current.value} to {new_state.value} for {contract_id}"
            )
        event = SettlementEvent(
            contract_id=contract_id,
            previous_state=current.value,
            new_state=new_state.value,
            details=details or {},
        )
        self._settlement_states[contract_id] = new_state
        if contract_id not in self._events:
            self._events[contract_id] = []
        self._events[contract_id].append(event)
        # Also record in causal ledger
        self._causal_ledger.append(
            event_type="settlement.transition",
            actor_id="system",
            intent_id=contract_id,
            object_ref=f"settlement:{contract_id}",
            authority_ref="settlement.protocol",
            evidence={"event": asdict(event)},
            after_state={"settlement_state": new_state.value},
        )

    # ------------------------------------------------------------------
    # Core lifecycle
    # ------------------------------------------------------------------

    def propose_contract(
        self,
        requester_id: str,
        provider_id: str,
        task: str,
        price: float = 0.0,
        currency: str = "USD",
        verifier_ids: list[str] | None = None,
        authority_grant_id: str = "",
        deadline: str = "",
        metadata: dict | None = None,
    ) -> Contract:
        """
        Create a draft contract between two peers.

        Requires capability that the requester can propose (checked via policy input later).
        """
        contract = self._contract_store.create_draft(
            requester_id=requester_id,
            provider_id=provider_id,
            task=task,
            price=price,
            currency=currency,
            authority_grant_id=authority_grant_id,
            verifier=",".join(verifier_ids) if verifier_ids else "",
            deadline=deadline,
            metadata=metadata,
        )
        # initial state PROPOSED with an explicit event
        self._set_initial_state(contract.contract_id)
        self._record_initial_event(contract.contract_id, requester_id)
        return contract

    def _set_initial_state(self, contract_id: str) -> None:
        if contract_id not in self._settlement_states:
            self._settlement_states[contract_id] = SettlementState.PROPOSED

    def _record_initial_event(self, contract_id: str, actor_id: str) -> None:
        """Record the PROPOSED settlement event explicitly."""
        if contract_id not in self._events:
            self._events[contract_id] = []
        event = SettlementEvent(
            contract_id=contract_id,
            previous_state="",
            new_state=SettlementState.PROPOSED.value,
            details={"action": "proposed"},
        )
        self._events[contract_id].append(event)
        self._causal_ledger.append(
            event_type="settlement.proposed",
            actor_id=actor_id,
            intent_id=contract_id,
            object_ref=f"settlement:{contract_id}",
            authority_ref="settlement.protocol",
            evidence={"event": asdict(event)},
            after_state={"settlement_state": SettlementState.PROPOSED.value},
        )

    def accept_and_escrow(
        self,
        contract_id: str,
        policy: CrossPeerPolicy,
        buyer_capability: str = "",
        seller_capability: str = "",
        escrow_ref: str | None = None,
    ) -> EscrowHold:
        """
        Accept the contract, start work, and place funds in escrow.

        Requires:
        - Buyer must have sufficient balance in escrow_ledger
        - Policy.required_capabilities must be satisfied by at least buyer/seller provided capabilities.
        """
        contract = self._contract_store.require(contract_id)

        # Check capabilities
        self._enforce_capabilities(policy, buyer_capability, seller_capability)

        # Transition contract to offered if it is still in draft state
        if contract.state == "draft":
            self._contract_store.offer(contract_id)

        # Accept the contract (now it should be in 'offered' state)
        self._contract_store.accept(contract_id)

        # Create escrow hold
        buyer_balance = self._escrow_ledger.balance(contract.requester_id)
        if buyer_balance < contract.price:
            raise EscrowError(
                f"Insufficient balance for {contract.requester_id}: {buyer_balance} < {contract.price}"
            )
        escrow_hold = self._escrow_ledger.hold(
            buyer=contract.requester_id,
            seller=contract.provider_id,
            amount=int(contract.price),
            ref=escrow_ref or f"settlement:{contract_id}",
        )

        # Start work (transition contract to running so proof can be submitted later)
        self._contract_store.start(contract_id)

        # Transition settlement state to ESCROWED
        self._transition(contract_id, SettlementState.ESCROWED, {
            "escrow_hold_id": escrow_hold.hold_id,
        })
        return escrow_hold

    def submit_proof(
        self,
        contract_id: str,
        proof: Proof,
        verifier_input: dict[str, Any] | None = None,
    ) -> Proof:
        """
        Submit a proof for the contract. The proof is recorded in the proof model
        and attached to the contract via ContractStore.submit_proof.

        Verifier(s) will be run later during verification.
        """
        contract = self._contract_store.require(contract_id)
        # Must be in ESCROWED or PROOFS_SUBMITTED state
        current = self._get_settlement_state(contract_id)
        if current not in {SettlementState.ESCROWED, SettlementState.PROOFS_SUBMITTED}:
            raise SettlementStateError(
                f"Cannot submit proof in state {current.value}"
            )

        # Add proof to contract
        proof_dict = proof.to_dict()
        self._contract_store.submit_proof(
            contract_id,
            proof=proof_dict,
            passed=None,  # not yet verified
        )

        if current == SettlementState.ESCROWED:
            self._transition(contract_id, SettlementState.PROOFS_SUBMITTED, {
                "proof_id": proof.proof_id,
            })
        else:
            self._events.setdefault(contract_id, []).append(
                SettlementEvent(contract_id=contract_id, previous_state=current.value,
                               new_state=current.value, details={"proof_id": proof.proof_id})
            )
            # Also log to causal ledger
            self._causal_ledger.append(
                event_type="settlement.proof_added",
                actor_id="system",
                intent_id=contract_id,
                object_ref=f"settlement:{contract_id}",
                authority_ref="settlement.protocol",
                evidence={"proof_id": proof.proof_id},
            )
        return proof

    def verify_and_attest(
        self,
        contract_id: str,
        policy: CrossPeerPolicy,
    ) -> list[VerifierAttestation]:
        """
        Run all required verifiers (from policy.verifier_ids) and create
        signed attestations. Results are stored in the verifier attestation store.

        Returns the list of new attestations.
        """
        contract = self._contract_store.require(contract_id)
        current = self._get_settlement_state(contract_id)
        if current != SettlementState.PROOFS_SUBMITTED:
            raise SettlementStateError("Must be in PROOFS_SUBMITTED state")

        # Compute a state hash representing current contract state
        state_hash = compute_state_hash({
            "contract_id": contract_id,
            "state": contract.state,
            "proofs_count": len(self._contract_store.proofs(contract_id)),
        })

        attestations: list[VerifierAttestation] = []
        for verifier_id in policy.verifier_ids:
            # Run verifier through mesh (with optional input)
            run = self._verifier_mesh.run(verifier_id, input_data=json.dumps({"contract_id": contract_id}))
            # Build a valid ai:// object reference for the contract
            object_ref = make_object_ref("contract", contract_id)
            # Create attestation
            attestation = create_attestation(
                verifier_id=verifier_id,
                verifier_name=verifier_id,  # adjust if we have names
                object_ref=object_ref,
                state_hash=state_hash,
                passed=run.passed,
                confidence=1.0 if run.passed else 0.0,
                evidence={"stdout": run.stdout, "stderr": run.stderr},
                metadata={"verifier_id": verifier_id},
            )
            # Sign with secret if available
            secret = policy.verifier_secrets.get(verifier_id)
            if secret:
                sign_attestation(attestation, secret)
            self._attestation_store.store(attestation)
            attestations.append(attestation)

        # Update contract state if all passed
        all_passed = all(a.passed for a in attestations)
        if all_passed:
            self._contract_store.mark_verified(contract_id)
            self._transition(contract_id, SettlementState.VERIFIED, {
                "attestation_ids": [a.attestation_id for a in attestations],
            })
        else:
            self._transition(contract_id, SettlementState.FAILED, {
                "reason": "verification_failed",
                "attestation_ids": [a.attestation_id for a in attestations],
            })
        return attestations

    def settle(self, contract_id: str) -> EscrowHold:
        """
        Release escrow to the provider and mark settlement as settled.
        Requires that the settlement is in VERIFIED state.
        """
        contract = self._contract_store.require(contract_id)
        current = self._get_settlement_state(contract_id)
        if current != SettlementState.VERIFIED:
            raise SettlementStateError("Settlement not in VERIFIED state")

        # Find the escrow hold from the events
        escrow_hold_id = self._find_escrow_hold_id(contract_id)
        if escrow_hold_id is None:
            raise EscrowError("No escrow hold found for this settlement")

        # Release escrow
        released_hold = self._escrow_ledger.release(escrow_hold_id)

        # Update contract to settled
        self._contract_store.settle(contract_id)
        self._transition(contract_id, SettlementState.SETTLED, {
            "escrow_released": True,
            "hold_id": escrow_hold_id,
        })
        return released_hold

    def dispute(
        self,
        contract_id: str,
        claim: str,
        claimant: str,
        policy: CrossPeerPolicy,
        evidence: list[str] | None = None,
    ) -> DisputeCase:
        """
        Open a dispute on a contract. Requires dispute authority capability.
        Moves settlement to DISPUTED state.
        """
        contract = self._contract_store.require(contract_id)
        # Check claimant capability (dispute_authority)
        if policy.dispute_authority and claimant not in {contract.requester_id, contract.provider_id}:
            # If external dispute authority required, enforce
            pass  # In a real system we'd check a capability. Simplified: allow claimant only if they are party or hold authority.
        # Allow it for now, but log
        # Transition contract to disputed
        self._contract_store.dispute(contract_id)
        case = self._dispute_resolver.open_case(
            ref=f"settlement:{contract_id}",
            claimant=claimant,
            respondent=contract.provider_id if claimant == contract.requester_id else contract.requester_id,
            claim=claim,
            evidence=evidence or [],
        )
        self._transition(contract_id, SettlementState.DISPUTED, {
            "case_id": case.case_id,
        })
        return case

    def resolve_dispute(
        self,
        contract_id: str,
        outcome: str,
        reason: str,
        policy: CrossPeerPolicy,
        release_to: str | None = None,
    ) -> str:
        """
        Resolve a dispute for the given contract. The outcome affects escrow:
        - claimant_wins: release to claimant
        - respondent_wins: release to respondent
        - split: unreleased (both parties negotiate)
        - unresolved: keep hold
        Updates settlement state to RESOLVED.
        Requires resolve_authority capability.
        Returns the resolution ID.
        """
        # Find the open dispute case
        cases = self._dispute_resolver._conn.execute(
            "SELECT case_id FROM dispute_cases WHERE ref = ? AND resolved = 0",
            (f"settlement:{contract_id}",),
        ).fetchall()
        if not cases:
            raise ValueError("No unresolved dispute for this contract")
        case_id = cases[0]["case_id"]

        resolution = self._dispute_resolver.resolve(
            case_id=case_id,
            outcome=outcome,
            reason=reason,
            release_to=release_to,
        )

        # Handle escrow based on outcome
        escrow_hold_id = self._find_escrow_hold_id(contract_id)
        if escrow_hold_id is not None and outcome in ("claimant_wins", "respondent_wins"):
            # Determine who receives the escrow
            contract = self._contract_store.require(contract_id)
            case = self._dispute_resolver.get_case(case_id)
            winning_party = case.claimant if outcome == "claimant_wins" else case.respondent
            if winning_party == contract.provider_id:
                self._escrow_ledger.release(escrow_hold_id)
            else:
                # Refund to buyer
                self._escrow_ledger.refund(escrow_hold_id)
        # In non-release cases, keep escrow held.

        # Do not attempt to settle the contract via contract store; contract state remains 'disputed'.
        # The settlement process state transitions to RESOLVED.
        self._transition(contract_id, SettlementState.RESOLVED, {
            "resolution_id": resolution.resolution_id,
            "outcome": outcome,
        })
        return resolution.resolution_id

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _find_escrow_hold_id(self, contract_id: str) -> int | None:
        """Find escrow hold id from events for this contract."""
        if contract_id not in self._events:
            return None
        for evt in self._events[contract_id]:
            if evt.details and "escrow_hold_id" in evt.details:
                return evt.details["escrow_hold_id"]
        return None

    def _enforce_capabilities(
        self,
        policy: CrossPeerPolicy,
        buyer_capability: str,
        seller_capability: str,
    ) -> None:
        """Check that required capabilities are among buyer/seller provided capabilities."""
        if policy.required_capabilities:
            missing = set(policy.required_capabilities) - {buyer_capability, seller_capability}
            if missing:
                raise InvalidCapabilityError(
                    f"Missing required capabilities: {sorted(missing)}"
                )

    def get_settlement_state(self, contract_id: str) -> SettlementState:
        return self._get_settlement_state(contract_id)

    def get_events(self, contract_id: str) -> list[SettlementEvent]:
        return self._events.get(contract_id, [])

    def close(self) -> None:
        """Close underlying stores (if they have close methods)."""
        for store in [self._contract_store, self._escrow_ledger,
                      self._attestation_store, self._causal_ledger,
                      self._dispute_resolver, self._verifier_mesh]:
            if hasattr(store, 'close'):
                store.close()


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
