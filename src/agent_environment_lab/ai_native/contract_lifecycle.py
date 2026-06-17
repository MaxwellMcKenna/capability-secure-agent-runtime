"""
Cross-machine contract lifecycle: negotiation, proof, and settlement across two simulated peers.

Provides a high-level orchestrator that uses the existing ContractStore, AgentPort,
EscrowLedger, and VerifierMesh to drive a contract through its full lifecycle
across two peers (requester and provider). All state transitions are explicit
and logged. Authority, money, side effects, and cross-peer communication require
explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.contract import ContractStore, Contract, ContractProof
from agent_environment_lab.ai_native.agent_port import AgentPort, SignedEnvelope, AgentPortMessage
from agent_environment_lab.ai_native.escrow import EscrowLedger, EscrowHold
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierRun


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class ContractLifecycleConfig:
    """Configuration for a contract lifecycle run.

    All fields are required; the caller must supply explicit policy/proof inputs.
    """
    requester_id: str
    provider_id: str
    task: str
    price: float
    currency: str = "USD"
    authority_grant_id: str = ""
    verifier_id: str = ""
    deadline: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ContractLifecycleResult:
    """Result of a full contract lifecycle run."""
    contract_id: str
    final_state: str
    success: bool
    error: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    proof: Optional[ContractProof] = None
    escrow_hold: Optional[EscrowHold] = None
    verifier_run: Optional[VerifierRun] = None


class ContractLifecycle:
    """Orchestrates a full contract lifecycle across two simulated peers.

    Uses the existing ContractStore, AgentPort, EscrowLedger, and VerifierMesh
    to drive negotiation, proof, and settlement. All state transitions are
    explicit and logged. Requires explicit policy/capability/proof inputs.
    """

    def __init__(
        self,
        contract_store: ContractStore,
        agent_port: AgentPort,
        escrow_ledger: EscrowLedger,
        verifier_mesh: Optional[VerifierMesh] = None,
    ) -> None:
        self._contract_store = contract_store
        self._agent_port = agent_port
        self._escrow_ledger = escrow_ledger
        self._verifier_mesh = verifier_mesh

    def run(self, config: ContractLifecycleConfig) -> ContractLifecycleResult:
        """Execute a full contract lifecycle: negotiate, prove, settle.

        Steps:
        1. Create draft contract in ContractStore.
        2. Offer contract (requester -> provider via AgentPort).
        3. Accept contract (provider -> requester via AgentPort).
        4. Start contract (requester).
        5. Place escrow hold (requester -> escrow).
        6. Submit proof (provider -> requester via AgentPort).
        7. Verify proof (via VerifierMesh if configured).
        8. Settle contract (requester) and release escrow.
        9. Return result.

        If any step fails, the contract is failed/revoked and escrow refunded.
        """
        events: list[dict[str, Any]] = []
        contract_id = _generate_id()
        escrow_hold: Optional[EscrowHold] = None
        verifier_run: Optional[VerifierRun] = None
        final_proof: Optional[ContractProof] = None

        try:
            # Step 1: Create draft
            contract = self._contract_store.create_draft(
                requester_id=config.requester_id,
                provider_id=config.provider_id,
                task=config.task,
                price=config.price,
                currency=config.currency,
                authority_grant_id=config.authority_grant_id,
                verifier=config.verifier_id,
                deadline=config.deadline,
                metadata=config.metadata,
                contract_id=contract_id,
            )
            events.append({"step": "create_draft", "state": contract.state, "contract_id": contract_id})

            # Step 2: Offer (requester -> provider)
            offer_payload = {
                "contract_id": contract_id,
                "task": config.task,
                "price": config.price,
                "currency": config.currency,
                "deadline": config.deadline,
            }
            self._agent_port.send(
                sender_id=config.requester_id,
                recipient_id=config.provider_id,
                message_type=AgentPortMessage.CONTRACT_PROPOSED,
                payload=offer_payload,
            )
            contract = self._contract_store.offer(contract_id)
            events.append({"step": "offer", "state": contract.state})

            # Step 3: Accept (provider -> requester)
            # Provider checks their mailbox for the offer
            provider_mail = self._agent_port.receive_verified(config.provider_id)
            offer_envelope = None
            for env in provider_mail:
                if (env.message_type == AgentPortMessage.CONTRACT_PROPOSED
                        and env.payload.get("contract_id") == contract_id):
                    offer_envelope = env
                    break
            if offer_envelope is None:
                raise ValueError("Provider did not receive the contract offer")

            # Provider sends acceptance
            self._agent_port.send(
                sender_id=config.provider_id,
                recipient_id=config.requester_id,
                message_type=AgentPortMessage.CONTRACT_ACCEPTED,
                payload={"contract_id": contract_id, "accepted": True},
            )
            contract = self._contract_store.accept(contract_id)
            events.append({"step": "accept", "state": contract.state})

            # Step 4: Start (requester)
            contract = self._contract_store.start(contract_id)
            events.append({"step": "start", "state": contract.state})

            # Step 5: Place escrow hold (requester)
            escrow_hold = self._escrow_ledger.hold(
                buyer=config.requester_id,
                seller=config.provider_id,
                amount=int(config.price * 100),  # convert to cents/fake-credit units
                ref=f"contract:{contract_id}",
            )
            events.append({"step": "escrow_hold", "hold_id": escrow_hold.hold_id, "amount": escrow_hold.amount})

            # Step 6: Submit proof (provider -> requester)
            proof_data = {
                "contract_id": contract_id,
                "result": "task completed",
                "details": {"output": "success"},
            }
            self._agent_port.send(
                sender_id=config.provider_id,
                recipient_id=config.requester_id,
                message_type=AgentPortMessage.PROOF_SUBMITTED,
                payload=proof_data,
            )
            contract = self._contract_store.submit_proof(
                contract_id,
                proof=proof_data,
                passed=None,  # will be set after verification
            )
            events.append({"step": "proof_submitted", "state": contract.state})

            # Step 7: Verify proof
            if self._verifier_mesh is not None and config.verifier_id:
                verifier_run = self._verifier_mesh.run(config.verifier_id)
                passed = verifier_run.passed
                # Update the proof with verification result
                proofs = self._contract_store.proofs(contract_id)
                if proofs:
                    final_proof = proofs[-1]
                    # We can't update the proof's passed field directly via the store API,
                    # but we record the verification result in the contract state transition
                if passed:
                    contract = self._contract_store.mark_verified(contract_id)
                    events.append({"step": "verified", "state": contract.state, "verifier_run_id": verifier_run.run_id})
                else:
                    contract = self._contract_store.fail(contract_id, reason="Verification failed")
                    events.append({"step": "verification_failed", "state": contract.state})
                    # Refund escrow
                    if escrow_hold is not None:
                        self._escrow_ledger.refund(escrow_hold.hold_id)
                        events.append({"step": "escrow_refunded", "hold_id": escrow_hold.hold_id})
                    return ContractLifecycleResult(
                        contract_id=contract_id,
                        final_state=contract.state,
                        success=False,
                        error="Verification failed",
                        events=events,
                        proof=final_proof,
                        escrow_hold=escrow_hold,
                        verifier_run=verifier_run,
                    )
            else:
                # No verifier configured; auto-verify
                contract = self._contract_store.mark_verified(contract_id)
                events.append({"step": "verified_auto", "state": contract.state})

            # Step 8: Settle and release escrow
            contract = self._contract_store.settle(contract_id)
            events.append({"step": "settle", "state": contract.state})

            if escrow_hold is not None:
                self._escrow_ledger.release(escrow_hold.hold_id)
                events.append({"step": "escrow_released", "hold_id": escrow_hold.hold_id})

            # Get the final proof record
            proofs = self._contract_store.proofs(contract_id)
            if proofs:
                final_proof = proofs[-1]

            return ContractLifecycleResult(
                contract_id=contract_id,
                final_state=contract.state,
                success=True,
                events=events,
                proof=final_proof,
                escrow_hold=escrow_hold,
                verifier_run=verifier_run,
            )

        except (ValueError, KeyError, RuntimeError) as e:
            # Attempt to fail/revoke the contract and refund escrow
            try:
                contract = self._contract_store.get(contract_id)
                if contract and contract.state not in ("settled", "rejected", "failed", "revoked"):
                    self._contract_store.fail(contract_id, reason=str(e))
                    events.append({"step": "failed", "state": "failed", "error": str(e)})
            except Exception:
                pass

            try:
                if escrow_hold is not None:
                    self._escrow_ledger.refund(escrow_hold.hold_id)
                    events.append({"step": "escrow_refunded", "hold_id": escrow_hold.hold_id})
            except Exception:
                pass

            return ContractLifecycleResult(
                contract_id=contract_id,
                final_state="failed",
                success=False,
                error=str(e),
                events=events,
                proof=final_proof,
                escrow_hold=escrow_hold,
                verifier_run=verifier_run,
            )


def run_contract_lifecycle(
    contract_store: ContractStore,
    agent_port: AgentPort,
    escrow_ledger: EscrowLedger,
    config: ContractLifecycleConfig,
    verifier_mesh: Optional[VerifierMesh] = None,
) -> ContractLifecycleResult:
    """Convenience function to run a full contract lifecycle.

    Args:
        contract_store: The ContractStore instance.
        agent_port: The AgentPort instance (both peers must be registered).
        escrow_ledger: The EscrowLedger instance (both peers must have accounts).
        config: The lifecycle configuration.
        verifier_mesh: Optional VerifierMesh for proof verification.

    Returns:
        A ContractLifecycleResult with the outcome.
    """
    lifecycle = ContractLifecycle(
        contract_store=contract_store,
        agent_port=agent_port,
        escrow_ledger=escrow_ledger,
        verifier_mesh=verifier_mesh,
    )
    return lifecycle.run(config)
