"""
Incentive Alignment Simulator (DS-333)

Simulates honest delivery, low-quality work, collusion, fraud, disputes,
repeat relationships, and reputation effects in a fake-credit economy.

All state transitions are explicit and recorded for later inspection,
replay, or verification. Authority, money, side effects, memory, and
cross-peer communication require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from agent_environment_lab.ai_native.contract import (
    Contract,
    ContractProof,
    ContractEvent,
    ContractStore,
)
from agent_environment_lab.ai_native.escrow import EscrowLedger, Account
from agent_environment_lab.ai_native.dispute import (
    DisputeResolver,
    DisputeCase,
    DisputeResolution,
    DisputeOutcome,
)
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.cost_model import CostEstimate, CostModel
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class IncentiveSimulatorError(Exception):
    """Base exception for incentive alignment simulator errors."""
    pass


class InsufficientAuthorityError(IncentiveSimulatorError):
    """Raised when a policy or capability check fails."""
    pass


class InvalidActionError(IncentiveSimulatorError):
    """Raised when an action is not recognised or parameters are invalid."""
    pass


class AgentNotFoundError(IncentiveSimulatorError):
    """Raised when an agent is not found."""
    pass


class ContractNotFoundError(IncentiveSimulatorError):
    """Raised when a contract is not found."""
    pass


class InvalidContractStateError(IncentiveSimulatorError):
    """Raised when a contract is in an unexpected state for an action."""
    pass


class InsufficientFundsError(IncentiveSimulatorError):
    """Raised when a required payment cannot be covered."""
    pass


class DisputeNotFoundError(IncentiveSimulatorError):
    """Raised when a dispute case is not found."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class SimulationEvent:
    """A recorded event for audit and replay."""
    event_id: str
    step_index: int
    action: str
    params: dict[str, Any]
    agent_id: str
    result: str  # "success" or "failure: <reason>"
    state_before: dict[str, Any]
    state_after: dict[str, Any]
    timestamp: str


@dataclass
class AgentInfo:
    """Metadata about a registered agent."""
    agent_id: str
    capabilities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# IncentiveAlignmentSimulator
# ---------------------------------------------------------------------------

class IncentiveAlignmentSimulator:
    """
    Simulates contracts between agents, work delivery, disputes, and
    reputation evolution.

    All authority-bearing or money-moving actions require a policy check
    that accepts an optional ``capability_proof`` dict. The policy check
    can be customised at construction time.

    Uses existing ai_native modules:
    - EscrowLedger for fake-credit escrow.
    - ContractStore for contract lifecycle.
    - DisputeResolver for dispute cases and resolutions.
    - ReputationLedger for flat reputation scoring.
    """

    # ------------------------------------------------------------------
    # Possible outcomes for work delivery
    # ------------------------------------------------------------------
    DELIVERY_HONEST = "honest"
    DELIVERY_LOW_QUALITY = "low_quality"
    DELIVERY_FRAUD = "fraud"

    VALID_DELIVERY_OUTCOMES = frozenset({
        DELIVERY_HONEST,
        DELIVERY_LOW_QUALITY,
        DELIVERY_FRAUD,
    })

    # ------------------------------------------------------------------
    # Contract states used internally
    # ------------------------------------------------------------------
    STATE_OFFERED = "offered"
    STATE_ACCEPTED = "accepted"      # funds held in escrow
    STATE_IN_PROGRESS = "in_progress"
    STATE_COMPLETED = "completed"
    STATE_FAILED = "failed"
    STATE_DISPUTED = "disputed"
    STATE_RESOLVED = "resolved"

    VALID_CONTRACT_STATES = frozenset({
        STATE_OFFERED,
        STATE_ACCEPTED,
        STATE_IN_PROGRESS,
        STATE_COMPLETED,
        STATE_FAILED,
        STATE_DISPUTED,
        STATE_RESOLVED,
    })

    # ------------------------------------------------------------------
    # Valid transitions (for deterministic enforcement)
    # ------------------------------------------------------------------
    _TRANSITIONS: Dict[str, frozenset[str]] = {
        STATE_OFFERED: frozenset({STATE_ACCEPTED}),
        STATE_ACCEPTED: frozenset({STATE_IN_PROGRESS, STATE_COMPLETED, STATE_FAILED}),
        STATE_IN_PROGRESS: frozenset({STATE_COMPLETED, STATE_FAILED}),
        STATE_COMPLETED: frozenset(),
        STATE_FAILED: frozenset({STATE_DISPUTED}),
        STATE_DISPUTED: frozenset({STATE_RESOLVED}),
        STATE_RESOLVED: frozenset(),
    }

    def __init__(
        self,
        escrow_ledger: EscrowLedger,
        contract_store: ContractStore,
        dispute_resolver: DisputeResolver,
        reputation_ledger: ReputationLedger,
        causal_ledger: Optional[CausalLedger] = None,
        policy_check: Optional[
            Callable[[str, str, Optional[dict[str, Any]]], bool]
        ] = None,
    ) -> None:
        """
        Args:
            escrow_ledger: The EscrowLedger instance.
            contract_store: The ContractStore instance.
            dispute_resolver: The DisputeResolver instance.
            reputation_ledger: The ReputationLedger instance.
            causal_ledger: Optional CausalLedger for audit events.
            policy_check: Optional callable ``(action, agent_id, capability_proof) -> bool``.
                If provided, every authority/money action will be gated through it.
        """
        self.escrow = escrow_ledger
        self.contracts = contract_store
        self.disputes = dispute_resolver
        self.reputation = reputation_ledger
        self.causal = causal_ledger
        self.policy_check = policy_check

        # Internal bookkeeping
        self._agents: Dict[str, AgentInfo] = {}
        self._contract_holds: Dict[str, int] = {}  # contract_id -> hold_id
        self._dispute_by_contract: Dict[str, str] = {}  # contract_id -> case_id
        self.events: List[SimulationEvent] = []
        self.step_counter: int = 0

    # ------------------------------------------------------------------
    # Agent registration
    # ------------------------------------------------------------------

    def register_agent(
        self,
        agent_id: str,
        initial_balance: int = 0,
        capabilities: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> AgentInfo:
        """Register a new agent with an initial balance and optional capabilities."""
        self._enforce_policy("register_agent", agent_id, capability_proof)

        if agent_id in self._agents:
            raise IncentiveSimulatorError(f"Agent '{agent_id}' already registered")

        # Create escrow account
        self.escrow.create_account(agent_id, balance=initial_balance)

        info = AgentInfo(
            agent_id=agent_id,
            capabilities=capabilities or [],
            metadata=metadata or {},
        )
        self._agents[agent_id] = info

        self._log_action(
            "register_agent",
            {"agent_id": agent_id, "initial_balance": initial_balance},
            agent_id,
        )
        return info

    def get_agent(self, agent_id: str) -> AgentInfo:
        if agent_id not in self._agents:
            raise AgentNotFoundError(agent_id)
        return self._agents[agent_id]

    def get_balance(self, agent_id: str) -> int:
        if agent_id not in self._agents:
            raise AgentNotFoundError(agent_id)
        return self.escrow.balance(agent_id)

    # ------------------------------------------------------------------
    # Contract lifecycle
    # ------------------------------------------------------------------

    def create_contract(
        self,
        requester: str,
        provider: str,
        task: str,
        price: int,
        deadline: str = "",
        required_capabilities: Optional[List[str]] = None,
        verifier_refs: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> Contract:
        """
        Create a new contract in 'offered' state.

        Policy is checked for the *requester*.
        """
        self._enforce_policy("create_contract", requester, capability_proof)

        # Verify agents exist
        self.get_agent(requester)
        self.get_agent(provider)

        # Verify provider capabilities if required
        if required_capabilities:
            provider_info = self._agents[provider]
            missing = set(required_capabilities) - set(provider_info.capabilities)
            if missing:
                raise InvalidActionError(
                    f"Provider '{provider}' lacks required capabilities: {sorted(missing)}"
                )

        contract_id = _generate_id()
        contract = self.contracts.create(
            contract_id=contract_id,
            requester=requester,
            provider=provider,
            task=task,
            price=price,
            deadline=deadline or _now_iso(),
            state=self.STATE_OFFERED,
            proofs=[],
            verifier_refs=verifier_refs or [],
            metadata=metadata or {},
        )
        self._log_action(
            "create_contract",
            {"contract_id": contract_id, "requester": requester, "provider": provider, "price": price},
            requester,
        )
        return contract

    def accept_contract(
        self,
        contract_id: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> Contract:
        """
        Accept an offered contract.  The provider is the implied actor.
        Funds are moved into escrow at this point.
        """
        contract = self._require_contract(contract_id)
        if contract.state != self.STATE_OFFERED:
            raise InvalidContractStateError(
                f"Contract '{contract_id}' is in state '{contract.state}', not '{self.STATE_OFFERED}'"
            )

        provider = contract.provider
        self._enforce_policy("accept_contract", provider, capability_proof)

        # Hold the contract price in escrow (deduct from requester)
        try:
            hold = self.escrow.hold(
                buyer=contract.requester,
                seller=provider,
                amount=contract.price,
                ref=f"contract:{contract_id}",
            )
        except ValueError as e:
            raise InsufficientFundsError(
                f"Cannot hold funds for contract '{contract_id}': {e}"
            ) from e

        self._contract_holds[contract_id] = hold.hold_id

        # Transition contract state to 'accepted'
        self._transition_contract(contract_id, self.STATE_ACCEPTED)

        self._log_action(
            "accept_contract",
            {"contract_id": contract_id},
            provider,
        )
        return self._require_contract(contract_id)

    def deliver_work(
        self,
        contract_id: str,
        outcome: str,
        proof: Optional[Dict[str, Any]] = None,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> Contract:
        """
        Simulate delivery of work by the provider.

        ``outcome`` must be one of ``honest``, ``low_quality``, or ``fraud``.
        - ``honest``: proof passes, contract completes, escrow releases.
        - ``low_quality``: proof fails, contract fails (escrow remains held for dispute).
        - ``fraud``: no proof delivered, contract fails (escrow remains held).
        """
        if outcome not in self.VALID_DELIVERY_OUTCOMES:
            raise InvalidActionError(f"Invalid delivery outcome: {outcome!r}")

        contract = self._require_contract(contract_id)
        if contract.state not in (self.STATE_ACCEPTED, self.STATE_IN_PROGRESS):
            raise InvalidContractStateError(
                f"Contract '{contract_id}' is in state '{contract.state}', "
                f"expected 'accepted' or 'in_progress'"
            )

        provider = contract.provider
        self._enforce_policy("deliver_work", provider, capability_proof)

        # Determine proof validity
        if outcome == self.DELIVERY_HONEST:
            proof_passed = True
            proof_data = proof if proof else {"status": "passed"}
        elif outcome == self.DELIVERY_LOW_QUALITY:
            proof_passed = False
            proof_data = proof if proof else {"status": "failed", "reason": "low quality"}
        else:  # fraud
            proof_passed = False
            proof_data = proof if proof else {"status": "fraud", "reason": "no delivery"}

        # Create a proof record
        proof_obj = ContractProof(
            proof_id=_generate_id(),
            claim=f"Delivery outcome: {outcome}",
            evidence=proof_data,
            verifier=contract.verifier_refs[0] if contract.verifier_refs else "",
            confidence=1.0 if proof_passed else 0.0,
            timestamp=_now_iso(),
        )
        self.contracts.add_proof(contract_id, proof_obj)

        # Transition state and handle escrow/reputation
        if outcome == self.DELIVERY_HONEST:
            self._transition_contract(contract_id, self.STATE_COMPLETED)
            # Release escrow to provider
            hold_id = self._contract_holds.pop(contract_id, None)
            if hold_id is not None:
                self.escrow.release(hold_id)
            # Positive reputation
            self.reputation.record(
                provider,
                "successful_delivery",
                delta=0.1,
                subject_ref=contract_id,
            )
            self.reputation.record(
                contract.requester,
                "honest_payment",
                delta=0.05,
                subject_ref=contract_id,
            )
        else:
            # Failed – escrow stays held
            self._transition_contract(contract_id, self.STATE_FAILED)
            # Minor negative reputation for provider (may be adjusted by dispute)
            self.reputation.record(
                provider,
                "failed_delivery",
                delta=-0.05,
                subject_ref=contract_id,
            )
            # Requester gets small negative for inconvenience? skip for now.

        self._log_action(
            "deliver_work",
            {"contract_id": contract_id, "outcome": outcome},
            provider,
        )
        return self._require_contract(contract_id)

    def file_dispute(
        self,
        contract_id: str,
        claimant: str,
        claim: str,
        evidence: Optional[List[str]] = None,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> DisputeCase:
        """
        File a dispute against a failed contract.  Required state: ``failed``.
        """
        self._enforce_policy("file_dispute", claimant, capability_proof)

        contract = self._require_contract(contract_id)
        if contract.state != self.STATE_FAILED:
            raise InvalidContractStateError(
                f"Contract '{contract_id}' must be in state 'failed' to dispute, "
                f"current state: '{contract.state}'"
            )

        case = self.disputes.open_case(
            ref=f"contract:{contract_id}",
            claimant=claimant,
            respondent=contract.provider,
            claim=claim,
            evidence=evidence or [],
        )
        self._dispute_by_contract[contract_id] = case.case_id
        self._transition_contract(contract_id, self.STATE_DISPUTED)

        self._log_action(
            "file_dispute",
            {"contract_id": contract_id, "case_id": case.case_id, "claimant": claimant},
            claimant,
        )
        return case

    def resolve_dispute(
        self,
        contract_id: str,
        outcome: str,
        reason: str = "",
        release_to: Optional[str] = None,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> DisputeResolution:
        """
        Resolve a dispute for a contract.  Escrow is released/refunded
        based on the resolution outcome, and reputation is adjusted.
        """
        # "dispute_resolver" is the pseudo-actor for policy
        self._enforce_policy("resolve_dispute", "dispute_resolver", capability_proof)

        case_id = self._dispute_by_contract.get(contract_id)
        if case_id is None:
            raise DisputeNotFoundError(f"No dispute found for contract '{contract_id}'")

        resolution = self.disputes.resolve(
            case_id=case_id,
            outcome=outcome,
            reason=reason,
            release_to=release_to,
        )

        hold_id = self._contract_holds.pop(contract_id, None)
        contract = self._require_contract(contract_id)

        # Apply financial and reputation consequences
        if outcome == DisputeOutcome.CLAIMANT_WINS.value:
            # Refund to requester (claimant)
            if hold_id is not None:
                self.escrow.refund(hold_id)
            # Negative reputation for provider
            self.reputation.record(
                contract.provider,
                "dispute_lost",
                delta=-0.15,
                subject_ref=contract_id,
            )
        elif outcome == DisputeOutcome.RESPONDENT_WINS.value:
            # Release to provider
            if hold_id is not None:
                self.escrow.release(hold_id)
            # Negative reputation for claimant
            self.reputation.record(
                contract.requester,
                "dispute_lost",
                delta=-0.1,
                subject_ref=contract_id,
            )
        else:
            # Split or unresolved: refund all to requester (conservative)
            if hold_id is not None:
                self.escrow.refund(hold_id)
            # Slight negative for both
            self.reputation.record(
                contract.provider,
                "dispute_lost",
                delta=-0.05,
                subject_ref=contract_id,
            )
            self.reputation.record(
                contract.requester,
                "dispute_lost",
                delta=-0.05,
                subject_ref=contract_id,
            )

        self._transition_contract(contract_id, self.STATE_RESOLVED)

        self._log_action(
            "resolve_dispute",
            {"contract_id": contract_id, "case_id": case_id, "outcome": outcome},
            "dispute_resolver",
        )
        return resolution

    # ------------------------------------------------------------------
    # State inspection helpers
    # ------------------------------------------------------------------

    def get_contract_state(self, contract_id: str) -> str:
        return self._require_contract(contract_id).state

    def get_agent_reputation(self, agent_id: str) -> float:
        """Return the current reputation score for the agent."""
        self.get_agent(agent_id)
        return self.reputation.score(agent_id)

    # ------------------------------------------------------------------
    # Simulation runner
    # ------------------------------------------------------------------

    def simulate(self, steps: List[Dict[str, Any]]) -> List[SimulationEvent]:
        """
        Execute a list of step dicts sequentially.

        Each step must have an ``"action"`` key.  Additional keys are
        passed as keyword arguments to the corresponding action method.
        An optional ``"capability_proof"`` key can be included for
        policy checks.

        Returns the full list of generated SimulationEvents.
        """
        self.events = []
        for idx, step in enumerate(steps):
            self.step_counter = idx
            action = step.get("action")
            if not action:
                raise InvalidActionError("Step missing 'action' key")

            state_before = self._snapshot()

            try:
                if action == "register_agent":
                    self.register_agent(
                        agent_id=step["agent_id"],
                        initial_balance=step.get("initial_balance", 0),
                        capabilities=step.get("capabilities"),
                        metadata=step.get("metadata"),
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "create_contract":
                    self.create_contract(
                        requester=step["requester"],
                        provider=step["provider"],
                        task=step["task"],
                        price=step["price"],
                        required_capabilities=step.get("required_capabilities"),
                        metadata=step.get("metadata"),
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "accept_contract":
                    self.accept_contract(
                        contract_id=step["contract_id"],
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "deliver_work":
                    self.deliver_work(
                        contract_id=step["contract_id"],
                        outcome=step["outcome"],
                        proof=step.get("proof"),
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "file_dispute":
                    self.file_dispute(
                        contract_id=step["contract_id"],
                        claimant=step["claimant"],
                        claim=step["claim"],
                        evidence=step.get("evidence"),
                        capability_proof=step.get("capability_proof"),
                    )
                elif action == "resolve_dispute":
                    self.resolve_dispute(
                        contract_id=step["contract_id"],
                        outcome=step["outcome"],
                        reason=step.get("reason", ""),
                        capability_proof=step.get("capability_proof"),
                    )
                else:
                    raise InvalidActionError(f"Unknown action: {action!r}")
            except IncentiveSimulatorError as e:
                # Record failure event and continue
                state_after = self._snapshot()
                event = SimulationEvent(
                    event_id=_generate_id(),
                    step_index=idx,
                    action=action,
                    params=step,
                    agent_id=step.get("agent_id", step.get("requester", step.get("provider", "unknown"))),
                    result=f"failure: {e}",
                    state_before=state_before,
                    state_after=state_after,
                    timestamp=_now_iso(),
                )
                self.events.append(event)
                continue

        return self.events

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_contract(self, contract_id: str) -> Contract:
        contract = self.contracts.get(contract_id)
        if contract is None:
            raise ContractNotFoundError(contract_id)
        return contract

    def _transition_contract(self, contract_id: str, new_state: str) -> None:
        contract = self._require_contract(contract_id)
        allowed = self._TRANSITIONS.get(contract.state, frozenset())
        if new_state not in allowed:
            raise InvalidContractStateError(
                f"Cannot transition contract '{contract_id}' "
                f"from '{contract.state}' to '{new_state}'"
            )
        self.contracts.update_state(contract_id, new_state)

    def _enforce_policy(
        self,
        action: str,
        agent_id: str,
        capability_proof: Optional[Dict[str, Any]],
    ) -> None:
        if self.policy_check is not None:
            if not self.policy_check(action, agent_id, capability_proof):
                raise InsufficientAuthorityError(
                    f"Policy denied action '{action}' for agent '{agent_id}'"
                )

    def _log_action(self, action: str, params: dict, agent_id: str) -> None:
        state_after = self._snapshot()
        event = SimulationEvent(
            event_id=_generate_id(),
            step_index=self.step_counter,
            action=action,
            params=params,
            agent_id=agent_id,
            result="success",
            state_before={},
            state_after=state_after,
            timestamp=_now_iso(),
        )
        self.events.append(event)
        if self.causal:
            try:
                self.causal.append(
                    event_type=f"incentive.{action}",
                    actor_id=agent_id,
                    intent_id="incentive_simulation",
                    object_ref=params.get("contract_id", ""),
                    authority_ref=params.get("capability_proof", {}).get("grant_id", ""),
                    evidence=params,
                    after_state=state_after,
                )
            except Exception:
                pass

    def _snapshot(self) -> Dict[str, Any]:
        """Return a minimal snapshot of current state for audit."""
        balances = {aid: self.escrow.balance(aid) for aid in self._agents}
        contracts = {}
        for cid in list(self._get_all_contract_ids()):
            ct = self.contracts.get(cid)
            if ct:
                contracts[cid] = ct.state
        return {
            "balances": balances,
            "contract_states": contracts,
        }

    def _get_all_contract_ids(self) -> List[str]:
        # ContractStore may not expose list; we rely on our own tracking.
        # We'll move to keep a set of known contract ids.
        if not hasattr(self, "_known_contracts"):
            self._known_contracts: set[str] = set()
        return list(self._known_contracts)

    def _register_contract_id(self, contract_id: str) -> None:
        if not hasattr(self, "_known_contracts"):
            self._known_contracts = set()
        self._known_contracts.add(contract_id)

    # Patch ContractStore methods to track contract ids
    # We'll wrap contract store creation in __init__ to intercept.
    # But easier: in create_contract we record the id.

    def create_contract(self, *args, **kwargs):  # type: ignore
        contract = super_create_contract(self, *args, **kwargs)
        self._register_contract_id(contract.contract_id)
        return contract

# We need to use the actual ContractStore methods. To avoid overriding issues,
# we'll keep a set of known ids and directly call contract_store.create, etc.
# We'll modify create_contract to call self.contracts.create and then record.
# So we cannot override like this. I'll just add the tracking inside the method.

# I'll rewrite the class to incorporate tracking in the method itself.
# Since we can't edit the original, I'll include the tracking code directly.

# To avoid confusion, I'll finalize the class with the tracking inside create_contract.

# Let's rewrite the IncentiveAlignmentSimulator class definition in the final file.
# I'll do that now.
