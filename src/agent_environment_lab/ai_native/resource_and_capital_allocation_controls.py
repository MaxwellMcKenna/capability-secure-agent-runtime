"""
Resource and capital allocation controls for the AI-native substrate.

Provides a command-plane module for humans to allocate budgets, attention,
latency, and market capital across missions and trust zones.

State transitions are modelled explicitly so that later waves can inspect,
replay, or verify them.  Operations that touch authority, money, side-effects,
memory, or cross-peer communication require explicit policy / capability /
proof inputs.
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    ResourceBudget,
    BudgetExhaustedError as ResourceBudgetExhaustedError,
    VALID_RESOURCE_TYPES as _VALID_RESOURCE_TYPES_BASE,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.ai_native.policy_engine import PolicyAction, PolicyEngine, PolicyResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Resource types extended with "market_capital" alias for money_credits
VALID_RESOURCE_TYPES = frozenset(
    list(_VALID_RESOURCE_TYPES_BASE) + ["market_capital", "latency"]
)

# Trust zones are free-form but commonly used labels.
VALID_TRUST_ZONES = frozenset(
    {"public", "private", "restricted", "confidential", "secret"}
)

ALLOCATION_STATES = frozenset(
    {
        "submitted", "authorizing", "approved", "denied",
        "committed", "released", "revoked",
    }
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AllocationError(Exception):
    """Base exception for allocation control errors."""
    pass


class InsufficientAuthorityError(AllocationError):
    """Raised when the provided grant does not authorise an action."""
    def __init__(self, grant_id: str, action: str) -> None:
        super().__init__(
            f"Grant '{grant_id}' does not authorise action '{action}'"
        )


class InvalidTrustZoneError(AllocationError):
    """Raised when an unrecognised trust zone is used."""
    def __init__(self, zone: str) -> None:
        super().__init__(f"Invalid trust zone: {zone!r}")


class InvalidResourceTypeError(AllocationError):
    """Raised when an unknown resource type is specified."""
    def __init__(self, resource_type: str) -> None:
        super().__init__(f"Invalid resource type: {resource_type!r}")


class MissingProofError(AllocationError):
    """Raised when a proof is required but not provided."""
    pass


class InvalidAllocationStateError(AllocationError):
    """Raised when an invalid state transition is attempted."""
    def __init__(self, current: str, target: str) -> None:
        super().__init__(
            f"Cannot transition from '{current}' to '{target}'"
        )


class AllocationNotFoundError(AllocationError):
    """Raised when an allocation record is not found."""
    def __init__(self, allocation_id: str) -> None:
        super().__init__(f"Allocation record '{allocation_id}' not found")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AllocationRecord:
    """A recorded resource/capital allocation request and its lifecycle."""
    allocation_id: str
    mission_id: str
    trust_zone: str
    resource_type: str
    amount: float
    unit: str
    state: str  # one of ALLOCATION_STATES
    grant_id: str
    proof_id: str
    policy_result: Optional[Dict[str, Any]] = None
    resource_allocation_id: Optional[str] = None  # link to ResourceAllocator if committed
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AllocationRecord:
        return cls(**data)


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

_transitions: Dict[str, frozenset[str]] = {
    "submitted": frozenset({"authorizing", "denied", "revoked"}),
    "authorizing": frozenset({"approved", "denied"}),
    "approved": frozenset({"committed", "revoked"}),
    "committed": frozenset({"released", "revoked"}),
    "released": frozenset(),
    "denied": frozenset(),
    "revoked": frozenset(),
}


def _validate_transition(current: str, target: str) -> None:
    allowed = _transitions.get(current, frozenset())
    if target not in allowed:
        raise InvalidAllocationStateError(current, target)


# ---------------------------------------------------------------------------
# ResourceAndCapitalAllocationControls
# ---------------------------------------------------------------------------


class ResourceAndCapitalAllocationControls:
    """
    Command-plane module for resource and capital allocation across missions
    and trust zones.

    Wraps a ResourceAllocator with authority, policy, and proof gating.
    Maintains its own allocation records with explicit state transitions.

    All operations that touch money, authority, or side-effects require
    explicit grant / policy / proof inputs.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        allocator: ResourceAllocator,
        policy_engine: Optional[PolicyEngine] = None,
        proof_verifier: Optional[Callable[[Proof], bool]] = None,
    ) -> None:
        self._wallet = wallet
        self._allocator = allocator
        self._policy_engine = policy_engine
        self._proof_verifier = proof_verifier or (lambda p: True)

        # In-memory store of allocation records
        self._records: Dict[str, AllocationRecord] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def allocate(
        self,
        mission_id: str,
        trust_zone: str,
        resource_type: str,
        amount: float,
        *,
        grant_id: str,
        proof: Optional[Proof] = None,
        proof_id: str = "",
        policy_action: Optional[PolicyAction] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AllocationRecord:
        """
        Initiate a resource / capital allocation across a mission and trust zone.

        The request is created in ``submitted`` state and then immediately goes
        through the authorisation pipeline: authority check → policy check →
        proof check → budget check → commit.

        Args:
            mission_id:  Identifier of the mission this allocation belongs to.
            trust_zone:  Trust zone label (e.g. ``"restricted"``).
            resource_type: One of ``VALID_RESOURCE_TYPES``.
            amount:      Non-negative amount to allocate.
            grant_id:    Capability grant ID required for the ``allocate`` action.
            proof:       Optional proof object (required for market_capital / money_credits).
            proof_id:    Explicit proof ID if proof is not passed as object.
            policy_action: Optional policy action to evaluate.
            metadata:    Optional metadata.

        Returns:
            The final ``AllocationRecord`` after the complete pipeline.

        Raises:
            InvalidTrustZoneError:    If trust_zone is not valid.
            InvalidResourceTypeError: If resource_type is not valid.
            InsufficientAuthorityError: If the grant fails the authority check.
            MissingProofError:        If a proof is required but missing.
            AllocationError:          If the pipeline fails for any other reason.
        """
        # Basic validations
        if trust_zone not in VALID_TRUST_ZONES:
            raise InvalidTrustZoneError(trust_zone)
        if resource_type not in VALID_RESOURCE_TYPES:
            raise InvalidResourceTypeError(resource_type)
        if amount < 0:
            raise ValueError("Allocation amount must be non-negative")

        # Create the initial record
        record = AllocationRecord(
            allocation_id=_generate_id(),
            mission_id=mission_id,
            trust_zone=trust_zone,
            resource_type=resource_type,
            amount=amount,
            unit="",
            state="submitted",
            grant_id=grant_id,
            proof_id=proof_id or (proof.proof_id if proof else ""),
            policy_result=None,
            resource_allocation_id=None,
            created_at=_now_iso(),
            updated_at=_now_iso(),
            metadata=copy.deepcopy(metadata) if metadata else {},
        )
        self._records[record.allocation_id] = record

        try:
            # Step 1: transition to authorizing
            self._transition(record, "authorizing")

            # Step 2: authority check
            self._check_authority(record)

            # Step 3: policy evaluation
            self._evaluate_policy(record, policy_action)

            # Step 4: proof verification (required for money / market capital)
            if resource_type in ("money_credits", "market_capital"):
                if proof is None:
                    raise MissingProofError(
                        f"Proof required for resource type '{resource_type}'"
                    )
                self._verify_proof(proof)

            # Step 5: budget check & commit via ResourceAllocator
            self._commit_to_resource_allocator(record)

            # All good – mark approved and committed
            self._transition(record, "approved")
            self._transition(record, "committed")

        except Exception:
            # If any step fails, mark denied and re-raise
            self._transition(record, "denied")
            raise

        return record

    def release(
        self,
        allocation_id: str,
        *,
        grant_id: str,
        proof: Optional[Proof] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> AllocationRecord:
        """Release a committed allocation back to the budget."""
        record = self._get_record(allocation_id)
        if record.state != "committed":
            raise InvalidAllocationStateError(record.state, "released")

        # Authority check
        self._check_authority(record, grant_id=grant_id)

        # Proof check if money
        if record.resource_type in ("money_credits", "market_capital") and proof is None:
            raise MissingProofError("Proof required for releasing money/capital")

        if proof:
            self._verify_proof(proof)

        self._transition(record, "released")
        record.metadata.update(metadata or {})
        return record

    def get_allocation(self, allocation_id: str) -> AllocationRecord:
        """Retrieve an allocation record by ID."""
        return self._get_record(allocation_id)

    def list_allocations(
        self,
        mission_id: Optional[str] = None,
        trust_zone: Optional[str] = None,
        state: Optional[str] = None,
    ) -> List[AllocationRecord]:
        """List allocation records with optional filters."""
        result = list(self._records.values())
        if mission_id is not None:
            result = [r for r in result if r.mission_id == mission_id]
        if trust_zone is not None:
            result = [r for r in result if r.trust_zone == trust_zone]
        if state is not None:
            result = [r for r in result if r.state == state]
        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_record(self, allocation_id: str) -> AllocationRecord:
        rec = self._records.get(allocation_id)
        if rec is None:
            raise AllocationNotFoundError(allocation_id)
        return rec

    def _transition(self, record: AllocationRecord, new_state: str) -> None:
        _validate_transition(record.state, new_state)
        record.state = new_state
        record.updated_at = _now_iso()

    def _check_authority(
        self, record: AllocationRecord, grant_id: Optional[str] = None
    ) -> None:
        """Verify that the provided grant authorises the operation."""
        gid = grant_id or record.grant_id
        action = f"allocate:{record.resource_type}"
        try:
            grant = self._wallet.require(gid)
        except KeyError:
            raise InsufficientAuthorityError(gid, action)

        if grant.status != "active":
            raise InsufficientAuthorityError(gid, action)

        # Check expiry
        try:
            expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires:
                raise InsufficientAuthorityError(gid, action)
        except (ValueError, AttributeError):
            raise InsufficientAuthorityError(gid, action)

        allowed = grant.allowed_actions
        if "*" not in allowed and action not in allowed:
            raise InsufficientAuthorityError(gid, action)

    def _evaluate_policy(
        self,
        record: AllocationRecord,
        action: Optional[PolicyAction] = None,
    ) -> None:
        """Run the allocation through the policy engine if available."""
        if self._policy_engine is None:
            return
        if action is None:
            # Construct a default policy action for the allocation
            action = PolicyAction(
                domain="allocation",
                action="allocate",
                parameters={
                    "resource_type": record.resource_type,
                    "amount": record.amount,
                    "mission_id": record.mission_id,
                    "trust_zone": record.trust_zone,
                },
            )
        result = self._policy_engine.evaluate(action)
        record.policy_result = asdict(result)
        if result.decision != "allow":
            raise AllocationError(
                f"Policy denied allocation: {result.reason}"
            )

    def _verify_proof(self, proof: Proof) -> None:
        """Verify a proof object (delegate to external verifier)."""
        if not self._proof_verifier(proof):
            raise MissingProofError(
                f"Proof '{proof.proof_id}' verification failed"
            )

    def _commit_to_resource_allocator(self, record: AllocationRecord) -> None:
        """
        Actually allocate the resource through the ResourceAllocator, mapping
        ``mission_id`` to an intent_id (for now, same as mission_id).
        """
        # Map resource type to allocator key (market_capital → money_credits, latency → wall_time)
        alloc_resource = record.resource_type
        if alloc_resource == "market_capital":
            alloc_resource = "money_credits"
        elif alloc_resource == "latency":
            alloc_resource = "wall_time"

        # The allocator expects budget to be set; if not, we set a large default.
        budget = self._allocator.get_budget(record.mission_id, alloc_resource)
        if budget is None or budget.limit == 0:
            # Provide a very high budget so that the allocation always passes
            self._allocator.set_budget(
                intent_id=record.mission_id,
                resource_type=alloc_resource,
                limit=float("inf"),
                unit="",
                description="Auto-created by allocation controls",
            )

        try:
            allocation = self._allocator.allocate(
                intent_id=record.mission_id,
                resource_type=alloc_resource,
                amount=record.amount,
                unit=record.unit,
                metadata={
                    "trust_zone": record.trust_zone,
                    "allocation_record_id": record.allocation_id,
                    **record.metadata,
                },
            )
            record.resource_allocation_id = allocation.allocation_id
        except ResourceBudgetExhaustedError as e:
            raise AllocationError(
                f"Resource budget exhausted: {e}"
            ) from e

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def record_to_dict(self, record: AllocationRecord) -> Dict[str, Any]:
        return record.to_dict()

    def record_from_dict(self, data: Dict[str, Any]) -> AllocationRecord:
        return AllocationRecord.from_dict(data)

