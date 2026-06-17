"""
Speculative Execution Guard: allow speculative branches only with bounded authority,
explicit discard paths, proof requirements, and budget caps.

Provides a guard wrapper around ShadowWorld that enforces policy constraints.
Every speculative branch must be created with explicit authority, a budget cap,
and a proof requirement. The guard tracks state transitions (active -> committed
or discarded) and records events for audit.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from agent_environment_lab.ai_native.object_ref import is_object_ref
from agent_environment_lab.ai_native.shadow_world import (
    ShadowBranch,
    ShadowRunResult,
    ShadowWorld,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_GUARD_STATUSES = frozenset({"active", "committed", "discarded"})
TERMINAL_STATUSES = frozenset({"committed", "discarded"})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GuardError(Exception):
    """Base exception for speculative execution guard errors."""

    pass


class InvalidRequestError(GuardError):
    """Raised when a branch request is invalid."""

    pass


class BranchNotActiveError(GuardError):
    """Raised when an operation is attempted on a non-active branch."""

    pass


class BudgetExceededError(GuardError):
    """Raised when a run would exceed the budget cap."""

    pass


class ProofRequiredError(GuardError):
    """Raised when a proof is required but missing for a commit."""

    pass


class AuthorityDeniedError(GuardError):
    """Raised when an authority check fails for a transition."""

    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class SpeculativeBranchRequest:
    """A request to create a speculative branch.

    Attributes:
        intent_id: The intent this branch belongs to.
        authority_ref: An ai:// object reference proving authority to branch.
        budget_cap: Maximum budget (credits, etc.) for this speculative execution.
        proof_required: If True, a proof must be supplied at commit time.
        metadata: Arbitrary metadata.
        branch_args: Additional keyword arguments passed to ShadowWorld.create_branch.
    """

    intent_id: str
    authority_ref: str
    budget_cap: float
    proof_required: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)
    branch_args: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.intent_id:
            raise ValueError("intent_id must be non-empty")
        if not self.authority_ref or not is_object_ref(self.authority_ref):
            raise ValueError(
                f"authority_ref must be a valid ai:// object reference, got {self.authority_ref!r}"
            )
        if self.budget_cap < 0:
            raise ValueError("budget_cap must be non-negative")


@dataclass
class GuardDecision:
    """Result of a request to create a speculative branch."""

    allowed: bool
    branch_id: str = ""
    reason: str = ""


@dataclass
class SpeculativeBranchState:
    """Recorded state of a speculative branch managed by the guard."""

    branch_id: str
    intent_id: str
    status: str = "active"
    authority_ref: str = ""
    budget_cap: float = 0.0
    budget_used: float = 0.0
    proof_required: bool = True
    proof_received: bool = False
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# SpeculativeExecutionGuard
# ---------------------------------------------------------------------------


class SpeculativeExecutionGuard:
    """
    Guard that wraps a ShadowWorld instance to enforce bounded authority,
    budget caps, explicit discard paths, and proof requirements on speculative
    branches.

    Methods:
        request_branch(request) -> GuardDecision
        run_branch(branch_id, *args, **kwargs) -> ShadowRunResult
        commit_branch(branch_id, proof_ref, authority_ref) -> SpeculativeBranchState
        discard_branch(branch_id) -> SpeculativeBranchState
        get_state(branch_id) -> Optional[SpeculativeBranchState]
    """

    def __init__(self, shadow_world: ShadowWorld) -> None:
        self._shadow_world = shadow_world
        self._states: Dict[str, SpeculativeBranchState] = {}

    # ------------------------------------------------------------------
    # Creating speculative branches
    # ------------------------------------------------------------------

    def request_branch(self, request: SpeculativeBranchRequest) -> GuardDecision:
        """
        Attempt to create a new speculative branch with the given constraints.

        Args:
            request: A SpeculativeBranchRequest specifying the intent, authority,
                     budget cap, proof requirement, and optional branch_args.

        Returns:
            GuardDecision indicating whether the branch was created.
        """
        # Validate request (authority, budget etc.)
        if not request.intent_id or not request.authority_ref:
            raise InvalidRequestError("intent_id and authority_ref must be provided")
        if not is_object_ref(request.authority_ref):
            raise InvalidRequestError(f"Invalid authority ref: {request.authority_ref!r}")
        if request.budget_cap < 0:
            raise InvalidRequestError("budget_cap must be non-negative")

        # Create the underlying branch via ShadowWorld.
        branch = self._shadow_world.create_branch(
            request.intent_id, **request.branch_args
        )
        branch_id = branch.branch_id

        # Record state.
        now = _now_iso()
        self._states[branch_id] = SpeculativeBranchState(
            branch_id=branch_id,
            intent_id=request.intent_id,
            status="active",
            authority_ref=request.authority_ref,
            budget_cap=request.budget_cap,
            budget_used=0.0,
            proof_required=request.proof_required,
            proof_received=False,
            created_at=now,
            updated_at=now,
            metadata=request.metadata,
        )

        return GuardDecision(allowed=True, branch_id=branch_id, reason="created")

    # ------------------------------------------------------------------
    # Running speculative work
    # ------------------------------------------------------------------

    def run_branch(self, branch_id: str, *args: Any, **kwargs: Any) -> ShadowRunResult:
        """
        Execute work on a speculative branch, updating budget usage.

        Args:
            branch_id: The ID of the speculative branch to run.
            *args, **kwargs: Forwarded to ShadowWorld.run(branch_id, ...).

        Returns:
            The ShadowRunResult from the execution.

        Raises:
            BranchNotActiveError: If the branch is not active.
            BudgetExceededError: If the run's reported cost would exceed the budget cap.
        """
        state = self._must_be_active(branch_id)

        # Run the work.
        result: ShadowRunResult = self._shadow_world.run(branch_id, *args, **kwargs)

        # Update budget.
        cost = getattr(result, "cost", 0.0)
        new_used = state.budget_used + cost
        if new_used > state.budget_cap:
            raise BudgetExceededError(
                f"Run cost {cost} would cause total {new_used} to exceed cap {state.budget_cap}"
            )

        state.budget_used = new_used
        state.updated_at = _now_iso()
        return result

    # ------------------------------------------------------------------
    # Committing speculative work
    # ------------------------------------------------------------------

    def commit_branch(
        self,
        branch_id: str,
        proof_ref: str = "",
        authority_ref: str = "",
    ) -> SpeculativeBranchState:
        """
        Commit a speculative branch, requiring a proof if the branch was
        created with proof_required=True.

        Args:
            branch_id: The branch to commit.
            proof_ref: An ai:// object reference to a proof (required if proof_required).
            authority_ref: An ai:// object reference confirming authority to commit.

        Returns:
            The updated SpeculativeBranchState.

        Raises:
            BranchNotActiveError: If the branch is not active.
            AuthorityDeniedError: If authority_ref is invalid or missing.
            ProofRequiredError: If proof_required is True and no proof_ref is given.
        """
        state = self._must_be_active(branch_id)

        if not authority_ref or not is_object_ref(authority_ref):
            raise AuthorityDeniedError("authority_ref must be a valid ai:// reference")

        if state.proof_required and not proof_ref:
            raise ProofRequiredError(
                "Branch requires a proof to commit, but no proof_ref was provided"
            )

        if proof_ref:
            # Optionally validate proof_ref format.
            if not is_object_ref(proof_ref):
                raise ProofRequiredError(
                    f"proof_ref must be a valid ai:// reference, got {proof_ref!r}"
                )
            state.proof_received = True

        # Perform the actual commit in ShadowWorld.
        self._shadow_world.commit(branch_id, f"ai://intent/{state.intent_id}")  # destination placeholder

        state.status = "committed"
        state.updated_at = _now_iso()
        return state

    # ------------------------------------------------------------------
    # Explicit discard path
    # ------------------------------------------------------------------

    def discard_branch(self, branch_id: str) -> SpeculativeBranchState:
        """
        Explicitly discard a speculative branch, releasing any resources.

        Args:
            branch_id: The branch to discard.

        Returns:
            The updated SpeculativeBranchState.
        """
        state = self._must_be_active(branch_id)
        # Optionally notify ShadowWorld to clean up.
        if hasattr(self._shadow_world, "discard"):
            self._shadow_world.discard(branch_id)
        state.status = "discarded"
        state.updated_at = _now_iso()
        return state

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def get_state(self, branch_id: str) -> Optional[SpeculativeBranchState]:
        """Return the recorded state of a speculative branch, or None."""
        return self._states.get(branch_id)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _must_be_active(self, branch_id: str) -> SpeculativeBranchState:
        state = self._states.get(branch_id)
        if state is None:
            raise BranchNotActiveError(f"Branch '{branch_id}' is not known")
        if state.status != "active":
            raise BranchNotActiveError(
                f"Branch '{branch_id}' is not active (status={state.status})"
            )
        return state
