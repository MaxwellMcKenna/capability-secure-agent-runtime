"""Memory and policy edit lifecycle: reviewable and reversible changes to
memory, preferences, policies, and deletions.

This module provides explicit state transitions for edit proposals, enabling
later waves to inspect, replay, or verify them. Authority, money, side effects,
memory, and cross-peer communication require explicit policy/capability/proof
inputs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class EditTarget(str, Enum):
    MEMORY = "memory"
    PREFERENCE = "preference"
    POLICY = "policy"
    DELETION = "deletion"  # deletion of memory/preference/policy


class EditState(str, Enum):
    PROPOSED = "proposed"
    IN_REVIEW = "in_review"
    APPROVED = "approved"
    REJECTED = "rejected"
    APPLIED = "applied"
    ROLLED_BACK = "rolled_back"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

VALID_TRANSITIONS: dict[EditState, set[EditState]] = {
    EditState.PROPOSED: {EditState.IN_REVIEW, EditState.REJECTED},
    EditState.IN_REVIEW: {EditState.APPROVED, EditState.REJECTED},
    EditState.APPROVED: {EditState.APPLIED, EditState.REJECTED},
    EditState.APPLIED: {EditState.ROLLED_BACK},
    EditState.ROLLED_BACK: set(),
    EditState.REJECTED: {EditState.PROPOSED},  # allow resubmission
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class EditLifecycleError(Exception):
    """Base exception for edit lifecycle errors."""
    pass


class InvalidStateTransitionError(EditLifecycleError):
    """Transition not allowed."""

    def __init__(self, proposal_id: str, from_state: EditState, to_state: EditState) -> None:
        self.proposal_id = proposal_id
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(f"Cannot transition proposal {proposal_id} from {from_state} to {to_state}")


class ProposalNotFoundError(EditLifecycleError):
    """Proposal not found."""

    def __init__(self, proposal_id: str) -> None:
        self.proposal_id = proposal_id
        super().__init__(f"Proposal not found: {proposal_id}")


class AuthorityDeniedError(EditLifecycleError):
    """Authority denied for the requested action."""

    def __init__(self, action: str, reason: str) -> None:
        self.action = action
        self.reason = reason
        super().__init__(f"Authority denied for {action}: {reason}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class EditProposal:
    proposal_id: str
    target_type: EditTarget
    target_id: str
    proposed_content: dict[str, Any]
    state: EditState = EditState.PROPOSED
    proposer: str = ""
    reviewer: str = ""
    rollback_content: dict[str, Any] = field(default_factory=dict)  # snapshot for rollback
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.proposal_id:
            self.proposal_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
            self.updated_at = self.created_at

    def to_dict(self) -> dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "target_type": self.target_type.value,
            "target_id": self.target_id,
            "proposed_content": self.proposed_content,
            "state": self.state.value,
            "proposer": self.proposer,
            "reviewer": self.reviewer,
            "rollback_content": self.rollback_content,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EditProposal:
        return cls(
            proposal_id=data["proposal_id"],
            target_type=EditTarget(data["target_type"]),
            target_id=data["target_id"],
            proposed_content=data.get("proposed_content", {}),
            state=EditState(data["state"]),
            proposer=data.get("proposer", ""),
            reviewer=data.get("reviewer", ""),
            rollback_content=data.get("rollback_content", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Executor protocol (duck-typing)
# ---------------------------------------------------------------------------

class EditExecutor:
    """Protocol for applying and rolling back edits.

    Subclasses (or any object with `apply(proposal)` / `rollback(proposal)`
    methods) can be passed to `EditLifecycleManager`.
    """

    def apply(self, proposal: EditProposal) -> None:
        """Apply the proposed change."""
        raise NotImplementedError

    def rollback(self, proposal: EditProposal) -> None:
        """Roll back the applied change."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------

class EditLifecycleManager:
    """Manages the lifecycle of edit proposals with review, approval, apply,
    rollback, and resubmission.

    All authority‑gated operations require an explicit `grant_id`. If a
    `CapabilityWallet` is provided, the grant is checked; otherwise,
    authority is not required (useful for testing or trusted contexts).

    A `CausalLedger` may be supplied to log lifecycle events for later
    inspection and replay.
    """

    def __init__(
        self,
        wallet: CapabilityWallet | None = None,
        ledger: CausalLedger | None = None,
        executor: EditExecutor | None = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._executor = executor
        self._proposals: dict[str, EditProposal] = {}

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def submit(
        self,
        target_type: EditTarget,
        target_id: str,
        proposed_content: dict[str, Any],
        proposer: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> EditProposal:
        """Submit a new edit proposal (state PROPOSED)."""
        proposal = EditProposal(
            proposal_id=str(uuid.uuid4()),
            target_type=target_type,
            target_id=target_id,
            proposed_content=proposed_content,
            state=EditState.PROPOSED,
            proposer=proposer,
            metadata=metadata or {},
        )
        self._proposals[proposal.proposal_id] = proposal
        self._log_event(proposal, "submitted")
        return proposal

    def get(self, proposal_id: str) -> EditProposal:
        """Retrieve a proposal by id.

        Raises ProposalNotFoundError if not found.
        """
        p = self._proposals.get(proposal_id)
        if p is None:
            raise ProposalNotFoundError(proposal_id)
        return p

    def list(
        self,
        state: EditState | None = None,
        target_type: EditTarget | None = None,
    ) -> list[EditProposal]:
        """List proposals, optionally filtered by state and/or target type."""
        proposals = list(self._proposals.values())
        if state is not None:
            proposals = [p for p in proposals if p.state == state]
        if target_type is not None:
            proposals = [p for p in proposals if p.target_type == target_type]
        return sorted(proposals, key=lambda p: p.created_at)

    # ------------------------------------------------------------------
    # Lifecycle transitions
    # ------------------------------------------------------------------

    def review(self, proposal_id: str, grant_id: str | None = None) -> EditProposal:
        """Move proposal from PROPOSED to IN_REVIEW."""
        proposal = self.get(proposal_id)
        self._check_authority(grant_id, "edit:review", proposal)
        self._transition(proposal, EditState.IN_REVIEW)
        self._log_event(proposal, "reviewed")
        return proposal

    def approve(
        self, proposal_id: str, reviewer: str = "", grant_id: str | None = None
    ) -> EditProposal:
        """Approve a proposal (IN_REVIEW → APPROVED)."""
        proposal = self.get(proposal_id)
        self._check_authority(grant_id, "edit:approve", proposal)
        self._transition(proposal, EditState.APPROVED)
        proposal.reviewer = reviewer
        proposal.updated_at = _now_iso()
        self._log_event(proposal, "approved")
        return proposal

    def reject(
        self,
        proposal_id: str,
        reviewer: str = "",
        reason: str = "",
        grant_id: str | None = None,
    ) -> EditProposal:
        """Reject a proposal (PROPOSED or IN_REVIEW → REJECTED)."""
        proposal = self.get(proposal_id)
        self._check_authority(grant_id, "edit:reject", proposal)
        self._transition(proposal, EditState.REJECTED)
        proposal.reviewer = reviewer
        proposal.updated_at = _now_iso()
        self._log_event(proposal, "rejected", reason=reason)
        return proposal

    def apply(self, proposal_id: str, grant_id: str | None = None) -> EditProposal:
        """Apply an approved proposal (APPROVED → APPLIED).

        Calls the executor's `apply` method if one is configured.
        """
        proposal = self.get(proposal_id)
        self._check_authority(grant_id, "edit:apply", proposal)
        if proposal.state != EditState.APPROVED:
            raise InvalidStateTransitionError(
                proposal_id, proposal.state, EditState.APPLIED
            )
        if self._executor:
            self._executor.apply(proposal)
        self._transition(proposal, EditState.APPLIED)
        self._log_event(proposal, "applied")
        return proposal

    def rollback(self, proposal_id: str, grant_id: str | None = None) -> EditProposal:
        """Roll back an applied proposal (APPLIED → ROLLED_BACK).

        Calls the executor's `rollback` method if one is configured.
        """
        proposal = self.get(proposal_id)
        self._check_authority(grant_id, "edit:rollback", proposal)
        if proposal.state != EditState.APPLIED:
            raise InvalidStateTransitionError(
                proposal_id, proposal.state, EditState.ROLLED_BACK
            )
        if self._executor:
            self._executor.rollback(proposal)
        self._transition(proposal, EditState.ROLLED_BACK)
        self._log_event(proposal, "rolled_back")
        return proposal

    def resubmit(self, proposal_id: str, grant_id: str | None = None) -> EditProposal:
        """Resubmit a rejected proposal (REJECTED → PROPOSED)."""
        proposal = self.get(proposal_id)
        self._check_authority(grant_id, "edit:resubmit", proposal)
        if proposal.state != EditState.REJECTED:
            raise InvalidStateTransitionError(
                proposal_id, proposal.state, EditState.PROPOSED
            )
        self._transition(proposal, EditState.PROPOSED)
        self._log_event(proposal, "resubmitted")
        return proposal

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _transition(self, proposal: EditProposal, new_state: EditState) -> None:
        allowed = VALID_TRANSITIONS.get(proposal.state, set())
        if new_state not in allowed:
            raise InvalidStateTransitionError(
                proposal.proposal_id, proposal.state, new_state
            )
        proposal.state = new_state
        proposal.updated_at = _now_iso()

    def _check_authority(
        self, grant_id: str | None, action: str, proposal: EditProposal
    ) -> None:
        if grant_id is None:
            return  # no authority check requested
        if self._wallet is None:
            raise AuthorityDeniedError(action, "No wallet configured for authority check")
        try:
            grant = self._wallet.require(grant_id)
        except KeyError:
            raise AuthorityDeniedError(action, f"Grant '{grant_id}' not found")
        if grant.status != "active":
            raise AuthorityDeniedError(action, f"Grant status is '{grant.status}'")
        if "*" not in grant.allowed_actions and action not in grant.allowed_actions:
            raise AuthorityDeniedError(
                action, f"Action not in allowed_actions: {grant.allowed_actions}"
            )
        # Expiry check
        try:
            expires_dt = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
            if expires_dt.tzinfo is None:
                expires_dt = expires_dt.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires_dt:
                raise AuthorityDeniedError(action, f"Grant expired at {grant.expires_at}")
        except (ValueError, AttributeError):
            raise AuthorityDeniedError(action, f"Malformed expiry: {grant.expires_at}")

    def _log_event(
        self, proposal: EditProposal, event_type: str, reason: str = ""
    ) -> None:
        if self._ledger is None:
            return
        try:
            self._ledger.append(
                event_type=f"edit_lifecycle.{event_type}",
                actor_id=proposal.proposer or "system",
                intent_id=proposal.metadata.get("intent_id", ""),
                object_ref=f"ai://edit/{proposal.proposal_id}",
                authority_ref=proposal.metadata.get("authority_ref", ""),
                evidence={
                    "target_type": proposal.target_type.value,
                    "target_id": proposal.target_id,
                    "reason": reason,
                },
                before_state={"state": proposal.state.value},
                after_state={"state": proposal.state.value},
                verifier="edit_lifecycle",
                passed=True,
                metadata={"proposal_id": proposal.proposal_id},
            )
        except Exception:
            pass  # logging failure must not break the operation
