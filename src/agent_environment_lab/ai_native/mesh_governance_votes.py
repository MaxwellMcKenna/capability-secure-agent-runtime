"""Mesh governance votes: proposals for policy changes, peer admission,
emergency actions, and protocol upgrades, with quorum voting and audit trails.

All votes require explicit signature verification against a principal's
capability/proof. State transitions are explicit and recorded for later
inspection, replay, or verification.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return f"gvp_{uuid.uuid4().hex[:16]}"


# ---------------------------------------------------------------------------
# Proposal type enum
# ---------------------------------------------------------------------------

class GovernanceProposalType(Enum):
    POLICY_CHANGE = "policy_change"
    PEER_ADMISSION = "peer_admission"
    EMERGENCY_ACTION = "emergency_action"
    PROTOCOL_UPGRADE = "protocol_upgrade"


# ---------------------------------------------------------------------------
# Proposal state enum
# ---------------------------------------------------------------------------

class GovernanceProposalState(Enum):
    PENDING = "pending"
    ACTIVE = "active"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


# Valid transitions from each state
_VALID_PROPOSAL_TRANSITIONS: Dict[GovernanceProposalState, Set[GovernanceProposalState]] = {
    GovernanceProposalState.PENDING: {GovernanceProposalState.ACTIVE, GovernanceProposalState.EXPIRED},
    GovernanceProposalState.ACTIVE: {GovernanceProposalState.APPROVED, GovernanceProposalState.REJECTED, GovernanceProposalState.EXPIRED},
    GovernanceProposalState.APPROVED: set(),
    GovernanceProposalState.REJECTED: set(),
    GovernanceProposalState.EXPIRED: set(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class GovernanceVoteError(Exception):
    """Base exception for governance vote errors."""
    pass


class UnknownProposalError(GovernanceVoteError):
    """Raised when a proposal ID is unknown."""
    def __init__(self, proposal_id: str) -> None:
        self.proposal_id = proposal_id
        super().__init__(f"Unknown proposal: {proposal_id}")


class InvalidTransitionError(GovernanceVoteError):
    """Raised for invalid state transitions."""
    pass


class InvalidVoteError(GovernanceVoteError):
    """Raised when a vote is invalid (e.g. bad signature)."""
    pass


class DuplicateVoteError(GovernanceVoteError):
    """Raised when a principal votes twice on the same proposal."""
    pass


class UnauthorizedVoterError(GovernanceVoteError):
    """Raised when a principal not in the approved voter set tries to vote."""
    pass


# ---------------------------------------------------------------------------
# GovernanceVote dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GovernanceVote:
    """A single signed vote on a governance proposal."""
    proposal_id: str
    voter_id: str
    approve: bool
    signature: str  # hex-encoded signature over the vote payload
    timestamp: str = field(default_factory=_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def payload_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "voter_id": self.voter_id,
            "approve": self.approve,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> GovernanceVote:
        return cls(
            proposal_id=data["proposal_id"],
            voter_id=data["voter_id"],
            approve=data["approve"],
            signature=data["signature"],
            timestamp=data.get("timestamp", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# GovernanceProposal dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GovernanceProposal:
    """A governance proposal with its type, status, voter set, and votes."""
    proposal_id: str
    proposal_type: GovernanceProposalType
    title: str
    description: str
    details: Dict[str, Any] = field(default_factory=dict)
    author_id: str = ""
    allowed_voters: FrozenSet[str] = field(default_factory=frozenset)
    required_approvals: int = 1
    state: GovernanceProposalState = GovernanceProposalState.PENDING
    votes: Dict[str, GovernanceVote] = field(default_factory=dict)  # voter_id -> vote
    created_at: str = field(default_factory=_now_iso)
    resolved_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "proposal_type": self.proposal_type.value,
            "title": self.title,
            "description": self.description,
            "details": self.details,
            "author_id": self.author_id,
            "allowed_voters": sorted(self.allowed_voters),
            "required_approvals": self.required_approvals,
            "state": self.state.value,
            "votes": {vid: v.to_dict() for vid, v in self.votes.items()},
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> GovernanceProposal:
        votes = {}
        for voter_id, vdata in data.get("votes", {}).items():
            votes[voter_id] = GovernanceVote.from_dict(vdata)
        return cls(
            proposal_id=data["proposal_id"],
            proposal_type=GovernanceProposalType(data["proposal_type"]),
            title=data["title"],
            description=data["description"],
            details=data.get("details", {}),
            author_id=data.get("author_id", ""),
            allowed_voters=frozenset(data.get("allowed_voters", [])),
            required_approvals=data.get("required_approvals", 1),
            state=GovernanceProposalState(data["state"]),
            votes=votes,
            created_at=data.get("created_at", ""),
            resolved_at=data.get("resolved_at"),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# GovernanceVoteService
# ---------------------------------------------------------------------------

class GovernanceVoteService:
    """
    Service for managing governance proposals and votes.

    Requires a signature verification callback:
        verify_signature(principal_id: str, payload: dict, signature_hex: str) -> bool
    """

    def __init__(
        self,
        verify_signature: Callable[[str, Dict[str, Any], str], bool],
    ) -> None:
        self._verify_signature = verify_signature
        self._proposals: Dict[str, GovernanceProposal] = {}
        self._audit_log: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Proposal lifecycle
    # ------------------------------------------------------------------

    def create_proposal(
        self,
        proposal_type: GovernanceProposalType,
        title: str,
        description: str,
        author_id: str,
        allowed_voters: FrozenSet[str],
        required_approvals: int,
        details: Optional[Dict[str, Any]] = None,
        proposal_id: Optional[str] = None,
    ) -> GovernanceProposal:
        """Create a new governance proposal in PENDING state.

        The proposal is automatically moved to ACTIVE if required_approvals > 0.
        If required_approvals == 0 and there are allowed voters, it is approved immediately.
        """
        pid = proposal_id or _generate_id()
        if pid in self._proposals:
            raise GovernanceVoteError(f"Duplicate proposal id: {pid}")

        if not allowed_voters:
            raise GovernanceVoteError("allowed_voters must not be empty")

        if required_approvals < 1 or required_approvals > len(allowed_voters):
            raise GovernanceVoteError(
                f"required_approvals {required_approvals} must be between 1 and {len(allowed_voters)}"
            )

        proposal = GovernanceProposal(
            proposal_id=pid,
            proposal_type=proposal_type,
            title=title,
            description=description,
            details=details or {},
            author_id=author_id,
            allowed_voters=allowed_voters,
            required_approvals=required_approvals,
            state=GovernanceProposalState.PENDING,
            votes={},
            created_at=_now_iso(),
        )

        # Immediate activation
        proposal = self._transition(
            proposal, GovernanceProposalState.ACTIVE
        )

        self._proposals[pid] = proposal
        self._record_audit("create_proposal", {"proposal_id": pid, "author_id": author_id})
        return proposal

    def get_proposal(self, proposal_id: str) -> Optional[GovernanceProposal]:
        return self._proposals.get(proposal_id)

    def require_proposal(self, proposal_id: str) -> GovernanceProposal:
        proposal = self._proposals.get(proposal_id)
        if proposal is None:
            raise UnknownProposalError(proposal_id)
        return proposal

    # ------------------------------------------------------------------
    # Voting
    # ------------------------------------------------------------------

    def cast_vote(
        self,
        proposal_id: str,
        voter_id: str,
        approve: bool,
        signature_hex: str,
    ) -> GovernanceProposal:
        """Cast a signed vote on a governance proposal.

        The vote is only accepted if:
        - the proposal exists and is in ACTIVE state
        - the voter is in the allowed_voters set
        - the signature is valid
        - the voter has not already voted

        After casting, if the approval threshold is met, the proposal
        automatically transitions to APPROVED.  If a vote against is cast,
        it is recorded but does not automatically reject.
        """
        proposal = self.require_proposal(proposal_id)
        if proposal.state != GovernanceProposalState.ACTIVE:
            raise InvalidTransitionError(
                f"Cannot vote on proposal in state {proposal.state.value}"
            )

        if voter_id not in proposal.allowed_voters:
            raise UnauthorizedVoterError(
                f"Voter {voter_id!r} is not in the allowed voter set"
            )

        if voter_id in proposal.votes:
            raise DuplicateVoteError(f"Principal {voter_id!r} already voted")

        vote = GovernanceVote(
            proposal_id=proposal_id,
            voter_id=voter_id,
            approve=approve,
            signature=signature_hex,
            timestamp=_now_iso(),
        )

        if not self._verify_signature(voter_id, vote.payload_dict(), signature_hex):
            raise InvalidVoteError("Vote signature verification failed")

        new_votes = dict(proposal.votes)
        new_votes[voter_id] = vote
        proposal = self._update(proposal, votes=new_votes)

        # Check approval threshold
        approvals = sum(1 for v in new_votes.values() if v.approve)
        if approvals >= proposal.required_approvals:
            proposal = self._transition(proposal, GovernanceProposalState.APPROVED)
            self._record_audit("proposal_approved", {
                "proposal_id": proposal_id,
                "approvals": approvals,
                "required": proposal.required_approvals,
            })

        self._proposals[proposal_id] = proposal
        self._record_audit("cast_vote", {
            "proposal_id": proposal_id,
            "voter_id": voter_id,
            "approve": approve,
        })
        return proposal

    # ------------------------------------------------------------------
    # Manual resolution
    # ------------------------------------------------------------------

    def expire(self, proposal_id: str) -> GovernanceProposal:
        """Manually expire a proposal from PENDING or ACTIVE state."""
        proposal = self.require_proposal(proposal_id)
        if proposal.state not in (GovernanceProposalState.PENDING, GovernanceProposalState.ACTIVE):
            raise InvalidTransitionError(
                f"Cannot expire proposal in state {proposal.state.value}"
            )
        proposal = self._transition(proposal, GovernanceProposalState.EXPIRED)
        self._proposals[proposal_id] = proposal
        self._record_audit("proposal_expired", {"proposal_id": proposal_id})
        return proposal

    def reject(self, proposal_id: str) -> GovernanceProposal:
        """Reject an active proposal (terminal)."""
        proposal = self.require_proposal(proposal_id)
        if proposal.state != GovernanceProposalState.ACTIVE:
            raise InvalidTransitionError(
                f"Cannot reject proposal in state {proposal.state.value}"
            )
        proposal = self._transition(proposal, GovernanceProposalState.REJECTED)
        self._proposals[proposal_id] = proposal
        self._record_audit("proposal_rejected", {"proposal_id": proposal_id})
        return proposal

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def list_proposals(
        self,
        state: Optional[GovernanceProposalState] = None,
    ) -> List[GovernanceProposal]:
        result = list(self._proposals.values())
        if state:
            result = [p for p in result if p.state == state]
        return sorted(result, key=lambda p: p.created_at)

    def get_audit_log(self) -> List[Dict[str, Any]]:
        return list(self._audit_log)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _transition(
        self,
        proposal: GovernanceProposal,
        new_state: GovernanceProposalState,
    ) -> GovernanceProposal:
        """Transition proposal to a new state, enforcing valid transitions."""
        if new_state not in _VALID_PROPOSAL_TRANSITIONS.get(proposal.state, set()):
            raise InvalidTransitionError(
                f"Cannot transition from {proposal.state.value} to {new_state.value}"
            )
        resolved_at = _now_iso() if new_state in {GovernanceProposalState.APPROVED, GovernanceProposalState.REJECTED, GovernanceProposalState.EXPIRED} else None
        return GovernanceProposal(
            proposal_id=proposal.proposal_id,
            proposal_type=proposal.proposal_type,
            title=proposal.title,
            description=proposal.description,
            details=proposal.details,
            author_id=proposal.author_id,
            allowed_voters=proposal.allowed_voters,
            required_approvals=proposal.required_approvals,
            state=new_state,
            votes=proposal.votes,
            created_at=proposal.created_at,
            resolved_at=resolved_at,
            metadata=proposal.metadata,
        )

    def _update(self, proposal: GovernanceProposal, **kwargs) -> GovernanceProposal:
        """Return a copy of the proposal with updated fields."""
        fields = asdict(proposal)
        valid_keys = set(fields.keys())
        for k, v in kwargs.items():
            if k not in valid_keys:
                raise ValueError(f"Unknown field {k}")
            fields[k] = v
        # Ensure enum fields are correctly typed
        fields["proposal_type"] = proposal.proposal_type
        fields["state"] = proposal.state
        return GovernanceProposal(**fields)

    def _record_audit(self, action: str, details: Dict[str, Any]) -> None:
        self._audit_log.append({
            "action": action,
            "timestamp": _now_iso(),
            "details": details,
        })

    # ------------------------------------------------------------------
    # Serialization helpers (for replay/verification)
    # ------------------------------------------------------------------

    def export_all(self) -> List[Dict[str, Any]]:
        return [p.to_dict() for p in self._proposals.values()]

    def import_proposal(self, data: Dict[str, Any]) -> None:
        proposal = GovernanceProposal.from_dict(data)
        self._proposals[proposal.proposal_id] = proposal


# ---------------------------------------------------------------------------
# Pre-configured voter sets for common governance domains
# ---------------------------------------------------------------------------

def default_mesh_governance_voters(peer_ids: List[str]) -> FrozenSet[str]:
    """Return a frozenset of peer IDs as allowed voters."""
    return frozenset(peer_ids)
