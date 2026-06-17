"""
Quorum revocation: multi-authority capability/grant revocation with explicit
policies and state transitions.

Supports revocation policies:
- single_issuer: only the original issuer may revoke (the "one issuer" case)
- quorum: requires a threshold of authorized principals to approve revocation
- domain_owner: only the owner of the target trust domain may revoke
- emergency_stop: a designated emergency authority may revoke unilaterally

All authority-based actions require explicit policy, capability references,
and verifiable proofs (signatures). State transitions are modeled as explicit
dataclass fields and are enforced by the RevocationService, making them
inspectable, replayable, and verifiable by later waves.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return f"rev_req_{uuid.uuid4().hex[:16]}"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class QuorumRevocationError(Exception):
    """Base exception for quorum revocation errors."""
    pass


class UnknownRevocationRequestError(QuorumRevocationError):
    """Raised when an unknown revocation request id is used."""
    def __init__(self, request_id: str) -> None:
        super().__init__(f"Unknown revocation request: {request_id}")


class InvalidPolicyError(QuorumRevocationError):
    """Raised when a revocation policy is invalid."""
    pass


class InvalidProofError(QuorumRevocationError):
    """Raised when a proof (signature) does not validate."""
    pass


class UnauthorizedRevocationError(QuorumRevocationError):
    """Raised when a principal lacks authority to perform an action."""
    pass


class InvalidTransitionError(QuorumRevocationError):
    """Raised on illegal state transitions."""
    pass


class DuplicateVoteError(QuorumRevocationError):
    """Raised when a principal tries to vote more than once."""
    pass


class QuorumNotMetError(QuorumRevocationError):
    """Raised when a finalization is attempted without quorum."""
    pass


class RequestExpiredError(QuorumRevocationError):
    """Raised when a request has passed its expiry."""
    pass


# ---------------------------------------------------------------------------
# Revocation state
# ---------------------------------------------------------------------------

class RevocationRequestState(Enum):
    """State of a revocation request."""
    PENDING = "pending"
    COLLECTING = "collecting"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


# Valid state transitions
_VALID_TRANSITIONS: Dict[RevocationRequestState, Set[RevocationRequestState]] = {
    RevocationRequestState.PENDING: {
        RevocationRequestState.COLLECTING,
        RevocationRequestState.APPROVED,
        RevocationRequestState.REJECTED,
        RevocationRequestState.EXPIRED,
    },
    RevocationRequestState.COLLECTING: {
        RevocationRequestState.APPROVED,
        RevocationRequestState.REJECTED,
        RevocationRequestState.EXPIRED,
    },
    RevocationRequestState.APPROVED: set(),
    RevocationRequestState.REJECTED: set(),
    RevocationRequestState.EXPIRED: set(),
}


# ---------------------------------------------------------------------------
# Revocation policy types
# ---------------------------------------------------------------------------

class RevocationPolicyType(Enum):
    """Kinds of revocation policies."""
    SINGLE_ISSUER = "single_issuer"
    QUORUM = "quorum"
    DOMAIN_OWNER = "domain_owner"
    EMERGENCY_STOP = "emergency_stop"


# ---------------------------------------------------------------------------
# Policy dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RevocationPolicy:
    """
    Describes who may revoke a capability grant.

    Fields vary by policy_type:
      - single_issuer: issuer_id must equal the original issuer.
      - quorum: authorized_principals and quorum_threshold.
      - domain_owner: domain string; a principal verified as domain owner may act.
      - emergency_stop: emergency_authority principal id.
    """
    policy_type: RevocationPolicyType
    # single_issuer
    issuer_id: Optional[str] = None
    # quorum
    authorized_principals: FrozenSet[str] = field(default_factory=frozenset)
    quorum_threshold: int = 0
    # domain_owner
    domain: Optional[str] = None
    # emergency_stop
    emergency_authority: Optional[str] = None

    def __post_init__(self) -> None:
        if self.policy_type == RevocationPolicyType.QUORUM:
            if not self.authorized_principals:
                raise InvalidPolicyError("Quorum policy requires authorized_principals")
            if self.quorum_threshold < 1 or self.quorum_threshold > len(self.authorized_principals):
                raise InvalidPolicyError(
                    f"quorum_threshold {self.quorum_threshold} must be between 1 and "
                    f"{len(self.authorized_principals)}"
                )
        if self.policy_type == RevocationPolicyType.SINGLE_ISSUER and not self.issuer_id:
            raise InvalidPolicyError("single_issuer policy requires issuer_id")
        if self.policy_type == RevocationPolicyType.DOMAIN_OWNER and not self.domain:
            raise InvalidPolicyError("domain_owner policy requires domain")
        if self.policy_type == RevocationPolicyType.EMERGENCY_STOP and not self.emergency_authority:
            raise InvalidPolicyError("emergency_stop policy requires emergency_authority")

    def to_dict(self) -> Dict[str, Any]:
        return {
            "policy_type": self.policy_type.value,
            "issuer_id": self.issuer_id,
            "authorized_principals": sorted(self.authorized_principals),
            "quorum_threshold": self.quorum_threshold,
            "domain": self.domain,
            "emergency_authority": self.emergency_authority,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RevocationPolicy":
        return cls(
            policy_type=RevocationPolicyType(data["policy_type"]),
            issuer_id=data.get("issuer_id"),
            authorized_principals=frozenset(data.get("authorized_principals", [])),
            quorum_threshold=data.get("quorum_threshold", 0),
            domain=data.get("domain"),
            emergency_authority=data.get("emergency_authority"),
        )


# ---------------------------------------------------------------------------
# Revocation vote
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RevocationVote:
    """A signed vote cast by a principal."""
    request_id: str
    voter_id: str
    approve: bool
    signature: str  # hex-encoded signature over the vote payload
    timestamp: str = field(default_factory=_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def payload_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "voter_id": self.voter_id,
            "approve": self.approve,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Revocation request
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RevocationRequest:
    """A revocation request with its policy, votes, and state."""
    request_id: str
    target_id: str  # capability token ID, grant ID, etc.
    policy: RevocationPolicy
    initiator_id: str
    state: RevocationRequestState = RevocationRequestState.PENDING
    votes: Dict[str, RevocationVote] = field(default_factory=dict)  # voter_id -> vote
    created_at: str = field(default_factory=_now_iso)
    resolved_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "target_id": self.target_id,
            "policy": self.policy.to_dict(),
            "initiator_id": self.initiator_id,
            "state": self.state.value,
            "votes": {
                voter_id: {
                    "request_id": v.request_id,
                    "voter_id": v.voter_id,
                    "approve": v.approve,
                    "signature": v.signature,
                    "timestamp": v.timestamp,
                    "metadata": v.metadata,
                }
                for voter_id, v in self.votes.items()
            },
            "created_at": self.created_at,
            "resolved_at": self.resolved_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RevocationRequest":
        votes = {}
        for voter_id, vdata in data.get("votes", {}).items():
            votes[voter_id] = RevocationVote(
                request_id=vdata["request_id"],
                voter_id=vdata["voter_id"],
                approve=vdata["approve"],
                signature=vdata["signature"],
                timestamp=vdata["timestamp"],
                metadata=vdata.get("metadata", {}),
            )
        return cls(
            request_id=data["request_id"],
            target_id=data["target_id"],
            policy=RevocationPolicy.from_dict(data["policy"]),
            initiator_id=data["initiator_id"],
            state=RevocationRequestState(data["state"]),
            votes=votes,
            created_at=data["created_at"],
            resolved_at=data.get("resolved_at"),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Revocation service
# ---------------------------------------------------------------------------

class RevocationService:
    """
    State machine for revoking capability grants under various policies.

    External dependencies are injected:
      - verify_signature: Callable that checks a signature for a principal.
        signature = verify_signature(principal_id, payload_dict, hex_signature) -> bool
      - is_domain_owner: Optional Callable(principal_id, domain) -> bool
      - is_emergency_authority: Optional Callable(principal_id) -> bool

    All approval moves go through explicit state checks and may only be
    performed by authorized principals according to the policy attached to
    the request.
    """

    def __init__(
        self,
        verify_signature: Callable[[str, Dict[str, Any], str], bool],
        is_domain_owner: Optional[Callable[[str, str], bool]] = None,
        is_emergency_authority: Optional[Callable[[str], bool]] = None,
    ) -> None:
        self._verify_signature = verify_signature
        self._is_domain_owner = is_domain_owner or (lambda principal, domain: False)
        self._is_emergency_authority = is_emergency_authority or (lambda principal: False)
        self._requests: Dict[str, RevocationRequest] = {}

    # ------------------------------------------------------------------
    # Request lifecycle
    # ------------------------------------------------------------------

    def create_request(
        self,
        target_id: str,
        policy: RevocationPolicy,
        initiator_id: str,
        request_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RevocationRequest:
        """
        Create a new revocation request.

        For single_issuer and emergency_stop policies, the request may be
        immediately evaluated; otherwise it enters COLLECTING state.
        """
        if request_id and request_id in self._requests:
            raise QuorumRevocationError(f"Duplicate request id: {request_id}")
        rid = request_id or _generate_id()
        req = RevocationRequest(
            request_id=rid,
            target_id=target_id,
            policy=policy,
            initiator_id=initiator_id,
            state=RevocationRequestState.PENDING,
            metadata=metadata or {},
        )
        # Determine initial state after creation
        if policy.policy_type in (RevocationPolicyType.SINGLE_ISSUER, RevocationPolicyType.EMERGENCY_STOP):
            # These can be approved immediately if the initiator is authorized,
            # but we defer to an explicit 'rescind' call for safety.
            # We'll keep PENDING and require a separate approve call.
            pass
        if policy.policy_type == RevocationPolicyType.QUORUM:
            req = replace(req, state=RevocationRequestState.COLLECTING)
        self._requests[rid] = req
        return req

    def get_request(self, request_id: str) -> Optional[RevocationRequest]:
        return self._requests.get(request_id)

    def require_request(self, request_id: str) -> RevocationRequest:
        req = self._requests.get(request_id)
        if req is None:
            raise UnknownRevocationRequestError(request_id)
        return req

    # ------------------------------------------------------------------
    # Voting
    # ------------------------------------------------------------------

    def cast_vote(
        self,
        request_id: str,
        voter_id: str,
        approve: bool,
        signature_hex: str,
    ) -> RevocationRequest:
        """
        Cast a signed vote on a revocation request.

        The vote is only accepted if:
        - the request exists and is in COLLECTING state
        - the voter is in the policy's authorized_principals set (for quorum)
        - the signature is valid
        - the voter has not already voted

        After casting, if the approval threshold is met, the request is
        automatically transitioned to APPROVED.  If a vote against is cast,
        it is recorded but does not automatically reject; manual rejection
        or expiry is used for that.

        Returns the updated request.
        """
        req = self.require_request(request_id)
        if req.state != RevocationRequestState.COLLECTING:
            raise InvalidTransitionError(
                f"Cannot vote on request in state {req.state.value}"
            )
        if req.policy.policy_type != RevocationPolicyType.QUORUM:
            raise InvalidPolicyError("Votes are only accepted for quorum policies")

        if voter_id not in req.policy.authorized_principals:
            raise UnauthorizedRevocationError(
                f"Voter {voter_id!r} is not in the authorized set"
            )

        if voter_id in req.votes:
            raise DuplicateVoteError(f"Principal {voter_id!r} already voted")

        vote = RevocationVote(
            request_id=request_id,
            voter_id=voter_id,
            approve=approve,
            signature=signature_hex,
        )

        if not self._verify_signature(voter_id, vote.payload_dict(), signature_hex):
            raise InvalidProofError("Vote signature verification failed")

        new_votes = dict(req.votes)
        new_votes[voter_id] = vote
        req = replace(req, votes=new_votes)

        # Check quorum after casting
        approvals = sum(1 for v in new_votes.values() if v.approve)
        if approvals >= req.policy.quorum_threshold:
            req = replace(
                req,
                state=RevocationRequestState.APPROVED,
                resolved_at=_now_iso(),
            )

        self._requests[request_id] = req
        return req

    # ------------------------------------------------------------------
    # Direct revocation for non‑quorum policies
    # ------------------------------------------------------------------

    def rescind(
        self,
        request_id: str,
        principal_id: str,
        signature_hex: str,
    ) -> RevocationRequest:
        """
        Directly approve a revocation request by an authorized principal.

        Allowed for single_issuer, domain_owner, and emergency_stop policies.
        The principal must provide a valid signature over the rescind action,
        and the service verifies policy-specific authority.

        Returns the updated request (APPROVED or raises).
        """
        req = self.require_request(request_id)
        if req.state not in (RevocationRequestState.PENDING, RevocationRequestState.COLLECTING):
            raise InvalidTransitionError(
                f"Cannot rescind request in state {req.state.value}"
            )

        # Build a payload for signature verification
        rescind_payload = {
            "action": "rescind",
            "request_id": request_id,
            "principal_id": principal_id,
            "target_id": req.target_id,
            "timestamp": _now_iso(),
        }
        if not self._verify_signature(principal_id, rescind_payload, signature_hex):
            raise InvalidProofError("Signature verification failed for rescind action")

        # Policy-specific authority check
        policy = req.policy
        if policy.policy_type == RevocationPolicyType.SINGLE_ISSUER:
            if principal_id != policy.issuer_id:
                raise UnauthorizedRevocationError(
                    f"Only issuer {policy.issuer_id!r} may rescind; got {principal_id!r}"
                )
        elif policy.policy_type == RevocationPolicyType.DOMAIN_OWNER:
            if not self._is_domain_owner(principal_id, policy.domain or ""):
                raise UnauthorizedRevocationError(
                    f"Principal {principal_id!r} is not the owner of domain {policy.domain!r}"
                )
        elif policy.policy_type == RevocationPolicyType.EMERGENCY_STOP:
            if principal_id != policy.emergency_authority:
                raise UnauthorizedRevocationError(
                    f"Principal {principal_id!r} is not the emergency authority"
                )
        else:
            raise InvalidPolicyError("rescind is not supported for this policy type")

        # Approve
        req = replace(
            req,
            state=RevocationRequestState.APPROVED,
            resolved_at=_now_iso(),
        )
        self._requests[request_id] = req
        return req

    # ------------------------------------------------------------------
    # Manual resolution helpers
    # ------------------------------------------------------------------

    def reject(self, request_id: str) -> RevocationRequest:
        """Reject a request (only allowed from PENDING or COLLECTING)."""
        req = self.require_request(request_id)
        if req.state not in (RevocationRequestState.PENDING, RevocationRequestState.COLLECTING):
            raise InvalidTransitionError(
                f"Cannot reject request in state {req.state.value}"
            )
        req = replace(
            req,
            state=RevocationRequestState.REJECTED,
            resolved_at=_now_iso(),
        )
        self._requests[request_id] = req
        return req

    def expire(self, request_id: str) -> RevocationRequest:
        """Mark a request as expired (from PENDING or COLLECTING)."""
        req = self.require_request(request_id)
        if req.state not in (RevocationRequestState.PENDING, RevocationRequestState.COLLECTING):
            raise InvalidTransitionError(
                f"Cannot expire request in state {req.state.value}"
            )
        req = replace(
            req,
            state=RevocationRequestState.EXPIRED,
            resolved_at=_now_iso(),
        )
        self._requests[request_id] = req
        return req

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def list_requests(
        self,
        state: Optional[RevocationRequestState] = None,
    ) -> List[RevocationRequest]:
        result = list(self._requests.values())
        if state:
            result = [r for r in result if r.state == state]
        return sorted(result, key=lambda r: r.created_at)

    def get_vote(self, request_id: str, voter_id: str) -> Optional[RevocationVote]:
        req = self._requests.get(request_id)
        if req is None:
            return None
        return req.votes.get(voter_id)

    def is_approved(self, request_id: str) -> bool:
        req = self._requests.get(request_id)
        return req is not None and req.state == RevocationRequestState.APPROVED
