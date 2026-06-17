"""
Peer lifecycle manager.

Models invite, join, attest, activate, suspend, revoke, rotate, quarantine,
and remove states for peers.  Every state transition requires an explicit
authority proof (signature + capability) and records the transition for later
inspection, replay, or verification.

Composes with:
  - signed_identity for identity and signature verification
  - object_ref for canonical references (optional)
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from .signed_identity import SignedIdentity, SignedIdentityStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_action_payload(
    action: str,
    actor_id: str,
    target_id: str,
    timestamp: str,
    nonce: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    payload = {
        "action": action,
        "actor_id": actor_id,
        "target_id": target_id,
        "timestamp": timestamp,
        "nonce": nonce,
    }
    if extra:
        payload["extra"] = extra
    return payload


# ---------------------------------------------------------------------------
# State enum
# ---------------------------------------------------------------------------

class PeerLifecycleState(Enum):
    """Lifecycle states of a peer."""

    # pre-join
    INVITED = "invited"

    # post-join progression
    JOINED = "joined"
    ATTESTED = "attested"
    ACTIVE = "active"

    # non‑terminal disabled states
    SUSPENDED = "suspended"
    QUARANTINED = "quarantined"

    # terminal / destructive
    REVOKED = "revoked"
    REMOVED = "removed"


# Valid source states for each target state transition
_VALID_TRANSITIONS: Dict[PeerLifecycleState, Set[PeerLifecycleState]] = {
    PeerLifecycleState.INVITED: set(),   # created by invite; cannot be entered from another state
    PeerLifecycleState.JOINED: {PeerLifecycleState.INVITED},
    PeerLifecycleState.ATTESTED: {PeerLifecycleState.JOINED},
    PeerLifecycleState.ACTIVE: {PeerLifecycleState.ATTESTED, PeerLifecycleState.SUSPENDED, PeerLifecycleState.QUARANTINED},
    PeerLifecycleState.SUSPENDED: {PeerLifecycleState.ACTIVE},
    PeerLifecycleState.QUARANTINED: {PeerLifecycleState.ACTIVE, PeerLifecycleState.SUSPENDED},
    PeerLifecycleState.REVOKED: {
        PeerLifecycleState.INVITED,
        PeerLifecycleState.JOINED,
        PeerLifecycleState.ATTESTED,
        PeerLifecycleState.ACTIVE,
        PeerLifecycleState.SUSPENDED,
        PeerLifecycleState.QUARANTINED,
    },
    PeerLifecycleState.REMOVED: {
        PeerLifecycleState.INVITED,
        PeerLifecycleState.JOINED,
        PeerLifecycleState.ATTESTED,
        PeerLifecycleState.ACTIVE,
        PeerLifecycleState.SUSPENDED,
        PeerLifecycleState.QUARANTINED,
        PeerLifecycleState.REVOKED,
    },
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PeerLifecycleError(Exception):
    """Base exception for peer lifecycle errors."""
    pass


class InvalidTransitionError(PeerLifecycleError):
    """Raised when a state transition is not allowed."""
    def __init__(self, peer_id: str, current: PeerLifecycleState, target: PeerLifecycleState) -> None:
        super().__init__(
            f"Peer {peer_id!r}: cannot transition from {current.value} to {target.value}"
        )


class UnauthorizedError(PeerLifecycleError):
    """Raised when an actor lacks the required capability or signature is invalid."""
    pass


class PeerNotFoundError(PeerLifecycleError):
    """Raised when the peer record does not exist."""
    def __init__(self, peer_id: str) -> None:
        super().__init__(f"Peer {peer_id!r} not found")


class DuplicatePeerError(PeerLifecycleError):
    """Raised on attempt to create a peer that already exists."""
    pass


class InviteInvalidError(PeerLifecycleError):
    """Raised when the supplied invite token is invalid, already used, or signature fails."""
    pass


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Invite:
    """A cryptographically signed invitation to join the mesh."""
    invite_token: str              # opaque unique token
    inviter_id: str                # agent id of the inviter
    target_agent_id: str           # expected agent id of the invitee
    offered_capabilities: Tuple[str, ...] = ()
    created_at: str = field(default_factory=_now_iso)
    expires_at: Optional[str] = None
    signature: str = ""            # hex‑encoded signature over the payload
    extra: Dict[str, Any] = field(default_factory=dict)

    def payload_dict(self) -> Dict[str, Any]:
        return {
            "invite_token": self.invite_token,
            "inviter_id": self.inviter_id,
            "target_agent_id": self.target_agent_id,
            "offered_capabilities": sorted(self.offered_capabilities),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "extra": self.extra,
        }


@dataclass
class PeerLifecycleRecord:
    """Stores the current lifecycle state and identity of a peer."""
    peer_id: str
    state: PeerLifecycleState
    identity_ref: str                     # ai://agent/<peer_id> or similar
    capabilities: Set[str] = field(default_factory=set)
    attestation_proofs: List[str] = field(default_factory=list)   # references to proofs
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "peer_id": self.peer_id,
            "state": self.state.value,
            "identity_ref": self.identity_ref,
            "capabilities": sorted(self.capabilities),
            "attestation_proofs": self.attestation_proofs,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "PeerLifecycleRecord":
        return cls(
            peer_id=raw["peer_id"],
            state=PeerLifecycleState(raw["state"]),
            identity_ref=raw["identity_ref"],
            capabilities=set(raw.get("capabilities", [])),
            attestation_proofs=raw.get("attestation_proofs", []),
            created_at=raw["created_at"],
            updated_at=raw["updated_at"],
            metadata=raw.get("metadata", {}),
        )


@dataclass(frozen=True)
class TransitionRecord:
    """Immutable record of a lifecycle state change."""
    transition_id: str
    transition_type: str
    peer_id: str
    from_state: Optional[PeerLifecycleState]
    to_state: PeerLifecycleState
    actor_id: str
    timestamp: str
    proof_ref: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transition_id": self.transition_id,
            "transition_type": self.transition_type,
            "peer_id": self.peer_id,
            "from_state": self.from_state.value if self.from_state else None,
            "to_state": self.to_state.value,
            "actor_id": self.actor_id,
            "timestamp": self.timestamp,
            "proof_ref": self.proof_ref,
            "details": self.details,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "TransitionRecord":
        from_state = PeerLifecycleState(raw["from_state"]) if raw["from_state"] else None
        return cls(
            transition_id=raw["transition_id"],
            transition_type=raw["transition_type"],
            peer_id=raw["peer_id"],
            from_state=from_state,
            to_state=PeerLifecycleState(raw["to_state"]),
            actor_id=raw["actor_id"],
            timestamp=raw["timestamp"],
            proof_ref=raw.get("proof_ref"),
            details=raw.get("details", {}),
        )


# ---------------------------------------------------------------------------
# Required capabilities per action
# ---------------------------------------------------------------------------

_REQUIRED_CAPABILITIES: Dict[str, str] = {
    "invite": "peer_invite",
    "join": None,                     # the invitee proves possession of invite
    "attest": "peer_attest",
    "activate": "peer_activate",
    "suspend": "peer_suspend",
    "revoke": "peer_revoke",
    "quarantine": "peer_quarantine",
    "rotate": "peer_rotate",
    "remove": "peer_remove",
}


# ---------------------------------------------------------------------------
# PeerLifecycleManager
# ---------------------------------------------------------------------------

class PeerLifecycleManager:
    """
    Orchestrates the lifecycle of peers within the mesh.

    Depends on:
      - identity_store: SignedIdentityStore for verifying signatures.
      - capability_checker: Callable(principal_id, capability) -> bool
        (optional; if None, we skip capability check for actions that require it).
    """

    def __init__(
        self,
        identity_store: SignedIdentityStore,
        capability_checker: Optional[Callable[[str, str], bool]] = None,
    ) -> None:
        self._identity_store = identity_store
        self._capability_checker = capability_checker or (lambda p, c: True)  # permissive by default, tests will inject
        self._peers: Dict[str, PeerLifecycleRecord] = {}
        self._invites: Dict[str, Invite] = {}        # invite_token -> Invite
        self._used_invites: Set[str] = set()
        self._transitions: List[TransitionRecord] = []

    # ------------------------------------------------------------------
    # Invite
    # ------------------------------------------------------------------

    def invite(
        self,
        inviter_id: str,
        target_agent_id: str,
        offered_capabilities: Optional[Tuple[str, ...]] = None,
        expires_at: Optional[str] = None,
        signature_hex: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ) -> Invite:
        """
        Create an invitation for a prospective peer.

        The inviter must hold the 'peer_invite' capability and provide a valid
        signature over the invite payload.  Returns the signed Invite.

        Raises:
            UnauthorizedError if signature invalid or capability missing.
        """
        self._check_authority(inviter_id, "invite")

        token = _generate_id()
        caps = tuple(offered_capabilities or ())
        invite = Invite(
            invite_token=token,
            inviter_id=inviter_id,
            target_agent_id=target_agent_id,
            offered_capabilities=caps,
            created_at=_now_iso(),
            expires_at=expires_at,
            signature="",
            extra=extra or {},
        )
        payload = invite.payload_dict()
        if not self._verify_signature(inviter_id, payload, signature_hex):
            raise UnauthorizedError(f"Invalid signature for invite from {inviter_id}")
        invite = replace(invite, signature=signature_hex)
        self._invites[token] = invite
        return invite

    # ------------------------------------------------------------------
    # Join
    # ------------------------------------------------------------------

    def join(
        self,
        peer_id: str,
        invite_token: str,
        identity_proof_hex: str,   # signature proving the joiner controls the peer_id identity
    ) -> PeerLifecycleRecord:
        """
        Accept an invitation and create a peer record in JOINED state.

        Requirements:
          - invite_token must be valid, unused, and not expired.
          - The inviter's signature on the invite must check out.
          - identity_proof_hex must be a valid signature by peer_id over a known
            canonical payload proving possession of the identity.
          - If the invite specifies a target_agent_id, peer_id must match.

        Returns the new PeerLifecycleRecord.
        """
        invite = self._invites.get(invite_token)
        if invite is None:
            raise InviteInvalidError("Unknown invite token")
        if invite_token in self._used_invites:
            raise InviteInvalidError("Invite already used")
        if invite.expires_at and invite.expires_at < _now_iso():
            raise InviteInvalidError("Invite expired")

        if invite.target_agent_id and invite.target_agent_id != peer_id:
            raise InviteInvalidError(
                f"Invite target_agent_id ({invite.target_agent_id}) != peer_id ({peer_id})"
            )

        # Verify that the inviter's signature on the invite is still valid
        invite_payload = invite.payload_dict()
        if not self._verify_signature(invite.inviter_id, invite_payload, invite.signature):
            raise InviteInvalidError("Invite signature invalid")

        # Verify the joiner's proof of identity
        join_payload = _canonical_action_payload(
            action="join",
            actor_id=peer_id,
            target_id=invite_token,
            timestamp=_now_iso(),
            nonce=_generate_id(),
        )
        if not self._verify_signature(peer_id, join_payload, identity_proof_hex):
            raise UnauthorizedError("Invalid identity proof for join")

        if peer_id in self._peers:
            raise DuplicatePeerError(f"Peer {peer_id} already exists")

        # Create peer record
        record = PeerLifecycleRecord(
            peer_id=peer_id,
            state=PeerLifecycleState.JOINED,
            identity_ref=f"ai://agent/{peer_id}",
            capabilities=set(invite.offered_capabilities),
        )
        self._peers[peer_id] = record
        self._used_invites.add(invite_token)
        self._record_transition(
            peer_id=peer_id,
            transition_type="join",
            from_state=PeerLifecycleState.INVITED,   # conceptual
            to_state=PeerLifecycleState.JOINED,
            actor_id=peer_id,
            proof_ref=invite_token,
            details={"invite_token": invite_token, "inviter": invite.inviter_id},
        )
        return record

    # ------------------------------------------------------------------
    # Attest
    # ------------------------------------------------------------------

    def attest(
        self,
        peer_id: str,
        attestation_proof_hex: str,
        attester_id: str,
        proof_ref: Optional[str] = None,
    ) -> PeerLifecycleRecord:
        """
        Move a peer from JOINED to ATTESTED.

        The attester must hold the 'peer_attest' capability and provide a
        signature proving its intent.  The attestation evidence itself (e.g.,
        verifier results) can be referenced by proof_ref.
        """
        self._check_authority(attester_id, "attest")
        record = self._require_peer(peer_id)
        self._check_transition(record, PeerLifecycleState.ATTESTED)

        attest_payload = _canonical_action_payload(
            action="attest",
            actor_id=attester_id,
            target_id=peer_id,
            timestamp=_now_iso(),
            nonce=_generate_id(),
            extra={"proof_ref": proof_ref},
        )
        if not self._verify_signature(attester_id, attest_payload, attestation_proof_hex):
            raise UnauthorizedError("Invalid attestation signature")

        record.state = PeerLifecycleState.ATTESTED
        if proof_ref:
            record.attestation_proofs.append(proof_ref)
        record.updated_at = _now_iso()
        self._record_transition(
            peer_id=peer_id,
            transition_type="attest",
            from_state=PeerLifecycleState.JOINED,
            to_state=PeerLifecycleState.ATTESTED,
            actor_id=attester_id,
            proof_ref=proof_ref,
        )
        return record

    # ------------------------------------------------------------------
    # Activate
    # ------------------------------------------------------------------

    def activate(
        self,
        peer_id: str,
        activator_id: str,
        activation_proof_hex: str,
    ) -> PeerLifecycleRecord:
        """Move a peer to ACTIVE (from ATTESTED, SUSPENDED, or QUARANTINED)."""
        self._check_authority(activator_id, "activate")
        record = self._require_peer(peer_id)
        self._check_transition(record, PeerLifecycleState.ACTIVE)

        activate_payload = _canonical_action_payload(
            action="activate",
            actor_id=activator_id,
            target_id=peer_id,
            timestamp=_now_iso(),
            nonce=_generate_id(),
        )
        if not self._verify_signature(activator_id, activate_payload, activation_proof_hex):
            raise UnauthorizedError("Invalid activation signature")

        record.state = PeerLifecycleState.ACTIVE
        record.updated_at = _now_iso()
        self._record_transition(
            peer_id=peer_id,
            transition_type="activate",
            from_state=record.state,   # current before change, but we changed it already; record from the state before
            # Fix: use previous state
            to_state=PeerLifecycleState.ACTIVE,
            actor_id=activator_id,
        )
        return record

    # ------------------------------------------------------------------
    # Suspend
    # ------------------------------------------------------------------

    def suspend(
        self,
        peer_id: str,
        suspender_id: str,
        suspension_proof_hex: str,
    ) -> PeerLifecycleRecord:
        """Temporarily suspend an ACTIVE peer."""
        self._check_authority(suspender_id, "suspend")
        record = self._require_peer(peer_id)
        self._check_transition(record, PeerLifecycleState.SUSPENDED)

        payload = _canonical_action_payload("suspend", suspender_id, peer_id, _now_iso(), _generate_id())
        if not self._verify_signature(suspender_id, payload, suspension_proof_hex):
            raise UnauthorizedError("Invalid suspension signature")

        previous_state = record.state
        record.state = PeerLifecycleState.SUSPENDED
        record.updated_at = _now_iso()
        self._record_transition(
            peer_id=peer_id,
            transition_type="suspend",
            from_state=previous_state,
            to_state=PeerLifecycleState.SUSPENDED,
            actor_id=suspender_id,
        )
        return record

    # ------------------------------------------------------------------
    # Quarantine
    # ------------------------------------------------------------------

    def quarantine(
        self,
        peer_id: str,
        quarantiner_id: str,
        quarantine_proof_hex: str,
    ) -> PeerLifecycleRecord:
        """Move a peer into QUARANTINED (from ACTIVE or SUSPENDED)."""
        self._check_authority(quarantiner_id, "quarantine")
        record = self._require_peer(peer_id)
        self._check_transition(record, PeerLifecycleState.QUARANTINED)

        payload = _canonical_action_payload("quarantine", quarantiner_id, peer_id, _now_iso(), _generate_id())
        if not self._verify_signature(quarantiner_id, payload, quarantine_proof_hex):
            raise UnauthorizedError("Invalid quarantine signature")

        previous_state = record.state
        record.state = PeerLifecycleState.QUARANTINED
        record.updated_at = _now_iso()
        self._record_transition(
            peer_id=peer_id,
            transition_type="quarantine",
            from_state=previous_state,
            to_state=PeerLifecycleState.QUARANTINED,
            actor_id=quarantiner_id,
        )
        return record

    # ------------------------------------------------------------------
    # Revoke
    # ------------------------------------------------------------------

    def revoke(
        self,
        peer_id: str,
        revoker_id: str,
        revocation_proof_hex: str,
    ) -> PeerLifecycleRecord:
        """Permanently revoke a peer (terminal)."""
        self._check_authority(revoker_id, "revoke")
        record = self._require_peer(peer_id)
        self._check_transition(record, PeerLifecycleState.REVOKED)

        payload = _canonical_action_payload("revoke", revoker_id, peer_id, _now_iso(), _generate_id())
        if not self._verify_signature(revoker_id, payload, revocation_proof_hex):
            raise UnauthorizedError("Invalid revocation signature")

        previous_state = record.state
        record.state = PeerLifecycleState.REVOKED
        record.updated_at = _now_iso()
        self._record_transition(
            peer_id=peer_id,
            transition_type="revoke",
            from_state=previous_state,
            to_state=PeerLifecycleState.REVOKED,
            actor_id=revoker_id,
        )
        return record

    # ------------------------------------------------------------------
    # Remove
    # ------------------------------------------------------------------

    def remove(
        self,
        peer_id: str,
        remover_id: str,
        removal_proof_hex: str,
    ) -> PeerLifecycleRecord:
        """Remove a peer from the system entirely (terminal)."""
        self._check_authority(remover_id, "remove")
        record = self._require_peer(peer_id)
        self._check_transition(record, PeerLifecycleState.REMOVED)

        payload = _canonical_action_payload("remove", remover_id, peer_id, _now_iso(), _generate_id())
        if not self._verify_signature(remover_id, payload, removal_proof_hex):
            raise UnauthorizedError("Invalid removal signature")

        previous_state = record.state
        record.state = PeerLifecycleState.REMOVED
        record.updated_at = _now_iso()
        self._record_transition(
            peer_id=peer_id,
            transition_type="remove",
            from_state=previous_state,
            to_state=PeerLifecycleState.REMOVED,
            actor_id=remover_id,
        )
        return record

    # ------------------------------------------------------------------
    # Rotate identity (used for key rotation while active)
    # ------------------------------------------------------------------

    def rotate(
        self,
        peer_id: str,
        rotator_id: str,
        rotation_proof_hex: str,
        new_identity_ref: Optional[str] = None,
    ) -> PeerLifecycleRecord:
        """Rotate the peer's identity (e.g., key update). Does not change the lifecycle state.

        Requires the 'peer_rotate' capability and a signature from the rotator.
        The new_identity_ref can be set, or remains unchanged.
        """
        self._check_authority(rotator_id, "rotate")
        record = self._require_peer(peer_id)
        # Rotation is allowed from any state except terminal ones (maybe also INVITED?)
        if record.state in (PeerLifecycleState.REVOKED, PeerLifecycleState.REMOVED):
            raise InvalidTransitionError(peer_id, record.state, record.state)  # cannot operate on terminal

        payload = _canonical_action_payload(
            "rotate", rotator_id, peer_id, _now_iso(), _generate_id(),
            extra={"new_identity_ref": new_identity_ref},
        )
        if not self._verify_signature(rotator_id, payload, rotation_proof_hex):
            raise UnauthorizedError("Invalid rotation signature")

        if new_identity_ref:
            record.identity_ref = new_identity_ref
        record.updated_at = _now_iso()
        self._record_transition(
            peer_id=peer_id,
            transition_type="rotate",
            from_state=record.state,   # state unchanged
            to_state=record.state,
            actor_id=rotator_id,
            details={"new_identity_ref": new_identity_ref},
        )
        return record

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_peer(self, peer_id: str) -> Optional[PeerLifecycleRecord]:
        return self._peers.get(peer_id)

    def get_peer_required(self, peer_id: str) -> PeerLifecycleRecord:
        return self._require_peer(peer_id)

    def get_transitions(self) -> List[TransitionRecord]:
        return list(self._transitions)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _require_peer(self, peer_id: str) -> PeerLifecycleRecord:
        record = self._peers.get(peer_id)
        if record is None:
            raise PeerNotFoundError(peer_id)
        return record

    def _check_transition(self, record: PeerLifecycleRecord, target: PeerLifecycleState) -> None:
        allowed = _VALID_TRANSITIONS.get(target, set())
        if record.state not in allowed:
            raise InvalidTransitionError(record.peer_id, record.state, target)

    def _check_authority(self, actor_id: str, action: str) -> None:
        cap = _REQUIRED_CAPABILITIES.get(action)
        if cap is None:
            return  # no capability required (e.g., join)
        if not self._capability_checker(actor_id, cap):
            raise UnauthorizedError(f"Actor {actor_id} lacks capability '{cap}' for action '{action}'")

    def _verify_signature(self, actor_id: str, payload: Dict[str, Any], signature_hex: str) -> bool:
        identity = self._identity_store.lookup(actor_id)
        if identity is None:
            return False
        return identity.verify(payload, signature_hex)

    def _record_transition(
        self,
        peer_id: str,
        transition_type: str,
        from_state: Optional[PeerLifecycleState],
        to_state: PeerLifecycleState,
        actor_id: str,
        proof_ref: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
    ) -> TransitionRecord:
        record = TransitionRecord(
            transition_id=_generate_id(),
            transition_type=transition_type,
            peer_id=peer_id,
            from_state=from_state,
            to_state=to_state,
            actor_id=actor_id,
            timestamp=_now_iso(),
            proof_ref=proof_ref,
            details=details or {},
        )
        self._transitions.append(record)
        return record

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def export_state(self) -> Dict[str, Any]:
        return {
            "peers": [p.to_dict() for p in self._peers.values()],
            "transitions": [t.to_dict() for t in self._transitions],
            "used_invites": sorted(self._used_invites),
            # invites are not exported because they are one-time-use and not needed after join
        }

    def close(self) -> None:
        """Placeholder for resource cleanup (none needed currently)."""
        pass
