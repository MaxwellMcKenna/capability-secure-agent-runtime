"""
Capability delegation ceremony: how humans and agents grant, attenuate,
delegate, and revoke authority.

This module defines the state machine for delegation ceremonies, where
a delegator (human or agent) grants authority to a delegatee, with
optional caveats, expiry, and revocation. Every state transition is
recorded as a causal event for later inspection, replay, or verification.

The ceremony follows a strict state machine:
  - proposed -> active (on acceptance)
  - active -> revoked (on revocation)
  - active -> expired (on expiry)
  - proposed -> cancelled (on cancellation by delegator)
  - proposed -> rejected (on rejection by delegatee)

All authority grants require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.schemas import validate_object


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_CEREMONY_STATES = frozenset({
    "proposed",
    "active",
    "revoked",
    "expired",
    "cancelled",
    "rejected",
})

VALID_DELEGATION_KINDS = frozenset({
    "human_to_agent",
    "agent_to_agent",
    "human_to_human",
    "agent_to_human",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DelegationCeremonyError(Exception):
    """Base exception for delegation ceremony errors."""
    pass


class InvalidCeremonyStateError(DelegationCeremonyError):
    """Raised when a state transition is invalid."""

    def __init__(self, ceremony_id: str, current_state: str, attempted_transition: str) -> None:
        self.ceremony_id = ceremony_id
        self.current_state = current_state
        self.attempted_transition = attempted_transition
        super().__init__(
            f"Cannot transition ceremony '{ceremony_id}' from state "
            f"'{current_state}' via '{attempted_transition}'"
        )


class UnknownCeremonyError(DelegationCeremonyError):
    """Raised when a ceremony ID is not found."""

    def __init__(self, ceremony_id: str) -> None:
        self.ceremony_id = ceremony_id
        super().__init__(f"Unknown delegation ceremony: {ceremony_id}")


class InvalidDelegationKindError(DelegationCeremonyError):
    """Raised when an invalid delegation kind is used."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(f"Invalid delegation kind: {kind!r}")


class PolicyDeniedError(DelegationCeremonyError):
    """Raised when a policy check denies the delegation."""

    def __init__(self, ceremony_id: str, reason: str) -> None:
        self.ceremony_id = ceremony_id
        self.reason = reason
        super().__init__(f"Policy denied delegation '{ceremony_id}': {reason}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DelegationCaveat:
    """A caveat that narrows the scope of a delegation."""
    caveat_type: str  # e.g. "max_actions", "no_irreversible", "expires", "deny_action"
    value: str  # e.g. "10", "true", "2025-01-01T00:00:00Z", "delete"
    description: str = ""


@dataclass(frozen=True)
class DelegationProof:
    """Proof that a delegation is authorized."""
    proof_type: str  # e.g. "capability_token", "human_approval", "policy_check"
    proof_id: str
    evidence: dict[str, Any] = field(default_factory=dict)
    verifier: str = ""
    confidence: float = 1.0


@dataclass(frozen=True)
class DelegationCeremonyRecord:
    """A complete record of a delegation ceremony."""
    ceremony_id: str
    delegator_id: str
    delegatee_id: str
    delegation_kind: str  # one of VALID_DELEGATION_KINDS
    intent_id: str
    capability_ref: str  # ai://capability/<id> reference
    caveats: tuple[DelegationCaveat, ...] = field(default_factory=tuple)
    proofs: tuple[DelegationProof, ...] = field(default_factory=tuple)
    state: str = "proposed"
    created_at: str = ""
    updated_at: str = ""
    expires_at: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    parent_ceremony_id: Optional[str] = None  # for delegation chains


# ---------------------------------------------------------------------------
# State transition map
# ---------------------------------------------------------------------------

_ALLOWED_TRANSITIONS: dict[str, set[str]] = {
    "proposed": {"active", "cancelled", "rejected"},
    "active": {"revoked", "expired"},
    "revoked": set(),
    "expired": set(),
    "cancelled": set(),
    "rejected": set(),
}


def _validate_transition(ceremony_id: str, current_state: str, new_state: str) -> None:
    """Validate that a state transition is allowed."""
    if current_state not in _ALLOWED_TRANSITIONS:
        raise InvalidCeremonyStateError(ceremony_id, current_state, new_state)
    if new_state not in _ALLOWED_TRANSITIONS[current_state]:
        raise InvalidCeremonyStateError(ceremony_id, current_state, new_state)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# DelegationCeremony class
# ---------------------------------------------------------------------------


class DelegationCeremony:
    """
    State machine for capability delegation ceremonies.

    Manages the lifecycle of a delegation from proposal through acceptance,
    revocation, or expiry. Integrates with CapabilityWallet for grant
    management and CausalLedger for event recording.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
    ) -> None:
        """
        Initialize the delegation ceremony manager.

        Args:
            wallet: CapabilityWallet instance for grant management.
            ledger: CausalLedger instance for event recording.
        """
        self._wallet = wallet
        self._ledger = ledger
        self._ceremonies: dict[str, DelegationCeremonyRecord] = {}

    # ------------------------------------------------------------------
    # Proposal
    # ------------------------------------------------------------------

    def propose(
        self,
        delegator_id: str,
        delegatee_id: str,
        delegation_kind: str,
        intent_id: str,
        capability_ref: str,
        *,
        caveats: Optional[list[DelegationCaveat]] = None,
        proofs: Optional[list[DelegationProof]] = None,
        expires_at: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
        parent_ceremony_id: Optional[str] = None,
        ceremony_id: Optional[str] = None,
    ) -> DelegationCeremonyRecord:
        """
        Propose a new delegation ceremony.

        Args:
            delegator_id: The entity granting authority.
            delegatee_id: The entity receiving authority.
            delegation_kind: One of VALID_DELEGATION_KINDS.
            intent_id: The intent this delegation is for.
            capability_ref: An ai://capability/<id> reference to the capability being delegated.
            caveats: Optional list of caveats narrowing the delegation.
            proofs: Optional list of proofs authorizing the delegation.
            expires_at: Optional ISO timestamp for automatic expiry.
            metadata: Optional metadata dict.
            parent_ceremony_id: Optional parent ceremony ID for delegation chains.
            ceremony_id: Optional explicit ceremony ID (auto-generated if not provided).

        Returns:
            The DelegationCeremonyRecord in 'proposed' state.

        Raises:
            InvalidDelegationKindError: If delegation_kind is not valid.
            PolicyDeniedError: If policy checks fail.
        """
        if delegation_kind not in VALID_DELEGATION_KINDS:
            raise InvalidDelegationKindError(delegation_kind)

        # Validate capability_ref
        try:
            parsed = parse_object_ref(capability_ref)
            if parsed.kind != "capability":
                raise DelegationCeremonyError(
                    f"capability_ref must be ai://capability/<id>, got ai://{parsed.kind}/<id>"
                )
        except Exception as e:
            raise DelegationCeremonyError(f"Invalid capability_ref: {e}") from e

        # Validate that the delegator holds the capability
        grant = self._wallet.get_by_token(parsed.object_id)
        if grant is None:
            raise DelegationCeremonyError(
                f"Capability token '{parsed.object_id}' not found in wallet"
            )
        if grant.status != "active":
            raise DelegationCeremonyError(
                f"Capability grant '{grant.grant_id}' is not active (status={grant.status})"
            )

        # Policy check: delegator must be the subject of the grant
        if grant.subject != delegator_id:
            raise PolicyDeniedError(
                ceremony_id or "unknown",
                f"Delegator '{delegator_id}' is not the subject of grant '{grant.grant_id}' "
                f"(subject='{grant.subject}')"
            )

        # Policy check: delegation kind must be compatible with grant
        if delegation_kind == "human_to_agent" and "*" not in grant.allowed_actions:
            # Check that the grant allows delegation-like actions
            if "delegate" not in grant.allowed_actions and "grant" not in grant.allowed_actions:
                raise PolicyDeniedError(
                    ceremony_id or "unknown",
                    f"Grant '{grant.grant_id}' does not allow delegation actions"
                )

        cid = ceremony_id or _generate_id()
        now = _now_iso()

        record = DelegationCeremonyRecord(
            ceremony_id=cid,
            delegator_id=delegator_id,
            delegatee_id=delegatee_id,
            delegation_kind=delegation_kind,
            intent_id=intent_id,
            capability_ref=capability_ref,
            caveats=tuple(caveats or []),
            proofs=tuple(proofs or []),
            state="proposed",
            created_at=now,
            updated_at=now,
            expires_at=expires_at,
            metadata=metadata or {},
            parent_ceremony_id=parent_ceremony_id,
        )

        self._ceremonies[cid] = record

        # Record event
        self._record_event(record, "ceremony.proposed")

        return record

    # ------------------------------------------------------------------
    # Acceptance
    # ------------------------------------------------------------------

    def accept(
        self,
        ceremony_id: str,
        *,
        proofs: Optional[list[DelegationProof]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DelegationCeremonyRecord:
        """
        Accept a proposed delegation ceremony.

        This transitions the ceremony to 'active' and issues a new
        capability grant to the delegatee via the wallet.

        Args:
            ceremony_id: The ID of the ceremony to accept.
            proofs: Optional additional proofs for acceptance.
            metadata: Optional metadata to merge.

        Returns:
            The updated DelegationCeremonyRecord in 'active' state.

        Raises:
            UnknownCeremonyError: If ceremony_id is not found.
            InvalidCeremonyStateError: If the ceremony is not in 'proposed' state.
        """
        record = self._get(ceremony_id)
        _validate_transition(ceremony_id, record.state, "active")

        # Parse the capability ref to get the token ID
        parsed = parse_object_ref(record.capability_ref)
        parent_grant = self._wallet.get_by_token(parsed.object_id)
        if parent_grant is None:
            raise DelegationCeremonyError(
                f"Parent capability token '{parsed.object_id}' not found"
            )

        # Attenuate the parent grant for the delegatee
        # Build caveats from the ceremony's caveats
        add_caveats: list[str] = []
        for caveat in record.caveats:
            if caveat.caveat_type == "max_actions":
                add_caveats.append(f"max_actions:{caveat.value}")
            elif caveat.caveat_type == "no_irreversible":
                add_caveats.append("no_irreversible")
            elif caveat.caveat_type == "deny_action":
                add_caveats.append(f"deny_action:{caveat.value}")
            elif caveat.caveat_type == "expires":
                add_caveats.append(f"expires:{caveat.value}")
            elif caveat.caveat_type == "no_external_communication":
                add_caveats.append("no_external_communication")
            elif caveat.caveat_type == "no_sensitive_export":
                add_caveats.append("no_sensitive_export")
            elif caveat.caveat_type == "no_financial":
                add_caveats.append("no_financial")
            elif caveat.caveat_type == "no_schedule_change":
                add_caveats.append("no_schedule_change")
            elif caveat.caveat_type == "require_param":
                add_caveats.append(f"require_param:{caveat.value}")
            elif caveat.caveat_type == "target_node":
                add_caveats.append(f"target_node:{caveat.value}")

        # Determine TTL from expires_at
        ttl_seconds: Optional[int] = None
        if record.expires_at is not None:
            try:
                expires_dt = datetime.fromisoformat(record.expires_at.replace("Z", "+00:00"))
                now_dt = datetime.now(timezone.utc)
                delta = expires_dt - now_dt
                ttl_seconds = max(int(delta.total_seconds()), 1)
            except (ValueError, AttributeError):
                ttl_seconds = 3600  # default 1 hour

        # Issue attenuated grant to delegatee
        child_grant = self._wallet.attenuate(
            grant_id=parent_grant.grant_id,
            add_caveats=add_caveats,
            ttl_seconds=ttl_seconds,
            metadata={
                "delegation_ceremony_id": ceremony_id,
                "delegator_id": record.delegator_id,
                "delegatee_id": record.delegatee_id,
                "delegation_kind": record.delegation_kind,
                "intent_id": record.intent_id,
            },
        )

        # Update the ceremony record
        now = _now_iso()
        merged_metadata = dict(record.metadata)
        if metadata:
            merged_metadata.update(metadata)
        merged_metadata["child_grant_id"] = child_grant.grant_id
        merged_metadata["child_token_id"] = child_grant.token_id

        all_proofs = list(record.proofs)
        if proofs:
            all_proofs.extend(proofs)

        updated = DelegationCeremonyRecord(
            ceremony_id=record.ceremony_id,
            delegator_id=record.delegator_id,
            delegatee_id=record.delegatee_id,
            delegation_kind=record.delegation_kind,
            intent_id=record.intent_id,
            capability_ref=record.capability_ref,
            caveats=record.caveats,
            proofs=tuple(all_proofs),
            state="active",
            created_at=record.created_at,
            updated_at=now,
            expires_at=record.expires_at,
            metadata=merged_metadata,
            parent_ceremony_id=record.parent_ceremony_id,
        )

        self._ceremonies[ceremony_id] = updated

        # Record event
        self._record_event(updated, "ceremony.accepted", evidence={
            "child_grant_id": child_grant.grant_id,
            "child_token_id": child_grant.token_id,
        })

        return updated

    # ------------------------------------------------------------------
    # Revocation
    # ------------------------------------------------------------------

    def revoke(
        self,
        ceremony_id: str,
        *,
        reason: Optional[str] = None,
        proofs: Optional[list[DelegationProof]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DelegationCeremonyRecord:
        """
        Revoke an active delegation ceremony.

        This transitions the ceremony to 'revoked' and revokes the
        child grant in the wallet.

        Args:
            ceremony_id: The ID of the ceremony to revoke.
            reason: Optional reason for revocation.
            proofs: Optional additional proofs for revocation.
            metadata: Optional metadata to merge.

        Returns:
            The updated DelegationCeremonyRecord in 'revoked' state.

        Raises:
            UnknownCeremonyError: If ceremony_id is not found.
            InvalidCeremonyStateError: If the ceremony is not in 'active' state.
        """
        record = self._get(ceremony_id)
        _validate_transition(ceremony_id, record.state, "revoked")

        # Revoke the child grant if it exists
        child_grant_id = record.metadata.get("child_grant_id")
        if child_grant_id is not None:
            try:
                self._wallet.revoke(child_grant_id, reason=reason)
            except (KeyError, ValueError) as e:
                # Grant may already be revoked or expired
                pass

        now = _now_iso()
        merged_metadata = dict(record.metadata)
        if metadata:
            merged_metadata.update(metadata)
        merged_metadata["revocation_reason"] = reason or "no reason given"

        all_proofs = list(record.proofs)
        if proofs:
            all_proofs.extend(proofs)

        updated = DelegationCeremonyRecord(
            ceremony_id=record.ceremony_id,
            delegator_id=record.delegator_id,
            delegatee_id=record.delegatee_id,
            delegation_kind=record.delegation_kind,
            intent_id=record.intent_id,
            capability_ref=record.capability_ref,
            caveats=record.caveats,
            proofs=tuple(all_proofs),
            state="revoked",
            created_at=record.created_at,
            updated_at=now,
            expires_at=record.expires_at,
            metadata=merged_metadata,
            parent_ceremony_id=record.parent_ceremony_id,
        )

        self._ceremonies[ceremony_id] = updated

        # Record event
        self._record_event(updated, "ceremony.revoked", evidence={
            "reason": reason or "no reason given",
        })

        return updated

    # ------------------------------------------------------------------
    # Cancellation
    # ------------------------------------------------------------------

    def cancel(
        self,
        ceremony_id: str,
        *,
        reason: Optional[str] = None,
        proofs: Optional[list[DelegationProof]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DelegationCeremonyRecord:
        """
        Cancel a proposed delegation ceremony (by the delegator).

        Args:
            ceremony_id: The ID of the ceremony to cancel.
            reason: Optional reason for cancellation.
            proofs: Optional additional proofs.
            metadata: Optional metadata to merge.

        Returns:
            The updated DelegationCeremonyRecord in 'cancelled' state.

        Raises:
            UnknownCeremonyError: If ceremony_id is not found.
            InvalidCeremonyStateError: If the ceremony is not in 'proposed' state.
        """
        record = self._get(ceremony_id)
        _validate_transition(ceremony_id, record.state, "cancelled")

        now = _now_iso()
        merged_metadata = dict(record.metadata)
        if metadata:
            merged_metadata.update(metadata)
        merged_metadata["cancellation_reason"] = reason or "no reason given"

        all_proofs = list(record.proofs)
        if proofs:
            all_proofs.extend(proofs)

        updated = DelegationCeremonyRecord(
            ceremony_id=record.ceremony_id,
            delegator_id=record.delegator_id,
            delegatee_id=record.delegatee_id,
            delegation_kind=record.delegation_kind,
            intent_id=record.intent_id,
            capability_ref=record.capability_ref,
            caveats=record.caveats,
            proofs=tuple(all_proofs),
            state="cancelled",
            created_at=record.created_at,
            updated_at=now,
            expires_at=record.expires_at,
            metadata=merged_metadata,
            parent_ceremony_id=record.parent_ceremony_id,
        )

        self._ceremonies[ceremony_id] = updated

        # Record event
        self._record_event(updated, "ceremony.cancelled", evidence={
            "reason": reason or "no reason given",
        })

        return updated

    # ------------------------------------------------------------------
    # Rejection
    # ------------------------------------------------------------------

    def reject(
        self,
        ceremony_id: str,
        *,
        reason: Optional[str] = None,
        proofs: Optional[list[DelegationProof]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DelegationCeremonyRecord:
        """
        Reject a proposed delegation ceremony (by the delegatee).

        Args:
            ceremony_id: The ID of the ceremony to reject.
            reason: Optional reason for rejection.
            proofs: Optional additional proofs.
            metadata: Optional metadata to merge.

        Returns:
            The updated DelegationCeremonyRecord in 'rejected' state.

        Raises:
            UnknownCeremonyError: If ceremony_id is not found.
            InvalidCeremonyStateError: If the ceremony is not in 'proposed' state.
        """
        record = self._get(ceremony_id)
        _validate_transition(ceremony_id, record.state, "rejected")

        now = _now_iso()
        merged_metadata = dict(record.metadata)
        if metadata:
            merged_metadata.update(metadata)
        merged_metadata["rejection_reason"] = reason or "no reason given"

        all_proofs = list(record.proofs)
        if proofs:
            all_proofs.extend(proofs)

        updated = DelegationCeremonyRecord(
            ceremony_id=record.ceremony_id,
            delegator_id=record.delegator_id,
            delegatee_id=record.delegatee_id,
            delegation_kind=record.delegation_kind,
            intent_id=record.intent_id,
            capability_ref=record.capability_ref,
            caveats=record.caveats,
            proofs=tuple(all_proofs),
            state="rejected",
            created_at=record.created_at,
            updated_at=now,
            expires_at=record.expires_at,
            metadata=merged_metadata,
            parent_ceremony_id=record.parent_ceremony_id,
        )

        self._ceremonies[ceremony_id] = updated

        # Record event
        self._record_event(updated, "ceremony.rejected", evidence={
            "reason": reason or "no reason given",
        })

        return updated

    # ------------------------------------------------------------------
    # Expiry check
    # ------------------------------------------------------------------

    def check_expiry(self, ceremony_id: str) -> DelegationCeremonyRecord:
        """
        Check if an active ceremony has expired and transition it if so.

        Args:
            ceremony_id: The ID of the ceremony to check.

        Returns:
            The updated DelegationCeremonyRecord (may be unchanged).

        Raises:
            UnknownCeremonyError: If ceremony_id is not found.
        """
        record = self._get(ceremony_id)

        if record.state != "active":
            return record

        if record.expires_at is None:
            return record

        try:
            expires_dt = datetime.fromisoformat(record.expires_at.replace("Z", "+00:00"))
            if expires_dt.tzinfo is None:
                expires_dt = expires_dt.replace(tzinfo=timezone.utc)
        except (ValueError, AttributeError):
            return record

        now = datetime.now(timezone.utc)
        if now <= expires_dt:
            return record

        # Transition to expired
        now_iso = _now_iso()
        updated = DelegationCeremonyRecord(
            ceremony_id=record.ceremony_id,
            delegator_id=record.delegator_id,
            delegatee_id=record.delegatee_id,
            delegation_kind=record.delegation_kind,
            intent_id=record.intent_id,
            capability_ref=record.capability_ref,
            caveats=record.caveats,
            proofs=record.proofs,
            state="expired",
            created_at=record.created_at,
            updated_at=now_iso,
            expires_at=record.expires_at,
            metadata=record.metadata,
            parent_ceremony_id=record.parent_ceremony_id,
        )

        self._ceremonies[ceremony_id] = updated

        # Record event
        self._record_event(updated, "ceremony.expired")

        return updated

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get(self, ceremony_id: str) -> Optional[DelegationCeremonyRecord]:
        """Retrieve a ceremony record by ID."""
        return self._ceremonies.get(ceremony_id)

    def _get(self, ceremony_id: str) -> DelegationCeremonyRecord:
        """Retrieve a ceremony record or raise UnknownCeremonyError."""
        record = self.get(ceremony_id)
        if record is None:
            raise UnknownCeremonyError(ceremony_id)
        return record

    def list(
        self,
        delegator_id: Optional[str] = None,
        delegatee_id: Optional[str] = None,
        state: Optional[str] = None,
        intent_id: Optional[str] = None,
    ) -> list[DelegationCeremonyRecord]:
        """
        List ceremony records, optionally filtered.

        Args:
            delegator_id: Filter by delegator.
            delegatee_id: Filter by delegatee.
            state: Filter by state (one of VALID_CEREMONY_STATES).
            intent_id: Filter by intent ID.

        Returns:
            A list of matching DelegationCeremonyRecord instances.
        """
        results: list[DelegationCeremonyRecord] = []
        for record in self._ceremonies.values():
            if delegator_id is not None and record.delegator_id != delegator_id:
                continue
            if delegatee_id is not None and record.delegatee_id != delegatee_id:
                continue
            if state is not None and record.state != state:
                continue
            if intent_id is not None and record.intent_id != intent_id:
                continue
            results.append(record)
        return results

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_event(
        self,
        record: DelegationCeremonyRecord,
        event_type: str,
        evidence: Optional[dict[str, Any]] = None,
    ) -> None:
        """Record a causal event for the ceremony transition."""
        try:
            object_ref = make_object_ref("capability", record.ceremony_id)
            self._ledger.append(
                event_type=event_type,
                actor_id=record.delegator_id,
                intent_id=record.intent_id,
                object_ref=object_ref,
                authority_ref=record.capability_ref,
                evidence={
                    "ceremony_id": record.ceremony_id,
                    "delegator_id": record.delegator_id,
                    "delegatee_id": record.delegatee_id,
                    "delegation_kind": record.delegation_kind,
                    "state": record.state,
                    "caveats": [c.caveat_type for c in record.caveats],
                    **(evidence or {}),
                },
                after_state={
                    "state": record.state,
                    "updated_at": record.updated_at,
                },
                verifier="delegation_ceremony",
                passed=True,
                metadata=record.metadata,
            )
        except Exception:
            # Event recording should not fail the operation
            pass

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self, ceremony_id: str) -> dict[str, Any]:
        """Serialize a ceremony record to a JSON-compatible dict."""
        record = self._get(ceremony_id)
        return {
            "ceremony_id": record.ceremony_id,
            "delegator_id": record.delegator_id,
            "delegatee_id": record.delegatee_id,
            "delegation_kind": record.delegation_kind,
            "intent_id": record.intent_id,
            "capability_ref": record.capability_ref,
            "caveats": [
                {
                    "caveat_type": c.caveat_type,
                    "value": c.value,
                    "description": c.description,
                }
                for c in record.caveats
            ],
            "proofs": [
                {
                    "proof_type": p.proof_type,
                    "proof_id": p.proof_id,
                    "evidence": p.evidence,
                    "verifier": p.verifier,
                    "confidence": p.confidence,
                }
                for p in record.proofs
            ],
            "state": record.state,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "expires_at": record.expires_at,
            "metadata": record.metadata,
            "parent_ceremony_id": record.parent_ceremony_id,
        }

    def from_dict(self, data: dict[str, Any]) -> DelegationCeremonyRecord:
        """Deserialize a ceremony record from a dict."""
        caveats = tuple(
            DelegationCaveat(
                caveat_type=c["caveat_type"],
                value=c["value"],
                description=c.get("description", ""),
            )
            for c in data.get("caveats", [])
        )
        proofs = tuple(
            DelegationProof(
                proof_type=p["proof_type"],
                proof_id=p["proof_id"],
                evidence=p.get("evidence", {}),
                verifier=p.get("verifier", ""),
                confidence=p.get("confidence", 1.0),
            )
            for p in data.get("proofs", [])
        )
        record = DelegationCeremonyRecord(
            ceremony_id=data["ceremony_id"],
            delegator_id=data["delegator_id"],
            delegatee_id=data["delegatee_id"],
            delegation_kind=data["delegation_kind"],
            intent_id=data["intent_id"],
            capability_ref=data["capability_ref"],
            caveats=caveats,
            proofs=proofs,
            state=data.get("state", "proposed"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            expires_at=data.get("expires_at"),
            metadata=data.get("metadata", {}),
            parent_ceremony_id=data.get("parent_ceremony_id"),
        )
        self._ceremonies[record.ceremony_id] = record
        return record

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Clean up resources."""
        self._ceremonies.clear()
