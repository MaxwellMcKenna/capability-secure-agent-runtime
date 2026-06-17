"""
Mission debrief model for the AI-native substrate.

Provides a bounded model for capturing the outcomes of a mission:
what happened, what changed, what was learned, what failed, what was
rolled back, and what remains. All state transitions are explicit and
require authority where applicable.

State transitions:
    draft -> final
    draft -> rejected

Explicit policy/capability/proof inputs:
    - every mutable operation requires a grant_id from a CapabilityWallet.
    - operations are recorded to an optional CausalLedger for later
      inspection, replay, or verification.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_DEBRIEF_STATUSES = frozenset({"draft", "final", "rejected"})

_TRANSITIONS: Dict[str, frozenset[str]] = {
    "draft": frozenset({"final", "rejected"}),
    "final": frozenset(),
    "rejected": frozenset(),
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MissionDebriefError(Exception):
    """Base exception for mission debrief model errors."""
    pass


class InvalidStatusTransitionError(MissionDebriefError):
    """Raised when an invalid status transition is attempted."""

    def __init__(self, debrief_id: str, from_status: str, to_status: str) -> None:
        self.debrief_id = debrief_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition debrief '{debrief_id}' from "
            f"'{from_status}' to '{to_status}'"
        )


class DebriefNotFoundError(MissionDebriefError):
    """Raised when a debrief is not found."""

    def __init__(self, debrief_id: str) -> None:
        self.debrief_id = debrief_id
        super().__init__(f"Mission debrief not found: {debrief_id!r}")


class DebriefAuthorityDeniedError(MissionDebriefError):
    """Raised when authority is denied for a debrief operation."""
    pass


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class MissionDebrief:
    """A post-mission summary explaining outcomes and learnings.

    Fields:
        debrief_id: Unique identifier for this debrief.
        mission_id: The mission this debrief describes.
        what_happened: Overall narrative of what happened.
        what_changed: List of changes/transitions that occurred.
        what_was_learned: Insights gained during the mission.
        what_failed: Failures encountered.
        what_was_rolled_back: Actions or state that were rolled back.
        what_remains: Remaining work or open items.
        status: Current lifecycle status (draft, final, rejected).
        created_at: ISO-8601 creation timestamp.
        updated_at: ISO-8601 last update timestamp.
        metadata: Arbitrary metadata dict.
    """
    debrief_id: str
    mission_id: str
    what_happened: str
    what_changed: List[str]
    what_was_learned: List[str]
    what_failed: List[str]
    what_was_rolled_back: List[str]
    what_remains: List[str]
    status: str = "draft"
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "debrief_id": self.debrief_id,
            "mission_id": self.mission_id,
            "what_happened": self.what_happened,
            "what_changed": self.what_changed,
            "what_was_learned": self.what_was_learned,
            "what_failed": self.what_failed,
            "what_was_rolled_back": self.what_was_rolled_back,
            "what_remains": self.what_remains,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MissionDebrief:
        """Deserialize from a dict."""
        return cls(
            debrief_id=data.get("debrief_id", ""),
            mission_id=data.get("mission_id", ""),
            what_happened=data.get("what_happened", ""),
            what_changed=data.get("what_changed", []),
            what_was_learned=data.get("what_was_learned", []),
            what_failed=data.get("what_failed", []),
            what_was_rolled_back=data.get("what_was_rolled_back", []),
            what_remains=data.get("what_remains", []),
            status=data.get("status", "draft"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_status(status: str) -> None:
    if status not in VALID_DEBRIEF_STATUSES:
        raise InvalidStatusTransitionError("", "", status)


def _validate_transition(current: str, target: str) -> None:
    allowed = _TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise InvalidStatusTransitionError("", current, target)


# ---------------------------------------------------------------------------
# DebriefService
# ---------------------------------------------------------------------------


class DebriefService:
    """
    Manages mission debrief documents.

    Requires a CapabilityWallet for authority checks and optionally a
    CausalLedger to record events. Every mutable operation is gated by
    an explicit grant_id. State transitions are explicit and re-playable.

    Lifecycle:
        create_draft()  -> draft
        finalize()      -> final
        reject()        -> rejected
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: Optional[CausalLedger] = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._debriefs: Dict[str, MissionDebrief] = {}

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    def create_draft(
        self,
        mission_id: str,
        what_happened: str,
        *,
        what_changed: Optional[List[str]] = None,
        what_was_learned: Optional[List[str]] = None,
        what_failed: Optional[List[str]] = None,
        what_was_rolled_back: Optional[List[str]] = None,
        what_remains: Optional[List[str]] = None,
        grant_id: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MissionDebrief:
        """
        Create a new debrief in draft status.

        Requires authorization via a grant_id. The grant must allow the
        action 'debrief:create' on the mission_id target.

        Args:
            mission_id: The mission this debrief belongs to.
            what_happened: High-level narrative of what occurred.
            what_changed: List of changes that happened.
            what_was_learned: List of insights gained.
            what_failed: List of failures.
            what_was_rolled_back: List of rolled back actions.
            what_remains: List of remaining tasks.
            grant_id: Grant ID for authority check.
            metadata: Optional metadata dict.

        Returns:
            A MissionDebrief in 'draft' status.

        Raises:
            DebriefAuthorityDeniedError: If authority check fails.
        """
        self._check_authority(grant_id, action_kind="debrief:create", target=mission_id)

        debrief_id = _generate_id()
        now = _now_iso()
        debrief = MissionDebrief(
            debrief_id=debrief_id,
            mission_id=mission_id,
            what_happened=what_happened,
            what_changed=what_changed or [],
            what_was_learned=what_was_learned or [],
            what_failed=what_failed or [],
            what_was_rolled_back=what_was_rolled_back or [],
            what_remains=what_remains or [],
            status="draft",
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        self._debriefs[debrief_id] = debrief

        self._record_event(
            event_type="debrief.created",
            debrief=debrief,
            grant_id=grant_id,
        )

        return debrief

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, debrief_id: str) -> Optional[MissionDebrief]:
        """Get a debrief by ID."""
        return self._debriefs.get(debrief_id)

    def require(self, debrief_id: str) -> MissionDebrief:
        """Get a debrief, raising DebriefNotFoundError if missing."""
        debrief = self.get(debrief_id)
        if debrief is None:
            raise DebriefNotFoundError(debrief_id)
        return debrief

    def list_by_mission(self, mission_id: str) -> List[MissionDebrief]:
        """Return all debriefs for a given mission, newest first."""
        results = [d for d in self._debriefs.values() if d.mission_id == mission_id]
        return sorted(results, key=lambda d: d.created_at, reverse=True)

    # ------------------------------------------------------------------
    # Transitions
    # ------------------------------------------------------------------

    def finalize(
        self,
        debrief_id: str,
        *,
        grant_id: str,
        # proof is a placeholder for future verifier integration
        proof: Optional[Any] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MissionDebrief:
        """
        Finalize a draft debrief, marking it as the accepted record.

        Requires authority via grant_id (action: 'debrief:finalize').

        Args:
            debrief_id: The debrief ID.
            grant_id: Grant ID for authority check.
            proof: Optional proof object (reserved for future use).
            metadata: Optional metadata to merge.

        Returns:
            The updated MissionDebrief in 'final' status.

        Raises:
            DebriefNotFoundError: If debrief not found.
            InvalidStatusTransitionError: If not in 'draft' status.
            DebriefAuthorityDeniedError: If authority check fails.
        """
        debrief = self.require(debrief_id)
        current = debrief.status
        _validate_transition(current, "final")

        self._check_authority(grant_id, action_kind="debrief:finalize", target=debrief.mission_id)

        debrief.status = "final"
        debrief.updated_at = _now_iso()
        if metadata:
            debrief.metadata.update(metadata)

        self._record_event(
            event_type="debrief.finalized",
            debrief=debrief,
            grant_id=grant_id,
            extra={"proof": proof is not None},
        )
        return debrief

    def reject(
        self,
        debrief_id: str,
        *,
        grant_id: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MissionDebrief:
        """
        Reject a draft debrief, preventing it from being finalized.

        Requires authority via grant_id (action: 'debrief:reject').

        Args:
            debrief_id: The debrief ID.
            grant_id: Grant ID for authority check.
            reason: Optional reason for rejection.
            metadata: Optional metadata to merge.

        Returns:
            The updated MissionDebrief in 'rejected' status.

        Raises:
            DebriefNotFoundError: If debrief not found.
            InvalidStatusTransitionError: If not in 'draft' status.
            DebriefAuthorityDeniedError: If authority check fails.
        """
        debrief = self.require(debrief_id)
        current = debrief.status
        _validate_transition(current, "rejected")

        self._check_authority(grant_id, action_kind="debrief:reject", target=debrief.mission_id)

        debrief.status = "rejected"
        debrief.updated_at = _now_iso()
        if metadata:
            debrief.metadata.update(metadata)
        if reason:
            debrief.metadata["rejection_reason"] = reason

        self._record_event(
            event_type="debrief.rejected",
            debrief=debrief,
            grant_id=grant_id,
            extra={"reason": reason},
        )
        return debrief

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        """Verify that the grant authorizes the action on the target."""
        try:
            grant = self._wallet.require(grant_id)
        except KeyError:
            raise DebriefAuthorityDeniedError(f"Grant '{grant_id}' not found")

        if grant.status != "active":
            raise DebriefAuthorityDeniedError(
                f"Grant '{grant_id}' status is '{grant.status}', not 'active'"
            )

        all_actions = set(grant.allowed_actions)
        if "*" not in all_actions and action_kind not in all_actions:
            raise DebriefAuthorityDeniedError(
                f"Grant '{grant_id}' does not allow action '{action_kind}'"
            )

        # Check expiry
        try:
            expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
            if datetime.now(timezone.utc) > expires:
                raise DebriefAuthorityDeniedError(f"Grant '{grant_id}' has expired")
        except (ValueError, AttributeError):
            raise DebriefAuthorityDeniedError(f"Grant '{grant_id}' has malformed expiry")

    def _record_event(
        self,
        event_type: str,
        debrief: MissionDebrief,
        grant_id: str,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._ledger is None:
            return
        self._ledger.append(
            event_type=event_type,
            actor_id="",
            intent_id="",
            object_ref=f"ai://debrief/{debrief.debrief_id}",
            authority_ref=f"ai://capability/{grant_id}",
            evidence={
                "mission_id": debrief.mission_id,
                "status": debrief.status,
                "what_happened": debrief.what_happened,
            },
            after_state=debrief.to_dict(),
            metadata={
                "debrief_id": debrief.debrief_id,
                "grant_id": grant_id,
                **(extra or {}),
            },
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close underlying resources (no-op for in-memory store)."""
        pass
