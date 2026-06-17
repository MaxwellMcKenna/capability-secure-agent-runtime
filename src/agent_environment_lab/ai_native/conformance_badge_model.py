"""
Conformance Badge Model for the AI-native substrate.

Issues badges for agent, instrument, verifier, store, mesh, memory, and
market conformance levels. Models explicit state transitions that later
waves can inspect, replay, or verify. Authority, side effects, and
policy decisions require explicit policy/capability/proof inputs.

State machine:
    REQUESTED --> ACTIVE         (grant)
    REQUESTED --> DENIED         (deny)
    ACTIVE    --> REVOKED        (revoke)
    ACTIVE    --> EXPIRED        (expire)
"""

from __future__ import annotations

import copy
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.reference_adapter_interface import (
    PolicyInput,
    PolicyRequiredError,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ConformanceBadgeError(Exception):
    """Base exception for conformance badge errors."""
    pass


class InvalidBadgeStateTransitionError(ConformanceBadgeError):
    """Raised when an invalid state transition is attempted."""
    pass


class BadgeNotFoundError(ConformanceBadgeError):
    """Raised when a badge is not found."""
    pass


class BadgePolicyDeniedError(ConformanceBadgeError):
    """Raised when a badge operation is denied by policy."""
    pass


class InvalidBadgeInputError(ConformanceBadgeError):
    """Raised when input parameters are invalid."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class BadgeStatus(Enum):
    """Lifecycle states of a conformance badge."""
    REQUESTED = "requested"
    ACTIVE = "active"
    REVOKED = "revoked"
    EXPIRED = "expired"
    DENIED = "denied"


class EntityType(Enum):
    """Entity types for which badges may be issued."""
    AGENT = "agent"
    INSTRUMENT = "instrument"
    VERIFIER = "verifier"
    STORE = "store"
    MESH = "mesh"
    MEMORY = "memory"
    MARKET = "market"


class BadgeLevel(Enum):
    """Conformance levels, aligned with the conformance runner."""
    CORE = "core"
    FULL = "full"
    EXTENDED = "extended"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: Dict[BadgeStatus, Set[BadgeStatus]] = {
    BadgeStatus.REQUESTED: {BadgeStatus.ACTIVE, BadgeStatus.DENIED},
    BadgeStatus.ACTIVE: {BadgeStatus.REVOKED, BadgeStatus.EXPIRED},
    BadgeStatus.REVOKED: set(),
    BadgeStatus.EXPIRED: set(),
    BadgeStatus.DENIED: set(),
}


def _validate_transition(current: BadgeStatus, next_state: BadgeStatus) -> None:
    """Raise InvalidBadgeStateTransitionError if transition is not allowed."""
    allowed = _VALID_TRANSITIONS.get(current, set())
    if next_state not in allowed:
        raise InvalidBadgeStateTransitionError(
            f"Cannot transition from '{current.value}' to '{next_state.value}'."
            f" Allowed: {[s.value for s in sorted(allowed)]}"
        )


# ---------------------------------------------------------------------------
# ConformanceBadge dataclass
# ---------------------------------------------------------------------------


@dataclass
class ConformanceBadge:
    """A conformance badge issued to an entity."""
    badge_id: str
    entity_ref: str  # canonical object reference (ai://...)
    entity_type: EntityType
    level: BadgeLevel
    status: BadgeStatus = BadgeStatus.REQUESTED
    proof_refs: Tuple[str, ...] = ()  # proof references (ai://proof/...)
    authority_ref: str = ""  # authority reference (ai://principal/...)
    requested_at: str = ""  # ISO timestamp
    granted_at: str = ""
    revoked_at: str = ""
    expired_at: str = ""
    denied_at: str = ""
    expires_at: Optional[str] = None  # optional expiration timestamp
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.badge_id:
            self.badge_id = str(uuid.uuid4())
        if not self.requested_at:
            self.requested_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "badge_id": self.badge_id,
            "entity_ref": self.entity_ref,
            "entity_type": self.entity_type.value,
            "level": self.level.value,
            "status": self.status.value,
            "proof_refs": list(self.proof_refs),
            "authority_ref": self.authority_ref,
            "requested_at": self.requested_at,
            "granted_at": self.granted_at,
            "revoked_at": self.revoked_at,
            "expired_at": self.expired_at,
            "denied_at": self.denied_at,
            "expires_at": self.expires_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConformanceBadge:
        """Deserialize from a dict."""
        return cls(
            badge_id=data["badge_id"],
            entity_ref=data["entity_ref"],
            entity_type=EntityType(data["entity_type"]),
            level=BadgeLevel(data["level"]),
            status=BadgeStatus(data.get("status", BadgeStatus.REQUESTED.value)),
            proof_refs=tuple(data.get("proof_refs", [])),
            authority_ref=data.get("authority_ref", ""),
            requested_at=data.get("requested_at", ""),
            granted_at=data.get("granted_at", ""),
            revoked_at=data.get("revoked_at", ""),
            expired_at=data.get("expired_at", ""),
            denied_at=data.get("denied_at", ""),
            expires_at=data.get("expires_at"),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# ConformanceBadgeStore
# ---------------------------------------------------------------------------


class ConformanceBadgeStore:
    """
    Thread-safe store for conformance badges.

    All state-changing operations require an explicit ``PolicyInput``.
    Read-only operations do not require a policy.
    An optional ``policy_validator`` callable can be supplied at construction
    time to enforce custom rules before every state change.

    Parameters:
        policy_validator: Optional callable with signature
            ``(action: str, entity_ref: str, entity_type: EntityType, level: BadgeLevel, policy: PolicyInput) -> bool``.
            If it returns ``False``, the operation raises ``BadgePolicyDeniedError``.
    """

    def __init__(
        self,
        policy_validator: Optional[
            Callable[[str, str, EntityType, BadgeLevel, PolicyInput], bool]
        ] = None,
    ) -> None:
        self._policy_validator = policy_validator
        self._badges: Dict[str, ConformanceBadge] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # State-changing methods (require PolicyInput)
    # ------------------------------------------------------------------

    def request_badge(
        self,
        entity_ref: str,
        entity_type: EntityType,
        level: BadgeLevel,
        proof_refs: Optional[Tuple[str, ...]] = None,
        authority_ref: str = "",
        expires_at: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        badge_id: Optional[str] = None,
    ) -> ConformanceBadge:
        """
        Create a conformance badge in REQUESTED state.

        No policy check is performed during request (the policy is evaluated during grant/deny).
        """
        if not entity_ref:
            raise InvalidBadgeInputError("entity_ref must be non-empty")
        with self._lock:
            if badge_id and badge_id in self._badges:
                raise InvalidBadgeInputError(f"Badge with id '{badge_id}' already exists")
            badge = ConformanceBadge(
                badge_id=badge_id or str(uuid.uuid4()),
                entity_ref=entity_ref,
                entity_type=entity_type,
                level=level,
                status=BadgeStatus.REQUESTED,
                proof_refs=proof_refs or (),
                authority_ref=authority_ref,
                expires_at=expires_at,
                metadata=metadata or {},
            )
            self._badges[badge.badge_id] = badge
            return badge

    def grant_badge(self, badge_id: str, policy: PolicyInput) -> ConformanceBadge:
        """
        Transition a badge from REQUESTED to ACTIVE.

        Requires policy input.  The optional ``policy_validator`` is called
        and must return ``True``.
        """
        self._require_policy(policy)
        with self._lock:
            badge = self._require_badge(badge_id)
            _validate_transition(badge.status, BadgeStatus.ACTIVE)
            if not self._check_policy("grant", badge.entity_ref, badge.entity_type, badge.level, policy):
                raise BadgePolicyDeniedError("Policy denied grant operation")

            badge.status = BadgeStatus.ACTIVE
            badge.granted_at = _now_iso()
            return badge

    def deny_badge(
        self,
        badge_id: str,
        policy: PolicyInput,
        reason: str = "",
    ) -> ConformanceBadge:
        """
        Transition a badge from REQUESTED to DENIED.
        """
        self._require_policy(policy)
        with self._lock:
            badge = self._require_badge(badge_id)
            _validate_transition(badge.status, BadgeStatus.DENIED)
            if not self._check_policy("deny", badge.entity_ref, badge.entity_type, badge.level, policy):
                raise BadgePolicyDeniedError("Policy denied deny operation")

            badge.status = BadgeStatus.DENIED
            badge.denied_at = _now_iso()
            if reason:
                badge.metadata["denial_reason"] = reason
            return badge

    def revoke_badge(
        self,
        badge_id: str,
        policy: PolicyInput,
        reason: str = "",
    ) -> ConformanceBadge:
        """
        Transition a badge from ACTIVE to REVOKED.
        """
        self._require_policy(policy)
        with self._lock:
            badge = self._require_badge(badge_id)
            _validate_transition(badge.status, BadgeStatus.REVOKED)
            if not self._check_policy("revoke", badge.entity_ref, badge.entity_type, badge.level, policy):
                raise BadgePolicyDeniedError("Policy denied revoke operation")

            badge.status = BadgeStatus.REVOKED
            badge.revoked_at = _now_iso()
            if reason:
                badge.metadata["revocation_reason"] = reason
            return badge

    def expire_badge(self, badge_id: str, policy: PolicyInput) -> ConformanceBadge:
        """
        Transition a badge from ACTIVE to EXPIRED.

        Requires policy input.  This is typically called by an authority
        when the badge's expiration time has passed.
        """
        self._require_policy(policy)
        with self._lock:
            badge = self._require_badge(badge_id)
            _validate_transition(badge.status, BadgeStatus.EXPIRED)
            if not self._check_policy("expire", badge.entity_ref, badge.entity_type, badge.level, policy):
                raise BadgePolicyDeniedError("Policy denied expire operation")

            badge.status = BadgeStatus.EXPIRED
            badge.expired_at = _now_iso()
            return badge

    # ------------------------------------------------------------------
    # Read-only methods (no policy required)
    # ------------------------------------------------------------------

    def get_badge(self, badge_id: str) -> Optional[ConformanceBadge]:
        """Retrieve a badge by ID (no side effects)."""
        with self._lock:
            return self._badges.get(badge_id)

    def require_badge(self, badge_id: str) -> ConformanceBadge:
        """Retrieve a badge or raise BadgeNotFoundError."""
        with self._lock:
            badge = self._badges.get(badge_id)
            if badge is None:
                raise BadgeNotFoundError(f"Badge '{badge_id}' not found")
            return badge

    def list_badges(
        self,
        entity_ref: Optional[str] = None,
        entity_type: Optional[EntityType] = None,
        level: Optional[BadgeLevel] = None,
        status: Optional[BadgeStatus] = None,
    ) -> List[ConformanceBadge]:
        """
        List badges with optional filters (no side effects).
        Filters are ANDed together.
        """
        with self._lock:
            results: List[ConformanceBadge] = []
            for badge in self._badges.values():
                if entity_ref is not None and badge.entity_ref != entity_ref:
                    continue
                if entity_type is not None and badge.entity_type != entity_type:
                    continue
                if level is not None and badge.level != level:
                    continue
                if status is not None and badge.status != status:
                    continue
                results.append(badge)
            return results

    def badge_count(self) -> int:
        """Return the total number of badges in the store."""
        with self._lock:
            return len(self._badges)

    # ------------------------------------------------------------------
    # Policy helpers
    # ------------------------------------------------------------------

    def _require_policy(self, policy: Optional[PolicyInput]) -> None:
        if policy is None:
            raise PolicyRequiredError("A PolicyInput is required for this operation")

    def _check_policy(
        self,
        action: str,
        entity_ref: str,
        entity_type: EntityType,
        level: BadgeLevel,
        policy: PolicyInput,
    ) -> bool:
        if self._policy_validator is not None:
            return self._policy_validator(action, entity_ref, entity_type, level, policy)
        return True

    def _require_badge(self, badge_id: str) -> ConformanceBadge:
        badge = self._badges.get(badge_id)
        if badge is None:
            raise BadgeNotFoundError(f"Badge '{badge_id}' not found")
        return badge
