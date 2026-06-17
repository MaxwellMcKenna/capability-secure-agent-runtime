"""
Unified memory record schema for the AI-native substrate.

Unifies memories, learned claims, preferences, outcomes, proofs, failures,
routes, and instrument lessons under one typed record model with explicit
state transitions.

State machine::

    PENDING --> VERIFIED --> ACTIVE --> SUPERSEDED / EXPIRED
    |                |           |
    +--> FAILED      +--> FAILED +--> FAILED
    +--> REJECTED    +--> EXPIRED
    +--> EXPIRED

Where authority, money, side effects, or cross-peer communication are
involved the caller must supply a TransitionAuthorization containing
explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class UnifiedMemoryRecordError(Exception):
    """Base exception for unified memory record errors."""
    pass


class InvalidTransitionError(UnifiedMemoryRecordError):
    """Raised when an illegal state transition is attempted."""

    def __init__(self, from_state: str, to_state: str) -> None:
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Transition from {from_state!r} to {to_state!r} is not allowed"
        )


class AuthorizationError(UnifiedMemoryRecordError):
    """Raised when a required authority/capability/proof input is missing."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class ValidationError(UnifiedMemoryRecordError):
    """Raised when a record fails validation."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RecordType(str, Enum):
    """Top-level categorisation of a unified memory record."""
    MEMORY = "memory"
    LEARNED_CLAIM = "learned_claim"
    PREFERENCE = "preference"
    OUTCOME = "outcome"
    PROOF = "proof"
    FAILURE = "failure"
    ROUTE = "route"
    INSTRUMENT_LESSON = "instrument_lesson"


class RecordState(str, Enum):
    """Possible lifecycle states for a unified memory record."""
    PENDING = "pending"       # not yet verified / committed
    VERIFIED = "verified"     # authenticity / accuracy checked
    ACTIVE = "active"         # in force and queryable
    SUPERSEDED = "superseded" # replaced by a newer record
    EXPIRED = "expired"       # no longer valid (time-to-live)
    FAILED = "failed"         # verification or processing failed
    REJECTED = "rejected"     # denied by policy / authority


# ---------------------------------------------------------------------------
# State transition map
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: Dict[RecordState, Set[RecordState]] = {
    RecordState.PENDING: {
        RecordState.VERIFIED,
        RecordState.FAILED,
        RecordState.REJECTED,
        RecordState.EXPIRED,
    },
    RecordState.VERIFIED: {
        RecordState.ACTIVE,
        RecordState.SUPERSEDED,
        RecordState.FAILED,
        RecordState.EXPIRED,
    },
    RecordState.ACTIVE: {
        RecordState.SUPERSEDED,
        RecordState.FAILED,
        RecordState.EXPIRED,
    },
    # Terminal states – can be reset if explicitly authorised (with proof)
    RecordState.SUPERSEDED: {RecordState.PENDING},
    RecordState.EXPIRED: {RecordState.PENDING},
    RecordState.FAILED: {RecordState.PENDING},
    RecordState.REJECTED: {RecordState.PENDING},
}


# Transitions that *always* require an explicit authorization payload.
_ALWAYS_AUTH_TRANSITIONS: Set[Tuple[RecordState, RecordState]] = set()
for _from, _tos in _VALID_TRANSITIONS.items():
    for _to in _tos:
        if _to in {RecordState.ACTIVE, RecordState.VERIFIED, RecordState.PENDING}:
            # Re-entering PENDING from a terminal state is a sensitive action
            if _from in {RecordState.SUPERSEDED, RecordState.FAILED, RecordState.REJECTED, RecordState.EXPIRED}:
                _ALWAYS_AUTH_TRANSITIONS.add((_from, _to))
        else:
            if _to in {RecordState.SUPERSEDED}:
                _ALWAYS_AUTH_TRANSITIONS.add((_from, _to))
        # Transitions that change lifecycle visibility often need auth
        if _to == RecordState.EXPIRED:
            _ALWAYS_AUTH_TRANSITIONS.add((_from, _to))


# ---------------------------------------------------------------------------
# Lightweight provenance (compatible with the existing Provenance in
# causal_memory_graph but self-contained so this module stays minimal)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MemoryProvenance:
    """Simple provenance for a unified memory record."""
    source: str
    event_id: str = ""
    actor_id: str = ""
    authority_ref: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.timestamp:
            object.__setattr__(self, "timestamp", _now_iso())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "event_id": self.event_id,
            "actor_id": self.actor_id,
            "authority_ref": self.authority_ref,
            "timestamp": self.timestamp,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> MemoryProvenance:
        return cls(
            source=data.get("source", ""),
            event_id=data.get("event_id", ""),
            actor_id=data.get("actor_id", ""),
            authority_ref=data.get("authority_ref", ""),
            timestamp=data.get("timestamp", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# TransitionAuthorization
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TransitionAuthorization:
    """Required authority, capability, and proof inputs for a state transition."""
    authority_ref: str
    capability_token: str = ""   # ai://capability/… or opaque token
    policy_decision_id: str = ""
    proof_refs: List[str] = field(default_factory=list)
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# UnifiedMemoryRecord
# ---------------------------------------------------------------------------

@dataclass
class UnifiedMemoryRecord:
    """Single typed record for all durable, governed memory.

    Fields:
        record_id:      unique identifier (auto-generated if empty).
        record_type:    one of the RecordType values.
        content:        arbitrary key-value payload.
        provenance:     source / actor / authority metadata.
        confidence:     float in [0.0, 1.0].
        state:          current lifecycle state (default PENDING).
        policy_refs:    ai:// references to policies that constrain this record.
        capability_refs: ai:// references to required capabilities.
        proof_refs:     ai:// references to proofs bound to this record.
        created_at:     ISO-8601 creation timestamp.
        updated_at:     ISO-8601 last-update timestamp.
        metadata:       free-form metadata.
    """
    record_id: str = ""
    record_type: RecordType = RecordType.MEMORY
    content: Dict[str, Any] = field(default_factory=dict)
    provenance: MemoryProvenance = field(
        default_factory=lambda: MemoryProvenance(source="unknown")
    )
    confidence: float = 0.0
    state: RecordState = RecordState.PENDING
    policy_refs: List[str] = field(default_factory=list)
    capability_refs: List[str] = field(default_factory=list)
    proof_refs: List[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.record_id:
            self.record_id = _generate_id()
        now = _now_iso()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now
        # Validate confidence
        if not 0.0 <= self.confidence <= 1.0:
            raise ValidationError(
                f"Confidence must be between 0.0 and 1.0, got {self.confidence}"
            )

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def transition_to(
        self,
        new_state: RecordState,
        auth: Optional[TransitionAuthorization] = None,
    ) -> UnifiedMemoryRecord:
        """Move this record to *new_state*.

        Args:
            new_state: The desired target state.
            auth:       Required when the transition involves authority,
                        money, side effects, memory, or cross-peer
                        communication (see ``_transition_needs_auth``).

        Returns:
            The record itself (mutated in-place) for chaining.

        Raises:
            InvalidTransitionError: If the transition is not in the legal set.
            AuthorizationError:     If the transition requires authorization and
                                    *auth* is missing or insufficient.
        """
        current_state = self.state

        if new_state not in _VALID_TRANSITIONS.get(current_state, set()):
            raise InvalidTransitionError(
                from_state=current_state.value,
                to_state=new_state.value,
            )

        if self._transition_needs_auth(current_state, new_state):
            if auth is None:
                raise AuthorizationError(
                    f"Transition from {current_state.value} to {new_state.value} "
                    "requires explicit TransitionAuthorization"
                )
            # Minimal validation of the auth payload
            if not auth.authority_ref:
                raise AuthorizationError(
                    "TransitionAuthorization must include a non-empty authority_ref"
                )
            # Optional further checks (e.g. capability token, proof refs)
            if auth.capability_token and not auth.capability_token.startswith("ai://"):
                raise AuthorizationError(
                    "capability_token must be an ai:// reference"
                )

        self.state = new_state
        self.updated_at = _now_iso()
        return self

    @staticmethod
    def _transition_needs_auth(
        from_state: RecordState,
        to_state: RecordState,
    ) -> bool:
        """Determine whether the transition always requires an authorization."""
        return (from_state, to_state) in _ALWAYS_AUTH_TRANSITIONS

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-safe dict representation."""
        return {
            "record_id": self.record_id,
            "record_type": self.record_type.value,
            "content": copy.deepcopy(self.content),
            "provenance": self.provenance.to_dict(),
            "confidence": self.confidence,
            "state": self.state.value,
            "policy_refs": list(self.policy_refs),
            "capability_refs": list(self.capability_refs),
            "proof_refs": list(self.proof_refs),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> UnifiedMemoryRecord:
        """Create a UnifiedMemoryRecord from a dict (e.g. from to_dict)."""
        return cls(
            record_id=data.get("record_id", ""),
            record_type=RecordType(data.get("record_type", "memory")),
            content=data.get("content", {}),
            provenance=MemoryProvenance.from_dict(data.get("provenance", {})),
            confidence=data.get("confidence", 0.0),
            state=RecordState(data.get("state", "pending")),
            policy_refs=data.get("policy_refs", []),
            capability_refs=data.get("capability_refs", []),
            proof_refs=data.get("proof_refs", []),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def summary(self) -> Dict[str, Any]:
        """A brief summary suitable for logging / replay."""
        return {
            "record_id": self.record_id,
            "record_type": self.record_type.value,
            "state": self.state.value,
            "confidence": self.confidence,
            "source": self.provenance.source,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def create_memory_record(
    record_type: RecordType,
    content: Dict[str, Any],
    source: str = "unknown",
    actor_id: str = "",
    authority_ref: str = "",
    confidence: float = 1.0,
    metadata: Optional[Dict[str, Any]] = None,
) -> UnifiedMemoryRecord:
    """Factory for a new :class:`UnifiedMemoryRecord` in PENDING state."""
    return UnifiedMemoryRecord(
        record_type=record_type,
        content=content,
        provenance=MemoryProvenance(
            source=source,
            actor_id=actor_id,
            authority_ref=authority_ref,
        ),
        confidence=confidence,
        state=RecordState.PENDING,
        metadata=metadata or {},
    )


__all__ = [
    "RecordType",
    "RecordState",
    "MemoryProvenance",
    "TransitionAuthorization",
    "UnifiedMemoryRecord",
    "UnifiedMemoryRecordError",
    "InvalidTransitionError",
    "AuthorizationError",
    "ValidationError",
    "create_memory_record",
]
