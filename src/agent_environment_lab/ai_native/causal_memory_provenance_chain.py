"""
Causal memory provenance chain: enforce that every memory record cites
source events, trust domain, actor, confidence, expiry, and policy.

Provides a chain record that links a memory record to its causal ancestry
and validates required governance fields.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProvenanceChainError(Exception):
    """Base exception for provenance chain errors."""
    pass


class MissingFieldError(ProvenanceChainError):
    """Raised when a required field is missing."""

    def __init__(self, field: str) -> None:
        self.field = field
        super().__init__(f"Missing required field: {field!r}")


class InvalidFieldError(ProvenanceChainError):
    """Raised when a field has an invalid value."""

    def __init__(self, field: str, reason: str) -> None:
        self.field = field
        self.reason = reason
        super().__init__(f"Field {field!r}: {reason}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _is_valid_iso_timestamp(value: str) -> bool:
    """Check if a string looks like an ISO 8601 timestamp."""
    try:
        datetime.fromisoformat(value)
        return True
    except (ValueError, TypeError):
        pass
    # Try with Z replacement
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# CausalMemoryProvenanceChain
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalMemoryProvenanceChain:
    """Immutable provenance chain linking a memory record to its causal ancestry."""
    chain_id: str
    memory_record_id: str
    source_event_ids: Tuple[str, ...]   # Non-empty list of event IDs
    trust_domain: str                    # authority_ref
    actor: str                           # actor_id who produced the chain assertion
    confidence: float                    # confidence in this provenance assertion
    expiry: str                          # ISO 8601 timestamp when the chain expires
    policy_refs: Tuple[str, ...]         # Non-empty list of policy references
    created_at: str = field(default_factory=_now_iso)

    def __post_init__(self) -> None:
        # Basic validation
        if not self.chain_id:
            raise MissingFieldError("chain_id")
        if not self.memory_record_id:
            raise MissingFieldError("memory_record_id")
        if not self.source_event_ids:
            raise MissingFieldError("source_event_ids")
        if not self.trust_domain:
            raise MissingFieldError("trust_domain")
        if not self.actor:
            raise MissingFieldError("actor")
        if not self.expiry:
            raise MissingFieldError("expiry")
        if not self.policy_refs:
            raise MissingFieldError("policy_refs")
        if not isinstance(self.source_event_ids, tuple) or len(self.source_event_ids) == 0:
            raise InvalidFieldError("source_event_ids", "must be non-empty tuple")
        if any(not isinstance(eid, str) or not eid.strip() for eid in self.source_event_ids):
            raise InvalidFieldError("source_event_ids", "each event ID must be a non-empty string")
        if not isinstance(self.policy_refs, tuple) or len(self.policy_refs) == 0:
            raise InvalidFieldError("policy_refs", "must be non-empty tuple")
        if any(not isinstance(pref, str) or not pref.strip() for pref in self.policy_refs):
            raise InvalidFieldError("policy_refs", "each policy reference must be a non-empty string")
        if not 0.0 <= self.confidence <= 1.0:
            raise InvalidFieldError("confidence", f"must be between 0.0 and 1.0, got {self.confidence}")
        if not _is_valid_iso_timestamp(self.expiry):
            raise InvalidFieldError("expiry", "must be a valid ISO 8601 timestamp")
        if not _is_valid_iso_timestamp(self.created_at):
            raise InvalidFieldError("created_at", "must be a valid ISO 8601 timestamp")

    def is_expired(self) -> bool:
        """Return True if the expiry timestamp is in the past."""
        try:
            expiry_dt = datetime.fromisoformat(self.expiry)
            if expiry_dt.tzinfo is None:
                expiry_dt = expiry_dt.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            return now >= expiry_dt
        except Exception:
            return False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "memory_record_id": self.memory_record_id,
            "source_event_ids": list(self.source_event_ids),
            "trust_domain": self.trust_domain,
            "actor": self.actor,
            "confidence": self.confidence,
            "expiry": self.expiry,
            "policy_refs": list(self.policy_refs),
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CausalMemoryProvenanceChain:
        return cls(
            chain_id=data["chain_id"],
            memory_record_id=data["memory_record_id"],
            source_event_ids=tuple(data["source_event_ids"]),
            trust_domain=data["trust_domain"],
            actor=data["actor"],
            confidence=data["confidence"],
            expiry=data["expiry"],
            policy_refs=tuple(data["policy_refs"]),
            created_at=data.get("created_at", _now_iso()),
        )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_provenance_chain(
    memory_record_id: str,
    source_event_ids: List[str],
    trust_domain: str,
    actor: str,
    confidence: float,
    expiry: str,
    policy_refs: List[str],
    chain_id: Optional[str] = None,
    created_at: Optional[str] = None,
) -> CausalMemoryProvenanceChain:
    """Create a new CausalMemoryProvenanceChain with validation."""
    return CausalMemoryProvenanceChain(
        chain_id=chain_id or _generate_id(),
        memory_record_id=memory_record_id,
        source_event_ids=tuple(source_event_ids),
        trust_domain=trust_domain,
        actor=actor,
        confidence=confidence,
        expiry=expiry,
        policy_refs=tuple(policy_refs),
        created_at=created_at or _now_iso(),
    )


__all__ = [
    "CausalMemoryProvenanceChain",
    "ProvenanceChainError",
    "MissingFieldError",
    "InvalidFieldError",
    "create_provenance_chain",
]
