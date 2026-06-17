"""
Privacy and forgetting enforcement: enforce retention, deletion, redaction,
tombstones, and trust-zone memory boundaries.

State transitions:
- active -> soft_deleted (tombstone)
- soft_deleted -> purged (hard delete after retention)
- active -> redacted
- redacted -> soft_deleted or hard_deleted
- active -> hard_deleted (immediate, with justification)

Requires explicit policy/capability/proof inputs for authority, money,
side effects, memory, or cross-peer communication.
"""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .causal_ledger import CausalLedger
from .memory_write_policy import (
    DeletionStrategy,
    MemoryWriteRequest,
    RetentionPolicy,
)
from .object_ref import make_object_ref

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class PrivacyEnforcementError(Exception):
    """Base exception for privacy enforcement errors."""
    pass

class InsufficientAuthorityError(PrivacyEnforcementError):
    """Raised when action requires higher authority."""
    pass

class CrossZoneViolationError(PrivacyEnforcementError):
    """Raised when trust-zone boundary is violated."""
    pass

class RetentionPolicyViolationError(PrivacyEnforcementError):
    """Raised when retention policy is violated."""
    pass

class InvalidStateTransitionError(PrivacyEnforcementError):
    """Raised for invalid state transitions."""
    pass

class MemoryNotFoundError(PrivacyEnforcementError):
    """Raised when memory ID is not known."""
    pass

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class MemoryPrivacyState(str, Enum):
    ACTIVE = "active"
    SOFT_DELETED = "soft_deleted"   # tombstone present
    HARD_DELETED = "hard_deleted"   # no tombstone, data removed
    REDACTED = "redacted"
    PURGED = "purged"              # hard deleted after retention

# Allowed transitions
VALID_TRANSITIONS: Dict[MemoryPrivacyState, Set[MemoryPrivacyState]] = {
    MemoryPrivacyState.ACTIVE: {
        MemoryPrivacyState.SOFT_DELETED,
        MemoryPrivacyState.HARD_DELETED,
        MemoryPrivacyState.REDACTED,
    },
    MemoryPrivacyState.SOFT_DELETED: {
        MemoryPrivacyState.PURGED,
        MemoryPrivacyState.HARD_DELETED,
    },
    MemoryPrivacyState.REDACTED: {
        MemoryPrivacyState.SOFT_DELETED,
        MemoryPrivacyState.HARD_DELETED,
    },
    MemoryPrivacyState.PURGED: set(),
    MemoryPrivacyState.HARD_DELETED: set(),
}

# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class Tombstone:
    """Record of a deletion with audit trail."""
    memory_id: str
    deleted_at: str
    reason: str
    authority_ref: str
    previous_state: MemoryPrivacyState = MemoryPrivacyState.ACTIVE
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "deleted_at": self.deleted_at,
            "reason": self.reason,
            "authority_ref": self.authority_ref,
            "previous_state": self.previous_state.value,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Tombstone:
        return cls(
            memory_id=data["memory_id"],
            deleted_at=data["deleted_at"],
            reason=data["reason"],
            authority_ref=data["authority_ref"],
            previous_state=MemoryPrivacyState(data["previous_state"]),
            metadata=data.get("metadata", {}),
        )

@dataclass
class PrivacyPolicy:
    """Rules for privacy and forgetting enforcement."""
    retention_period_seconds: int = 86400 * 7   # 7 days default
    redactable_keys: Set[str] = field(default_factory=set)
    trust_zone_policies: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    require_cross_zone_capability: bool = True
    default_deletion_strategy: DeletionStrategy = DeletionStrategy.SOFT_DELETE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "retention_period_seconds": self.retention_period_seconds,
            "redactable_keys": sorted(self.redactable_keys),
            "trust_zone_policies": self.trust_zone_policies,
            "require_cross_zone_capability": self.require_cross_zone_capability,
            "default_deletion_strategy": self.default_deletion_strategy.value,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> PrivacyPolicy:
        return cls(
            retention_period_seconds=data.get("retention_period_seconds", 86400 * 7),
            redactable_keys=set(data.get("redactable_keys", [])),
            trust_zone_policies=data.get("trust_zone_policies", {}),
            require_cross_zone_capability=data.get("require_cross_zone_capability", True),
            default_deletion_strategy=DeletionStrategy(data.get("default_deletion_strategy", "soft_delete")),
        )

@dataclass
class EnforcementDecision:
    """Result of a privacy enforcement check."""
    allowed: bool
    reason: str
    memory_id: Optional[str] = None
    state_transition: Optional[Tuple[MemoryPrivacyState, MemoryPrivacyState]] = None
    tombstone: Optional[Tombstone] = None
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "memory_id": self.memory_id,
            "state_transition": (
                (self.state_transition[0].value, self.state_transition[1].value)
                if self.state_transition
                else None
            ),
            "tombstone": self.tombstone.to_dict() if self.tombstone else None,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> EnforcementDecision:
        transition = data.get("state_transition")
        if transition:
            transition = (
                MemoryPrivacyState(transition[0]),
                MemoryPrivacyState(transition[1]),
            )
        tomb = data.get("tombstone")
        if tomb:
            tomb = Tombstone.from_dict(tomb)
        return cls(
            allowed=data["allowed"],
            reason=data["reason"],
            memory_id=data.get("memory_id"),
            state_transition=transition,
            tombstone=tomb,
            evidence=data.get("evidence", {}),
        )

# ---------------------------------------------------------------------------
# Privacy And Forgetting Enforcement engine
# ---------------------------------------------------------------------------

class PrivacyAndForgettingEnforcement:
    """Enforce retention, deletion, redaction, tombstones, and trust-zone memory boundaries.

    Maintains state of memory objects (privacy states) and tombstones.
    Integrates with CausalLedger for audit trail.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        policy: Optional[PrivacyPolicy] = None,
    ) -> None:
        self._ledger = ledger
        self._policy = policy or PrivacyPolicy()
        # In-memory store of memory privacy states, tombstones, data, trust zones
        self._states: Dict[str, MemoryPrivacyState] = {}
        self._tombstones: Dict[str, Tombstone] = {}
        self._memory_data: Dict[str, Dict[str, Any]] = {}   # {"content": ..., "trust_zone": ...}
        self._memory_content_history: Dict[str, List[Dict[str, Any]]] = {}  # optional history

    # -----------------------------------------------------------------------
    # State management
    # -----------------------------------------------------------------------

    def _validate_transition(
        self,
        current: MemoryPrivacyState,
        next_state: MemoryPrivacyState,
        memory_id: str,
    ) -> None:
        allowed = VALID_TRANSITIONS.get(current, set())
        if next_state not in allowed:
            raise InvalidStateTransitionError(
                f"Invalid transition from {current.value} to {next_state.value} for memory {memory_id}"
            )

    def _transition_state(
        self,
        memory_id: str,
        new_state: MemoryPrivacyState,
        reason: str,
        authority_ref: str,
        previous_state: Optional[MemoryPrivacyState] = None,
    ) -> None:
        old_state = self._states.get(memory_id, MemoryPrivacyState.ACTIVE)
        if previous_state is not None:
            old_state = previous_state
        self._validate_transition(old_state, new_state, memory_id)
        self._states[memory_id] = new_state

        # Log to causal ledger
        self._ledger.append(
            event_type=f"privacy_state_transition_{new_state.value}",
            actor_id="privacy_enforcement_engine",
            intent_id="",
            object_ref=make_object_ref("memory", memory_id),
            authority_ref=authority_ref,
            evidence={
                "old_state": old_state.value,
                "new_state": new_state.value,
                "reason": reason,
            },
            passed=True,
        )

    def set_initial_state(
        self,
        memory_id: str,
        content: Dict[str, Any],
        trust_zone: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a memory object as active with content and trust zone."""
        if memory_id in self._states and self._states[memory_id] != MemoryPrivacyState.ACTIVE:
            raise InvalidStateTransitionError(f"Memory {memory_id} already exists in non-active state")
        self._states[memory_id] = MemoryPrivacyState.ACTIVE
        self._memory_data[memory_id] = {
            "content": copy.deepcopy(content),
            "trust_zone": trust_zone,
            "metadata": metadata or {},
        }
        self._memory_content_history.setdefault(memory_id, []).append({
            "type": "create",
            "content": copy.deepcopy(content),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        self._ledger.append(
            event_type="privacy_memory_created",
            actor_id="privacy_enforcement_engine",
            intent_id="",
            object_ref=make_object_ref("memory", memory_id),
            authority_ref=trust_zone,
            evidence={"state": "active", "trust_zone": trust_zone},
            passed=True,
        )

    def get_state(self, memory_id: str) -> Optional[MemoryPrivacyState]:
        return self._states.get(memory_id)

    def get_tombstone(self, memory_id: str) -> Optional[Tombstone]:
        return self._tombstones.get(memory_id)

    def get_content(self, memory_id: str) -> Optional[Dict[str, Any]]:
        data = self._memory_data.get(memory_id)
        if data:
            return data.get("content")
        return None

    def get_trust_zone(self, memory_id: str) -> Optional[str]:
        data = self._memory_data.get(memory_id)
        if data:
            return data.get("trust_zone")
        return None

    def _require_memory_exists(self, memory_id: str) -> None:
        if memory_id not in self._states:
            raise MemoryNotFoundError(f"Memory {memory_id} not found")

    # -----------------------------------------------------------------------
    # Enforcement: Write
    # -----------------------------------------------------------------------

    def enforce_write(
        self,
        request: MemoryWriteRequest,
        trust_zone: str,
        actor_id: str,
        authority_ref: str,
        capability: Optional[Dict[str, Any]] = None,
    ) -> EnforcementDecision:
        """Enforce privacy constraints on a memory write.

        If the write crosses trust zones, a capability must be provided
        unless cross-zone capability is globally disabled.

        Returns:
            EnforcementDecision with allow/deny and optionally the memory_id.
        """
        # Cross-zone check
        if trust_zone != authority_ref:
            if self._policy.require_cross_zone_capability and not capability:
                return EnforcementDecision(
                    allowed=False,
                    reason=(
                        f"Actor {actor_id} under authority {authority_ref} cannot write "
                        f"to trust zone {trust_zone} without cross-zone capability."
                    ),
                )
            # Optionally enforce trust_zone_policies (if defined)
            zone_policy = self._policy.trust_zone_policies.get(trust_zone)
            if zone_policy is not None:
                allowed_writers = zone_policy.get("allowed_writers")
                if allowed_writers is not None:
                    if actor_id not in allowed_writers and "*" not in allowed_writers:
                        return EnforcementDecision(
                            allowed=False,
                            reason=f"Actor {actor_id} not allowed to write in trust zone {trust_zone}",
                        )

        memory_id = request.memory_id
        self.set_initial_state(memory_id, request.content, trust_zone)

        return EnforcementDecision(
            allowed=True,
            reason="Write allowed",
            memory_id=memory_id,
            evidence={"trust_zone": trust_zone, "actor_id": actor_id},
        )

    # -----------------------------------------------------------------------
    # Enforcement: Delete
    # -----------------------------------------------------------------------

    def enforce_delete(
        self,
        memory_id: str,
        deletion_strategy: Optional[DeletionStrategy] = None,
        reason: str = "User requested deletion",
        actor_id: str = "",
        authority_ref: str = "",
        capability: Optional[Dict[str, Any]] = None,
        force_hard_delete: bool = False,
    ) -> EnforcementDecision:
        """Enforce deletion policy on a memory object.

        Supports soft delete (tombstone) and hard delete. Soft delete transitions
        to SOFT_DELETED and records a tombstone. Hard delete removes data entirely.
        After retention period, soft deleted objects can be purged.

        Returns:
            EnforcementDecision
        """
        self._require_memory_exists(memory_id)
        current_state = self._states[memory_id]

        # Check terminal states
        terminal = {MemoryPrivacyState.PURGED, MemoryPrivacyState.HARD_DELETED}
        if current_state in terminal:
            return EnforcementDecision(
                allowed=False,
                reason=f"Memory {memory_id} already {current_state.value}",
                memory_id=memory_id,
            )

        # Cross-zone check
        trust_zone = self.get_trust_zone(memory_id) or ""
        if trust_zone and trust_zone != authority_ref:
            if self._policy.require_cross_zone_capability and not capability:
                return EnforcementDecision(
                    allowed=False,
                    reason=(
                        f"Actor under authority {authority_ref} cannot delete memory "
                        f"in trust zone {trust_zone} without cross-zone capability."
                    ),
                )

        # Determine deletion strategy
        strategy = deletion_strategy or self._policy.default_deletion_strategy

        if force_hard_delete or strategy == DeletionStrategy.HARD_DELETE:
            new_state = MemoryPrivacyState.HARD_DELETED
            self._transition_state(memory_id, new_state, reason, authority_ref or trust_zone or "system")
            # Remove all data
            self._memory_data.pop(memory_id, None)
            self._tombstones.pop(memory_id, None)
            return EnforcementDecision(
                allowed=True,
                reason="Hard deleted",
                memory_id=memory_id,
                state_transition=(current_state, new_state),
            )
        else:
            new_state = MemoryPrivacyState.SOFT_DELETED
            self._transition_state(memory_id, new_state, reason, authority_ref or trust_zone or "system")
            tombstone = Tombstone(
                memory_id=memory_id,
                deleted_at=datetime.now(timezone.utc).isoformat(),
                reason=reason,
                authority_ref=authority_ref,
                previous_state=current_state,
            )
            self._tombstones[memory_id] = tombstone
            return EnforcementDecision(
                allowed=True,
                reason="Soft deleted (tombstone created)",
                memory_id=memory_id,
                state_transition=(current_state, new_state),
                tombstone=tombstone,
            )

    # -----------------------------------------------------------------------
    # Enforcement: Redact
    # -----------------------------------------------------------------------

    def enforce_redact(
        self,
        memory_id: str,
        redaction_keys: Set[str],
        reason: str = "Data redaction requested",
        actor_id: str = "",
        authority_ref: str = "",
        capability: Optional[Dict[str, Any]] = None,
    ) -> EnforcementDecision:
        """Redact specified keys from memory content, while preserving structure.

        Redaction creates a new state REDACTED. The original data is not fully
        recoverable, but a tombstone may still exist.

        Returns:
            EnforcementDecision
        """
        self._require_memory_exists(memory_id)
        current_state = self._states[memory_id]

        # Cannot redact terminally deleted
        if current_state in (MemoryPrivacyState.PURGED, MemoryPrivacyState.HARD_DELETED):
            return EnforcementDecision(
                allowed=False,
                reason=f"Cannot redact {current_state.value} memory",
                memory_id=memory_id,
            )

        # Cross-zone check
        trust_zone = self.get_trust_zone(memory_id) or ""
        if trust_zone and trust_zone != authority_ref:
            if self._policy.require_cross_zone_capability and not capability:
                return EnforcementDecision(
                    allowed=False,
                    reason=(
                        f"Actor under authority {authority_ref} cannot redact memory "
                        f"in trust zone {trust_zone} without cross-zone capability."
                    ),
                )

        content = self.get_content(memory_id)
        if not content:
            return EnforcementDecision(
                allowed=False,
                reason="No content to redact",
                memory_id=memory_id,
            )

        redacted_content = dict(content)
        for key in redaction_keys:
            if key in redacted_content:
                redacted_content[key] = "[REDACTED]"

        self._memory_data[memory_id]["content"] = redacted_content
        # record history
        self._memory_content_history.setdefault(memory_id, []).append({
            "type": "redact",
            "redacted_keys": sorted(redaction_keys),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        new_state = MemoryPrivacyState.REDACTED
        self._transition_state(memory_id, new_state, reason, authority_ref or trust_zone or "system")

        return EnforcementDecision(
            allowed=True,
            reason="Redacted specified keys",
            memory_id=memory_id,
            state_transition=(current_state, new_state),
            evidence={"redacted_keys": sorted(redaction_keys)},
        )

    # -----------------------------------------------------------------------
    # Enforcement: Purge
    # -----------------------------------------------------------------------

    def enforce_purge(
        self,
        memory_id: str,
        reason: str = "Retention period expired, purging",
        authority_ref: str = "system",
    ) -> EnforcementDecision:
        """Purge a soft-deleted memory after retention period has passed.

        This permanently removes data and tombstone.
        """
        self._require_memory_exists(memory_id)
        current_state = self._states[memory_id]
        if current_state != MemoryPrivacyState.SOFT_DELETED:
            return EnforcementDecision(
                allowed=False,
                reason=f"Memory {memory_id} is not in soft_deleted state",
                memory_id=memory_id,
            )

        tombstone = self.get_tombstone(memory_id)
        if tombstone:
            # Check retention period
            deleted_time = datetime.fromisoformat(tombstone.deleted_at)
            if deleted_time.tzinfo is None:
                deleted_time = deleted_time.replace(tzinfo=timezone.utc)
            now = datetime.now(timezone.utc)
            elapsed = (now - deleted_time).total_seconds()
            if elapsed < self._policy.retention_period_seconds:
                return EnforcementDecision(
                    allowed=False,
                    reason=(
                        f"Retention period not yet elapsed "
                        f"({self._policy.retention_period_seconds}s required, "
                        f"elapsed {elapsed:.0f}s)"
                    ),
                    memory_id=memory_id,
                )

        new_state = MemoryPrivacyState.PURGED
        self._transition_state(memory_id, new_state, reason, authority_ref)
        self._memory_data.pop(memory_id, None)
        self._tombstones.pop(memory_id, None)
        return EnforcementDecision(
            allowed=True,
            reason="Purged (hard deleted after retention)",
            memory_id=memory_id,
            state_transition=(current_state, new_state),
        )

    # -----------------------------------------------------------------------
    # Cross-zone access check
    # -----------------------------------------------------------------------

    def enforce_cross_zone_access(
        self,
        memory_id: str,
        accessing_authority: str,
        access_type: str,  # "read", "write", "delete", "redact"
        actor_id: str,
        capability: Optional[Dict[str, Any]] = None,
    ) -> EnforcementDecision:
        """Check if an actor under one authority can access memory in another trust zone.

        Args:
            memory_id: The memory to access.
            accessing_authority: The authority of the accessing actor.
            access_type: The type of access ("read", "write", "delete", "redact").
            actor_id: The actor identifier.
            capability: Optional capability proof.

        Returns:
            EnforcementDecision
        """
        trust_zone = self.get_trust_zone(memory_id)
        if trust_zone is None:
            return EnforcementDecision(
                allowed=False,
                reason=f"Memory {memory_id} has no trust zone",
                memory_id=memory_id,
            )
        if trust_zone == accessing_authority:
            return EnforcementDecision(
                allowed=True,
                reason="Same trust zone",
                memory_id=memory_id,
            )

        if not self._policy.require_cross_zone_capability:
            return EnforcementDecision(
                allowed=True,
                reason="Cross-zone capability not required",
                memory_id=memory_id,
            )

        if not capability:
            return EnforcementDecision(
                allowed=False,
                reason=(
                    f"Cross-zone access from {accessing_authority} to {trust_zone} "
                    f"requires capability"
                ),
                memory_id=memory_id,
            )

        # Check trust_zone_policies
        zone_policy = self._policy.trust_zone_policies.get(trust_zone, {})
        allowed = False
        if access_type in ("write", "delete", "redact"):
            allowed_writers = zone_policy.get("allowed_writers", [])
            allowed = ("*" in allowed_writers or actor_id in allowed_writers)
        else:  # read
            allowed_readers = zone_policy.get("allowed_readers", [])
            allowed = ("*" in allowed_readers or actor_id in allowed_readers)

        if not allowed:
            return EnforcementDecision(
                allowed=False,
                reason=(
                    f"Actor {actor_id} not authorized for cross-zone {access_type} "
                    f"access to trust zone {trust_zone}"
                ),
                memory_id=memory_id,
            )

        return EnforcementDecision(
            allowed=True,
            reason="Cross-zone access allowed by policy",
            memory_id=memory_id,
            evidence={
                "trust_zone": trust_zone,
                "accessor_authority": accessing_authority,
                "capability": capability,
            },
        )

    # -----------------------------------------------------------------------
    # Inspection
    # -----------------------------------------------------------------------

    def inspect(self) -> Dict[str, Any]:
        """Return summary of privacy enforcement state."""
        state_counts: Dict[str, int] = {}
        for state in self._states.values():
            state_counts[state.value] = state_counts.get(state.value, 0) + 1
        return {
            "total_memories": len(self._states),
            "state_counts": state_counts,
            "tombstones_count": len(self._tombstones),
            "policy": self._policy.to_dict(),
        }

    # -----------------------------------------------------------------------
    # Serialization (full snapshot)
    # -----------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the full enforcement state to a JSON-compatible dict."""
        return {
            "states": {mid: s.value for mid, s in self._states.items()},
            "tombstones": {mid: t.to_dict() for mid, t in self._tombstones.items()},
            "memory_data": {
                mid: {
                    "content": copy.deepcopy(data["content"]),
                    "trust_zone": data["trust_zone"],
                    "metadata": data.get("metadata", {}),
                }
                for mid, data in self._memory_data.items()
            },
            "policy": self._policy.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any], ledger: CausalLedger) -> PrivacyAndForgettingEnforcement:
        """Restore enforcement state from a dict produced by to_dict."""
        policy = PrivacyPolicy.from_dict(data.get("policy", {}))
        enforcer = cls(ledger, policy)
        enforcer._states = {
            mid: MemoryPrivacyState(s) for mid, s in data.get("states", {}).items()
        }
        enforcer._tombstones = {
            mid: Tombstone.from_dict(t) for mid, t in data.get("tombstones", {}).items()
        }
        enforcer._memory_data = {}
        for mid, mem in data.get("memory_data", {}).items():
            enforcer._memory_data[mid] = {
                "content": copy.deepcopy(mem["content"]),
                "trust_zone": mem["trust_zone"],
                "metadata": mem.get("metadata", {}),
            }
        return enforcer

    # -----------------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------------

    def clear(self) -> None:
        """Clear all stored state (useful for testing)."""
        self._states.clear()
        self._tombstones.clear()
        self._memory_data.clear()
        self._memory_content_history.clear()
