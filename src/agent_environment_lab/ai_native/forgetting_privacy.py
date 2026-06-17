"""
Forgetting and privacy: retention, deletion, redaction, and memory tombstone semantics.

Provides a bounded slice of the AI-native substrate for managing memory lifecycle
with explicit state transitions that later waves can inspect, replay, or verify.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ForgettingPrivacyError(Exception):
    """Base exception for forgetting and privacy errors."""
    pass


class RetentionPolicyViolation(ForgettingPrivacyError):
    """Raised when a retention policy is violated."""
    pass


class DeletionError(ForgettingPrivacyError):
    """Raised when deletion fails."""
    pass


class RedactionError(ForgettingPrivacyError):
    """Raised when redaction fails."""
    pass


class TombstoneError(ForgettingPrivacyError):
    """Raised when tombstone operations fail."""
    pass


class AuthorityRequired(ForgettingPrivacyError):
    """Raised when an operation requires explicit authority."""
    pass


# ---------------------------------------------------------------------------
# State enums
# ---------------------------------------------------------------------------


class MemoryState(str, Enum):
    """Lifecycle states for a memory record."""
    ACTIVE = "active"
    RETENTION_LOCKED = "retention_locked"
    PENDING_DELETION = "pending_deletion"
    DELETED = "deleted"
    REDACTED = "redacted"
    TOMBSTONED = "tombstoned"


class RetentionPolicyType(str, Enum):
    """Types of retention policies."""
    DURATION = "duration"  # Keep for a fixed duration
    INDEFINITE = "indefinite"  # Keep forever
    CONDITIONAL = "conditional"  # Keep until a condition is met
    NONE = "none"  # No retention (immediate deletion allowed)


class RedactionLevel(str, Enum):
    """Levels of redaction."""
    FULL = "full"  # Replace entire content with redacted marker
    PARTIAL = "partial"  # Redact specific fields
    METADATA_ONLY = "metadata_only"  # Keep content, redact metadata


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RetentionPolicy:
    """A retention policy for memory records."""
    policy_id: str
    policy_type: RetentionPolicyType
    duration_seconds: Optional[float] = None  # For DURATION type
    condition: Optional[Dict[str, Any]] = None  # For CONDITIONAL type
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.policy_id:
            raise ValueError("policy_id is required")
        if self.policy_type == RetentionPolicyType.DURATION and self.duration_seconds is None:
            raise ValueError("duration_seconds is required for DURATION policy")
        if self.policy_type == RetentionPolicyType.DURATION and self.duration_seconds is not None and self.duration_seconds <= 0:
            raise ValueError("duration_seconds must be positive")


@dataclass
class RedactionSpec:
    """Specification for redacting a memory record."""
    redaction_id: str
    level: RedactionLevel
    fields_to_redact: List[str] = field(default_factory=list)  # For PARTIAL level
    replacement_text: str = "[REDACTED]"
    authority_ref: str = ""
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.redaction_id:
            raise ValueError("redaction_id is required")
        if self.level == RedactionLevel.PARTIAL and not self.fields_to_redact:
            raise ValueError("fields_to_redact is required for PARTIAL redaction")


@dataclass
class MemoryTombstone:
    """A tombstone record for a deleted or redacted memory."""
    original_id: str
    tombstone_id: str
    state: MemoryState
    deleted_at: str
    deleted_by: str
    authority_ref: str
    reason: str
    original_metadata: Dict[str, Any] = field(default_factory=dict)
    redaction_spec: Optional[RedactionSpec] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.original_id:
            raise ValueError("original_id is required")
        if not self.tombstone_id:
            raise ValueError("tombstone_id is required")
        if not self.deleted_by:
            raise ValueError("deleted_by is required")
        if not self.authority_ref:
            raise ValueError("authority_ref is required")
        if not self.deleted_at:
            self.deleted_at = _now_iso()


@dataclass
class MemoryRecord:
    """A memory record with lifecycle state."""
    record_id: str
    content: Dict[str, Any]
    owner: str
    state: MemoryState = MemoryState.ACTIVE
    retention_policy: Optional[RetentionPolicy] = None
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.record_id:
            raise ValueError("record_id is required")
        if not self.owner:
            raise ValueError("owner is required")
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class StateTransition:
    """A recorded state transition for inspection and replay."""
    transition_id: str
    record_id: str
    from_state: MemoryState
    to_state: MemoryState
    actor: str
    authority_ref: str
    reason: str
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.transition_id:
            raise ValueError("transition_id is required")
        if not self.record_id:
            raise ValueError("record_id is required")
        if not self.actor:
            raise ValueError("actor is required")
        if not self.authority_ref:
            raise ValueError("authority_ref is required")
        if not self.timestamp:
            self.timestamp = _now_iso()


# ---------------------------------------------------------------------------
# ForgettingPrivacyManager
# ---------------------------------------------------------------------------


class ForgettingPrivacyManager:
    """
    Manages retention, deletion, redaction, and memory tombstone semantics.

    Provides explicit state transitions that later waves can inspect, replay,
    or verify. Requires authority references for all state-changing operations.
    """

    def __init__(self) -> None:
        self._records: Dict[str, MemoryRecord] = {}
        self._tombstones: Dict[str, MemoryTombstone] = {}
        self._transitions: List[StateTransition] = []
        self._policies: Dict[str, RetentionPolicy] = {}

    # -----------------------------------------------------------------------
    # Policy management
    # -----------------------------------------------------------------------

    def register_policy(self, policy: RetentionPolicy) -> None:
        """Register a retention policy.

        Args:
            policy: The retention policy to register.

        Raises:
            ValueError: If a policy with the same ID already exists.
        """
        if policy.policy_id in self._policies:
            raise ValueError(f"Policy '{policy.policy_id}' already exists")
        self._policies[policy.policy_id] = policy

    def get_policy(self, policy_id: str) -> Optional[RetentionPolicy]:
        """Retrieve a retention policy by ID."""
        return self._policies.get(policy_id)

    def list_policies(self) -> List[RetentionPolicy]:
        """List all registered retention policies."""
        return list(self._policies.values())

    # -----------------------------------------------------------------------
    # Record management
    # -----------------------------------------------------------------------

    def create_record(
        self,
        record_id: str,
        content: Dict[str, Any],
        owner: str,
        retention_policy_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryRecord:
        """Create a new memory record.

        Args:
            record_id: Unique identifier for the record.
            content: The memory content.
            owner: The owner of the record.
            retention_policy_id: Optional ID of a registered retention policy.
            metadata: Optional metadata.

        Returns:
            The newly created MemoryRecord.

        Raises:
            ValueError: If a record with the same ID already exists.
            RetentionPolicyViolation: If the retention policy is not found.
        """
        if record_id in self._records:
            raise ValueError(f"Record '{record_id}' already exists")

        policy: Optional[RetentionPolicy] = None
        if retention_policy_id is not None:
            policy = self._policies.get(retention_policy_id)
            if policy is None:
                raise RetentionPolicyViolation(f"Retention policy '{retention_policy_id}' not found")

        record = MemoryRecord(
            record_id=record_id,
            content=dict(content),
            owner=owner,
            retention_policy=policy,
            metadata=dict(metadata or {}),
        )
        self._records[record_id] = record
        return record

    def get_record(self, record_id: str) -> Optional[MemoryRecord]:
        """Retrieve a memory record by ID.

        Returns None if the record does not exist or has been tombstoned.
        """
        record = self._records.get(record_id)
        if record is None:
            return None
        if record.state in (MemoryState.DELETED, MemoryState.TOMBSTONED):
            return None
        return record

    def require_record(self, record_id: str) -> MemoryRecord:
        """Retrieve a memory record or raise KeyError."""
        record = self.get_record(record_id)
        if record is None:
            raise KeyError(f"Record '{record_id}' not found or is tombstoned")
        return record

    def list_records(
        self,
        owner: Optional[str] = None,
        state: Optional[MemoryState] = None,
    ) -> List[MemoryRecord]:
        """List memory records with optional filters.

        By default, returns only non-tombstoned records.
        """
        result = []
        for record in self._records.values():
            if record.state in (MemoryState.DELETED, MemoryState.TOMBSTONED):
                continue
            if owner is not None and record.owner != owner:
                continue
            if state is not None and record.state != state:
                continue
            result.append(record)
        return result

    # -----------------------------------------------------------------------
    # Retention enforcement
    # -----------------------------------------------------------------------

    def enforce_retention(self, record_id: str, actor: str, authority_ref: str) -> bool:
        """Enforce retention policy on a record.

        If the record has a DURATION policy and the duration has expired,
        the record is moved to PENDING_DELETION state.

        Args:
            record_id: The record to enforce retention on.
            actor: The actor performing the enforcement.
            authority_ref: Authority reference for the operation.

        Returns:
            True if the record was moved to PENDING_DELETION, False otherwise.

        Raises:
            KeyError: If the record is not found.
            AuthorityRequired: If authority_ref is empty.
        """
        if not authority_ref:
            raise AuthorityRequired("authority_ref is required for retention enforcement")

        record = self._require_record_internal(record_id)
        if record.retention_policy is None:
            return False

        policy = record.retention_policy
        if policy.policy_type == RetentionPolicyType.NONE:
            return False
        if policy.policy_type == RetentionPolicyType.INDEFINITE:
            return False
        if policy.policy_type == RetentionPolicyType.DURATION:
            if policy.duration_seconds is None:
                return False
            created = _parse_iso(record.created_at)
            now = _now_ts()
            if now - created >= policy.duration_seconds:
                self._transition_state(
                    record_id=record_id,
                    from_state=record.state,
                    to_state=MemoryState.PENDING_DELETION,
                    actor=actor,
                    authority_ref=authority_ref,
                    reason="Retention duration expired",
                )
                record.state = MemoryState.PENDING_DELETION
                record.updated_at = _now_iso()
                return True
        return False

    def enforce_all_retention(self, actor: str, authority_ref: str) -> int:
        """Enforce retention policies on all records.

        Returns the number of records moved to PENDING_DELETION.
        """
        count = 0
        for record_id in list(self._records.keys()):
            try:
                if self.enforce_retention(record_id, actor, authority_ref):
                    count += 1
            except (KeyError, AuthorityRequired):
                continue
        return count

    # -----------------------------------------------------------------------
    # Deletion
    # -----------------------------------------------------------------------

    def delete_record(
        self,
        record_id: str,
        actor: str,
        authority_ref: str,
        reason: str = "",
        create_tombstone: bool = True,
    ) -> Optional[MemoryTombstone]:
        """Delete a memory record.

        Args:
            record_id: The record to delete.
            actor: The actor performing the deletion.
            authority_ref: Authority reference for the operation.
            reason: Reason for deletion.
            create_tombstone: Whether to create a tombstone record.

        Returns:
            A MemoryTombstone if create_tombstone is True, None otherwise.

        Raises:
            KeyError: If the record is not found.
            AuthorityRequired: If authority_ref is empty.
            DeletionError: If the record is retention-locked.
        """
        if not authority_ref:
            raise AuthorityRequired("authority_ref is required for deletion")

        record = self._require_record_internal(record_id)

        if record.state == MemoryState.RETENTION_LOCKED:
            raise DeletionError(f"Record '{record_id}' is retention-locked and cannot be deleted")

        if record.state in (MemoryState.DELETED, MemoryState.TOMBSTONED):
            raise DeletionError(f"Record '{record_id}' is already deleted or tombstoned")

        # Record the transition
        self._transition_state(
            record_id=record_id,
            from_state=record.state,
            to_state=MemoryState.DELETED,
            actor=actor,
            authority_ref=authority_ref,
            reason=reason or "Deleted by request",
        )

        record.state = MemoryState.DELETED
        record.updated_at = _now_iso()

        tombstone: Optional[MemoryTombstone] = None
        if create_tombstone:
            tombstone = MemoryTombstone(
                original_id=record_id,
                tombstone_id=_generate_id(),
                state=MemoryState.DELETED,
                deleted_at=_now_iso(),
                deleted_by=actor,
                authority_ref=authority_ref,
                reason=reason or "Deleted by request",
                original_metadata=dict(record.metadata),
            )
            self._tombstones[tombstone.tombstone_id] = tombstone

        return tombstone

    def hard_delete_record(
        self,
        record_id: str,
        actor: str,
        authority_ref: str,
        reason: str = "",
    ) -> None:
        """Permanently remove a record and its tombstone.

        This is irreversible. Use with extreme caution.

        Args:
            record_id: The record to permanently delete.
            actor: The actor performing the deletion.
            authority_ref: Authority reference for the operation.
            reason: Reason for hard deletion.

        Raises:
            KeyError: If the record is not found.
            AuthorityRequired: If authority_ref is empty.
        """
        if not authority_ref:
            raise AuthorityRequired("authority_ref is required for hard deletion")

        record = self._require_record_internal(record_id)

        # Remove associated tombstones
        tombstone_ids_to_remove = [
            tid for tid, t in self._tombstones.items() if t.original_id == record_id
        ]
        for tid in tombstone_ids_to_remove:
            del self._tombstones[tid]

        # Record the transition before removal
        self._transition_state(
            record_id=record_id,
            from_state=record.state,
            to_state=MemoryState.TOMBSTONED,
            actor=actor,
            authority_ref=authority_ref,
            reason=reason or "Hard deleted",
        )

        del self._records[record_id]

    # -----------------------------------------------------------------------
    # Redaction
    # -----------------------------------------------------------------------

    def redact_record(
        self,
        record_id: str,
        spec: RedactionSpec,
        actor: str,
        authority_ref: str,
    ) -> MemoryRecord:
        """Redact a memory record.

        Args:
            record_id: The record to redact.
            spec: The redaction specification.
            actor: The actor performing the redaction.
            authority_ref: Authority reference for the operation.

        Returns:
            The redacted MemoryRecord.

        Raises:
            KeyError: If the record is not found.
            AuthorityRequired: If authority_ref is empty.
            RedactionError: If the record is already deleted or tombstoned.
        """
        if not authority_ref:
            raise AuthorityRequired("authority_ref is required for redaction")

        record = self._require_record_internal(record_id)

        if record.state in (MemoryState.DELETED, MemoryState.TOMBSTONED):
            raise RedactionError(f"Record '{record_id}' is already deleted or tombstoned")

        # Apply redaction based on level
        if spec.level == RedactionLevel.FULL:
            record.content = {"_redacted": True, "_replacement": spec.replacement_text}
        elif spec.level == RedactionLevel.PARTIAL:
            for field in spec.fields_to_redact:
                if field in record.content:
                    record.content[field] = spec.replacement_text
        elif spec.level == RedactionLevel.METADATA_ONLY:
            # Keep content, redact metadata
            record.metadata = {"_redacted": True, "_replacement": spec.replacement_text}

        # Record the transition
        self._transition_state(
            record_id=record_id,
            from_state=record.state,
            to_state=MemoryState.REDACTED,
            actor=actor,
            authority_ref=authority_ref,
            reason=spec.reason or "Redacted by request",
            metadata={"redaction_id": spec.redaction_id, "level": spec.level.value},
        )

        record.state = MemoryState.REDACTED
        record.updated_at = _now_iso()

        # Create tombstone for redaction
        tombstone = MemoryTombstone(
            original_id=record_id,
            tombstone_id=_generate_id(),
            state=MemoryState.REDACTED,
            deleted_at=_now_iso(),
            deleted_by=actor,
            authority_ref=authority_ref,
            reason=spec.reason or "Redacted by request",
            original_metadata=dict(record.metadata),
            redaction_spec=spec,
        )
        self._tombstones[tombstone.tombstone_id] = tombstone

        return record

    # -----------------------------------------------------------------------
    # Tombstone management
    # -----------------------------------------------------------------------

    def get_tombstone(self, tombstone_id: str) -> Optional[MemoryTombstone]:
        """Retrieve a tombstone by ID."""
        return self._tombstones.get(tombstone_id)

    def list_tombstones(
        self,
        original_id: Optional[str] = None,
        state: Optional[MemoryState] = None,
    ) -> List[MemoryTombstone]:
        """List tombstones with optional filters."""
        result = list(self._tombstones.values())
        if original_id is not None:
            result = [t for t in result if t.original_id == original_id]
        if state is not None:
            result = [t for t in result if t.state == state]
        return result

    def tombstone_count(self) -> int:
        """Return the total number of tombstones."""
        return len(self._tombstones)

    # -----------------------------------------------------------------------
    # State transitions (inspection/replay)
    # -----------------------------------------------------------------------

    def get_transitions(
        self,
        record_id: Optional[str] = None,
    ) -> List[StateTransition]:
        """Get state transitions, optionally filtered by record ID.

        Returns transitions in chronological order.
        """
        if record_id is not None:
            return [t for t in self._transitions if t.record_id == record_id]
        return list(self._transitions)

    def replay_transitions(self, record_id: str) -> List[StateTransition]:
        """Replay all state transitions for a record.

        Returns transitions in chronological order.
        """
        return [t for t in self._transitions if t.record_id == record_id]

    def inspect(self) -> Dict[str, Any]:
        """Return a summary of the manager state for inspection."""
        state_counts: Dict[str, int] = {}
        for record in self._records.values():
            state_counts[record.state.value] = state_counts.get(record.state.value, 0) + 1
        return {
            "total_records": len(self._records),
            "total_tombstones": len(self._tombstones),
            "total_transitions": len(self._transitions),
            "total_policies": len(self._policies),
            "state_distribution": state_counts,
        }

    # -----------------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the manager state to a JSON-compatible dict."""
        return {
            "records": {
                rid: {
                    "record_id": rec.record_id,
                    "content": rec.content,
                    "owner": rec.owner,
                    "state": rec.state.value,
                    "retention_policy_id": rec.retention_policy.policy_id if rec.retention_policy else None,
                    "created_at": rec.created_at,
                    "updated_at": rec.updated_at,
                    "metadata": rec.metadata,
                }
                for rid, rec in self._records.items()
            },
            "tombstones": {
                tid: {
                    "original_id": t.original_id,
                    "tombstone_id": t.tombstone_id,
                    "state": t.state.value,
                    "deleted_at": t.deleted_at,
                    "deleted_by": t.deleted_by,
                    "authority_ref": t.authority_ref,
                    "reason": t.reason,
                    "original_metadata": t.original_metadata,
                    "redaction_spec": {
                        "redaction_id": t.redaction_spec.redaction_id,
                        "level": t.redaction_spec.level.value,
                        "fields_to_redact": t.redaction_spec.fields_to_redact,
                        "replacement_text": t.redaction_spec.replacement_text,
                        "authority_ref": t.redaction_spec.authority_ref,
                        "reason": t.redaction_spec.reason,
                        "metadata": t.redaction_spec.metadata,
                    } if t.redaction_spec else None,
                    "metadata": t.metadata,
                }
                for tid, t in self._tombstones.items()
            },
            "transitions": [
                {
                    "transition_id": t.transition_id,
                    "record_id": t.record_id,
                    "from_state": t.from_state.value,
                    "to_state": t.to_state.value,
                    "actor": t.actor,
                    "authority_ref": t.authority_ref,
                    "reason": t.reason,
                    "timestamp": t.timestamp,
                    "metadata": t.metadata,
                }
                for t in self._transitions
            ],
            "policies": {
                pid: {
                    "policy_id": p.policy_id,
                    "policy_type": p.policy_type.value,
                    "duration_seconds": p.duration_seconds,
                    "condition": p.condition,
                    "metadata": p.metadata,
                }
                for pid, p in self._policies.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ForgettingPrivacyManager:
        """Deserialize a manager from a dict produced by to_dict()."""
        manager = cls()

        # Restore policies
        for pid, policy_data in data.get("policies", {}).items():
            policy = RetentionPolicy(
                policy_id=policy_data["policy_id"],
                policy_type=RetentionPolicyType(policy_data["policy_type"]),
                duration_seconds=policy_data.get("duration_seconds"),
                condition=policy_data.get("condition"),
                metadata=policy_data.get("metadata", {}),
            )
            manager._policies[pid] = policy

        # Restore records
        for rid, rec_data in data.get("records", {}).items():
            policy = None
            policy_id = rec_data.get("retention_policy_id")
            if policy_id and policy_id in manager._policies:
                policy = manager._policies[policy_id]
            record = MemoryRecord(
                record_id=rec_data["record_id"],
                content=rec_data["content"],
                owner=rec_data["owner"],
                state=MemoryState(rec_data["state"]),
                retention_policy=policy,
                created_at=rec_data.get("created_at", ""),
                updated_at=rec_data.get("updated_at", ""),
                metadata=rec_data.get("metadata", {}),
            )
            manager._records[rid] = record

        # Restore tombstones
        for tid, t_data in data.get("tombstones", {}).items():
            redaction_spec = None
            rs_data = t_data.get("redaction_spec")
            if rs_data:
                redaction_spec = RedactionSpec(
                    redaction_id=rs_data["redaction_id"],
                    level=RedactionLevel(rs_data["level"]),
                    fields_to_redact=rs_data.get("fields_to_redact", []),
                    replacement_text=rs_data.get("replacement_text", "[REDACTED]"),
                    authority_ref=rs_data.get("authority_ref", ""),
                    reason=rs_data.get("reason", ""),
                    metadata=rs_data.get("metadata", {}),
                )
            tombstone = MemoryTombstone(
                original_id=t_data["original_id"],
                tombstone_id=t_data["tombstone_id"],
                state=MemoryState(t_data["state"]),
                deleted_at=t_data["deleted_at"],
                deleted_by=t_data["deleted_by"],
                authority_ref=t_data["authority_ref"],
                reason=t_data["reason"],
                original_metadata=t_data.get("original_metadata", {}),
                redaction_spec=redaction_spec,
                metadata=t_data.get("metadata", {}),
            )
            manager._tombstones[tid] = tombstone

        # Restore transitions
        for t_data in data.get("transitions", []):
            transition = StateTransition(
                transition_id=t_data["transition_id"],
                record_id=t_data["record_id"],
                from_state=MemoryState(t_data["from_state"]),
                to_state=MemoryState(t_data["to_state"]),
                actor=t_data["actor"],
                authority_ref=t_data["authority_ref"],
                reason=t_data["reason"],
                timestamp=t_data.get("timestamp", ""),
                metadata=t_data.get("metadata", {}),
            )
            manager._transitions.append(transition)

        return manager

    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _require_record_internal(self, record_id: str) -> MemoryRecord:
        """Internal method to get a record regardless of state."""
        if record_id not in self._records:
            raise KeyError(f"Record '{record_id}' not found")
        return self._records[record_id]

    def _transition_state(
        self,
        record_id: str,
        from_state: MemoryState,
        to_state: MemoryState,
        actor: str,
        authority_ref: str,
        reason: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> StateTransition:
        """Record a state transition."""
        transition = StateTransition(
            transition_id=_generate_id(),
            record_id=record_id,
            from_state=from_state,
            to_state=to_state,
            actor=actor,
            authority_ref=authority_ref,
            reason=reason,
            metadata=dict(metadata or {}),
        )
        self._transitions.append(transition)
        return transition


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _now_ts() -> float:
    return datetime.now(timezone.utc).timestamp()


def _parse_iso(iso_str: str) -> float:
    """Parse an ISO timestamp string to a Unix timestamp."""
    try:
        dt = datetime.strptime(iso_str, "%Y-%m-%dT%H:%M:%S.%fZ")
        return dt.timestamp()
    except ValueError:
        try:
            dt = datetime.strptime(iso_str, "%Y-%m-%dT%H:%M:%SZ")
            return dt.timestamp()
        except ValueError:
            return 0.0


def _generate_id() -> str:
    return str(uuid.uuid4())
