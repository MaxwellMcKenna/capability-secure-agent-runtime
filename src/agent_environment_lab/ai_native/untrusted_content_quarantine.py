"""
Untrusted Content Quarantine: keep untrusted data separate from trusted control fields.

This module provides a quarantine mechanism for untrusted content that ensures
untrusted data (e.g., user input, external data, file contents) is kept separate
from trusted control fields (e.g., policy decisions, capability grants, intent metadata).

All state transitions are explicitly modeled for later inspection, replay, or verification.
Operations that involve authority, side effects, or cross-peer communication require
explicit policy/capability/proof inputs.

The quarantine uses a two-compartment model:
- Trusted compartment: control fields, policy decisions, capability grants, intent metadata
- Untrusted compartment: user input, external data, file contents, message bodies

Data can only move from untrusted to trusted via explicit quarantine release with
policy approval (e.g., after sanitization, validation, or human review).
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple, Union


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

QUARANTINE_SCHEMA_VERSION = "1.0.0"

# Compartment identifiers
COMPARTMENT_TRUSTED = "trusted"
COMPARTMENT_UNTRUSTED = "untrusted"
COMPARTMENT_QUARANTINED = "quarantined"

# Valid compartments
VALID_COMPARTMENTS = frozenset({
    COMPARTMENT_TRUSTED,
    COMPARTMENT_UNTRUSTED,
    COMPARTMENT_QUARANTINED,
})

# Default quarantine tags
TAG_USER_INPUT = "user_input"
TAG_EXTERNAL_DATA = "external_data"
TAG_FILE_CONTENT = "file_content"
TAG_MESSAGE_BODY = "message_body"
TAG_NETWORK_RESPONSE = "network_response"
TAG_UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class QuarantineError(Exception):
    """Base exception for quarantine errors."""
    pass


class InvalidCompartmentError(QuarantineError):
    """Raised when an invalid compartment is specified."""

    def __init__(self, compartment: str) -> None:
        self.compartment = compartment
        super().__init__(f"Invalid compartment: {compartment!r}")


class InvalidTagError(QuarantineError):
    """Raised when an invalid tag is specified."""

    def __init__(self, tag: str) -> None:
        self.tag = tag
        super().__init__(f"Invalid tag: {tag!r}")


class QuarantineViolationError(QuarantineError):
    """Raised when a quarantine rule is violated."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


class ReleaseDeniedError(QuarantineError):
    """Raised when a quarantine release is denied."""

    def __init__(self, item_id: str, reason: str) -> None:
        self.item_id = item_id
        self.reason = reason
        super().__init__(f"Release denied for item {item_id!r}: {reason}")


class CompartmentMismatchError(QuarantineError):
    """Raised when an operation crosses compartments without authorization."""

    def __init__(self, from_compartment: str, to_compartment: str, operation: str) -> None:
        self.from_compartment = from_compartment
        self.to_compartment = to_compartment
        self.operation = operation
        super().__init__(
            f"Cannot {operation} from {from_compartment!r} to {to_compartment!r} "
            f"without explicit quarantine release"
        )


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class QuarantineState(str, Enum):
    """Possible states of a quarantined item."""
    QUARANTINED = "quarantined"
    PENDING_REVIEW = "pending_review"
    RELEASED = "released"
    REJECTED = "rejected"
    EXPIRED = "expired"


class ReleasePolicy(str, Enum):
    """Policies for releasing items from quarantine."""
    MANUAL_REVIEW = "manual_review"  # Requires human review
    AUTOMATIC_SANITIZED = "automatic_sanitized"  # Automatically released after sanitization
    POLICY_APPROVED = "policy_approved"  # Released by policy decision
    NEVER = "never"  # Never release (permanent quarantine)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuarantineTag:
    """A tag describing the origin or type of quarantined content."""
    name: str
    description: str = ""
    requires_sanitization: bool = False
    requires_review: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise InvalidTagError("Tag name must be non-empty")


# Predefined quarantine tags
TAGS: Dict[str, QuarantineTag] = {
    TAG_USER_INPUT: QuarantineTag(
        name=TAG_USER_INPUT,
        description="Direct user input (e.g., form fields, chat messages)",
        requires_sanitization=True,
        requires_review=False,
    ),
    TAG_EXTERNAL_DATA: QuarantineTag(
        name=TAG_EXTERNAL_DATA,
        description="Data from external sources (e.g., APIs, databases)",
        requires_sanitization=True,
        requires_review=False,
    ),
    TAG_FILE_CONTENT: QuarantineTag(
        name=TAG_FILE_CONTENT,
        description="Content read from files",
        requires_sanitization=False,
        requires_review=False,
    ),
    TAG_MESSAGE_BODY: QuarantineTag(
        name=TAG_MESSAGE_BODY,
        description="Body of a message from another agent",
        requires_sanitization=False,
        requires_review=True,
    ),
    TAG_NETWORK_RESPONSE: QuarantineTag(
        name=TAG_NETWORK_RESPONSE,
        description="Response from a network request",
        requires_sanitization=True,
        requires_review=False,
    ),
    TAG_UNKNOWN: QuarantineTag(
        name=TAG_UNKNOWN,
        description="Unknown or unclassified content",
        requires_sanitization=True,
        requires_review=True,
    ),
}


@dataclass(frozen=True)
class QuarantineItem:
    """A single quarantined data item with metadata."""
    item_id: str
    compartment: str  # trusted, untrusted, quarantined
    state: str  # quarantined, pending_review, released, rejected, expired
    content: Any
    tags: Tuple[str, ...] = field(default_factory=tuple)
    source: str = ""  # Description of where the content came from
    policy_ref: str = ""  # Reference to the policy that governs this item
    released_by: str = ""  # Who/what released this item
    released_at: str = ""  # ISO timestamp of release
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.compartment not in VALID_COMPARTMENTS:
            raise InvalidCompartmentError(self.compartment)
        if self.state not in [s.value for s in QuarantineState]:
            raise ValueError(f"Invalid state: {self.state!r}")
        if not self.item_id:
            object.__setattr__(self, "item_id", str(uuid.uuid4()))
        if not self.created_at:
            object.__setattr__(self, "created_at", _now_iso())

    @property
    def is_quarantined(self) -> bool:
        return self.state == QuarantineState.QUARANTINED.value

    @property
    def is_released(self) -> bool:
        return self.state == QuarantineState.RELEASED.value

    @property
    def is_rejected(self) -> bool:
        return self.state == QuarantineState.REJECTED.value

    @property
    def is_pending_review(self) -> bool:
        return self.state == QuarantineState.PENDING_REVIEW.value

    def to_dict(self) -> Dict[str, Any]:
        return {
            "item_id": self.item_id,
            "compartment": self.compartment,
            "state": self.state,
            "content": self.content,
            "tags": list(self.tags),
            "source": self.source,
            "policy_ref": self.policy_ref,
            "released_by": self.released_by,
            "released_at": self.released_at,
            "created_at": self.created_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> QuarantineItem:
        return cls(
            item_id=data.get("item_id", ""),
            compartment=data.get("compartment", COMPARTMENT_QUARANTINED),
            state=data.get("state", QuarantineState.QUARANTINED.value),
            content=data.get("content"),
            tags=tuple(data.get("tags", [])),
            source=data.get("source", ""),
            policy_ref=data.get("policy_ref", ""),
            released_by=data.get("released_by", ""),
            released_at=data.get("released_at", ""),
            created_at=data.get("created_at", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass(frozen=True)
class QuarantineRelease:
    """A record of a quarantine release decision."""
    release_id: str
    item_id: str
    released_by: str  # Who/what authorized the release
    policy_ref: str  # Policy that authorized the release
    reason: str
    approved: bool
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.release_id:
            object.__setattr__(self, "release_id", str(uuid.uuid4()))
        if not self.timestamp:
            object.__setattr__(self, "timestamp", _now_iso())


@dataclass(frozen=True)
class QuarantineStateTransition:
    """A recorded state transition for a quarantined item."""
    transition_id: str
    item_id: str
    from_state: str
    to_state: str
    actor: str
    reason: str
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.transition_id:
            object.__setattr__(self, "transition_id", str(uuid.uuid4()))
        if not self.timestamp:
            object.__setattr__(self, "timestamp", _now_iso())


# ---------------------------------------------------------------------------
# Quarantine rules
# ---------------------------------------------------------------------------


class QuarantineRule:
    """A rule that governs how quarantined content is handled."""

    def __init__(
        self,
        rule_id: str,
        description: str,
        check_fn: Any = None,
    ) -> None:
        self.rule_id = rule_id
        self.description = description
        self._check_fn = check_fn

    def check(self, item: QuarantineItem, context: Optional[Dict[str, Any]] = None) -> bool:
        """Check if the item satisfies this rule.

        Returns True if the rule passes, False otherwise.
        """
        if self._check_fn is not None:
            return self._check_fn(item, context or {})
        return True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "description": self.description,
        }


# Built-in rules
RULES: Dict[str, QuarantineRule] = {
    "no_control_in_untrusted": QuarantineRule(
        rule_id="no_control_in_untrusted",
        description="Control fields must not be placed in the untrusted compartment",
        check_fn=lambda item, ctx: not (
            item.compartment == COMPARTMENT_UNTRUSTED
            and item.metadata.get("is_control", False)
        ),
    ),
    "no_content_in_trusted_without_release": QuarantineRule(
        rule_id="no_content_in_trusted_without_release",
        description="Content data must be released from quarantine before entering trusted compartment",
        check_fn=lambda item, ctx: not (
            item.compartment == COMPARTMENT_TRUSTED
            and item.state != QuarantineState.RELEASED.value
            and item.metadata.get("is_content", False)
        ),
    ),
    "require_sanitization_for_user_input": QuarantineRule(
        rule_id="require_sanitization_for_user_input",
        description="User input must be sanitized before release",
        check_fn=lambda item, ctx: not (
            TAG_USER_INPUT in item.tags
            and item.state == QuarantineState.RELEASED.value
            and not ctx.get("sanitized", False)
        ),
    ),
    "require_review_for_message_body": QuarantineRule(
        rule_id="require_review_for_message_body",
        description="Message body content requires review before release",
        check_fn=lambda item, ctx: not (
            TAG_MESSAGE_BODY in item.tags
            and item.state == QuarantineState.RELEASED.value
            and not ctx.get("reviewed", False)
        ),
    ),
}


# ---------------------------------------------------------------------------
# Quarantine Engine
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class UntrustedContentQuarantine:
    """
    Quarantine engine that keeps untrusted data separate from trusted control fields.

    Provides methods to:
    - Place content into quarantine (untrusted compartment)
    - Tag content by origin/type
    - Review and release content with policy approval
    - Track all state transitions for inspection/replay/verification
    - Enforce rules that prevent mixing of trusted and untrusted data

    All state transitions are recorded for later inspection, replay, or verification.
    Operations that involve authority, side effects, or cross-peer communication
    require explicit policy/capability/proof inputs.
    """

    def __init__(
        self,
        rules: Optional[Dict[str, QuarantineRule]] = None,
    ) -> None:
        self._items: Dict[str, QuarantineItem] = {}
        self._releases: Dict[str, QuarantineRelease] = {}
        self._transitions: List[QuarantineStateTransition] = []
        self._rules: Dict[str, QuarantineRule] = rules or dict(RULES)

    # ------------------------------------------------------------------
    # Quarantine operations
    # ------------------------------------------------------------------

    def quarantine(
        self,
        content: Any,
        tags: Optional[List[str]] = None,
        source: str = "",
        policy_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        item_id: Optional[str] = None,
    ) -> QuarantineItem:
        """
        Place content into quarantine.

        The content is placed in the untrusted compartment with state 'quarantined'.
        Tags describe the origin/type of the content.

        Args:
            content: The content to quarantine.
            tags: List of tag names describing the content origin/type.
            source: Description of where the content came from.
            policy_ref: Reference to the policy that governs this item.
            metadata: Additional metadata.
            item_id: Optional explicit item ID.

        Returns:
            The newly created QuarantineItem.

        Raises:
            InvalidTagError: If an invalid tag is specified.
        """
        validated_tags: List[str] = []
        for tag in (tags or [TAG_UNKNOWN]):
            if tag not in TAGS:
                raise InvalidTagError(tag)
            validated_tags.append(tag)

        meta = dict(metadata or {})
        meta["is_content"] = True
        meta["is_control"] = False

        item = QuarantineItem(
            item_id=item_id or _generate_id(),
            compartment=COMPARTMENT_UNTRUSTED,
            state=QuarantineState.QUARANTINED.value,
            content=content,
            tags=tuple(validated_tags),
            source=source,
            policy_ref=policy_ref,
            metadata=meta,
        )

        # Check rules
        for rule in self._rules.values():
            if not rule.check(item):
                raise QuarantineViolationError(
                    f"Rule '{rule.rule_id}' violated: {rule.description}"
                )

        self._items[item.item_id] = item
        self._record_transition(
            item_id=item.item_id,
            from_state="",
            to_state=QuarantineState.QUARANTINED.value,
            actor="system",
            reason=f"Content quarantined from source: {source}",
            metadata={"tags": validated_tags},
        )

        return item

    def mark_for_review(
        self,
        item_id: str,
        actor: str = "system",
        reason: str = "Marked for review",
    ) -> QuarantineItem:
        """
        Mark a quarantined item as pending review.

        Args:
            item_id: The ID of the item to mark for review.
            actor: Who/what is marking the item for review.
            reason: Reason for marking for review.

        Returns:
            The updated QuarantineItem.

        Raises:
            KeyError: If the item is not found.
            QuarantineViolationError: If the item is not in quarantined state.
        """
        item = self._require_item(item_id)
        if item.state != QuarantineState.QUARANTINED.value:
            raise QuarantineViolationError(
                f"Cannot mark item {item_id!r} for review: "
                f"current state is {item.state!r}, expected 'quarantined'"
            )

        updated = QuarantineItem(
            item_id=item.item_id,
            compartment=item.compartment,
            state=QuarantineState.PENDING_REVIEW.value,
            content=item.content,
            tags=item.tags,
            source=item.source,
            policy_ref=item.policy_ref,
            released_by=item.released_by,
            released_at=item.released_at,
            created_at=item.created_at,
            metadata=dict(item.metadata),
        )
        self._items[item_id] = updated
        self._record_transition(
            item_id=item_id,
            from_state=QuarantineState.QUARANTINED.value,
            to_state=QuarantineState.PENDING_REVIEW.value,
            actor=actor,
            reason=reason,
        )
        return updated

    def release(
        self,
        item_id: str,
        released_by: str,
        policy_ref: str = "",
        reason: str = "Released from quarantine",
        sanitized: bool = False,
        reviewed: bool = False,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> QuarantineItem:
        """
        Release an item from quarantine into the trusted compartment.

        This is the only way to move data from untrusted to trusted.
        Requires explicit policy/capability/proof inputs.

        Args:
            item_id: The ID of the item to release.
            released_by: Who/what is authorizing the release.
            policy_ref: Reference to the policy that authorizes the release.
            reason: Reason for the release.
            sanitized: Whether the content has been sanitized.
            reviewed: Whether the content has been reviewed.
            metadata: Additional metadata for the release.

        Returns:
            The updated QuarantineItem (now in trusted compartment).

        Raises:
            KeyError: If the item is not found.
            ReleaseDeniedError: If the release is denied by policy or rules.
            QuarantineViolationError: If the item is not in a releasable state.
        """
        item = self._require_item(item_id)

        # Check if item is in a releasable state
        if item.state not in (
            QuarantineState.QUARANTINED.value,
            QuarantineState.PENDING_REVIEW.value,
        ):
            raise QuarantineViolationError(
                f"Cannot release item {item_id!r}: "
                f"current state is {item.state!r}, expected 'quarantined' or 'pending_review'"
            )

        # Check rules for release
        context = {
            "sanitized": sanitized,
            "reviewed": reviewed,
            "released_by": released_by,
            "policy_ref": policy_ref,
        }
        for rule in self._rules.values():
            if not rule.check(item, context):
                raise ReleaseDeniedError(
                    item_id,
                    f"Rule '{rule.rule_id}' denied release: {rule.description}"
                )

        # Create release record
        release = QuarantineRelease(
            item_id=item_id,
            released_by=released_by,
            policy_ref=policy_ref,
            reason=reason,
            approved=True,
            metadata=metadata or {},
        )
        self._releases[release.release_id] = release

        # Update item
        updated = QuarantineItem(
            item_id=item.item_id,
            compartment=COMPARTMENT_TRUSTED,
            state=QuarantineState.RELEASED.value,
            content=item.content,
            tags=item.tags,
            source=item.source,
            policy_ref=policy_ref,
            released_by=released_by,
            released_at=release.timestamp,
            created_at=item.created_at,
            metadata=dict(item.metadata),
        )
        self._items[item_id] = updated

        self._record_transition(
            item_id=item_id,
            from_state=item.state,
            to_state=QuarantineState.RELEASED.value,
            actor=released_by,
            reason=reason,
            metadata={
                "release_id": release.release_id,
                "policy_ref": policy_ref,
                "sanitized": sanitized,
                "reviewed": reviewed,
            },
        )

        return updated

    def reject(
        self,
        item_id: str,
        rejected_by: str,
        reason: str = "Rejected from quarantine",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> QuarantineItem:
        """
        Reject a quarantined item (permanently deny release).

        Args:
            item_id: The ID of the item to reject.
            rejected_by: Who/what is rejecting the item.
            reason: Reason for rejection.
            metadata: Additional metadata.

        Returns:
            The updated QuarantineItem (state = rejected).

        Raises:
            KeyError: If the item is not found.
            QuarantineViolationError: If the item is not in a rejectable state.
        """
        item = self._require_item(item_id)
        if item.state not in (
            QuarantineState.QUARANTINED.value,
            QuarantineState.PENDING_REVIEW.value,
        ):
            raise QuarantineViolationError(
                f"Cannot reject item {item_id!r}: "
                f"current state is {item.state!r}, expected 'quarantined' or 'pending_review'"
            )

        updated = QuarantineItem(
            item_id=item.item_id,
            compartment=item.compartment,
            state=QuarantineState.REJECTED.value,
            content=item.content,
            tags=item.tags,
            source=item.source,
            policy_ref=item.policy_ref,
            released_by=item.released_by,
            released_at=item.released_at,
            created_at=item.created_at,
            metadata=dict(item.metadata),
        )
        self._items[item_id] = updated

        self._record_transition(
            item_id=item_id,
            from_state=item.state,
            to_state=QuarantineState.REJECTED.value,
            actor=rejected_by,
            reason=reason,
            metadata=metadata or {},
        )

        return updated

    def expire(
        self,
        item_id: str,
        actor: str = "system",
        reason: str = "Item expired",
    ) -> QuarantineItem:
        """
        Mark a quarantined item as expired.

        Args:
            item_id: The ID of the item to expire.
            actor: Who/what is expiring the item.
            reason: Reason for expiration.

        Returns:
            The updated QuarantineItem (state = expired).

        Raises:
            KeyError: If the item is not found.
        """
        item = self._require_item(item_id)
        if item.state == QuarantineState.EXPIRED.value:
            return item  # Already expired

        updated = QuarantineItem(
            item_id=item.item_id,
            compartment=item.compartment,
            state=QuarantineState.EXPIRED.value,
            content=item.content,
            tags=item.tags,
            source=item.source,
            policy_ref=item.policy_ref,
            released_by=item.released_by,
            released_at=item.released_at,
            created_at=item.created_at,
            metadata=dict(item.metadata),
        )
        self._items[item_id] = updated

        self._record_transition(
            item_id=item_id,
            from_state=item.state,
            to_state=QuarantineState.EXPIRED.value,
            actor=actor,
            reason=reason,
        )

        return updated

    # ------------------------------------------------------------------
    # Query operations
    # ------------------------------------------------------------------

    def get_item(self, item_id: str) -> Optional[QuarantineItem]:
        """Retrieve a quarantined item by ID."""
        return self._items.get(item_id)

    def require_item(self, item_id: str) -> QuarantineItem:
        """Retrieve a quarantined item by ID, raising KeyError if not found."""
        return self._require_item(item_id)

    def _require_item(self, item_id: str) -> QuarantineItem:
        item = self._items.get(item_id)
        if item is None:
            raise KeyError(f"Quarantine item '{item_id}' not found")
        return item

    def list_items(
        self,
        compartment: Optional[str] = None,
        state: Optional[str] = None,
        tag: Optional[str] = None,
    ) -> List[QuarantineItem]:
        """
        List quarantined items, optionally filtered.

        Args:
            compartment: Filter by compartment ('trusted', 'untrusted', 'quarantined').
            state: Filter by state ('quarantined', 'pending_review', 'released', 'rejected', 'expired').
            tag: Filter by tag name.

        Returns:
            A list of matching QuarantineItem instances.
        """
        result = list(self._items.values())
        if compartment is not None:
            if compartment not in VALID_COMPARTMENTS:
                raise InvalidCompartmentError(compartment)
            result = [i for i in result if i.compartment == compartment]
        if state is not None:
            result = [i for i in result if i.state == state]
        if tag is not None:
            result = [i for i in result if tag in i.tags]
        return result

    def list_quarantined(self) -> List[QuarantineItem]:
        """List all items currently in quarantine (untrusted compartment)."""
        return self.list_items(compartment=COMPARTMENT_UNTRUSTED)

    def list_released(self) -> List[QuarantineItem]:
        """List all items that have been released to the trusted compartment."""
        return self.list_items(compartment=COMPARTMENT_TRUSTED, state=QuarantineState.RELEASED.value)

    def list_pending_review(self) -> List[QuarantineItem]:
        """List all items pending review."""
        return self.list_items(state=QuarantineState.PENDING_REVIEW.value)

    def count(
        self,
        compartment: Optional[str] = None,
        state: Optional[str] = None,
    ) -> int:
        """Count items, optionally filtered."""
        items = self.list_items(compartment=compartment, state=state)
        return len(items)

    # ------------------------------------------------------------------
    # Release history
    # ------------------------------------------------------------------

    def get_release(self, release_id: str) -> Optional[QuarantineRelease]:
        """Retrieve a release record by ID."""
        return self._releases.get(release_id)

    def list_releases(
        self,
        item_id: Optional[str] = None,
        released_by: Optional[str] = None,
    ) -> List[QuarantineRelease]:
        """List release records, optionally filtered."""
        result = list(self._releases.values())
        if item_id is not None:
            result = [r for r in result if r.item_id == item_id]
        if released_by is not None:
            result = [r for r in result if r.released_by == released_by]
        return result

    # ------------------------------------------------------------------
    # State transitions (for inspection/replay/verification)
    # ------------------------------------------------------------------

    def _record_transition(
        self,
        item_id: str,
        from_state: str,
        to_state: str,
        actor: str,
        reason: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> QuarantineStateTransition:
        """Record a state transition for later inspection/replay."""
        transition = QuarantineStateTransition(
            item_id=item_id,
            from_state=from_state,
            to_state=to_state,
            actor=actor,
            reason=reason,
            metadata=metadata or {},
        )
        self._transitions.append(transition)
        return transition

    def get_transitions(
        self,
        item_id: Optional[str] = None,
        actor: Optional[str] = None,
        limit: int = 100,
    ) -> List[QuarantineStateTransition]:
        """Retrieve recorded state transitions, optionally filtered."""
        result = list(self._transitions)
        if item_id is not None:
            result = [t for t in result if t.item_id == item_id]
        if actor is not None:
            result = [t for t in result if t.actor == actor]
        return result[-limit:] if len(result) > limit else result

    def replay_item(self, item_id: str) -> List[QuarantineStateTransition]:
        """Replay all state transitions for a specific item."""
        return self.get_transitions(item_id=item_id)

    # ------------------------------------------------------------------
    # Rules management
    # ------------------------------------------------------------------

    def add_rule(self, rule: QuarantineRule) -> None:
        """Add a quarantine rule."""
        self._rules[rule.rule_id] = rule

    def remove_rule(self, rule_id: str) -> bool:
        """Remove a quarantine rule. Returns True if removed."""
        if rule_id in self._rules:
            del self._rules[rule_id]
            return True
        return False

    def get_rule(self, rule_id: str) -> Optional[QuarantineRule]:
        """Retrieve a rule by ID."""
        return self._rules.get(rule_id)

    def list_rules(self) -> List[QuarantineRule]:
        """List all registered rules."""
        return list(self._rules.values())

    # ------------------------------------------------------------------
    # Compartment checking
    # ------------------------------------------------------------------

    def is_trusted(self, item_id: str) -> bool:
        """Check if an item is in the trusted compartment."""
        item = self._items.get(item_id)
        if item is None:
            return False
        return item.compartment == COMPARTMENT_TRUSTED

    def is_untrusted(self, item_id: str) -> bool:
        """Check if an item is in the untrusted compartment."""
        item = self._items.get(item_id)
        if item is None:
            return False
        return item.compartment == COMPARTMENT_UNTRUSTED

    def is_quarantined(self, item_id: str) -> bool:
        """Check if an item is currently quarantined."""
        item = self._items.get(item_id)
        if item is None:
            return False
        return item.compartment == COMPARTMENT_UNTRUSTED and item.is_quarantined

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the quarantine state to a JSON-compatible dict."""
        return {
            "items": {
                iid: item.to_dict()
                for iid, item in self._items.items()
            },
            "releases": {
                rid: {
                    "release_id": r.release_id,
                    "item_id": r.item_id,
                    "released_by": r.released_by,
                    "policy_ref": r.policy_ref,
                    "reason": r.reason,
                    "approved": r.approved,
                    "timestamp": r.timestamp,
                    "metadata": r.metadata,
                }
                for rid, r in self._releases.items()
            },
            "transitions": [
                {
                    "transition_id": t.transition_id,
                    "item_id": t.item_id,
                    "from_state": t.from_state,
                    "to_state": t.to_state,
                    "actor": t.actor,
                    "reason": t.reason,
                    "timestamp": t.timestamp,
                    "metadata": t.metadata,
                }
                for t in self._transitions
            ],
            "rules": {
                rid: rule.to_dict()
                for rid, rule in self._rules.items()
            },
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> UntrustedContentQuarantine:
        """Deserialize quarantine state from a dict produced by to_dict()."""
        q = cls(rules={})
        # Restore items
        for iid, item_data in data.get("items", {}).items():
            q._items[iid] = QuarantineItem.from_dict(item_data)
        # Restore releases
        for rid, release_data in data.get("releases", {}).items():
            q._releases[rid] = QuarantineRelease(
                release_id=release_data.get("release_id", rid),
                item_id=release_data.get("item_id", ""),
                released_by=release_data.get("released_by", ""),
                policy_ref=release_data.get("policy_ref", ""),
                reason=release_data.get("reason", ""),
                approved=release_data.get("approved", False),
                timestamp=release_data.get("timestamp", ""),
                metadata=release_data.get("metadata", {}),
            )
        # Restore transitions
        for t_data in data.get("transitions", []):
            q._transitions.append(QuarantineStateTransition(
                transition_id=t_data.get("transition_id", ""),
                item_id=t_data.get("item_id", ""),
                from_state=t_data.get("from_state", ""),
                to_state=t_data.get("to_state", ""),
                actor=t_data.get("actor", ""),
                reason=t_data.get("reason", ""),
                timestamp=t_data.get("timestamp", ""),
                metadata=t_data.get("metadata", {}),
            ))
        # Restore rules
        for rid, rule_data in data.get("rules", {}).items():
            q._rules[rid] = QuarantineRule(
                rule_id=rule_data.get("rule_id", rid),
                description=rule_data.get("description", ""),
            )
        return q

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def inspect(self) -> Dict[str, Any]:
        """Return a summary of the quarantine state for inspection."""
        compartments: Dict[str, int] = {}
        states: Dict[str, int] = {}
        tag_counts: Dict[str, int] = {}
        for item in self._items.values():
            compartments[item.compartment] = compartments.get(item.compartment, 0) + 1
            states[item.state] = states.get(item.state, 0) + 1
            for tag in item.tags:
                tag_counts[tag] = tag_counts.get(tag, 0) + 1
        return {
            "total_items": len(self._items),
            "total_releases": len(self._releases),
            "total_transitions": len(self._transitions),
            "total_rules": len(self._rules),
            "compartments": compartments,
            "states": states,
            "tag_counts": tag_counts,
        }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def clear(self) -> None:
        """Remove all items, releases, and transitions."""
        self._items.clear()
        self._releases.clear()
        self._transitions.clear()

    def remove_item(self, item_id: str) -> bool:
        """Remove a quarantined item. Returns True if removed."""
        if item_id in self._items:
            del self._items[item_id]
            return True
        return False


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def create_quarantine_tag(name: str, description: str = "", requires_sanitization: bool = False, requires_review: bool = False) -> QuarantineTag:
    """Create a custom quarantine tag."""
    tag = QuarantineTag(
        name=name,
        description=description,
        requires_sanitization=requires_sanitization,
        requires_review=requires_review,
    )
    TAGS[name] = tag
    return tag


def is_content_safe_for_control(content: Any) -> bool:
    """Check if content is safe to use as a control field.

    Content is safe if it contains no executable code, no sensitive data,
    and no structural elements that could be confused with control fields.
    This is a simplified check; production should use a more thorough analysis.
    """
    if content is None:
        return True
    if isinstance(content, (bool, int, float)):
        return True
    if isinstance(content, str):
        # Reject strings that look like code or control structures
        dangerous_patterns = [
            "import ", "exec(", "eval(", "__import__", "os.system",
            "subprocess", "lambda:", "class ", "def ",
        ]
        for pattern in dangerous_patterns:
            if pattern in content.lower():
                return False
        return True
    if isinstance(content, (list, tuple)):
        return all(is_content_safe_for_control(item) for item in content)
    if isinstance(content, dict):
        return all(
            isinstance(k, str) and is_content_safe_for_control(v)
            for k, v in content.items()
        )
    return False


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "UntrustedContentQuarantine",
    "QuarantineItem",
    "QuarantineRelease",
    "QuarantineStateTransition",
    "QuarantineTag",
    "QuarantineRule",
    "QuarantineState",
    "ReleasePolicy",
    "QuarantineError",
    "InvalidCompartmentError",
    "InvalidTagError",
    "QuarantineViolationError",
    "ReleaseDeniedError",
    "CompartmentMismatchError",
    "TAGS",
    "TAG_USER_INPUT",
    "TAG_EXTERNAL_DATA",
    "TAG_FILE_CONTENT",
    "TAG_MESSAGE_BODY",
    "TAG_NETWORK_RESPONSE",
    "TAG_UNKNOWN",
    "COMPARTMENT_TRUSTED",
    "COMPARTMENT_UNTRUSTED",
    "COMPARTMENT_QUARANTINED",
    "create_quarantine_tag",
    "is_content_safe_for_control",
]
