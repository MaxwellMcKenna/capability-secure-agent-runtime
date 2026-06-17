"""
Self-Improvement Sandbox: separate candidate improvements from production runtime.

Provides a sandboxed environment where candidate improvements (instrument variants,
policy changes, memory updates) can be evaluated against verified outcomes without
affecting the production system. State transitions are explicit and inspectable.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# State machine for sandbox items
# ---------------------------------------------------------------------------


class SandboxItemState(Enum):
    """Explicit state transitions for a sandbox item."""
    PROPOSED = "proposed"
    EVALUATING = "evaluating"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SandboxError(Exception):
    """Base exception for sandbox errors."""
    pass


class InvalidTransitionError(SandboxError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, item_id: str, from_state: SandboxItemState, to_state: SandboxItemState) -> None:
        self.item_id = item_id
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Invalid transition for item {item_id!r}: "
            f"{from_state.value} -> {to_state.value}"
        )


class ItemNotFoundError(SandboxError):
    """Raised when a sandbox item is not found."""

    def __init__(self, item_id: str) -> None:
        self.item_id = item_id
        super().__init__(f"Sandbox item not found: {item_id!r}")


class PolicyDeniedError(SandboxError):
    """Raised when a policy check denies an operation."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Policy denied: {reason}")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class SandboxItem:
    """A candidate improvement being evaluated in the sandbox."""
    item_id: str
    item_type: str  # e.g., "instrument_variant", "policy_change", "memory_update"
    description: str
    payload: dict[str, Any] = field(default_factory=dict)
    state: SandboxItemState = SandboxItemState.PROPOSED
    score: float = 0.0
    evaluator_notes: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def transition_to(self, new_state: SandboxItemState) -> None:
        """Transition this item to a new state, validating the transition."""
        valid_transitions = {
            SandboxItemState.PROPOSED: {SandboxItemState.EVALUATING, SandboxItemState.REJECTED},
            SandboxItemState.EVALUATING: {SandboxItemState.ACCEPTED, SandboxItemState.REJECTED, SandboxItemState.FAILED},
            SandboxItemState.ACCEPTED: set(),
            SandboxItemState.REJECTED: set(),
            SandboxItemState.FAILED: set(),
        }
        allowed = valid_transitions.get(self.state, set())
        if new_state not in allowed:
            raise InvalidTransitionError(self.item_id, self.state, new_state)
        self.state = new_state
        self.updated_at = _now_iso()


# ---------------------------------------------------------------------------
# Policy check function type
# ---------------------------------------------------------------------------

PolicyCheckFn = Callable[[SandboxItem], bool]


# ---------------------------------------------------------------------------
# SelfImprovementSandbox
# ---------------------------------------------------------------------------


class SelfImprovementSandbox:
    """
    Sandbox for evaluating candidate improvements before production deployment.

    Maintains a collection of SandboxItems with explicit state transitions.
    Supports policy checks, evaluation functions, and serialization for later
    inspection, replay, or verification.
    """

    def __init__(self, policy_checks: Optional[list[PolicyCheckFn]] = None) -> None:
        self._items: dict[str, SandboxItem] = {}
        self._policy_checks: list[PolicyCheckFn] = list(policy_checks or [])

    # -----------------------------------------------------------------------
    # Item management
    # -----------------------------------------------------------------------

    def propose(
        self,
        item_type: str,
        description: str,
        payload: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> SandboxItem:
        """Propose a new candidate improvement.

        Args:
            item_type: Type of improvement (e.g., "instrument_variant", "policy_change").
            description: Human-readable description.
            payload: The actual improvement data.
            metadata: Optional metadata.

        Returns:
            The newly created SandboxItem in PROPOSED state.

        Raises:
            PolicyDeniedError: If any policy check fails.
        """
        item = SandboxItem(
            item_id=_generate_id(),
            item_type=item_type,
            description=description,
            payload=payload or {},
            state=SandboxItemState.PROPOSED,
            created_at=_now_iso(),
            updated_at=_now_iso(),
            metadata=metadata or {},
        )

        # Run policy checks
        for check in self._policy_checks:
            if not check(item):
                raise PolicyDeniedError(f"Policy check failed for item {item.item_id!r}")

        self._items[item.item_id] = item
        return item

    def get(self, item_id: str) -> SandboxItem:
        """Retrieve a sandbox item by ID.

        Raises ItemNotFoundError if not found.
        """
        if item_id not in self._items:
            raise ItemNotFoundError(item_id)
        return self._items[item_id]

    def list_items(
        self,
        item_type: Optional[str] = None,
        state: Optional[SandboxItemState] = None,
    ) -> list[SandboxItem]:
        """List sandbox items with optional filters."""
        items = list(self._items.values())
        if item_type is not None:
            items = [i for i in items if i.item_type == item_type]
        if state is not None:
            items = [i for i in items if i.state == state]
        return sorted(items, key=lambda i: i.created_at)

    def remove(self, item_id: str) -> None:
        """Remove a sandbox item by ID.

        Raises ItemNotFoundError if not found.
        """
        if item_id not in self._items:
            raise ItemNotFoundError(item_id)
        del self._items[item_id]

    # -----------------------------------------------------------------------
    # State transitions
    # -----------------------------------------------------------------------

    def start_evaluation(self, item_id: str) -> SandboxItem:
        """Move an item from PROPOSED to EVALUATING.

        Raises InvalidTransitionError if the transition is not allowed.
        Raises ItemNotFoundError if the item does not exist.
        """
        item = self.get(item_id)
        item.transition_to(SandboxItemState.EVALUATING)
        return item

    def accept(self, item_id: str, score: float = 1.0, notes: str = "") -> SandboxItem:
        """Accept an item after evaluation.

        Args:
            item_id: The item to accept.
            score: Evaluation score (0.0 to 1.0).
            notes: Optional evaluator notes.

        Raises InvalidTransitionError if the transition is not allowed.
        Raises ItemNotFoundError if the item does not exist.
        """
        item = self.get(item_id)
        item.transition_to(SandboxItemState.ACCEPTED)
        item.score = score
        item.evaluator_notes = notes
        return item

    def reject(self, item_id: str, notes: str = "") -> SandboxItem:
        """Reject an item.

        Args:
            item_id: The item to reject.
            notes: Optional reason for rejection.

        Raises InvalidTransitionError if the transition is not allowed.
        Raises ItemNotFoundError if the item does not exist.
        """
        item = self.get(item_id)
        item.transition_to(SandboxItemState.REJECTED)
        item.evaluator_notes = notes
        return item

    def fail(self, item_id: str, notes: str = "") -> SandboxItem:
        """Mark an item as failed during evaluation.

        Args:
            item_id: The item to mark as failed.
            notes: Optional failure details.

        Raises InvalidTransitionError if the transition is not allowed.
        Raises ItemNotFoundError if the item does not exist.
        """
        item = self.get(item_id)
        item.transition_to(SandboxItemState.FAILED)
        item.evaluator_notes = notes
        return item

    # -----------------------------------------------------------------------
    # Policy management
    # -----------------------------------------------------------------------

    def add_policy_check(self, check: PolicyCheckFn) -> None:
        """Add a policy check function.

        The function receives a SandboxItem and must return True if the item
        passes the policy, False otherwise.
        """
        self._policy_checks.append(check)

    def clear_policy_checks(self) -> None:
        """Remove all policy checks."""
        self._policy_checks.clear()

    # -----------------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the sandbox to a JSON-compatible dict."""
        return {
            "items": {
                item_id: {
                    "item_id": item.item_id,
                    "item_type": item.item_type,
                    "description": item.description,
                    "payload": item.payload,
                    "state": item.state.value,
                    "score": item.score,
                    "evaluator_notes": item.evaluator_notes,
                    "created_at": item.created_at,
                    "updated_at": item.updated_at,
                    "metadata": item.metadata,
                }
                for item_id, item in self._items.items()
            },
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SelfImprovementSandbox:
        """Deserialize a sandbox from a dict (as produced by to_dict)."""
        sandbox = cls()
        for item_id, item_data in data.get("items", {}).items():
            item = SandboxItem(
                item_id=item_data["item_id"],
                item_type=item_data["item_type"],
                description=item_data["description"],
                payload=item_data.get("payload", {}),
                state=SandboxItemState(item_data["state"]),
                score=item_data.get("score", 0.0),
                evaluator_notes=item_data.get("evaluator_notes", ""),
                created_at=item_data.get("created_at", ""),
                updated_at=item_data.get("updated_at", ""),
                metadata=item_data.get("metadata", {}),
            )
            sandbox._items[item_id] = item
        return sandbox

    # -----------------------------------------------------------------------
    # Inspection helpers
    # -----------------------------------------------------------------------

    def accepted_items(self) -> list[SandboxItem]:
        """Return all accepted items."""
        return self.list_items(state=SandboxItemState.ACCEPTED)

    def rejected_items(self) -> list[SandboxItem]:
        """Return all rejected items."""
        return self.list_items(state=SandboxItemState.REJECTED)

    def failed_items(self) -> list[SandboxItem]:
        """Return all failed items."""
        return self.list_items(state=SandboxItemState.FAILED)

    def pending_items(self) -> list[SandboxItem]:
        """Return all items still in PROPOSED or EVALUATING state."""
        return [
            i for i in self._items.values()
            if i.state in (SandboxItemState.PROPOSED, SandboxItemState.EVALUATING)
        ]

    def count_by_state(self) -> dict[str, int]:
        """Return a count of items grouped by state."""
        counts: dict[str, int] = {}
        for item in self._items.values():
            state = item.state.value
            counts[state] = counts.get(state, 0) + 1
        return counts
