"""
Data-flow labels: track trusted control data separately from untrusted content.

This module provides a lightweight label system for distinguishing between
trusted control data (e.g., policy decisions, capability grants, intent metadata)
and untrusted content (e.g., user input, external data, file contents).

Labels are modeled as explicit state transitions that can be inspected, replayed,
or verified by later waves. Operations that involve authority, side effects, or
cross-peer communication require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Canonical label categories
LABEL_TRUSTED = "trusted"
LABEL_UNTRUSTED = "untrusted"
LABEL_CONTROL = "control"
LABEL_CONTENT = "content"
LABEL_MIXED = "mixed"

# Valid label strings for validation
VALID_LABELS = frozenset({
    LABEL_TRUSTED,
    LABEL_UNTRUSTED,
    LABEL_CONTROL,
    LABEL_CONTENT,
    LABEL_MIXED,
})

# Composite label combinations (trust + role)
VALID_COMPOSITE_LABELS = frozenset({
    f"{trust}:{role}"
    for trust in (LABEL_TRUSTED, LABEL_UNTRUSTED)
    for role in (LABEL_CONTROL, LABEL_CONTENT)
}) | {LABEL_MIXED}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DataFlowLabelError(Exception):
    """Base exception for data-flow label errors."""
    pass


class InvalidLabelError(DataFlowLabelError):
    """Raised when an invalid label is used."""

    def __init__(self, label: str, reason: str = "") -> None:
        self.label = label
        self.reason = reason
        msg = f"Invalid label {label!r}"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class LabelMismatchError(DataFlowLabelError):
    """Raised when labels are combined incompatibly."""

    def __init__(self, label_a: str, label_b: str, operation: str) -> None:
        self.label_a = label_a
        self.label_b = label_b
        self.operation = operation
        super().__init__(
            f"Cannot {operation} label {label_a!r} with label {label_b!r}"
        )


class LabelTransitionError(DataFlowLabelError):
    """Raised when a label transition is not allowed."""

    def __init__(self, from_label: str, to_label: str, reason: str = "") -> None:
        self.from_label = from_label
        self.to_label = to_label
        self.reason = reason
        msg = f"Cannot transition from {from_label!r} to {to_label!r}"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


# ---------------------------------------------------------------------------
# Label type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DataFlowLabel:
    """
    An immutable data-flow label.

    Labels are composed of a trust dimension (trusted/untrusted) and a role
    dimension (control/content), or the special 'mixed' label for combined data.
    """
    value: str

    def __post_init__(self) -> None:
        if self.value not in VALID_COMPOSITE_LABELS:
            raise InvalidLabelError(
                self.value,
                f"must be one of {sorted(VALID_COMPOSITE_LABELS)}"
            )

    @property
    def is_trusted(self) -> bool:
        """True if the label indicates trusted data."""
        return self.value.startswith(LABEL_TRUSTED)

    @property
    def is_untrusted(self) -> bool:
        """True if the label indicates untrusted data."""
        return self.value.startswith(LABEL_UNTRUSTED)

    @property
    def is_control(self) -> bool:
        """True if the label indicates control data."""
        return self.value.endswith(LABEL_CONTROL)

    @property
    def is_content(self) -> bool:
        """True if the label indicates content data."""
        return self.value.endswith(LABEL_CONTENT)

    @property
    def is_mixed(self) -> bool:
        """True if the label is mixed (combined trusted/untrusted)."""
        return self.value == LABEL_MIXED

    def to_dict(self) -> Dict[str, Any]:
        return {"value": self.value}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DataFlowLabel:
        return cls(value=data["value"])

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return f"DataFlowLabel({self.value!r})"


# ---------------------------------------------------------------------------
# Canonical label instances
# ---------------------------------------------------------------------------

TRUSTED_CONTROL = DataFlowLabel("trusted:control")
TRUSTED_CONTENT = DataFlowLabel("trusted:content")
UNTRUSTED_CONTROL = DataFlowLabel("untrusted:control")
UNTRUSTED_CONTENT = DataFlowLabel("untrusted:content")
MIXED = DataFlowLabel("mixed")


# ---------------------------------------------------------------------------
# Label combinators
# ---------------------------------------------------------------------------

# Allowed label combinations for combine()
# Maps (label_a, label_b) -> result label
_COMBINE_TABLE: Dict[Tuple[str, str], str] = {
    # Same labels combine to same
    ("trusted:control", "trusted:control"): "trusted:control",
    ("trusted:content", "trusted:content"): "trusted:content",
    ("untrusted:control", "untrusted:control"): "untrusted:control",
    ("untrusted:content", "untrusted:content"): "untrusted:content",
    # Trusted + trusted -> trusted (role may differ -> content)
    ("trusted:control", "trusted:content"): "trusted:content",
    ("trusted:content", "trusted:control"): "trusted:content",
    # Untrusted + untrusted -> untrusted (role may differ -> content)
    ("untrusted:control", "untrusted:content"): "untrusted:content",
    ("untrusted:content", "untrusted:control"): "untrusted:content",
    # Trusted + untrusted -> mixed (any role combination)
    ("trusted:control", "untrusted:control"): "mixed",
    ("trusted:control", "untrusted:content"): "mixed",
    ("trusted:content", "untrusted:control"): "mixed",
    ("trusted:content", "untrusted:content"): "mixed",
    ("untrusted:control", "trusted:control"): "mixed",
    ("untrusted:control", "trusted:content"): "mixed",
    ("untrusted:content", "trusted:control"): "mixed",
    ("untrusted:content", "trusted:content"): "mixed",
    # Mixed + anything -> mixed
    ("mixed", "trusted:control"): "mixed",
    ("mixed", "trusted:content"): "mixed",
    ("mixed", "untrusted:control"): "mixed",
    ("mixed", "untrusted:content"): "mixed",
    ("mixed", "mixed"): "mixed",
    ("trusted:control", "mixed"): "mixed",
    ("trusted:content", "mixed"): "mixed",
    ("untrusted:control", "mixed"): "mixed",
    ("untrusted:content", "mixed"): "mixed",
}


def combine_labels(label_a: DataFlowLabel, label_b: DataFlowLabel) -> DataFlowLabel:
    """
    Combine two data-flow labels into one.

    The combination follows a lattice:
    - Same labels combine to the same label.
    - Trusted + trusted -> trusted (content if roles differ).
    - Untrusted + untrusted -> untrusted (content if roles differ).
    - Trusted + untrusted -> mixed.
    - Mixed + anything -> mixed.

    Args:
        label_a: First label.
        label_b: Second label.

    Returns:
        The combined DataFlowLabel.

    Raises:
        LabelMismatchError: If the labels cannot be combined (should not happen
            with the current table, but provides a safety net).
    """
    key = (label_a.value, label_b.value)
    result = _COMBINE_TABLE.get(key)
    if result is None:
        raise LabelMismatchError(label_a.value, label_b.value, "combine")
    return DataFlowLabel(result)


# ---------------------------------------------------------------------------
# Label transitions
# ---------------------------------------------------------------------------

# Allowed transitions for transition_label()
# Maps (from_label, to_label) -> allowed (bool)
_TRANSITION_TABLE: Dict[Tuple[str, str], bool] = {
    # Trusted -> trusted (same or stricter role)
    ("trusted:control", "trusted:control"): True,
    ("trusted:control", "trusted:content"): True,
    ("trusted:content", "trusted:content"): True,
    # Untrusted -> untrusted (same or stricter role)
    ("untrusted:control", "untrusted:control"): True,
    ("untrusted:control", "untrusted:content"): True,
    ("untrusted:content", "untrusted:content"): True,
    # Trusted -> untrusted (downgrade) - requires explicit policy
    ("trusted:control", "untrusted:control"): False,
    ("trusted:control", "untrusted:content"): False,
    ("trusted:content", "untrusted:content"): False,
    # Untrusted -> trusted (upgrade) - requires explicit policy
    ("untrusted:control", "trusted:control"): False,
    ("untrusted:control", "trusted:content"): False,
    ("untrusted:content", "trusted:content"): False,
    # Mixed transitions
    ("mixed", "mixed"): True,
    ("mixed", "trusted:control"): False,
    ("mixed", "trusted:content"): False,
    ("mixed", "untrusted:control"): False,
    ("mixed", "untrusted:content"): False,
    # To mixed (combining)
    ("trusted:control", "mixed"): True,
    ("trusted:content", "mixed"): True,
    ("untrusted:control", "mixed"): True,
    ("untrusted:content", "mixed"): True,
}


def can_transition(from_label: DataFlowLabel, to_label: DataFlowLabel) -> bool:
    """
    Check if a label transition is allowed without explicit policy.

    Args:
        from_label: The current label.
        to_label: The desired label.

    Returns:
        True if the transition is allowed, False otherwise.
    """
    key = (from_label.value, to_label.value)
    return _TRANSITION_TABLE.get(key, False)


def transition_label(
    from_label: DataFlowLabel,
    to_label: DataFlowLabel,
    policy_approved: bool = False,
) -> DataFlowLabel:
    """
    Transition a data-flow label from one value to another.

    By default, only safe transitions (same trust level, same or stricter role)
    are allowed. Transitions that change trust level (upgrade or downgrade)
    require explicit policy approval.

    Args:
        from_label: The current label.
        to_label: The desired label.
        policy_approved: Whether the transition has been approved by policy.

    Returns:
        The new DataFlowLabel (to_label).

    Raises:
        LabelTransitionError: If the transition is not allowed.
    """
    if from_label == to_label:
        return to_label

    key = (from_label.value, to_label.value)
    allowed = _TRANSITION_TABLE.get(key)

    if allowed is None:
        raise LabelTransitionError(
            from_label.value,
            to_label.value,
            "transition not defined"
        )

    if allowed:
        return to_label

    # Transition requires policy approval
    if not policy_approved:
        raise LabelTransitionError(
            from_label.value,
            to_label.value,
            "transition changes trust level and requires policy approval"
        )

    return to_label


# ---------------------------------------------------------------------------
# Labeled data container
# ---------------------------------------------------------------------------


@dataclass
class LabeledData:
    """
    A container for data with an associated data-flow label.

    Provides methods for safe combination and transition of labeled data.
    """
    data: Any
    label: DataFlowLabel
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.label, DataFlowLabel):
            raise TypeError(f"label must be a DataFlowLabel, got {type(self.label)}")

    @property
    def is_trusted(self) -> bool:
        return self.label.is_trusted

    @property
    def is_untrusted(self) -> bool:
        return self.label.is_untrusted

    @property
    def is_control(self) -> bool:
        return self.label.is_control

    @property
    def is_content(self) -> bool:
        return self.label.is_content

    @property
    def is_mixed(self) -> bool:
        return self.label.is_mixed

    def combine(self, other: LabeledData) -> LabeledData:
        """
        Combine this labeled data with another, producing a new LabeledData
        with the combined label.

        The data values are combined into a tuple (self.data, other.data).

        Args:
            other: Another LabeledData instance.

        Returns:
            A new LabeledData with combined label and data.
        """
        new_label = combine_labels(self.label, other.label)
        new_data = (self.data, other.data)
        new_metadata = {
            "combined_from": [self.label.value, other.label.value],
            "source_labels": {
                "a": self.metadata.get("source", "unknown"),
                "b": other.metadata.get("source", "unknown"),
            },
        }
        return LabeledData(
            data=new_data,
            label=new_label,
            metadata=new_metadata,
        )

    def transition(
        self,
        to_label: Union[DataFlowLabel, str],
        policy_approved: bool = False,
    ) -> LabeledData:
        """
        Transition this labeled data to a new label.

        Args:
            to_label: The target label (DataFlowLabel or string).
            policy_approved: Whether the transition is policy-approved.

        Returns:
            A new LabeledData with the new label (data unchanged).

        Raises:
            LabelTransitionError: If the transition is not allowed.
        """
        if isinstance(to_label, str):
            to_label = DataFlowLabel(to_label)
        new_label = transition_label(self.label, to_label, policy_approved=policy_approved)
        new_metadata = dict(self.metadata)
        new_metadata["transitioned_from"] = self.label.value
        new_metadata["transitioned_to"] = new_label.value
        new_metadata["policy_approved"] = policy_approved
        return LabeledData(
            data=self.data,
            label=new_label,
            metadata=new_metadata,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "data": self.data,
            "label": self.label.to_dict(),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LabeledData:
        return cls(
            data=data["data"],
            label=DataFlowLabel.from_dict(data["label"]),
            metadata=data.get("metadata", {}),
        )

    def __repr__(self) -> str:
        return f"LabeledData(label={self.label!r}, data={self.data!r})"


# ---------------------------------------------------------------------------
# Labeled value (simple scalar wrapper)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LabeledValue:
    """
    A simple labeled scalar value.

    Useful for tracking labels on individual fields or parameters without
    the full container overhead.
    """
    value: Any
    label: DataFlowLabel

    def __post_init__(self) -> None:
        if not isinstance(self.label, DataFlowLabel):
            raise TypeError(f"label must be a DataFlowLabel, got {type(self.label)}")

    def to_dict(self) -> Dict[str, Any]:
        return {"value": self.value, "label": self.label.to_dict()}

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LabeledValue:
        return cls(
            value=data["value"],
            label=DataFlowLabel.from_dict(data["label"]),
        )

    def __repr__(self) -> str:
        return f"LabeledValue(label={self.label!r}, value={self.value!r})"


# ---------------------------------------------------------------------------
# Label propagation rules
# ---------------------------------------------------------------------------


def propagate_label_for_operation(
    input_labels: List[DataFlowLabel],
    operation: str,
) -> DataFlowLabel:
    """
    Determine the output label for an operation based on input labels.

    Rules:
    - If any input is untrusted, the output is untrusted (or mixed if also trusted).
    - If any input is mixed, the output is mixed.
    - If all inputs are trusted, the output is trusted.
    - Control inputs produce control output; content inputs produce content output.
    - If roles differ, the output is content.

    Args:
        input_labels: List of input DataFlowLabels.
        operation: The operation name (for potential future rule customization).

    Returns:
        The propagated DataFlowLabel.
    """
    if not input_labels:
        return TRUSTED_CONTROL

    # Check for mixed
    if any(l.is_mixed for l in input_labels):
        return MIXED

    # Check trust levels
    has_untrusted = any(l.is_untrusted for l in input_labels)
    has_trusted = any(l.is_trusted for l in input_labels)

    if has_untrusted and has_trusted:
        return MIXED

    if has_untrusted:
        # All untrusted (or only untrusted)
        all_control = all(l.is_control for l in input_labels)
        if all_control:
            return UNTRUSTED_CONTROL
        return UNTRUSTED_CONTENT

    # All trusted
    all_control = all(l.is_control for l in input_labels)
    if all_control:
        return TRUSTED_CONTROL
    return TRUSTED_CONTENT


# ---------------------------------------------------------------------------
# Labeled data store (in-memory, for testing and simple use)
# ---------------------------------------------------------------------------


class LabeledDataStore:
    """
    An in-memory store for labeled data items.

    Provides methods to store, retrieve, and query labeled data by label.
    Useful for testing and simple use cases.
    """

    def __init__(self) -> None:
        self._items: Dict[str, LabeledData] = {}

    def put(self, item_id: str, data: LabeledData) -> None:
        """Store a labeled data item."""
        self._items[item_id] = data

    def get(self, item_id: str) -> Optional[LabeledData]:
        """Retrieve a labeled data item by ID."""
        return self._items.get(item_id)

    def remove(self, item_id: str) -> bool:
        """Remove a labeled data item. Returns True if removed."""
        if item_id in self._items:
            del self._items[item_id]
            return True
        return False

    def list_by_label(self, label: Union[DataFlowLabel, str]) -> List[Tuple[str, LabeledData]]:
        """List all items with a specific label."""
        if isinstance(label, str):
            label = DataFlowLabel(label)
        return [
            (item_id, item)
            for item_id, item in self._items.items()
            if item.label == label
        ]

    def list_trusted(self) -> List[Tuple[str, LabeledData]]:
        """List all items with trusted labels."""
        return [
            (item_id, item)
            for item_id, item in self._items.items()
            if item.is_trusted
        ]

    def list_untrusted(self) -> List[Tuple[str, LabeledData]]:
        """List all items with untrusted labels."""
        return [
            (item_id, item)
            for item_id, item in self._items.items()
            if item.is_untrusted
        ]

    def list_control(self) -> List[Tuple[str, LabeledData]]:
        """List all items with control labels."""
        return [
            (item_id, item)
            for item_id, item in self._items.items()
            if item.is_control
        ]

    def list_content(self) -> List[Tuple[str, LabeledData]]:
        """List all items with content labels."""
        return [
            (item_id, item)
            for item_id, item in self._items.items()
            if item.is_content
        ]

    def list_mixed(self) -> List[Tuple[str, LabeledData]]:
        """List all items with mixed labels."""
        return [
            (item_id, item)
            for item_id, item in self._items.items()
            if item.is_mixed
        ]

    def clear(self) -> None:
        """Remove all items."""
        self._items.clear()

    @property
    def count(self) -> int:
        return len(self._items)

    def to_dict(self) -> Dict[str, Any]:
        return {
            item_id: item.to_dict()
            for item_id, item in self._items.items()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LabeledDataStore:
        store = cls()
        for item_id, item_data in data.items():
            store.put(item_id, LabeledData.from_dict(item_data))
        return store


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def label_from_string(label_str: str) -> DataFlowLabel:
    """
    Create a DataFlowLabel from a string.

    Accepts both simple labels (trusted, untrusted, control, content, mixed)
    and composite labels (trusted:control, untrusted:content, etc.).

    Args:
        label_str: The label string.

    Returns:
        A DataFlowLabel instance.

    Raises:
        InvalidLabelError: If the string is not a valid label.
    """
    # Normalize
    normalized = label_str.strip().lower()

    # Map simple labels to composite
    simple_to_composite = {
        "trusted": "trusted:control",
        "untrusted": "untrusted:content",
        "control": "trusted:control",
        "content": "untrusted:content",
    }

    if normalized in simple_to_composite:
        return DataFlowLabel(simple_to_composite[normalized])

    return DataFlowLabel(normalized)


def is_trusted(label: Union[DataFlowLabel, str]) -> bool:
    """Check if a label indicates trusted data."""
    if isinstance(label, str):
        label = label_from_string(label)
    return label.is_trusted


def is_untrusted(label: Union[DataFlowLabel, str]) -> bool:
    """Check if a label indicates untrusted data."""
    if isinstance(label, str):
        label = label_from_string(label)
    return label.is_untrusted


def is_control(label: Union[DataFlowLabel, str]) -> bool:
    """Check if a label indicates control data."""
    if isinstance(label, str):
        label = label_from_string(label)
    return label.is_control


def is_content(label: Union[DataFlowLabel, str]) -> bool:
    """Check if a label indicates content data."""
    if isinstance(label, str):
        label = label_from_string(label)
    return label.is_content


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def labeled_data_to_json(data: LabeledData) -> str:
    """Serialize LabeledData to JSON string."""
    return json.dumps(data.to_dict(), default=str, sort_keys=True)


def labeled_data_from_json(json_str: str) -> LabeledData:
    """Deserialize LabeledData from JSON string."""
    data = json.loads(json_str)
    return LabeledData.from_dict(data)


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "TRUSTED_CONTROL",
    "TRUSTED_CONTENT",
    "UNTRUSTED_CONTROL",
    "UNTRUSTED_CONTENT",
    "MIXED",
    "DataFlowLabel",
    "DataFlowLabelError",
    "InvalidLabelError",
    "LabelMismatchError",
    "LabelTransitionError",
    "LabeledData",
    "LabeledValue",
    "LabeledDataStore",
    "combine_labels",
    "can_transition",
    "transition_label",
    "propagate_label_for_operation",
    "label_from_string",
    "is_trusted",
    "is_untrusted",
    "is_control",
    "is_content",
    "labeled_data_to_json",
    "labeled_data_from_json",
]
