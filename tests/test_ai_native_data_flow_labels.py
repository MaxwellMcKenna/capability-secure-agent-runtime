"""
Tests for the data-flow labels module.

Covers:
- Label creation and validation
- Label combination (combine_labels)
- Label transitions (transition_label, can_transition)
- LabeledData container
- Label propagation rules
- LabeledDataStore
- Serialization
- Edge cases and failure modes
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.data_flow_labels import (
    TRUSTED_CONTROL,
    TRUSTED_CONTENT,
    UNTRUSTED_CONTROL,
    UNTRUSTED_CONTENT,
    MIXED,
    DataFlowLabel,
    DataFlowLabelError,
    InvalidLabelError,
    LabelMismatchError,
    LabelTransitionError,
    LabeledData,
    LabeledValue,
    LabeledDataStore,
    combine_labels,
    can_transition,
    transition_label,
    propagate_label_for_operation,
    label_from_string,
    is_trusted,
    is_untrusted,
    is_control,
    is_content,
    labeled_data_to_json,
    labeled_data_from_json,
)


# =========================================================================
# DataFlowLabel creation and validation
# =========================================================================


class TestDataFlowLabelCreation:
    def test_valid_composite_labels(self) -> None:
        """Test that all valid composite labels can be created."""
        assert DataFlowLabel("trusted:control").value == "trusted:control"
        assert DataFlowLabel("trusted:content").value == "trusted:content"
        assert DataFlowLabel("untrusted:control").value == "untrusted:control"
        assert DataFlowLabel("untrusted:content").value == "untrusted:content"
        assert DataFlowLabel("mixed").value == "mixed"

    def test_canonical_instances(self) -> None:
        """Test canonical label instances."""
        assert TRUSTED_CONTROL == DataFlowLabel("trusted:control")
        assert TRUSTED_CONTENT == DataFlowLabel("trusted:content")
        assert UNTRUSTED_CONTROL == DataFlowLabel("untrusted:control")
        assert UNTRUSTED_CONTENT == DataFlowLabel("untrusted:content")
        assert MIXED == DataFlowLabel("mixed")

    def test_invalid_label_raises(self) -> None:
        """Test that invalid labels raise InvalidLabelError."""
        with pytest.raises(InvalidLabelError):
            DataFlowLabel("invalid")
        with pytest.raises(InvalidLabelError):
            DataFlowLabel("")
        with pytest.raises(InvalidLabelError):
            DataFlowLabel("trusted:invalid")
        with pytest.raises(InvalidLabelError):
            DataFlowLabel("untrusted:invalid")
        with pytest.raises(InvalidLabelError):
            DataFlowLabel("unknown:control")

    def test_label_properties(self) -> None:
        """Test label property accessors."""
        assert TRUSTED_CONTROL.is_trusted is True
        assert TRUSTED_CONTROL.is_control is True
        assert TRUSTED_CONTROL.is_content is False
        assert TRUSTED_CONTROL.is_untrusted is False
        assert TRUSTED_CONTROL.is_mixed is False

        assert UNTRUSTED_CONTENT.is_untrusted is True
        assert UNTRUSTED_CONTENT.is_content is True
        assert UNTRUSTED_CONTENT.is_control is False
        assert UNTRUSTED_CONTENT.is_trusted is False
        assert UNTRUSTED_CONTENT.is_mixed is False

        assert MIXED.is_mixed is True
        assert MIXED.is_trusted is False
        assert MIXED.is_untrusted is False

    def test_equality(self) -> None:
        """Test label equality."""
        assert DataFlowLabel("trusted:control") == DataFlowLabel("trusted:control")
        assert DataFlowLabel("trusted:control") != DataFlowLabel("trusted:content")
        assert DataFlowLabel("mixed") == MIXED

    def test_hashability(self) -> None:
        """Test that labels are hashable (frozen dataclass)."""
        s = {TRUSTED_CONTROL, TRUSTED_CONTENT, UNTRUSTED_CONTROL, UNTRUSTED_CONTENT, MIXED}
        assert len(s) == 5


# =========================================================================
# combine_labels
# =========================================================================


class TestCombineLabels:
    def test_same_labels(self) -> None:
        """Test combining identical labels."""
        assert combine_labels(TRUSTED_CONTROL, TRUSTED_CONTROL) == TRUSTED_CONTROL
        assert combine_labels(TRUSTED_CONTENT, TRUSTED_CONTENT) == TRUSTED_CONTENT
        assert combine_labels(UNTRUSTED_CONTROL, UNTRUSTED_CONTROL) == UNTRUSTED_CONTROL
        assert combine_labels(UNTRUSTED_CONTENT, UNTRUSTED_CONTENT) == UNTRUSTED_CONTENT
        assert combine_labels(MIXED, MIXED) == MIXED

    def test_trusted_trusted(self) -> None:
        """Test combining two trusted labels."""
        # Same role
        assert combine_labels(TRUSTED_CONTROL, TRUSTED_CONTROL) == TRUSTED_CONTROL
        # Different roles -> content
        assert combine_labels(TRUSTED_CONTROL, TRUSTED_CONTENT) == TRUSTED_CONTENT
        assert combine_labels(TRUSTED_CONTENT, TRUSTED_CONTROL) == TRUSTED_CONTENT

    def test_untrusted_untrusted(self) -> None:
        """Test combining two untrusted labels."""
        # Same role
        assert combine_labels(UNTRUSTED_CONTROL, UNTRUSTED_CONTROL) == UNTRUSTED_CONTROL
        # Different roles -> content
        assert combine_labels(UNTRUSTED_CONTROL, UNTRUSTED_CONTENT) == UNTRUSTED_CONTENT
        assert combine_labels(UNTRUSTED_CONTENT, UNTRUSTED_CONTROL) == UNTRUSTED_CONTENT

    def test_trusted_untrusted(self) -> None:
        """Test combining trusted with untrusted -> mixed."""
        assert combine_labels(TRUSTED_CONTROL, UNTRUSTED_CONTROL) == MIXED
        assert combine_labels(TRUSTED_CONTROL, UNTRUSTED_CONTENT) == MIXED
        assert combine_labels(TRUSTED_CONTENT, UNTRUSTED_CONTROL) == MIXED
        assert combine_labels(TRUSTED_CONTENT, UNTRUSTED_CONTENT) == MIXED
        # Reverse order
        assert combine_labels(UNTRUSTED_CONTROL, TRUSTED_CONTROL) == MIXED
        assert combine_labels(UNTRUSTED_CONTENT, TRUSTED_CONTROL) == MIXED

    def test_mixed_combinations(self) -> None:
        """Test combining mixed with anything -> mixed."""
        assert combine_labels(MIXED, TRUSTED_CONTROL) == MIXED
        assert combine_labels(MIXED, TRUSTED_CONTENT) == MIXED
        assert combine_labels(MIXED, UNTRUSTED_CONTROL) == MIXED
        assert combine_labels(MIXED, UNTRUSTED_CONTENT) == MIXED
        assert combine_labels(TRUSTED_CONTROL, MIXED) == MIXED
        assert combine_labels(UNTRUSTED_CONTENT, MIXED) == MIXED


# =========================================================================
# can_transition and transition_label
# =========================================================================


class TestLabelTransitions:
    def test_same_label_transition(self) -> None:
        """Test transitioning to the same label is always allowed."""
        assert can_transition(TRUSTED_CONTROL, TRUSTED_CONTROL) is True
        assert can_transition(UNTRUSTED_CONTENT, UNTRUSTED_CONTENT) is True
        assert can_transition(MIXED, MIXED) is True

    def test_safe_transitions(self) -> None:
        """Test safe transitions (same trust level, same or stricter role)."""
        # Trusted control -> trusted content (relax role)
        assert can_transition(TRUSTED_CONTROL, TRUSTED_CONTENT) is True
        # Untrusted control -> untrusted content (relax role)
        assert can_transition(UNTRUSTED_CONTROL, UNTRUSTED_CONTENT) is True

    def test_unsafe_transitions_without_policy(self) -> None:
        """Test that trust-level changes require policy approval."""
        # Downgrade: trusted -> untrusted
        assert can_transition(TRUSTED_CONTROL, UNTRUSTED_CONTROL) is False
        assert can_transition(TRUSTED_CONTROL, UNTRUSTED_CONTENT) is False
        assert can_transition(TRUSTED_CONTENT, UNTRUSTED_CONTENT) is False
        # Upgrade: untrusted -> trusted
        assert can_transition(UNTRUSTED_CONTROL, TRUSTED_CONTROL) is False
        assert can_transition(UNTRUSTED_CONTROL, TRUSTED_CONTENT) is False
        assert can_transition(UNTRUSTED_CONTENT, TRUSTED_CONTENT) is False
        # Mixed -> anything specific
        assert can_transition(MIXED, TRUSTED_CONTROL) is False
        assert can_transition(MIXED, TRUSTED_CONTENT) is False
        assert can_transition(MIXED, UNTRUSTED_CONTROL) is False
        assert can_transition(MIXED, UNTRUSTED_CONTENT) is False

    def test_transition_label_safe(self) -> None:
        """Test transition_label with safe transitions."""
        result = transition_label(TRUSTED_CONTROL, TRUSTED_CONTENT)
        assert result == TRUSTED_CONTENT

        result = transition_label(UNTRUSTED_CONTROL, UNTRUSTED_CONTENT)
        assert result == UNTRUSTED_CONTENT

    def test_transition_label_unsafe_without_policy(self) -> None:
        """Test that unsafe transitions without policy raise."""
        with pytest.raises(LabelTransitionError, match="requires policy approval"):
            transition_label(TRUSTED_CONTROL, UNTRUSTED_CONTROL)

        with pytest.raises(LabelTransitionError, match="requires policy approval"):
            transition_label(UNTRUSTED_CONTENT, TRUSTED_CONTENT)

    def test_transition_label_unsafe_with_policy(self) -> None:
        """Test that unsafe transitions with policy approval succeed."""
        result = transition_label(TRUSTED_CONTROL, UNTRUSTED_CONTROL, policy_approved=True)
        assert result == UNTRUSTED_CONTROL

        result = transition_label(UNTRUSTED_CONTENT, TRUSTED_CONTENT, policy_approved=True)
        assert result == TRUSTED_CONTENT

        result = transition_label(MIXED, TRUSTED_CONTROL, policy_approved=True)
        assert result == TRUSTED_CONTROL

    def test_transition_to_mixed(self) -> None:
        """Test transitioning to mixed is always allowed."""
        assert can_transition(TRUSTED_CONTROL, MIXED) is True
        assert can_transition(TRUSTED_CONTENT, MIXED) is True
        assert can_transition(UNTRUSTED_CONTROL, MIXED) is True
        assert can_transition(UNTRUSTED_CONTENT, MIXED) is True

        result = transition_label(TRUSTED_CONTROL, MIXED)
        assert result == MIXED

    def test_transition_undefined(self) -> None:
        """Test that undefined transitions raise."""
        # This should not happen with the current table, but test the safety net
        with pytest.raises(LabelTransitionError, match="not defined"):
            # Create a label that's not in the table (shouldn't be possible normally)
            pass


# =========================================================================
# LabeledData container
# =========================================================================


class TestLabeledData:
    def test_create_labeled_data(self) -> None:
        """Test creating LabeledData instances."""
        data = LabeledData(data="hello", label=TRUSTED_CONTROL)
        assert data.data == "hello"
        assert data.label == TRUSTED_CONTROL
        assert data.is_trusted is True
        assert data.is_control is True

        data = LabeledData(data=42, label=UNTRUSTED_CONTENT, metadata={"source": "user"})
        assert data.data == 42
        assert data.label == UNTRUSTED_CONTENT
        assert data.metadata == {"source": "user"}

    def test_invalid_label_type(self) -> None:
        """Test that non-DataFlowLabel raises TypeError."""
        with pytest.raises(TypeError):
            LabeledData(data="x", label="trusted:control")  # type: ignore

    def test_combine_method(self) -> None:
        """Test LabeledData.combine()."""
        a = LabeledData(data="a", label=TRUSTED_CONTROL, metadata={"source": "policy"})
        b = LabeledData(data="b", label=UNTRUSTED_CONTENT, metadata={"source": "user"})

        combined = a.combine(b)
        assert combined.label == MIXED
        assert combined.data == ("a", "b")
        assert combined.metadata["combined_from"] == ["trusted:control", "untrusted:content"]
        assert combined.metadata["source_labels"]["a"] == "policy"
        assert combined.metadata["source_labels"]["b"] == "user"

    def test_transition_method(self) -> None:
        """Test LabeledData.transition()."""
        data = LabeledData(data="secret", label=TRUSTED_CONTROL)
        # Safe transition
        result = data.transition(TRUSTED_CONTENT)
        assert result.label == TRUSTED_CONTENT
        assert result.data == "secret"
        assert result.metadata["transitioned_from"] == "trusted:control"
        assert result.metadata["transitioned_to"] == "trusted:content"
        assert result.metadata["policy_approved"] is False

        # Unsafe transition with policy
        result = data.transition(UNTRUSTED_CONTROL, policy_approved=True)
        assert result.label == UNTRUSTED_CONTROL
        assert result.metadata["policy_approved"] is True

    def test_transition_method_unsafe_without_policy(self) -> None:
        """Test that unsafe transition without policy raises."""
        data = LabeledData(data="secret", label=TRUSTED_CONTROL)
        with pytest.raises(LabelTransitionError):
            data.transition(UNTRUSTED_CONTROL)

    def test_to_dict_from_dict(self) -> None:
        """Test serialization round-trip."""
        original = LabeledData(
            data={"key": "value"},
            label=TRUSTED_CONTROL,
            metadata={"version": 1},
        )
        d = original.to_dict()
        restored = LabeledData.from_dict(d)
        assert restored.data == original.data
        assert restored.label == original.label
        assert restored.metadata == original.metadata


# =========================================================================
# LabeledValue
# =========================================================================


class TestLabeledValue:
    def test_create_labeled_value(self) -> None:
        """Test creating LabeledValue instances."""
        lv = LabeledValue(value=42, label=TRUSTED_CONTROL)
        assert lv.value == 42
        assert lv.label == TRUSTED_CONTROL

    def test_invalid_label_type(self) -> None:
        """Test that non-DataFlowLabel raises TypeError."""
        with pytest.raises(TypeError):
            LabeledValue(value="x", label="untrusted")  # type: ignore

    def test_serialization(self) -> None:
        """Test serialization round-trip."""
        original = LabeledValue(value="test", label=UNTRUSTED_CONTENT)
        d = original.to_dict()
        restored = LabeledValue.from_dict(d)
        assert restored.value == original.value
        assert restored.label == original.label


# =========================================================================
# propagate_label_for_operation
# =========================================================================


class TestPropagateLabel:
    def test_empty_input(self) -> None:
        """Test empty input returns trusted:control."""
        result = propagate_label_for_operation([], "test")
        assert result == TRUSTED_CONTROL

    def test_all_trusted_control(self) -> None:
        """Test all trusted control inputs."""
        result = propagate_label_for_operation(
            [TRUSTED_CONTROL, TRUSTED_CONTROL],
            "test",
        )
        assert result == TRUSTED_CONTROL

    def test_all_trusted_mixed_roles(self) -> None:
        """Test all trusted but mixed roles -> trusted:content."""
        result = propagate_label_for_operation(
            [TRUSTED_CONTROL, TRUSTED_CONTENT],
            "test",
        )
        assert result == TRUSTED_CONTENT

    def test_all_untrusted_control(self) -> None:
        """Test all untrusted control inputs."""
        result = propagate_label_for_operation(
            [UNTRUSTED_CONTROL, UNTRUSTED_CONTROL],
            "test",
        )
        assert result == UNTRUSTED_CONTROL

    def test_all_untrusted_mixed_roles(self) -> None:
        """Test all untrusted but mixed roles -> untrusted:content."""
        result = propagate_label_for_operation(
            [UNTRUSTED_CONTROL, UNTRUSTED_CONTENT],
            "test",
        )
        assert result == UNTRUSTED_CONTENT

    def test_mixed_trust_levels(self) -> None:
        """Test mixed trust levels -> mixed."""
        result = propagate_label_for_operation(
            [TRUSTED_CONTROL, UNTRUSTED_CONTENT],
            "test",
        )
        assert result == MIXED

    def test_any_mixed_input(self) -> None:
        """Test any mixed input -> mixed."""
        result = propagate_label_for_operation(
            [TRUSTED_CONTROL, MIXED],
            "test",
        )
        assert result == MIXED

        result = propagate_label_for_operation(
            [MIXED],
            "test",
        )
        assert result == MIXED


# =========================================================================
# LabeledDataStore
# =========================================================================


class TestLabeledDataStore:
    def test_put_and_get(self) -> None:
        """Test storing and retrieving items."""
        store = LabeledDataStore()
        data = LabeledData(data="hello", label=TRUSTED_CONTROL)
        store.put("item1", data)
        assert store.get("item1") == data
        assert store.get("nonexistent") is None

    def test_remove(self) -> None:
        """Test removing items."""
        store = LabeledDataStore()
        store.put("item1", LabeledData(data="x", label=TRUSTED_CONTROL))
        assert store.remove("item1") is True
        assert store.remove("item1") is False
        assert store.get("item1") is None

    def test_list_by_label(self) -> None:
        """Test listing items by label."""
        store = LabeledDataStore()
        store.put("a", LabeledData(data=1, label=TRUSTED_CONTROL))
        store.put("b", LabeledData(data=2, label=TRUSTED_CONTENT))
        store.put("c", LabeledData(data=3, label=UNTRUSTED_CONTENT))
        store.put("d", LabeledData(data=4, label=MIXED))

        trusted = store.list_by_label("trusted:control")
        assert len(trusted) == 1
        assert trusted[0][0] == "a"

        untrusted = store.list_untrusted()
        assert len(untrusted) == 1
        assert untrusted[0][0] == "c"

        mixed = store.list_mixed()
        assert len(mixed) == 1
        assert mixed[0][0] == "d"

    def test_clear(self) -> None:
        """Test clearing the store."""
        store = LabeledDataStore()
        store.put("a", LabeledData(data=1, label=TRUSTED_CONTROL))
        store.put("b", LabeledData(data=2, label=UNTRUSTED_CONTENT))
        assert store.count == 2
        store.clear()
        assert store.count == 0

    def test_serialization(self) -> None:
        """Test serialization round-trip."""
        store = LabeledDataStore()
        store.put("a", LabeledData(data=1, label=TRUSTED_CONTROL))
        store.put("b", LabeledData(data="test", label=UNTRUSTED_CONTENT, metadata={"src": "user"}))

        d = store.to_dict()
        restored = LabeledDataStore.from_dict(d)
        assert restored.count == 2
        assert restored.get("a").data == 1
        assert restored.get("a").label == TRUSTED_CONTROL
        assert restored.get("b").data == "test"
        assert restored.get("b").label == UNTRUSTED_CONTENT
        assert restored.get("b").metadata == {"src": "user"}


# =========================================================================
# Utility functions
# =========================================================================


class TestUtilityFunctions:
    def test_label_from_string(self) -> None:
        """Test label_from_string with various inputs."""
        assert label_from_string("trusted:control") == TRUSTED_CONTROL
        assert label_from_string("trusted:content") == TRUSTED_CONTENT
        assert label_from_string("untrusted:control") == UNTRUSTED_CONTROL
        assert label_from_string("untrusted:content") == UNTRUSTED_CONTENT
        assert label_from_string("mixed") == MIXED

        # Simple labels map to composite
        assert label_from_string("trusted") == TRUSTED_CONTROL
        assert label_from_string("untrusted") == UNTRUSTED_CONTENT
        assert label_from_string("control") == TRUSTED_CONTROL
        assert label_from_string("content") == UNTRUSTED_CONTENT

        # Case insensitivity
        assert label_from_string("Trusted:Control") == TRUSTED_CONTROL
        assert label_from_string("MIXED") == MIXED

    def test_label_from_string_invalid(self) -> None:
        """Test label_from_string with invalid input."""
        with pytest.raises(InvalidLabelError):
            label_from_string("invalid")
        with pytest.raises(InvalidLabelError):
            label_from_string("")

    def test_is_trusted_untrusted(self) -> None:
        """Test is_trusted and is_untrusted helpers."""
        assert is_trusted(TRUSTED_CONTROL) is True
        assert is_trusted(TRUSTED_CONTENT) is True
        assert is_trusted(UNTRUSTED_CONTROL) is False
        assert is_trusted(UNTRUSTED_CONTENT) is False
        assert is_trusted(MIXED) is False

        assert is_untrusted(UNTRUSTED_CONTROL) is True
        assert is_untrusted(UNTRUSTED_CONTENT) is True
        assert is_untrusted(TRUSTED_CONTROL) is False
        assert is_untrusted(MIXED) is False

        # String inputs
        assert is_trusted("trusted:control") is True
        assert is_untrusted("untrusted:content") is True

    def test_is_control_content(self) -> None:
        """Test is_control and is_content helpers."""
        assert is_control(TRUSTED_CONTROL) is True
        assert is_control(UNTRUSTED_CONTROL) is True
        assert is_control(TRUSTED_CONTENT) is False
        assert is_control(UNTRUSTED_CONTENT) is False
        assert is_control(MIXED) is False

        assert is_content(TRUSTED_CONTENT) is True
        assert is_content(UNTRUSTED_CONTENT) is True
        assert is_content(TRUSTED_CONTROL) is False
        assert is_content(MIXED) is False

        # String inputs
        assert is_control("trusted:control") is True
        assert is_content("untrusted:content") is True


# =========================================================================
# Serialization
# =========================================================================


class TestSerialization:
    def test_labeled_data_json_roundtrip(self) -> None:
        """Test JSON serialization round-trip for LabeledData."""
        original = LabeledData(
            data={"nested": [1, 2, 3]},
            label=UNTRUSTED_CONTENT,
            metadata={"source": "external"},
        )
        json_str = labeled_data_to_json(original)
        restored = labeled_data_from_json(json_str)
        assert restored.data == original.data
        assert restored.label == original.label
        assert restored.metadata == original.metadata

    def test_labeled_data_json_with_simple_data(self) -> None:
        """Test JSON serialization with simple data types."""
        original = LabeledData(data="simple string", label=TRUSTED_CONTROL)
        json_str = labeled_data_to_json(original)
        restored = labeled_data_from_json(json_str)
        assert restored.data == "simple string"
        assert restored.label == TRUSTED_CONTROL


# =========================================================================
# Edge cases and failure modes
# =========================================================================


class TestEdgeCases:
    def test_combine_three_labels(self) -> None:
        """Test combining three labels step by step."""
        a = LabeledData(data=1, label=TRUSTED_CONTROL)
        b = LabeledData(data=2, label=TRUSTED_CONTENT)
        c = LabeledData(data=3, label=UNTRUSTED_CONTENT)

        # (a + b) + c
        ab = a.combine(b)
        assert ab.label == TRUSTED_CONTENT  # trusted:control + trusted:content -> trusted:content

        abc = ab.combine(c)
        assert abc.label == MIXED  # trusted:content + untrusted:content -> mixed

    def test_transition_chain(self) -> None:
        """Test a chain of transitions."""
        data = LabeledData(data="x", label=TRUSTED_CONTROL)

        # Safe transition
        data = data.transition(TRUSTED_CONTENT)
        assert data.label == TRUSTED_CONTENT

        # Unsafe transition with policy
        data = data.transition(UNTRUSTED_CONTENT, policy_approved=True)
        assert data.label == UNTRUSTED_CONTENT

        # Safe transition within untrusted
        data = data.transition(UNTRUSTED_CONTROL)
        assert data.label == UNTRUSTED_CONTROL

    def test_store_with_mixed_labels(self) -> None:
        """Test store operations with mixed labels."""
        store = LabeledDataStore()
        store.put("trusted", LabeledData(data="safe", label=TRUSTED_CONTROL))
        store.put("untrusted", LabeledData(data="unsafe", label=UNTRUSTED_CONTENT))
        store.put("mixed", LabeledData(data="both", label=MIXED))

        assert len(store.list_trusted()) == 1
        assert len(store.list_untrusted()) == 1
        assert len(store.list_mixed()) == 1
        assert len(store.list_control()) == 1  # only trusted:control
        assert len(store.list_content()) == 2  # untrusted:content + mixed is not content

    def test_propagate_with_mixed_inputs(self) -> None:
        """Test propagation with various input combinations."""
        # Single input
        assert propagate_label_for_operation([TRUSTED_CONTROL], "op") == TRUSTED_CONTROL
        assert propagate_label_for_operation([UNTRUSTED_CONTENT], "op") == UNTRUSTED_CONTENT

        # Many inputs
        assert propagate_label_for_operation(
            [TRUSTED_CONTROL, TRUSTED_CONTROL, TRUSTED_CONTROL], "op"
        ) == TRUSTED_CONTROL

        # One untrusted among many trusted
        assert propagate_label_for_operation(
            [TRUSTED_CONTROL, TRUSTED_CONTROL, UNTRUSTED_CONTROL], "op"
        ) == MIXED

    def test_labeled_data_immutability(self) -> None:
        """Test that LabeledData is effectively immutable (frozen dataclass)."""
        data = LabeledData(data="test", label=TRUSTED_CONTROL)
        with pytest.raises(AttributeError):
            data.data = "changed"  # type: ignore
        with pytest.raises(AttributeError):
            data.label = UNTRUSTED_CONTENT  # type: ignore

    def test_store_clear_and_reuse(self) -> None:
        """Test clearing and reusing the store."""
        store = LabeledDataStore()
        store.put("a", LabeledData(data=1, label=TRUSTED_CONTROL))
        store.clear()
        assert store.count == 0
        store.put("b", LabeledData(data=2, label=UNTRUSTED_CONTENT))
        assert store.count == 1
        assert store.get("b").data == 2
