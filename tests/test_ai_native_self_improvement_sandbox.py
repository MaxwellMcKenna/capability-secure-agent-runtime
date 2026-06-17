"""
Tests for the SelfImprovementSandbox module.

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.self_improvement_sandbox import (
    SandboxItem,
    SandboxItemState,
    SandboxError,
    InvalidTransitionError,
    ItemNotFoundError,
    PolicyDeniedError,
    SelfImprovementSandbox,
)


class TestSandboxItem:
    """Tests for the SandboxItem dataclass and its state transitions."""

    def test_initial_state(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
        )
        assert item.state == SandboxItemState.PROPOSED
        assert item.score == 0.0
        assert item.evaluator_notes == ""

    def test_valid_transition_proposed_to_evaluating(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
        )
        item.transition_to(SandboxItemState.EVALUATING)
        assert item.state == SandboxItemState.EVALUATING

    def test_valid_transition_proposed_to_rejected(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
        )
        item.transition_to(SandboxItemState.REJECTED)
        assert item.state == SandboxItemState.REJECTED

    def test_valid_transition_evaluating_to_accepted(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
            state=SandboxItemState.EVALUATING,
        )
        item.transition_to(SandboxItemState.ACCEPTED)
        assert item.state == SandboxItemState.ACCEPTED

    def test_valid_transition_evaluating_to_rejected(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
            state=SandboxItemState.EVALUATING,
        )
        item.transition_to(SandboxItemState.REJECTED)
        assert item.state == SandboxItemState.REJECTED

    def test_valid_transition_evaluating_to_failed(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
            state=SandboxItemState.EVALUATING,
        )
        item.transition_to(SandboxItemState.FAILED)
        assert item.state == SandboxItemState.FAILED

    def test_invalid_transition_proposed_to_accepted(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
        )
        with pytest.raises(InvalidTransitionError) as exc_info:
            item.transition_to(SandboxItemState.ACCEPTED)
        assert "test-1" in str(exc_info.value)
        assert "proposed" in str(exc_info.value)
        assert "accepted" in str(exc_info.value)

    def test_invalid_transition_accepted_to_rejected(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
            state=SandboxItemState.ACCEPTED,
        )
        with pytest.raises(InvalidTransitionError):
            item.transition_to(SandboxItemState.REJECTED)

    def test_invalid_transition_rejected_to_evaluating(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
            state=SandboxItemState.REJECTED,
        )
        with pytest.raises(InvalidTransitionError):
            item.transition_to(SandboxItemState.EVALUATING)

    def test_invalid_transition_failed_to_accepted(self) -> None:
        item = SandboxItem(
            item_id="test-1",
            item_type="instrument_variant",
            description="A test variant",
            state=SandboxItemState.FAILED,
        )
        with pytest.raises(InvalidTransitionError):
            item.transition_to(SandboxItemState.ACCEPTED)


class TestSelfImprovementSandbox:
    """Tests for the SelfImprovementSandbox class."""

    def test_propose_item(self) -> None:
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(
            item_type="instrument_variant",
            description="A new instrument variant",
            payload={"code": "print('hello')"},
        )
        assert item.item_id is not None
        assert item.item_type == "instrument_variant"
        assert item.description == "A new instrument variant"
        assert item.payload == {"code": "print('hello')"}
        assert item.state == SandboxItemState.PROPOSED

    def test_propose_with_metadata(self) -> None:
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(
            item_type="policy_change",
            description="Relax timeout policy",
            metadata={"author": "test-agent"},
        )
        assert item.metadata == {"author": "test-agent"}

    def test_get_item(self) -> None:
        sandbox = SelfImprovementSandbox()
        proposed = sandbox.propose(item_type="memory_update", description="Add insight")
        retrieved = sandbox.get(proposed.item_id)
        assert retrieved.item_id == proposed.item_id
        assert retrieved.description == "Add insight"

    def test_get_nonexistent_item_raises(self) -> None:
        sandbox = SelfImprovementSandbox()
        with pytest.raises(ItemNotFoundError) as exc_info:
            sandbox.get("nonexistent-id")
        assert "nonexistent-id" in str(exc_info.value)

    def test_remove_item(self) -> None:
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(item_type="instrument_variant", description="Remove me")
        sandbox.remove(item.item_id)
        with pytest.raises(ItemNotFoundError):
            sandbox.get(item.item_id)

    def test_remove_nonexistent_item_raises(self) -> None:
        sandbox = SelfImprovementSandbox()
        with pytest.raises(ItemNotFoundError):
            sandbox.remove("nonexistent-id")

    def test_list_items_no_filter(self) -> None:
        sandbox = SelfImprovementSandbox()
        sandbox.propose(item_type="instrument_variant", description="Variant A")
        sandbox.propose(item_type="policy_change", description="Policy B")
        items = sandbox.list_items()
        assert len(items) == 2

    def test_list_items_filter_by_type(self) -> None:
        sandbox = SelfImprovementSandbox()
        sandbox.propose(item_type="instrument_variant", description="Variant A")
        sandbox.propose(item_type="policy_change", description="Policy B")
        items = sandbox.list_items(item_type="instrument_variant")
        assert len(items) == 1
        assert items[0].description == "Variant A"

    def test_list_items_filter_by_state(self) -> None:
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(item_type="instrument_variant", description="Variant A")
        sandbox.start_evaluation(item.item_id)
        sandbox.propose(item_type="policy_change", description="Policy B")
        items = sandbox.list_items(state=SandboxItemState.EVALUATING)
        assert len(items) == 1
        assert items[0].description == "Variant A"

    def test_full_lifecycle(self) -> None:
        """Test the full propose -> evaluate -> accept lifecycle."""
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(
            item_type="instrument_variant",
            description="Optimized variant",
            payload={"optimization": "speed"},
        )
        assert item.state == SandboxItemState.PROPOSED

        sandbox.start_evaluation(item.item_id)
        item = sandbox.get(item.item_id)
        assert item.state == SandboxItemState.EVALUATING

        sandbox.accept(item.item_id, score=0.95, notes="Passes all tests")
        item = sandbox.get(item.item_id)
        assert item.state == SandboxItemState.ACCEPTED
        assert item.score == 0.95
        assert item.evaluator_notes == "Passes all tests"

    def test_reject_flow(self) -> None:
        """Test the propose -> reject flow."""
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(item_type="policy_change", description="Risky change")
        sandbox.reject(item.item_id, notes="Too risky")
        item = sandbox.get(item.item_id)
        assert item.state == SandboxItemState.REJECTED
        assert item.evaluator_notes == "Too risky"

    def test_fail_flow(self) -> None:
        """Test the propose -> evaluate -> fail flow."""
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(item_type="instrument_variant", description="Buggy variant")
        sandbox.start_evaluation(item.item_id)
        sandbox.fail(item.item_id, notes="Crashed during evaluation")
        item = sandbox.get(item.item_id)
        assert item.state == SandboxItemState.FAILED
        assert item.evaluator_notes == "Crashed during evaluation"

    def test_policy_check_denies(self) -> None:
        """Test that a policy check can deny a proposal."""
        def no_instrument_variants(item: SandboxItem) -> bool:
            return item.item_type != "instrument_variant"

        sandbox = SelfImprovementSandbox(policy_checks=[no_instrument_variants])
        with pytest.raises(PolicyDeniedError) as exc_info:
            sandbox.propose(item_type="instrument_variant", description="Blocked variant")
        assert "Policy check failed" in str(exc_info.value)

    def test_policy_check_allows(self) -> None:
        """Test that a policy check allows valid proposals."""
        def only_memory_updates(item: SandboxItem) -> bool:
            return item.item_type == "memory_update"

        sandbox = SelfImprovementSandbox(policy_checks=[only_memory_updates])
        item = sandbox.propose(item_type="memory_update", description="Allowed update")
        assert item.state == SandboxItemState.PROPOSED

    def test_add_policy_check_after_creation(self) -> None:
        """Test adding a policy check after sandbox creation."""
        sandbox = SelfImprovementSandbox()
        # First proposal succeeds
        sandbox.propose(item_type="instrument_variant", description="First variant")

        # Add a restrictive policy
        def no_variants(item: SandboxItem) -> bool:
            return item.item_type != "instrument_variant"

        sandbox.add_policy_check(no_variants)

        # Second proposal should be denied
        with pytest.raises(PolicyDeniedError):
            sandbox.propose(item_type="instrument_variant", description="Blocked variant")

    def test_clear_policy_checks(self) -> None:
        """Test clearing all policy checks."""
        def always_deny(item: SandboxItem) -> bool:
            return False

        sandbox = SelfImprovementSandbox(policy_checks=[always_deny])
        sandbox.clear_policy_checks()
        # Should succeed now
        item = sandbox.propose(item_type="instrument_variant", description="Now allowed")
        assert item.state == SandboxItemState.PROPOSED

    def test_accepted_items(self) -> None:
        sandbox = SelfImprovementSandbox()
        i1 = sandbox.propose(item_type="a", description="Item 1")
        i2 = sandbox.propose(item_type="b", description="Item 2")
        sandbox.start_evaluation(i1.item_id)
        sandbox.accept(i1.item_id)
        sandbox.start_evaluation(i2.item_id)
        sandbox.reject(i2.item_id)
        accepted = sandbox.accepted_items()
        assert len(accepted) == 1
        assert accepted[0].item_id == i1.item_id

    def test_rejected_items(self) -> None:
        sandbox = SelfImprovementSandbox()
        i1 = sandbox.propose(item_type="a", description="Item 1")
        i2 = sandbox.propose(item_type="b", description="Item 2")
        sandbox.reject(i1.item_id)
        sandbox.reject(i2.item_id)
        rejected = sandbox.rejected_items()
        assert len(rejected) == 2

    def test_failed_items(self) -> None:
        sandbox = SelfImprovementSandbox()
        i1 = sandbox.propose(item_type="a", description="Item 1")
        sandbox.start_evaluation(i1.item_id)
        sandbox.fail(i1.item_id)
        failed = sandbox.failed_items()
        assert len(failed) == 1

    def test_pending_items(self) -> None:
        sandbox = SelfImprovementSandbox()
        i1 = sandbox.propose(item_type="a", description="Item 1")
        i2 = sandbox.propose(item_type="b", description="Item 2")
        sandbox.start_evaluation(i1.item_id)
        pending = sandbox.pending_items()
        assert len(pending) == 2  # both proposed and evaluating are pending

    def test_count_by_state(self) -> None:
        sandbox = SelfImprovementSandbox()
        i1 = sandbox.propose(item_type="a", description="Item 1")
        i2 = sandbox.propose(item_type="b", description="Item 2")
        sandbox.start_evaluation(i1.item_id)
        sandbox.accept(i1.item_id)
        sandbox.reject(i2.item_id)
        counts = sandbox.count_by_state()
        assert counts.get("accepted") == 1
        assert counts.get("rejected") == 1
        assert counts.get("proposed") == 0
        assert counts.get("evaluating") == 0

    def test_serialization_roundtrip(self) -> None:
        """Test that to_dict and from_dict preserve all data."""
        sandbox = SelfImprovementSandbox()
        i1 = sandbox.propose(
            item_type="instrument_variant",
            description="Variant X",
            payload={"param": 42},
            metadata={"author": "agent-1"},
        )
        i2 = sandbox.propose(item_type="policy_change", description="Policy Y")
        sandbox.start_evaluation(i1.item_id)
        sandbox.accept(i1.item_id, score=0.9, notes="Good")
        sandbox.reject(i2.item_id, notes="Not needed")

        data = sandbox.to_dict()
        restored = SelfImprovementSandbox.from_dict(data)

        # Check items are restored
        restored_i1 = restored.get(i1.item_id)
        assert restored_i1.item_type == "instrument_variant"
        assert restored_i1.description == "Variant X"
        assert restored_i1.payload == {"param": 42}
        assert restored_i1.state == SandboxItemState.ACCEPTED
        assert restored_i1.score == 0.9
        assert restored_i1.evaluator_notes == "Good"
        assert restored_i1.metadata == {"author": "agent-1"}

        restored_i2 = restored.get(i2.item_id)
        assert restored_i2.state == SandboxItemState.REJECTED
        assert restored_i2.evaluator_notes == "Not needed"

        # Check counts match
        assert restored.count_by_state() == sandbox.count_by_state()

    def test_serialization_json_compatible(self) -> None:
        """Test that to_dict produces JSON-serializable output."""
        sandbox = SelfImprovementSandbox()
        sandbox.propose(item_type="instrument_variant", description="Variant A")
        data = sandbox.to_dict()
        # Should not raise
        json_str = json.dumps(data, sort_keys=True)
        parsed = json.loads(json_str)
        assert "items" in parsed

    def test_from_dict_empty(self) -> None:
        """Test that from_dict with empty data produces an empty sandbox."""
        sandbox = SelfImprovementSandbox.from_dict({"items": {}})
        assert sandbox.list_items() == []
        assert sandbox.count_by_state() == {}

    def test_edge_case_empty_description(self) -> None:
        """Test that an empty description is allowed."""
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(item_type="instrument_variant", description="")
        assert item.description == ""

    def test_edge_case_large_payload(self) -> None:
        """Test that a large payload is accepted."""
        sandbox = SelfImprovementSandbox()
        large_payload = {"data": "x" * 10000}
        item = sandbox.propose(
            item_type="memory_update",
            description="Large payload",
            payload=large_payload,
        )
        assert item.payload == large_payload

    def test_edge_case_multiple_policy_checks_all_pass(self) -> None:
        """Test that multiple policy checks must all pass."""
        def check_type(item: SandboxItem) -> bool:
            return item.item_type == "memory_update"

        def check_description(item: SandboxItem) -> bool:
            return len(item.description) > 0

        sandbox = SelfImprovementSandbox(policy_checks=[check_type, check_description])
        item = sandbox.propose(item_type="memory_update", description="Valid")
        assert item.state == SandboxItemState.PROPOSED

    def test_edge_case_multiple_policy_checks_one_fails(self) -> None:
        """Test that if any policy check fails, the proposal is denied."""
        def check_type(item: SandboxItem) -> bool:
            return item.item_type == "memory_update"

        def always_deny(item: SandboxItem) -> bool:
            return False

        sandbox = SelfImprovementSandbox(policy_checks=[check_type, always_deny])
        with pytest.raises(PolicyDeniedError):
            sandbox.propose(item_type="memory_update", description="Will be denied")

    def test_edge_case_accept_without_evaluation(self) -> None:
        """Test that accepting a PROPOSED item is invalid."""
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(item_type="instrument_variant", description="Direct accept")
        with pytest.raises(InvalidTransitionError):
            sandbox.accept(item.item_id)

    def test_edge_case_fail_without_evaluation(self) -> None:
        """Test that failing a PROPOSED item is invalid."""
        sandbox = SelfImprovementSandbox()
        item = sandbox.propose(item_type="instrument_variant", description="Direct fail")
        with pytest.raises(InvalidTransitionError):
            sandbox.fail(item.item_id)
