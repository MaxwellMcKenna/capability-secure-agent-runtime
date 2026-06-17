"""
Tests for rollback and compensation module.

Covers:
- RollbackPlan creation and validation
- CompensatingAction creation and validation
- RollbackCoordinator plan lifecycle
- Execution of compensating actions (success, failure, partial)
- Edge cases: unknown trigger, unknown compensation type, missing plan
"""

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.rollback_compensation import (
    CompensatingAction,
    RollbackPlan,
    RollbackRecord,
    RollbackCoordinator,
    RollbackError,
    UnknownTriggerError,
    UnknownCompensationTypeError,
    CompensationExecutionError,
    VALID_ROLLBACK_TRIGGERS,
    VALID_COMPENSATION_TYPES,
    VALID_ROLLBACK_STATES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def coordinator() -> RollbackCoordinator:
    """Create an in-memory RollbackCoordinator for testing."""
    return RollbackCoordinator()


@pytest.fixture
def file_coordinator() -> RollbackCoordinator:
    """Create a file-backed RollbackCoordinator for testing."""
    tmp = tempfile.mkdtemp()
    db_path = Path(tmp) / "test_rollback.db"
    return RollbackCoordinator(db_path=str(db_path))


# ---------------------------------------------------------------------------
# Test: CompensatingAction creation
# ---------------------------------------------------------------------------


class TestCompensatingAction:
    def test_create_valid_action(self) -> None:
        action = CompensatingAction(
            compensation_type="revert_file",
            target_ref="ai://capsule/test-123",
            params={"backup_path": "/tmp/backup"},
            description="Revert test file",
        )
        assert action.action_id
        assert action.compensation_type == "revert_file"
        assert action.target_ref == "ai://capsule/test-123"
        assert action.params == {"backup_path": "/tmp/backup"}
        assert action.status == "pending"
        assert action.created_at

    def test_create_action_with_invalid_type(self) -> None:
        with pytest.raises(UnknownCompensationTypeError):
            CompensatingAction(compensation_type="invalid_type")

    def test_create_action_with_all_valid_types(self) -> None:
        for comp_type in VALID_COMPENSATION_TYPES:
            action = CompensatingAction(compensation_type=comp_type)
            assert action.compensation_type == comp_type

    def test_action_defaults(self) -> None:
        action = CompensatingAction(compensation_type="log_event")
        assert action.action_id
        assert action.plan_id == ""
        assert action.target_ref == ""
        assert action.params == {}
        assert action.description == ""
        assert action.status == "pending"
        assert action.result == {}
        assert action.created_at
        assert action.completed_at == ""


# ---------------------------------------------------------------------------
# Test: RollbackPlan creation
# ---------------------------------------------------------------------------


class TestRollbackPlan:
    def test_create_valid_plan(self) -> None:
        plan = RollbackPlan(
            proposal_id="proposal-123",
            trigger="commit_failure",
            reason="Test rollback",
        )
        assert plan.plan_id
        assert plan.proposal_id == "proposal-123"
        assert plan.trigger == "commit_failure"
        assert plan.reason == "Test rollback"
        assert plan.status == "pending"
        assert plan.actions == []
        assert plan.created_at
        assert plan.updated_at

    def test_create_plan_with_invalid_trigger(self) -> None:
        with pytest.raises(UnknownTriggerError):
            RollbackPlan(proposal_id="p1", trigger="invalid_trigger")

    def test_create_plan_with_all_valid_triggers(self) -> None:
        for trigger in VALID_ROLLBACK_TRIGGERS:
            plan = RollbackPlan(proposal_id="p1", trigger=trigger)
            assert plan.trigger == trigger

    def test_create_plan_with_actions(self) -> None:
        action = CompensatingAction(compensation_type="log_event")
        plan = RollbackPlan(
            proposal_id="p1",
            trigger="manual",
            actions=[action],
        )
        assert len(plan.actions) == 1
        assert plan.actions[0].action_id == action.action_id

    def test_plan_defaults(self) -> None:
        plan = RollbackPlan(proposal_id="p1", trigger="manual")
        assert plan.commit_record_id == ""
        assert plan.reason == ""
        assert plan.metadata == {}
        assert plan.status == "pending"


# ---------------------------------------------------------------------------
# Test: RollbackCoordinator plan lifecycle
# ---------------------------------------------------------------------------


class TestRollbackCoordinator:
    def test_create_plan(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(
            proposal_id="proposal-1",
            trigger="commit_failure",
            reason="Commit failed",
        )
        assert plan.plan_id
        assert plan.proposal_id == "proposal-1"
        assert plan.trigger == "commit_failure"
        assert plan.status == "pending"

        # Verify persistence
        retrieved = coordinator.get_plan(plan.plan_id)
        assert retrieved is not None
        assert retrieved.plan_id == plan.plan_id
        assert retrieved.proposal_id == "proposal-1"

    def test_create_plan_with_invalid_trigger(self, coordinator: RollbackCoordinator) -> None:
        with pytest.raises(UnknownTriggerError):
            coordinator.create_plan(proposal_id="p1", trigger="bad_trigger")

    def test_get_plan_not_found(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.get_plan("nonexistent")
        assert plan is None

    def test_list_plans(self, coordinator: RollbackCoordinator) -> None:
        coordinator.create_plan(proposal_id="p1", trigger="manual", reason="First")
        coordinator.create_plan(proposal_id="p2", trigger="commit_failure", reason="Second")
        plans = coordinator.list_plans()
        assert len(plans) == 2

    def test_list_plans_filtered_by_proposal(self, coordinator: RollbackCoordinator) -> None:
        coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.create_plan(proposal_id="p2", trigger="commit_failure")
        plans = coordinator.list_plans(proposal_id="p1")
        assert len(plans) == 1
        assert plans[0].proposal_id == "p1"

    def test_list_plans_filtered_by_status(self, coordinator: RollbackCoordinator) -> None:
        coordinator.create_plan(proposal_id="p1", trigger="manual")
        plans = coordinator.list_plans(status="pending")
        assert len(plans) == 1
        plans = coordinator.list_plans(status="completed")
        assert len(plans) == 0

    def test_add_action_to_plan(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        action = coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="revert_file",
            target_ref="ai://capsule/test-123",
            params={"backup_path": "/tmp/backup"},
            description="Revert test file",
        )
        assert action.action_id
        assert action.compensation_type == "revert_file"
        assert action.target_ref == "ai://capsule/test-123"

        # Verify action is persisted
        retrieved_plan = coordinator.get_plan(plan.plan_id)
        assert retrieved_plan is not None
        assert len(retrieved_plan.actions) == 1
        assert retrieved_plan.actions[0].action_id == action.action_id

    def test_add_action_to_nonexistent_plan(self, coordinator: RollbackCoordinator) -> None:
        with pytest.raises(RollbackError, match="not found"):
            coordinator.add_action(plan_id="nonexistent", compensation_type="log_event")

    def test_add_action_with_invalid_type(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        with pytest.raises(UnknownCompensationTypeError):
            coordinator.add_action(plan_id=plan.plan_id, compensation_type="bad_type")

    def test_create_plan_for_commit_failure(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan_for_commit_failure(
            proposal_id="p1",
            commit_record_id="rec-1",
            reason="Execution error",
        )
        assert plan.trigger == "commit_failure"
        assert plan.commit_record_id == "rec-1"
        assert plan.reason == "Execution error"

    def test_create_plan_for_policy_denial(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan_for_policy_denial(
            proposal_id="p1",
            reason="Policy violation",
        )
        assert plan.trigger == "policy_denial"
        assert plan.reason == "Policy violation"


# ---------------------------------------------------------------------------
# Test: Execution of compensating actions
# ---------------------------------------------------------------------------


class TestExecution:
    def test_execute_plan_success(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual", reason="Test")
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="log_event",
            params={"event_data": {"msg": "rollback"}},
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "completed"
        assert len(record.action_results) == 1
        assert record.action_results[0]["success"] is True

        # Verify plan status updated
        updated_plan = coordinator.get_plan(plan.plan_id)
        assert updated_plan is not None
        assert updated_plan.status == "completed"

    def test_execute_plan_with_multiple_actions(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(plan_id=plan.plan_id, compensation_type="log_event")
        coordinator.add_action(plan_id=plan.plan_id, compensation_type="log_event")
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "completed"
        assert len(record.action_results) == 2
        assert all(r["success"] for r in record.action_results)

    def test_execute_plan_with_failing_action(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        # revert_file without backup_path will fail
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="revert_file",
            target_ref="ai://capsule/test",
            params={},  # missing backup_path
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "failed"
        assert len(record.action_results) == 1
        assert record.action_results[0]["success"] is False

    def test_execute_plan_partial_success(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(plan_id=plan.plan_id, compensation_type="log_event")
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="revert_file",
            target_ref="ai://capsule/test",
            params={},  # will fail
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "partially_completed"
        assert record.action_results[0]["success"] is True
        assert record.action_results[1]["success"] is False

    def test_execute_nonexistent_plan(self, coordinator: RollbackCoordinator) -> None:
        with pytest.raises(RollbackError, match="not found"):
            coordinator.execute_plan("nonexistent")

    def test_execute_already_executed_plan(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(plan_id=plan.plan_id, compensation_type="log_event")
        coordinator.execute_plan(plan.plan_id)
        with pytest.raises(RollbackError, match="status"):
            coordinator.execute_plan(plan.plan_id)

    def test_execute_revert_file(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="revert_file",
            target_ref="ai://capsule/test",
            params={"backup_path": "/tmp/backup"},
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "completed"
        assert record.action_results[0]["details"]["restored_from"] == "/tmp/backup"

    def test_execute_restore_capsule(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="restore_capsule",
            target_ref="ai://capsule/test",
            params={"previous_state": {"data": "old"}},
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "completed"
        assert record.action_results[0]["details"]["restored"] is True

    def test_execute_release_escrow(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="release_escrow",
            params={"hold_id": "hold-123"},
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "completed"
        assert record.action_results[0]["details"]["released"] is True

    def test_execute_revoke_capability(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="revoke_capability",
            params={"capability_id": "cap-123"},
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "completed"
        assert record.action_results[0]["details"]["revoked"] is True

    def test_execute_notify_peer(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="notify_peer",
            params={"peer_ref": "ai://agent/peer-1", "message": "Rollback occurred"},
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "completed"
        assert record.action_results[0]["details"]["notified"] is True

    def test_execute_custom_with_registry(self) -> None:
        def my_custom_action(action: CompensatingAction) -> dict[str, Any]:
            return {"custom_result": "done"}

        coord = RollbackCoordinator(callable_registry={"my_custom": my_custom_action})
        plan = coord.create_plan(proposal_id="p1", trigger="manual")
        coord.add_action(
            plan_id=plan.plan_id,
            compensation_type="custom",
            params={"callable_name": "my_custom"},
        )
        record = coord.execute_plan(plan.plan_id)
        assert record.overall_status == "completed"
        assert record.action_results[0]["details"]["result"]["custom_result"] == "done"

    def test_execute_custom_missing_callable(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="custom",
            params={"callable_name": "nonexistent"},
        )
        record = coordinator.execute_plan(plan.plan_id)
        assert record.overall_status == "failed"
        assert record.action_results[0]["success"] is False


# ---------------------------------------------------------------------------
# Test: RollbackRecord
# ---------------------------------------------------------------------------


class TestRollbackRecord:
    def test_create_record(self) -> None:
        record = RollbackRecord(
            plan_id="plan-1",
            proposal_id="proposal-1",
            trigger="commit_failure",
            reason="Test",
            overall_status="completed",
            action_results=[{"action_id": "a1", "success": True}],
        )
        assert record.record_id
        assert record.plan_id == "plan-1"
        assert record.overall_status == "completed"
        assert record.executed_at

    def test_record_defaults(self) -> None:
        record = RollbackRecord(
            plan_id="p1",
            proposal_id="p1",
            trigger="manual",
            overall_status="completed",
        )
        assert record.commit_record_id == ""
        assert record.reason == ""
        assert record.action_results == []
        assert record.metadata == {}


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_file_backed_coordinator(self, file_coordinator: RollbackCoordinator) -> None:
        plan = file_coordinator.create_plan(proposal_id="p1", trigger="manual")
        assert plan.plan_id
        retrieved = file_coordinator.get_plan(plan.plan_id)
        assert retrieved is not None

    def test_get_records_empty(self, coordinator: RollbackCoordinator) -> None:
        records = coordinator.get_records()
        assert records == []

    def test_get_records_after_execution(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(plan_id=plan.plan_id, compensation_type="log_event")
        record = coordinator.execute_plan(plan.plan_id)
        records = coordinator.get_records()
        assert len(records) == 1
        assert records[0].record_id == record.record_id

    def test_get_records_filtered_by_plan(self, coordinator: RollbackCoordinator) -> None:
        plan1 = coordinator.create_plan(proposal_id="p1", trigger="manual")
        plan2 = coordinator.create_plan(proposal_id="p2", trigger="manual")
        coordinator.add_action(plan_id=plan1.plan_id, compensation_type="log_event")
        coordinator.add_action(plan_id=plan2.plan_id, compensation_type="log_event")
        coordinator.execute_plan(plan1.plan_id)
        coordinator.execute_plan(plan2.plan_id)
        records = coordinator.get_records(plan_id=plan1.plan_id)
        assert len(records) == 1
        assert records[0].plan_id == plan1.plan_id

    def test_get_records_filtered_by_proposal(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        coordinator.add_action(plan_id=plan.plan_id, compensation_type="log_event")
        coordinator.execute_plan(plan.plan_id)
        records = coordinator.get_records(proposal_id="p1")
        assert len(records) == 1
        records = coordinator.get_records(proposal_id="nonexistent")
        assert len(records) == 0

    def test_close_coordinator(self, coordinator: RollbackCoordinator) -> None:
        coordinator.close()
        # Should not raise
        coordinator.close()

    def test_plan_with_metadata(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(
            proposal_id="p1",
            trigger="manual",
            metadata={"source": "test", "version": 1},
        )
        assert plan.metadata == {"source": "test", "version": 1}
        retrieved = coordinator.get_plan(plan.plan_id)
        assert retrieved is not None
        assert retrieved.metadata == {"source": "test", "version": 1}

    def test_action_with_all_params_types(self, coordinator: RollbackCoordinator) -> None:
        plan = coordinator.create_plan(proposal_id="p1", trigger="manual")
        action = coordinator.add_action(
            plan_id=plan.plan_id,
            compensation_type="log_event",
            params={
                "string": "value",
                "number": 42,
                "list": [1, 2, 3],
                "nested": {"key": "val"},
            },
        )
        assert action.params["string"] == "value"
        assert action.params["number"] == 42
        assert action.params["list"] == [1, 2, 3]
        assert action.params["nested"] == {"key": "val"}
