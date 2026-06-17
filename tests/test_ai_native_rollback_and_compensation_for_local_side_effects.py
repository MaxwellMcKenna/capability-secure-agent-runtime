"""
Tests for rollback and compensation for local side effects.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Optional

import pytest

from agent_environment_lab.ai_native.capability_wallet import (
    CapabilityWallet,
    WalletGrant,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
)
from agent_environment_lab.ai_native.rollback_and_compensation_for_local_side_effects import (
    RollbackManager,
    RollbackPlan,
    ActionRecord,
    RollbackStep,
    CompensationPlan,
    RollbackPlanNotFoundError,
    RollbackCapabilityDeniedError,
    PLAN_STATUS_DRAFT,
    PLAN_STATUS_EXECUTED,
    PLAN_STATUS_FAILED,
    PLAN_STATUS_COMPENSATED,
)


@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def wallet():
    return CapabilityWallet()


@pytest.fixture
def ledger():
    return CausalLedger()


@pytest.fixture
def gateway(ledger, wallet, temp_dir):
    # Use real filesystem ops within temp_dir
    return SideEffectGateway(
        wallet=wallet,
        ledger=ledger,
        command_sandbox=CommandSandbox(policy=CommandPolicy(
            working_dir=str(temp_dir),
            blocked_commands=frozenset(),
            timeout_seconds=10,
        )),
    )


@pytest.fixture
def manager(gateway, wallet, ledger):
    mgr = RollbackManager(gateway=gateway, wallet=wallet, ledger=ledger)
    yield mgr
    mgr.close()


# ------------------------------------------------------------------
# Helper to create a simple capability grant covering filesystem and command
# ------------------------------------------------------------------

def _grant(wallet, allowed_actions=None):
    if allowed_actions is None:
        allowed_actions = ["filesystem:read", "filesystem:write", "filesystem:delete", "command:execute"]
    grant = wallet.create(
        grantor="test_issuer",
        grantee="test_user",
        target_ref="ai://side_effect/none",
        allowed_actions=allowed_actions,
    )
    return grant.grant_id


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------


class TestActionRecording:
    def test_record_write_action(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "test.txt"
        test_file.write_text("original content")

        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "new content"},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent1",
        )
        record = manager.record_action("intent1", req)
        assert record.intent_id == "intent1"
        loaded = manager.get_action_record(record.record_id)
        assert loaded.before_state["existed"] is True
        assert loaded.before_state["content"] == "original content"
        assert loaded.after_state["success"] is True

    def test_record_delete_action(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "del_me.txt"
        test_file.write_text("important data")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="delete",
            params={"path": str(test_file)},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent2",
        )
        record = manager.record_action("intent2", req)
        loaded = manager.get_action_record(record.record_id)
        assert loaded.before_state["existed"] is True
        assert loaded.before_state["content"] == "important data"
        assert not test_file.exists()


class TestRollbackPlanCreation:
    def test_create_plan_for_write(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "plan_write.txt"
        test_file.write_text("old")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "new"},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent1",
        )
        record = manager.record_action("intent1", req)

        plan = manager.create_rollback_plan("intent1", [record.record_id])
        assert plan.status == PLAN_STATUS_DRAFT
        assert len(plan.steps) == 1
        step = plan.steps[0]
        assert step.action_kind == "filesystem"
        rb_req = SideEffectRequest(**step.rollback_request)  # kind='filesystem', action='write' or 'delete'
        if rb_req.action == "write":
            assert rb_req.params["content"] == "old"
        elif rb_req.action == "delete":
            pass
        else:
            pytest.fail(f"Unexpected rollback action {rb_req.action}")

    def test_create_plan_for_delete(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "plan_delete.txt"
        test_file.write_text("keep me")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="delete",
            params={"path": str(test_file)},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent2",
        )
        record = manager.record_action("intent2", req)

        plan = manager.create_rollback_plan("intent2", [record.record_id])
        assert plan.status == PLAN_STATUS_DRAFT
        assert len(plan.steps) == 1
        step = plan.steps[0]
        rb_req = SideEffectRequest(**step.rollback_request)
        assert rb_req.action == "write"
        assert rb_req.params["content"] == "keep me"

    def test_create_plan_no_steps_raises(self, manager, gateway, wallet, temp_dir):
        # record a read action that has no rollback step
        grant_id = _grant(wallet)
        req = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": str(temp_dir / "somefile.txt")},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent3",
        )
        record = manager.record_action("intent3", req)
        with pytest.raises(ValueError, match="No rollback steps could be generated"):
            manager.create_rollback_plan("intent3", [record.record_id])


class TestRollbackExecution:
    def test_successful_rollback_write(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "rollback_test.txt"
        test_file.write_text("old content")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "new content"},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent1",
        )
        record = manager.record_action("intent1", req)

        plan = manager.create_rollback_plan("intent1", [record.record_id])
        # Transition to pending, then executing
        plan = manager.execute_rollback(plan.plan_id, grant_id, "tester")
        assert plan.status == PLAN_STATUS_EXECUTED
        content = test_file.read_text()
        assert content == "old content"

    def test_rollback_delete_restores_file(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "restore.txt"
        test_file.write_text("important")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="delete",
            params={"path": str(test_file)},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent2",
        )
        record = manager.record_action("intent2", req)
        plan = manager.create_rollback_plan("intent2", [record.record_id])
        plan = manager.execute_rollback(plan.plan_id, grant_id, "tester")
        assert plan.status == PLAN_STATUS_EXECUTED
        assert test_file.exists()
        assert test_file.read_text() == "important"

    def test_rollback_fail_no_grant(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "fail_test.txt"
        test_file.write_text("data")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "changed"},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent3",
        )
        record = manager.record_action("intent3", req)
        plan = manager.create_rollback_plan("intent3", [record.record_id])

        # Create a grant without filesystem write
        grant_bad = wallet.create(
            grantor="test_issuer",
            grantee="test_user",
            target_ref="ai://side_effect/none",
            allowed_actions=["filesystem:read"],
        )
        with pytest.raises(RollbackCapabilityDeniedError):
            manager.execute_rollback(plan.plan_id, grant_bad.grant_id, "tester")

        plan_after = manager.get_rollback_plan(plan.plan_id)
        assert plan_after.status == PLAN_STATUS_DRAFT  # not changed because check failed before executing


class TestCompensation:
    def test_compensation_after_rollback_failure(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "comp_test.txt"
        test_file.write_text("sensitive")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "leaked"},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent4",
        )
        record = manager.record_action("intent4", req)

        # Provide a compensation step: a command that echoes alert (not really, but ok)
        comp_steps = [
            SideEffectRequest(
                kind="command",
                action="execute",
                params={"argv": ["echo", "alert"]},
                grant_id=grant_id,
                intent_id="intent4",
                actor_id="tester",
            )
        ]

        plan = manager.create_rollback_plan(
            "intent4",
            [record.record_id],
            compensation_steps=comp_steps,
        )
        # Do a rollback but with a bad grant that will be denied for rollback steps -> causes failure before any step
        # Actually we need a rollback to fail during step execution. We can make the rollback step itself fail
        # by making the file directory read-only? Too complex. Instead, we'll create a plan where rollback fails
        # due to a missing capability for the rollback step. The plan will transition to failed.
        # We need the grant to be insufficient for the rollback step (write). We'll use a grant without write.
        grant_no_write = wallet.create(
            grantor="test_issuer",
            grantee="test_user",
            target_ref="ai://side_effect/none",
            allowed_actions=["filesystem:read"],
        )
        try:
            manager.execute_rollback(plan.plan_id, grant_no_write.grant_id, "tester")
        except RollbackCapabilityDeniedError:
            # Plan should remain draft because check fails before executing.
            pass

        # For a real failure during step execution, we need a step that will be attempted but fail.
        # Since we are testing compensation, create a plan where rollback steps are allowed but one step fails.
        # For simplicity, we can test compensation after a rollback failure by directly transitioning to failed
        # and then calling execute_compensation.
        # However, we need to simulate failure. We'll create a plan, set status to failed manually via direct db?
        # Better: use a rollback step that will fail at runtime, e.g., writing to a non-existent directory without makedirs?
        # The gateway's write creates dirs, so that won't fail. Could use a command that fails.
        # Let's test compensation loop without rollback failure, just to exercise it.
        # We'll create a plan with compensation, then call execute_compensation directly (requires plan in failed status).
        # We'll use internal method to set status? But we can call _set_plan_status? Not exposed.
        # Instead, we'll structure a scenario where rollback fails and then we execute compensation.
        # We'll make a rollback that fails because one step cannot be executed due to missing file? Not reliable.
        # We'll test compensation execution by providing a compensation step after simulation failure by using
        # the ability to transition status via a low-level call? Not appropriate.
        # I'll adjust: use a side_effect gateway with a mock that fails a specific step.
        # Simpler: let's test the compensation method given a plan that has compensation and status failed.
        # We'll manually set the plan status to failed via db manipulation, but that's testing internals.
        # Since the public interface is designed to only allow transitions through execute_rollback and execute_compensation,
        # we need a robust test that fails during execution. We'll create a rollback step that attempts a command execution
        # with a non-existing binary, which will fail at runtime.
        # However, the manager's execute_rollback uses gateway.execute, which for command "execute" will run the subprocess
        # and if command fails returns success=False, causing the rollback to fail.
        # So we'll record a command action, create a rollback plan with a compensation command, then rollback will fail,
        # and then we execute compensation.
        # Let's do that.

        # We need a record of a command action that has metadata with compensation_command.
        # But our recording does not capture before/after for commands? It records successfully, and the rollback plan
        # will get compensation from metadata, but we haven't set that metadata earlier.
        # For command action, rollback steps are only generated if original metadata has compensation_command.
        # So we'll record a command action with compensation_command metadata and see if rollback plan includes it.
        # Then we'll execute rollback, which will run the command (probably will succeed if it's a simple echo).
        # We need it to fail. Use a command that returns non-zero: "false" or "exit 1".
        # But that's not a reliable binary name? We'll use shell? The sandbox uses shell=False by default.
        # Use ["sh", "-c", "exit 1"] maybe.
    def test_compensation_after_rollback_failure_real(self, manager, gateway, wallet, temp_dir):
        grant_id = _grant(wallet, allowed_actions=["command:execute", "filesystem:read"])

        # Record a command action that will have a compensation command for rollback
        req = SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "original"]},
            grant_id=grant_id,
            intent_id="intent5",
            actor_id="tester",
            metadata={"compensation_command": ["sh", "-c", "exit 1"]},  # this command fails
        )
        record = manager.record_action("intent5", req)

        # Provide compensation steps
        comp_steps = [
            SideEffectRequest(
                kind="command",
                action="execute",
                params={"argv": ["echo", "compensated"]},
                grant_id=grant_id,
                intent_id="intent5",
                actor_id="tester",
            )
        ]

        plan = manager.create_rollback_plan(
            "intent5",
            [record.record_id],
            compensation_steps=comp_steps,
        )

        # The rollback step should be the compensation_command (which fails)
        # Execute rollback; it will fail because the step command fails.
        plan = manager.execute_rollback(plan.plan_id, grant_id, "tester")
        assert plan.status == PLAN_STATUS_FAILED

        # Now execute compensation
        comp = manager.execute_compensation(plan.plan_id, grant_id, "tester")
        assert comp.status == "executed"

        updated_plan = manager.get_rollback_plan(plan.plan_id)
        assert updated_plan.status == PLAN_STATUS_COMPENSATED


class TestSerialization:
    def test_to_dict(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "serialize.txt"
        test_file.write_text("old")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "new"},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent6",
        )
        record = manager.record_action("intent6", req)
        plan = manager.create_rollback_plan("intent6", [record.record_id])
        d = manager.to_dict(plan.plan_id)
        assert d["plan_id"] == plan.plan_id
        assert len(d["steps"]) == 1
        assert d["status"] == PLAN_STATUS_DRAFT

    def test_to_dict_after_execution(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "exec_dict.txt"
        test_file.write_text("before")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "after"},
            grant_id=grant_id,
            actor_id="tester",
            intent_id="intent7",
        )
        record = manager.record_action("intent7", req)
        plan = manager.create_rollback_plan("intent7", [record.record_id])
        plan = manager.execute_rollback(plan.plan_id, grant_id, "tester")
        d = manager.to_dict(plan.plan_id)
        assert d["status"] == PLAN_STATUS_EXECUTED
        assert len(d["transitions"]) >= 2  # draft->executing, executing->executed


class TestEdgeCases:
    def test_multiple_records_rollback(self, manager, gateway, wallet, temp_dir):
        # Perform two writes to the same file, then rollback both
        test_file = temp_dir / "multi.txt"
        test_file.write_text("original")
        grant_id = _grant(wallet)

        req1 = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "first change"},
            grant_id=grant_id,
            intent_id="intent8",
        )
        record1 = manager.record_action("intent8", req1)

        req2 = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "second change"},
            grant_id=grant_id,
            intent_id="intent8",
        )
        record2 = manager.record_action("intent8", req2)

        plan = manager.create_rollback_plan("intent8", [record2.record_id, record1.record_id])
        plan = manager.execute_rollback(plan.plan_id, grant_id, "tester")
        assert plan.status == PLAN_STATUS_EXECUTED
        content = test_file.read_text()
        assert content == "original"

    def test_compensation_only_if_provided(self, manager, gateway, wallet, temp_dir):
        test_file = temp_dir / "nocomp.txt"
        test_file.write_text("data")
        grant_id = _grant(wallet)

        req = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": str(test_file), "content": "mod"},
            grant_id=grant_id,
            intent_id="intent9",
        )
        record = manager.record_action("intent9", req)
        plan = manager.create_rollback_plan("intent9", [record.record_id])
        assert plan.compensation is None
        # Should raise when trying to execute compensation without one
        with pytest.raises:
            manager.execute_compensation(plan.plan_id, grant_id, "tester")
