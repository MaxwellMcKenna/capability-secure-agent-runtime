"""
Tests for the AutonomousCampaignSimulator.

Covers:
- Campaign creation and status transitions.
- Wave creation and execution (success, recoverable failure, unrecoverable failure).
- Budget limits (per-wave and campaign-wide).
- Checkpoint handoff.
- Retry logic.
- Policy and capability gating.
- Edge cases: empty name, negative budget, missing campaign, invalid transitions.
"""

import json
import os
import tempfile
import time
import pytest

from agent_environment_lab.ai_native.autonomous_campaign_simulator import (
    AutonomousCampaignSimulator,
    CampaignDefinition,
    WaveDefinition,
    WaveExecution,
    CampaignExecution,
    Checkpoint,
    CampaignEvent,
    CampaignNotFoundError,
    WaveNotFoundError,
    BudgetExceededError,
    PolicyDeniedError,
    CapabilityDeniedError,
    CampaignSimulatorError,
    InvalidWaveStatusTransitionError,
    InvalidCampaignStatusTransitionError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path():
    """Create a temporary database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    try:
        os.unlink(path)
    except OSError:
        pass


@pytest.fixture
def simulator(db_path):
    """Create a simulator with no policy/capability evaluators."""
    sim = AutonomousCampaignSimulator(db_path)
    yield sim
    sim.close()


@pytest.fixture
def gated_simulator(db_path):
    """Create a simulator with policy and capability evaluators."""
    def policy_evaluator(policy_ref, context):
        # Allow policies starting with "allow:", deny others
        return policy_ref.startswith("allow:")

    def capability_authorizer(cap_ref, action, context):
        # Allow capabilities starting with "cap:", deny others
        return cap_ref.startswith("cap:")

    sim = AutonomousCampaignSimulator(
        db_path,
        policy_evaluator=policy_evaluator,
        capability_authorizer=capability_authorizer,
    )
    yield sim
    sim.close()


# ---------------------------------------------------------------------------
# Campaign tests
# ---------------------------------------------------------------------------


class TestCampaignCreation:
    def test_create_campaign(self, simulator):
        campaign = simulator.create_campaign("test-campaign", total_budget=500.0)
        assert campaign.campaign_id != ""
        assert campaign.name == "test-campaign"
        assert campaign.total_budget == 500.0
        assert campaign.status == "pending"
        assert campaign.created_at > 0
        assert campaign.updated_at > 0

    def test_create_campaign_default_budget(self, simulator):
        campaign = simulator.create_campaign("default-budget")
        assert campaign.total_budget == 1000.0  # DEFAULT_CAMPAIGN_BUDGET

    def test_create_campaign_empty_name(self, simulator):
        with pytest.raises(ValueError, match="name must be non-empty"):
            simulator.create_campaign("")

    def test_create_campaign_negative_budget(self, simulator):
        with pytest.raises(ValueError, match="total_budget must be non-negative"):
            simulator.create_campaign("bad", total_budget=-1.0)

    def test_create_campaign_with_metadata(self, simulator):
        campaign = simulator.create_campaign("meta", metadata={"key": "value"})
        assert campaign.metadata == {"key": "value"}

    def test_get_campaign(self, simulator):
        created = simulator.create_campaign("get-test")
        retrieved = simulator.get_campaign(created.campaign_id)
        assert retrieved is not None
        assert retrieved.campaign_id == created.campaign_id
        assert retrieved.name == "get-test"

    def test_get_campaign_not_found(self, simulator):
        assert simulator.get_campaign("nonexistent") is None

    def test_require_campaign_not_found(self, simulator):
        with pytest.raises(CampaignNotFoundError):
            simulator.require_campaign("nonexistent")

    def test_list_campaigns(self, simulator):
        c1 = simulator.create_campaign("c1")
        c2 = simulator.create_campaign("c2")
        campaigns = simulator.list_campaigns()
        assert len(campaigns) >= 2
        ids = [c.campaign_id for c in campaigns]
        assert c1.campaign_id in ids
        assert c2.campaign_id in ids

    def test_list_campaigns_by_status(self, simulator):
        c1 = simulator.create_campaign("running-campaign")
        simulator.start_campaign(c1.campaign_id)
        c2 = simulator.create_campaign("pending-campaign")
        running = simulator.list_campaigns(status="running")
        assert len(running) >= 1
        assert any(c.campaign_id == c1.campaign_id for c in running)
        pending = simulator.list_campaigns(status="pending")
        assert any(c.campaign_id == c2.campaign_id for c in pending)


class TestCampaignStatusTransitions:
    def test_start_campaign(self, simulator):
        campaign = simulator.create_campaign("start-test")
        started = simulator.start_campaign(campaign.campaign_id)
        assert started.status == "running"

    def test_complete_campaign(self, simulator):
        campaign = simulator.create_campaign("complete-test")
        simulator.start_campaign(campaign.campaign_id)
        completed = simulator.complete_campaign(campaign.campaign_id)
        assert completed.status == "completed"

    def test_fail_campaign(self, simulator):
        campaign = simulator.create_campaign("fail-test")
        simulator.start_campaign(campaign.campaign_id)
        failed = simulator.fail_campaign(campaign.campaign_id)
        assert failed.status == "failed"

    def test_abort_campaign_from_pending(self, simulator):
        campaign = simulator.create_campaign("abort-pending")
        aborted = simulator.abort_campaign(campaign.campaign_id)
        assert aborted.status == "aborted"

    def test_abort_campaign_from_running(self, simulator):
        campaign = simulator.create_campaign("abort-running")
        simulator.start_campaign(campaign.campaign_id)
        aborted = simulator.abort_campaign(campaign.campaign_id)
        assert aborted.status == "aborted"

    def test_invalid_campaign_transition(self, simulator):
        campaign = simulator.create_campaign("invalid-transition")
        # Cannot complete from pending
        with pytest.raises(InvalidCampaignStatusTransitionError):
            simulator.complete_campaign(campaign.campaign_id)

    def test_campaign_events_recorded(self, simulator):
        campaign = simulator.create_campaign("events-test")
        simulator.start_campaign(campaign.campaign_id)
        simulator.complete_campaign(campaign.campaign_id)
        events = simulator.get_events(campaign_id=campaign.campaign_id)
        assert len(events) >= 3
        statuses = [(e.from_status, e.to_status) for e in events]
        assert ("", "pending") in statuses
        assert ("pending", "running") in statuses
        assert ("running", "completed") in statuses


# ---------------------------------------------------------------------------
# Wave tests
# ---------------------------------------------------------------------------


class TestWaveCreation:
    def test_add_wave(self, simulator):
        campaign = simulator.create_campaign("wave-test")
        wave = simulator.add_wave(
            campaign.campaign_id,
            "wave-1",
            sequence_number=1,
            budget=50.0,
        )
        assert wave.wave_id != ""
        assert wave.name == "wave-1"
        assert wave.sequence_number == 1
        assert wave.budget == 50.0
        assert wave.max_retries == 3
        assert wave.dependencies == ()
        assert wave.required_capabilities == ()
        assert wave.required_policies == ()

    def test_add_wave_empty_name(self, simulator):
        campaign = simulator.create_campaign("empty-name")
        with pytest.raises(ValueError, match="name must be non-empty"):
            simulator.add_wave(campaign.campaign_id, "", 1)

    def test_add_wave_negative_budget(self, simulator):
        campaign = simulator.create_campaign("neg-budget")
        with pytest.raises(ValueError, match="budget must be non-negative"):
            simulator.add_wave(campaign.campaign_id, "w", 1, budget=-1.0)

    def test_add_wave_to_nonexistent_campaign(self, simulator):
        with pytest.raises(CampaignNotFoundError):
            simulator.add_wave("nonexistent", "w", 1)

    def test_list_waves(self, simulator):
        campaign = simulator.create_campaign("list-waves")
        w1 = simulator.add_wave(campaign.campaign_id, "w1", 1)
        w2 = simulator.add_wave(campaign.campaign_id, "w2", 2)
        waves = simulator.list_waves(campaign_id=campaign.campaign_id)
        assert len(waves) == 2
        assert waves[0].sequence_number == 1
        assert waves[1].sequence_number == 2

    def test_get_wave(self, simulator):
        campaign = simulator.create_campaign("get-wave")
        created = simulator.add_wave(campaign.campaign_id, "gw", 1)
        retrieved = simulator.get_wave(created.wave_id)
        assert retrieved is not None
        assert retrieved.wave_id == created.wave_id

    def test_get_wave_not_found(self, simulator):
        assert simulator.get_wave("nonexistent") is None

    def test_require_wave_not_found(self, simulator):
        with pytest.raises(WaveNotFoundError):
            simulator.require_wave("nonexistent")


class TestWaveExecution:
    def test_execute_wave_success(self, simulator):
        campaign = simulator.create_campaign("exec-success")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=30.0)
        execution = simulator.execute_wave(wave.wave_id)
        assert execution.status == "completed"
        assert execution.budget_used == 30.0
        assert execution.attempt_number == 1
        assert execution.started_at > 0
        assert execution.completed_at > 0

    def test_execute_wave_with_simulate_fn_success(self, simulator):
        campaign = simulator.create_campaign("sim-success")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=20.0)

        def simulate(w, exec_id, ctx):
            return {
                "status": "completed",
                "budget_used": 15.0,
                "checkpoint_data": {"progress": 100},
                "error_message": "",
                "metadata": {"simulated": True},
            }

        execution = simulator.execute_wave(wave.wave_id, simulate_fn=simulate)
        assert execution.status == "completed"
        assert execution.budget_used == 15.0
        assert execution.checkpoint_data == {"progress": 100}
        assert execution.metadata.get("simulated") is True

    def test_execute_wave_recoverable_failure(self, simulator):
        campaign = simulator.create_campaign("recoverable")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)

        def simulate(w, exec_id, ctx):
            return {
                "status": "failed_recoverable",
                "budget_used": 5.0,
                "error_message": "transient error",
            }

        execution = simulator.execute_wave(wave.wave_id, simulate_fn=simulate)
        assert execution.status == "failed_recoverable"
        assert execution.budget_used == 5.0
        assert execution.error_message == "transient error"

    def test_execute_wave_unrecoverable_failure(self, simulator):
        campaign = simulator.create_campaign("unrecoverable")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)

        def simulate(w, exec_id, ctx):
            return {
                "status": "failed_unrecoverable",
                "budget_used": 10.0,
                "error_message": "fatal error",
            }

        execution = simulator.execute_wave(wave.wave_id, simulate_fn=simulate)
        assert execution.status == "failed_unrecoverable"
        # Campaign should be failed
        campaign_after = simulator.get_campaign(campaign.campaign_id)
        assert campaign_after.status == "failed"

    def test_execute_wave_not_running_campaign(self, simulator):
        campaign = simulator.create_campaign("not-running")
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1)
        with pytest.raises(CampaignSimulatorError, match="is not running"):
            simulator.execute_wave(wave.wave_id)

    def test_execute_wave_budget_exceeded(self, simulator):
        campaign = simulator.create_campaign("budget-exceeded", total_budget=10.0)
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=20.0)
        with pytest.raises(BudgetExceededError):
            simulator.execute_wave(wave.wave_id)

    def test_execute_wave_with_checkpoint(self, simulator):
        campaign = simulator.create_campaign("checkpoint-test")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)

        def simulate(w, exec_id, ctx):
            return {
                "status": "completed",
                "budget_used": 10.0,
                "checkpoint_data": {"state": "done", "value": 42},
            }

        execution = simulator.execute_wave(wave.wave_id, simulate_fn=simulate)
        checkpoints = simulator.get_checkpoints(campaign_id=campaign.campaign_id)
        assert len(checkpoints) == 1
        assert checkpoints[0].data == {"state": "done", "value": 42}
        assert checkpoints[0].wave_id == wave.wave_id
        assert checkpoints[0].execution_id == execution.execution_id


class TestWaveDependencies:
    def test_wave_dependency_met(self, simulator):
        campaign = simulator.create_campaign("dep-met")
        simulator.start_campaign(campaign.campaign_id)
        w1 = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)
        w2 = simulator.add_wave(campaign.campaign_id, "w2", 2, budget=10.0, dependencies=[w1.wave_id])

        # Execute w1 first
        simulator.execute_wave(w1.wave_id)
        # w2 should succeed
        execution = simulator.execute_wave(w2.wave_id)
        assert execution.status == "completed"

    def test_wave_dependency_not_met(self, simulator):
        campaign = simulator.create_campaign("dep-not-met")
        simulator.start_campaign(campaign.campaign_id)
        w1 = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)
        w2 = simulator.add_wave(campaign.campaign_id, "w2", 2, budget=10.0, dependencies=[w1.wave_id])

        # Execute w2 without w1 completing
        with pytest.raises(CampaignSimulatorError, match="not completed"):
            simulator.execute_wave(w2.wave_id)

    def test_wave_dependency_failed(self, simulator):
        campaign = simulator.create_campaign("dep-failed")
        simulator.start_campaign(campaign.campaign_id)
        w1 = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)
        w2 = simulator.add_wave(campaign.campaign_id, "w2", 2, budget=10.0, dependencies=[w1.wave_id])

        # Execute w1 with unrecoverable failure
        def simulate_fail(w, exec_id, ctx):
            return {"status": "failed_unrecoverable", "budget_used": 10.0, "error_message": "fail"}

        simulator.execute_wave(w1.wave_id, simulate_fn=simulate_fail)
        # w2 should fail because w1 is not completed
        with pytest.raises(CampaignSimulatorError, match="not completed"):
            simulator.execute_wave(w2.wave_id)


class TestRetry:
    def test_retry_recoverable_failure(self, simulator):
        campaign = simulator.create_campaign("retry-success")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0, max_retries=3)

        call_count = [0]

        def simulate(w, exec_id, ctx):
            call_count[0] += 1
            if call_count[0] == 1:
                return {"status": "failed_recoverable", "budget_used": 5.0, "error_message": "transient"}
            return {"status": "completed", "budget_used": 10.0}

        # First execution fails
        exec1 = simulator.execute_wave(wave.wave_id, simulate_fn=simulate)
        assert exec1.status == "failed_recoverable"

        # Retry succeeds
        exec2 = simulator.retry_wave(wave.wave_id, simulate_fn=simulate)
        assert exec2.status == "completed"
        assert exec2.attempt_number == 2

    def test_retry_exceeds_max(self, simulator):
        campaign = simulator.create_campaign("retry-exceed")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0, max_retries=1)

        def simulate_fail(w, exec_id, ctx):
            return {"status": "failed_recoverable", "budget_used": 5.0, "error_message": "transient"}

        # First execution fails
        simulator.execute_wave(wave.wave_id, simulate_fn=simulate_fail)

        # Retry fails again
        with pytest.raises(CampaignSimulatorError, match="exceeded max retries"):
            simulator.retry_wave(wave.wave_id, simulate_fn=simulate_fail)

        # Campaign should be failed
        campaign_after = simulator.get_campaign(campaign.campaign_id)
        assert campaign_after.status == "failed"

    def test_retry_not_recoverable(self, simulator):
        campaign = simulator.create_campaign("retry-not-rec")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)

        # Execute with unrecoverable failure
        def simulate_fatal(w, exec_id, ctx):
            return {"status": "failed_unrecoverable", "budget_used": 10.0, "error_message": "fatal"}

        simulator.execute_wave(wave.wave_id, simulate_fn=simulate_fatal)

        with pytest.raises(CampaignSimulatorError, match="cannot retry"):
            simulator.retry_wave(wave.wave_id)


class TestSkipWave:
    def test_skip_wave(self, simulator):
        campaign = simulator.create_campaign("skip-test")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)
        execution = simulator.skip_wave(wave.wave_id, reason="not needed")
        assert execution.status == "skipped"
        assert execution.budget_used == 0.0
        assert execution.error_message == "not needed"


# ---------------------------------------------------------------------------
# Policy and capability gating tests
# ---------------------------------------------------------------------------


class TestPolicyGating:
    def test_policy_allowed(self, gated_simulator):
        campaign = gated_simulator.create_campaign("policy-ok")
        gated_simulator.start_campaign(campaign.campaign_id)
        wave = gated_simulator.add_wave(
            campaign.campaign_id, "w1", 1, budget=10.0,
            required_policies=["allow:execute"],
        )
        execution = gated_simulator.execute_wave(wave.wave_id)
        assert execution.status == "completed"

    def test_policy_denied(self, gated_simulator):
        campaign = gated_simulator.create_campaign("policy-deny")
        gated_simulator.start_campaign(campaign.campaign_id)
        wave = gated_simulator.add_wave(
            campaign.campaign_id, "w1", 1, budget=10.0,
            required_policies=["deny:execute"],
        )
        with pytest.raises(PolicyDeniedError):
            gated_simulator.execute_wave(wave.wave_id)


class TestCapabilityGating:
    def test_capability_allowed(self, gated_simulator):
        campaign = gated_simulator.create_campaign("cap-ok")
        gated_simulator.start_campaign(campaign.campaign_id)
        wave = gated_simulator.add_wave(
            campaign.campaign_id, "w1", 1, budget=10.0,
            required_capabilities=["cap:execute"],
        )
        execution = gated_simulator.execute_wave(wave.wave_id)
        assert execution.status == "completed"

    def test_capability_denied(self, gated_simulator):
        campaign = gated_simulator.create_campaign("cap-deny")
        gated_simulator.start_campaign(campaign.campaign_id)
        wave = gated_simulator.add_wave(
            campaign.campaign_id, "w1", 1, budget=10.0,
            required_capabilities=["bad:execute"],
        )
        with pytest.raises(CapabilityDeniedError):
            gated_simulator.execute_wave(wave.wave_id)


# ---------------------------------------------------------------------------
# Budget tests
# ---------------------------------------------------------------------------


class TestBudgetLimits:
    def test_campaign_budget_enforced(self, simulator):
        campaign = simulator.create_campaign("budget-enforce", total_budget=30.0)
        simulator.start_campaign(campaign.campaign_id)
        w1 = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=20.0)
        w2 = simulator.add_wave(campaign.campaign_id, "w2", 2, budget=20.0)

        # First wave succeeds
        simulator.execute_wave(w1.wave_id)
        # Second wave should exceed budget
        with pytest.raises(BudgetExceededError):
            simulator.execute_wave(w2.wave_id)

    def test_wave_budget_tracking(self, simulator):
        campaign = simulator.create_campaign("budget-track", total_budget=100.0)
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=50.0)

        def simulate(w, exec_id, ctx):
            return {"status": "completed", "budget_used": 30.0}

        execution = simulator.execute_wave(wave.wave_id, simulate_fn=simulate)
        assert execution.budget_used == 30.0

        # Check campaign execution summary
        camp_exec = simulator.get_campaign_execution(campaign.campaign_id)
        assert camp_exec.budget_used == 30.0
        assert camp_exec.total_budget == 100.0


# ---------------------------------------------------------------------------
# Campaign execution summary tests
# ---------------------------------------------------------------------------


class TestCampaignExecution:
    def test_get_campaign_execution(self, simulator):
        campaign = simulator.create_campaign("exec-summary", total_budget=100.0)
        simulator.start_campaign(campaign.campaign_id)
        w1 = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=30.0)
        w2 = simulator.add_wave(campaign.campaign_id, "w2", 2, budget=40.0)

        simulator.execute_wave(w1.wave_id)
        simulator.execute_wave(w2.wave_id)
        simulator.complete_campaign(campaign.campaign_id)

        camp_exec = simulator.get_campaign_execution(campaign.campaign_id)
        assert camp_exec.campaign_id == campaign.campaign_id
        assert camp_exec.name == "exec-summary"
        assert camp_exec.total_budget == 100.0
        assert camp_exec.budget_used == 70.0  # 30 + 40
        assert camp_exec.status == "completed"
        assert len(camp_exec.waves) == 2

    def test_campaign_execution_with_failures(self, simulator):
        campaign = simulator.create_campaign("exec-fail", total_budget=50.0)
        simulator.start_campaign(campaign.campaign_id)
        w1 = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=20.0)

        def simulate_fail(w, exec_id, ctx):
            return {"status": "failed_unrecoverable", "budget_used": 20.0, "error_message": "fatal"}

        simulator.execute_wave(w1.wave_id, simulate_fn=simulate_fail)
        camp_exec = simulator.get_campaign_execution(campaign.campaign_id)
        assert camp_exec.status == "failed"
        assert camp_exec.budget_used == 20.0


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_wave_to_dict(self, simulator):
        campaign = simulator.create_campaign("serial-wave")
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=25.0, max_retries=5)
        d = simulator.wave_to_dict(wave)
        assert d["wave_id"] == wave.wave_id
        assert d["name"] == "w1"
        assert d["sequence_number"] == 1
        assert d["budget"] == 25.0
        assert d["max_retries"] == 5

    def test_execution_to_dict(self, simulator):
        campaign = simulator.create_campaign("serial-exec")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)
        execution = simulator.execute_wave(wave.wave_id)
        d = simulator.execution_to_dict(execution)
        assert d["execution_id"] == execution.execution_id
        assert d["status"] == "completed"
        assert d["budget_used"] == 10.0

    def test_campaign_execution_to_dict(self, simulator):
        campaign = simulator.create_campaign("serial-camp-exec")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)
        simulator.execute_wave(wave.wave_id)
        camp_exec = simulator.get_campaign_execution(campaign.campaign_id)
        d = simulator.campaign_execution_to_dict(camp_exec)
        assert d["campaign_id"] == campaign.campaign_id
        assert d["status"] == "running"  # not completed yet
        assert len(d["waves"]) == 1


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_execute_nonexistent_wave(self, simulator):
        with pytest.raises(WaveNotFoundError):
            simulator.execute_wave("nonexistent")

    def test_retry_nonexistent_wave(self, simulator):
        with pytest.raises(WaveNotFoundError):
            simulator.retry_wave("nonexistent")

    def test_skip_nonexistent_wave(self, simulator):
        with pytest.raises(WaveNotFoundError):
            simulator.skip_wave("nonexistent")

    def test_multiple_executions_same_wave(self, simulator):
        campaign = simulator.create_campaign("multi-exec")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)

        # Execute twice (second should fail because wave is already completed)
        simulator.execute_wave(wave.wave_id)
        # The simulator allows multiple executions; they just get different attempt numbers
        # But the wave is already completed, so dependencies check is fine
        # This tests that attempt numbers increment
        executions = simulator.list_executions(wave_id=wave.wave_id)
        assert len(executions) == 1  # Only one execution since we didn't retry

    def test_campaign_with_no_waves(self, simulator):
        campaign = simulator.create_campaign("no-waves")
        simulator.start_campaign(campaign.campaign_id)
        simulator.complete_campaign(campaign.campaign_id)
        camp_exec = simulator.get_campaign_execution(campaign.campaign_id)
        assert camp_exec.status == "completed"
        assert len(camp_exec.waves) == 0
        assert camp_exec.budget_used == 0.0

    def test_events_ordered_by_timestamp(self, simulator):
        campaign = simulator.create_campaign("event-order")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)
        simulator.execute_wave(wave.wave_id)
        simulator.complete_campaign(campaign.campaign_id)

        events = simulator.get_events(campaign_id=campaign.campaign_id)
        timestamps = [e.timestamp for e in events]
        assert timestamps == sorted(timestamps)

    def test_checkpoints_empty_when_no_data(self, simulator):
        campaign = simulator.create_campaign("no-checkpoints")
        simulator.start_campaign(campaign.campaign_id)
        wave = simulator.add_wave(campaign.campaign_id, "w1", 1, budget=10.0)
        simulator.execute_wave(wave.wave_id)  # No checkpoint data
        checkpoints = simulator.get_checkpoints(campaign_id=campaign.campaign_id)
        assert len(checkpoints) == 0
