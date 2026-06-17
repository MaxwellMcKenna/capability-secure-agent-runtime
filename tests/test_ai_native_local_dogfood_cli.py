"""
Tests for the local dogfood CLI module.

Covers:
- Full workflow: create intent, allocate resources, issue grant, run agent,
  inspect proof, commit result.
- Individual steps with valid and invalid inputs.
- State serialization and deserialization.
- Edge cases: missing state, invalid steps, policy/capability denial.
- Inspection of daemon state after workflow.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.local_dogfood_cli import (
    DEFAULT_DB_DIR,
    DEFAULT_INTENT_OWNER,
    DEFAULT_INTENT_GOAL,
    DEFAULT_BUDGET,
    DEFAULT_RESOURCE_LIMIT,
    DEFAULT_AGENT_ID,
    DogfoodCLIError,
    DogfoodRunner,
    DogfoodState,
    DogfoodStepError,
    _load_state,
    _save_state,
    main,
)
from agent_environment_lab.ai_native.daemon_inspection import InspectionResult


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_dir() -> Generator[str, None, None]:
    """Create a temporary directory for databases."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def runner(db_dir: str) -> Generator[DogfoodRunner, None, None]:
    """Create a DogfoodRunner with a temporary database directory."""
    r = DogfoodRunner(db_dir)
    yield r
    r.close()


# ---------------------------------------------------------------------------
# Tests: DogfoodState
# ---------------------------------------------------------------------------


class TestDogfoodState:
    """Test DogfoodState dataclass."""

    def test_default_state(self) -> None:
        """Should create a default state."""
        state = DogfoodState(db_dir="/tmp/test")
        assert state.db_dir == "/tmp/test"
        assert state.intent_id == ""
        assert state.status == "initialized"
        assert state.created_at == ""
        assert state.updated_at == ""
        assert state.metadata == {}

    def test_to_dict(self) -> None:
        """Should serialize to dict."""
        state = DogfoodState(
            db_dir="/tmp/test",
            intent_id="intent-1",
            status="completed",
            created_at="2024-01-01T00:00:00Z",
            updated_at="2024-01-01T01:00:00Z",
            metadata={"key": "value"},
        )
        d = state.to_dict()
        assert d["db_dir"] == "/tmp/test"
        assert d["intent_id"] == "intent-1"
        assert d["status"] == "completed"
        assert d["metadata"] == {"key": "value"}

    def test_from_dict(self) -> None:
        """Should deserialize from dict."""
        d = {
            "db_dir": "/tmp/test",
            "intent_id": "intent-1",
            "grant_id": "",
            "allocation_id": "",
            "branch_id": "",
            "proposal_id": "",
            "commit_record_id": "",
            "agent_run_id": "",
            "verifier_run_id": "",
            "proof_event_id": "",
            "status": "completed",
            "created_at": "2024-01-01T00:00:00Z",
            "updated_at": "2024-01-01T01:00:00Z",
            "metadata": {"key": "value"},
        }
        state = DogfoodState.from_dict(d)
        assert state.db_dir == "/tmp/test"
        assert state.intent_id == "intent-1"
        assert state.status == "completed"
        assert state.metadata == {"key": "value"}

    def test_json_roundtrip(self) -> None:
        """Should survive JSON serialization round-trip."""
        state = DogfoodState(
            db_dir="/tmp/test",
            intent_id="intent-1",
            status="completed",
            created_at="2024-01-01T00:00:00Z",
            updated_at="2024-01-01T01:00:00Z",
            metadata={"key": "value"},
        )
        json_str = json.dumps(state.to_dict(), default=str)
        restored = DogfoodState.from_dict(json.loads(json_str))
        assert restored.db_dir == state.db_dir
        assert restored.intent_id == state.intent_id
        assert restored.status == state.status


# ---------------------------------------------------------------------------
# Tests: State persistence
# ---------------------------------------------------------------------------


class TestStatePersistence:
    """Test state save/load."""

    def test_save_and_load(self, db_dir: str) -> None:
        """Should save and load state."""
        state = DogfoodState(
            db_dir=db_dir,
            intent_id="intent-1",
            status="completed",
            created_at="2024-01-01T00:00:00Z",
            updated_at="2024-01-01T01:00:00Z",
        )
        state_file = os.path.join(db_dir, "state.json")
        _save_state(state, state_file)
        assert os.path.exists(state_file)

        loaded = _load_state(state_file)
        assert loaded is not None
        assert loaded.intent_id == "intent-1"
        assert loaded.status == "completed"

    def test_load_nonexistent(self, db_dir: str) -> None:
        """Should return None for nonexistent state file."""
        state_file = os.path.join(db_dir, "nonexistent.json")
        loaded = _load_state(state_file)
        assert loaded is None

    def test_load_invalid_json(self, db_dir: str) -> None:
        """Should return None for invalid JSON."""
        state_file = os.path.join(db_dir, "invalid.json")
        Path(state_file).write_text("not json", encoding="utf-8")
        loaded = _load_state(state_file)
        assert loaded is None


# ---------------------------------------------------------------------------
# Tests: DogfoodRunner - Step 1: Create Intent
# ---------------------------------------------------------------------------


class TestStepCreateIntent:
    """Test step_create_intent."""

    def test_create_intent_success(self, runner: DogfoodRunner) -> None:
        """Should create an intent successfully."""
        intent_id = runner.step_create_intent(
            owner="test_user",
            goal="test goal",
            budget=50.0,
        )
        assert intent_id
        assert runner.state.intent_id == intent_id
        assert runner.state.status == "intent_created"

        # Verify intent exists in store
        cell = runner.intent_store.get(intent_id)
        assert cell is not None
        assert cell.owner == "test_user"
        assert cell.goal == "test goal"
        assert cell.budget == 50.0

        # Verify scheduler entry
        entry = runner.scheduler.get(intent_id)
        assert entry is not None
        assert entry.priority == 50

        # Verify causal event
        events = runner.ledger.events_for_intent(intent_id)
        assert len(events) >= 1
        assert events[0].event_type == "dogfood.intent_created"

    def test_create_intent_defaults(self, runner: DogfoodRunner) -> None:
        """Should create an intent with default values."""
        intent_id = runner.step_create_intent()
        assert intent_id
        cell = runner.intent_store.get(intent_id)
        assert cell is not None
        assert cell.owner == DEFAULT_INTENT_OWNER
        assert cell.goal == DEFAULT_INTENT_GOAL
        assert cell.budget == DEFAULT_BUDGET


# ---------------------------------------------------------------------------
# Tests: DogfoodRunner - Step 2: Allocate Resources
# ---------------------------------------------------------------------------


class TestStepAllocateResources:
    """Test step_allocate_resources."""

    def test_allocate_resources_success(self, runner: DogfoodRunner) -> None:
        """Should allocate resources successfully."""
        runner.step_create_intent()
        allocation_id = runner.step_allocate_resources(
            resource_type="model_calls",
            limit=100.0,
            amount=20.0,
        )
        assert allocation_id
        assert runner.state.allocation_id == allocation_id
        assert runner.state.status == "resources_allocated"

        # Verify allocation
        allocation = runner.resource_allocator.get_allocation(allocation_id)
        assert allocation is not None
        assert allocation.amount == 20.0
        assert allocation.resource_type == "model_calls"

        # Verify usage
        usage = runner.resource_allocator.get_usage(
            runner.state.intent_id, "model_calls"
        )
        assert usage.total_used == 20.0
        assert usage.budget_limit == 100.0

    def test_allocate_resources_no_intent(self, runner: DogfoodRunner) -> None:
        """Should fail if no intent exists."""
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_allocate_resources()

    def test_allocate_resources_exhausted(self, runner: DogfoodRunner) -> None:
        """Should fail if budget is exhausted."""
        runner.step_create_intent(budget=10.0)
        runner.step_allocate_resources(limit=10.0, amount=10.0)
        with pytest.raises(DogfoodStepError):
            runner.step_allocate_resources(limit=10.0, amount=10.0)


# ---------------------------------------------------------------------------
# Tests: DogfoodRunner - Step 3: Issue Grant
# ---------------------------------------------------------------------------


class TestStepIssueGrant:
    """Test step_issue_grant."""

    def test_issue_grant_success(self, runner: DogfoodRunner) -> None:
        """Should issue a grant successfully."""
        runner.step_create_intent()
        grant_id = runner.step_issue_grant(
            subject="test_agent",
            allowed_actions=["filesystem:read"],
            ttl_seconds=3600,
        )
        assert grant_id
        assert runner.state.grant_id == grant_id
        assert runner.state.status == "grant_issued"

        # Verify grant
        grant = runner.wallet.get(grant_id)
        assert grant is not None
        assert grant.subject == "test_agent"
        assert "filesystem:read" in grant.allowed_actions
        assert grant.status == "active"

    def test_issue_grant_no_intent(self, runner: DogfoodRunner) -> None:
        """Should fail if no intent exists."""
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_issue_grant()

    def test_issue_grant_default_actions(self, runner: DogfoodRunner) -> None:
        """Should use default allowed actions."""
        runner.step_create_intent()
        grant_id = runner.step_issue_grant()
        grant = runner.wallet.get(grant_id)
        assert grant is not None
        assert "filesystem:read" in grant.allowed_actions
        assert "filesystem:write" in grant.allowed_actions
        assert "command:execute" in grant.allowed_actions


# ---------------------------------------------------------------------------
# Tests: DogfoodRunner - Step 4: Run Agent
# ---------------------------------------------------------------------------


class TestStepRunAgent:
    """Test step_run_agent."""

    def test_run_agent_success(self, runner: DogfoodRunner) -> None:
        """Should run an agent successfully."""
        runner.step_create_intent()
        runner.step_allocate_resources()
        runner.step_issue_grant()
        run_id = runner.step_run_agent(agent_id="test_agent")
        assert run_id
        assert runner.state.agent_run_id == run_id
        assert runner.state.status == "agent_run"

        # Verify supervisor history
        history = runner.supervisor.get_history(worker_name="test_agent")
        assert len(history) >= 1
        assert history[0].status in ("success", "failure")

    def test_run_agent_no_intent(self, runner: DogfoodRunner) -> None:
        """Should fail if no intent exists."""
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_run_agent()

    def test_run_agent_no_grant(self, runner: DogfoodRunner) -> None:
        """Should fail if no grant exists."""
        runner.step_create_intent()
        with pytest.raises(DogfoodStepError, match="No grant_id"):
            runner.step_run_agent()


# ---------------------------------------------------------------------------
# Tests: DogfoodRunner - Step 5: Inspect Proof
# ---------------------------------------------------------------------------


class TestStepInspectProof:
    """Test step_inspect_proof."""

    def test_inspect_proof_success(self, runner: DogfoodRunner) -> None:
        """Should inspect proof successfully."""
        runner.step_create_intent()
        runner.step_allocate_resources()
        runner.step_issue_grant()
        runner.step_run_agent()

        result = runner.step_inspect_proof()
        assert isinstance(result, InspectionResult)
        assert result.allowed is True
        assert result.total_count >= 4  # At least 4 events
        assert runner.state.status == "proof_inspected"

    def test_inspect_proof_no_intent(self, runner: DogfoodRunner) -> None:
        """Should fail if no intent exists."""
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_inspect_proof()

    def test_inspect_proof_empty(self, runner: DogfoodRunner) -> None:
        """Should return empty result for intent with no events."""
        # Create intent but don't run any steps
        runner.step_create_intent()
        result = runner.step_inspect_proof()
        assert result.allowed is True
        # Should have at least the creation event
        assert result.total_count >= 1


# ---------------------------------------------------------------------------
# Tests: DogfoodRunner - Step 6: Commit Result
# ---------------------------------------------------------------------------


class TestStepCommitResult:
    """Test step_commit_result."""

    def test_commit_result_success(self, runner: DogfoodRunner) -> None:
        """Should commit result successfully."""
        runner.step_create_intent()
        runner.step_allocate_resources()
        runner.step_issue_grant()
        runner.step_run_agent()
        runner.step_inspect_proof()

        commit_id = runner.step_commit_result()
        assert commit_id
        assert runner.state.commit_record_id == commit_id
        assert runner.state.status == "committed"

        # Verify commit record
        records = runner.commit_protocol.get_records(
            intent_id=runner.state.intent_id
        )
        assert len(records) >= 1
        assert records[0].record_id == commit_id

    def test_commit_result_no_intent(self, runner: DogfoodRunner) -> None:
        """Should fail if no intent exists."""
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_commit_result()


# ---------------------------------------------------------------------------
# Tests: Full workflow
# ---------------------------------------------------------------------------


class TestFullWorkflow:
    """Test the full dogfood workflow."""

    def test_full_workflow_success(self, runner: DogfoodRunner) -> None:
        """Should run the full workflow successfully."""
        state = runner.run_full_workflow(
            owner="test_user",
            goal="integration test",
            budget=100.0,
            resource_type="model_calls",
            resource_limit=50.0,
            resource_amount=10.0,
            agent_id="integration_agent",
        )
        assert state.status == "completed"
        assert state.intent_id
        assert state.grant_id
        assert state.allocation_id
        assert state.agent_run_id
        assert state.commit_record_id

        # Verify all events in ledger
        events = runner.ledger.events_for_intent(state.intent_id)
        event_types = [e.event_type for e in events]
        assert "dogfood.intent_created" in event_types
        assert "dogfood.resources_allocated" in event_types
        assert "dogfood.grant_issued" in event_types
        assert "dogfood.agent_run" in event_types
        assert "dogfood.proof_inspected" in event_types
        assert "dogfood.result_committed" in event_types

    def test_full_workflow_defaults(self, runner: DogfoodRunner) -> None:
        """Should run with default parameters."""
        state = runner.run_full_workflow()
        assert state.status == "completed"
        assert state.intent_id

    def test_full_workflow_inspect_after(self, runner: DogfoodRunner) -> None:
        """Should be able to inspect state after workflow."""
        state = runner.run_full_workflow()

        # Inspect intents
        request = runner.inspector.get_intent_details(
            intent_id=state.intent_id,
            actor=DEFAULT_INTENT_OWNER,
        )
        assert request.allowed is True
        assert request.total_count == 1

        # Inspect events
        events = runner.inspector.get_event_log(
            intent_id=state.intent_id,
            actor=DEFAULT_INTENT_OWNER,
        )
        assert events.allowed is True
        assert events.total_count >= 6

        # Inspect authority
        authority = runner.inspector.get_authority_grants(
            intent_id=state.intent_id,
            actor=DEFAULT_INTENT_OWNER,
        )
        assert authority.allowed is True
        assert authority.total_count >= 1

        # Inspect resources
        resources = runner.inspector.get_resource_summary(
            intent_id=state.intent_id,
            actor=DEFAULT_INTENT_OWNER,
        )
        assert resources.allowed is True
        assert resources.total_count > 0


# ---------------------------------------------------------------------------
# Tests: Edge cases and denial
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases and failure modes."""

    def test_runner_initialization(self, db_dir: str) -> None:
        """Should initialize all stores."""
        runner = DogfoodRunner(db_dir)
        try:
            assert runner.intent_store is not None
            assert runner.wallet is not None
            assert runner.ledger is not None
            assert runner.resource_allocator is not None
            assert runner.scheduler is not None
            assert runner.supervisor is not None
            assert runner.verifier_mesh is not None
            assert runner.constraint_field is not None
            assert runner.shadow_world is not None
            assert runner.commit_protocol is not None
            assert runner.side_effect_gateway is not None
            assert runner.inspector is not None
        finally:
            runner.close()

    def test_runner_close_twice(self, runner: DogfoodRunner) -> None:
        """Should handle close being called twice."""
        runner.close()
        # Second close should not raise
        runner.close()

    def test_state_persistence_across_runners(self, db_dir: str) -> None:
        """Should persist state across runner instances."""
        runner1 = DogfoodRunner(db_dir)
        try:
            runner1.step_create_intent()
            intent_id = runner1.state.intent_id
        finally:
            runner1.close()

        # Create a new runner and verify the intent persists
        runner2 = DogfoodRunner(db_dir)
        try:
            cell = runner2.intent_store.get(intent_id)
            assert cell is not None
            assert cell.owner == DEFAULT_INTENT_OWNER
        finally:
            runner2.close()

    def test_concurrent_workflows(self, db_dir: str) -> None:
        """Should handle multiple workflow runs."""
        import threading

        results: list[Exception] = []
        lock = threading.Lock()

        def worker(worker_id: int) -> None:
            try:
                runner = DogfoodRunner(db_dir)
                try:
                    state = runner.run_full_workflow(
                        owner=f"user_{worker_id}",
                        goal=f"test_{worker_id}",
                    )
                    assert state.status == "completed"
                finally:
                    runner.close()
            except Exception as e:
                with lock:
                    results.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(results) == 0

    def test_denial_missing_intent(self, runner: DogfoodRunner) -> None:
        """All steps should fail closed when intent is missing."""
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_allocate_resources()
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_issue_grant()
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_run_agent()
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_inspect_proof()
        with pytest.raises(DogfoodStepError, match="No intent_id"):
            runner.step_commit_result()


# ---------------------------------------------------------------------------
# Tests: CLI
# ---------------------------------------------------------------------------


class TestCLI:
    """Test the CLI entry point."""

    def test_cli_run_default(self, db_dir: str) -> None:
        """Should run with default arguments."""
        exit_code = main([
            "--db-dir", db_dir,
            "run",
        ])
        assert exit_code == 0

    def test_cli_run_with_options(self, db_dir: str) -> None:
        """Should run with custom options."""
        exit_code = main([
            "--db-dir", db_dir,
            "--owner", "cli_user",
            "--goal", "cli test",
            "--budget", "200",
            "--resource-type", "cpu_time",
            "--resource-limit", "100",
            "--resource-amount", "25",
            "--agent-id", "cli_agent",
            "run",
        ])
        assert exit_code == 0

    def test_cli_run_single_step(self, db_dir: str) -> None:
        """Should run a single step."""
        exit_code = main([
            "--db-dir", db_dir,
            "run",
            "--step", "create_intent",
        ])
        assert exit_code == 0

    def test_cli_run_invalid_step(self, db_dir: str) -> None:
        """Should handle invalid step name."""
        exit_code = main([
            "--db-dir", db_dir,
            "run",
            "--step", "nonexistent",
        ])
        assert exit_code == 1

    def test_cli_inspect(self, db_dir: str) -> None:
        """Should inspect daemon state."""
        # First run the workflow
        main(["--db-dir", db_dir, "run"])

        # Then inspect
        exit_code = main([
            "--db-dir", db_dir,
            "inspect",
            "--scope", "intents",
            "--json",
        ])
        assert exit_code == 0

    def test_cli_inspect_with_filter(self, db_dir: str) -> None:
        """Should inspect with filters."""
        main(["--db-dir", db_dir, "run"])

        exit_code = main([
            "--db-dir", db_dir,
            "inspect",
            "--scope", "events",
            "--limit", "5",
            "--json",
        ])
        assert exit_code == 0

    def test_cli_status(self, db_dir: str) -> None:
        """Should show status."""
        main(["--db-dir", db_dir, "run"])

        exit_code = main([
            "--db-dir", db_dir,
            "status",
            "--json",
        ])
        assert exit_code == 0

    def test_cli_status_no_state(self, db_dir: str) -> None:
        """Should handle missing state file."""
        exit_code = main([
            "--db-dir", db_dir,
            "status",
            "--json",
        ])
        assert exit_code == 1

    def test_cli_json_output(self, db_dir: str) -> None:
        """Should output JSON when requested."""
        import subprocess
        result = subprocess.run(
            [
                "python3", "-m", "agent_environment_lab.ai_native.local_dogfood_cli",
                "--db-dir", db_dir,
                "run",
                "--step", "create_intent",
            ],
            capture_output=True,
            text=True,
        )
        # Should be valid JSON
        output = json.loads(result.stdout)
        assert output["status"] == "ok"

    def test_cli_help(self) -> None:
        """Should print help."""
        import subprocess
        result = subprocess.run(
            [
                "python3", "-m", "agent_environment_lab.ai_native.local_dogfood_cli",
                "--help",
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0
        assert "usage:" in result.stdout.lower()


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Test serialization of workflow artifacts."""

    def test_state_json_serializable(self, runner: DogfoodRunner) -> None:
        """Should produce JSON-serializable state."""
        runner.step_create_intent()
        state = runner.state
        json_str = json.dumps(state.to_dict(), default=str)
        assert isinstance(json_str, str)
        assert len(json_str) > 0

    def test_full_state_json_serializable(self, runner: DogfoodRunner) -> None:
        """Should produce JSON-serializable state after full workflow."""
        runner.run_full_workflow()
        state = runner.state
        json_str = json.dumps(state.to_dict(), default=str)
        assert isinstance(json_str, str)
        assert len(json_str) > 0

    def test_inspection_result_json_serializable(self, runner: DogfoodRunner) -> None:
        """Should produce JSON-serializable inspection results."""
        runner.step_create_intent()
        result = runner.step_inspect_proof()
        json_str = json.dumps({
            "allowed": result.allowed,
            "reason": result.reason,
            "total_count": result.total_count,
            "data": result.data,
        }, default=str)
        assert isinstance(json_str, str)
        assert len(json_str) > 0


# ---------------------------------------------------------------------------
# Tests: Property access
# ---------------------------------------------------------------------------


class TestProperties:
    """Test property access on DogfoodRunner."""

    def test_all_properties(self, runner: DogfoodRunner) -> None:
        """Should expose all properties."""
        assert runner.state is not None
        assert runner.intent_store is not None
        assert runner.wallet is not None
        assert runner.ledger is not None
        assert runner.resource_allocator is not None
        assert runner.scheduler is not None
        assert runner.supervisor is not None
        assert runner.verifier_mesh is not None
        assert runner.constraint_field is not None
        assert runner.shadow_world is not None
        assert runner.commit_protocol is not None
        assert runner.side_effect_gateway is not None
        assert runner.inspector is not None
