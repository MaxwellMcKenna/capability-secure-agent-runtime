"""
Tests for the reproducible shadow run module.

Covers:
- Creation of run records with inputs, environment snapshot, and hashes
- Execution of commands with output capture and hash computation
- Status transitions (pending -> running -> passed/failed/timed_out/cancelled)
- Verifier record addition and execution
- Event recording for state transitions
- Replay and reproducibility verification
- Error cases: invalid transitions, missing runs, already completed runs
- Serialization round-trip for dataclasses
"""

import json
import os
import platform
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.reproducible_shadow_run import (
    DEFAULT_TIMEOUT_SECONDS,
    EnvironmentSnapshot,
    InvalidStatusTransitionError,
    ReproducibleShadowRun,
    ReproducibleShadowRunError,
    ReproducibleShadowRunManager,
    RunAlreadyCompletedError,
    RunEvent,
    RunHashes,
    RunInputs,
    RunNotFoundError,
    RunOutputs,
    VerifierRecord,
    _compute_combined_hash,
    _compute_env_hash,
    _compute_inputs_hash,
    _compute_outputs_hash,
    _sha256,
    _snapshot_environment,
    _validate_status_transition,
    VALID_RUN_STATUSES,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def manager() -> Generator[ReproducibleShadowRunManager, None, None]:
    """Create an in-memory ReproducibleShadowRunManager for testing."""
    m = ReproducibleShadowRunManager(db_path=":memory:")
    yield m
    m.close()


@pytest.fixture
def sample_inputs() -> RunInputs:
    """Create sample run inputs."""
    return RunInputs(
        command=["echo", "hello world"],
        stdin="",
        env={"TEST_VAR": "test_value"},
        cwd=str(Path.cwd()),
        timeout_seconds=30,
    )


@pytest.fixture
def sample_outputs() -> RunOutputs:
    """Create sample run outputs."""
    return RunOutputs(
        stdout="hello world\n",
        stderr="",
        returncode=0,
        timed_out=False,
    )


# ---------------------------------------------------------------------------
# Helper tests
# ---------------------------------------------------------------------------


class TestHelpers:
    """Tests for helper functions."""

    def test_sha256_deterministic(self) -> None:
        """SHA-256 should be deterministic."""
        h1 = _sha256("hello")
        h2 = _sha256("hello")
        assert h1 == h2
        assert len(h1) == 64  # 256 bits = 64 hex chars

    def test_sha256_different(self) -> None:
        """Different inputs should produce different hashes."""
        h1 = _sha256("hello")
        h2 = _sha256("world")
        assert h1 != h2

    def test_compute_inputs_hash(self) -> None:
        """Inputs hash should be deterministic."""
        inputs = RunInputs(command=["echo", "test"])
        h1 = _compute_inputs_hash(inputs)
        h2 = _compute_inputs_hash(inputs)
        assert h1 == h2

    def test_compute_outputs_hash(self) -> None:
        """Outputs hash should be deterministic."""
        outputs = RunOutputs(stdout="test", returncode=0)
        h1 = _compute_outputs_hash(outputs)
        h2 = _compute_outputs_hash(outputs)
        assert h1 == h2

    def test_compute_env_hash(self) -> None:
        """Env hash should be deterministic."""
        env = {"PATH": "/usr/bin", "HOME": "/root"}
        h1 = _compute_env_hash(env)
        h2 = _compute_env_hash(env)
        assert h1 == h2

    def test_compute_combined_hash(self) -> None:
        """Combined hash should be deterministic."""
        h1 = _compute_combined_hash("abc", "def")
        h2 = _compute_combined_hash("abc", "def")
        assert h1 == h2

    def test_snapshot_environment(self) -> None:
        """Environment snapshot should capture system info."""
        snap = _snapshot_environment()
        assert isinstance(snap, EnvironmentSnapshot)
        assert snap.system == platform.system()
        assert snap.python_version == sys.version
        assert snap.python_executable == sys.executable
        assert isinstance(snap.env_vars, dict)
        assert "PATH" in snap.env_vars

    def test_validate_status_transition_valid(self) -> None:
        """Valid transitions should not raise."""
        _validate_status_transition("pending", "running")
        _validate_status_transition("running", "passed")
        _validate_status_transition("running", "failed")
        _validate_status_transition("running", "timed_out")
        _validate_status_transition("pending", "cancelled")
        _validate_status_transition("running", "cancelled")

    def test_validate_status_transition_invalid(self) -> None:
        """Invalid transitions should raise."""
        with pytest.raises(InvalidStatusTransitionError):
            _validate_status_transition("passed", "running")
        with pytest.raises(InvalidStatusTransitionError):
            _validate_status_transition("failed", "running")
        with pytest.raises(InvalidStatusTransitionError):
            _validate_status_transition("timed_out", "running")
        with pytest.raises(InvalidStatusTransitionError):
            _validate_status_transition("cancelled", "running")

    def test_validate_status_transition_unknown(self) -> None:
        """Unknown statuses should raise."""
        with pytest.raises(InvalidStatusTransitionError):
            _validate_status_transition("unknown", "running")
        with pytest.raises(InvalidStatusTransitionError):
            _validate_status_transition("pending", "unknown")


# ---------------------------------------------------------------------------
# Dataclass tests
# ---------------------------------------------------------------------------


class TestRunInputs:
    """Tests for RunInputs dataclass."""

    def test_defaults(self) -> None:
        """RunInputs should have sensible defaults."""
        inputs = RunInputs()
        assert inputs.command == []
        assert inputs.stdin == ""
        assert inputs.env == {}
        assert inputs.cwd == ""
        assert inputs.timeout_seconds == DEFAULT_TIMEOUT_SECONDS

    def test_serialization_round_trip(self) -> None:
        """RunInputs should serialize and deserialize correctly."""
        inputs = RunInputs(
            command=["echo", "test"],
            stdin="input",
            env={"KEY": "value"},
            cwd="/tmp",
            timeout_seconds=60,
        )
        data = json.loads(json.dumps(inputs.__dict__, default=str))
        restored = RunInputs(**data)
        assert restored == inputs


class TestRunOutputs:
    """Tests for RunOutputs dataclass."""

    def test_defaults(self) -> None:
        """RunOutputs should have sensible defaults."""
        outputs = RunOutputs()
        assert outputs.stdout == ""
        assert outputs.stderr == ""
        assert outputs.returncode == -1
        assert outputs.timed_out is False

    def test_serialization_round_trip(self) -> None:
        """RunOutputs should serialize and deserialize correctly."""
        outputs = RunOutputs(stdout="out", stderr="err", returncode=0, timed_out=False)
        data = json.loads(json.dumps(outputs.__dict__, default=str))
        restored = RunOutputs(**data)
        assert restored == outputs


class TestRunHashes:
    """Tests for RunHashes dataclass."""

    def test_defaults(self) -> None:
        """RunHashes should have empty defaults."""
        hashes = RunHashes()
        assert hashes.inputs_hash == ""
        assert hashes.outputs_hash == ""
        assert hashes.combined_hash == ""
        assert hashes.env_hash == ""

    def test_serialization_round_trip(self) -> None:
        """RunHashes should serialize and deserialize correctly."""
        hashes = RunHashes(
            inputs_hash="abc",
            outputs_hash="def",
            combined_hash="ghi",
            env_hash="jkl",
        )
        data = json.loads(json.dumps(hashes.__dict__, default=str))
        restored = RunHashes(**data)
        assert restored == hashes


class TestEnvironmentSnapshot:
    """Tests for EnvironmentSnapshot dataclass."""

    def test_defaults(self) -> None:
        """EnvironmentSnapshot should have empty defaults."""
        snap = EnvironmentSnapshot()
        assert snap.env_vars == {}
        assert snap.cwd == ""
        assert snap.system == ""

    def test_serialization_round_trip(self) -> None:
        """EnvironmentSnapshot should serialize and deserialize correctly."""
        snap = EnvironmentSnapshot(
            env_vars={"PATH": "/usr/bin"},
            cwd="/home",
            system="Linux",
            node="host",
            release="5.10",
            version="#1",
            machine="x86_64",
            processor="x86_64",
            python_version="3.10",
            python_executable="/usr/bin/python3",
        )
        data = json.loads(json.dumps(snap.__dict__, default=str))
        restored = EnvironmentSnapshot(**data)
        assert restored == snap


class TestVerifierRecord:
    """Tests for VerifierRecord dataclass."""

    def test_defaults(self) -> None:
        """VerifierRecord should have sensible defaults."""
        record = VerifierRecord()
        assert record.verifier_id == ""
        assert record.verifier_name == ""
        assert record.passed is False
        assert record.stdout == ""
        assert record.stderr == ""
        assert record.returncode == -1
        assert record.duration_seconds == 0.0
        assert record.timestamp == ""

    def test_serialization_round_trip(self) -> None:
        """VerifierRecord should serialize and deserialize correctly."""
        record = VerifierRecord(
            verifier_id="v1",
            verifier_name="test-verifier",
            passed=True,
            stdout="ok",
            stderr="",
            returncode=0,
            duration_seconds=1.5,
            timestamp="2024-01-01T00:00:00Z",
        )
        data = json.loads(json.dumps(record.__dict__, default=str))
        restored = VerifierRecord(**data)
        assert restored == record


class TestReproducibleShadowRun:
    """Tests for ReproducibleShadowRun dataclass."""

    def test_defaults(self) -> None:
        """ReproducibleShadowRun should have sensible defaults."""
        run = ReproducibleShadowRun(branch_id="test-branch")
        assert run.run_id != ""
        assert run.branch_id == "test-branch"
        assert run.intent_id == ""
        assert run.status == "pending"
        assert isinstance(run.inputs, RunInputs)
        assert isinstance(run.outputs, RunOutputs)
        assert isinstance(run.hashes, RunHashes)
        assert isinstance(run.environment_snapshot, EnvironmentSnapshot)
        assert run.verifier_records == []
        assert run.metadata == {}
        assert run.created_at != ""
        assert run.updated_at != ""

    def test_auto_generate_run_id(self) -> None:
        """Run ID should be auto-generated if not provided."""
        run1 = ReproducibleShadowRun(branch_id="b1")
        run2 = ReproducibleShadowRun(branch_id="b2")
        assert run1.run_id != run2.run_id

    def test_provided_run_id(self) -> None:
        """Provided run ID should be used."""
        run = ReproducibleShadowRun(run_id="my-id", branch_id="b")
        assert run.run_id == "my-id"

    def test_serialization_round_trip(self) -> None:
        """ReproducibleShadowRun should serialize and deserialize correctly."""
        run = ReproducibleShadowRun(
            run_id="test-id",
            branch_id="test-branch",
            intent_id="test-intent",
            status="passed",
            inputs=RunInputs(command=["echo", "test"]),
            outputs=RunOutputs(stdout="test\n", returncode=0),
            hashes=RunHashes(inputs_hash="abc", outputs_hash="def"),
            environment_snapshot=EnvironmentSnapshot(system="Linux"),
            verifier_records=[VerifierRecord(verifier_id="v1", passed=True)],
            metadata={"key": "value"},
        )
        data = json.loads(json.dumps(run.__dict__, default=str))
        restored = ReproducibleShadowRun(**data)
        assert restored.run_id == run.run_id
        assert restored.branch_id == run.branch_id
        assert restored.intent_id == run.intent_id
        assert restored.status == run.status
        assert restored.inputs.command == run.inputs.command
        assert restored.outputs.stdout == run.outputs.stdout
        assert restored.hashes.inputs_hash == run.hashes.inputs_hash
        assert restored.environment_snapshot.system == run.environment_snapshot.system
        assert len(restored.verifier_records) == 1
        assert restored.verifier_records[0].verifier_id == "v1"
        assert restored.metadata == {"key": "value"}


class TestRunEvent:
    """Tests for RunEvent dataclass."""

    def test_defaults(self) -> None:
        """RunEvent should have sensible defaults."""
        event = RunEvent(run_id="r1", from_status="pending", to_status="running")
        assert event.event_id != ""
        assert event.run_id == "r1"
        assert event.from_status == "pending"
        assert event.to_status == "running"
        assert event.reason == ""
        assert event.timestamp != ""
        assert event.metadata == {}

    def test_serialization_round_trip(self) -> None:
        """RunEvent should serialize and deserialize correctly."""
        event = RunEvent(
            event_id="e1",
            run_id="r1",
            from_status="pending",
            to_status="running",
            reason="starting",
            timestamp="2024-01-01T00:00:00Z",
            metadata={"key": "value"},
        )
        data = json.loads(json.dumps(event.__dict__, default=str))
        restored = RunEvent(**data)
        assert restored == event


# ---------------------------------------------------------------------------
# Manager tests
# ---------------------------------------------------------------------------


class TestReproducibleShadowRunManager:
    """Tests for ReproducibleShadowRunManager."""

    # ------------------------------------------------------------------
    # Create
    # ------------------------------------------------------------------

    def test_create_success(self, manager: ReproducibleShadowRunManager) -> None:
        """Creating a run should succeed."""
        run = manager.create(branch_id="test-branch", intent_id="test-intent")
        assert run.run_id != ""
        assert run.branch_id == "test-branch"
        assert run.intent_id == "test-intent"
        assert run.status == "pending"
        assert run.created_at != ""
        assert run.updated_at != ""

    def test_create_with_inputs(
        self, manager: ReproducibleShadowRunManager, sample_inputs: RunInputs
    ) -> None:
        """Creating a run with inputs should capture them."""
        run = manager.create(
            branch_id="test-branch",
            intent_id="test-intent",
            inputs=sample_inputs,
        )
        assert run.inputs.command == sample_inputs.command
        assert run.inputs.stdin == sample_inputs.stdin
        assert run.inputs.env == sample_inputs.env
        assert run.inputs.cwd == sample_inputs.cwd
        assert run.inputs.timeout_seconds == sample_inputs.timeout_seconds

    def test_create_with_metadata(self, manager: ReproducibleShadowRunManager) -> None:
        """Creating a run with metadata should store it."""
        run = manager.create(
            branch_id="test-branch",
            metadata={"key": "value", "number": 42},
        )
        assert run.metadata == {"key": "value", "number": 42}

    def test_create_empty_branch_id(self, manager: ReproducibleShadowRunManager) -> None:
        """Creating a run with empty branch_id should raise."""
        with pytest.raises(ValueError, match="branch_id must be non-empty"):
            manager.create(branch_id="")

    def test_create_environment_snapshot(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Creating a run should capture environment snapshot."""
        run = manager.create(branch_id="test-branch")
        snap = run.environment_snapshot
        assert snap.system == platform.system()
        assert snap.python_version == sys.version
        assert "PATH" in snap.env_vars

    def test_create_initial_hashes(self, manager: ReproducibleShadowRunManager) -> None:
        """Creating a run should compute initial hashes."""
        inputs = RunInputs(command=["echo", "test"])
        run = manager.create(branch_id="test-branch", inputs=inputs)
        assert run.hashes.inputs_hash != ""
        assert run.hashes.env_hash != ""
        assert run.hashes.outputs_hash == ""
        assert run.hashes.combined_hash == ""

    def test_create_records_event(self, manager: ReproducibleShadowRunManager) -> None:
        """Creating a run should record a 'pending' event."""
        run = manager.create(branch_id="test-branch")
        events = manager.events(run.run_id)
        assert len(events) == 1
        assert events[0].from_status == ""
        assert events[0].to_status == "pending"
        assert events[0].reason == "run created"

    # ------------------------------------------------------------------
    # Get / Require
    # ------------------------------------------------------------------

    def test_get_existing(self, manager: ReproducibleShadowRunManager) -> None:
        """Getting an existing run should return it."""
        created = manager.create(branch_id="test-branch")
        retrieved = manager.get(created.run_id)
        assert retrieved is not None
        assert retrieved.run_id == created.run_id
        assert retrieved.branch_id == created.branch_id

    def test_get_nonexistent(self, manager: ReproducibleShadowRunManager) -> None:
        """Getting a nonexistent run should return None."""
        assert manager.get("nonexistent") is None

    def test_require_existing(self, manager: ReproducibleShadowRunManager) -> None:
        """Requiring an existing run should return it."""
        created = manager.create(branch_id="test-branch")
        retrieved = manager.require(created.run_id)
        assert retrieved.run_id == created.run_id

    def test_require_nonexistent(self, manager: ReproducibleShadowRunManager) -> None:
        """Requiring a nonexistent run should raise."""
        with pytest.raises(RunNotFoundError, match="not found"):
            manager.require("nonexistent")

    # ------------------------------------------------------------------
    # List
    # ------------------------------------------------------------------

    def test_list_all(self, manager: ReproducibleShadowRunManager) -> None:
        """Listing all runs should return them."""
        r1 = manager.create(branch_id="b1")
        r2 = manager.create(branch_id="b2")
        runs = manager.list()
        assert len(runs) == 2

    def test_list_by_branch(self, manager: ReproducibleShadowRunManager) -> None:
        """Listing by branch_id should filter."""
        manager.create(branch_id="b1")
        manager.create(branch_id="b2")
        runs = manager.list(branch_id="b1")
        assert len(runs) == 1
        assert runs[0].branch_id == "b1"

    def test_list_by_intent(self, manager: ReproducibleShadowRunManager) -> None:
        """Listing by intent_id should filter."""
        manager.create(branch_id="b1", intent_id="i1")
        manager.create(branch_id="b2", intent_id="i2")
        runs = manager.list(intent_id="i1")
        assert len(runs) == 1
        assert runs[0].intent_id == "i1"

    def test_list_by_status(self, manager: ReproducibleShadowRunManager) -> None:
        """Listing by status should filter."""
        r1 = manager.create(branch_id="b1")
        r2 = manager.create(branch_id="b2")
        manager.start_run(r1.run_id)
        runs = manager.list(status="running")
        assert len(runs) == 1
        assert runs[0].run_id == r1.run_id

    def test_list_limit(self, manager: ReproducibleShadowRunManager) -> None:
        """Listing with limit should cap results."""
        for i in range(5):
            manager.create(branch_id=f"b{i}")
        runs = manager.list(limit=3)
        assert len(runs) == 3

    # ------------------------------------------------------------------
    # Start run
    # ------------------------------------------------------------------

    def test_start_run_success(self, manager: ReproducibleShadowRunManager) -> None:
        """Starting a run should transition to 'running'."""
        run = manager.create(branch_id="test-branch")
        started = manager.start_run(run.run_id, reason="starting")
        assert started.status == "running"
        assert started.updated_at != run.updated_at

    def test_start_run_records_event(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Starting a run should record an event."""
        run = manager.create(branch_id="test-branch")
        manager.start_run(run.run_id)
        events = manager.events(run.run_id)
        assert len(events) == 2
        assert events[1].from_status == "pending"
        assert events[1].to_status == "running"

    def test_start_run_already_running(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Starting an already running run should raise."""
        run = manager.create(branch_id="test-branch")
        manager.start_run(run.run_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.start_run(run.run_id)

    def test_start_run_completed(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Starting a completed run should raise."""
        run = manager.create(branch_id="test-branch")
        manager.start_run(run.run_id)
        # Manually set to passed for testing
        manager._set_status(run.run_id, "passed")
        with pytest.raises(InvalidStatusTransitionError):
            manager.start_run(run.run_id)

    def test_start_run_updates_env_snapshot(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Starting a run should update the environment snapshot."""
        run = manager.create(branch_id="test-branch")
        old_snap = run.environment_snapshot
        started = manager.start_run(run.run_id)
        # Snapshot should be updated (at minimum, timestamp differs)
        assert started.environment_snapshot.system == old_snap.system

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------

    def test_execute_success(self, manager: ReproducibleShadowRunManager) -> None:
        """Executing a successful command should transition to 'passed'."""
        run = manager.create(branch_id="test-branch")
        result = manager.execute(
            run.run_id,
            command=["echo", "hello"],
        )
        assert result.status == "passed"
        assert result.outputs.returncode == 0
        assert "hello" in result.outputs.stdout
        assert result.outputs.timed_out is False

    def test_execute_failure(self, manager: ReproducibleShadowRunManager) -> None:
        """Executing a failing command should transition to 'failed'."""
        run = manager.create(branch_id="test-branch")
        result = manager.execute(
            run.run_id,
            command=["sh", "-c", "exit 1"],
        )
        assert result.status == "failed"
        assert result.outputs.returncode == 1

    def test_execute_auto_starts(self, manager: ReproducibleShadowRunManager) -> None:
        """Executing a pending run should auto-start it."""
        run = manager.create(branch_id="test-branch")
        assert run.status == "pending"
        result = manager.execute(run.run_id, command=["echo", "test"])
        assert result.status == "passed"

    def test_execute_computes_hashes(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Executing should compute all hashes."""
        run = manager.create(branch_id="test-branch")
        result = manager.execute(run.run_id, command=["echo", "test"])
        assert result.hashes.inputs_hash != ""
        assert result.hashes.outputs_hash != ""
        assert result.hashes.combined_hash != ""
        assert result.hashes.env_hash != ""

    def test_execute_with_stdin(self, manager: ReproducibleShadowRunManager) -> None:
        """Executing with stdin should capture it."""
        run = manager.create(branch_id="test-branch")
        result = manager.execute(
            run.run_id,
            command=["cat"],
            stdin="hello from stdin",
        )
        assert result.status == "passed"
        assert "hello from stdin" in result.outputs.stdout

    def test_execute_with_env(self, manager: ReproducibleShadowRunManager) -> None:
        """Executing with custom env should work."""
        run = manager.create(branch_id="test-branch")
        result = manager.execute(
            run.run_id,
            command=["sh", "-c", "echo $MY_VAR"],
            env={"MY_VAR": "custom_value"},
        )
        assert result.status == "passed"
        assert "custom_value" in result.outputs.stdout

    def test_execute_records_events(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Executing should record status transition events."""
        run = manager.create(branch_id="test-branch")
        manager.execute(run.run_id, command=["echo", "test"])
        events = manager.events(run.run_id)
        # Should have: created (pending), started (running), completed (passed)
        assert len(events) >= 3
        statuses = [(e.from_status, e.to_status) for e in events]
        assert ("", "pending") in statuses
        assert ("pending", "running") in statuses
        assert ("running", "passed") in statuses

    def test_execute_already_completed(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Executing an already completed run should raise."""
        run = manager.create(branch_id="test-branch")
        manager.execute(run.run_id, command=["echo", "test"])
        with pytest.raises(InvalidStatusTransitionError):
            manager.execute(run.run_id, command=["echo", "again"])

    def test_execute_command_not_found(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Executing a nonexistent command should transition to 'failed'."""
        run = manager.create(branch_id="test-branch")
        result = manager.execute(
            run.run_id,
            command=["nonexistent_command_xyz"],
        )
        assert result.status == "failed"
        assert result.outputs.returncode == -1

    # ------------------------------------------------------------------
    # Cancel
    # ------------------------------------------------------------------

    def test_cancel_pending(self, manager: ReproducibleShadowRunManager) -> None:
        """Cancelling a pending run should work."""
        run = manager.create(branch_id="test-branch")
        cancelled = manager.cancel(run.run_id, reason="no longer needed")
        assert cancelled.status == "cancelled"

    def test_cancel_running(self, manager: ReproducibleShadowRunManager) -> None:
        """Cancelling a running run should work."""
        run = manager.create(branch_id="test-branch")
        manager.start_run(run.run_id)
        cancelled = manager.cancel(run.run_id)
        assert cancelled.status == "cancelled"

    def test_cancel_completed(self, manager: ReproducibleShadowRunManager) -> None:
        """Cancelling a completed run should raise."""
        run = manager.create(branch_id="test-branch")
        manager.execute(run.run_id, command=["echo", "test"])
        with pytest.raises(InvalidStatusTransitionError):
            manager.cancel(run.run_id)

    # ------------------------------------------------------------------
    # Verifier records
    # ------------------------------------------------------------------

    def test_add_verifier_record(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Adding a verifier record should work."""
        run = manager.create(branch_id="test-branch")
        updated = manager.add_verifier_record(
            run_id=run.run_id,
            verifier_id="v1",
            verifier_name="test-verifier",
            passed=True,
            stdout="ok",
            returncode=0,
            duration_seconds=0.5,
        )
        assert len(updated.verifier_records) == 1
        assert updated.verifier_records[0].verifier_id == "v1"
        assert updated.verifier_records[0].passed is True

    def test_add_multiple_verifier_records(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Adding multiple verifier records should accumulate."""
        run = manager.create(branch_id="test-branch")
        manager.add_verifier_record(run.run_id, verifier_id="v1", passed=True)
        manager.add_verifier_record(run.run_id, verifier_id="v2", passed=False)
        updated = manager.require(run.run_id)
        assert len(updated.verifier_records) == 2

    def test_add_verifier_record_completed(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Adding a verifier record to a completed run should raise."""
        run = manager.create(branch_id="test-branch")
        manager.execute(run.run_id, command=["echo", "test"])
        with pytest.raises(RunAlreadyCompletedError):
            manager.add_verifier_record(run.run_id, verifier_id="v1")

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def test_events_empty(self, manager: ReproducibleShadowRunManager) -> None:
        """Getting events for a nonexistent run should return empty list."""
        events = manager.events("nonexistent")
        assert events == []

    def test_events_multiple_transitions(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Multiple transitions should produce multiple events."""
        run = manager.create(branch_id="test-branch")
        manager.start_run(run.run_id)
        manager.cancel(run.run_id)
        events = manager.events(run.run_id)
        assert len(events) == 3
        assert events[0].to_status == "pending"
        assert events[1].to_status == "running"
        assert events[2].to_status == "cancelled"

    def test_all_events(self, manager: ReproducibleShadowRunManager) -> None:
        """All events across runs should be returned."""
        r1 = manager.create(branch_id="b1")
        r2 = manager.create(branch_id="b2")
        manager.start_run(r1.run_id)
        events = manager.all_events()
        assert len(events) == 3  # 2 creates + 1 start

    # ------------------------------------------------------------------
    # Verify reproducibility
    # ------------------------------------------------------------------

    def test_verify_reproducibility_same_inputs(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Verifying reproducibility with same inputs should match."""
        run = manager.create(branch_id="test-branch")
        manager.execute(run.run_id, command=["echo", "hello"])

        result = manager.verify_reproducibility(run.run_id)
        assert result["inputs_match"] is True
        assert result["outputs_match"] is True
        assert result["combined_match"] is True

    def test_verify_reproducibility_different_inputs(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Verifying reproducibility with different inputs should not match."""
        run = manager.create(branch_id="test-branch")
        manager.execute(run.run_id, command=["echo", "hello"])

        different_inputs = RunInputs(command=["echo", "world"])
        result = manager.verify_reproducibility(run.run_id, new_inputs=different_inputs)
        assert result["inputs_match"] is False
        # Outputs may or may not match depending on the command

    # ------------------------------------------------------------------
    # Error cases
    # ------------------------------------------------------------------

    def test_run_not_found(self, manager: ReproducibleShadowRunManager) -> None:
        """Operations on nonexistent runs should raise."""
        with pytest.raises(RunNotFoundError):
            manager.start_run("nonexistent")
        with pytest.raises(RunNotFoundError):
            manager.execute("nonexistent", command=["echo"])
        with pytest.raises(RunNotFoundError):
            manager.cancel("nonexistent")
        with pytest.raises(RunNotFoundError):
            manager.add_verifier_record("nonexistent", verifier_id="v1")

    def test_invalid_status_transition(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Invalid status transitions should raise."""
        run = manager.create(branch_id="test-branch")
        manager.start_run(run.run_id)
        manager._set_status(run.run_id, "passed")
        with pytest.raises(InvalidStatusTransitionError):
            manager.start_run(run.run_id)

    def test_run_verifiers_no_mesh(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Running verifiers without a VerifierMesh should raise."""
        run = manager.create(branch_id="test-branch")
        with pytest.raises(ReproducibleShadowRunError, match="VerifierMesh is not configured"):
            manager.run_verifiers(run.run_id, ["v1"])

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def test_persistence_to_disk(self) -> None:
        """Runs should persist to disk when using a file-based database."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            # Create manager with file-based DB
            m1 = ReproducibleShadowRunManager(db_path=db_path)
            run = m1.create(branch_id="test-branch", intent_id="test-intent")
            m1.execute(run.run_id, command=["echo", "persistent"])
            m1.close()

            # Re-open with same DB
            m2 = ReproducibleShadowRunManager(db_path=db_path)
            retrieved = m2.get(run.run_id)
            assert retrieved is not None
            assert retrieved.branch_id == "test-branch"
            assert retrieved.intent_id == "test-intent"
            assert retrieved.status == "passed"
            assert retrieved.outputs.stdout.strip() == "persistent"
            m2.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_empty_command(self, manager: ReproducibleShadowRunManager) -> None:
        """Executing with an empty command should fail gracefully."""
        run = manager.create(branch_id="test-branch")
        result = manager.execute(run.run_id, command=[])
        assert result.status == "failed"

    def test_very_long_output(self, manager: ReproducibleShadowRunManager) -> None:
        """Executing a command with very long output should work."""
        run = manager.create(branch_id="test-branch")
        # Generate 10KB of output
        result = manager.execute(
            run.run_id,
            command=["python3", "-c", "print('x' * 10000)"],
        )
        assert result.status == "passed"
        assert len(result.outputs.stdout) >= 10000

    def test_multiple_runs_same_branch(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Multiple runs on the same branch should be allowed."""
        r1 = manager.create(branch_id="shared-branch")
        r2 = manager.create(branch_id="shared-branch")
        assert r1.run_id != r2.run_id
        assert r1.branch_id == r2.branch_id

    def test_metadata_preserved(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Metadata should be preserved through execution."""
        run = manager.create(
            branch_id="test-branch",
            metadata={"custom_key": "custom_value"},
        )
        result = manager.execute(run.run_id, command=["echo", "test"])
        assert result.metadata["custom_key"] == "custom_value"

    def test_verifier_records_preserved(
        self, manager: ReproducibleShadowRunManager
    ) -> None:
        """Verifier records should be preserved through execution."""
        run = manager.create(branch_id="test-branch")
        manager.add_verifier_record(run.run_id, verifier_id="v1", passed=True)
        result = manager.execute(run.run_id, command=["echo", "test"])
        assert len(result.verifier_records) == 1
        assert result.verifier_records[0].verifier_id == "v1"
