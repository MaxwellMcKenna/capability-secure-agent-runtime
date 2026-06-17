"""
Reproducible shadow runs: capture inputs, environment, command, outputs, hashes,
and verifier records for deterministic replay and verification.

Provides a narrow module that integrates with ShadowWorld, VerifierMesh, and
CommitProtocol to create fully reproducible shadow runs. Every run captures:
- Inputs (command, argv, stdin, env)
- Environment snapshot (env vars, cwd, system info)
- Outputs (stdout, stderr, returncode)
- Hashes (SHA-256 of inputs, outputs, combined)
- Verifier records (which verifiers ran, their results)

State transitions are explicitly modeled so that later waves can inspect,
replay, or verify them.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_RUN_STATUSES = frozenset({
    "pending",
    "running",
    "passed",
    "failed",
    "timed_out",
    "cancelled",
})

DEFAULT_TIMEOUT_SECONDS = 300

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReproducibleShadowRunError(Exception):
    """Base exception for reproducible shadow run errors."""
    pass


class RunNotFoundError(ReproducibleShadowRunError):
    """Raised when a run record is not found."""
    pass


class InvalidStatusTransitionError(ReproducibleShadowRunError):
    """Raised when an invalid status transition is attempted."""
    pass


class RunAlreadyCompletedError(ReproducibleShadowRunError):
    """Raised when trying to modify a completed run."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RunInputs:
    """Captured inputs for a reproducible shadow run."""
    command: list[str] = field(default_factory=list)
    stdin: str = ""
    env: dict[str, str] = field(default_factory=dict)
    cwd: str = ""
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS


@dataclass
class RunOutputs:
    """Captured outputs from a reproducible shadow run."""
    stdout: str = ""
    stderr: str = ""
    returncode: int = -1
    timed_out: bool = False


@dataclass
class RunHashes:
    """SHA-256 hashes for a reproducible shadow run."""
    inputs_hash: str = ""
    outputs_hash: str = ""
    combined_hash: str = ""
    env_hash: str = ""


@dataclass
class EnvironmentSnapshot:
    """Snapshot of the environment at run time."""
    env_vars: dict[str, str] = field(default_factory=dict)
    cwd: str = ""
    system: str = ""
    node: str = ""
    release: str = ""
    version: str = ""
    machine: str = ""
    processor: str = ""
    python_version: str = ""
    python_executable: str = ""


@dataclass
class VerifierRecord:
    """Record of a verifier execution during a shadow run."""
    verifier_id: str = ""
    verifier_name: str = ""
    passed: bool = False
    stdout: str = ""
    stderr: str = ""
    returncode: int = -1
    duration_seconds: float = 0.0
    timestamp: str = ""


@dataclass
class ReproducibleShadowRun:
    """Complete record of a reproducible shadow run."""
    run_id: str = ""
    branch_id: str = ""
    intent_id: str = ""
    status: str = "pending"
    inputs: RunInputs = field(default_factory=RunInputs)
    outputs: RunOutputs = field(default_factory=RunOutputs)
    hashes: RunHashes = field(default_factory=RunHashes)
    environment_snapshot: EnvironmentSnapshot = field(default_factory=EnvironmentSnapshot)
    verifier_records: list[VerifierRecord] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class RunEvent:
    """A state transition event in a run's lifecycle."""
    event_id: str = ""
    run_id: str = ""
    from_status: str = ""
    to_status: str = ""
    reason: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"running", "cancelled"}),
    "running": frozenset({"passed", "failed", "timed_out", "cancelled"}),
    "passed": frozenset(),
    "failed": frozenset(),
    "timed_out": frozenset(),
    "cancelled": frozenset(),
}


def _validate_status_transition(from_status: str, to_status: str) -> None:
    """Validate status transitions for run records."""
    if from_status not in VALID_RUN_STATUSES:
        raise InvalidStatusTransitionError(
            f"Unknown status '{from_status}'"
        )
    if to_status not in VALID_RUN_STATUSES:
        raise InvalidStatusTransitionError(
            f"Unknown status '{to_status}'"
        )
    allowed = _VALID_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError(
            f"Cannot transition from '{from_status}' to '{to_status}'. "
            f"Allowed transitions from '{from_status}': {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _sha256(data: str) -> str:
    """Compute SHA-256 hex digest of a string."""
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _compute_inputs_hash(inputs: RunInputs) -> str:
    """Compute SHA-256 hash of run inputs."""
    raw = json.dumps(asdict(inputs), sort_keys=True, default=str)
    return _sha256(raw)


def _compute_outputs_hash(outputs: RunOutputs) -> str:
    """Compute SHA-256 hash of run outputs."""
    raw = json.dumps(asdict(outputs), sort_keys=True, default=str)
    return _sha256(raw)


def _compute_env_hash(env: dict[str, str]) -> str:
    """Compute SHA-256 hash of environment variables."""
    raw = json.dumps(env, sort_keys=True, default=str)
    return _sha256(raw)


def _compute_combined_hash(inputs_hash: str, outputs_hash: str) -> str:
    """Compute SHA-256 hash of combined inputs and outputs hashes."""
    return _sha256(inputs_hash + outputs_hash)


def _snapshot_environment() -> EnvironmentSnapshot:
    """Capture a snapshot of the current environment."""
    return EnvironmentSnapshot(
        env_vars=dict(os.environ),
        cwd=str(Path.cwd()),
        system=platform.system(),
        node=platform.node(),
        release=platform.release(),
        version=platform.version(),
        machine=platform.machine(),
        processor=platform.processor(),
        python_version=sys.version,
        python_executable=sys.executable,
    )


# ---------------------------------------------------------------------------
# ReproducibleShadowRunManager
# ---------------------------------------------------------------------------


class ReproducibleShadowRunManager:
    """
    Manages reproducible shadow runs with full capture of inputs, environment,
    command, outputs, hashes, and verifier records.

    Integrates with ShadowWorld for branch execution and VerifierMesh for
    verifier execution. All state transitions are explicitly recorded as events.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        shadow_world: Any = None,
        verifier_mesh: Any = None,
    ) -> None:
        """
        Initialize the ReproducibleShadowRunManager.

        Args:
            db_path: Path to SQLite database for persistence.
            shadow_world: Optional ShadowWorld instance for branch management.
            verifier_mesh: Optional VerifierMesh instance for verifier execution.
        """
        self._db_path = str(db_path)
        self._shadow_world = shadow_world
        self._verifier_mesh = verifier_mesh
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS reproducible_shadow_runs (
                run_id TEXT PRIMARY KEY,
                branch_id TEXT NOT NULL,
                intent_id TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                inputs TEXT NOT NULL DEFAULT '{}',
                outputs TEXT NOT NULL DEFAULT '{}',
                hashes TEXT NOT NULL DEFAULT '{}',
                environment_snapshot TEXT NOT NULL DEFAULT '{}',
                verifier_records TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS run_events (
                event_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (run_id) REFERENCES reproducible_shadow_runs(run_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_runs_branch
            ON reproducible_shadow_runs(branch_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_runs_status
            ON reproducible_shadow_runs(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_runs_intent
            ON reproducible_shadow_runs(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_run_events_run
            ON run_events(run_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def _row_to_run(self, row: sqlite3.Row) -> ReproducibleShadowRun:
        inputs_data = json.loads(row["inputs"])
        outputs_data = json.loads(row["outputs"])
        hashes_data = json.loads(row["hashes"])
        env_snapshot_data = json.loads(row["environment_snapshot"])
        verifier_records_data = json.loads(row["verifier_records"])

        return ReproducibleShadowRun(
            run_id=row["run_id"],
            branch_id=row["branch_id"],
            intent_id=row["intent_id"],
            status=row["status"],
            inputs=RunInputs(**inputs_data),
            outputs=RunOutputs(**outputs_data),
            hashes=RunHashes(**hashes_data),
            environment_snapshot=EnvironmentSnapshot(**env_snapshot_data),
            verifier_records=[VerifierRecord(**vr) for vr in verifier_records_data],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_event(self, row: sqlite3.Row) -> RunEvent:
        return RunEvent(
            event_id=row["event_id"],
            run_id=row["run_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        run_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> RunEvent:
        event = RunEvent(
            run_id=run_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO run_events
               (event_id, run_id, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.run_id,
                event.from_status,
                event.to_status,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return event

    def _set_status(
        self,
        run_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ReproducibleShadowRun:
        """Internal: set status and record event."""
        run = self.require(run_id)
        _validate_status_transition(run.status, new_status)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE reproducible_shadow_runs SET status = ?, updated_at = ? WHERE run_id = ?",
            (new_status, now, run_id),
        )
        self._conn.commit()

        self._record_event(
            run_id=run_id,
            from_status=run.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        run.status = new_status
        run.updated_at = now
        return run

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create(
        self,
        branch_id: str,
        intent_id: str = "",
        inputs: Optional[RunInputs] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ReproducibleShadowRun:
        """Create a new reproducible shadow run record.

        Args:
            branch_id: The shadow branch ID.
            intent_id: Optional intent ID.
            inputs: Optional RunInputs. If not provided, uses defaults.
            metadata: Optional metadata dict.

        Returns:
            The created ReproducibleShadowRun in 'pending' status.
        """
        if not branch_id:
            raise ValueError("branch_id must be non-empty")

        run_inputs = inputs or RunInputs()
        env_snapshot = _snapshot_environment()
        run_hashes = RunHashes(
            inputs_hash=_compute_inputs_hash(run_inputs),
            env_hash=_compute_env_hash(env_snapshot.env_vars),
        )

        run = ReproducibleShadowRun(
            branch_id=branch_id,
            intent_id=intent_id,
            status="pending",
            inputs=run_inputs,
            hashes=run_hashes,
            environment_snapshot=env_snapshot,
            metadata=metadata or {},
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO reproducible_shadow_runs
               (run_id, branch_id, intent_id, status, inputs, outputs, hashes,
                environment_snapshot, verifier_records, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run.run_id,
                run.branch_id,
                run.intent_id,
                run.status,
                json.dumps(asdict(run.inputs), default=str),
                json.dumps(asdict(run.outputs), default=str),
                json.dumps(asdict(run.hashes), default=str),
                json.dumps(asdict(run.environment_snapshot), default=str),
                json.dumps([asdict(vr) for vr in run.verifier_records], default=str),
                json.dumps(run.metadata, sort_keys=True),
                run.created_at,
                run.updated_at,
            ),
        )
        self._conn.commit()

        self._record_event(
            run_id=run.run_id,
            from_status="",
            to_status="pending",
            reason="run created",
        )

        return run

    def get(self, run_id: str) -> Optional[ReproducibleShadowRun]:
        """Retrieve a run record by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM reproducible_shadow_runs WHERE run_id = ?",
            (run_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_run(row)

    def require(self, run_id: str) -> ReproducibleShadowRun:
        """Retrieve a run record or raise RunNotFoundError."""
        run = self.get(run_id)
        if run is None:
            raise RunNotFoundError(f"Run '{run_id}' not found")
        return run

    def list(
        self,
        branch_id: Optional[str] = None,
        intent_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> list[ReproducibleShadowRun]:
        """List run records with optional filters."""
        query = "SELECT * FROM reproducible_shadow_runs WHERE 1=1"
        params: list[Any] = []
        if branch_id is not None:
            query += " AND branch_id = ?"
            params.append(branch_id)
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_run(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Run execution
    # ------------------------------------------------------------------

    def start_run(
        self,
        run_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ReproducibleShadowRun:
        """Transition from 'pending' to 'running'.

        Captures the environment snapshot at start time.
        """
        with self._conn:
            run = self.require(run_id)
            if run.status != "pending":
                raise InvalidStatusTransitionError(
                    f"Cannot start run '{run_id}' with status '{run.status}'"
                )

            # Update environment snapshot at start time
            env_snapshot = _snapshot_environment()
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE reproducible_shadow_runs SET environment_snapshot = ? WHERE run_id = ?",
                (json.dumps(asdict(env_snapshot), default=str), run_id),
            )
            self._conn.commit()
            run.environment_snapshot = env_snapshot

            return self._set_status(
                run_id, "running", reason=reason, metadata=metadata
            )

    def execute(
        self,
        run_id: str,
        command: Optional[list[str]] = None,
        stdin: str = "",
        timeout: Optional[float] = None,
        env: Optional[dict[str, str]] = None,
        cwd: Optional[str] = None,
    ) -> ReproducibleShadowRun:
        """Execute a command in the shadow branch and capture outputs.

        This method:
        1. Transitions the run to 'running' (if pending)
        2. Updates inputs with the provided command/env/stdin/cwd
        3. Executes the command via subprocess in the branch directory
        4. Captures stdout, stderr, returncode
        5. Computes hashes of inputs and outputs
        6. Transitions to 'passed', 'failed', or 'timed_out'

        Args:
            run_id: The run ID to execute.
            command: The command to run (list of args). If None, uses stored inputs.
            stdin: Optional stdin string.
            timeout: Optional timeout in seconds. If None, uses stored timeout.
            env: Optional environment overrides.
            cwd: Optional working directory override.

        Returns:
            The updated ReproducibleShadowRun with outputs and hashes.
        """
        with self._conn:
            run = self.require(run_id)

            # If pending, start the run
            if run.status == "pending":
                run = self.start_run(run_id, reason="executing command")

            if run.status != "running":
                raise InvalidStatusTransitionError(
                    f"Cannot execute run '{run_id}' with status '{run.status}'"
                )

            # Update inputs if provided
            if command is not None:
                run.inputs.command = command
            if stdin:
                run.inputs.stdin = stdin
            if timeout is not None:
                run.inputs.timeout_seconds = timeout
            if env is not None:
                run.inputs.env.update(env)
            if cwd is not None:
                run.inputs.cwd = cwd

            # Determine working directory
            if self._shadow_world is not None:
                try:
                    branch_root = Path(self._shadow_world._get_branch_root(run.branch_id))
                except KeyError:
                    branch_root = Path.cwd()
            else:
                branch_root = Path(run.inputs.cwd) if run.inputs.cwd else Path.cwd()

            # Build environment
            cmd_env = dict(os.environ)
            cmd_env.update(run.inputs.env)

            # Execute command
            start_time = time.monotonic()
            timed_out = False
            stdout = ""
            stderr = ""
            returncode = -1

            try:
                proc = subprocess.Popen(
                    run.inputs.command,
                    cwd=str(branch_root),
                    env=cmd_env,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    shell=False,
                )
                stdout, stderr = proc.communicate(
                    input=run.inputs.stdin,
                    timeout=run.inputs.timeout_seconds,
                )
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                proc.kill()
                stdout, stderr = proc.communicate()
                timed_out = True
                returncode = -1
            except FileNotFoundError:
                stderr = f"Command not found: {run.inputs.command[0] if run.inputs.command else ''}"
                returncode = -1
            except Exception as e:
                stderr = str(e)
                returncode = -1

            duration = time.monotonic() - start_time

            # Update outputs
            run.outputs = RunOutputs(
                stdout=stdout,
                stderr=stderr,
                returncode=returncode,
                timed_out=timed_out,
            )

            # Compute hashes
            run.hashes.inputs_hash = _compute_inputs_hash(run.inputs)
            run.hashes.outputs_hash = _compute_outputs_hash(run.outputs)
            run.hashes.combined_hash = _compute_combined_hash(
                run.hashes.inputs_hash, run.hashes.outputs_hash
            )
            run.hashes.env_hash = _compute_env_hash(run.inputs.env)

            # Persist outputs and hashes
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE reproducible_shadow_runs
                   SET inputs = ?, outputs = ?, hashes = ?, updated_at = ?
                   WHERE run_id = ?""",
                (
                    json.dumps(asdict(run.inputs), default=str),
                    json.dumps(asdict(run.outputs), default=str),
                    json.dumps(asdict(run.hashes), default=str),
                    _now_iso(),
                    run_id,
                ),
            )
            self._conn.commit()

            # Determine final status
            if timed_out:
                new_status = "timed_out"
                reason = f"Command timed out after {run.inputs.timeout_seconds}s"
            elif returncode == 0:
                new_status = "passed"
                reason = "Command completed successfully"
            else:
                new_status = "failed"
                reason = f"Command failed with returncode {returncode}"

            return self._set_status(
                run_id, new_status, reason=reason,
                metadata={"duration_seconds": duration},
            )

    # ------------------------------------------------------------------
    # Verifier records
    # ------------------------------------------------------------------

    def add_verifier_record(
        self,
        run_id: str,
        verifier_id: str,
        verifier_name: str = "",
        passed: bool = False,
        stdout: str = "",
        stderr: str = "",
        returncode: int = -1,
        duration_seconds: float = 0.0,
    ) -> ReproducibleShadowRun:
        """Add a verifier record to a run.

        Args:
            run_id: The run ID.
            verifier_id: The verifier ID.
            verifier_name: Optional verifier name.
            passed: Whether the verifier passed.
            stdout: Verifier stdout.
            stderr: Verifier stderr.
            returncode: Verifier returncode.
            duration_seconds: Verifier duration.

        Returns:
            The updated ReproducibleShadowRun.

        Raises:
            RunAlreadyCompletedError: If the run is in a terminal state.
        """
        run = self.require(run_id)
        if run.status in ("passed", "failed", "timed_out", "cancelled"):
            raise RunAlreadyCompletedError(
                f"Cannot add verifier record to run '{run_id}' "
                f"with status '{run.status}'"
            )

        record = VerifierRecord(
            verifier_id=verifier_id,
            verifier_name=verifier_name,
            passed=passed,
            stdout=stdout,
            stderr=stderr,
            returncode=returncode,
            duration_seconds=duration_seconds,
            timestamp=_now_iso(),
        )

        run.verifier_records.append(record)

        cur = self._conn.cursor()
        cur.execute(
            "UPDATE reproducible_shadow_runs SET verifier_records = ?, updated_at = ? WHERE run_id = ?",
            (
                json.dumps([asdict(vr) for vr in run.verifier_records], default=str),
                _now_iso(),
                run_id,
            ),
        )
        self._conn.commit()
        run.updated_at = _now_iso()

        return run

    def run_verifiers(
        self,
        run_id: str,
        verifier_ids: list[str],
    ) -> ReproducibleShadowRun:
        """Run a list of verifiers and record their results.

        Args:
            run_id: The run ID.
            verifier_ids: List of verifier IDs to run.

        Returns:
            The updated ReproducibleShadowRun with verifier records.

        Raises:
            ReproducibleShadowRunError: If VerifierMesh is not configured.
        """
        if self._verifier_mesh is None:
            raise ReproducibleShadowRunError(
                "VerifierMesh is not configured; cannot run verifiers"
            )

        run = self.require(run_id)

        for verifier_id in verifier_ids:
            try:
                verifier_spec = self._verifier_mesh.require(verifier_id)
                verifier_run = self._verifier_mesh.run(verifier_id)

                self.add_verifier_record(
                    run_id=run_id,
                    verifier_id=verifier_id,
                    verifier_name=verifier_spec.name,
                    passed=verifier_run.passed,
                    stdout=verifier_run.stdout,
                    stderr=verifier_run.stderr,
                    returncode=verifier_run.returncode,
                    duration_seconds=verifier_run.duration,
                )
            except (KeyError, Exception) as e:
                self.add_verifier_record(
                    run_id=run_id,
                    verifier_id=verifier_id,
                    verifier_name="",
                    passed=False,
                    stderr=str(e),
                    returncode=-1,
                )

        return self.require(run_id)

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def cancel(
        self,
        run_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ReproducibleShadowRun:
        """Cancel a run (transition from pending/running to cancelled)."""
        return self._set_status(run_id, "cancelled", reason=reason, metadata=metadata)

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def events(self, run_id: str) -> list[RunEvent]:
        """Return all events for a given run."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM run_events WHERE run_id = ? ORDER BY timestamp ASC",
            (run_id,),
        )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[RunEvent]:
        """Return all run events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM run_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Replay / verification
    # ------------------------------------------------------------------

    def verify_reproducibility(
        self,
        run_id: str,
        new_inputs: Optional[RunInputs] = None,
    ) -> dict[str, Any]:
        """Verify that a run is reproducible by re-executing with the same inputs.

        Args:
            run_id: The run ID to verify.
            new_inputs: Optional new inputs to use. If None, uses stored inputs.

        Returns:
            A dict with:
            - original: the original run record
            - replay: the new run record from re-execution
            - inputs_match: whether inputs hashes match
            - outputs_match: whether outputs hashes match
            - combined_match: whether combined hashes match
        """
        original = self.require(run_id)

        # Create a new run with the same inputs
        replay_inputs = new_inputs or original.inputs
        replay = self.create(
            branch_id=original.branch_id + "_replay",
            intent_id=original.intent_id,
            inputs=replay_inputs,
            metadata={"replay_of": run_id},
        )

        # Execute the replay
        replay = self.execute(
            replay.run_id,
            command=replay_inputs.command,
            stdin=replay_inputs.stdin,
            timeout=replay_inputs.timeout_seconds,
            env=replay_inputs.env,
            cwd=replay_inputs.cwd,
        )

        # Compare hashes
        inputs_match = replay.hashes.inputs_hash == original.hashes.inputs_hash
        outputs_match = replay.hashes.outputs_hash == original.hashes.outputs_hash
        combined_match = replay.hashes.combined_hash == original.hashes.combined_hash

        return {
            "original": original,
            "replay": replay,
            "inputs_match": inputs_match,
            "outputs_match": outputs_match,
            "combined_match": combined_match,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
