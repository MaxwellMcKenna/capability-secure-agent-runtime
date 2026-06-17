"""
Performance regression gates for AI-native substrate components (DS-208).

Fails builds when core substrate operations regress beyond configured thresholds.
Runs benchmarks via BenchmarkRegistry, compares throughput against stored
baselines, and records explicit state transitions for audit, replay, and
verification.

Authority-bearing operations (setting baselines, updating thresholds) require
capability proofs. All gate results are persisted with full serialisation.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.benchmark_registry import (
    BenchmarkRegistry,
    BenchmarkRunRecord,
    BenchmarkSpec,
    BenchmarkNotFoundError,
    DeniedBenchmarkError,
    _PREDEFINED,
)
from agent_environment_lab.ai_native.performance_benchmarks import BenchmarkResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_GATE_STATES = frozenset({"pending", "evaluating", "passed", "failed", "error"})
DEFAULT_ALLOWED_REGRESSION = 0.10  # 10% regression allowed

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class GateError(Exception):
    """Base exception for regression gate errors."""
    pass


class BaselineNotFoundError(GateError):
    """Raised when a baseline is not found for a benchmark."""
    def __init__(self, benchmark_id: str) -> None:
        self.benchmark_id = benchmark_id
        super().__init__(f"No baseline found for benchmark: {benchmark_id!r}")


class InsufficientAuthorityError(GateError):
    """Raised when a capability proof is insufficient for an authority-bearing operation."""
    def __init__(self, operation: str, reason: str = "") -> None:
        self.operation = operation
        self.reason = reason
        msg = f"Insufficient authority for '{operation}'"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class GateExecutionError(GateError):
    """Raised when a gate evaluation fails due to an internal error."""
    def __init__(self, benchmark_id: str, message: str) -> None:
        self.benchmark_id = benchmark_id
        super().__init__(f"Gate execution failed for '{benchmark_id}': {message}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class GateBaseline:
    """Baseline configuration for a benchmark's regression gate."""
    benchmark_id: str
    baseline_throughput: float  # operations per second
    allowed_regression: float = DEFAULT_ALLOWED_REGRESSION  # fraction (0.0-1.0)
    min_absolute_throughput: float = 0.0  # floor for throughput
    updated_at: str = ""
    updated_by: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def threshold(self) -> float:
        """Compute the minimum acceptable throughput."""
        relative_threshold = self.baseline_throughput * (1.0 - self.allowed_regression)
        return max(relative_threshold, self.min_absolute_throughput)


@dataclass
class GateResult:
    """Result of a single benchmark gate evaluation."""
    benchmark_id: str
    passed: bool
    measured_throughput: float
    baseline_throughput: float
    allowed_regression: float
    threshold: float
    regression_pct: float  # negative if improved, positive if regressed
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GateRun:
    """A complete gate run across multiple benchmarks with state transitions."""
    run_id: str
    state: str = "pending"  # pending, evaluating, passed, failed, error
    benchmark_results: List[GateResult] = field(default_factory=list)
    all_passed: bool = False
    summary: str = ""
    created_at: str = ""
    updated_at: str = ""


@dataclass
class GateEvent:
    """A state transition event for gate runs."""
    event_id: str
    run_id: str
    from_state: str
    to_state: str
    reason: str = ""
    timestamp: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_regression_fraction(value: float) -> None:
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"Allowed regression must be between 0.0 and 1.0, got {value}")


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_GATE_TRANSITIONS: Dict[str, frozenset[str]] = {
    "pending": frozenset({"evaluating"}),
    "evaluating": frozenset({"passed", "failed", "error"}),
    "passed": frozenset(),
    "failed": frozenset(),
    "error": frozenset(),
}


def _validate_gate_transition(from_state: str, to_state: str) -> None:
    allowed = _VALID_GATE_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        raise GateError(
            f"Cannot transition gate run from '{from_state}' to '{to_state}'"
        )


# ---------------------------------------------------------------------------
# PerformanceGate
# ---------------------------------------------------------------------------


class PerformanceGate:
    """
    Regression gate that fails builds when core substrate operations
    regress beyond configured thresholds.

    Integrates with BenchmarkRegistry to run benchmarks, stores baselines
    in SQLite, and records explicit state transitions for auditability.

    Authority-bearing operations (set_baseline, update_baseline, delete_baseline)
    require capability proofs.
    """

    def __init__(
        self,
        benchmark_registry: Optional[BenchmarkRegistry] = None,
        db_path: str = ":memory:",
        required_capability: str = "performance_gate.admin",
    ) -> None:
        self._registry = benchmark_registry or BenchmarkRegistry(db_path=":memory:")
        self._db_path = db_path
        self._required_capability = required_capability
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS gate_baselines (
                benchmark_id TEXT PRIMARY KEY,
                baseline_throughput REAL NOT NULL,
                allowed_regression REAL NOT NULL DEFAULT 0.10,
                min_absolute_throughput REAL NOT NULL DEFAULT 0.0,
                updated_at TEXT NOT NULL,
                updated_by TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS gate_runs (
                run_id TEXT PRIMARY KEY,
                state TEXT NOT NULL DEFAULT 'pending',
                all_passed INTEGER NOT NULL DEFAULT 0,
                summary TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS gate_results (
                result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                benchmark_id TEXT NOT NULL,
                passed INTEGER NOT NULL,
                measured_throughput REAL NOT NULL,
                baseline_throughput REAL NOT NULL,
                allowed_regression REAL NOT NULL,
                threshold REAL NOT NULL,
                regression_pct REAL NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (run_id) REFERENCES gate_runs(run_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS gate_events (
                event_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (run_id) REFERENCES gate_runs(run_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_gate_results_run
            ON gate_results(run_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_gate_results_benchmark
            ON gate_results(benchmark_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_gate_events_run
            ON gate_events(run_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Authority check
    # ------------------------------------------------------------------

    def _check_authority(
        self,
        operation: str,
        capability_proof: Optional[Dict[str, Any]],
    ) -> None:
        """Verify that a capability proof includes the required capability."""
        if capability_proof is None:
            raise InsufficientAuthorityError(operation, "No capability proof provided")
        caps = capability_proof.get("capabilities", [])
        if self._required_capability not in caps:
            raise InsufficientAuthorityError(
                operation,
                f"Proof missing required capability '{self._required_capability}'"
            )

    # ------------------------------------------------------------------
    # Baseline management
    # ------------------------------------------------------------------

    def set_baseline(
        self,
        benchmark_id: str,
        baseline_throughput: float,
        allowed_regression: float = DEFAULT_ALLOWED_REGRESSION,
        min_absolute_throughput: float = 0.0,
        updated_by: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> GateBaseline:
        """
        Set or update a baseline for a benchmark. Requires authority proof.

        Args:
            benchmark_id: The benchmark identifier.
            baseline_throughput: The baseline throughput (ops/sec).
            allowed_regression: Fraction of regression allowed (0.0-1.0).
            min_absolute_throughput: Absolute floor for throughput.
            updated_by: Identifier of the entity setting the baseline.
            metadata: Optional metadata.
            capability_proof: Required capability proof.

        Returns:
            The created/updated GateBaseline.

        Raises:
            InsufficientAuthorityError: If the proof is invalid.
            ValueError: If arguments are invalid.
        """
        self._check_authority("set_baseline", capability_proof)
        if baseline_throughput < 0:
            raise ValueError("baseline_throughput must be non-negative")
        _validate_regression_fraction(allowed_regression)
        if min_absolute_throughput < 0:
            raise ValueError("min_absolute_throughput must be non-negative")

        now = _now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT OR REPLACE INTO gate_baselines
                   (benchmark_id, baseline_throughput, allowed_regression,
                    min_absolute_throughput, updated_at, updated_by, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    benchmark_id,
                    baseline_throughput,
                    allowed_regression,
                    min_absolute_throughput,
                    now,
                    updated_by,
                    json.dumps(metadata or {}, sort_keys=True),
                ),
            )
            self._conn.commit()

        return GateBaseline(
            benchmark_id=benchmark_id,
            baseline_throughput=baseline_throughput,
            allowed_regression=allowed_regression,
            min_absolute_throughput=min_absolute_throughput,
            updated_at=now,
            updated_by=updated_by,
            metadata=metadata or {},
        )

    def get_baseline(self, benchmark_id: str) -> Optional[GateBaseline]:
        """Retrieve a baseline by benchmark_id."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM gate_baselines WHERE benchmark_id = ?",
            (benchmark_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return GateBaseline(
            benchmark_id=row["benchmark_id"],
            baseline_throughput=row["baseline_throughput"],
            allowed_regression=row["allowed_regression"],
            min_absolute_throughput=row["min_absolute_throughput"],
            updated_at=row["updated_at"],
            updated_by=row["updated_by"],
            metadata=json.loads(row["metadata"]),
        )

    def require_baseline(self, benchmark_id: str) -> GateBaseline:
        """Retrieve a baseline or raise BaselineNotFoundError."""
        baseline = self.get_baseline(benchmark_id)
        if baseline is None:
            raise BaselineNotFoundError(benchmark_id)
        return baseline

    def list_baselines(self) -> List[GateBaseline]:
        """List all configured baselines."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM gate_baselines ORDER BY benchmark_id")
        results: List[GateBaseline] = []
        for row in cur.fetchall():
            results.append(GateBaseline(
                benchmark_id=row["benchmark_id"],
                baseline_throughput=row["baseline_throughput"],
                allowed_regression=row["allowed_regression"],
                min_absolute_throughput=row["min_absolute_throughput"],
                updated_at=row["updated_at"],
                updated_by=row["updated_by"],
                metadata=json.loads(row["metadata"]),
            ))
        return results

    def delete_baseline(
        self,
        benchmark_id: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """Delete a baseline. Requires authority proof. Returns True if deleted."""
        self._check_authority("delete_baseline", capability_proof)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "DELETE FROM gate_baselines WHERE benchmark_id = ?",
                (benchmark_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def auto_set_baselines(
        self,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> List[GateBaseline]:
        """
        Run all registered benchmarks and set baselines from current throughput.

        This is an authority-bearing operation. Runs each benchmark and records
        its throughput as the baseline with default regression allowance.

        Returns the list of created baselines.
        """
        self._check_authority("auto_set_baselines", capability_proof)
        baselines: List[GateBaseline] = []

        for spec in self._registry.list():
            benchmark_id = spec.benchmark_id
            try:
                record = self._registry.run(benchmark_id)
                if record.state == "completed":
                    result = json.loads(record.result_json)
                    measured = result.get("throughput", 0.0)
                else:
                    continue
            except Exception:
                continue

            baseline = self.set_baseline(
                benchmark_id=benchmark_id,
                baseline_throughput=measured,
                allowed_regression=DEFAULT_ALLOWED_REGRESSION,
                updated_by="auto",
                capability_proof=capability_proof,
            )
            baselines.append(baseline)

        return baselines

    # ------------------------------------------------------------------
    # Gate evaluation
    # ------------------------------------------------------------------

    def evaluate_benchmark(
        self,
        benchmark_id: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> GateResult:
        """
        Run a single benchmark and evaluate against its baseline.

        Args:
            benchmark_id: The benchmark to run and evaluate.
            capability_proof: Optional proof for the benchmark if required.

        Returns:
            A GateResult indicating pass/fail.

        Raises:
            BaselineNotFoundError: If no baseline is configured.
            GateExecutionError: If the benchmark fails to execute.
        """
        baseline = self.require_baseline(benchmark_id)

        # Run the benchmark
        try:
            record = self._registry.run(benchmark_id, capability_proof=capability_proof)
        except (BenchmarkNotFoundError, DeniedBenchmarkError) as e:
            raise GateExecutionError(benchmark_id, str(e)) from e

        if record.state != "completed":
            raise GateExecutionError(
                benchmark_id,
                f"Benchmark did not complete successfully (state: {record.state})"
            )

        # Parse result
        try:
            result_data = json.loads(record.result_json)
            measured = float(result_data.get("throughput", 0.0))
        except (json.JSONDecodeError, KeyError, ValueError) as e:
            raise GateExecutionError(
                benchmark_id,
                f"Failed to parse benchmark result: {e}"
            ) from e

        return self._evaluate_against_baseline(benchmark_id, measured, baseline)

    def _evaluate_against_baseline(
        self,
        benchmark_id: str,
        measured_throughput: float,
        baseline: GateBaseline,
    ) -> GateResult:
        """Compare measured throughput against a baseline."""
        threshold = baseline.threshold()
        passed = measured_throughput >= threshold

        if baseline.baseline_throughput > 0:
            regression_pct = (baseline.baseline_throughput - measured_throughput) / baseline.baseline_throughput
        else:
            regression_pct = 0.0 if measured_throughput >= 0 else 1.0

        if passed:
            reason = (
                f"PASSED: measured {measured_throughput:.2f} ops/sec >= "
                f"threshold {threshold:.2f} ops/sec "
                f"(baseline: {baseline.baseline_throughput:.2f}, "
                f"allowed regression: {baseline.allowed_regression:.0%})"
            )
        else:
            reason = (
                f"FAILED: measured {measured_throughput:.2f} ops/sec < "
                f"threshold {threshold:.2f} ops/sec "
                f"(baseline: {baseline.baseline_throughput:.2f}, "
                f"allowed regression: {baseline.allowed_regression:.0%}, "
                f"actual regression: {regression_pct:.2%})"
            )

        return GateResult(
            benchmark_id=benchmark_id,
            passed=passed,
            measured_throughput=measured_throughput,
            baseline_throughput=baseline.baseline_throughput,
            allowed_regression=baseline.allowed_regression,
            threshold=threshold,
            regression_pct=round(regression_pct, 6),
            reason=reason,
            metadata={"baseline_updated_at": baseline.updated_at},
        )

    # ------------------------------------------------------------------
    # Full gate run
    # ------------------------------------------------------------------

    def run_gates(
        self,
        benchmark_ids: Optional[List[str]] = None,
        capability_proof: Optional[Dict[str, Any]] = None,
        stop_on_first_failure: bool = False,
    ) -> GateRun:
        """
        Run a full gate check across specified benchmarks (or all with baselines).

        State transitions: pending -> evaluating -> passed/failed/error

        Args:
            benchmark_ids: List of benchmark IDs to check. If None, checks all
                           benchmarks that have baselines configured.
            capability_proof: Optional proof for running benchmarks.
            stop_on_first_failure: If True, stops after the first failure.

        Returns:
            A GateRun with all results and pass/fail status.

        Raises:
            GateError: If no benchmarks are available.
        """
        # Create run record
        run = GateRun(
            run_id=_generate_id(),
            state="pending",
            created_at=_now_iso(),
            updated_at=_now_iso(),
        )
        self._store_run(run)
        self._record_event(run.run_id, "", "pending", "Gate run created")

        # Determine which benchmarks to check
        if benchmark_ids is None:
            baselines = self.list_baselines()
            benchmark_ids = [b.benchmark_id for b in baselines]

        if not benchmark_ids:
            run.state = "error"
            run.summary = "No benchmarks to evaluate"
            run.all_passed = False
            self._update_run(run)
            self._record_event(run.run_id, "pending", "error", "No benchmarks to evaluate")
            return run

        # Transition to evaluating
        run.state = "evaluating"
        run.updated_at = _now_iso()
        self._update_run(run)
        self._record_event(run.run_id, "pending", "evaluating", "Evaluation started")

        all_passed = True
        failures: List[str] = []
        errors: List[str] = []

        for bid in benchmark_ids:
            try:
                result = self.evaluate_benchmark(bid, capability_proof=capability_proof)
            except GateExecutionError as e:
                errors.append(str(e))
                result = GateResult(
                    benchmark_id=bid,
                    passed=False,
                    measured_throughput=0.0,
                    baseline_throughput=0.0,
                    allowed_regression=0.0,
                    threshold=0.0,
                    regression_pct=1.0,
                    reason=f"ERROR: {e}",
                )
                all_passed = False

            run.benchmark_results.append(result)
            self._store_result(run.run_id, result)

            if not result.passed:
                all_passed = False
                failures.append(result.benchmark_id)
                if stop_on_first_failure:
                    break

        # Determine final state
        run.updated_at = _now_iso()
        if errors:
            run.state = "error"
            run.summary = f"Errors during evaluation: {'; '.join(errors)}"
            self._update_run(run)
            self._record_event(
                run.run_id, "evaluating", "error",
                f"{len(errors)} error(s) during evaluation"
            )
        elif all_passed:
            run.state = "passed"
            run.summary = f"All {len(run.benchmark_results)} benchmark(s) passed"
            self._update_run(run)
            self._record_event(
                run.run_id, "evaluating", "passed",
                f"All {len(run.benchmark_results)} benchmark(s) passed"
            )
        else:
            run.state = "failed"
            failed_list = ", ".join(failures)
            run.summary = (
                f"{len(failures)}/{len(run.benchmark_results)} benchmark(s) failed: "
                f"{failed_list}"
            )
            self._update_run(run)
            self._record_event(
                run.run_id, "evaluating", "failed",
                f"{len(failures)} benchmark(s) failed: {failed_list}"
            )

        run.all_passed = all_passed
        return run

    # ------------------------------------------------------------------
    # Persistence helpers
    # ------------------------------------------------------------------

    def _store_run(self, run: GateRun) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO gate_runs (run_id, state, all_passed, summary, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (run.run_id, run.state, 1 if run.all_passed else 0,
             run.summary, run.created_at, run.updated_at),
        )
        self._conn.commit()

    def _update_run(self, run: GateRun) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE gate_runs SET state = ?, all_passed = ?, summary = ?, updated_at = ?
               WHERE run_id = ?""",
            (run.state, 1 if run.all_passed else 0, run.summary,
             run.updated_at, run.run_id),
        )
        self._conn.commit()

    def _store_result(self, run_id: str, result: GateResult) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO gate_results
               (run_id, benchmark_id, passed, measured_throughput, baseline_throughput,
                allowed_regression, threshold, regression_pct, reason, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run_id,
                result.benchmark_id,
                1 if result.passed else 0,
                result.measured_throughput,
                result.baseline_throughput,
                result.allowed_regression,
                result.threshold,
                result.regression_pct,
                result.reason,
                json.dumps(result.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    def _record_event(
        self,
        run_id: str,
        from_state: str,
        to_state: str,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> GateEvent:
        event = GateEvent(
            event_id=_generate_id(),
            run_id=run_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO gate_events
               (event_id, run_id, from_state, to_state, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (event.event_id, event.run_id, event.from_state, event.to_state,
             event.reason, event.timestamp, json.dumps(event.metadata, sort_keys=True)),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_run(self, run_id: str) -> Optional[GateRun]:
        """Retrieve a gate run by its ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM gate_runs WHERE run_id = ?", (run_id,))
        row = cur.fetchone()
        if row is None:
            return None
        run = GateRun(
            run_id=row["run_id"],
            state=row["state"],
            all_passed=bool(row["all_passed"]),
            summary=row["summary"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )
        # Load results
        cur.execute(
            "SELECT * FROM gate_results WHERE run_id = ? ORDER BY result_id",
            (run_id,),
        )
        for rrow in cur.fetchall():
            run.benchmark_results.append(GateResult(
                benchmark_id=rrow["benchmark_id"],
                passed=bool(rrow["passed"]),
                measured_throughput=rrow["measured_throughput"],
                baseline_throughput=rrow["baseline_throughput"],
                allowed_regression=rrow["allowed_regression"],
                threshold=rrow["threshold"],
                regression_pct=rrow["regression_pct"],
                reason=rrow["reason"],
                metadata=json.loads(rrow["metadata"]),
            ))
        return run

    def list_runs(self, limit: int = 100) -> List[GateRun]:
        """List recent gate runs (newest first)."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT run_id FROM gate_runs ORDER BY created_at DESC LIMIT ?",
            (limit,),
        )
        runs: List[GateRun] = []
        for row in cur.fetchall():
            run = self.get_run(row["run_id"])
            if run is not None:
                runs.append(run)
        return runs

    def get_events(self, run_id: str) -> List[GateEvent]:
        """Get state transition events for a run."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM gate_events WHERE run_id = ? ORDER BY timestamp",
            (run_id,),
        )
        events: List[GateEvent] = []
        for row in cur.fetchall():
            events.append(GateEvent(
                event_id=row["event_id"],
                run_id=row["run_id"],
                from_state=row["from_state"],
                to_state=row["to_state"],
                reason=row["reason"],
                timestamp=row["timestamp"],
                metadata=json.loads(row["metadata"]),
            ))
        return events

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection and registry."""
        self._conn.close()
        self._registry.close()
