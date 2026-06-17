"""
Learning benchmarks: measure whether memory and instrument evolution improve future intents.

Provides BenchmarkRun, BenchmarkResult, and LearningBenchmarks for evaluating
whether the substrate improves future outcomes without poisoning memory,
weakening authority, or promoting unsafe tools.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner, MinedInsight
from agent_environment_lab.ai_native.instrument_evolution import EvolutionEngine, EvolutionRun, InstrumentVariant
from agent_environment_lab.ai_native.instrument import InstrumentRegistry, InstrumentManifest, InstrumentRun


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_METRICS = frozenset({
    "success_rate",
    "failure_reduction",
    "instrument_improvement",
    "authority_denial_reduction",
    "memory_utilization",
    "evolution_improvement",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LearningBenchmarksError(Exception):
    """Base exception for learning benchmarks errors."""
    pass


class InvalidMetricError(LearningBenchmarksError):
    """Raised when an invalid metric is specified."""
    pass


class BenchmarkNotRunError(LearningBenchmarksError):
    """Raised when trying to access results before running a benchmark."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkRun:
    """A single benchmark run with before/after measurements."""
    run_id: str
    benchmark_name: str
    metric: str
    before_value: float
    after_value: float
    improvement: float  # positive means improvement
    passed: bool  # True if improvement meets threshold
    threshold: float = 0.0
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    """Aggregated results from a benchmark evaluation."""
    benchmark_name: str
    runs: list[BenchmarkRun] = field(default_factory=list)
    overall_passed: bool = False
    summary: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_metric(metric: str) -> None:
    if metric not in VALID_METRICS:
        raise InvalidMetricError(
            f"Invalid metric '{metric}'. Valid metrics: {sorted(VALID_METRICS)}"
        )


# ---------------------------------------------------------------------------
# LearningBenchmarks
# ---------------------------------------------------------------------------


class LearningBenchmarks:
    """
    Measure whether memory and instrument evolution improve future intents.

    Provides before/after measurements for key metrics:
    - success_rate: proportion of successful intent completions
    - failure_reduction: reduction in repeated failures
    - instrument_improvement: improvement in instrument success rates
    - authority_denial_reduction: reduction in authority denials
    - memory_utilization: how much mined insights are used
    - evolution_improvement: improvement from instrument evolution

    All measurements are deterministic and stdlib-only.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        instrument_registry: InstrumentRegistry,
        miner: CausalMemoryMiner,
        evolution_engine: Optional[EvolutionEngine] = None,
        db_path: Optional[str] = None,
    ) -> None:
        self._ledger = ledger
        self._instrument_registry = instrument_registry
        self._miner = miner
        self._evolution_engine = evolution_engine

        # In-memory storage for benchmark runs
        self._runs: dict[str, BenchmarkRun] = {}

        # SQLite-backed persistence if db_path provided
        self._db_path = db_path
        self._conn: Optional[sqlite3.Connection] = None
        if db_path is not None:
            self._conn = sqlite3.connect(db_path, check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._create_tables()

    def _create_tables(self) -> None:
        if self._conn is None:
            return
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS benchmark_runs (
                run_id TEXT PRIMARY KEY,
                benchmark_name TEXT NOT NULL,
                metric TEXT NOT NULL,
                before_value REAL NOT NULL,
                after_value REAL NOT NULL,
                improvement REAL NOT NULL,
                passed INTEGER NOT NULL,
                threshold REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_benchmark_runs_name
            ON benchmark_runs(benchmark_name)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_benchmark_runs_metric
            ON benchmark_runs(metric)
        """)
        self._conn.commit()

    def _save_run(self, run: BenchmarkRun) -> None:
        if self._conn is None:
            return
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO benchmark_runs
               (run_id, benchmark_name, metric, before_value, after_value,
                improvement, passed, threshold, created_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                run.run_id,
                run.benchmark_name,
                run.metric,
                run.before_value,
                run.after_value,
                run.improvement,
                1 if run.passed else 0,
                run.threshold,
                run.created_at,
                json.dumps(run.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Metric measurements
    # ------------------------------------------------------------------

    def _measure_success_rate(self) -> float:
        """Measure the proportion of successful (passed=True) events in the ledger.

        Returns a float between 0.0 and 1.0.
        """
        events = self._ledger.replay()
        if not events:
            return 0.0
        passed_count = sum(1 for ev in events if ev.passed is True)
        return passed_count / len(events)

    def _measure_failure_reduction(self) -> float:
        """Measure the reduction in repeated failures.

        Returns the count of failure patterns (insights with count >= 2).
        Lower is better.
        """
        failures = self._miner.mine_failures()
        return float(len(failures))

    def _measure_instrument_improvement(self) -> float:
        """Measure the average success rate across all instruments.

        Returns a float between 0.0 and 1.0.
        """
        instruments = self._instrument_registry.list()
        if not instruments:
            return 0.0
        total_runs = 0
        passed_runs = 0
        for inst in instruments:
            runs = self._instrument_registry.runs(inst.instrument_id)
            total_runs += len(runs)
            passed_runs += sum(1 for r in runs if r.passed)
        if total_runs == 0:
            return 0.0
        return passed_runs / total_runs

    def _measure_authority_denial_reduction(self) -> float:
        """Measure the count of authority denial patterns.

        Returns the count of authority denial insights.
        Lower is better.
        """
        denials = self._miner.mine_authority_denials()
        return float(len(denials))

    def _measure_memory_utilization(self) -> float:
        """Measure how many mined insights exist.

        Returns the count of all mined insights.
        Higher is better (more memory available).
        """
        insights = self._miner.summarize()
        return float(len(insights))

    def _measure_evolution_improvement(self) -> float:
        """Measure improvement from instrument evolution.

        If no evolution engine is configured, returns 0.0.
        Otherwise, runs a quick evolution and returns the winner's score.
        """
        if self._evolution_engine is None:
            return 0.0
        try:
            run = self._evolution_engine.run(population_size=3, generations=2)
            if run.winner_id is None:
                return 0.0
            # Find the winner variant
            for variant in run.variants:
                if variant.variant_id == run.winner_id:
                    return variant.score
            return 0.0
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # Benchmark execution
    # ------------------------------------------------------------------

    def run_benchmark(
        self,
        benchmark_name: str,
        metric: str,
        threshold: float = 0.0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> BenchmarkRun:
        """Run a single benchmark measurement.

        Measures the current value of the metric and compares it to a
        baseline (the previous measurement if available, or 0.0).

        Args:
            benchmark_name: Name for this benchmark.
            metric: One of the valid metric names.
            threshold: Minimum improvement required to pass.
            metadata: Optional metadata dict.

        Returns:
            A BenchmarkRun with before/after values and pass/fail status.

        Raises:
            InvalidMetricError: If metric is not valid.
        """
        _validate_metric(metric)

        # Measure current value
        if metric == "success_rate":
            current = self._measure_success_rate()
        elif metric == "failure_reduction":
            current = self._measure_failure_reduction()
        elif metric == "instrument_improvement":
            current = self._measure_instrument_improvement()
        elif metric == "authority_denial_reduction":
            current = self._measure_authority_denial_reduction()
        elif metric == "memory_utilization":
            current = self._measure_memory_utilization()
        elif metric == "evolution_improvement":
            current = self._measure_evolution_improvement()
        else:
            raise InvalidMetricError(f"Unknown metric: {metric}")

        # Find baseline: previous run for same benchmark+metric
        previous_runs = [
            run for run in self._runs.values()
            if run.benchmark_name == benchmark_name and run.metric == metric
        ]
        if previous_runs:
            baseline = max(previous_runs, key=lambda r: r.created_at).after_value
        else:
            baseline = 0.0

        # Calculate improvement
        # For metrics where lower is better (failure_reduction, authority_denial_reduction),
        # improvement = baseline - current (positive means reduction)
        # For metrics where higher is better, improvement = current - baseline
        lower_is_better_metrics = {"failure_reduction", "authority_denial_reduction"}
        if metric in lower_is_better_metrics:
            improvement = baseline - current
        else:
            improvement = current - baseline

        passed = improvement >= threshold

        run = BenchmarkRun(
            run_id=_generate_id(),
            benchmark_name=benchmark_name,
            metric=metric,
            before_value=baseline,
            after_value=current,
            improvement=improvement,
            passed=passed,
            threshold=threshold,
            created_at=_now_iso(),
            metadata=metadata or {},
        )

        self._runs[run.run_id] = run
        self._save_run(run)
        return run

    def run_all_benchmarks(
        self,
        benchmark_name: str = "default",
        thresholds: Optional[dict[str, float]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> BenchmarkResult:
        """Run all defined benchmarks and return aggregated results.

        Args:
            benchmark_name: Name for this benchmark suite.
            thresholds: Optional dict mapping metric names to thresholds.
            metadata: Optional metadata dict.

        Returns:
            A BenchmarkResult with all runs and overall pass/fail status.
        """
        if thresholds is None:
            thresholds = {}

        runs: list[BenchmarkRun] = []
        for metric in sorted(VALID_METRICS):
            threshold = thresholds.get(metric, 0.0)
            run = self.run_benchmark(
                benchmark_name=benchmark_name,
                metric=metric,
                threshold=threshold,
                metadata=metadata,
            )
            runs.append(run)

        overall_passed = all(run.passed for run in runs)
        summary = {
            "total_runs": len(runs),
            "passed_runs": sum(1 for r in runs if r.passed),
            "failed_runs": sum(1 for r in runs if not r.passed),
            "overall_passed": overall_passed,
            "metrics": {
                run.metric: {
                    "before": run.before_value,
                    "after": run.after_value,
                    "improvement": run.improvement,
                    "passed": run.passed,
                    "threshold": run.threshold,
                }
                for run in runs
            },
        }

        return BenchmarkResult(
            benchmark_name=benchmark_name,
            runs=runs,
            overall_passed=overall_passed,
            summary=summary,
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_run(self, run_id: str) -> Optional[BenchmarkRun]:
        """Retrieve a benchmark run by ID."""
        return self._runs.get(run_id)

    def list_runs(
        self,
        benchmark_name: Optional[str] = None,
        metric: Optional[str] = None,
    ) -> list[BenchmarkRun]:
        """List benchmark runs with optional filters."""
        result = list(self._runs.values())
        if benchmark_name is not None:
            result = [r for r in result if r.benchmark_name == benchmark_name]
        if metric is not None:
            result = [r for r in result if r.metric == metric]
        return sorted(result, key=lambda r: r.created_at)

    def get_latest_run(
        self,
        benchmark_name: str,
        metric: str,
    ) -> Optional[BenchmarkRun]:
        """Get the most recent run for a given benchmark and metric."""
        runs = self.list_runs(benchmark_name=benchmark_name, metric=metric)
        if not runs:
            return None
        return runs[-1]

    def close(self) -> None:
        """Close the database connection if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None
