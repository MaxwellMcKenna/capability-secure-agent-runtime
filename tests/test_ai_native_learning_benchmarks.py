"""
Tests for learning benchmarks module.

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner, MinedInsight
from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry
from agent_environment_lab.ai_native.instrument_evolution import EvolutionEngine, InstrumentVariant
from agent_environment_lab.ai_native.learning_benchmarks import (
    BenchmarkRun,
    BenchmarkResult,
    InvalidMetricError,
    LearningBenchmarks,
    VALID_METRICS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> Generator[str, None, None]:
    """Create a temporary database file path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def ledger(db_path: str) -> Generator[CausalLedger, None, None]:
    """Create a temporary CausalLedger."""
    led = CausalLedger(db_path)
    yield led
    led.close()


@pytest.fixture
def instrument_registry(db_path: str) -> Generator[InstrumentRegistry, None, None]:
    """Create a temporary InstrumentRegistry."""
    reg = InstrumentRegistry(db_path)
    yield reg
    reg.close()


@pytest.fixture
def miner(ledger: CausalLedger) -> CausalMemoryMiner:
    """Create a CausalMemoryMiner from the ledger."""
    return CausalMemoryMiner(ledger)


@pytest.fixture
def benchmarks(
    ledger: CausalLedger,
    instrument_registry: InstrumentRegistry,
    miner: CausalMemoryMiner,
) -> LearningBenchmarks:
    """Create a LearningBenchmarks instance."""
    return LearningBenchmarks(
        ledger=ledger,
        instrument_registry=instrument_registry,
        miner=miner,
    )


@pytest.fixture
def benchmarks_with_db(
    ledger: CausalLedger,
    instrument_registry: InstrumentRegistry,
    miner: CausalMemoryMiner,
    db_path: str,
) -> LearningBenchmarks:
    """Create a LearningBenchmarks instance with SQLite persistence."""
    return LearningBenchmarks(
        ledger=ledger,
        instrument_registry=instrument_registry,
        miner=miner,
        db_path=db_path,
    )


# ---------------------------------------------------------------------------
# Helper: populate ledger with events
# ---------------------------------------------------------------------------


def _populate_ledger(ledger: CausalLedger, success_count: int = 5, fail_count: int = 2) -> None:
    """Add events to the ledger for testing."""
    for i in range(success_count):
        ledger.append(
            event_type="test_action",
            actor_id=f"agent_{i}",
            intent_id=f"intent_{i}",
            object_ref=f"ai://intent/intent_{i}",
            authority_ref="ai://principal/test_authority",
            passed=True,
        )
    for i in range(fail_count):
        ledger.append(
            event_type="test_action",
            actor_id=f"agent_{i}",
            intent_id=f"intent_fail_{i}",
            object_ref=f"ai://intent/intent_fail_{i}",
            authority_ref="ai://principal/test_authority",
            passed=False,
        )


def _populate_ledger_with_denials(ledger: CausalLedger, count: int = 3) -> None:
    """Add authority denial events to the ledger."""
    for i in range(count):
        ledger.append(
            event_type="authority_deny",
            actor_id=f"agent_{i}",
            intent_id=f"intent_deny_{i}",
            object_ref=f"ai://intent/intent_deny_{i}",
            authority_ref=f"ai://principal/denied_authority_{i}",
            passed=False,
        )


def _register_instrument(
    registry: InstrumentRegistry,
    instrument_id: str = "test_instrument",
    verifier: str = "test_verifier",
) -> InstrumentManifest:
    """Register an instrument and return its manifest."""
    manifest = InstrumentManifest(
        instrument_id=instrument_id,
        name="Test Instrument",
        version="1.0.0",
        description="A test instrument",
        verifier=verifier,
    )
    registry.register(manifest)
    return manifest


def _record_runs(
    registry: InstrumentRegistry,
    instrument_id: str,
    passed_count: int = 3,
    fail_count: int = 1,
) -> None:
    """Record instrument runs."""
    for _ in range(passed_count):
        registry.record_run(
            instrument_id=instrument_id,
            input_data="test_input",
            output_data="test_output",
            passed=True,
            cost=1.0,
        )
    for _ in range(fail_count):
        registry.record_run(
            instrument_id=instrument_id,
            input_data="test_input",
            output_data="test_output",
            passed=False,
            cost=1.0,
        )


# ---------------------------------------------------------------------------
# Tests: BenchmarkRun dataclass
# ---------------------------------------------------------------------------


class TestBenchmarkRun:
    """Tests for the BenchmarkRun dataclass."""

    def test_create(self) -> None:
        """Test creating a BenchmarkRun with all fields."""
        run = BenchmarkRun(
            run_id="test_run",
            benchmark_name="test_benchmark",
            metric="success_rate",
            before_value=0.5,
            after_value=0.8,
            improvement=0.3,
            passed=True,
            threshold=0.1,
            created_at="2024-01-01T00:00:00Z",
            metadata={"key": "value"},
        )
        assert run.run_id == "test_run"
        assert run.benchmark_name == "test_benchmark"
        assert run.metric == "success_rate"
        assert run.before_value == 0.5
        assert run.after_value == 0.8
        assert run.improvement == 0.3
        assert run.passed is True
        assert run.threshold == 0.1
        assert run.created_at == "2024-01-01T00:00:00Z"
        assert run.metadata == {"key": "value"}

    def test_create_defaults(self) -> None:
        """Test creating a BenchmarkRun with default values."""
        run = BenchmarkRun(
            run_id="test_run",
            benchmark_name="test",
            metric="success_rate",
            before_value=0.0,
            after_value=0.0,
            improvement=0.0,
            passed=False,
        )
        assert run.threshold == 0.0
        assert run.created_at == ""
        assert run.metadata == {}


# ---------------------------------------------------------------------------
# Tests: BenchmarkResult dataclass
# ---------------------------------------------------------------------------


class TestBenchmarkResult:
    """Tests for the BenchmarkResult dataclass."""

    def test_create_empty(self) -> None:
        """Test creating an empty BenchmarkResult."""
        result = BenchmarkResult(benchmark_name="test")
        assert result.benchmark_name == "test"
        assert result.runs == []
        assert result.overall_passed is False
        assert result.summary == {}

    def test_create_with_runs(self) -> None:
        """Test creating a BenchmarkResult with runs."""
        runs = [
            BenchmarkRun(
                run_id="r1",
                benchmark_name="test",
                metric="success_rate",
                before_value=0.5,
                after_value=0.8,
                improvement=0.3,
                passed=True,
            ),
            BenchmarkRun(
                run_id="r2",
                benchmark_name="test",
                metric="failure_reduction",
                before_value=2.0,
                after_value=1.0,
                improvement=1.0,
                passed=True,
            ),
        ]
        result = BenchmarkResult(
            benchmark_name="test",
            runs=runs,
            overall_passed=True,
            summary={"total": 2},
        )
        assert len(result.runs) == 2
        assert result.overall_passed is True
        assert result.summary == {"total": 2}


# ---------------------------------------------------------------------------
# Tests: LearningBenchmarks initialization
# ---------------------------------------------------------------------------


class TestLearningBenchmarksInit:
    """Tests for LearningBenchmarks initialization."""

    def test_init(self, ledger: CausalLedger, instrument_registry: InstrumentRegistry, miner: CausalMemoryMiner) -> None:
        """Test basic initialization."""
        lb = LearningBenchmarks(
            ledger=ledger,
            instrument_registry=instrument_registry,
            miner=miner,
        )
        assert lb._ledger is ledger
        assert lb._instrument_registry is instrument_registry
        assert lb._miner is miner
        assert lb._evolution_engine is None
        assert lb._db_path is None
        assert lb._conn is None
        lb.close()

    def test_init_with_db(self, ledger: CausalLedger, instrument_registry: InstrumentRegistry, miner: CausalMemoryMiner, db_path: str) -> None:
        """Test initialization with SQLite persistence."""
        lb = LearningBenchmarks(
            ledger=ledger,
            instrument_registry=instrument_registry,
            miner=miner,
            db_path=db_path,
        )
        assert lb._db_path == db_path
        assert lb._conn is not None
        lb.close()

    def test_init_with_evolution(self, ledger: CausalLedger, instrument_registry: InstrumentRegistry, miner: CausalMemoryMiner) -> None:
        """Test initialization with evolution engine."""
        engine = EvolutionEngine(
            provider=lambda: InstrumentVariant(
                variant_id="v1",
                parent_id=None,
                generation=0,
                score=0.5,
            ),
            mutator=lambda v: InstrumentVariant(
                variant_id="v2",
                parent_id=v.variant_id,
                generation=v.generation + 1,
                score=v.score + 0.1,
            ),
            evaluator=lambda v: v.score,
        )
        lb = LearningBenchmarks(
            ledger=ledger,
            instrument_registry=instrument_registry,
            miner=miner,
            evolution_engine=engine,
        )
        assert lb._evolution_engine is engine
        lb.close()


# ---------------------------------------------------------------------------
# Tests: Metric validation
# ---------------------------------------------------------------------------


class TestMetricValidation:
    """Tests for metric validation."""

    def test_valid_metrics(self) -> None:
        """Test that all valid metrics are accepted."""
        for metric in VALID_METRICS:
            # Should not raise
            from agent_environment_lab.ai_native.learning_benchmarks import _validate_metric
            _validate_metric(metric)

    def test_invalid_metric(self, benchmarks: LearningBenchmarks) -> None:
        """Test that an invalid metric raises InvalidMetricError."""
        with pytest.raises(InvalidMetricError):
            benchmarks.run_benchmark("test", "invalid_metric")

    def test_empty_metric(self, benchmarks: LearningBenchmarks) -> None:
        """Test that an empty metric raises InvalidMetricError."""
        with pytest.raises(InvalidMetricError):
            benchmarks.run_benchmark("test", "")


# ---------------------------------------------------------------------------
# Tests: Metric measurements
# ---------------------------------------------------------------------------


class TestMetricMeasurements:
    """Tests for individual metric measurements."""

    def test_success_rate_empty(self, benchmarks: LearningBenchmarks) -> None:
        """Test success rate with no events."""
        rate = benchmarks._measure_success_rate()
        assert rate == 0.0

    def test_success_rate_with_events(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test success rate with events."""
        _populate_ledger(ledger, success_count=5, fail_count=2)
        rate = benchmarks._measure_success_rate()
        # 5 passed out of 7 total
        assert rate == pytest.approx(5.0 / 7.0)

    def test_success_rate_all_passed(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test success rate when all events pass."""
        _populate_ledger(ledger, success_count=3, fail_count=0)
        rate = benchmarks._measure_success_rate()
        assert rate == 1.0

    def test_success_rate_all_failed(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test success rate when all events fail."""
        _populate_ledger(ledger, success_count=0, fail_count=3)
        rate = benchmarks._measure_success_rate()
        assert rate == 0.0

    def test_failure_reduction_empty(self, benchmarks: LearningBenchmarks) -> None:
        """Test failure reduction with no events."""
        count = benchmarks._measure_failure_reduction()
        assert count == 0.0

    def test_failure_reduction_with_failures(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test failure reduction with repeated failures."""
        # Add repeated failures (same event_type and actor_id)
        for _ in range(3):
            ledger.append(
                event_type="test_action",
                actor_id="agent_0",
                intent_id="intent_fail",
                object_ref="ai://intent/intent_fail",
                authority_ref="ai://principal/test",
                passed=False,
            )
        count = benchmarks._measure_failure_reduction()
        # One failure pattern with count 3 >= 2
        assert count == 1.0

    def test_instrument_improvement_empty(self, benchmarks: LearningBenchmarks) -> None:
        """Test instrument improvement with no instruments."""
        rate = benchmarks._measure_instrument_improvement()
        assert rate == 0.0

    def test_instrument_improvement_with_runs(self, instrument_registry: InstrumentRegistry, benchmarks: LearningBenchmarks) -> None:
        """Test instrument improvement with instrument runs."""
        _register_instrument(instrument_registry, "inst1")
        _record_runs(instrument_registry, "inst1", passed_count=3, fail_count=1)
        rate = benchmarks._measure_instrument_improvement()
        # 3 passed out of 4 total
        assert rate == pytest.approx(3.0 / 4.0)

    def test_authority_denial_reduction_empty(self, benchmarks: LearningBenchmarks) -> None:
        """Test authority denial reduction with no denials."""
        count = benchmarks._measure_authority_denial_reduction()
        assert count == 0.0

    def test_authority_denial_reduction_with_denials(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test authority denial reduction with denial events."""
        _populate_ledger_with_denials(ledger, count=3)
        count = benchmarks._measure_authority_denial_reduction()
        assert count == 3.0

    def test_memory_utilization_empty(self, benchmarks: LearningBenchmarks) -> None:
        """Test memory utilization with no insights."""
        count = benchmarks._measure_memory_utilization()
        assert count == 0.0

    def test_memory_utilization_with_insights(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test memory utilization with mined insights."""
        _populate_ledger_with_denials(ledger, count=2)
        count = benchmarks._measure_memory_utilization()
        # 2 authority denial insights
        assert count == 2.0

    def test_evolution_improvement_no_engine(self, benchmarks: LearningBenchmarks) -> None:
        """Test evolution improvement with no engine configured."""
        score = benchmarks._measure_evolution_improvement()
        assert score == 0.0

    def test_evolution_improvement_with_engine(self, ledger: CausalLedger, instrument_registry: InstrumentRegistry, miner: CausalMemoryMiner) -> None:
        """Test evolution improvement with an engine."""
        engine = EvolutionEngine(
            provider=lambda: InstrumentVariant(
                variant_id=str(uuid.uuid4()),
                parent_id=None,
                generation=0,
                score=0.5,
            ),
            mutator=lambda v: InstrumentVariant(
                variant_id=str(uuid.uuid4()),
                parent_id=v.variant_id,
                generation=v.generation + 1,
                score=v.score + 0.1,
            ),
            evaluator=lambda v: v.score,
        )
        lb = LearningBenchmarks(
            ledger=ledger,
            instrument_registry=instrument_registry,
            miner=miner,
            evolution_engine=engine,
        )
        score = lb._measure_evolution_improvement()
        # Should be > 0 since the engine produces variants with scores
        assert score > 0.0
        lb.close()


# ---------------------------------------------------------------------------
# Tests: Benchmark execution
# ---------------------------------------------------------------------------


class TestBenchmarkExecution:
    """Tests for running individual benchmarks."""

    def test_run_success_rate(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test running a success rate benchmark."""
        _populate_ledger(ledger, success_count=5, fail_count=2)
        run = benchmarks.run_benchmark("test", "success_rate", threshold=0.0)
        assert run.benchmark_name == "test"
        assert run.metric == "success_rate"
        assert run.before_value == 0.0  # first run, baseline is 0
        assert run.after_value == pytest.approx(5.0 / 7.0)
        assert run.improvement == pytest.approx(5.0 / 7.0)
        assert run.passed is True  # improvement >= 0.0

    def test_run_failure_reduction(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test running a failure reduction benchmark."""
        _populate_ledger(ledger, success_count=3, fail_count=3)
        run = benchmarks.run_benchmark("test", "failure_reduction", threshold=0.0)
        assert run.metric == "failure_reduction"
        assert run.before_value == 0.0
        # 3 failures with same event_type/actor_id pattern? No, they have different actor_ids
        # So no repeated patterns
        assert run.after_value == 0.0
        assert run.improvement == 0.0
        assert run.passed is True

    def test_run_with_threshold_pass(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test benchmark passes when improvement meets threshold."""
        _populate_ledger(ledger, success_count=5, fail_count=0)
        run = benchmarks.run_benchmark("test", "success_rate", threshold=0.5)
        # after = 1.0, before = 0.0, improvement = 1.0 >= 0.5
        assert run.passed is True

    def test_run_with_threshold_fail(self, benchmarks: LearningBenchmarks) -> None:
        """Test benchmark fails when improvement is below threshold."""
        run = benchmarks.run_benchmark("test", "success_rate", threshold=0.5)
        # after = 0.0, before = 0.0, improvement = 0.0 < 0.5
        assert run.passed is False

    def test_run_second_time(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test running the same benchmark twice uses previous as baseline."""
        _populate_ledger(ledger, success_count=3, fail_count=0)
        run1 = benchmarks.run_benchmark("test", "success_rate")
        assert run1.before_value == 0.0
        assert run1.after_value == 1.0

        # Add more events to change the rate
        ledger.append(
            event_type="test_action",
            actor_id="agent_new",
            intent_id="intent_new",
            object_ref="ai://intent/intent_new",
            authority_ref="ai://principal/test",
            passed=False,
        )
        run2 = benchmarks.run_benchmark("test", "success_rate")
        assert run2.before_value == 1.0  # previous after_value
        assert run2.after_value == pytest.approx(3.0 / 4.0)  # 3 passed out of 4
        assert run2.improvement == pytest.approx(-0.25)  # decreased

    def test_run_with_metadata(self, benchmarks: LearningBenchmarks) -> None:
        """Test running a benchmark with metadata."""
        run = benchmarks.run_benchmark(
            "test",
            "success_rate",
            metadata={"source": "test_suite", "version": "1.0"},
        )
        assert run.metadata == {"source": "test_suite", "version": "1.0"}


# ---------------------------------------------------------------------------
# Tests: Run all benchmarks
# ---------------------------------------------------------------------------


class TestRunAllBenchmarks:
    """Tests for running all benchmarks."""

    def test_run_all_empty(self, benchmarks: LearningBenchmarks) -> None:
        """Test running all benchmarks with no data."""
        result = benchmarks.run_all_benchmarks("full_test")
        assert result.benchmark_name == "full_test"
        assert len(result.runs) == len(VALID_METRICS)
        # All metrics should have been measured
        metrics_in_result = {r.metric for r in result.runs}
        assert metrics_in_result == VALID_METRICS

    def test_run_all_with_data(self, ledger: CausalLedger, instrument_registry: InstrumentRegistry, benchmarks: LearningBenchmarks) -> None:
        """Test running all benchmarks with data."""
        _populate_ledger(ledger, success_count=5, fail_count=2)
        _register_instrument(instrument_registry, "inst1")
        _record_runs(instrument_registry, "inst1", passed_count=3, fail_count=1)

        result = benchmarks.run_all_benchmarks("full_test")
        assert len(result.runs) == len(VALID_METRICS)

        # Check specific metrics
        for run in result.runs:
            if run.metric == "success_rate":
                assert run.after_value == pytest.approx(5.0 / 7.0)
            elif run.metric == "instrument_improvement":
                assert run.after_value == pytest.approx(3.0 / 4.0)

    def test_run_all_with_thresholds(self, benchmarks: LearningBenchmarks) -> None:
        """Test running all benchmarks with custom thresholds."""
        thresholds = {
            "success_rate": 0.0,
            "failure_reduction": -1.0,  # allow increase
            "instrument_improvement": 0.0,
            "authority_denial_reduction": -1.0,
            "memory_utilization": 0.0,
            "evolution_improvement": 0.0,
        }
        result = benchmarks.run_all_benchmarks("threshold_test", thresholds=thresholds)
        assert len(result.runs) == len(VALID_METRICS)
        for run in result.runs:
            assert run.threshold == thresholds[run.metric]

    def test_run_all_overall_pass(self, ledger: CausalLedger, benchmarks: LearningBenchmarks) -> None:
        """Test overall pass when all benchmarks pass."""
        _populate_ledger(ledger, success_count=5, fail_count=0)
        result = benchmarks.run_all_benchmarks("pass_test")
        assert result.overall_passed is True

    def test_run_all_overall_fail(self, benchmarks: LearningBenchmarks) -> None:
        """Test overall fail when some benchmarks fail."""
        result = benchmarks.run_all_benchmarks("fail_test", thresholds={"success_rate": 0.5})
        # success_rate improvement = 0.0 < 0.5
        assert result.overall_passed is False

    def test_run_all_summary(self, benchmarks: LearningBenchmarks) -> None:
        """Test the summary dict in the result."""
        result = benchmarks.run_all_benchmarks("summary_test")
        assert "total_runs" in result.summary
        assert "passed_runs" in result.summary
        assert "failed_runs" in result.summary
        assert "overall_passed" in result.summary
        assert "metrics" in result.summary
        assert result.summary["total_runs"] == len(VALID_METRICS)


# ---------------------------------------------------------------------------
# Tests: Query methods
# ---------------------------------------------------------------------------


class TestQueryMethods:
    """Tests for querying benchmark runs."""

    def test_get_run(self, benchmarks: LearningBenchmarks) -> None:
        """Test retrieving a run by ID."""
        run = benchmarks.run_benchmark("test", "success_rate")
        retrieved = benchmarks.get_run(run.run_id)
        assert retrieved is not None
        assert retrieved.run_id == run.run_id
        assert retrieved.metric == "success_rate"

    def test_get_run_not_found(self, benchmarks: LearningBenchmarks) -> None:
        """Test retrieving a non-existent run."""
        retrieved = benchmarks.get_run("nonexistent")
        assert retrieved is None

    def test_list_runs_empty(self, benchmarks: LearningBenchmarks) -> None:
        """Test listing runs when none exist."""
        runs = benchmarks.list_runs()
        assert runs == []

    def test_list_runs_all(self, benchmarks: LearningBenchmarks) -> None:
        """Test listing all runs."""
        benchmarks.run_benchmark("test1", "success_rate")
        benchmarks.run_benchmark("test2", "failure_reduction")
        runs = benchmarks.list_runs()
        assert len(runs) == 2

    def test_list_runs_filter_by_name(self, benchmarks: LearningBenchmarks) -> None:
        """Test listing runs filtered by benchmark name."""
        benchmarks.run_benchmark("test_a", "success_rate")
        benchmarks.run_benchmark("test_b", "failure_reduction")
        benchmarks.run_benchmark("test_a", "instrument_improvement")
        runs = benchmarks.list_runs(benchmark_name="test_a")
        assert len(runs) == 2
        assert all(r.benchmark_name == "test_a" for r in runs)

    def test_list_runs_filter_by_metric(self, benchmarks: LearningBenchmarks) -> None:
        """Test listing runs filtered by metric."""
        benchmarks.run_benchmark("test", "success_rate")
        benchmarks.run_benchmark("test", "failure_reduction")
        benchmarks.run_benchmark("test", "success_rate")
        runs = benchmarks.list_runs(metric="success_rate")
        assert len(runs) == 2
        assert all(r.metric == "success_rate" for r in runs)

    def test_get_latest_run(self, benchmarks: LearningBenchmarks) -> None:
        """Test getting the latest run for a benchmark/metric."""
        run1 = benchmarks.run_benchmark("test", "success_rate")
        run2 = benchmarks.run_benchmark("test", "success_rate")
        latest = benchmarks.get_latest_run("test", "success_rate")
        assert latest is not None
        assert latest.run_id == run2.run_id

    def test_get_latest_run_not_found(self, benchmarks: LearningBenchmarks) -> None:
        """Test getting latest run when none exist."""
        latest = benchmarks.get_latest_run("test", "success_rate")
        assert latest is None


# ---------------------------------------------------------------------------
# Tests: SQLite persistence
# ---------------------------------------------------------------------------


class TestSQLitePersistence:
    """Tests for SQLite-backed persistence."""

    def test_persistence_saves_run(self, ledger: CausalLedger, instrument_registry: InstrumentRegistry, miner: CausalMemoryMiner, db_path: str) -> None:
        """Test that runs are saved to SQLite."""
        lb = LearningBenchmarks(
            ledger=ledger,
            instrument_registry=instrument_registry,
            miner=miner,
            db_path=db_path,
        )
        run = lb.run_benchmark("test", "success_rate")
        lb.close()

        # Verify the run was saved
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT * FROM benchmark_runs WHERE run_id = ?", (run.run_id,))
        row = cur.fetchone()
        assert row is not None
        assert row["benchmark_name"] == "test"
        assert row["metric"] == "success_rate"
        assert row["passed"] == 1
        conn.close()

    def test_persistence_multiple_runs(self, ledger: CausalLedger, instrument_registry: InstrumentRegistry, miner: CausalMemoryMiner, db_path: str) -> None:
        """Test that multiple runs are saved."""
        lb = LearningBenchmarks(
            ledger=ledger,
            instrument_registry=instrument_registry,
            miner=miner,
            db_path=db_path,
        )
        lb.run_benchmark("test1", "success_rate")
        lb.run_benchmark("test2", "failure_reduction")
        lb.close()

        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM benchmark_runs")
        count = cur.fetchone()[0]
        assert count == 2
        conn.close()

    def test_persistence_metadata(self, ledger: CausalLedger, instrument_registry: InstrumentRegistry, miner: CausalMemoryMiner, db_path: str) -> None:
        """Test that metadata is saved correctly."""
        lb = LearningBenchmarks(
            ledger=ledger,
            instrument_registry=instrument_registry,
            miner=miner,
            db_path=db_path,
        )
        run = lb.run_benchmark("test", "success_rate", metadata={"key": "value"})
        lb.close()

        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute("SELECT metadata FROM benchmark_runs WHERE run_id = ?", (run.run_id,))
        row = cur.fetchone()
        assert row is not None
        assert json.loads(row["metadata"]) == {"key": "value"}
        conn.close()


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_ledger(self, benchmarks: LearningBenchmarks) -> None:
        """Test benchmarks with an empty ledger."""
        run = benchmarks.run_benchmark("test", "success_rate")
        assert run.after_value == 0.0
        assert run.passed is True  # threshold 0.0

    def test_empty_instrument_registry(self, benchmarks: LearningBenchmarks) -> None:
        """Test instrument improvement with no instruments."""
        run = benchmarks.run_benchmark("test", "instrument_improvement")
        assert run.after_value == 0.0

    def test_negative_threshold(self, benchmarks: LearningBenchmarks) -> None:
        """Test benchmark with negative threshold (always passes)."""
        run = benchmarks.run_benchmark("test", "success_rate", threshold=-1.0)
        assert run.passed is True

    def test_high_threshold(self, benchmarks: LearningBenchmarks) -> None:
        """Test benchmark with very high threshold (always fails)."""
        run = benchmarks.run_benchmark("test", "success_rate", threshold=100.0)
        assert run.passed is False

    def test_run_with_same_name_different_metrics(self, benchmarks: LearningBenchmarks) -> None:
        """Test running multiple metrics under the same benchmark name."""
        r1 = benchmarks.run_benchmark("test", "success_rate")
        r2 = benchmarks.run_benchmark("test", "failure_reduction")
        assert r1.benchmark_name == r2.benchmark_name
        assert r1.metric != r2.metric

    def test_run_with_different_names_same_metric(self, benchmarks: LearningBenchmarks) -> None:
        """Test running the same metric under different benchmark names."""
        r1 = benchmarks.run_benchmark("bench1", "success_rate")
        r2 = benchmarks.run_benchmark("bench2", "success_rate")
        assert r1.benchmark_name != r2.benchmark_name
        assert r1.metric == r2.metric
        # Each has its own baseline (0.0)
        assert r1.before_value == 0.0
        assert r2.before_value == 0.0

    def test_close_idempotent(self, benchmarks: LearningBenchmarks) -> None:
        """Test that close() can be called multiple times."""
        benchmarks.close()  # first call (no-op since no db)
        benchmarks.close()  # second call should not raise

    def test_close_with_db(self, ledger: CausalLedger, instrument_registry: InstrumentRegistry, miner: CausalMemoryMiner, db_path: str) -> None:
        """Test that close() works with SQLite."""
        lb = LearningBenchmarks(
            ledger=ledger,
            instrument_registry=instrument_registry,
            miner=miner,
            db_path=db_path,
        )
        lb.close()
        # Second close should be safe
        lb.close()

    def test_valid_metrics_constant(self) -> None:
        """Test that VALID_METRICS contains expected values."""
        expected = {
            "success_rate",
            "failure_reduction",
            "instrument_improvement",
            "authority_denial_reduction",
            "memory_utilization",
            "evolution_improvement",
        }
        assert VALID_METRICS == expected


# ---------------------------------------------------------------------------
# Tests: Serialization (BenchmarkRun to/from dict)
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for serialization of benchmark data."""

    def test_benchmark_run_to_dict(self) -> None:
        """Test converting BenchmarkRun to dict."""
        run = BenchmarkRun(
            run_id="test_run",
            benchmark_name="test",
            metric="success_rate",
            before_value=0.5,
            after_value=0.8,
            improvement=0.3,
            passed=True,
            threshold=0.1,
            created_at="2024-01-01T00:00:00Z",
            metadata={"key": "value"},
        )
        d = {
            "run_id": "test_run",
            "benchmark_name": "test",
            "metric": "success_rate",
            "before_value": 0.5,
            "after_value": 0.8,
            "improvement": 0.3,
            "passed": True,
            "threshold": 0.1,
            "created_at": "2024-01-01T00:00:00Z",
            "metadata": {"key": "value"},
        }
        assert asdict(run) == d

    def test_benchmark_result_to_dict(self) -> None:
        """Test converting BenchmarkResult to dict."""
        run = BenchmarkRun(
            run_id="r1",
            benchmark_name="test",
            metric="success_rate",
            before_value=0.5,
            after_value=0.8,
            improvement=0.3,
            passed=True,
        )
        result = BenchmarkResult(
            benchmark_name="test",
            runs=[run],
            overall_passed=True,
            summary={"total": 1},
        )
        d = asdict(result)
        assert d["benchmark_name"] == "test"
        assert len(d["runs"]) == 1
        assert d["overall_passed"] is True
        assert d["summary"] == {"total": 1}

    def test_benchmark_run_json_roundtrip(self) -> None:
        """Test JSON roundtrip for BenchmarkRun."""
        run = BenchmarkRun(
            run_id="test_run",
            benchmark_name="test",
            metric="success_rate",
            before_value=0.5,
            after_value=0.8,
            improvement=0.3,
            passed=True,
            threshold=0.1,
            created_at="2024-01-01T00:00:00Z",
            metadata={"key": "value"},
        )
        d = asdict(run)
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded == d
        # Verify we can reconstruct
        reconstructed = BenchmarkRun(**loaded)
        assert reconstructed.run_id == run.run_id
        assert reconstructed.metric == run.metric
        assert reconstructed.passed == run.passed
