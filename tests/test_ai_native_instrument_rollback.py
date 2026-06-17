"""
Tests for instrument_rollback module.

Covers:
- RollbackReason creation and validation
- RollbackRecord creation
- InstrumentRollback evaluation and regression detection
- Rollback execution and persistence
- Query methods (get, list, count)
- Evolution run integration
- Edge cases (same variant, missing instrument, empty thresholds)
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry
from agent_environment_lab.ai_native.instrument_evolution import InstrumentVariant, EvolutionRun
from agent_environment_lab.ai_native.instrument_rollback import (
    InstrumentRollback,
    InstrumentRollbackError,
    RollbackDeniedError,
    RollbackNotFoundError,
    RollbackReason,
    RollbackRecord,
    DefaultInstrumentEvaluator,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> Path:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def registry(db_path: Path) -> InstrumentRegistry:
    return InstrumentRegistry(db_path)


@pytest.fixture
def rollback(registry: InstrumentRegistry, db_path: Path) -> InstrumentRollback:
    return InstrumentRollback(registry, db_path)


@pytest.fixture
def registered_instrument(registry: InstrumentRegistry) -> str:
    manifest = InstrumentManifest(
        instrument_id="test-instrument-001",
        name="test-instrument",
        version="1.0.0",
        description="A test instrument",
        verifier="test-verifier",
    )
    registry.register(manifest)
    return manifest.instrument_id


# ---------------------------------------------------------------------------
# RollbackReason tests
# ---------------------------------------------------------------------------


class TestRollbackReason:
    def test_valid_reason_types(self) -> None:
        for reason_type in ("quality", "safety", "cost", "authority", "other"):
            reason = RollbackReason(
                reason_type=reason_type,
                description=f"Test {reason_type} regression",
            )
            assert reason.reason_type == reason_type
            assert reason.description == f"Test {reason_type} regression"
            assert reason.details == {}

    def test_invalid_reason_type(self) -> None:
        with pytest.raises(ValueError, match="Invalid reason_type"):
            RollbackReason(reason_type="invalid", description="test")

    def test_with_details(self) -> None:
        reason = RollbackReason(
            reason_type="quality",
            description="Quality regression",
            details={"change": -0.5, "threshold": 0.0},
        )
        assert reason.details["change"] == -0.5
        assert reason.details["threshold"] == 0.0

    def test_frozen(self) -> None:
        reason = RollbackReason(reason_type="safety", description="test")
        with pytest.raises(AttributeError):
            reason.reason_type = "quality"  # type: ignore


# ---------------------------------------------------------------------------
# RollbackRecord tests
# ---------------------------------------------------------------------------


class TestRollbackRecord:
    def test_create_record(self) -> None:
        reason = RollbackReason(reason_type="cost", description="Cost increased")
        record = RollbackRecord(
            rollback_id="rb-001",
            variant_id="var-001",
            instrument_id="inst-001",
            reason=reason,
            previous_score=0.8,
            new_score=0.5,
            rolled_back_to_variant_id="var-000",
            created_at="2025-01-01T00:00:00.000000Z",
        )
        assert record.rollback_id == "rb-001"
        assert record.variant_id == "var-001"
        assert record.instrument_id == "inst-001"
        assert record.reason.reason_type == "cost"
        assert record.previous_score == 0.8
        assert record.new_score == 0.5
        assert record.rolled_back_to_variant_id == "var-000"

    def test_record_with_metadata(self) -> None:
        reason = RollbackReason(reason_type="safety", description="Safety issue")
        record = RollbackRecord(
            rollback_id="rb-002",
            variant_id="var-002",
            instrument_id="inst-002",
            reason=reason,
            previous_score=0.9,
            new_score=0.3,
            rolled_back_to_variant_id="var-001",
            created_at="2025-01-01T00:00:00.000000Z",
            metadata={"source": "evolution_run", "run_id": "run-001"},
        )
        assert record.metadata["source"] == "evolution_run"


# ---------------------------------------------------------------------------
# InstrumentRollback tests
# ---------------------------------------------------------------------------


class TestInstrumentRollback:
    def test_evaluate_variant_default(self, rollback: InstrumentRollback) -> None:
        variant = InstrumentVariant(
            variant_id="var-001",
            parent_id=None,
            generation=0,
            score=0.75,
        )
        scores = rollback.evaluate_variant(variant, "inst-001")
        assert scores["quality"] == 0.75
        assert scores["safety"] == 0.75
        assert scores["cost"] == 0.0
        assert scores["overall"] == 1.5  # 0.75 + 0.75 - 0.0

    def test_evaluate_variant_with_metadata(self, rollback: InstrumentRollback) -> None:
        variant = InstrumentVariant(
            variant_id="var-002",
            parent_id=None,
            generation=0,
            score=0.5,
            metadata={"quality": 0.9, "safety": 0.8, "cost": 0.2},
        )
        scores = rollback.evaluate_variant(variant, "inst-002")
        assert scores["quality"] == 0.9
        assert scores["safety"] == 0.8
        assert scores["cost"] == 0.2
        assert scores["overall"] == 1.5  # 0.9 + 0.8 - 0.2

    def test_detect_regression_no_regression(self, rollback: InstrumentRollback) -> None:
        prev = InstrumentVariant(
            variant_id="var-prev",
            parent_id=None,
            generation=0,
            score=0.5,
        )
        curr = InstrumentVariant(
            variant_id="var-curr",
            parent_id="var-prev",
            generation=1,
            score=0.8,
        )
        reason = rollback.detect_regression(curr, prev, "inst-001")
        assert reason is None

    def test_detect_regression_quality(self, rollback: InstrumentRollback) -> None:
        prev = InstrumentVariant(
            variant_id="var-prev",
            parent_id=None,
            generation=0,
            score=0.8,
        )
        curr = InstrumentVariant(
            variant_id="var-curr",
            parent_id="var-prev",
            generation=1,
            score=0.3,
        )
        reason = rollback.detect_regression(curr, prev, "inst-001")
        assert reason is not None
        assert reason.reason_type == "quality"
        assert "quality" in reason.description

    def test_detect_regression_safety(self, rollback: InstrumentRollback) -> None:
        prev = InstrumentVariant(
            variant_id="var-prev",
            parent_id=None,
            generation=0,
            score=0.5,
            metadata={"safety": 0.9},
        )
        curr = InstrumentVariant(
            variant_id="var-curr",
            parent_id="var-prev",
            generation=1,
            score=0.5,
            metadata={"safety": 0.2},
        )
        reason = rollback.detect_regression(curr, prev, "inst-001")
        assert reason is not None
        assert reason.reason_type == "safety"
        assert "safety" in reason.description

    def test_detect_regression_cost(self, rollback: InstrumentRollback) -> None:
        prev = InstrumentVariant(
            variant_id="var-prev",
            parent_id=None,
            generation=0,
            score=0.5,
            metadata={"cost": 0.1},
        )
        curr = InstrumentVariant(
            variant_id="var-curr",
            parent_id="var-prev",
            generation=1,
            score=0.5,
            metadata={"cost": 0.9},
        )
        reason = rollback.detect_regression(curr, prev, "inst-001")
        assert reason is not None
        assert reason.reason_type == "cost"
        assert "cost" in reason.description

    def test_detect_regression_custom_thresholds(self, rollback: InstrumentRollback) -> None:
        prev = InstrumentVariant(
            variant_id="var-prev",
            parent_id=None,
            generation=0,
            score=0.5,
        )
        curr = InstrumentVariant(
            variant_id="var-curr",
            parent_id="var-prev",
            generation=1,
            score=0.4,
        )
        # With a threshold of -0.2, a drop of 0.1 is acceptable
        reason = rollback.detect_regression(
            curr, prev, "inst-001", thresholds={"quality": -0.2}
        )
        assert reason is None

        # With a threshold of 0.0, a drop of 0.1 is a regression
        reason = rollback.detect_regression(
            curr, prev, "inst-001", thresholds={"quality": 0.0}
        )
        assert reason is not None

    def test_rollback_success(self, rollback: InstrumentRollback, registered_instrument: str) -> None:
        prev = InstrumentVariant(
            variant_id="var-prev",
            parent_id=None,
            generation=0,
            score=0.8,
        )
        curr = InstrumentVariant(
            variant_id="var-curr",
            parent_id="var-prev",
            generation=1,
            score=0.3,
        )
        reason = RollbackReason(
            reason_type="quality",
            description="Quality regressed by 0.5000",
            details={"quality_change": -0.5},
        )
        record = rollback.rollback(curr, prev, registered_instrument, reason)
        assert record.rollback_id is not None
        assert record.variant_id == "var-curr"
        assert record.instrument_id == registered_instrument
        assert record.reason.reason_type == "quality"
        assert record.previous_score == 1.6  # 0.8 + 0.8 - 0.0
        assert record.new_score == 0.6  # 0.3 + 0.3 - 0.0
        assert record.rolled_back_to_variant_id == "var-prev"

    def test_rollback_same_variant_denied(self, rollback: InstrumentRollback, registered_instrument: str) -> None:
        variant = InstrumentVariant(
            variant_id="var-001",
            parent_id=None,
            generation=0,
            score=0.5,
        )
        reason = RollbackReason(reason_type="quality", description="test")
        with pytest.raises(RollbackDeniedError, match="same variant"):
            rollback.rollback(variant, variant, registered_instrument, reason)

    def test_rollback_missing_instrument(self, rollback: InstrumentRollback) -> None:
        prev = InstrumentVariant(variant_id="var-prev", parent_id=None, generation=0, score=0.5)
        curr = InstrumentVariant(variant_id="var-curr", parent_id="var-prev", generation=1, score=0.3)
        reason = RollbackReason(reason_type="quality", description="test")
        with pytest.raises(RollbackDeniedError, match="not found"):
            rollback.rollback(curr, prev, "nonexistent-instrument", reason)

    def test_get_rollback(self, rollback: InstrumentRollback, registered_instrument: str) -> None:
        prev = InstrumentVariant(variant_id="var-prev", parent_id=None, generation=0, score=0.8)
        curr = InstrumentVariant(variant_id="var-curr", parent_id="var-prev", generation=1, score=0.3)
        reason = RollbackReason(reason_type="quality", description="Quality regression")
        record = rollback.rollback(curr, prev, registered_instrument, reason)

        fetched = rollback.get_rollback(record.rollback_id)
        assert fetched.rollback_id == record.rollback_id
        assert fetched.variant_id == "var-curr"
        assert fetched.instrument_id == registered_instrument

    def test_get_rollback_not_found(self, rollback: InstrumentRollback) -> None:
        with pytest.raises(RollbackNotFoundError, match="not found"):
            rollback.get_rollback("nonexistent-id")

    def test_list_rollbacks(self, rollback: InstrumentRollback, registered_instrument: str) -> None:
        prev = InstrumentVariant(variant_id="var-prev", parent_id=None, generation=0, score=0.8)
        curr1 = InstrumentVariant(variant_id="var-curr1", parent_id="var-prev", generation=1, score=0.3)
        curr2 = InstrumentVariant(variant_id="var-curr2", parent_id="var-prev", generation=1, score=0.4)

        reason1 = RollbackReason(reason_type="quality", description="Quality regression 1")
        reason2 = RollbackReason(reason_type="cost", description="Cost regression")

        rollback.rollback(curr1, prev, registered_instrument, reason1)
        rollback.rollback(curr2, prev, registered_instrument, reason2)

        all_records = rollback.list_rollbacks()
        assert len(all_records) == 2

        inst_records = rollback.rollbacks_for_instrument(registered_instrument)
        assert len(inst_records) == 2

        var_records = rollback.rollbacks_for_variant("var-curr1")
        assert len(var_records) == 1
        assert var_records[0].variant_id == "var-curr1"

        quality_records = rollback.list_rollbacks(reason_type="quality")
        assert len(quality_records) == 1
        assert quality_records[0].reason.reason_type == "quality"

    def test_count_rollbacks(self, rollback: InstrumentRollback, registered_instrument: str) -> None:
        prev = InstrumentVariant(variant_id="var-prev", parent_id=None, generation=0, score=0.8)
        curr = InstrumentVariant(variant_id="var-curr", parent_id="var-prev", generation=1, score=0.3)
        reason = RollbackReason(reason_type="quality", description="Quality regression")
        rollback.rollback(curr, prev, registered_instrument, reason)

        assert rollback.count_rollbacks() == 1
        assert rollback.count_rollbacks(instrument_id=registered_instrument) == 1
        assert rollback.count_rollbacks(reason_type="quality") == 1
        assert rollback.count_rollbacks(reason_type="safety") == 0

    def test_evaluate_evolution_run(self, rollback: InstrumentRollback, registered_instrument: str) -> None:
        # Create an evolution run with regressed variants
        v0 = InstrumentVariant(variant_id="v0", parent_id=None, generation=0, score=0.8)
        v1 = InstrumentVariant(variant_id="v1", parent_id="v0", generation=1, score=0.3)
        v2 = InstrumentVariant(variant_id="v2", parent_id="v1", generation=2, score=0.9)

        run = EvolutionRun(
            run_id="run-001",
            initial_variant_id="v0",
            generations=2,
            variants=[v0, v1, v2],
            winner_id="v2",
            lineage=["v0", "v1", "v2"],
        )

        records = rollback.evaluate_evolution_run(run, registered_instrument)
        # v1 regresses from v0 (0.8 -> 0.3), v2 improves from v1 (0.3 -> 0.9)
        assert len(records) == 1
        assert records[0].variant_id == "v1"
        assert records[0].rolled_back_to_variant_id == "v0"

    def test_evaluate_evolution_run_no_regression(self, rollback: InstrumentRollback, registered_instrument: str) -> None:
        v0 = InstrumentVariant(variant_id="v0", parent_id=None, generation=0, score=0.5)
        v1 = InstrumentVariant(variant_id="v1", parent_id="v0", generation=1, score=0.7)
        v2 = InstrumentVariant(variant_id="v2", parent_id="v1", generation=2, score=0.9)

        run = EvolutionRun(
            run_id="run-002",
            initial_variant_id="v0",
            generations=2,
            variants=[v0, v1, v2],
            winner_id="v2",
            lineage=["v0", "v1", "v2"],
        )

        records = rollback.evaluate_evolution_run(run, registered_instrument)
        assert len(records) == 0

    def test_close(self, rollback: InstrumentRollback) -> None:
        # Should not raise
        rollback.close()

    def test_serialization_roundtrip(self, rollback: InstrumentRollback, registered_instrument: str) -> None:
        prev = InstrumentVariant(variant_id="var-prev", parent_id=None, generation=0, score=0.8)
        curr = InstrumentVariant(variant_id="var-curr", parent_id="var-prev", generation=1, score=0.3)
        reason = RollbackReason(
            reason_type="quality",
            description="Quality regression",
            details={"change": -0.5},
        )
        record = rollback.rollback(curr, prev, registered_instrument, reason)

        # Fetch and verify all fields survive roundtrip
        fetched = rollback.get_rollback(record.rollback_id)
        assert fetched.rollback_id == record.rollback_id
        assert fetched.variant_id == record.variant_id
        assert fetched.instrument_id == record.instrument_id
        assert fetched.reason.reason_type == record.reason.reason_type
        assert fetched.reason.description == record.reason.description
        assert fetched.reason.details == record.reason.details
        assert fetched.previous_score == record.previous_score
        assert fetched.new_score == record.new_score
        assert fetched.rolled_back_to_variant_id == record.rolled_back_to_variant_id
        assert fetched.created_at == record.created_at
        assert fetched.metadata == record.metadata


# ---------------------------------------------------------------------------
# DefaultInstrumentEvaluator tests
# ---------------------------------------------------------------------------


class TestDefaultInstrumentEvaluator:
    def test_evaluate_default(self) -> None:
        evaluator = DefaultInstrumentEvaluator()
        variant = InstrumentVariant(
            variant_id="var-001",
            parent_id=None,
            generation=0,
            score=0.75,
        )
        scores = evaluator.evaluate(variant)
        assert scores["quality"] == 0.75
        assert scores["safety"] == 0.75
        assert scores["cost"] == 0.0
        assert scores["overall"] == 1.5

    def test_evaluate_with_metadata(self) -> None:
        evaluator = DefaultInstrumentEvaluator()
        variant = InstrumentVariant(
            variant_id="var-002",
            parent_id=None,
            generation=0,
            score=0.5,
            metadata={"quality": 0.9, "safety": 0.8, "cost": 0.2, "overall": 1.5},
        )
        scores = evaluator.evaluate(variant)
        assert scores["quality"] == 0.9
        assert scores["safety"] == 0.8
        assert scores["cost"] == 0.2
        assert scores["overall"] == 1.5

    def test_evaluate_failed_variant(self) -> None:
        evaluator = DefaultInstrumentEvaluator()
        variant = InstrumentVariant(
            variant_id="var-003",
            parent_id=None,
            generation=0,
            score=0.0,
            failed=True,
            error="Something went wrong",
        )
        scores = evaluator.evaluate(variant)
        assert scores["quality"] == 0.0
        assert scores["safety"] == 0.0
        assert scores["cost"] == 0.0
        assert scores["overall"] == 0.0
