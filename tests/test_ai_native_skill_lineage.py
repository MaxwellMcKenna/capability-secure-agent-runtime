"""
Tests for the skill_lineage module.

Exercises ancestry, variants, benchmarks, deployment status transitions,
serialization, and edge cases.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid

import pytest

from agent_environment_lab.ai_native.skill_lineage import (
    ALLOWED_TRANSITIONS,
    VALID_DEPLOYMENT_STATUSES,
    BenchmarkResult,
    DeploymentRecord,
    DuplicateInstrumentError,
    InstrumentAncestry,
    InstrumentNotFoundError,
    InstrumentVariantRecord,
    InvalidTransitionError,
    SkillLineageStore,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file path."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def store(db_path: str) -> SkillLineageStore:
    """Create a SkillLineageStore backed by a temporary database."""
    s = SkillLineageStore(db_path)
    yield s
    s.close()


# ---------------------------------------------------------------------------
# Ancestry tests
# ---------------------------------------------------------------------------


class TestAncestry:
    def test_register_root(self, store: SkillLineageStore) -> None:
        """Register a root instrument (no parent)."""
        record = store.register_ancestry("inst-001")
        assert record.instrument_id == "inst-001"
        assert record.parent_id is None
        assert record.generation == 0
        assert record.created_at != ""

    def test_register_child(self, store: SkillLineageStore) -> None:
        """Register a child instrument with a parent."""
        store.register_ancestry("inst-001")
        record = store.register_ancestry("inst-002", parent_id="inst-001")
        assert record.instrument_id == "inst-002"
        assert record.parent_id == "inst-001"
        assert record.generation == 1

    def test_register_grandchild(self, store: SkillLineageStore) -> None:
        """Register a grandchild instrument."""
        store.register_ancestry("inst-001")
        store.register_ancestry("inst-002", parent_id="inst-001")
        record = store.register_ancestry("inst-003", parent_id="inst-002")
        assert record.generation == 2

    def test_duplicate_instrument_id(self, store: SkillLineageStore) -> None:
        """Duplicate instrument_id raises DuplicateInstrumentError."""
        store.register_ancestry("inst-001")
        with pytest.raises(DuplicateInstrumentError):
            store.register_ancestry("inst-001")

    def test_parent_not_found(self, store: SkillLineageStore) -> None:
        """Referencing a non-existent parent raises InstrumentNotFoundError."""
        with pytest.raises(InstrumentNotFoundError):
            store.register_ancestry("inst-002", parent_id="nonexistent")

    def test_get_ancestry(self, store: SkillLineageStore) -> None:
        """Retrieve ancestry record by instrument_id."""
        store.register_ancestry("inst-001")
        record = store.get_ancestry("inst-001")
        assert record is not None
        assert record.instrument_id == "inst-001"

    def test_get_ancestry_not_found(self, store: SkillLineageStore) -> None:
        """get_ancestry returns None for unknown instrument."""
        record = store.get_ancestry("nonexistent")
        assert record is None

    def test_require_ancestry(self, store: SkillLineageStore) -> None:
        """require_ancestry returns record or raises."""
        store.register_ancestry("inst-001")
        record = store.require_ancestry("inst-001")
        assert record.instrument_id == "inst-001"

    def test_require_ancestry_not_found(self, store: SkillLineageStore) -> None:
        """require_ancestry raises InstrumentNotFoundError."""
        with pytest.raises(InstrumentNotFoundError):
            store.require_ancestry("nonexistent")

    def test_get_lineage(self, store: SkillLineageStore) -> None:
        """get_lineage returns root-to-leaf path."""
        store.register_ancestry("root")
        store.register_ancestry("child", parent_id="root")
        store.register_ancestry("grandchild", parent_id="child")
        lineage = store.get_lineage("grandchild")
        assert len(lineage) == 3
        assert lineage[0].instrument_id == "root"
        assert lineage[1].instrument_id == "child"
        assert lineage[2].instrument_id == "grandchild"

    def test_get_lineage_root(self, store: SkillLineageStore) -> None:
        """get_lineage for root returns single record."""
        store.register_ancestry("root")
        lineage = store.get_lineage("root")
        assert len(lineage) == 1
        assert lineage[0].instrument_id == "root"

    def test_get_children(self, store: SkillLineageStore) -> None:
        """get_children returns direct children."""
        store.register_ancestry("root")
        store.register_ancestry("child1", parent_id="root")
        store.register_ancestry("child2", parent_id="root")
        children = store.get_children("root")
        assert len(children) == 2
        child_ids = {c.instrument_id for c in children}
        assert child_ids == {"child1", "child2"}

    def test_get_descendants(self, store: SkillLineageStore) -> None:
        """get_descendants returns all descendants recursively."""
        store.register_ancestry("root")
        store.register_ancestry("child", parent_id="root")
        store.register_ancestry("grandchild", parent_id="child")
        descendants = store.get_descendants("root")
        assert len(descendants) == 2
        descendant_ids = {d.instrument_id for d in descendants}
        assert descendant_ids == {"child", "grandchild"}


# ---------------------------------------------------------------------------
# Variant tests
# ---------------------------------------------------------------------------


class TestVariants:
    def test_register_variant(self, store: SkillLineageStore) -> None:
        """Register a variant for an instrument."""
        store.register_ancestry("inst-001")
        variant = store.register_variant("inst-001", "v1", {"key": "value"})
        assert variant.variant_name == "v1"
        assert variant.variant_metadata == {"key": "value"}
        assert variant.instrument_id == "inst-001"

    def test_register_variant_no_metadata(self, store: SkillLineageStore) -> None:
        """Register a variant without metadata."""
        store.register_ancestry("inst-001")
        variant = store.register_variant("inst-001", "v1")
        assert variant.variant_metadata == {}

    def test_register_variant_no_ancestry(self, store: SkillLineageStore) -> None:
        """Registering a variant for unknown instrument raises."""
        with pytest.raises(InstrumentNotFoundError):
            store.register_variant("nonexistent", "v1")

    def test_get_variants(self, store: SkillLineageStore) -> None:
        """Retrieve all variants for an instrument."""
        store.register_ancestry("inst-001")
        store.register_variant("inst-001", "v1")
        store.register_variant("inst-001", "v2", {"param": 42})
        variants = store.get_variants("inst-001")
        assert len(variants) == 2
        names = {v.variant_name for v in variants}
        assert names == {"v1", "v2"}

    def test_get_variants_empty(self, store: SkillLineageStore) -> None:
        """get_variants returns empty list for instrument with no variants."""
        store.register_ancestry("inst-001")
        variants = store.get_variants("inst-001")
        assert variants == []


# ---------------------------------------------------------------------------
# Benchmark tests
# ---------------------------------------------------------------------------


class TestBenchmarks:
    def test_record_benchmark(self, store: SkillLineageStore) -> None:
        """Record a benchmark result."""
        store.register_ancestry("inst-001")
        result = store.record_benchmark(
            "inst-001",
            "accuracy",
            0.95,
            {"precision": 0.94, "recall": 0.96},
            passed=True,
        )
        assert result.benchmark_name == "accuracy"
        assert result.score == 0.95
        assert result.metrics == {"precision": 0.94, "recall": 0.96}
        assert result.passed is True

    def test_record_benchmark_no_ancestry(self, store: SkillLineageStore) -> None:
        """Recording benchmark for unknown instrument raises."""
        with pytest.raises(InstrumentNotFoundError):
            store.record_benchmark("nonexistent", "accuracy", 0.5)

    def test_get_benchmarks(self, store: SkillLineageStore) -> None:
        """Retrieve benchmark results for an instrument."""
        store.register_ancestry("inst-001")
        store.record_benchmark("inst-001", "accuracy", 0.95)
        store.record_benchmark("inst-001", "f1", 0.93)
        results = store.get_benchmarks("inst-001")
        assert len(results) == 2

    def test_get_benchmarks_filtered(self, store: SkillLineageStore) -> None:
        """Filter benchmarks by name."""
        store.register_ancestry("inst-001")
        store.record_benchmark("inst-001", "accuracy", 0.95)
        store.record_benchmark("inst-001", "f1", 0.93)
        results = store.get_benchmarks("inst-001", benchmark_name="accuracy")
        assert len(results) == 1
        assert results[0].benchmark_name == "accuracy"

    def test_get_benchmarks_empty(self, store: SkillLineageStore) -> None:
        """get_benchmarks returns empty list for instrument with no benchmarks."""
        store.register_ancestry("inst-001")
        results = store.get_benchmarks("inst-001")
        assert results == []


# ---------------------------------------------------------------------------
# Deployment status tests
# ---------------------------------------------------------------------------


class TestDeploymentStatus:
    def test_initial_status_none(self, store: SkillLineageStore) -> None:
        """get_current_status returns None for instrument with no deployments."""
        store.register_ancestry("inst-001")
        status = store.get_current_status("inst-001")
        assert status is None

    def test_transition_to_draft(self, store: SkillLineageStore) -> None:
        """First transition must be to 'draft'."""
        store.register_ancestry("inst-001")
        record = store.transition_status("inst-001", "draft", reason="initial creation")
        assert record.to_status == "draft"
        assert record.from_status == ""
        assert record.reason == "initial creation"

    def test_transition_draft_to_testing(self, store: SkillLineageStore) -> None:
        """Transition from draft to testing."""
        store.register_ancestry("inst-001")
        store.transition_status("inst-001", "draft")
        record = store.transition_status("inst-001", "testing", reason="ready for testing")
        assert record.to_status == "testing"
        assert record.from_status == "draft"

    def test_transition_full_path(self, store: SkillLineageStore) -> None:
        """Exercise the full allowed transition path."""
        store.register_ancestry("inst-001")
        store.transition_status("inst-001", "draft")
        store.transition_status("inst-001", "testing")
        store.transition_status("inst-001", "staging")
        store.transition_status("inst-001", "production")
        store.transition_status("inst-001", "deprecated")
        store.transition_status("inst-001", "retired")
        status = store.get_current_status("inst-001")
        assert status == "retired"

    def test_invalid_first_transition(self, store: SkillLineageStore) -> None:
        """First transition must be 'draft'."""
        store.register_ancestry("inst-001")
        with pytest.raises(InvalidTransitionError):
            store.transition_status("inst-001", "production")

    def test_invalid_transition(self, store: SkillLineageStore) -> None:
        """Invalid transition raises InvalidTransitionError."""
        store.register_ancestry("inst-001")
        store.transition_status("inst-001", "draft")
        with pytest.raises(InvalidTransitionError):
            store.transition_status("inst-001", "retired")  # draft -> retired not allowed

    def test_invalid_status_name(self, store: SkillLineageStore) -> None:
        """Invalid status name raises InvalidTransitionError."""
        store.register_ancestry("inst-001")
        with pytest.raises(InvalidTransitionError):
            store.transition_status("inst-001", "invalid_status")

    def test_get_deployment_history(self, store: SkillLineageStore) -> None:
        """Retrieve deployment history for an instrument."""
        store.register_ancestry("inst-001")
        store.transition_status("inst-001", "draft")
        store.transition_status("inst-001", "testing")
        history = store.get_deployment_history("inst-001")
        assert len(history) == 2
        assert history[0].to_status == "draft"
        assert history[1].to_status == "testing"

    def test_get_deployment_history_empty(self, store: SkillLineageStore) -> None:
        """get_deployment_history returns empty list for instrument with no deployments."""
        store.register_ancestry("inst-001")
        history = store.get_deployment_history("inst-001")
        assert history == []

    def test_transition_no_ancestry(self, store: SkillLineageStore) -> None:
        """Transition for unknown instrument raises."""
        with pytest.raises(InstrumentNotFoundError):
            store.transition_status("nonexistent", "draft")


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_multiple_instruments_independent(self, store: SkillLineageStore) -> None:
        """Multiple independent instruments can coexist."""
        store.register_ancestry("inst-a")
        store.register_ancestry("inst-b")
        store.register_ancestry("inst-c", parent_id="inst-a")
        assert store.get_ancestry("inst-a") is not None
        assert store.get_ancestry("inst-b") is not None
        assert store.get_ancestry("inst-c") is not None

    def test_variants_across_instruments(self, store: SkillLineageStore) -> None:
        """Variants are scoped per instrument."""
        store.register_ancestry("inst-a")
        store.register_ancestry("inst-b")
        store.register_variant("inst-a", "v1")
        store.register_variant("inst-b", "v1")
        assert len(store.get_variants("inst-a")) == 1
        assert len(store.get_variants("inst-b")) == 1

    def test_benchmarks_across_instruments(self, store: SkillLineageStore) -> None:
        """Benchmarks are scoped per instrument."""
        store.register_ancestry("inst-a")
        store.register_ancestry("inst-b")
        store.record_benchmark("inst-a", "accuracy", 0.9)
        store.record_benchmark("inst-b", "accuracy", 0.8)
        assert len(store.get_benchmarks("inst-a")) == 1
        assert len(store.get_benchmarks("inst-b")) == 1

    def test_deployment_independent_per_instrument(self, store: SkillLineageStore) -> None:
        """Deployment status is independent per instrument."""
        store.register_ancestry("inst-a")
        store.register_ancestry("inst-b")
        store.transition_status("inst-a", "draft")
        store.transition_status("inst-b", "draft")
        store.transition_status("inst-a", "testing")
        assert store.get_current_status("inst-a") == "testing"
        assert store.get_current_status("inst-b") == "draft"

    def test_serialize_ancestry_dataclass(self) -> None:
        """InstrumentAncestry can be serialized to dict."""
        record = InstrumentAncestry(
            instrument_id="inst-001",
            parent_id="inst-000",
            generation=1,
            created_at="2024-01-01T00:00:00Z",
        )
        d = {
            "instrument_id": record.instrument_id,
            "parent_id": record.parent_id,
            "generation": record.generation,
            "created_at": record.created_at,
        }
        assert d["instrument_id"] == "inst-001"
        assert d["parent_id"] == "inst-000"
        assert d["generation"] == 1

    def test_serialize_benchmark_dataclass(self) -> None:
        """BenchmarkResult can be serialized to dict."""
        result = BenchmarkResult(
            benchmark_id="bench-001",
            instrument_id="inst-001",
            benchmark_name="accuracy",
            score=0.95,
            metrics={"precision": 0.94},
            passed=True,
            created_at="2024-01-01T00:00:00Z",
        )
        d = {
            "benchmark_id": result.benchmark_id,
            "instrument_id": result.instrument_id,
            "benchmark_name": result.benchmark_name,
            "score": result.score,
            "metrics": result.metrics,
            "passed": result.passed,
            "created_at": result.created_at,
        }
        assert d["score"] == 0.95
        assert d["passed"] is True

    def test_serialize_deployment_dataclass(self) -> None:
        """DeploymentRecord can be serialized to dict."""
        record = DeploymentRecord(
            deployment_id="dep-001",
            instrument_id="inst-001",
            from_status="draft",
            to_status="testing",
            reason="ready",
            created_at="2024-01-01T00:00:00Z",
        )
        d = {
            "deployment_id": record.deployment_id,
            "instrument_id": record.instrument_id,
            "from_status": record.from_status,
            "to_status": record.to_status,
            "reason": record.reason,
            "created_at": record.created_at,
        }
        assert d["from_status"] == "draft"
        assert d["to_status"] == "testing"

    def test_valid_statuses_are_frozenset(self) -> None:
        """VALID_DEPLOYMENT_STATUSES contains expected values."""
        expected = {"draft", "testing", "staging", "production", "deprecated", "retired"}
        assert VALID_DEPLOYMENT_STATUSES == expected

    def test_allowed_transitions_symmetry(self) -> None:
        """Check that some expected transitions exist."""
        assert ("draft", "testing") in ALLOWED_TRANSITIONS
        assert ("testing", "staging") in ALLOWED_TRANSITIONS
        assert ("staging", "production") in ALLOWED_TRANSITIONS
        assert ("production", "deprecated") in ALLOWED_TRANSITIONS
        assert ("deprecated", "retired") in ALLOWED_TRANSITIONS
        # Reverse transitions
        assert ("testing", "draft") in ALLOWED_TRANSITIONS
        assert ("staging", "testing") in ALLOWED_TRANSITIONS
        assert ("production", "staging") in ALLOWED_TRANSITIONS
        assert ("deprecated", "production") in ALLOWED_TRANSITIONS

    def test_close_and_reopen(self, db_path: str) -> None:
        """Data persists after close and reopen."""
        store1 = SkillLineageStore(db_path)
        store1.register_ancestry("inst-001")
        store1.transition_status("inst-001", "draft")
        store1.close()

        store2 = SkillLineageStore(db_path)
        record = store2.get_ancestry("inst-001")
        assert record is not None
        assert record.instrument_id == "inst-001"
        status = store2.get_current_status("inst-001")
        assert status == "draft"
        store2.close()
