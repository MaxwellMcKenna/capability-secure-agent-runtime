"""
Tests for the ResourceDashboard module.

Covers:
- Dashboard CRUD (create, get, list, archive, delete)
- Spend tracking (single intent, aggregate)
- Bottleneck detection
- Cost projection
- Snapshots (take, get, list)
- Summary generation
- Edge cases (empty intents, zero budgets, missing dashboard)
"""

import json
import os
import tempfile
import time
import uuid
from typing import Generator

import pytest

from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.resource_dashboard import (
    BOTTLENECK_THRESHOLD_RATIO,
    DashboardNotFoundError,
    DashboardRecord,
    DashboardSnapshot,
    ResourceDashboard,
    UnknownMetricError,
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
def allocator(db_path: str) -> Generator[ResourceAllocator, None, None]:
    """Create a ResourceAllocator with a temporary database."""
    alloc_path = db_path.replace(".db", "_alloc.db")
    alloc = ResourceAllocator(alloc_path)
    yield alloc
    alloc.close()
    if os.path.exists(alloc_path):
        os.unlink(alloc_path)


@pytest.fixture
def dashboard(db_path: str, allocator: ResourceAllocator) -> Generator[ResourceDashboard, None, None]:
    """Create a ResourceDashboard with a temporary database."""
    dash_path = db_path.replace(".db", "_dash.db")
    dash = ResourceDashboard(dash_path, allocator)
    yield dash
    dash.close()
    if os.path.exists(dash_path):
        os.unlink(dash_path)


@pytest.fixture
def sample_intent_id() -> str:
    return f"intent_{uuid.uuid4().hex[:8]}"


@pytest.fixture
def sample_intent_ids(sample_intent_id: str) -> list[str]:
    return [sample_intent_id, f"intent_{uuid.uuid4().hex[:8]}"]


# ---------------------------------------------------------------------------
# Dashboard CRUD
# ---------------------------------------------------------------------------


class TestDashboardCRUD:
    def test_create_dashboard(self, dashboard: ResourceDashboard) -> None:
        record = dashboard.create_dashboard("test-dashboard")
        assert record.name == "test-dashboard"
        assert record.status == "active"
        assert record.dashboard_id
        assert record.created_at > 0
        assert record.updated_at > 0

    def test_create_dashboard_empty_name(self, dashboard: ResourceDashboard) -> None:
        with pytest.raises(ValueError, match="must be non-empty"):
            dashboard.create_dashboard("")

    def test_get_dashboard(self, dashboard: ResourceDashboard) -> None:
        created = dashboard.create_dashboard("test-dashboard")
        fetched = dashboard.get_dashboard(created.dashboard_id)
        assert fetched is not None
        assert fetched.dashboard_id == created.dashboard_id
        assert fetched.name == "test-dashboard"
        assert fetched.status == "active"

    def test_get_dashboard_not_found(self, dashboard: ResourceDashboard) -> None:
        assert dashboard.get_dashboard("nonexistent") is None

    def test_require_dashboard(self, dashboard: ResourceDashboard) -> None:
        created = dashboard.create_dashboard("test-dashboard")
        fetched = dashboard.require_dashboard(created.dashboard_id)
        assert fetched.dashboard_id == created.dashboard_id

    def test_require_dashboard_not_found(self, dashboard: ResourceDashboard) -> None:
        with pytest.raises(DashboardNotFoundError, match="nonexistent"):
            dashboard.require_dashboard("nonexistent")

    def test_list_dashboards(self, dashboard: ResourceDashboard) -> None:
        d1 = dashboard.create_dashboard("d1")
        d2 = dashboard.create_dashboard("d2")
        all_dashboards = dashboard.list_dashboards()
        assert len(all_dashboards) >= 2
        ids = [d.dashboard_id for d in all_dashboards]
        assert d1.dashboard_id in ids
        assert d2.dashboard_id in ids

    def test_list_dashboards_filter_status(self, dashboard: ResourceDashboard) -> None:
        d1 = dashboard.create_dashboard("d1")
        d2 = dashboard.create_dashboard("d2")
        dashboard.archive_dashboard(d2.dashboard_id)
        active = dashboard.list_dashboards(status="active")
        archived = dashboard.list_dashboards(status="archived")
        assert any(d.dashboard_id == d1.dashboard_id for d in active)
        assert any(d.dashboard_id == d2.dashboard_id for d in archived)

    def test_archive_dashboard(self, dashboard: ResourceDashboard) -> None:
        created = dashboard.create_dashboard("test-dashboard")
        archived = dashboard.archive_dashboard(created.dashboard_id)
        assert archived.status == "archived"
        fetched = dashboard.get_dashboard(created.dashboard_id)
        assert fetched is not None
        assert fetched.status == "archived"

    def test_delete_dashboard(self, dashboard: ResourceDashboard) -> None:
        created = dashboard.create_dashboard("test-dashboard")
        assert dashboard.delete_dashboard(created.dashboard_id) is True
        assert dashboard.get_dashboard(created.dashboard_id) is None

    def test_delete_dashboard_not_found(self, dashboard: ResourceDashboard) -> None:
        assert dashboard.delete_dashboard("nonexistent") is False


# ---------------------------------------------------------------------------
# Spend tracking
# ---------------------------------------------------------------------------


class TestSpendTracking:
    def test_get_spend_empty(self, dashboard: ResourceDashboard, sample_intent_id: str) -> None:
        spend = dashboard.get_spend(sample_intent_id)
        assert len(spend) == len(dashboard._allocator.VALID_RESOURCE_TYPES)
        for entry in spend:
            assert entry.total_spent == 0.0
            assert entry.budget_limit == 0.0
            assert entry.budget_remaining == 0.0
            assert entry.usage_ratio == 0.0
            assert entry.allocation_count == 0

    def test_get_spend_with_allocations(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_id: str,
    ) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", limit=100.0, unit="calls")
        allocator.allocate(sample_intent_id, "model_calls", 30.0, unit="calls")

        spend = dashboard.get_spend(sample_intent_id, resource_type="model_calls")
        assert len(spend) == 1
        entry = spend[0]
        assert entry.resource_type == "model_calls"
        assert entry.total_spent == 30.0
        assert entry.budget_limit == 100.0
        assert entry.budget_remaining == 70.0
        assert entry.usage_ratio == 0.3
        assert entry.allocation_count == 1

    def test_get_spend_unknown_metric(self, dashboard: ResourceDashboard, sample_intent_id: str) -> None:
        with pytest.raises(UnknownMetricError):
            dashboard.get_spend(sample_intent_id, resource_type="unknown_metric")

    def test_get_aggregate_spend(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        id1, id2 = sample_intent_ids
        allocator.set_budget(id1, "model_calls", limit=100.0, unit="calls")
        allocator.set_budget(id2, "model_calls", limit=200.0, unit="calls")
        allocator.allocate(id1, "model_calls", 30.0, unit="calls")
        allocator.allocate(id2, "model_calls", 50.0, unit="calls")

        spend = dashboard.get_aggregate_spend(sample_intent_ids, resource_type="model_calls")
        assert len(spend) == 1
        entry = spend[0]
        assert entry.total_spent == 80.0
        assert entry.budget_limit == 300.0
        assert entry.budget_remaining == 220.0
        assert entry.usage_ratio == pytest.approx(80.0 / 300.0)
        assert entry.allocation_count == 2


# ---------------------------------------------------------------------------
# Bottleneck detection
# ---------------------------------------------------------------------------


class TestBottleneckDetection:
    def test_no_bottlenecks(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        id1, id2 = sample_intent_ids
        allocator.set_budget(id1, "model_calls", limit=100.0, unit="calls")
        allocator.set_budget(id2, "model_calls", limit=100.0, unit="calls")
        allocator.allocate(id1, "model_calls", 10.0, unit="calls")

        bottlenecks = dashboard.detect_bottlenecks(sample_intent_ids)
        assert len(bottlenecks) == 0

    def test_bottleneck_detected(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        id1, id2 = sample_intent_ids
        allocator.set_budget(id1, "model_calls", limit=100.0, unit="calls")
        allocator.set_budget(id2, "model_calls", limit=100.0, unit="calls")
        allocator.allocate(id1, "model_calls", 90.0, unit="calls")
        allocator.allocate(id2, "model_calls", 80.0, unit="calls")

        bottlenecks = dashboard.detect_bottlenecks(sample_intent_ids)
        model_bottlenecks = [b for b in bottlenecks if b.resource_type == "model_calls"]
        assert len(model_bottlenecks) == 1
        b = model_bottlenecks[0]
        assert b.usage_ratio >= BOTTLENECK_THRESHOLD_RATIO
        assert "model_calls" in b.message
        assert len(b.intent_ids) == 2

    def test_bottleneck_custom_threshold(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        id1, id2 = sample_intent_ids
        allocator.set_budget(id1, "model_calls", limit=100.0, unit="calls")
        allocator.set_budget(id2, "model_calls", limit=100.0, unit="calls")
        allocator.allocate(id1, "model_calls", 30.0, unit="calls")

        bottlenecks = dashboard.detect_bottlenecks(sample_intent_ids, threshold=0.25)
        model_bottlenecks = [b for b in bottlenecks if b.resource_type == "model_calls"]
        assert len(model_bottlenecks) == 1
        assert model_bottlenecks[0].usage_ratio >= 0.25

    def test_bottleneck_empty_intents(self, dashboard: ResourceDashboard) -> None:
        bottlenecks = dashboard.detect_bottlenecks([])
        assert len(bottlenecks) == 0


# ---------------------------------------------------------------------------
# Cost projection
# ---------------------------------------------------------------------------


class TestCostProjection:
    def test_project_costs_empty(
        self,
        dashboard: ResourceDashboard,
        sample_intent_ids: list[str],
    ) -> None:
        projections = dashboard.project_costs(sample_intent_ids)
        assert len(projections) == len(dashboard._allocator.VALID_RESOURCE_TYPES)
        for p in projections:
            assert p.projected_cost == 0.0
            assert p.current_burn_rate == 0.0
            assert p.projected_exhaustion_hours is None
            assert p.confidence == 0.1

    def test_project_costs_with_data(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        id1, id2 = sample_intent_ids
        allocator.set_budget(id1, "model_calls", limit=1000.0, unit="calls")
        allocator.set_budget(id2, "model_calls", limit=1000.0, unit="calls")
        allocator.allocate(id1, "model_calls", 100.0, unit="calls")
        allocator.allocate(id2, "model_calls", 200.0, unit="calls")

        projections = dashboard.project_costs(sample_intent_ids, horizon_hours=1.0)
        model_proj = [p for p in projections if p.resource_type == "model_calls"]
        assert len(model_proj) == 1
        p = model_proj[0]
        # Burn rate should be > 0 since we have allocations
        assert p.current_burn_rate > 0
        assert p.projected_cost > 0
        assert p.projected_remaining_budget >= 0
        assert p.confidence > 0.1

    def test_project_costs_invalid_horizon(
        self,
        dashboard: ResourceDashboard,
        sample_intent_ids: list[str],
    ) -> None:
        with pytest.raises(ValueError, match="horizon_hours must be positive"):
            dashboard.project_costs(sample_intent_ids, horizon_hours=-1)

    def test_project_costs_zero_horizon(
        self,
        dashboard: ResourceDashboard,
        sample_intent_ids: list[str],
    ) -> None:
        with pytest.raises(ValueError, match="horizon_hours must be positive"):
            dashboard.project_costs(sample_intent_ids, horizon_hours=0)


# ---------------------------------------------------------------------------
# Snapshots
# ---------------------------------------------------------------------------


class TestSnapshots:
    def test_take_snapshot(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        dash_record = dashboard.create_dashboard("test-dashboard")
        id1, id2 = sample_intent_ids
        allocator.set_budget(id1, "model_calls", limit=100.0, unit="calls")
        allocator.set_budget(id2, "model_calls", limit=100.0, unit="calls")
        allocator.allocate(id1, "model_calls", 90.0, unit="calls")

        snapshot = dashboard.take_snapshot(dash_record.dashboard_id, sample_intent_ids)
        assert snapshot.snapshot_id
        assert snapshot.dashboard_id == dash_record.dashboard_id
        assert snapshot.created_at > 0
        assert len(snapshot.spend_entries) > 0
        assert len(snapshot.bottlenecks) >= 0
        assert len(snapshot.projections) > 0

    def test_take_snapshot_nonexistent_dashboard(
        self,
        dashboard: ResourceDashboard,
        sample_intent_ids: list[str],
    ) -> None:
        with pytest.raises(DashboardNotFoundError):
            dashboard.take_snapshot("nonexistent", sample_intent_ids)

    def test_get_snapshot(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        dash_record = dashboard.create_dashboard("test-dashboard")
        id1, id2 = sample_intent_ids
        allocator.set_budget(id1, "model_calls", limit=100.0, unit="calls")
        allocator.allocate(id1, "model_calls", 50.0, unit="calls")

        taken = dashboard.take_snapshot(dash_record.dashboard_id, sample_intent_ids)
        fetched = dashboard.get_snapshot(taken.snapshot_id)
        assert fetched is not None
        assert fetched.snapshot_id == taken.snapshot_id
        assert fetched.dashboard_id == taken.dashboard_id
        assert len(fetched.spend_entries) == len(taken.spend_entries)

    def test_get_snapshot_not_found(self, dashboard: ResourceDashboard) -> None:
        assert dashboard.get_snapshot("nonexistent") is None

    def test_list_snapshots(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        dash_record = dashboard.create_dashboard("test-dashboard")
        id1, id2 = sample_intent_ids
        allocator.set_budget(id1, "model_calls", limit=100.0, unit="calls")
        allocator.allocate(id1, "model_calls", 10.0, unit="calls")

        s1 = dashboard.take_snapshot(dash_record.dashboard_id, sample_intent_ids)
        time.sleep(0.01)
        s2 = dashboard.take_snapshot(dash_record.dashboard_id, sample_intent_ids)

        snapshots = dashboard.list_snapshots(dash_record.dashboard_id)
        assert len(snapshots) >= 2
        # Most recent first
        assert snapshots[0].snapshot_id == s2.snapshot_id
        assert snapshots[1].snapshot_id == s1.snapshot_id


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


class TestSummary:
    def test_summary_empty(self, dashboard: ResourceDashboard, sample_intent_ids: list[str]) -> None:
        summary = dashboard.summary(sample_intent_ids)
        assert summary["total_spend"] == 0.0
        assert summary["total_budget"] == 0.0
        assert summary["bottleneck_count"] == 0
        assert summary["projected_cost"] == 0.0
        assert len(summary["resource_summaries"]) == len(dashboard._allocator.VALID_RESOURCE_TYPES)

    def test_summary_with_data(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        id1, id2 = sample_intent_ids
        allocator.set_budget(id1, "model_calls", limit=100.0, unit="calls")
        allocator.set_budget(id2, "model_calls", limit=200.0, unit="calls")
        allocator.allocate(id1, "model_calls", 30.0, unit="calls")
        allocator.allocate(id2, "model_calls", 50.0, unit="calls")

        summary = dashboard.summary(sample_intent_ids)
        assert summary["total_spend"] == 80.0
        assert summary["total_budget"] == 300.0
        assert "model_calls" in summary["resource_summaries"]
        mc = summary["resource_summaries"]["model_calls"]
        assert mc["total_spent"] == 80.0
        assert mc["budget_limit"] == 300.0
        assert mc["budget_remaining"] == 220.0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_intent_ids(self, dashboard: ResourceDashboard) -> None:
        spend = dashboard.get_aggregate_spend([])
        assert len(spend) == len(dashboard._allocator.VALID_RESOURCE_TYPES)
        for entry in spend:
            assert entry.total_spent == 0.0

        bottlenecks = dashboard.detect_bottlenecks([])
        assert len(bottlenecks) == 0

        projections = dashboard.project_costs([])
        assert len(projections) == len(dashboard._allocator.VALID_RESOURCE_TYPES)

    def test_zero_budget(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_id: str,
    ) -> None:
        # No budget set, but allocate anyway (should succeed since no limit)
        allocator.allocate(sample_intent_id, "model_calls", 50.0, unit="calls")
        spend = dashboard.get_spend(sample_intent_id, resource_type="model_calls")
        assert len(spend) == 1
        entry = spend[0]
        assert entry.total_spent == 50.0
        assert entry.budget_limit == 0.0
        assert entry.budget_remaining == 0.0
        assert entry.usage_ratio == 0.0  # no budget means ratio is 0

    def test_multiple_resource_types(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_id: str,
    ) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", limit=100.0, unit="calls")
        allocator.set_budget(sample_intent_id, "cpu_time", limit=3600.0, unit="seconds")
        allocator.allocate(sample_intent_id, "model_calls", 30.0, unit="calls")
        allocator.allocate(sample_intent_id, "cpu_time", 120.0, unit="seconds")

        spend = dashboard.get_spend(sample_intent_id)
        model_entry = next(s for s in spend if s.resource_type == "model_calls")
        cpu_entry = next(s for s in spend if s.resource_type == "cpu_time")
        assert model_entry.total_spent == 30.0
        assert cpu_entry.total_spent == 120.0

    def test_dashboard_with_metadata(self, dashboard: ResourceDashboard) -> None:
        meta = {"owner": "test-user", "project": "test-project"}
        record = dashboard.create_dashboard("test-dashboard", metadata=meta)
        assert record.metadata == meta
        fetched = dashboard.get_dashboard(record.dashboard_id)
        assert fetched is not None
        assert fetched.metadata == meta

    def test_snapshot_with_metadata(
        self,
        dashboard: ResourceDashboard,
        allocator: ResourceAllocator,
        sample_intent_ids: list[str],
    ) -> None:
        dash_record = dashboard.create_dashboard("test-dashboard")
        meta = {"reason": "scheduled capture"}
        snapshot = dashboard.take_snapshot(
            dash_record.dashboard_id, sample_intent_ids, metadata=meta
        )
        assert snapshot.metadata == meta
        fetched = dashboard.get_snapshot(snapshot.snapshot_id)
        assert fetched is not None
        assert fetched.metadata == meta
