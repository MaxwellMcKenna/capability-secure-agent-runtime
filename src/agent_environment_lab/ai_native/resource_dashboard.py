"""
ResourceDashboard: track spend, budgets, bottlenecks, and projected cost.

Provides a SQLite-backed dashboard that aggregates resource usage data from
ResourceAllocator and CostModel to produce spend summaries, budget comparisons,
bottleneck detection, and cost projections. Supports explicit state transitions
that can be inspected, replayed, or verified by later waves.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    ResourceUsage,
    VALID_RESOURCE_TYPES,
)
from agent_environment_lab.ai_native.cost_model import CostModel, CostEstimate


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_PROJECTION_HORIZON_HOURS = 24
BOTTLENECK_THRESHOLD_RATIO = 0.8  # 80% usage triggers bottleneck warning

VALID_DASHBOARD_STATUSES = frozenset({
    "active",
    "archived",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ResourceDashboardError(Exception):
    """Base exception for ResourceDashboard errors."""
    pass


class UnknownMetricError(ResourceDashboardError):
    """Raised when an unknown metric name is used."""

    def __init__(self, metric: str) -> None:
        self.metric = metric
        super().__init__(f"Unknown metric: {metric!r}")


class DashboardNotFoundError(ResourceDashboardError):
    """Raised when a dashboard is not found."""

    def __init__(self, dashboard_id: str) -> None:
        self.dashboard_id = dashboard_id
        super().__init__(f"Dashboard not found: {dashboard_id!r}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SpendEntry:
    """A single spend record for a resource type over a time window."""
    resource_type: str
    total_spent: float
    unit: str
    budget_limit: float
    budget_remaining: float
    usage_ratio: float  # 0.0 to 1.0
    allocation_count: int
    window_start: float
    window_end: float


@dataclass
class Bottleneck:
    """A detected bottleneck for a resource type."""
    resource_type: str
    usage_ratio: float
    threshold: float
    message: str
    intent_ids: list[str] = field(default_factory=list)


@dataclass
class CostProjection:
    """Projected cost for a resource type over a future time window."""
    resource_type: str
    projected_cost: float
    unit: str
    current_burn_rate: float  # per hour
    projected_remaining_budget: float
    projected_exhaustion_hours: Optional[float]  # None if no exhaustion
    confidence: float  # 0.0 to 1.0


@dataclass
class DashboardSnapshot:
    """A point-in-time snapshot of the resource dashboard."""
    snapshot_id: str
    dashboard_id: str
    created_at: float
    spend_entries: list[SpendEntry] = field(default_factory=list)
    bottlenecks: list[Bottleneck] = field(default_factory=list)
    projections: list[CostProjection] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DashboardRecord:
    """A dashboard record with metadata."""
    dashboard_id: str
    name: str
    status: str  # active, archived
    created_at: float
    updated_at: float
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_metric(metric: str) -> None:
    if metric not in VALID_RESOURCE_TYPES:
        raise UnknownMetricError(metric)


# ---------------------------------------------------------------------------
# ResourceDashboard
# ---------------------------------------------------------------------------


class ResourceDashboard:
    """
    SQLite-backed resource dashboard that tracks spend, budgets, bottlenecks,
    and projected cost.

    Thread-safe. Aggregates data from ResourceAllocator and CostModel to
    produce snapshots with spend summaries, bottleneck detection, and cost
    projections. Supports explicit state transitions that can be inspected,
    replayed, or verified by later waves.
    """

    def __init__(self, db_path: str, allocator: ResourceAllocator) -> None:
        self._db_path = db_path
        self._allocator = allocator
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS dashboards (
                dashboard_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS dashboard_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                dashboard_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                data TEXT NOT NULL DEFAULT '{}',
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (dashboard_id) REFERENCES dashboards(dashboard_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_dashboards_status
            ON dashboards(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_dashboard_snapshots_dashboard
            ON dashboard_snapshots(dashboard_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_dashboard_snapshots_created
            ON dashboard_snapshots(created_at DESC)
        """)
        self._conn.commit()

    def _row_to_dashboard(self, row: sqlite3.Row) -> DashboardRecord:
        return DashboardRecord(
            dashboard_id=row["dashboard_id"],
            name=row["name"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Dashboard CRUD
    # ------------------------------------------------------------------

    def create_dashboard(
        self,
        name: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DashboardRecord:
        """Create a new dashboard.

        Args:
            name: A human-readable name for the dashboard.
            metadata: Optional metadata dict.

        Returns:
            The created DashboardRecord.

        Raises:
            ValueError: If name is empty.
        """
        if not name:
            raise ValueError("Dashboard name must be non-empty")

        dashboard_id = _generate_id()
        now = _now_timestamp()
        meta_json = json.dumps(metadata or {}, sort_keys=True)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO dashboards
                   (dashboard_id, name, status, created_at, updated_at, metadata)
                   VALUES (?, ?, 'active', ?, ?, ?)""",
                (dashboard_id, name, now, now, meta_json),
            )
            self._conn.commit()

        return DashboardRecord(
            dashboard_id=dashboard_id,
            name=name,
            status="active",
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )

    def get_dashboard(self, dashboard_id: str) -> Optional[DashboardRecord]:
        """Get a dashboard by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM dashboards WHERE dashboard_id = ?",
            (dashboard_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_dashboard(row)

    def require_dashboard(self, dashboard_id: str) -> DashboardRecord:
        """Get a dashboard or raise DashboardNotFoundError."""
        dashboard = self.get_dashboard(dashboard_id)
        if dashboard is None:
            raise DashboardNotFoundError(dashboard_id)
        return dashboard

    def list_dashboards(
        self,
        status: Optional[str] = None,
    ) -> list[DashboardRecord]:
        """List dashboards, optionally filtered by status."""
        query = "SELECT * FROM dashboards WHERE 1=1"
        params: list[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_dashboard(row) for row in cur.fetchall()]

    def archive_dashboard(self, dashboard_id: str) -> DashboardRecord:
        """Archive a dashboard (set status to 'archived')."""
        with self._lock:
            dashboard = self.require_dashboard(dashboard_id)
            now = _now_timestamp()
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE dashboards SET status = 'archived', updated_at = ? WHERE dashboard_id = ?",
                (now, dashboard_id),
            )
            self._conn.commit()
            dashboard.status = "archived"
            dashboard.updated_at = now
            return dashboard

    def delete_dashboard(self, dashboard_id: str) -> bool:
        """Delete a dashboard and its snapshots.

        Returns True if deleted, False if not found.
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "DELETE FROM dashboard_snapshots WHERE dashboard_id = ?",
                (dashboard_id,),
            )
            cur.execute(
                "DELETE FROM dashboards WHERE dashboard_id = ?",
                (dashboard_id,),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Spend tracking
    # ------------------------------------------------------------------

    def get_spend(
        self,
        intent_id: str,
        resource_type: Optional[str] = None,
    ) -> list[SpendEntry]:
        """Get spend entries for an intent.

        Args:
            intent_id: The intent ID.
            resource_type: Optional resource type filter.

        Returns:
            A list of SpendEntry objects.
        """
        if resource_type is not None:
            _validate_metric(resource_type)
            types = [resource_type]
        else:
            types = list(VALID_RESOURCE_TYPES)

        now = _now_timestamp()
        entries: list[SpendEntry] = []

        for rt in types:
            usage = self._allocator.get_usage(intent_id, rt)
            budget_limit = usage.budget_limit
            total_used = usage.total_used
            remaining = usage.remaining
            usage_ratio = total_used / budget_limit if budget_limit > 0 else 0.0

            entries.append(SpendEntry(
                resource_type=rt,
                total_spent=total_used,
                unit=usage.unit,
                budget_limit=budget_limit,
                budget_remaining=remaining,
                usage_ratio=min(usage_ratio, 1.0),
                allocation_count=usage.allocation_count,
                window_start=0.0,  # from beginning
                window_end=now,
            ))

        return entries

    def get_aggregate_spend(
        self,
        intent_ids: list[str],
        resource_type: Optional[str] = None,
    ) -> list[SpendEntry]:
        """Get aggregate spend across multiple intents.

        Args:
            intent_ids: List of intent IDs.
            resource_type: Optional resource type filter.

        Returns:
            A list of SpendEntry objects aggregated across all intents.
        """
        if resource_type is not None:
            _validate_metric(resource_type)
            types = [resource_type]
        else:
            types = list(VALID_RESOURCE_TYPES)

        now = _now_timestamp()
        entries: list[SpendEntry] = []

        for rt in types:
            total_spent = 0.0
            total_budget = 0.0
            total_allocations = 0
            unit = ""

            for intent_id in intent_ids:
                usage = self._allocator.get_usage(intent_id, rt)
                total_spent += usage.total_used
                total_budget += usage.budget_limit
                total_allocations += usage.allocation_count
                if not unit and usage.unit:
                    unit = usage.unit

            remaining = max(0.0, total_budget - total_spent)
            usage_ratio = total_spent / total_budget if total_budget > 0 else 0.0

            entries.append(SpendEntry(
                resource_type=rt,
                total_spent=total_spent,
                unit=unit,
                budget_limit=total_budget,
                budget_remaining=remaining,
                usage_ratio=min(usage_ratio, 1.0),
                allocation_count=total_allocations,
                window_start=0.0,
                window_end=now,
            ))

        return entries

    # ------------------------------------------------------------------
    # Bottleneck detection
    # ------------------------------------------------------------------

    def detect_bottlenecks(
        self,
        intent_ids: list[str],
        threshold: float = BOTTLENECK_THRESHOLD_RATIO,
    ) -> list[Bottleneck]:
        """Detect resource bottlenecks across intents.

        A bottleneck is flagged when the usage ratio for a resource type
        exceeds the threshold.

        Args:
            intent_ids: List of intent IDs to check.
            threshold: Usage ratio threshold (default 0.8).

        Returns:
            A list of Bottleneck objects.
        """
        bottlenecks: list[Bottleneck] = []

        for rt in VALID_RESOURCE_TYPES:
            total_spent = 0.0
            total_budget = 0.0
            intent_with_usage: list[str] = []

            for intent_id in intent_ids:
                usage = self._allocator.get_usage(intent_id, rt)
                total_spent += usage.total_used
                total_budget += usage.budget_limit
                if usage.total_used > 0:
                    intent_with_usage.append(intent_id)

            usage_ratio = total_spent / total_budget if total_budget > 0 else 0.0

            if usage_ratio >= threshold:
                bottlenecks.append(Bottleneck(
                    resource_type=rt,
                    usage_ratio=round(usage_ratio, 4),
                    threshold=threshold,
                    message=(
                        f"Resource '{rt}' usage ratio {usage_ratio:.1%} "
                        f"exceeds threshold {threshold:.0%}"
                    ),
                    intent_ids=intent_with_usage,
                ))

        return bottlenecks

    # ------------------------------------------------------------------
    # Cost projection
    # ------------------------------------------------------------------

    def project_costs(
        self,
        intent_ids: list[str],
        horizon_hours: float = DEFAULT_PROJECTION_HORIZON_HOURS,
    ) -> list[CostProjection]:
        """Project future costs based on current burn rates.

        Uses the CostModel to estimate future costs. The projection assumes
        linear extrapolation of current spend rates.

        Args:
            intent_ids: List of intent IDs to project costs for.
            horizon_hours: Projection horizon in hours (default 24).

        Returns:
            A list of CostProjection objects.
        """
        if horizon_hours <= 0:
            raise ValueError("horizon_hours must be positive")

        projections: list[CostProjection] = []

        for rt in VALID_RESOURCE_TYPES:
            total_spent = 0.0
            total_budget = 0.0
            unit = ""

            for intent_id in intent_ids:
                usage = self._allocator.get_usage(intent_id, rt)
                total_spent += usage.total_used
                total_budget += usage.budget_limit
                if not unit and usage.unit:
                    unit = usage.unit

            # Calculate burn rate (spent per hour since first allocation)
            # Use a simple model: assume spend is over the lifetime of the allocator
            # For simplicity, we use a fixed burn rate based on total spent and a
            # default time window of 1 hour if no allocations exist.
            allocations = self._allocator.list_allocations(
                intent_id=intent_ids[0] if intent_ids else None,
                resource_type=rt,
            )
            if allocations:
                first_time = min(a.created_at for a in allocations)
                elapsed_hours = max(0.001, (_now_timestamp() - first_time) / 3600.0)
                burn_rate = total_spent / elapsed_hours
            else:
                burn_rate = 0.0

            projected_cost = burn_rate * horizon_hours
            projected_remaining = max(0.0, total_budget - total_spent - projected_cost)

            # Estimate exhaustion time
            if burn_rate > 0 and total_budget > 0:
                remaining_budget = total_budget - total_spent
                projected_exhaustion_hours = remaining_budget / burn_rate
            else:
                projected_exhaustion_hours = None

            # Confidence: higher when we have more data
            if allocations:
                confidence = min(1.0, len(allocations) / 10.0)
            else:
                confidence = 0.1

            projections.append(CostProjection(
                resource_type=rt,
                projected_cost=round(projected_cost, 6),
                unit=unit,
                current_burn_rate=round(burn_rate, 6),
                projected_remaining_budget=round(projected_remaining, 6),
                projected_exhaustion_hours=projected_exhaustion_hours,
                confidence=round(confidence, 4),
            ))

        return projections

    # ------------------------------------------------------------------
    # Snapshots
    # ------------------------------------------------------------------

    def take_snapshot(
        self,
        dashboard_id: str,
        intent_ids: list[str],
        metadata: Optional[dict[str, Any]] = None,
    ) -> DashboardSnapshot:
        """Take a point-in-time snapshot of the dashboard.

        Captures spend entries, bottlenecks, and cost projections for the
        given intents.

        Args:
            dashboard_id: The dashboard ID.
            intent_ids: List of intent IDs to include.
            metadata: Optional metadata dict.

        Returns:
            A DashboardSnapshot with current data.

        Raises:
            DashboardNotFoundError: If the dashboard does not exist.
        """
        self.require_dashboard(dashboard_id)

        spend_entries = self.get_aggregate_spend(intent_ids)
        bottlenecks = self.detect_bottlenecks(intent_ids)
        projections = self.project_costs(intent_ids)

        snapshot_id = _generate_id()
        now = _now_timestamp()

        snapshot = DashboardSnapshot(
            snapshot_id=snapshot_id,
            dashboard_id=dashboard_id,
            created_at=now,
            spend_entries=spend_entries,
            bottlenecks=bottlenecks,
            projections=projections,
            metadata=metadata or {},
        )

        # Serialize for storage
        data = {
            "spend_entries": [
                {
                    "resource_type": s.resource_type,
                    "total_spent": s.total_spent,
                    "unit": s.unit,
                    "budget_limit": s.budget_limit,
                    "budget_remaining": s.budget_remaining,
                    "usage_ratio": s.usage_ratio,
                    "allocation_count": s.allocation_count,
                    "window_start": s.window_start,
                    "window_end": s.window_end,
                }
                for s in spend_entries
            ],
            "bottlenecks": [
                {
                    "resource_type": b.resource_type,
                    "usage_ratio": b.usage_ratio,
                    "threshold": b.threshold,
                    "message": b.message,
                    "intent_ids": b.intent_ids,
                }
                for b in bottlenecks
            ],
            "projections": [
                {
                    "resource_type": p.resource_type,
                    "projected_cost": p.projected_cost,
                    "unit": p.unit,
                    "current_burn_rate": p.current_burn_rate,
                    "projected_remaining_budget": p.projected_remaining_budget,
                    "projected_exhaustion_hours": p.projected_exhaustion_hours,
                    "confidence": p.confidence,
                }
                for p in projections
            ],
        }

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO dashboard_snapshots
                   (snapshot_id, dashboard_id, created_at, data, metadata)
                   VALUES (?, ?, ?, ?, ?)""",
                (
                    snapshot_id,
                    dashboard_id,
                    now,
                    json.dumps(data, sort_keys=True),
                    json.dumps(metadata or {}, sort_keys=True),
                ),
            )
            self._conn.commit()

        return snapshot

    def get_snapshot(self, snapshot_id: str) -> Optional[DashboardSnapshot]:
        """Get a snapshot by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM dashboard_snapshots WHERE snapshot_id = ?",
            (snapshot_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None

        data = json.loads(row["data"])
        metadata = json.loads(row["metadata"])

        spend_entries = [
            SpendEntry(**s) for s in data.get("spend_entries", [])
        ]
        bottlenecks = [
            Bottleneck(**b) for b in data.get("bottlenecks", [])
        ]
        projections = [
            CostProjection(**p) for p in data.get("projections", [])
        ]

        return DashboardSnapshot(
            snapshot_id=row["snapshot_id"],
            dashboard_id=row["dashboard_id"],
            created_at=row["created_at"],
            spend_entries=spend_entries,
            bottlenecks=bottlenecks,
            projections=projections,
            metadata=metadata,
        )

    def list_snapshots(
        self,
        dashboard_id: str,
        limit: int = 100,
    ) -> list[DashboardSnapshot]:
        """List snapshots for a dashboard, most recent first."""
        cur = self._conn.cursor()
        cur.execute(
            """SELECT * FROM dashboard_snapshots
               WHERE dashboard_id = ?
               ORDER BY created_at DESC
               LIMIT ?""",
            (dashboard_id, limit),
        )
        snapshots: list[DashboardSnapshot] = []
        for row in cur.fetchall():
            data = json.loads(row["data"])
            metadata = json.loads(row["metadata"])
            snapshots.append(DashboardSnapshot(
                snapshot_id=row["snapshot_id"],
                dashboard_id=row["dashboard_id"],
                created_at=row["created_at"],
                spend_entries=[SpendEntry(**s) for s in data.get("spend_entries", [])],
                bottlenecks=[Bottleneck(**b) for b in data.get("bottlenecks", [])],
                projections=[CostProjection(**p) for p in data.get("projections", [])],
                metadata=metadata,
            ))
        return snapshots

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(
        self,
        intent_ids: list[str],
    ) -> dict[str, Any]:
        """Generate a summary dict of the current dashboard state.

        Args:
            intent_ids: List of intent IDs to summarize.

        Returns:
            A dict with keys:
            - 'total_spend': total spend across all resource types
            - 'total_budget': total budget across all resource types
            - 'bottleneck_count': number of active bottlenecks
            - 'projected_cost': total projected cost
            - 'resource_summaries': per-resource-type summaries
        """
        spend_entries = self.get_aggregate_spend(intent_ids)
        bottlenecks = self.detect_bottlenecks(intent_ids)
        projections = self.project_costs(intent_ids)

        total_spend = sum(s.total_spent for s in spend_entries)
        total_budget = sum(s.budget_limit for s in spend_entries)
        total_projected = sum(p.projected_cost for p in projections)

        resource_summaries: dict[str, dict[str, Any]] = {}
        for s in spend_entries:
            resource_summaries[s.resource_type] = {
                "total_spent": s.total_spent,
                "budget_limit": s.budget_limit,
                "budget_remaining": s.budget_remaining,
                "usage_ratio": s.usage_ratio,
                "unit": s.unit,
            }

        return {
            "total_spend": round(total_spend, 6),
            "total_budget": round(total_budget, 6),
            "bottleneck_count": len(bottlenecks),
            "projected_cost": round(total_projected, 6),
            "resource_summaries": resource_summaries,
        }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
