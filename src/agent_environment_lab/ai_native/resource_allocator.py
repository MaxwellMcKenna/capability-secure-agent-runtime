"""
ResourceAllocator: track model calls, CPU time, wall time, storage, money credits,
and human attention budget per intent.

Provides a SQLite-backed allocator that records resource usage and enforces
budget limits per intent. Supports explicit state transitions that can be
inspected, replayed, or verified by later waves.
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


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_RESOURCE_TYPES = frozenset({
    "model_calls",
    "cpu_time",
    "wall_time",
    "storage",
    "money_credits",
    "human_attention",
})

VALID_ALLOCATION_STATUSES = frozenset({
    "active",
    "exhausted",
    "revoked",
    "expired",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ResourceAllocatorError(Exception):
    """Base exception for ResourceAllocator errors."""
    pass


class UnknownResourceTypeError(ResourceAllocatorError):
    """Raised when an unknown resource type is used."""

    def __init__(self, resource_type: str) -> None:
        self.resource_type = resource_type
        super().__init__(f"Unknown resource type: {resource_type!r}")


class BudgetExhaustedError(ResourceAllocatorError):
    """Raised when a budget is exhausted."""

    def __init__(self, intent_id: str, resource_type: str, used: float, limit: float) -> None:
        self.intent_id = intent_id
        self.resource_type = resource_type
        self.used = used
        self.limit = limit
        super().__init__(
            f"Budget exhausted for intent '{intent_id}' on resource '{resource_type}': "
            f"used {used}, limit {limit}"
        )


class AllocationNotFoundError(ResourceAllocatorError):
    """Raised when an allocation is not found."""

    def __init__(self, allocation_id: str) -> None:
        self.allocation_id = allocation_id
        super().__init__(f"Allocation not found: {allocation_id!r}")


class InvalidStatusTransitionError(ResourceAllocatorError):
    """Raised when an invalid status transition is attempted."""

    def __init__(self, allocation_id: str, from_status: str, to_status: str) -> None:
        self.allocation_id = allocation_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition allocation '{allocation_id}' from '{from_status}' to '{to_status}'"
        )


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ResourceBudget:
    """A budget for a single resource type per intent."""
    resource_type: str
    limit: float
    unit: str = ""
    description: str = ""


@dataclass
class ResourceAllocation:
    """A single resource allocation record."""
    allocation_id: str
    intent_id: str
    resource_type: str
    amount: float
    unit: str
    status: str  # active, exhausted, revoked, expired
    budget_limit: float
    budget_used_before: float
    budget_used_after: float
    created_at: float
    updated_at: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ResourceUsage:
    """Aggregated resource usage for an intent."""
    intent_id: str
    resource_type: str
    total_used: float
    unit: str
    budget_limit: float
    remaining: float
    allocation_count: int


@dataclass
class AllocationEvent:
    """A state transition event for a resource allocation."""
    event_id: str
    allocation_id: str
    intent_id: str
    resource_type: str
    from_status: str
    to_status: str
    amount: float
    reason: str
    timestamp: float
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_resource_type(resource_type: str) -> None:
    if resource_type not in VALID_RESOURCE_TYPES:
        raise UnknownResourceTypeError(resource_type)


# ---------------------------------------------------------------------------
# Valid status transitions for allocations
# ---------------------------------------------------------------------------

_VALID_ALLOCATION_TRANSITIONS: dict[str, frozenset[str]] = {
    "active": frozenset({"exhausted", "revoked", "expired"}),
    "exhausted": frozenset({"revoked", "expired"}),
    "revoked": frozenset(),
    "expired": frozenset(),
}


def _validate_allocation_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_ALLOCATION_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError("?", from_status, to_status)


# ---------------------------------------------------------------------------
# ResourceAllocator
# ---------------------------------------------------------------------------


class ResourceAllocator:
    """
    SQLite-backed resource allocator that tracks model calls, CPU time,
    wall time, storage, money credits, and human attention budget per intent.

    Thread-safe. Maintains budgets per intent and records allocations with
    explicit state transitions that can be inspected, replayed, or verified.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS resource_budgets (
                intent_id TEXT NOT NULL,
                resource_type TEXT NOT NULL,
                limit_amount REAL NOT NULL,
                unit TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (intent_id, resource_type)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS resource_allocations (
                allocation_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                resource_type TEXT NOT NULL,
                amount REAL NOT NULL,
                unit TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                budget_limit REAL NOT NULL,
                budget_used_before REAL NOT NULL,
                budget_used_after REAL NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS allocation_events (
                event_id TEXT PRIMARY KEY,
                allocation_id TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                resource_type TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                amount REAL NOT NULL DEFAULT 0.0,
                reason TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_resource_budgets_intent
            ON resource_budgets(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_resource_allocations_intent
            ON resource_allocations(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_resource_allocations_type
            ON resource_allocations(resource_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_resource_allocations_status
            ON resource_allocations(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_allocation_events_allocation
            ON allocation_events(allocation_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_allocation_events_intent
            ON allocation_events(intent_id)
        """)
        self._conn.commit()

    def _row_to_budget(self, row: sqlite3.Row) -> ResourceBudget:
        return ResourceBudget(
            resource_type=row["resource_type"],
            limit=row["limit_amount"],
            unit=row["unit"],
            description=row["description"],
        )

    def _row_to_allocation(self, row: sqlite3.Row) -> ResourceAllocation:
        return ResourceAllocation(
            allocation_id=row["allocation_id"],
            intent_id=row["intent_id"],
            resource_type=row["resource_type"],
            amount=row["amount"],
            unit=row["unit"],
            status=row["status"],
            budget_limit=row["budget_limit"],
            budget_used_before=row["budget_used_before"],
            budget_used_after=row["budget_used_after"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> AllocationEvent:
        return AllocationEvent(
            event_id=row["event_id"],
            allocation_id=row["allocation_id"],
            intent_id=row["intent_id"],
            resource_type=row["resource_type"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            amount=row["amount"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        allocation_id: str,
        intent_id: str,
        resource_type: str,
        from_status: str,
        to_status: str,
        amount: float = 0.0,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AllocationEvent:
        event = AllocationEvent(
            event_id=_generate_id(),
            allocation_id=allocation_id,
            intent_id=intent_id,
            resource_type=resource_type,
            from_status=from_status,
            to_status=to_status,
            amount=amount,
            reason=reason,
            timestamp=_now_timestamp(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO allocation_events
               (event_id, allocation_id, intent_id, resource_type,
                from_status, to_status, amount, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.allocation_id,
                event.intent_id,
                event.resource_type,
                event.from_status,
                event.to_status,
                event.amount,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # Budget management
    # ------------------------------------------------------------------

    def set_budget(
        self,
        intent_id: str,
        resource_type: str,
        limit: float,
        unit: str = "",
        description: str = "",
    ) -> ResourceBudget:
        """Set or update a budget for a resource type on an intent.

        Args:
            intent_id: The intent ID.
            resource_type: One of the valid resource types.
            limit: The budget limit (must be >= 0).
            unit: Optional unit string (e.g., "calls", "seconds", "bytes", "credits").
            description: Optional description.

        Returns:
            The created/updated ResourceBudget.

        Raises:
            UnknownResourceTypeError: If resource_type is invalid.
            ValueError: If limit is negative.
        """
        _validate_resource_type(resource_type)
        if limit < 0:
            raise ValueError(f"Budget limit must be non-negative, got {limit}")

        now = _now_timestamp()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT OR REPLACE INTO resource_budgets
                   (intent_id, resource_type, limit_amount, unit, description, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, COALESCE(
                       (SELECT created_at FROM resource_budgets WHERE intent_id = ? AND resource_type = ?),
                       ?
                   ), ?)""",
                (intent_id, resource_type, limit, unit, description,
                 intent_id, resource_type, now, now),
            )
            self._conn.commit()

            return ResourceBudget(
                resource_type=resource_type,
                limit=limit,
                unit=unit,
                description=description,
            )

    def get_budget(self, intent_id: str, resource_type: str) -> Optional[ResourceBudget]:
        """Get the budget for a resource type on an intent.

        Returns None if no budget is set.
        """
        _validate_resource_type(resource_type)
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM resource_budgets WHERE intent_id = ? AND resource_type = ?",
            (intent_id, resource_type),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_budget(row)

    def list_budgets(self, intent_id: Optional[str] = None) -> list[ResourceBudget]:
        """List all budgets, optionally filtered by intent_id."""
        query = "SELECT * FROM resource_budgets"
        params: list[Any] = []
        if intent_id is not None:
            query += " WHERE intent_id = ?"
            params.append(intent_id)
        query += " ORDER BY intent_id, resource_type"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_budget(row) for row in cur.fetchall()]

    def remove_budget(self, intent_id: str, resource_type: str) -> bool:
        """Remove a budget. Returns True if removed, False if not found."""
        _validate_resource_type(resource_type)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "DELETE FROM resource_budgets WHERE intent_id = ? AND resource_type = ?",
                (intent_id, resource_type),
            )
            self._conn.commit()
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Usage tracking
    # ------------------------------------------------------------------

    def get_usage(self, intent_id: str, resource_type: str) -> ResourceUsage:
        """Get aggregated resource usage for an intent and resource type.

        Returns a ResourceUsage with total_used, remaining budget, etc.
        If no budget is set, budget_limit is 0 and remaining is 0.
        """
        _validate_resource_type(resource_type)
        budget = self.get_budget(intent_id, resource_type)
        budget_limit = budget.limit if budget is not None else 0.0
        unit = budget.unit if budget is not None else ""

        cur = self._conn.cursor()
        cur.execute(
            """SELECT COALESCE(SUM(amount), 0.0) as total, COUNT(*) as cnt
               FROM resource_allocations
               WHERE intent_id = ? AND resource_type = ? AND status = 'active'""",
            (intent_id, resource_type),
        )
        row = cur.fetchone()
        total_used = row["total"] if row else 0.0
        allocation_count = row["cnt"] if row else 0
        remaining = max(0.0, budget_limit - total_used)

        return ResourceUsage(
            intent_id=intent_id,
            resource_type=resource_type,
            total_used=total_used,
            unit=unit,
            budget_limit=budget_limit,
            remaining=remaining,
            allocation_count=allocation_count,
        )

    def get_all_usage(self, intent_id: str) -> dict[str, ResourceUsage]:
        """Get usage for all resource types for an intent."""
        result: dict[str, ResourceUsage] = {}
        for resource_type in VALID_RESOURCE_TYPES:
            result[resource_type] = self.get_usage(intent_id, resource_type)
        return result

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def allocate(
        self,
        intent_id: str,
        resource_type: str,
        amount: float,
        unit: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ResourceAllocation:
        """Allocate a resource amount for an intent.

        Checks the budget: if the total used + amount would exceed the budget
        limit, raises BudgetExhaustedError.

        Args:
            intent_id: The intent ID.
            resource_type: One of the valid resource types.
            amount: The amount to allocate (must be >= 0).
            unit: Optional unit string.
            metadata: Optional metadata dict.

        Returns:
            The created ResourceAllocation with status 'active'.

        Raises:
            UnknownResourceTypeError: If resource_type is invalid.
            ValueError: If amount is negative.
            BudgetExhaustedError: If the budget would be exceeded.
        """
        _validate_resource_type(resource_type)
        if amount < 0:
            raise ValueError(f"Allocation amount must be non-negative, got {amount}")

        with self._lock:
            # Get current usage
            usage = self.get_usage(intent_id, resource_type)
            budget_limit = usage.budget_limit

            # Check budget if a limit is set
            if budget_limit > 0:
                new_total = usage.total_used + amount
                if new_total > budget_limit:
                    raise BudgetExhaustedError(
                        intent_id, resource_type, new_total, budget_limit
                    )

            # Create allocation
            allocation_id = _generate_id()
            now = _now_timestamp()
            budget_used_before = usage.total_used
            budget_used_after = budget_used_before + amount

            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO resource_allocations
                   (allocation_id, intent_id, resource_type, amount, unit, status,
                    budget_limit, budget_used_before, budget_used_after,
                    created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, 'active', ?, ?, ?, ?, ?, ?)""",
                (
                    allocation_id,
                    intent_id,
                    resource_type,
                    amount,
                    unit,
                    budget_limit,
                    budget_used_before,
                    budget_used_after,
                    now,
                    now,
                    json.dumps(metadata or {}, sort_keys=True),
                ),
            )
            self._conn.commit()

            allocation = ResourceAllocation(
                allocation_id=allocation_id,
                intent_id=intent_id,
                resource_type=resource_type,
                amount=amount,
                unit=unit,
                status="active",
                budget_limit=budget_limit,
                budget_used_before=budget_used_before,
                budget_used_after=budget_used_after,
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

            self._record_event(
                allocation_id=allocation_id,
                intent_id=intent_id,
                resource_type=resource_type,
                from_status="",
                to_status="active",
                amount=amount,
                reason="allocated",
                metadata=metadata,
            )

            return allocation

    def get_allocation(self, allocation_id: str) -> Optional[ResourceAllocation]:
        """Get an allocation by its ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM resource_allocations WHERE allocation_id = ?",
            (allocation_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_allocation(row)

    def require_allocation(self, allocation_id: str) -> ResourceAllocation:
        """Get an allocation or raise AllocationNotFoundError."""
        allocation = self.get_allocation(allocation_id)
        if allocation is None:
            raise AllocationNotFoundError(allocation_id)
        return allocation

    def list_allocations(
        self,
        intent_id: Optional[str] = None,
        resource_type: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[ResourceAllocation]:
        """List allocations with optional filters."""
        query = "SELECT * FROM resource_allocations WHERE 1=1"
        params: list[Any] = []
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if resource_type is not None:
            _validate_resource_type(resource_type)
            query += " AND resource_type = ?"
            params.append(resource_type)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_allocation(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Allocation status transitions
    # ------------------------------------------------------------------

    def _transition_allocation(
        self,
        allocation_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ResourceAllocation:
        """Internal: transition an allocation's status. Caller must hold lock."""
        allocation = self.require_allocation(allocation_id)
        _validate_allocation_transition(allocation.status, new_status)

        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE resource_allocations SET status = ?, updated_at = ? WHERE allocation_id = ?",
            (new_status, now, allocation_id),
        )
        self._conn.commit()

        self._record_event(
            allocation_id=allocation_id,
            intent_id=allocation.intent_id,
            resource_type=allocation.resource_type,
            from_status=allocation.status,
            to_status=new_status,
            amount=allocation.amount,
            reason=reason,
            metadata=metadata,
        )

        allocation.status = new_status
        allocation.updated_at = now
        return allocation

    def exhaust_allocation(
        self,
        allocation_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ResourceAllocation:
        """Mark an allocation as exhausted (resource fully consumed)."""
        with self._lock:
            return self._transition_allocation(
                allocation_id, "exhausted", reason=reason, metadata=metadata
            )

    def revoke_allocation(
        self,
        allocation_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ResourceAllocation:
        """Revoke an allocation (e.g., due to policy violation)."""
        with self._lock:
            return self._transition_allocation(
                allocation_id, "revoked", reason=reason, metadata=metadata
            )

    def expire_allocation(
        self,
        allocation_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ResourceAllocation:
        """Expire an allocation (e.g., TTL reached)."""
        with self._lock:
            return self._transition_allocation(
                allocation_id, "expired", reason=reason, metadata=metadata
            )

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def allocation_events(
        self,
        allocation_id: Optional[str] = None,
        intent_id: Optional[str] = None,
    ) -> list[AllocationEvent]:
        """Get allocation events, optionally filtered."""
        query = "SELECT * FROM allocation_events WHERE 1=1"
        params: list[Any] = []
        if allocation_id is not None:
            query += " AND allocation_id = ?"
            params.append(allocation_id)
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[AllocationEvent]:
        """Get all allocation events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM allocation_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
