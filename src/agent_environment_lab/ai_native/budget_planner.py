"""
BudgetPlanner: allocate budget across subcontracts and routes for intents.

Provides a deterministic, state-machine-based planner that takes an intent's
total budget and allocates it across subcontracts (via contracts) and routes
(via mesh router candidates). Supports explicit allocation states that can be
inspected, replayed, or verified by later waves.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_ALLOCATION_TYPES = frozenset({"subcontract", "route"})
VALID_ALLOCATION_STATUSES = frozenset({"pending", "committed", "released", "revoked"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BudgetPlannerError(Exception):
    """Base exception for BudgetPlanner errors."""
    pass


class InsufficientBudgetError(BudgetPlannerError):
    """Raised when there is not enough budget remaining for an allocation."""

    def __init__(self, intent_id: str, requested: float, remaining: float) -> None:
        self.intent_id = intent_id
        self.requested = requested
        self.remaining = remaining
        super().__init__(
            f"Insufficient budget for intent '{intent_id}': "
            f"requested {requested}, remaining {remaining}"
        )


class AllocationNotFoundError(BudgetPlannerError):
    """Raised when an allocation is not found."""

    def __init__(self, allocation_id: str) -> None:
        self.allocation_id = allocation_id
        super().__init__(f"Allocation not found: {allocation_id!r}")


class InvalidAllocationTypeError(BudgetPlannerError):
    """Raised when an invalid allocation type is used."""

    def __init__(self, allocation_type: str) -> None:
        self.allocation_type = allocation_type
        super().__init__(f"Invalid allocation type: {allocation_type!r}")


class InvalidStatusTransitionError(BudgetPlannerError):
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
class BudgetAllocation:
    """A single budget allocation record."""
    allocation_id: str
    intent_id: str
    allocation_type: str  # "subcontract" or "route"
    target_ref: str  # contract_id or route_id
    amount: float
    status: str  # pending, committed, released, revoked
    created_at: str
    updated_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BudgetPlan:
    """A complete budget plan for an intent."""
    intent_id: str
    total_budget: float
    allocated: float
    remaining: float
    allocations: list[BudgetAllocation] = field(default_factory=list)


@dataclass
class BudgetEvent:
    """A state transition event for a budget allocation."""
    event_id: str
    allocation_id: str
    intent_id: str
    allocation_type: str
    from_status: str
    to_status: str
    amount: float
    reason: str
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_allocation_type(allocation_type: str) -> None:
    if allocation_type not in VALID_ALLOCATION_TYPES:
        raise InvalidAllocationTypeError(allocation_type)


# ---------------------------------------------------------------------------
# Valid status transitions for allocations
# ---------------------------------------------------------------------------

_VALID_ALLOCATION_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"committed", "revoked"}),
    "committed": frozenset({"released", "revoked"}),
    "released": frozenset(),
    "revoked": frozenset(),
}


def _validate_allocation_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_ALLOCATION_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError("?", from_status, to_status)


# ---------------------------------------------------------------------------
# BudgetPlanner
# ---------------------------------------------------------------------------


class BudgetPlanner:
    """
    SQLite-backed budget planner for intents.

    Manages budget allocation across subcontracts and routes with explicit
    state transitions recorded as events. Thread-safe.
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
            CREATE TABLE IF NOT EXISTS budget_allocations (
                allocation_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                allocation_type TEXT NOT NULL,
                target_ref TEXT NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS budget_events (
                event_id TEXT PRIMARY KEY,
                allocation_id TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                allocation_type TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                amount REAL NOT NULL DEFAULT 0.0,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_budget_allocations_intent
            ON budget_allocations(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_budget_allocations_type
            ON budget_allocations(allocation_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_budget_allocations_status
            ON budget_allocations(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_budget_events_allocation
            ON budget_events(allocation_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_budget_events_intent
            ON budget_events(intent_id)
        """)
        self._conn.commit()

    def _row_to_allocation(self, row: sqlite3.Row) -> BudgetAllocation:
        return BudgetAllocation(
            allocation_id=row["allocation_id"],
            intent_id=row["intent_id"],
            allocation_type=row["allocation_type"],
            target_ref=row["target_ref"],
            amount=row["amount"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> BudgetEvent:
        return BudgetEvent(
            event_id=row["event_id"],
            allocation_id=row["allocation_id"],
            intent_id=row["intent_id"],
            allocation_type=row["allocation_type"],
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
        allocation_type: str,
        from_status: str,
        to_status: str,
        amount: float = 0.0,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> BudgetEvent:
        event = BudgetEvent(
            event_id=_generate_id(),
            allocation_id=allocation_id,
            intent_id=intent_id,
            allocation_type=allocation_type,
            from_status=from_status,
            to_status=to_status,
            amount=amount,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO budget_events
               (event_id, allocation_id, intent_id, allocation_type,
                from_status, to_status, amount, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.allocation_id,
                event.intent_id,
                event.allocation_type,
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

    def get_plan(self, intent_id: str) -> BudgetPlan:
        """Get the current budget plan for an intent.

        Computes total allocated and remaining from all allocations
        (including pending, committed, and released). Revoked allocations
        are excluded from the allocated sum.

        Args:
            intent_id: The intent ID.

        Returns:
            A BudgetPlan with total_budget, allocated, remaining, and allocations.
        """
        with self._lock:
            cur = self._conn.cursor()
            # Sum amounts for non-revoked allocations
            cur.execute(
                """SELECT COALESCE(SUM(amount), 0.0) as total_allocated
                   FROM budget_allocations
                   WHERE intent_id = ? AND status != 'revoked'""",
                (intent_id,),
            )
            row = cur.fetchone()
            allocated = row["total_allocated"] if row else 0.0

            # Get all allocations
            cur.execute(
                "SELECT * FROM budget_allocations WHERE intent_id = ? ORDER BY created_at",
                (intent_id,),
            )
            allocations = [self._row_to_allocation(r) for r in cur.fetchall()]

            # Total budget is the sum of all committed/released amounts plus remaining
            # We derive total_budget as the maximum of (allocated + any pending amounts)
            # For simplicity, we track total_budget as the sum of all non-revoked allocations
            # plus any explicitly set budget (stored in metadata of first allocation or via set_budget)
            total_budget = allocated

            return BudgetPlan(
                intent_id=intent_id,
                total_budget=total_budget,
                allocated=allocated,
                remaining=total_budget - allocated,
                allocations=allocations,
            )

    def set_budget(self, intent_id: str, total_budget: float) -> None:
        """Set the total budget for an intent.

        This creates a special allocation record with type 'budget' to track
        the total budget. If one already exists, it updates the amount.

        Args:
            intent_id: The intent ID.
            total_budget: The total budget amount (must be >= 0).

        Raises:
            ValueError: If total_budget is negative.
        """
        if total_budget < 0:
            raise ValueError(f"Total budget must be non-negative, got {total_budget}")

        with self._lock:
            cur = self._conn.cursor()
            # Check if a budget marker already exists
            cur.execute(
                "SELECT * FROM budget_allocations WHERE intent_id = ? AND allocation_type = 'budget'",
                (intent_id,),
            )
            existing = cur.fetchone()
            now = _now_iso()
            if existing:
                cur.execute(
                    "UPDATE budget_allocations SET amount = ?, updated_at = ? WHERE allocation_id = ?",
                    (total_budget, now, existing["allocation_id"]),
                )
            else:
                allocation_id = _generate_id()
                cur.execute(
                    """INSERT INTO budget_allocations
                       (allocation_id, intent_id, allocation_type, target_ref, amount, status, created_at, updated_at, metadata)
                       VALUES (?, ?, 'budget', '', ?, 'committed', ?, ?, '{}')""",
                    (allocation_id, intent_id, total_budget, now, now),
                )
                self._record_event(
                    allocation_id=allocation_id,
                    intent_id=intent_id,
                    allocation_type="budget",
                    from_status="",
                    to_status="committed",
                    amount=total_budget,
                    reason="budget set",
                )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def allocate(
        self,
        intent_id: str,
        allocation_type: str,
        target_ref: str,
        amount: float,
        metadata: Optional[dict[str, Any]] = None,
    ) -> BudgetAllocation:
        """Allocate budget for a subcontract or route.

        Checks that the total allocated (including this new allocation) does not
        exceed the total budget. Raises InsufficientBudgetError if it would.

        Args:
            intent_id: The intent ID.
            allocation_type: 'subcontract' or 'route'.
            target_ref: Reference to the contract or route (e.g., contract_id or route_id).
            amount: The amount to allocate (must be >= 0).
            metadata: Optional metadata dict.

        Returns:
            The created BudgetAllocation with status 'pending'.

        Raises:
            InvalidAllocationTypeError: If allocation_type is invalid.
            ValueError: If amount is negative.
            InsufficientBudgetError: If the budget would be exceeded.
        """
        _validate_allocation_type(allocation_type)
        if amount < 0:
            raise ValueError(f"Allocation amount must be non-negative, got {amount}")

        with self._lock:
            # Get current plan to check budget
            plan = self.get_plan(intent_id)
            # total_budget is the sum of all non-revoked allocations (including budget marker)
            # We need to compute the actual budget from the budget marker
            cur = self._conn.cursor()
            cur.execute(
                "SELECT COALESCE(SUM(amount), 0.0) FROM budget_allocations WHERE intent_id = ? AND allocation_type = 'budget' AND status = 'committed'",
                (intent_id,),
            )
            total_budget_row = cur.fetchone()
            total_budget = total_budget_row[0] if total_budget_row else 0.0

            # Compute currently allocated (non-revoked, excluding budget markers)
            cur.execute(
                "SELECT COALESCE(SUM(amount), 0.0) FROM budget_allocations WHERE intent_id = ? AND allocation_type != 'budget' AND status != 'revoked'",
                (intent_id,),
            )
            allocated_row = cur.fetchone()
            allocated = allocated_row[0] if allocated_row else 0.0

            if total_budget > 0 and allocated + amount > total_budget:
                raise InsufficientBudgetError(intent_id, amount, total_budget - allocated)

            # Create allocation
            allocation_id = _generate_id()
            now = _now_iso()
            meta_json = json.dumps(metadata or {}, sort_keys=True)
            cur.execute(
                """INSERT INTO budget_allocations
                   (allocation_id, intent_id, allocation_type, target_ref, amount, status, created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
                (allocation_id, intent_id, allocation_type, target_ref, amount, now, now, meta_json),
            )
            self._conn.commit()

            allocation = BudgetAllocation(
                allocation_id=allocation_id,
                intent_id=intent_id,
                allocation_type=allocation_type,
                target_ref=target_ref,
                amount=amount,
                status="pending",
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

            self._record_event(
                allocation_id=allocation_id,
                intent_id=intent_id,
                allocation_type=allocation_type,
                from_status="",
                to_status="pending",
                amount=amount,
                reason="allocated",
                metadata=metadata,
            )

            return allocation

    def get_allocation(self, allocation_id: str) -> Optional[BudgetAllocation]:
        """Get an allocation by its ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM budget_allocations WHERE allocation_id = ?",
            (allocation_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_allocation(row)

    def require_allocation(self, allocation_id: str) -> BudgetAllocation:
        """Get an allocation or raise AllocationNotFoundError."""
        allocation = self.get_allocation(allocation_id)
        if allocation is None:
            raise AllocationNotFoundError(allocation_id)
        return allocation

    def list_allocations(
        self,
        intent_id: Optional[str] = None,
        allocation_type: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[BudgetAllocation]:
        """List allocations with optional filters."""
        query = "SELECT * FROM budget_allocations WHERE 1=1"
        params: list[Any] = []
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if allocation_type is not None:
            _validate_allocation_type(allocation_type)
            query += " AND allocation_type = ?"
            params.append(allocation_type)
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
    ) -> BudgetAllocation:
        """Internal: transition an allocation's status. Caller must hold lock."""
        allocation = self.require_allocation(allocation_id)
        _validate_allocation_transition(allocation.status, new_status)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE budget_allocations SET status = ?, updated_at = ? WHERE allocation_id = ?",
            (new_status, now, allocation_id),
        )
        self._conn.commit()

        self._record_event(
            allocation_id=allocation_id,
            intent_id=allocation.intent_id,
            allocation_type=allocation.allocation_type,
            from_status=allocation.status,
            to_status=new_status,
            amount=allocation.amount,
            reason=reason,
            metadata=metadata,
        )

        allocation.status = new_status
        allocation.updated_at = now
        return allocation

    def commit_allocation(
        self,
        allocation_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> BudgetAllocation:
        """Commit a pending allocation (e.g., after contract is accepted or route is chosen)."""
        with self._lock:
            return self._transition_allocation(
                allocation_id, "committed", reason=reason, metadata=metadata
            )

    def release_allocation(
        self,
        allocation_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> BudgetAllocation:
        """Release a committed allocation (e.g., after work is completed and settled)."""
        with self._lock:
            return self._transition_allocation(
                allocation_id, "released", reason=reason, metadata=metadata
            )

    def revoke_allocation(
        self,
        allocation_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> BudgetAllocation:
        """Revoke an allocation (e.g., contract failed or route abandoned)."""
        with self._lock:
            return self._transition_allocation(
                allocation_id, "revoked", reason=reason, metadata=metadata
            )

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def allocation_events(
        self,
        allocation_id: Optional[str] = None,
        intent_id: Optional[str] = None,
    ) -> list[BudgetEvent]:
        """Get allocation events, optionally filtered."""
        query = "SELECT * FROM budget_events WHERE 1=1"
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

    def all_events(self) -> list[BudgetEvent]:
        """Get all budget events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM budget_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
