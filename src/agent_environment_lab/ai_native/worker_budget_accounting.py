"""
Worker budget accounting: track model calls, estimated tokens, wall time,
retry count, rescue count, and budget policy per campaign.

Provides a SQLite-backed accounting ledger that records resource usage
for AI-native worker campaigns. Supports explicit state transitions that
can be inspected, replayed, or verified by later waves.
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

VALID_BUDGET_POLICIES = frozenset({
    "fixed",
    "per_task",
    "unlimited",
})

VALID_ACCOUNTING_STATUSES = frozenset({
    "active",
    "exhausted",
    "revoked",
    "expired",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class WorkerBudgetAccountingError(Exception):
    """Base exception for worker budget accounting errors."""
    pass


class UnknownBudgetPolicyError(WorkerBudgetAccountingError):
    """Raised when an unknown budget policy is used."""

    def __init__(self, policy: str) -> None:
        self.policy = policy
        super().__init__(f"Unknown budget policy: {policy!r}")


class BudgetExhaustedError(WorkerBudgetAccountingError):
    """Raised when a budget is exhausted."""

    def __init__(self, campaign_id: str, resource_type: str, used: float, limit: float) -> None:
        self.campaign_id = campaign_id
        self.resource_type = resource_type
        self.used = used
        self.limit = limit
        super().__init__(
            f"Budget exhausted for campaign '{campaign_id}' on resource '{resource_type}': "
            f"used {used}, limit {limit}"
        )


class CampaignNotFoundError(WorkerBudgetAccountingError):
    """Raised when a campaign is not found."""

    def __init__(self, campaign_id: str) -> None:
        self.campaign_id = campaign_id
        super().__init__(f"Campaign not found: {campaign_id!r}")


class InvalidStatusTransitionError(WorkerBudgetAccountingError):
    """Raised when an invalid status transition is attempted."""

    def __init__(self, campaign_id: str, from_status: str, to_status: str) -> None:
        self.campaign_id = campaign_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition campaign '{campaign_id}' from '{from_status}' to '{to_status}'"
        )


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BudgetPolicy:
    """Budget policy configuration for a campaign."""
    policy_type: str  # fixed, per_task, unlimited
    max_model_calls: int = 0
    max_estimated_tokens: int = 0
    max_wall_time_seconds: float = 0.0
    max_retries: int = 0
    max_rescues: int = 0
    description: str = ""


@dataclass
class WorkerBudgetRecord:
    """A single worker budget accounting record for a campaign."""
    campaign_id: str
    model_calls: int = 0
    estimated_tokens: int = 0
    wall_time_seconds: float = 0.0
    retry_count: int = 0
    rescue_count: int = 0
    budget_policy: str = "unlimited"
    status: str = "active"
    created_at: float = 0.0
    updated_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BudgetUsage:
    """Aggregated budget usage for a campaign."""
    campaign_id: str
    model_calls: int
    estimated_tokens: int
    wall_time_seconds: float
    retry_count: int
    rescue_count: int
    budget_policy: str
    status: str
    model_calls_remaining: int
    estimated_tokens_remaining: int
    wall_time_remaining: float
    retries_remaining: int
    rescues_remaining: int


@dataclass
class AccountingEvent:
    """A state transition event for a worker budget accounting record."""
    event_id: str
    campaign_id: str
    event_type: str  # model_call, token_estimate, wall_time, retry, rescue, status_change
    amount: float = 0.0
    from_status: str = ""
    to_status: str = ""
    reason: str = ""
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_budget_policy(policy: str) -> None:
    if policy not in VALID_BUDGET_POLICIES:
        raise UnknownBudgetPolicyError(policy)


# ---------------------------------------------------------------------------
# Valid status transitions for campaigns
# ---------------------------------------------------------------------------

_VALID_CAMPAIGN_TRANSITIONS: dict[str, frozenset[str]] = {
    "active": frozenset({"exhausted", "revoked", "expired"}),
    "exhausted": frozenset({"revoked", "expired"}),
    "revoked": frozenset(),
    "expired": frozenset(),
}


def _validate_campaign_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_CAMPAIGN_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError("?", from_status, to_status)


# ---------------------------------------------------------------------------
# WorkerBudgetAccounting
# ---------------------------------------------------------------------------


class WorkerBudgetAccounting:
    """
    SQLite-backed worker budget accounting ledger.

    Tracks model calls, estimated tokens, wall time, retry count, rescue count,
    and budget policy per campaign. Thread-safe. Maintains explicit state
    transitions recorded as events for later inspection, replay, or verification.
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
            CREATE TABLE IF NOT EXISTS worker_budget_records (
                campaign_id TEXT PRIMARY KEY,
                model_calls INTEGER NOT NULL DEFAULT 0,
                estimated_tokens INTEGER NOT NULL DEFAULT 0,
                wall_time_seconds REAL NOT NULL DEFAULT 0.0,
                retry_count INTEGER NOT NULL DEFAULT 0,
                rescue_count INTEGER NOT NULL DEFAULT 0,
                budget_policy TEXT NOT NULL DEFAULT 'unlimited',
                status TEXT NOT NULL DEFAULT 'active',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS accounting_events (
                event_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                amount REAL NOT NULL DEFAULT 0.0,
                from_status TEXT NOT NULL DEFAULT '',
                to_status TEXT NOT NULL DEFAULT '',
                reason TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (campaign_id) REFERENCES worker_budget_records(campaign_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_accounting_events_campaign
            ON accounting_events(campaign_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_accounting_events_type
            ON accounting_events(event_type)
        """)
        self._conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> WorkerBudgetRecord:
        return WorkerBudgetRecord(
            campaign_id=row["campaign_id"],
            model_calls=row["model_calls"],
            estimated_tokens=row["estimated_tokens"],
            wall_time_seconds=row["wall_time_seconds"],
            retry_count=row["retry_count"],
            rescue_count=row["rescue_count"],
            budget_policy=row["budget_policy"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> AccountingEvent:
        return AccountingEvent(
            event_id=row["event_id"],
            campaign_id=row["campaign_id"],
            event_type=row["event_type"],
            amount=row["amount"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        campaign_id: str,
        event_type: str,
        amount: float = 0.0,
        from_status: str = "",
        to_status: str = "",
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AccountingEvent:
        event = AccountingEvent(
            event_id=_generate_id(),
            campaign_id=campaign_id,
            event_type=event_type,
            amount=amount,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            timestamp=_now_timestamp(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO accounting_events
               (event_id, campaign_id, event_type, amount, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.campaign_id,
                event.event_type,
                event.amount,
                event.from_status,
                event.to_status,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # Campaign management
    # ------------------------------------------------------------------

    def create_campaign(
        self,
        campaign_id: str,
        budget_policy: str = "unlimited",
        metadata: Optional[dict[str, Any]] = None,
    ) -> WorkerBudgetRecord:
        """Create a new worker budget accounting record for a campaign.

        Args:
            campaign_id: The unique campaign ID.
            budget_policy: One of 'fixed', 'per_task', 'unlimited'.
            metadata: Optional metadata dict.

        Returns:
            The created WorkerBudgetRecord.

        Raises:
            UnknownBudgetPolicyError: If budget_policy is invalid.
            ValueError: If campaign_id is empty or already exists.
        """
        _validate_budget_policy(budget_policy)
        if not campaign_id:
            raise ValueError("campaign_id must be non-empty")

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT 1 FROM worker_budget_records WHERE campaign_id = ?",
                (campaign_id,),
            )
            if cur.fetchone() is not None:
                raise ValueError(f"Campaign '{campaign_id}' already exists")

            now = _now_timestamp()
            meta_json = json.dumps(metadata or {}, sort_keys=True)
            cur.execute(
                """INSERT INTO worker_budget_records
                   (campaign_id, model_calls, estimated_tokens, wall_time_seconds,
                    retry_count, rescue_count, budget_policy, status,
                    created_at, updated_at, metadata)
                   VALUES (?, 0, 0, 0.0, 0, 0, ?, 'active', ?, ?, ?)""",
                (campaign_id, budget_policy, now, now, meta_json),
            )
            self._conn.commit()

            record = WorkerBudgetRecord(
                campaign_id=campaign_id,
                model_calls=0,
                estimated_tokens=0,
                wall_time_seconds=0.0,
                retry_count=0,
                rescue_count=0,
                budget_policy=budget_policy,
                status="active",
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

            self._record_event(
                campaign_id=campaign_id,
                event_type="campaign_created",
                reason="campaign created",
                metadata=metadata,
            )

            return record

    def get_campaign(self, campaign_id: str) -> Optional[WorkerBudgetRecord]:
        """Retrieve a campaign record by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM worker_budget_records WHERE campaign_id = ?",
            (campaign_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def require_campaign(self, campaign_id: str) -> WorkerBudgetRecord:
        """Retrieve a campaign record or raise CampaignNotFoundError."""
        record = self.get_campaign(campaign_id)
        if record is None:
            raise CampaignNotFoundError(campaign_id)
        return record

    def list_campaigns(
        self,
        status: Optional[str] = None,
        budget_policy: Optional[str] = None,
    ) -> list[WorkerBudgetRecord]:
        """List campaign records with optional filters."""
        query = "SELECT * FROM worker_budget_records WHERE 1=1"
        params: list[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if budget_policy is not None:
            _validate_budget_policy(budget_policy)
            query += " AND budget_policy = ?"
            params.append(budget_policy)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Usage tracking
    # ------------------------------------------------------------------

    def get_usage(self, campaign_id: str) -> BudgetUsage:
        """Get aggregated budget usage for a campaign.

        Returns a BudgetUsage with current usage and remaining budget.
        For 'unlimited' policy, remaining values are set to a large sentinel.
        """
        record = self.require_campaign(campaign_id)
        policy = record.budget_policy

        # For unlimited policy, remaining is a large sentinel
        if policy == "unlimited":
            sentinel = 999999999
            return BudgetUsage(
                campaign_id=campaign_id,
                model_calls=record.model_calls,
                estimated_tokens=record.estimated_tokens,
                wall_time_seconds=record.wall_time_seconds,
                retry_count=record.retry_count,
                rescue_count=record.rescue_count,
                budget_policy=policy,
                status=record.status,
                model_calls_remaining=sentinel,
                estimated_tokens_remaining=sentinel,
                wall_time_remaining=float(sentinel),
                retries_remaining=sentinel,
                rescues_remaining=sentinel,
            )

        # For fixed/per_task, we need the budget limits from metadata
        meta = record.metadata
        max_model_calls = meta.get("max_model_calls", 0)
        max_estimated_tokens = meta.get("max_estimated_tokens", 0)
        max_wall_time = meta.get("max_wall_time_seconds", 0.0)
        max_retries = meta.get("max_retries", 0)
        max_rescues = meta.get("max_rescues", 0)

        return BudgetUsage(
            campaign_id=campaign_id,
            model_calls=record.model_calls,
            estimated_tokens=record.estimated_tokens,
            wall_time_seconds=record.wall_time_seconds,
            retry_count=record.retry_count,
            rescue_count=record.rescue_count,
            budget_policy=policy,
            status=record.status,
            model_calls_remaining=max(0, max_model_calls - record.model_calls),
            estimated_tokens_remaining=max(0, max_estimated_tokens - record.estimated_tokens),
            wall_time_remaining=max(0.0, max_wall_time - record.wall_time_seconds),
            retries_remaining=max(0, max_retries - record.retry_count),
            rescues_remaining=max(0, max_rescues - record.rescue_count),
        )

    # ------------------------------------------------------------------
    # Resource accounting
    # ------------------------------------------------------------------

    def record_model_call(
        self,
        campaign_id: str,
        estimated_tokens: int = 0,
        wall_time_seconds: float = 0.0,
        metadata: Optional[dict[str, Any]] = None,
    ) -> WorkerBudgetRecord:
        """Record a model call for a campaign.

        Increments model_calls by 1, adds estimated_tokens and wall_time_seconds.
        Checks budget limits if policy is 'fixed' or 'per_task'.

        Args:
            campaign_id: The campaign ID.
            estimated_tokens: Estimated tokens for this call.
            wall_time_seconds: Wall time for this call.
            metadata: Optional metadata dict.

        Returns:
            The updated WorkerBudgetRecord.

        Raises:
            CampaignNotFoundError: If campaign not found.
            BudgetExhaustedError: If budget would be exceeded.
        """
        if estimated_tokens < 0:
            raise ValueError(f"estimated_tokens must be non-negative, got {estimated_tokens}")
        if wall_time_seconds < 0:
            raise ValueError(f"wall_time_seconds must be non-negative, got {wall_time_seconds}")

        with self._lock:
            record = self.require_campaign(campaign_id)

            # Check budget limits
            if record.budget_policy != "unlimited":
                meta = record.metadata
                max_calls = meta.get("max_model_calls", 0)
                max_tokens = meta.get("max_estimated_tokens", 0)
                max_wall = meta.get("max_wall_time_seconds", 0.0)

                if max_calls > 0 and record.model_calls + 1 > max_calls:
                    raise BudgetExhaustedError(
                        campaign_id, "model_calls", record.model_calls + 1, max_calls
                    )
                if max_tokens > 0 and record.estimated_tokens + estimated_tokens > max_tokens:
                    raise BudgetExhaustedError(
                        campaign_id, "estimated_tokens",
                        record.estimated_tokens + estimated_tokens, max_tokens
                    )
                if max_wall > 0 and record.wall_time_seconds + wall_time_seconds > max_wall:
                    raise BudgetExhaustedError(
                        campaign_id, "wall_time_seconds",
                        record.wall_time_seconds + wall_time_seconds, max_wall
                    )

            now = _now_timestamp()
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE worker_budget_records
                   SET model_calls = model_calls + 1,
                       estimated_tokens = estimated_tokens + ?,
                       wall_time_seconds = wall_time_seconds + ?,
                       updated_at = ?
                   WHERE campaign_id = ?""",
                (estimated_tokens, wall_time_seconds, now, campaign_id),
            )
            self._conn.commit()

            self._record_event(
                campaign_id=campaign_id,
                event_type="model_call",
                amount=float(estimated_tokens),
                reason="model call recorded",
                metadata=metadata,
            )

            return self.require_campaign(campaign_id)

    def record_retry(
        self,
        campaign_id: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> WorkerBudgetRecord:
        """Record a retry for a campaign.

        Increments retry_count by 1. Checks retry budget limit.

        Args:
            campaign_id: The campaign ID.
            metadata: Optional metadata dict.

        Returns:
            The updated WorkerBudgetRecord.

        Raises:
            CampaignNotFoundError: If campaign not found.
            BudgetExhaustedError: If retry budget would be exceeded.
        """
        with self._lock:
            record = self.require_campaign(campaign_id)

            if record.budget_policy != "unlimited":
                max_retries = record.metadata.get("max_retries", 0)
                if max_retries > 0 and record.retry_count + 1 > max_retries:
                    raise BudgetExhaustedError(
                        campaign_id, "retry_count", record.retry_count + 1, max_retries
                    )

            now = _now_timestamp()
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE worker_budget_records
                   SET retry_count = retry_count + 1, updated_at = ?
                   WHERE campaign_id = ?""",
                (now, campaign_id),
            )
            self._conn.commit()

            self._record_event(
                campaign_id=campaign_id,
                event_type="retry",
                amount=1.0,
                reason="retry recorded",
                metadata=metadata,
            )

            return self.require_campaign(campaign_id)

    def record_rescue(
        self,
        campaign_id: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> WorkerBudgetRecord:
        """Record a rescue for a campaign.

        Increments rescue_count by 1. Checks rescue budget limit.

        Args:
            campaign_id: The campaign ID.
            metadata: Optional metadata dict.

        Returns:
            The updated WorkerBudgetRecord.

        Raises:
            CampaignNotFoundError: If campaign not found.
            BudgetExhaustedError: If rescue budget would be exceeded.
        """
        with self._lock:
            record = self.require_campaign(campaign_id)

            if record.budget_policy != "unlimited":
                max_rescues = record.metadata.get("max_rescues", 0)
                if max_rescues > 0 and record.rescue_count + 1 > max_rescues:
                    raise BudgetExhaustedError(
                        campaign_id, "rescue_count", record.rescue_count + 1, max_rescues
                    )

            now = _now_timestamp()
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE worker_budget_records
                   SET rescue_count = rescue_count + 1, updated_at = ?
                   WHERE campaign_id = ?""",
                (now, campaign_id),
            )
            self._conn.commit()

            self._record_event(
                campaign_id=campaign_id,
                event_type="rescue",
                amount=1.0,
                reason="rescue recorded",
                metadata=metadata,
            )

            return self.require_campaign(campaign_id)

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def _transition_campaign(
        self,
        campaign_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> WorkerBudgetRecord:
        """Internal: transition a campaign's status. Caller must hold lock."""
        record = self.require_campaign(campaign_id)
        _validate_campaign_transition(record.status, new_status)

        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE worker_budget_records SET status = ?, updated_at = ? WHERE campaign_id = ?",
            (new_status, now, campaign_id),
        )
        self._conn.commit()

        self._record_event(
            campaign_id=campaign_id,
            event_type="status_change",
            from_status=record.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        record.status = new_status
        record.updated_at = now
        return record

    def exhaust_campaign(
        self,
        campaign_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> WorkerBudgetRecord:
        """Mark a campaign as exhausted (budget fully consumed)."""
        with self._lock:
            return self._transition_campaign(
                campaign_id, "exhausted", reason=reason, metadata=metadata
            )

    def revoke_campaign(
        self,
        campaign_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> WorkerBudgetRecord:
        """Revoke a campaign (e.g., due to policy violation)."""
        with self._lock:
            return self._transition_campaign(
                campaign_id, "revoked", reason=reason, metadata=metadata
            )

    def expire_campaign(
        self,
        campaign_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> WorkerBudgetRecord:
        """Expire a campaign (e.g., TTL reached)."""
        with self._lock:
            return self._transition_campaign(
                campaign_id, "expired", reason=reason, metadata=metadata
            )

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def campaign_events(
        self,
        campaign_id: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> list[AccountingEvent]:
        """Get accounting events, optionally filtered."""
        query = "SELECT * FROM accounting_events WHERE 1=1"
        params: list[Any] = []
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        if event_type is not None:
            query += " AND event_type = ?"
            params.append(event_type)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[AccountingEvent]:
        """Get all accounting events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM accounting_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
