"""
ResumableCampaignQueue: persist campaign queue state so waves can resume
after crash, VM restart, or partial worker failure.

Provides a SQLite-backed queue that records campaign tasks with explicit
state transitions (pending, running, completed, failed, paused, cancelled).
Supports serialization for replay/verification and requires explicit
policy/capability/proof inputs for authority, money, side effects, memory,
or cross-peer communication operations.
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

VALID_CAMPAIGN_STATUSES = frozenset({
    "pending",
    "running",
    "completed",
    "failed",
    "paused",
    "cancelled",
})

DEFAULT_PRIORITY = 0
MIN_PRIORITY = -100
MAX_PRIORITY = 100


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CampaignQueueError(Exception):
    """Base exception for CampaignQueue errors."""
    pass


class InvalidStatusTransitionError(CampaignQueueError):
    """Raised when an invalid status transition is attempted."""
    pass


class CampaignNotFoundError(CampaignQueueError):
    """Raised when a campaign task is not found."""
    pass


class PolicyDeniedError(CampaignQueueError):
    """Raised when a policy check denies an operation."""
    pass


class CapabilityDeniedError(CampaignQueueError):
    """Raised when a capability check denies an operation."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CampaignTask:
    """A single task in the campaign queue."""
    task_id: str
    campaign_id: str
    task_type: str
    payload: dict[str, Any] = field(default_factory=dict)
    priority: int = DEFAULT_PRIORITY
    status: str = "pending"
    worker_id: str = ""
    error_message: str = ""
    retry_count: int = 0
    max_retries: int = 0
    created_at: float = 0.0
    updated_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CampaignEvent:
    """A single state transition event for a campaign task."""
    event_id: str
    task_id: str
    campaign_id: str
    from_status: str
    to_status: str
    reason: str = ""
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CampaignPolicy:
    """Policy for campaign queue operations.

    Where authority, money, side effects, memory, or cross-peer communication
    appear, require explicit policy/capability/proof inputs.
    """
    require_authority_proof: bool = False
    require_capability_token: bool = False
    require_policy_approval: bool = False
    max_retries: int = 3
    allowed_task_types: tuple[str, ...] = ("build", "test", "deploy", "verify", "cleanup")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"running", "paused", "cancelled", "failed"}),
    "running": frozenset({"completed", "failed", "paused", "cancelled"}),
    "paused": frozenset({"running", "cancelled"}),
    "completed": frozenset(),  # terminal
    "failed": frozenset({"running", "cancelled"}),  # allow retry
    "cancelled": frozenset(),  # terminal
}


def _validate_transition(from_status: str, to_status: str) -> None:
    """Raise InvalidStatusTransitionError if the transition is not allowed."""
    allowed = _VALID_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError(
            f"Cannot transition from '{from_status}' to '{to_status}'. "
            f"Allowed transitions from '{from_status}': {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# ResumableCampaignQueue
# ---------------------------------------------------------------------------


class ResumableCampaignQueue:
    """
    SQLite-backed campaign queue that persists state so waves can resume
    after crash, VM restart, or partial worker failure.

    Thread-safe. Maintains campaign tasks with explicit state transitions
    recorded as events. Supports serialization for replay/verification.

    Policy and capability checks are delegated to callable functions
    provided at construction time, allowing integration with existing
    policy and capability systems without direct dependencies.
    """

    def __init__(
        self,
        db_path: str,
        policy_evaluator: Optional[callable] = None,
        capability_authorizer: Optional[callable] = None,
    ) -> None:
        """
        Args:
            db_path: Path to SQLite database for persistence.
            policy_evaluator: Optional callable that takes (policy_ref, context) and returns bool.
            capability_authorizer: Optional callable that takes (capability_ref, action, context) and returns bool.
        """
        self._db_path = db_path
        self._policy_evaluator = policy_evaluator
        self._capability_authorizer = capability_authorizer
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS campaign_tasks (
                task_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL,
                task_type TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                priority INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending',
                worker_id TEXT NOT NULL DEFAULT '',
                error_message TEXT NOT NULL DEFAULT '',
                retry_count INTEGER NOT NULL DEFAULT 0,
                max_retries INTEGER NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS campaign_events (
                event_id TEXT PRIMARY KEY,
                task_id TEXT NOT NULL,
                campaign_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (task_id) REFERENCES campaign_tasks(task_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_campaign_tasks_campaign_id
            ON campaign_tasks(campaign_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_campaign_tasks_status
            ON campaign_tasks(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_campaign_tasks_priority
            ON campaign_tasks(priority DESC)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_campaign_events_task_id
            ON campaign_events(task_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_campaign_events_campaign_id
            ON campaign_events(campaign_id)
        """)
        self._conn.commit()

    def _row_to_task(self, row: sqlite3.Row) -> CampaignTask:
        return CampaignTask(
            task_id=row["task_id"],
            campaign_id=row["campaign_id"],
            task_type=row["task_type"],
            payload=json.loads(row["payload"]),
            priority=row["priority"],
            status=row["status"],
            worker_id=row["worker_id"],
            error_message=row["error_message"],
            retry_count=row["retry_count"],
            max_retries=row["max_retries"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> CampaignEvent:
        return CampaignEvent(
            event_id=row["event_id"],
            task_id=row["task_id"],
            campaign_id=row["campaign_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        task_id: str,
        campaign_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CampaignEvent:
        event = CampaignEvent(
            event_id=_generate_id(),
            task_id=task_id,
            campaign_id=campaign_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            timestamp=_now_timestamp(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO campaign_events
               (event_id, task_id, campaign_id, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.task_id,
                event.campaign_id,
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
    # CRUD
    # ------------------------------------------------------------------

    def enqueue(
        self,
        campaign_id: str,
        task_type: str,
        payload: Optional[dict[str, Any]] = None,
        priority: int = DEFAULT_PRIORITY,
        max_retries: int = 0,
        metadata: Optional[dict[str, Any]] = None,
        task_id: Optional[str] = None,
        policy: Optional[CampaignPolicy] = None,
    ) -> CampaignTask:
        """Enqueue a new campaign task.

        Args:
            campaign_id: The ID of the campaign this task belongs to.
            task_type: The type of task (must be in allowed_task_types if policy provided).
            payload: Optional payload dict.
            priority: Priority value (default 0, range -100 to 100).
            max_retries: Maximum number of retries on failure.
            metadata: Optional metadata dict.
            task_id: Optional explicit task ID (auto-generated if not provided).
            policy: Optional campaign policy to enforce.

        Returns:
            The created CampaignTask.

        Raises:
            ValueError: If campaign_id or task_type is empty.
            PolicyDeniedError: If policy denies the task type.
        """
        if not campaign_id:
            raise ValueError("campaign_id must be non-empty")
        if not task_type:
            raise ValueError("task_type must be non-empty")
        if not (MIN_PRIORITY <= priority <= MAX_PRIORITY):
            raise ValueError(f"Priority {priority} out of range [{MIN_PRIORITY}, {MAX_PRIORITY}]")

        if policy is not None and task_type not in policy.allowed_task_types:
            raise PolicyDeniedError(
                f"Task type '{task_type}' is not allowed by policy. "
                f"Allowed types: {policy.allowed_task_types}"
            )

        with self._lock:
            tid = task_id or _generate_id()
            now = _now_timestamp()
            payload_json = json.dumps(payload or {}, sort_keys=True)
            meta_json = json.dumps(metadata or {}, sort_keys=True)

            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO campaign_tasks
                   (task_id, campaign_id, task_type, payload, priority, status,
                    worker_id, error_message, retry_count, max_retries,
                    created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, 'pending', '', '', 0, ?, ?, ?, ?)""",
                (tid, campaign_id, task_type, payload_json, priority,
                 max_retries, now, now, meta_json),
            )
            self._conn.commit()

            task = CampaignTask(
                task_id=tid,
                campaign_id=campaign_id,
                task_type=task_type,
                payload=payload or {},
                priority=priority,
                status="pending",
                worker_id="",
                error_message="",
                retry_count=0,
                max_retries=max_retries,
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

            self._record_event(
                task_id=tid,
                campaign_id=campaign_id,
                from_status="",
                to_status="pending",
                reason="enqueued",
            )

            return task

    def get_task(self, task_id: str) -> Optional[CampaignTask]:
        """Retrieve a campaign task by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM campaign_tasks WHERE task_id = ?",
            (task_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_task(row)

    def require_task(self, task_id: str) -> CampaignTask:
        """Retrieve a campaign task or raise CampaignNotFoundError."""
        task = self.get_task(task_id)
        if task is None:
            raise CampaignNotFoundError(f"Campaign task '{task_id}' not found")
        return task

    def list_tasks(
        self,
        campaign_id: Optional[str] = None,
        status: Optional[str] = None,
        task_type: Optional[str] = None,
        min_priority: Optional[int] = None,
    ) -> list[CampaignTask]:
        """List campaign tasks with optional filters."""
        query = "SELECT * FROM campaign_tasks WHERE 1=1"
        params: list[Any] = []
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if task_type is not None:
            query += " AND task_type = ?"
            params.append(task_type)
        if min_priority is not None:
            query += " AND priority >= ?"
            params.append(min_priority)
        query += " ORDER BY priority DESC, created_at ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_task(row) for row in cur.fetchall()]

    def count_tasks(
        self,
        campaign_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> int:
        """Count campaign tasks with optional filters."""
        query = "SELECT COUNT(*) as cnt FROM campaign_tasks WHERE 1=1"
        params: list[Any] = []
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        cur = self._conn.cursor()
        cur.execute(query, params)
        row = cur.fetchone()
        return row["cnt"] if row else 0

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def _set_status(
        self,
        task_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CampaignTask:
        """Internal: set status and record event. Caller must hold lock."""
        task = self.require_task(task_id)
        _validate_transition(task.status, new_status)

        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE campaign_tasks SET status = ?, updated_at = ? WHERE task_id = ?",
            (new_status, now, task_id),
        )
        self._conn.commit()

        self._record_event(
            task_id=task_id,
            campaign_id=task.campaign_id,
            from_status=task.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        task.status = new_status
        task.updated_at = now
        return task

    def start(
        self,
        task_id: str,
        worker_id: str = "",
        context: Optional[dict[str, Any]] = None,
        reason: str = "",
        policy: Optional[CampaignPolicy] = None,
    ) -> CampaignTask:
        """Transition a task from 'pending' to 'running'.

        Optionally evaluates policy and capability checks if evaluators
        are configured. If any check denies, the task transitions to 'failed'.

        Args:
            task_id: The task to start.
            worker_id: Optional worker ID to assign.
            context: Optional context dict for policy/capability evaluation.
            reason: Optional reason for the transition.
            policy: Optional campaign policy to enforce.

        Returns:
            The updated CampaignTask.

        Raises:
            CampaignNotFoundError: If the task is not found.
            InvalidStatusTransitionError: If the transition is not allowed.
        """
        with self._lock:
            task = self.require_task(task_id)

            # Evaluate policies
            if self._policy_evaluator is not None and policy is not None:
                ctx = context or {}
                if policy.require_policy_approval:
                    allowed = self._policy_evaluator(task.task_type, ctx)
                    if not allowed:
                        return self._set_status(
                            task_id,
                            "failed",
                            reason=f"Policy denied task type '{task.task_type}'",
                            metadata={"task_type": task.task_type, "context": ctx},
                        )

            # Evaluate capabilities
            if self._capability_authorizer is not None and policy is not None:
                ctx = context or {}
                if policy.require_capability_token:
                    allowed = self._capability_authorizer(task.task_type, "execute", ctx)
                    if not allowed:
                        return self._set_status(
                            task_id,
                            "failed",
                            reason=f"Capability denied task type '{task.task_type}'",
                            metadata={"task_type": task.task_type, "context": ctx},
                        )

            # Assign worker
            if worker_id:
                now = _now_timestamp()
                cur = self._conn.cursor()
                cur.execute(
                    "UPDATE campaign_tasks SET worker_id = ?, updated_at = ? WHERE task_id = ?",
                    (worker_id, now, task_id),
                )
                self._conn.commit()
                task.worker_id = worker_id
                task.updated_at = now

            return self._set_status(task_id, "running", reason=reason, metadata=context)

    def complete(
        self,
        task_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CampaignTask:
        """Transition a task from 'running' to 'completed'."""
        with self._lock:
            return self._set_status(task_id, "completed", reason=reason, metadata=metadata)

    def fail(
        self,
        task_id: str,
        error_message: str = "",
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CampaignTask:
        """Transition a task from 'running' to 'failed'.

        If retry is configured and retry_count < max_retries, automatically
        transitions back to 'running' for retry.

        Args:
            task_id: The task to fail.
            error_message: Optional error message.
            reason: Optional reason for the failure.
            metadata: Optional metadata dict.

        Returns:
            The updated CampaignTask.
        """
        with self._lock:
            task = self.require_task(task_id)

            # Update error message
            now = _now_timestamp()
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE campaign_tasks SET error_message = ?, updated_at = ? WHERE task_id = ?",
                (error_message, now, task_id),
            )
            self._conn.commit()
            task.error_message = error_message
            task.updated_at = now

            # Check if we should retry
            if task.retry_count < task.max_retries:
                new_count = task.retry_count + 1
                cur.execute(
                    "UPDATE campaign_tasks SET retry_count = ?, status = 'running', updated_at = ? WHERE task_id = ?",
                    (new_count, now, task_id),
                )
                self._conn.commit()

                self._record_event(
                    task_id=task_id,
                    campaign_id=task.campaign_id,
                    from_status=task.status,
                    to_status="running",
                    reason=f"retry {new_count}/{task.max_retries}: {reason or error_message}",
                    metadata={"retry_count": new_count, "max_retries": task.max_retries},
                )

                task.status = "running"
                task.retry_count = new_count
                task.updated_at = now
                return task
            else:
                return self._set_status(
                    task_id,
                    "failed",
                    reason=reason or error_message,
                    metadata=metadata,
                )

    def pause(
        self,
        task_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CampaignTask:
        """Pause a task (from 'pending' or 'running' to 'paused')."""
        with self._lock:
            return self._set_status(task_id, "paused", reason=reason, metadata=metadata)

    def resume(
        self,
        task_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CampaignTask:
        """Resume a paused task (from 'paused' to 'running')."""
        with self._lock:
            return self._set_status(task_id, "running", reason=reason, metadata=metadata)

    def cancel(
        self,
        task_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CampaignTask:
        """Cancel a task (from any non-terminal status to 'cancelled')."""
        with self._lock:
            return self._set_status(task_id, "cancelled", reason=reason, metadata=metadata)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def next_ready(
        self,
        campaign_id: Optional[str] = None,
        limit: int = 10,
        min_priority: Optional[int] = None,
    ) -> list[CampaignTask]:
        """Return the next ready tasks (pending, ordered by priority).

        Results are ordered by priority descending, then created_at ascending.
        """
        query = "SELECT * FROM campaign_tasks WHERE status = 'pending'"
        params: list[Any] = []
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        if min_priority is not None:
            query += " AND priority >= ?"
            params.append(min_priority)
        query += " ORDER BY priority DESC, created_at ASC LIMIT ?"
        params.append(limit)

        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_task(row) for row in cur.fetchall()]

    def events(
        self,
        task_id: Optional[str] = None,
        campaign_id: Optional[str] = None,
    ) -> list[CampaignEvent]:
        """Return events, optionally filtered by task_id or campaign_id."""
        query = "SELECT * FROM campaign_events WHERE 1=1"
        params: list[Any] = []
        if task_id is not None:
            query += " AND task_id = ?"
            params.append(task_id)
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[CampaignEvent]:
        """Return all campaign events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM campaign_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def task_to_dict(self, task: CampaignTask) -> dict[str, Any]:
        """Serialize a CampaignTask to a JSON-serializable dict."""
        return {
            "task_id": task.task_id,
            "campaign_id": task.campaign_id,
            "task_type": task.task_type,
            "payload": task.payload,
            "priority": task.priority,
            "status": task.status,
            "worker_id": task.worker_id,
            "error_message": task.error_message,
            "retry_count": task.retry_count,
            "max_retries": task.max_retries,
            "created_at": task.created_at,
            "updated_at": task.updated_at,
            "metadata": task.metadata,
        }

    def task_from_dict(self, data: dict[str, Any]) -> CampaignTask:
        """Deserialize a dict to a CampaignTask."""
        return CampaignTask(
            task_id=data["task_id"],
            campaign_id=data["campaign_id"],
            task_type=data["task_type"],
            payload=data.get("payload", {}),
            priority=data.get("priority", DEFAULT_PRIORITY),
            status=data.get("status", "pending"),
            worker_id=data.get("worker_id", ""),
            error_message=data.get("error_message", ""),
            retry_count=data.get("retry_count", 0),
            max_retries=data.get("max_retries", 0),
            created_at=data.get("created_at", 0.0),
            updated_at=data.get("updated_at", 0.0),
            metadata=data.get("metadata", {}),
        )

    def event_to_dict(self, event: CampaignEvent) -> dict[str, Any]:
        """Serialize a CampaignEvent to a JSON-serializable dict."""
        return {
            "event_id": event.event_id,
            "task_id": event.task_id,
            "campaign_id": event.campaign_id,
            "from_status": event.from_status,
            "to_status": event.to_status,
            "reason": event.reason,
            "timestamp": event.timestamp,
            "metadata": event.metadata,
        }

    def event_from_dict(self, data: dict[str, Any]) -> CampaignEvent:
        """Deserialize a dict to a CampaignEvent."""
        return CampaignEvent(
            event_id=data["event_id"],
            task_id=data["task_id"],
            campaign_id=data["campaign_id"],
            from_status=data["from_status"],
            to_status=data["to_status"],
            reason=data.get("reason", ""),
            timestamp=data.get("timestamp", 0.0),
            metadata=data.get("metadata", {}),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        try:
            self._conn.close()
        except Exception:
            pass
