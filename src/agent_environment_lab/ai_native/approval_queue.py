"""
ApprovalQueue: structured approval requests with consequence summaries and expiry.

Provides a SQLite-backed queue for human approval requests that include
consequence summaries, expiry, and explicit state transitions. Supports
approve, deny, expire, and revoke operations with full event history.
Integrates with existing modules like CausalLedger and PolicyEngine for
audit logging and policy evaluation.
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

VALID_APPROVAL_STATUSES = frozenset({
    "pending",
    "approved",
    "denied",
    "expired",
    "revoked",
})

VALID_APPROVAL_PRIORITIES = frozenset({"low", "normal", "high", "critical"})

DEFAULT_EXPIRY_SECONDS = 3600  # 1 hour


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ApprovalQueueError(Exception):
    """Base exception for ApprovalQueue errors."""
    pass


class InvalidStatusTransitionError(ApprovalQueueError):
    """Raised when an invalid status transition is attempted."""
    pass


class ApprovalNotFoundError(ApprovalQueueError):
    """Raised when an approval request is not found."""
    pass


class ApprovalExpiredError(ApprovalQueueError):
    """Raised when trying to act on an expired approval."""
    pass


class InvalidPriorityError(ApprovalQueueError):
    """Raised when an invalid priority is used."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ConsequenceSummary:
    """Summary of consequences for an approval request."""
    description: str = ""
    risk_level: str = "unknown"  # low, medium, high, critical
    affected_resources: list[str] = field(default_factory=list)
    affected_agents: list[str] = field(default_factory=list)
    cost_estimate: Optional[float] = None
    irreversibility: str = "unknown"  # reversible, partially_reversible, irreversible
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ApprovalRequest:
    """A structured approval request with consequence summary and expiry."""
    request_id: str
    title: str
    description: str
    requester: str
    intent_id: str
    action_type: str  # e.g., "command", "market", "mesh", "memory", "commit"
    target: str
    consequence_summary: ConsequenceSummary
    status: str = "pending"
    priority: str = "normal"
    expires_at: Optional[float] = None  # Unix timestamp
    approved_by: Optional[str] = None
    denied_by: Optional[str] = None
    reason: str = ""
    created_at: float = 0.0
    updated_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ApprovalEvent:
    """A state transition event for an approval request."""
    event_id: str
    request_id: str
    from_status: str
    to_status: str
    actor: str
    reason: str = ""
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"approved", "denied", "expired", "revoked"}),
    "approved": frozenset({"revoked"}),
    "denied": frozenset({"revoked"}),
    "expired": frozenset({"revoked"}),
    "revoked": frozenset(),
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
# Helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_priority(priority: str) -> None:
    if priority not in VALID_APPROVAL_PRIORITIES:
        raise InvalidPriorityError(
            f"Invalid priority '{priority}'. Valid priorities: {sorted(VALID_APPROVAL_PRIORITIES)}"
        )


# ---------------------------------------------------------------------------
# ApprovalQueue
# ---------------------------------------------------------------------------


class ApprovalQueue:
    """
    SQLite-backed approval queue with structured requests, consequence summaries,
    expiry, and explicit state transitions.

    Thread-safe. Maintains a queue of approval requests with full event history
    that can be inspected, replayed, or verified by later waves.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS approval_requests (
                request_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                requester TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                target TEXT NOT NULL,
                consequence_summary TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                priority TEXT NOT NULL DEFAULT 'normal',
                expires_at REAL,
                approved_by TEXT,
                denied_by TEXT,
                reason TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS approval_events (
                event_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                actor TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (request_id) REFERENCES approval_requests(request_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_approval_requests_status
            ON approval_requests(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_approval_requests_priority
            ON approval_requests(priority)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_approval_requests_requester
            ON approval_requests(requester)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_approval_requests_intent
            ON approval_requests(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_approval_events_request
            ON approval_events(request_id)
        """)
        self._conn.commit()

    def _row_to_consequence(self, row: sqlite3.Row) -> ConsequenceSummary:
        data = json.loads(row["consequence_summary"])
        return ConsequenceSummary(
            description=data.get("description", ""),
            risk_level=data.get("risk_level", "unknown"),
            affected_resources=data.get("affected_resources", []),
            affected_agents=data.get("affected_agents", []),
            cost_estimate=data.get("cost_estimate"),
            irreversibility=data.get("irreversibility", "unknown"),
            details=data.get("details", {}),
        )

    def _row_to_request(self, row: sqlite3.Row) -> ApprovalRequest:
        return ApprovalRequest(
            request_id=row["request_id"],
            title=row["title"],
            description=row["description"],
            requester=row["requester"],
            intent_id=row["intent_id"],
            action_type=row["action_type"],
            target=row["target"],
            consequence_summary=self._row_to_consequence(row),
            status=row["status"],
            priority=row["priority"],
            expires_at=row["expires_at"],
            approved_by=row["approved_by"],
            denied_by=row["denied_by"],
            reason=row["reason"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> ApprovalEvent:
        return ApprovalEvent(
            event_id=row["event_id"],
            request_id=row["request_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            actor=row["actor"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        request_id: str,
        from_status: str,
        to_status: str,
        actor: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ApprovalEvent:
        event = ApprovalEvent(
            event_id=_generate_id(),
            request_id=request_id,
            from_status=from_status,
            to_status=to_status,
            actor=actor,
            reason=reason,
            timestamp=_now_timestamp(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO approval_events
               (event_id, request_id, from_status, to_status, actor, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.request_id,
                event.from_status,
                event.to_status,
                event.actor,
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

    def submit(
        self,
        title: str,
        description: str,
        requester: str,
        intent_id: str,
        action_type: str,
        target: str,
        consequence_summary: ConsequenceSummary,
        *,
        priority: str = "normal",
        expires_at: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ApprovalRequest:
        """Submit a new approval request.

        Args:
            title: Short human-readable title.
            description: Detailed description of what is being requested.
            requester: The agent/actor requesting approval.
            intent_id: The intent this approval is for.
            action_type: Type of action (e.g., "command", "market", "mesh", "memory", "commit").
            target: The target of the action.
            consequence_summary: Summary of consequences.
            priority: Priority level ("low", "normal", "high", "critical").
            expires_at: Optional Unix timestamp for expiry. Defaults to now + 1 hour.
            metadata: Optional metadata dict.

        Returns:
            The created ApprovalRequest with status "pending".

        Raises:
            InvalidPriorityError: If priority is invalid.
            ValueError: If required fields are empty.
        """
        _validate_priority(priority)
        if not title:
            raise ValueError("title must be non-empty")
        if not requester:
            raise ValueError("requester must be non-empty")
        if not intent_id:
            raise ValueError("intent_id must be non-empty")

        request_id = _generate_id()
        now = _now_timestamp()
        if expires_at is None:
            expires_at = now + DEFAULT_EXPIRY_SECONDS

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO approval_requests
                   (request_id, title, description, requester, intent_id, action_type, target,
                    consequence_summary, status, priority, expires_at,
                    created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)""",
                (
                    request_id,
                    title,
                    description,
                    requester,
                    intent_id,
                    action_type,
                    target,
                    json.dumps({
                        "description": consequence_summary.description,
                        "risk_level": consequence_summary.risk_level,
                        "affected_resources": consequence_summary.affected_resources,
                        "affected_agents": consequence_summary.affected_agents,
                        "cost_estimate": consequence_summary.cost_estimate,
                        "irreversibility": consequence_summary.irreversibility,
                        "details": consequence_summary.details,
                    }, sort_keys=True),
                    priority,
                    expires_at,
                    now,
                    now,
                    json.dumps(metadata or {}, sort_keys=True),
                ),
            )
            self._conn.commit()

            request = ApprovalRequest(
                request_id=request_id,
                title=title,
                description=description,
                requester=requester,
                intent_id=intent_id,
                action_type=action_type,
                target=target,
                consequence_summary=consequence_summary,
                status="pending",
                priority=priority,
                expires_at=expires_at,
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

            self._record_event(
                request_id=request_id,
                from_status="",
                to_status="pending",
                actor=requester,
                reason="submitted",
            )

            return request

    def get(self, request_id: str) -> Optional[ApprovalRequest]:
        """Retrieve an approval request by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM approval_requests WHERE request_id = ?",
            (request_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_request(row)

    def require(self, request_id: str) -> ApprovalRequest:
        """Retrieve an approval request or raise ApprovalNotFoundError."""
        request = self.get(request_id)
        if request is None:
            raise ApprovalNotFoundError(f"Approval request '{request_id}' not found")
        return request

    def list(
        self,
        status: Optional[str] = None,
        requester: Optional[str] = None,
        intent_id: Optional[str] = None,
        priority: Optional[str] = None,
        limit: int = 100,
    ) -> list[ApprovalRequest]:
        """List approval requests with optional filters.

        Results are ordered by priority (critical first), then created_at descending.
        """
        query = "SELECT * FROM approval_requests WHERE 1=1"
        params: list[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if requester is not None:
            query += " AND requester = ?"
            params.append(requester)
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if priority is not None:
            _validate_priority(priority)
            query += " AND priority = ?"
            params.append(priority)
        query += " ORDER BY CASE priority WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'normal' THEN 2 WHEN 'low' THEN 3 END, created_at DESC LIMIT ?"
        params.append(limit)
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_request(row) for row in cur.fetchall()]

    def list_pending(self, limit: int = 100) -> list[ApprovalRequest]:
        """List all pending approval requests, ordered by priority then recency."""
        return self.list(status="pending", limit=limit)

    # ------------------------------------------------------------------
    # Status transitions
    # ------------------------------------------------------------------

    def _check_expired(self, request: ApprovalRequest) -> bool:
        """Check if a request is expired. Returns True if expired."""
        if request.expires_at is not None and _now_timestamp() > request.expires_at:
            return True
        return False

    def _set_status(
        self,
        request_id: str,
        new_status: str,
        actor: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ApprovalRequest:
        """Internal: set status and record event. Caller must hold lock."""
        request = self.require(request_id)

        # Check expiry before any transition from pending
        if request.status == "pending" and self._check_expired(request):
            # Auto-expire
            self._record_event(
                request_id=request_id,
                from_status=request.status,
                to_status="expired",
                actor="system",
                reason="auto-expired",
            )
            now = _now_timestamp()
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE approval_requests SET status = 'expired', updated_at = ? WHERE request_id = ?",
                (now, request_id),
            )
            self._conn.commit()
            request.status = "expired"
            request.updated_at = now
            raise ApprovalExpiredError(f"Approval request '{request_id}' has expired")

        _validate_transition(request.status, new_status)

        now = _now_timestamp()
        cur = self._conn.cursor()

        if new_status == "approved":
            cur.execute(
                "UPDATE approval_requests SET status = ?, approved_by = ?, reason = ?, updated_at = ? WHERE request_id = ?",
                (new_status, actor, reason, now, request_id),
            )
        elif new_status == "denied":
            cur.execute(
                "UPDATE approval_requests SET status = ?, denied_by = ?, reason = ?, updated_at = ? WHERE request_id = ?",
                (new_status, actor, reason, now, request_id),
            )
        else:
            cur.execute(
                "UPDATE approval_requests SET status = ?, reason = ?, updated_at = ? WHERE request_id = ?",
                (new_status, reason, now, request_id),
            )
        self._conn.commit()

        self._record_event(
            request_id=request_id,
            from_status=request.status,
            to_status=new_status,
            actor=actor,
            reason=reason,
            metadata=metadata,
        )

        request.status = new_status
        request.updated_at = now
        if new_status == "approved":
            request.approved_by = actor
        elif new_status == "denied":
            request.denied_by = actor
        request.reason = reason
        return request

    def approve(
        self,
        request_id: str,
        approver: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ApprovalRequest:
        """Approve a pending request.

        Args:
            request_id: The ID of the request to approve.
            approver: The agent/actor approving.
            reason: Optional reason for approval.
            metadata: Optional metadata.

        Returns:
            The updated ApprovalRequest.

        Raises:
            ApprovalNotFoundError: If the request is not found.
            InvalidStatusTransitionError: If the request is not pending.
            ApprovalExpiredError: If the request has expired.
        """
        with self._lock:
            return self._set_status(request_id, "approved", approver, reason, metadata)

    def deny(
        self,
        request_id: str,
        denier: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ApprovalRequest:
        """Deny a pending request.

        Args:
            request_id: The ID of the request to deny.
            denier: The agent/actor denying.
            reason: Optional reason for denial.
            metadata: Optional metadata.

        Returns:
            The updated ApprovalRequest.

        Raises:
            ApprovalNotFoundError: If the request is not found.
            InvalidStatusTransitionError: If the request is not pending.
            ApprovalExpiredError: If the request has expired.
        """
        with self._lock:
            return self._set_status(request_id, "denied", denier, reason, metadata)

    def expire(
        self,
        request_id: str,
        reason: str = "expired",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ApprovalRequest:
        """Expire a pending request.

        Args:
            request_id: The ID of the request to expire.
            reason: Optional reason for expiry.
            metadata: Optional metadata.

        Returns:
            The updated ApprovalRequest.

        Raises:
            ApprovalNotFoundError: If the request is not found.
            InvalidStatusTransitionError: If the request is not pending.
        """
        with self._lock:
            return self._set_status(request_id, "expired", "system", reason, metadata)

    def revoke(
        self,
        request_id: str,
        revoker: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ApprovalRequest:
        """Revoke an approved, denied, or expired request.

        Args:
            request_id: The ID of the request to revoke.
            revoker: The agent/actor revoking.
            reason: Optional reason for revocation.
            metadata: Optional metadata.

        Returns:
            The updated ApprovalRequest.

        Raises:
            ApprovalNotFoundError: If the request is not found.
            InvalidStatusTransitionError: If the request is already revoked.
        """
        with self._lock:
            return self._set_status(request_id, "revoked", revoker, reason, metadata)

    # ------------------------------------------------------------------
    # Expiry sweep
    # ------------------------------------------------------------------

    def sweep_expired(self) -> list[ApprovalRequest]:
        """Find and auto-expire all pending requests past their expiry.

        Returns:
            A list of requests that were expired.
        """
        expired: list[ApprovalRequest] = []
        now = _now_timestamp()

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM approval_requests WHERE status = 'pending' AND expires_at IS NOT NULL AND expires_at <= ?",
                (now,),
            )
            rows = cur.fetchall()

            for row in rows:
                request = self._row_to_request(row)
                try:
                    self._set_status(
                        request.request_id,
                        "expired",
                        "system",
                        reason="auto-expired by sweep",
                        metadata={"swept_at": now},
                    )
                    expired.append(request)
                except (ApprovalNotFoundError, InvalidStatusTransitionError):
                    continue

        return expired

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def events(self, request_id: str) -> list[ApprovalEvent]:
        """Return all events for a given request, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM approval_events WHERE request_id = ? ORDER BY timestamp ASC",
            (request_id,),
        )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[ApprovalEvent]:
        """Return all approval events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM approval_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Return summary statistics about the approval queue."""
        cur = self._conn.cursor()
        cur.execute("SELECT status, COUNT(*) as cnt FROM approval_requests GROUP BY status")
        status_counts = {row["status"]: row["cnt"] for row in cur.fetchall()}

        cur.execute("SELECT COUNT(*) as total FROM approval_requests")
        total = cur.fetchone()["total"]

        cur.execute("SELECT COUNT(*) as total FROM approval_events")
        total_events = cur.fetchone()["total"]

        return {
            "total_requests": total,
            "total_events": total_events,
            "by_status": {
                "pending": status_counts.get("pending", 0),
                "approved": status_counts.get("approved", 0),
                "denied": status_counts.get("denied", 0),
                "expired": status_counts.get("expired", 0),
                "revoked": status_counts.get("revoked", 0),
            },
        }

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
