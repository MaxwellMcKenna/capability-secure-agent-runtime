"""
Proof Review Queue: human and agent review flow for high-risk proofs.

Provides a queue-based system for routing proofs that require human or
agent review, with state transitions, approval/denial, and audit logging.
Integrates with the existing proof model, policy engine, and causal ledger.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from agent_environment_lab.ai_native.proof_model import Proof, ProofState, ScopeKind
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProofReviewQueueError(Exception):
    """Base exception for proof review queue errors."""
    pass


class InvalidReviewStateError(ProofReviewQueueError):
    """Raised when an invalid state transition is attempted."""
    pass


class ReviewNotFoundError(ProofReviewQueueError):
    """Raised when a review item is not found."""
    pass


class ProofNotInQueueError(ProofReviewQueueError):
    """Raised when a proof is not in the queue."""
    pass


class ReviewAlreadyCompletedError(ProofReviewQueueError):
    """Raised when attempting to review an already completed item."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ReviewState(Enum):
    """Possible states of a review queue item."""
    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    ESCALATED = "escalated"
    EXPIRED = "expired"


class ReviewerKind(Enum):
    """Kind of reviewer."""
    HUMAN = "human"
    AGENT = "agent"
    AUTOMATIC = "automatic"


class ReviewPriority(Enum):
    """Priority levels for review items."""
    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_REVIEW_TRANSITIONS: dict[ReviewState, set[ReviewState]] = {
    ReviewState.PENDING: {ReviewState.APPROVED, ReviewState.DENIED, ReviewState.ESCALATED, ReviewState.EXPIRED},
    ReviewState.APPROVED: set(),
    ReviewState.DENIED: set(),
    ReviewState.ESCALATED: {ReviewState.APPROVED, ReviewState.DENIED, ReviewState.EXPIRED},
    ReviewState.EXPIRED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ReviewAction:
    """A single review action (approve, deny, escalate)."""
    action_id: str = ""
    reviewer_id: str = ""
    reviewer_kind: str = ReviewerKind.AGENT.value
    decision: str = ""  # approved, denied, escalated
    reason: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.action_id:
            self.action_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class ReviewQueueItem:
    """An item in the proof review queue."""
    item_id: str = ""
    proof_id: str = ""
    proof_claim: str = ""
    proof_state: str = ProofState.PENDING.value
    scope_kind: str = ScopeKind.COMMIT.value
    priority: int = ReviewPriority.NORMAL.value
    state: str = ReviewState.PENDING.value
    assigned_reviewer: str = ""
    reviewer_kind: str = ReviewerKind.AGENT.value
    actions: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.item_id:
            self.item_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class ReviewQueueStats:
    """Statistics for the review queue."""
    total: int = 0
    pending: int = 0
    approved: int = 0
    denied: int = 0
    escalated: int = 0
    expired: int = 0
    by_priority: dict[str, int] = field(default_factory=dict)
    by_scope: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# ProofReviewQueue
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class ProofReviewQueue:
    """
    SQLite-backed queue for routing proofs that require human or agent review.

    Supports:
    - Enqueueing proofs for review with priority and scope
    - Assigning reviewers (human or agent)
    - Approving, denying, escalating, and expiring review items
    - State transitions with validation
    - Audit logging via action history
    - Statistics and filtering
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
    ) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS review_queue (
                item_id TEXT PRIMARY KEY,
                proof_id TEXT NOT NULL,
                proof_claim TEXT NOT NULL,
                proof_state TEXT NOT NULL,
                scope_kind TEXT NOT NULL,
                priority INTEGER NOT NULL DEFAULT 1,
                state TEXT NOT NULL DEFAULT 'pending',
                assigned_reviewer TEXT NOT NULL DEFAULT '',
                reviewer_kind TEXT NOT NULL DEFAULT 'agent',
                actions TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                schema_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_review_queue_state
            ON review_queue(state)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_review_queue_proof_id
            ON review_queue(proof_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_review_queue_priority
            ON review_queue(priority)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_review_queue_scope_kind
            ON review_queue(scope_kind)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_review_queue_assigned_reviewer
            ON review_queue(assigned_reviewer)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------

    def enqueue(
        self,
        proof: Proof,
        *,
        priority: int = ReviewPriority.NORMAL.value,
        assigned_reviewer: str = "",
        reviewer_kind: str = ReviewerKind.AGENT.value,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ReviewQueueItem:
        """Add a proof to the review queue.

        Args:
            proof: The proof to enqueue.
            priority: Priority level (0=low, 1=normal, 2=high, 3=critical).
            assigned_reviewer: Optional reviewer ID to assign.
            reviewer_kind: Kind of reviewer ('human', 'agent', 'automatic').
            metadata: Optional metadata dict.

        Returns:
            The created ReviewQueueItem.

        Raises:
            ValueError: If the proof is already in the queue.
        """
        # Check if proof is already in queue
        existing = self.get_by_proof_id(proof.proof_id)
        if existing is not None:
            raise ValueError(f"Proof '{proof.proof_id}' is already in the review queue")

        scope_kind = ScopeKind.COMMIT.value
        if proof.scope and "kind" in proof.scope:
            scope_kind = proof.scope["kind"]

        item = ReviewQueueItem(
            proof_id=proof.proof_id,
            proof_claim=proof.claim,
            proof_state=proof.state,
            scope_kind=scope_kind,
            priority=priority,
            assigned_reviewer=assigned_reviewer,
            reviewer_kind=reviewer_kind,
            metadata=metadata or {},
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO review_queue
               (item_id, proof_id, proof_claim, proof_state, scope_kind,
                priority, state, assigned_reviewer, reviewer_kind,
                actions, metadata, schema_version, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                item.item_id,
                item.proof_id,
                item.proof_claim,
                item.proof_state,
                item.scope_kind,
                item.priority,
                item.state,
                item.assigned_reviewer,
                item.reviewer_kind,
                json.dumps(item.actions),
                json.dumps(item.metadata, sort_keys=True),
                item.schema_version,
                item.created_at,
                item.updated_at,
            ),
        )
        self._conn.commit()
        return item

    # ------------------------------------------------------------------
    # Retrieve
    # ------------------------------------------------------------------

    def get(self, item_id: str) -> Optional[ReviewQueueItem]:
        """Retrieve a review queue item by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM review_queue WHERE item_id = ?", (item_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_item(row)

    def get_by_proof_id(self, proof_id: str) -> Optional[ReviewQueueItem]:
        """Retrieve a review queue item by proof ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM review_queue WHERE proof_id = ?", (proof_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_item(row)

    def require(self, item_id: str) -> ReviewQueueItem:
        """Retrieve a review queue item by ID, raising ReviewNotFoundError if not found."""
        item = self.get(item_id)
        if item is None:
            raise ReviewNotFoundError(f"Review queue item '{item_id}' not found")
        return item

    def require_by_proof_id(self, proof_id: str) -> ReviewQueueItem:
        """Retrieve a review queue item by proof ID, raising ProofNotInQueueError if not found."""
        item = self.get_by_proof_id(proof_id)
        if item is None:
            raise ProofNotInQueueError(f"Proof '{proof_id}' is not in the review queue")
        return item

    def _row_to_item(self, row: sqlite3.Row) -> ReviewQueueItem:
        return ReviewQueueItem(
            item_id=row["item_id"],
            proof_id=row["proof_id"],
            proof_claim=row["proof_claim"],
            proof_state=row["proof_state"],
            scope_kind=row["scope_kind"],
            priority=row["priority"],
            state=row["state"],
            assigned_reviewer=row["assigned_reviewer"],
            reviewer_kind=row["reviewer_kind"],
            actions=json.loads(row["actions"]),
            metadata=json.loads(row["metadata"]),
            schema_version=row["schema_version"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # List / Query
    # ------------------------------------------------------------------

    def list(
        self,
        state: Optional[str] = None,
        scope_kind: Optional[str] = None,
        priority: Optional[int] = None,
        assigned_reviewer: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[ReviewQueueItem]:
        """List review queue items with optional filters."""
        cur = self._conn.cursor()
        query = "SELECT * FROM review_queue"
        conditions: list[str] = []
        params: list[Any] = []

        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        if scope_kind is not None:
            conditions.append("scope_kind = ?")
            params.append(scope_kind)
        if priority is not None:
            conditions.append("priority = ?")
            params.append(priority)
        if assigned_reviewer is not None:
            conditions.append("assigned_reviewer = ?")
            params.append(assigned_reviewer)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY priority DESC, created_at ASC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        cur.execute(query, params)
        return [self._row_to_item(row) for row in cur.fetchall()]

    def list_pending(
        self,
        scope_kind: Optional[str] = None,
        priority: Optional[int] = None,
        limit: int = 100,
    ) -> list[ReviewQueueItem]:
        """List pending review items."""
        return self.list(
            state=ReviewState.PENDING.value,
            scope_kind=scope_kind,
            priority=priority,
            limit=limit,
        )

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, item_id: str, new_state: ReviewState) -> ReviewQueueItem:
        """Apply a state transition to a review queue item."""
        item = self.require(item_id)
        current = ReviewState(item.state)

        if new_state not in _VALID_REVIEW_TRANSITIONS.get(current, set()):
            raise InvalidReviewStateError(
                f"Cannot transition from {current.value} to {new_state.value}"
            )

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE review_queue SET state = ?, updated_at = ? WHERE item_id = ?",
            (new_state.value, now, item_id),
        )
        self._conn.commit()

        item.state = new_state.value
        item.updated_at = now
        return item

    # ------------------------------------------------------------------
    # Review actions
    # ------------------------------------------------------------------

    def _add_action(
        self,
        item_id: str,
        action: ReviewAction,
    ) -> ReviewQueueItem:
        """Add a review action to an item and persist."""
        item = self.require(item_id)
        actions = list(item.actions)
        actions.append(asdict(action))

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE review_queue SET actions = ?, updated_at = ? WHERE item_id = ?",
            (json.dumps(actions, default=str), now, item_id),
        )
        self._conn.commit()

        item.actions = actions
        item.updated_at = now
        return item

    def approve(
        self,
        item_id: str,
        reviewer_id: str,
        reason: str = "",
        *,
        reviewer_kind: str = ReviewerKind.AGENT.value,
        evidence: Optional[dict[str, Any]] = None,
    ) -> ReviewQueueItem:
        """Approve a review queue item.

        Args:
            item_id: The review queue item ID.
            reviewer_id: The reviewer's ID.
            reason: Reason for approval.
            reviewer_kind: Kind of reviewer.
            evidence: Optional evidence dict.

        Returns:
            The updated ReviewQueueItem.

        Raises:
            ReviewAlreadyCompletedError: If the item is already completed.
        """
        item = self.require(item_id)
        if item.state != ReviewState.PENDING.value:
            raise ReviewAlreadyCompletedError(
                f"Review item '{item_id}' is already in state '{item.state}'"
            )

        action = ReviewAction(
            reviewer_id=reviewer_id,
            reviewer_kind=reviewer_kind,
            decision="approved",
            reason=reason,
            evidence=evidence or {},
        )

        self._add_action(item_id, action)
        return self._transition(item_id, ReviewState.APPROVED)

    def deny(
        self,
        item_id: str,
        reviewer_id: str,
        reason: str,
        *,
        reviewer_kind: str = ReviewerKind.AGENT.value,
        evidence: Optional[dict[str, Any]] = None,
    ) -> ReviewQueueItem:
        """Deny a review queue item.

        Args:
            item_id: The review queue item ID.
            reviewer_id: The reviewer's ID.
            reason: Reason for denial (required).
            reviewer_kind: Kind of reviewer.
            evidence: Optional evidence dict.

        Returns:
            The updated ReviewQueueItem.

        Raises:
            ReviewAlreadyCompletedError: If the item is already completed.
        """
        if not reason:
            raise ValueError("Reason is required for denial")

        item = self.require(item_id)
        if item.state != ReviewState.PENDING.value:
            raise ReviewAlreadyCompletedError(
                f"Review item '{item_id}' is already in state '{item.state}'"
            )

        action = ReviewAction(
            reviewer_id=reviewer_id,
            reviewer_kind=reviewer_kind,
            decision="denied",
            reason=reason,
            evidence=evidence or {},
        )

        self._add_action(item_id, action)
        return self._transition(item_id, ReviewState.DENIED)

    def escalate(
        self,
        item_id: str,
        reviewer_id: str,
        reason: str,
        *,
        reviewer_kind: str = ReviewerKind.AGENT.value,
        evidence: Optional[dict[str, Any]] = None,
    ) -> ReviewQueueItem:
        """Escalate a review queue item to a higher authority.

        Args:
            item_id: The review queue item ID.
            reviewer_id: The reviewer's ID.
            reason: Reason for escalation (required).
            reviewer_kind: Kind of reviewer.
            evidence: Optional evidence dict.

        Returns:
            The updated ReviewQueueItem.

        Raises:
            ReviewAlreadyCompletedError: If the item is already completed.
        """
        if not reason:
            raise ValueError("Reason is required for escalation")

        item = self.require(item_id)
        if item.state not in (ReviewState.PENDING.value, ReviewState.ESCALATED.value):
            raise ReviewAlreadyCompletedError(
                f"Review item '{item_id}' is already in state '{item.state}'"
            )

        action = ReviewAction(
            reviewer_id=reviewer_id,
            reviewer_kind=reviewer_kind,
            decision="escalated",
            reason=reason,
            evidence=evidence or {},
        )

        self._add_action(item_id, action)
        return self._transition(item_id, ReviewState.ESCALATED)

    def expire(self, item_id: str, reason: str = "Review timeout") -> ReviewQueueItem:
        """Expire a review queue item.

        Args:
            item_id: The review queue item ID.
            reason: Reason for expiration.

        Returns:
            The updated ReviewQueueItem.
        """
        item = self.require(item_id)
        if item.state not in (ReviewState.PENDING.value, ReviewState.ESCALATED.value):
            raise ReviewAlreadyCompletedError(
                f"Review item '{item_id}' is already in state '{item.state}'"
            )

        action = ReviewAction(
            reviewer_id="system",
            reviewer_kind=ReviewerKind.AUTOMATIC.value,
            decision="expired",
            reason=reason,
        )

        self._add_action(item_id, action)
        return self._transition(item_id, ReviewState.EXPIRED)

    # ------------------------------------------------------------------
    # Assign reviewer
    # ------------------------------------------------------------------

    def assign(
        self,
        item_id: str,
        reviewer_id: str,
        *,
        reviewer_kind: str = ReviewerKind.AGENT.value,
    ) -> ReviewQueueItem:
        """Assign a reviewer to a review queue item.

        Args:
            item_id: The review queue item ID.
            reviewer_id: The reviewer's ID.
            reviewer_kind: Kind of reviewer.

        Returns:
            The updated ReviewQueueItem.

        Raises:
            ReviewNotFoundError: If the item is not found.
        """
        item = self.require(item_id)
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE review_queue SET assigned_reviewer = ?, reviewer_kind = ?, updated_at = ? WHERE item_id = ?",
            (reviewer_id, reviewer_kind, now, item_id),
        )
        self._conn.commit()

        item.assigned_reviewer = reviewer_id
        item.reviewer_kind = reviewer_kind
        item.updated_at = now
        return item

    # ------------------------------------------------------------------
    # Remove
    # ------------------------------------------------------------------

    def remove(self, item_id: str) -> bool:
        """Remove a review queue item by ID.

        Returns True if the item was removed, False if not found.
        """
        cur = self._conn.cursor()
        cur.execute("DELETE FROM review_queue WHERE item_id = ?", (item_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def remove_by_proof_id(self, proof_id: str) -> bool:
        """Remove a review queue item by proof ID.

        Returns True if the item was removed, False if not found.
        """
        cur = self._conn.cursor()
        cur.execute("DELETE FROM review_queue WHERE proof_id = ?", (proof_id,))
        self._conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def stats(self) -> ReviewQueueStats:
        """Compute statistics for the review queue."""
        cur = self._conn.cursor()

        # Total counts by state
        cur.execute(
            "SELECT state, COUNT(*) as cnt FROM review_queue GROUP BY state"
        )
        state_counts: dict[str, int] = {}
        for row in cur.fetchall():
            state_counts[row["state"]] = row["cnt"]

        # Counts by priority
        cur.execute(
            "SELECT priority, COUNT(*) as cnt FROM review_queue GROUP BY priority"
        )
        priority_counts: dict[str, int] = {}
        for row in cur.fetchall():
            priority_counts[str(row["priority"])] = row["cnt"]

        # Counts by scope_kind
        cur.execute(
            "SELECT scope_kind, COUNT(*) as cnt FROM review_queue GROUP BY scope_kind"
        )
        scope_counts: dict[str, int] = {}
        for row in cur.fetchall():
            scope_counts[row["scope_kind"]] = row["cnt"]

        return ReviewQueueStats(
            total=sum(state_counts.values()),
            pending=state_counts.get(ReviewState.PENDING.value, 0),
            approved=state_counts.get(ReviewState.APPROVED.value, 0),
            denied=state_counts.get(ReviewState.DENIED.value, 0),
            escalated=state_counts.get(ReviewState.ESCALATED.value, 0),
            expired=state_counts.get(ReviewState.EXPIRED.value, 0),
            by_priority=priority_counts,
            by_scope=scope_counts,
        )

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def item_to_dict(self, item: ReviewQueueItem) -> dict[str, Any]:
        """Convert a ReviewQueueItem to a JSON-compatible dict."""
        return asdict(item)

    def item_from_dict(self, data: dict[str, Any]) -> ReviewQueueItem:
        """Create a ReviewQueueItem from a dict."""
        return ReviewQueueItem(
            item_id=data.get("item_id", ""),
            proof_id=data.get("proof_id", ""),
            proof_claim=data.get("proof_claim", ""),
            proof_state=data.get("proof_state", ProofState.PENDING.value),
            scope_kind=data.get("scope_kind", ScopeKind.COMMIT.value),
            priority=data.get("priority", ReviewPriority.NORMAL.value),
            state=data.get("state", ReviewState.PENDING.value),
            assigned_reviewer=data.get("assigned_reviewer", ""),
            reviewer_kind=data.get("reviewer_kind", ReviewerKind.AGENT.value),
            actions=data.get("actions", []),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
