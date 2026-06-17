"""
Offline-first work queue: queue work, proofs, revocations, settlements,
and capsule sync during network loss and reconcile on reconnect.

Provides typed dataclasses and a SQLite-backed stateful queue that models
explicit state transitions for offline/online operations. All authority-
sensitive items carry explicit policy/capability/proof fields for later
inspection, replay, or verification.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------


class WorkItemType(str, Enum):
    """Kind of work queued while offline."""
    WORK = "work"
    PROOF = "proof"
    REVOCATION = "revocation"
    SETTLEMENT = "settlement"
    CAPSULE_SYNC = "capsule_sync"


class WorkItemState(str, Enum):
    """Lifecycle states of a queued item."""
    PENDING = "pending"         # newly created
    QUEUED = "queued"           # accepted into the queue (offline)
    SENT = "sent"               # dispatched to recipient (online)
    ACKNOWLEDGED = "acknowledged"  # recipient confirmed
    FAILED = "failed"           # permanent failure after retries
    EXPIRED = "expired"         # deadline exceeded before sending


# Valid transitions from each state
_VALID_TRANSITIONS: Dict[WorkItemState, Tuple[WorkItemState, ...]] = {
    WorkItemState.PENDING: (WorkItemState.QUEUED, WorkItemState.EXPIRED),
    WorkItemState.QUEUED: (WorkItemState.SENT, WorkItemState.FAILED, WorkItemState.EXPIRED),
    WorkItemState.SENT: (WorkItemState.ACKNOWLEDGED, WorkItemState.FAILED),
    WorkItemState.ACKNOWLEDGED: (),
    WorkItemState.FAILED: (),
    WorkItemState.EXPIRED: (),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class OfflineQueueError(Exception):
    """Base exception for offline queue errors."""


class InvalidStateTransitionError(OfflineQueueError):
    """Raised when an illegal state transition is attempted."""


class ItemNotFoundError(OfflineQueueError):
    """Raised when a queue item is not found."""


class QueueFullError(OfflineQueueError):
    """Raised when the queue has reached its maximum capacity."""


class NetworkRequiredError(OfflineQueueError):
    """Raised when an online-only operation is attempted while offline."""


class AuthorizationError(OfflineQueueError):
    """Raised when a required policy/capability/proof is missing."""


# ---------------------------------------------------------------------------
# Core dataclass
# ---------------------------------------------------------------------------


@dataclass
class OfflineWorkItem:
    """A single work item queued during network loss.

    Fields:
        item_id: Unique identifier.
        item_type: Kind of work.
        sender_id: Origin agent id.
        recipient_id: Target agent id.
        payload: Arbitrary data for the operation.
        state: Current lifecycle state.
        retry_count: Number of send attempts.
        max_retries: Maximum attempts before marking FAILED.
        deadline: ISO-8601 timestamp after which item expires.
        created_at: Creation timestamp.
        updated_at: Last state change timestamp.
        policy_ref: Optional ai://policy reference required.
        capability_ref: Optional ai://capability reference required.
        proof_refs: Optional list of ai://proof references required.
        metadata: Extensible metadata.
    """
    item_id: str = ""
    item_type: WorkItemType = WorkItemType.WORK
    sender_id: str = ""
    recipient_id: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    state: WorkItemState = WorkItemState.PENDING
    retry_count: int = 0
    max_retries: int = 3
    deadline: str = ""
    created_at: str = ""
    updated_at: str = ""
    policy_ref: Optional[str] = None
    capability_ref: Optional[str] = None
    proof_refs: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.item_id:
            self.item_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        data = asdict(self)
        data["item_type"] = self.item_type.value
        data["state"] = self.state.value
        data["proof_refs"] = list(self.proof_refs) if self.proof_refs else None
        return data

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> OfflineWorkItem:
        """Deserialize from a dict (as produced by to_dict)."""
        proof_refs = raw.get("proof_refs")
        if proof_refs is not None:
            proof_refs = list(proof_refs)
        return cls(
            item_id=raw.get("item_id", ""),
            item_type=WorkItemType(raw.get("item_type", "work")),
            sender_id=raw.get("sender_id", ""),
            recipient_id=raw.get("recipient_id", ""),
            payload=raw.get("payload", {}),
            state=WorkItemState(raw.get("state", "pending")),
            retry_count=raw.get("retry_count", 0),
            max_retries=raw.get("max_retries", 3),
            deadline=raw.get("deadline", ""),
            created_at=raw.get("created_at", ""),
            updated_at=raw.get("updated_at", ""),
            policy_ref=raw.get("policy_ref"),
            capability_ref=raw.get("capability_ref"),
            proof_refs=proof_refs,
            metadata=raw.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return f"owi_{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# Queue store
# ---------------------------------------------------------------------------


class OfflineWorkQueue:
    """
    SQLite-backed offline-first work queue.

    Items are enqueued when a network loss is detected (or when explicitly
    called with offline=True).  When the connection is restored, a reconcile
    step drains the queue, sending each item to its recipient and advancing
    its state.  State transitions are enforced exactly according to
    _VALID_TRANSITIONS.

    Authority‑sensitive items (proofs, revocations, settlements, capsule_sync)
    must carry a non‑empty policy_ref, capability_ref, or proof_refs list
    when required; otherwise the enqueue is rejected with AuthorizationError.
    """

    MAX_ITEMS_DEFAULT = 10_000

    def __init__(self, db_path: str = ":memory:", max_items: int = MAX_ITEMS_DEFAULT) -> None:
        self._db_path = db_path
        self._max_items = max_items
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("""
                CREATE TABLE IF NOT EXISTS offline_work_queue (
                    item_id          TEXT PRIMARY KEY,
                    item_type        TEXT NOT NULL,
                    sender_id        TEXT NOT NULL,
                    recipient_id     TEXT NOT NULL,
                    state            TEXT NOT NULL,
                    retry_count      INTEGER NOT NULL DEFAULT 0,
                    max_retries      INTEGER NOT NULL DEFAULT 3,
                    deadline         TEXT NOT NULL DEFAULT '',
                    created_at       TEXT NOT NULL,
                    updated_at       TEXT NOT NULL,
                    policy_ref       TEXT,
                    capability_ref   TEXT,
                    payload          TEXT NOT NULL DEFAULT '{}',
                    proof_refs       TEXT,
                    metadata         TEXT NOT NULL DEFAULT '{}'
                )
            """)
            self._conn.commit()

    # ------------------------------------------------------------------
    # Capacity
    # ------------------------------------------------------------------

    def queue_size(self) -> int:
        """Return the number of items currently in the queue (any state)."""
        cur = self._conn.cursor()
        cur.execute("SELECT COUNT(*) FROM offline_work_queue")
        return cur.fetchone()[0]

    def count_state(self, state: WorkItemState) -> int:
        cur = self._conn.cursor()
        cur.execute("SELECT COUNT(*) FROM offline_work_queue WHERE state = ?", (state.value,))
        return cur.fetchone()[0]

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------

    def enqueue(
        self,
        item_type: WorkItemType,
        sender_id: str,
        recipient_id: str,
        payload: Dict[str, Any],
        *,
        policy_ref: Optional[str] = None,
        capability_ref: Optional[str] = None,
        proof_refs: Optional[List[str]] = None,
        deadline: str = "",
        max_retries: int = 3,
        metadata: Optional[Dict[str, Any]] = None,
        item_id: Optional[str] = None,
    ) -> OfflineWorkItem:
        """Create and enqueue a new work item.

        The item enters PENDING, then immediately transitions to QUEUED
        (assuming offline).  If the queue has reached max_items, raises
        QueueFullError.

        Raises:
            QueueFullError: If the queue size >= max_items.
            AuthorizationError: If required proof/capability inputs are missing.
        """
        # Authority checks for sensitive item types
        self._check_authority(item_type, policy_ref, capability_ref, proof_refs)

        # Enforce capacity
        if self.queue_size() >= self._max_items:
            raise QueueFullError(f"Queue full ({self._max_items} items)")

        item = OfflineWorkItem(
            item_id=item_id or _generate_id(),
            item_type=item_type,
            sender_id=sender_id,
            recipient_id=recipient_id,
            payload=payload,
            state=WorkItemState.PENDING,
            max_retries=max_retries,
            deadline=deadline,
            policy_ref=policy_ref,
            capability_ref=capability_ref,
            proof_refs=proof_refs,
            metadata=metadata or {},
        )

        with self._lock:
            cur = self._conn.cursor()
            proof_refs_json = json.dumps(proof_refs, sort_keys=True) if proof_refs else None
            cur.execute(
                """INSERT INTO offline_work_queue
                   (item_id, item_type, sender_id, recipient_id, state,
                    retry_count, max_retries, deadline, created_at, updated_at,
                    policy_ref, capability_ref, payload, proof_refs, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    item.item_id,
                    item.item_type.value,
                    item.sender_id,
                    item.recipient_id,
                    item.state.value,
                    item.retry_count,
                    item.max_retries,
                    item.deadline,
                    item.created_at,
                    item.updated_at,
                    item.policy_ref,
                    item.capability_ref,
                    json.dumps(item.payload, sort_keys=True),
                    proof_refs_json,
                    json.dumps(item.metadata, sort_keys=True),
                ),
            )
            self._conn.commit()

        # Advance to QUEUED
        return self._transition(item.item_id, WorkItemState.QUEUED)

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, item_id: str, new_state: WorkItemState) -> OfflineWorkItem:
        """Advance an item to a new state, enforcing valid transitions."""
        item = self.require(item_id)
        current = item.state
        if new_state not in _VALID_TRANSITIONS.get(current, ()):
            raise InvalidStateTransitionError(
                f"Cannot transition from '{current.value}' to '{new_state.value}' "
                f"for item {item_id!r}"
            )

        now = _now_iso()
        extra_sql = ""
        params: List[Any] = [new_state.value, now, item_id]

        if new_state == WorkItemState.SENT:
            # increment retry count
            extra_sql = ", retry_count = retry_count + 1"

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                f"UPDATE offline_work_queue SET state = ?, updated_at = ?{extra_sql} WHERE item_id = ?",
                params,
            )
            self._conn.commit()

        updated = self.require(item_id)
        return updated

    def mark_sent(self, item_id: str) -> OfflineWorkItem:
        """Transition a QUEUED item to SENT (dispatching it)."""
        return self._transition(item_id, WorkItemState.SENT)

    def acknowledge(self, item_id: str) -> OfflineWorkItem:
        """Transition a SENT item to ACKNOWLEDGED after remote confirmation."""
        return self._transition(item_id, WorkItemState.ACKNOWLEDGED)

    def fail_item(self, item_id: str) -> OfflineWorkItem:
        """Mark an item as FAILED (permanent)."""
        return self._transition(item_id, WorkItemState.FAILED)

    def expire_item(self, item_id: str) -> OfflineWorkItem:
        """Mark an item as EXPIRED because its deadline passed."""
        return self._transition(item_id, WorkItemState.EXPIRED)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, item_id: str) -> Optional[OfflineWorkItem]:
        """Retrieve an item by id."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM offline_work_queue WHERE item_id = ?", (item_id,))
        row = cur.fetchone()
        return self._row_to_item(row) if row else None

    def require(self, item_id: str) -> OfflineWorkItem:
        """Retrieve an item, raising ItemNotFoundError if missing."""
        item = self.get(item_id)
        if item is None:
            raise ItemNotFoundError(f"Item {item_id!r} not found")
        return item

    def list_items(
        self,
        state: Optional[WorkItemState] = None,
        item_type: Optional[WorkItemType] = None,
    ) -> List[OfflineWorkItem]:
        """List items, optionally filtered."""
        query = "SELECT * FROM offline_work_queue"
        conditions: List[str] = []
        params: List[str] = []
        if state is not None:
            conditions.append("state = ?")
            params.append(state.value)
        if item_type is not None:
            conditions.append("item_type = ?")
            params.append(item_type.value)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at"

        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_item(row) for row in cur.fetchall()]

    def list_queued(self) -> List[OfflineWorkItem]:
        """Shortcut for items in QUEUED state."""
        return self.list_items(state=WorkItemState.QUEUED)

    # ------------------------------------------------------------------
    # Reconciliation – process queued items when online
    # ------------------------------------------------------------------

    def reconcile(
        self,
        send_fn: Optional[Callable[[OfflineWorkItem], bool]] = None,
        ack_fn: Optional[Callable[[OfflineWorkItem], bool]] = None,
        online: bool = True,
    ) -> List[OfflineWorkItem]:
        """
        Drain QUEUED items.

        - If online is False, items remain QUEUED (no‑op).
        - For each QUEUED item, if a send_fn is provided, call it.
          On success (send_fn returns True) transition to SENT.
          If ack_fn is provided and returns True, transition to ACKNOWLEDGED.
          If send_fn fails, increment retry count; if retries exhausted,
          transition to FAILED.

        Also expires items whose deadline has passed.

        Returns the list of items that changed state.
        """
        if not online:
            return []

        changed: List[OfflineWorkItem] = []

        # Expire overdue items first
        now = datetime.now(timezone.utc)
        for item in self.list_queued():
            if item.deadline:
                try:
                    dl = datetime.fromisoformat(item.deadline.replace("Z", "+00:00"))
                    if now > dl:
                        expired = self.expire_item(item.item_id)
                        changed.append(expired)
                        continue
                except (ValueError, TypeError):
                    pass

        # Process remaining QUEUED items
        for item in self.list_queued():
            item = self.require(item.item_id)  # refresh
            self.mark_sent(item.item_id)

            if send_fn is not None:
                success = False
                try:
                    success = send_fn(item)
                except Exception:
                    pass

                if success:
                    item = self.get(item.item_id)
                    # If ack_fn permits, immediately acknowledge
                    if ack_fn is not None and ack_fn(item):
                        item = self.acknowledge(item.item_id)
                    else:
                        # Still in SENT state
                        pass
                else:
                    # Send failed once
                    item = self.get(item.item_id)
                    if item and item.retry_count >= item.max_retries:
                        item = self.fail_item(item.item_id)
                    else:
                        # Remain SENT for future retries (reset to QUEUED? better stay SENT)
                        pass
            else:
                # No send function – just mark as SENT (optimistic)
                pass

            changed.append(self.get(item.item_id))

        return changed

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def remove(self, item_id: str) -> bool:
        """Remove an item entirely. Returns True if deleted."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("DELETE FROM offline_work_queue WHERE item_id = ?", (item_id,))
            self._conn.commit()
            return cur.rowcount > 0

    def clear(self) -> None:
        """Delete all items (useful for testing)."""
        with self._lock:
            self._conn.execute("DELETE FROM offline_work_queue")
            self._conn.commit()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _check_authority(
        item_type: WorkItemType,
        policy_ref: Optional[str],
        capability_ref: Optional[str],
        proof_refs: Optional[List[str]],
    ) -> None:
        """Raise AuthorizationError if required authority evidence is missing."""
        if item_type in (WorkItemType.REVOCATION, WorkItemType.SETTLEMENT):
            # Must have at least a policy reference or capability
            if not policy_ref and not capability_ref:
                raise AuthorizationError(
                    f"{item_type.value} items require policy_ref or capability_ref"
                )
        if item_type in (WorkItemType.PROOF, WorkItemType.CAPSULE_SYNC):
            if not proof_refs:
                raise AuthorizationError(
                    f"{item_type.value} items require proof_refs"
                )

    def _row_to_item(self, row: sqlite3.Row) -> OfflineWorkItem:
        proof_refs = row["proof_refs"]
        if proof_refs:
            proof_refs = json.loads(proof_refs)
        return OfflineWorkItem(
            item_id=row["item_id"],
            item_type=WorkItemType(row["item_type"]),
            sender_id=row["sender_id"],
            recipient_id=row["recipient_id"],
            state=WorkItemState(row["state"]),
            retry_count=row["retry_count"],
            max_retries=row["max_retries"],
            deadline=row["deadline"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            payload=json.loads(row["payload"]),
            policy_ref=row["policy_ref"],
            capability_ref=row["capability_ref"],
            proof_refs=proof_refs,
            metadata=json.loads(row["metadata"]),
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Convenience function for offline‑then‑online pattern
# ---------------------------------------------------------------------------


def enqueue_during_outage(
    queue: OfflineWorkQueue,
    item_type: WorkItemType,
    sender_id: str,
    recipient_id: str,
    payload: Dict[str, Any],
    *,
    is_online: bool = False,
    send_fn: Optional[Callable[[OfflineWorkItem], bool]] = None,
    **kwargs: Any,
) -> Optional[OfflineWorkItem]:
    """
    If online and send_fn is provided, send the item immediately (not queued).
    Otherwise, enqueue it for later reconciliation.
    Returns the item if enqueued, or None if sent directly.
    """
    if is_online and send_fn is not None:
        # Build a transient item, send it, do not enqueue
        item = OfflineWorkItem(
            item_type=item_type,
            sender_id=sender_id,
            recipient_id=recipient_id,
            payload=payload,
            state=WorkItemState.SENT,
            **kwargs,
        )
        success = send_fn(item)
        if success:
            return None  # not queued
        # fall through to enqueue if send failed
    return queue.enqueue(
        item_type=item_type,
        sender_id=sender_id,
        recipient_id=recipient_id,
        payload=payload,
        **kwargs,
    )
