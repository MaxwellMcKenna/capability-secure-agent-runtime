"""
Async Agent Mailbox: queue intent offers, proofs, revocations, disputes,
receipts, and callbacks without modelling human email.

Provides an SQLite-backed mailbox with explicit state transitions,
authority requirements, and an event log for later inspection/replay.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_MESSAGE_TYPES = frozenset({
    "intent_offer",
    "proof",
    "revocation",
    "dispute",
    "receipt",
    "callback",
})

VALID_STATUSES = frozenset({
    "pending",
    "delivered",
    "acknowledged",
    "rejected",
    "expired",
    "processed",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MailboxError(Exception):
    """Base exception for mailbox errors."""
    pass


class InvalidMessageTypeError(MailboxError):
    """Raised when an unsupported message type is used."""
    def __init__(self, msg_type: str) -> None:
        super().__init__(f"Invalid message type: {msg_type!r}")


class InvalidStatusTransitionError(MailboxError):
    """Raised when an illegal status transition is attempted."""
    def __init__(self, current: str, target: str) -> None:
        super().__init__(
            f"Cannot transition from {current!r} to {target!r}"
        )


class MessageNotFoundError(MailboxError):
    """Raised when a message is not found."""
    def __init__(self, message_id: str) -> None:
        super().__init__(f"Message not found: {message_id!r}")


class AuthorityDeniedError(MailboxError):
    """Raised when required authority proof is missing or invalid."""
    def __init__(self, reason: str = "") -> None:
        super().__init__(f"Authority denied: {reason}" if reason else "Authority denied")


class DuplicateMessageError(MailboxError):
    """Raised when a message with a given ID already exists."""
    def __init__(self, message_id: str) -> None:
        super().__init__(f"Duplicate message id: {message_id!r}")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------

_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"delivered", "rejected", "expired"}),
    "delivered": frozenset({"acknowledged", "rejected", "processed", "expired"}),
    "acknowledged": frozenset({"processed", "rejected", "expired"}),
    "processed": frozenset(),
    "rejected": frozenset(),
    "expired": frozenset(),
}


def _validate_transition(current: str, target: str) -> None:
    allowed = _TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise InvalidStatusTransitionError(current, target)


# ---------------------------------------------------------------------------
# MailboxMessage dataclass
# ---------------------------------------------------------------------------


@dataclass
class MailboxMessage:
    """A message in the async agent mailbox."""
    message_id: str
    msg_type: str  # one of VALID_MESSAGE_TYPES
    sender_id: str
    recipient_id: str
    payload: dict[str, Any]
    status: str = "pending"
    required_authority: str = ""  # e.g. capability token id or proof ref
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.message_id:
            self.message_id = _generate_id()
        if self.msg_type not in VALID_MESSAGE_TYPES:
            raise InvalidMessageTypeError(self.msg_type)
        if self.status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {self.status!r}")
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


# ---------------------------------------------------------------------------
# MailboxEvent dataclass
# ---------------------------------------------------------------------------


@dataclass
class MailboxEvent:
    """A state transition event recorded by the mailbox."""
    event_id: str
    message_id: str
    from_status: str
    to_status: str
    reason: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()


# ---------------------------------------------------------------------------
# AsyncAgentMailbox
# ---------------------------------------------------------------------------


class AsyncAgentMailbox:
    """
    SQLite-backed mailbox for agent-to-agent messaging.

    Supports six message types: intent_offer, proof, revocation, dispute,
    receipt, callback. All state transitions are explicit and recorded.
    Authority checks are performed via required_authority fields; the
    caller must supply matching authority tokens where required.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS mailbox_messages (
                message_id TEXT PRIMARY KEY,
                msg_type TEXT NOT NULL,
                sender_id TEXT NOT NULL,
                recipient_id TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                required_authority TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS mailbox_events (
                event_id TEXT PRIMARY KEY,
                message_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (message_id) REFERENCES mailbox_messages(message_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_recipient ON mailbox_messages(recipient_id, status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_type ON mailbox_messages(msg_type)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def enqueue(
        self,
        msg_type: str,
        sender_id: str,
        recipient_id: str,
        payload: dict[str, Any],
        *,
        required_authority: str = "",
        metadata: dict[str, Any] | None = None,
        message_id: str | None = None,
    ) -> MailboxMessage:
        """Enqueue a new message.

        Args:
            msg_type: One of VALID_MESSAGE_TYPES.
            sender_id: Sender agent identifier.
            recipient_id: Recipient agent identifier.
            payload: JSON-serializable message body.
            required_authority: Optional authority proof required for dequeue.
            metadata: Optional metadata dict.
            message_id: Optional explicit message id (auto-generated if None).

        Returns:
            The created MailboxMessage in 'pending' status.

        Raises:
            InvalidMessageTypeError: If msg_type is invalid.
            DuplicateMessageError: If message_id already exists.
        """
        if msg_type not in VALID_MESSAGE_TYPES:
            raise InvalidMessageTypeError(msg_type)

        mid = message_id or _generate_id()
        now = _now_iso()

        # Check duplicate
        cur = self._conn.cursor()
        cur.execute("SELECT 1 FROM mailbox_messages WHERE message_id = ?", (mid,))
        if cur.fetchone() is not None:
            raise DuplicateMessageError(mid)

        payload_json = json.dumps(payload, sort_keys=True)
        meta_json = json.dumps(metadata or {}, sort_keys=True)

        cur.execute(
            """INSERT INTO mailbox_messages
               (message_id, msg_type, sender_id, recipient_id, payload,
                status, required_authority, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?)""",
            (mid, msg_type, sender_id, recipient_id, payload_json,
             required_authority, meta_json, now, now),
        )
        self._conn.commit()

        msg = MailboxMessage(
            message_id=mid,
            msg_type=msg_type,
            sender_id=sender_id,
            recipient_id=recipient_id,
            payload=payload,
            status="pending",
            required_authority=required_authority,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )
        self._record_event(
            message_id=mid,
            from_status="",
            to_status="pending",
            reason="enqueued",
        )
        return msg

    def get(self, message_id: str) -> MailboxMessage | None:
        """Retrieve a message by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM mailbox_messages WHERE message_id = ?",
            (message_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_message(row)

    def _row_to_message(self, row: sqlite3.Row) -> MailboxMessage:
        return MailboxMessage(
            message_id=row["message_id"],
            msg_type=row["msg_type"],
            sender_id=row["sender_id"],
            recipient_id=row["recipient_id"],
            payload=json.loads(row["payload"]),
            status=row["status"],
            required_authority=row["required_authority"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def require(self, message_id: str) -> MailboxMessage:
        """Retrieve a message, raising MessageNotFoundError if missing."""
        msg = self.get(message_id)
        if msg is None:
            raise MessageNotFoundError(message_id)
        return msg

    # ------------------------------------------------------------------
    # Delivery (dequeue)
    # ------------------------------------------------------------------

    def dequeue(
        self,
        message_id: str,
        authority_token: str = "",
    ) -> MailboxMessage:
        """
        Dequeue a pending message and transition to 'delivered'.

        If the message has a required_authority field, the supplied
        authority_token must match.  No match raises AuthorityDeniedError.

        Returns the updated MailboxMessage.
        """
        msg = self.require(message_id)
        if msg.status != "pending":
            raise InvalidStatusTransitionError(msg.status, "delivered")

        # Authority check
        if msg.required_authority and msg.required_authority != authority_token:
            raise AuthorityDeniedError(
                f"Required authority '{msg.required_authority}' not satisfied"
            )

        return self._set_status(message_id, "delivered", reason="dequeued")

    # ------------------------------------------------------------------
    # Other transitions
    # ------------------------------------------------------------------

    def acknowledge(self, message_id: str) -> MailboxMessage:
        """Transition from delivered to acknowledged."""
        msg = self.require(message_id)
        if msg.status != "delivered":
            raise InvalidStatusTransitionError(msg.status, "acknowledged")
        return self._set_status(message_id, "acknowledged", reason="acknowledged by recipient")

    def reject(self, message_id: str, reason: str) -> MailboxMessage:
        """Transition from pending or delivered to rejected."""
        msg = self.require(message_id)
        if msg.status not in ("pending", "delivered", "acknowledged"):
            raise InvalidStatusTransitionError(msg.status, "rejected")
        return self._set_status(message_id, "rejected", reason=reason)

    def process(self, message_id: str) -> MailboxMessage:
        """Transition from delivered to processed."""
        msg = self.require(message_id)
        if msg.status != "delivered":
            raise InvalidStatusTransitionError(msg.status, "processed")
        return self._set_status(message_id, "processed", reason="processed")

    def expire(self, message_id: str, reason: str = "TTL expired") -> MailboxMessage:
        """Transition from pending or delivered to expired."""
        msg = self.require(message_id)
        if msg.status not in ("pending", "delivered", "acknowledged"):
            raise InvalidStatusTransitionError(msg.status, "expired")
        return self._set_status(message_id, "expired", reason=reason)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _set_status(
        self,
        message_id: str,
        new_status: str,
        reason: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> MailboxMessage:
        msg = self.require(message_id)
        _validate_transition(msg.status, new_status)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE mailbox_messages SET status = ?, updated_at = ? WHERE message_id = ?",
            (new_status, now, message_id),
        )
        self._conn.commit()

        self._record_event(
            message_id=message_id,
            from_status=msg.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        msg.status = new_status
        msg.updated_at = now
        return msg

    def _record_event(
        self,
        message_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> None:
        event = MailboxEvent(
            event_id="",
            message_id=message_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO mailbox_events
               (event_id, message_id, from_status, to_status, reason,
                timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.message_id,
                event.from_status,
                event.to_status,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def list(
        self,
        recipient_id: str | None = None,
        msg_type: str | None = None,
        status: str | None = None,
        limit: int = 100,
    ) -> list[MailboxMessage]:
        """List messages with optional filters."""
        cur = self._conn.cursor()
        query = "SELECT * FROM mailbox_messages WHERE 1=1"
        params: list[Any] = []
        if recipient_id is not None:
            query += " AND recipient_id = ?"
            params.append(recipient_id)
        if msg_type is not None:
            query += " AND msg_type = ?"
            params.append(msg_type)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at ASC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [self._row_to_message(row) for row in cur.fetchall()]

    def events(self, message_id: str) -> list[MailboxEvent]:
        """Return all events for a given message, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM mailbox_events WHERE message_id = ? ORDER BY timestamp ASC",
            (message_id,),
        )
        return [
            MailboxEvent(
                event_id=row["event_id"],
                message_id=row["message_id"],
                from_status=row["from_status"],
                to_status=row["to_status"],
                reason=row["reason"],
                timestamp=row["timestamp"],
                metadata=json.loads(row["metadata"]),
            )
            for row in cur.fetchall()
        ]

    # ------------------------------------------------------------------
    # Serialization (for export/replay)
    # ------------------------------------------------------------------

    def export_message(self, message_id: str) -> dict[str, Any]:
        """Return a serializable dict of a message and its events."""
        msg = self.require(message_id)
        evts = self.events(message_id)
        return {
            "schema_version": SCHEMA_VERSION,
            "message": {
                "message_id": msg.message_id,
                "msg_type": msg.msg_type,
                "sender_id": msg.sender_id,
                "recipient_id": msg.recipient_id,
                "payload": msg.payload,
                "status": msg.status,
                "required_authority": msg.required_authority,
                "metadata": msg.metadata,
                "created_at": msg.created_at,
                "updated_at": msg.updated_at,
            },
            "events": [
                {
                    "event_id": e.event_id,
                    "from_status": e.from_status,
                    "to_status": e.to_status,
                    "reason": e.reason,
                    "timestamp": e.timestamp,
                    "metadata": e.metadata,
                }
                for e in evts
            ],
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------


def create_intent_offer(
    mailbox: AsyncAgentMailbox,
    sender_id: str,
    recipient_id: str,
    intent_data: dict[str, Any],
    required_authority: str = "",
    metadata: dict[str, Any] | None = None,
) -> MailboxMessage:
    """Enqueue an intent_offer message."""
    return mailbox.enqueue(
        msg_type="intent_offer",
        sender_id=sender_id,
        recipient_id=recipient_id,
        payload=intent_data,
        required_authority=required_authority,
        metadata=metadata,
    )


def create_proof_delivery(
    mailbox: AsyncAgentMailbox,
    sender_id: str,
    recipient_id: str,
    proof_data: dict[str, Any],
    required_authority: str = "",
    metadata: dict[str, Any] | None = None,
) -> MailboxMessage:
    """Enqueue a proof message."""
    return mailbox.enqueue(
        msg_type="proof",
        sender_id=sender_id,
        recipient_id=recipient_id,
        payload=proof_data,
        required_authority=required_authority,
        metadata=metadata,
    )


def create_receipt(
    mailbox: AsyncAgentMailbox,
    sender_id: str,
    recipient_id: str,
    receipt_data: dict[str, Any],
    required_authority: str = "",
    metadata: dict[str, Any] | None = None,
) -> MailboxMessage:
    """Enqueue a receipt message."""
    return mailbox.enqueue(
        msg_type="receipt",
        sender_id=sender_id,
        recipient_id=recipient_id,
        payload=receipt_data,
        required_authority=required_authority,
        metadata=metadata,
    )
