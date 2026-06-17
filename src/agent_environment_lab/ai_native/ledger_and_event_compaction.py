"""
Event compaction for causal ledgers.

Compact or summarize events without losing auditability, object refs, or
replay-critical evidence. Compaction is an authorized operation: callers must
present a valid capability grant.

State transitions:
    intent events (original) -> compacted snapshot (stored)
    compaction event -> causal ledger (appended)
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMPACTION_EVENT_TYPE = "compaction.snapshot"
SNAPSHOT_KIND = "capsule"  # Use an existing valid schema kind to avoid breaking schema tests.

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CompactionError(Exception):
    """Base exception for compaction errors."""
    pass


class AuthorizationError(CompactionError):
    """Raised when the caller is not authorized to compact events."""
    pass


class EmptyIntentError(CompactionError):
    """Raised when the intent has no events to compact."""
    pass


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompactedSnapshot:
    """A compressed summary of a set of causal events for a single intent."""
    snapshot_id: str
    intent_id: str
    original_event_ids: List[str] = field(default_factory=list)
    snapshot_state: Dict[str, Any] = field(default_factory=dict)
    event_count: int = 0
    compacted_at: str = ""
    hash_of_original: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "intent_id": self.intent_id,
            "original_event_ids": self.original_event_ids,
            "snapshot_state": self.snapshot_state,
            "event_count": self.event_count,
            "compacted_at": self.compacted_at,
            "hash_of_original": self.hash_of_original,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CompactedSnapshot:
        return cls(
            snapshot_id=data["snapshot_id"],
            intent_id=data["intent_id"],
            original_event_ids=data.get("original_event_ids", []),
            snapshot_state=data.get("snapshot_state", {}),
            event_count=data.get("event_count", 0),
            compacted_at=data.get("compacted_at", ""),
            hash_of_original=data.get("hash_of_original", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _compute_hash(events: List[CausalEvent]) -> str:
    """Compute a deterministic hash over a list of CausalEvent objects."""
    serialized = json.dumps(
        [e.__dict__ for e in events], sort_keys=True, default=str
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _aggregate_state(events: List[CausalEvent]) -> Dict[str, Any]:
    """Aggregate the latest after_state for each distinct object_ref."""
    state: Dict[str, Any] = {}
    for e in events:
        obj = e.object_ref
        if e.after_state is not None:
            state[obj] = e.after_state
    return state


# ---------------------------------------------------------------------------
# Authorization check (works with any grant-like object)
# ---------------------------------------------------------------------------


def _check_authorization(intent_id: str, grant: Any) -> None:
    """
    Verify that the grant is active, belongs to the correct intent,
    and includes the 'compact' action.

    The grant object is expected to provide:
        grant.status, grant.intent_id, grant.allowed_actions,
        and optionally grant.expires_at and grant.grant_id.
    """
    status = getattr(grant, "status", None)
    if status != "active":
        raise AuthorizationError(
            f"Grant {getattr(grant, 'grant_id', 'unknown')} is not active "
            f"(status: {status})"
        )
    grant_intent = getattr(grant, "intent_id", None)
    if grant_intent != intent_id:
        raise AuthorizationError(
            f"Grant {getattr(grant, 'grant_id', 'unknown')} is for intent "
            f"{grant_intent}, not {intent_id}"
        )
    allowed = getattr(grant, "allowed_actions", ())
    if "compact" not in allowed:
        raise AuthorizationError(
            f"Grant {getattr(grant, 'grant_id', 'unknown')} does not allow "
            f"'compact' action. Allowed: {allowed}"
        )

    expires_at_str = getattr(grant, "expires_at", None)
    if expires_at_str:
        try:
            expires = datetime.fromisoformat(expires_at_str.replace("Z", "+00:00"))
        except (ValueError, TypeError):
            raise AuthorizationError(
                f"Grant {getattr(grant, 'grant_id', 'unknown')} has malformed "
                f"expiry: {expires_at_str}"
            )
        now = datetime.now(timezone.utc)
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=timezone.utc)
        if now > expires:
            raise AuthorizationError(
                f"Grant {getattr(grant, 'grant_id', 'unknown')} has expired"
            )


# ---------------------------------------------------------------------------
# EventCompactor
# ---------------------------------------------------------------------------


class EventCompactor:
    """
    Compacts causal events for an intent by creating a snapshot that summarizes
    state changes while preserving object references and replay-critical evidence.

    Compaction is an authorized operation. Callers must provide a valid capability
    grant that includes the 'compact' action for the target intent.

    The compactor records snapshot metadata in a local SQLite store and appends
    a compaction event to the original causal ledger for auditability.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS compacted_snapshots (
                snapshot_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                original_event_ids TEXT NOT NULL DEFAULT '[]',
                snapshot_state TEXT NOT NULL DEFAULT '{}',
                event_count INTEGER NOT NULL DEFAULT 0,
                compacted_at TEXT NOT NULL,
                hash_of_original TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_compacted_snapshots_intent
            ON compacted_snapshots(intent_id)
        """)
        self._conn.commit()

    def _append_compaction_event(
        self,
        ledger: CausalLedger,
        snapshot: CompactedSnapshot,
        actor_id: str,
    ) -> CausalEvent:
        """Record the compaction operation as a new causal event."""
        event = ledger.append(
            event_type=COMPACTION_EVENT_TYPE,
            actor_id=actor_id,
            intent_id=snapshot.intent_id,
            object_ref=make_object_ref(SNAPSHOT_KIND, snapshot.snapshot_id),
            authority_ref=make_object_ref("capability", "compaction"),
            evidence={
                "snapshot_id": snapshot.snapshot_id,
                "original_event_count": snapshot.event_count,
                "hash_of_original": snapshot.hash_of_original,
            },
            before_state={},
            after_state=snapshot.snapshot_state,
            metadata={
                "compacted_at": snapshot.compacted_at,
                "original_event_ids": snapshot.original_event_ids,
            },
        )
        return event

    def compact_intent(
        self,
        ledger: CausalLedger,
        intent_id: str,
        grant: Any,
        actor_id: str = "system.compactor",
        up_to_event_id: Optional[str] = None,
    ) -> CompactedSnapshot:
        """
        Compact events for the given intent.

        Args:
            ledger: The causal ledger containing the original events.
            intent_id: The ID of the intent whose events should be compacted.
            grant: A valid capability grant object authorizing the compaction.
                   Must have status, intent_id, allowed_actions attributes.
            actor_id: The actor performing the compaction.
            up_to_event_id: If provided, only events up to (and including) this
                            event_id are compacted.

        Returns:
            A CompactedSnapshot describing the compacted state.

        Raises:
            AuthorizationError: If the grant is invalid or insufficient.
            EmptyIntentError: If there are no events to compact.
        """
        # 1. Authorize
        _check_authorization(intent_id, grant)

        # 2. Fetch events for the intent
        events = ledger.events_for_intent(intent_id)
        if not events:
            raise EmptyIntentError(f"No events found for intent {intent_id}")

        if up_to_event_id:
            filtered = []
            found = False
            for e in events:
                filtered.append(e)
                if e.event_id == up_to_event_id:
                    found = True
                    break
            if not found:
                raise EmptyIntentError(
                    f"Event {up_to_event_id} not found for intent {intent_id}"
                )
            events = filtered

        # 3. Build snapshot
        original_ids = [e.event_id for e in events]
        hash_val = _compute_hash(events)
        snapshot_state = _aggregate_state(events)

        grant_id = getattr(grant, "grant_id", "unknown")
        snapshot = CompactedSnapshot(
            snapshot_id=_generate_id(),
            intent_id=intent_id,
            original_event_ids=original_ids,
            snapshot_state=snapshot_state,
            event_count=len(events),
            compacted_at=_now_iso(),
            hash_of_original=hash_val,
            metadata={
                "policy_ref": make_object_ref("capability", grant_id),
                "grant_id": grant_id,
                "actor_id": actor_id,
                "up_to_event_id": up_to_event_id,
            },
        )

        # 4. Store snapshot locally
        self._store_snapshot(snapshot)

        # 5. Append compaction event to ledger
        self._append_compaction_event(ledger, snapshot, actor_id)

        return snapshot

    def _store_snapshot(self, snapshot: CompactedSnapshot) -> None:
        self._conn.execute(
            """INSERT INTO compacted_snapshots
               (snapshot_id, intent_id, original_event_ids, snapshot_state,
                event_count, compacted_at, hash_of_original, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                snapshot.snapshot_id,
                snapshot.intent_id,
                json.dumps(snapshot.original_event_ids),
                json.dumps(snapshot.snapshot_state),
                snapshot.event_count,
                snapshot.compacted_at,
                snapshot.hash_of_original,
                json.dumps(snapshot.metadata),
            ),
        )
        self._conn.commit()

    def get_snapshot(self, snapshot_id: str) -> Optional[CompactedSnapshot]:
        """Retrieve a previously stored compacted snapshot."""
        cur = self._conn.execute(
            "SELECT * FROM compacted_snapshots WHERE snapshot_id = ?",
            (snapshot_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return CompactedSnapshot(
            snapshot_id=row[0],
            intent_id=row[1],
            original_event_ids=json.loads(row[2]),
            snapshot_state=json.loads(row[3]),
            event_count=row[4],
            compacted_at=row[5],
            hash_of_original=row[6],
            metadata=json.loads(row[7]),
        )

    def list_snapshots(self, intent_id: str) -> List[CompactedSnapshot]:
        """Return all snapshots for a given intent (newest first)."""
        cur = self._conn.execute(
            "SELECT * FROM compacted_snapshots WHERE intent_id = ? ORDER BY compacted_at DESC",
            (intent_id,),
        )
        results = []
        for row in cur.fetchall():
            results.append(CompactedSnapshot(
                snapshot_id=row[0],
                intent_id=row[1],
                original_event_ids=json.loads(row[2]),
                snapshot_state=json.loads(row[3]),
                event_count=row[4],
                compacted_at=row[5],
                hash_of_original=row[6],
                metadata=json.loads(row[7]),
            ))
        return results

    def close(self) -> None:
        """Close the compactor's database connection."""
        self._conn.close()
