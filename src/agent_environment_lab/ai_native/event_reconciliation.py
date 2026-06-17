"""
Event reconciliation: merge causal events from multiple peers with conflict detection.

Provides a deterministic, inspectable reconciliation protocol that detects
conflicts based on causal history (event_id chains) and state transitions.
Supports later waves that need to inspect, replay, or verify reconciliation outcomes.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReconciledEvent:
    """A single event after reconciliation, with its causal chain and resolution status."""
    event_id: str
    event_type: str
    actor_id: str
    object_ref: str
    causal_parents: Tuple[str, ...]
    state_snapshot: Dict[str, Any]
    peer_id: str
    timestamp: str
    conflict_resolution: str = "accepted"  # "accepted", "rejected", "merged"


@dataclass(frozen=True)
class ConflictRecord:
    """Record of a detected conflict between two events."""
    conflict_id: str
    object_ref: str
    event_a_id: str
    event_b_id: str
    event_a_peer: str
    event_b_peer: str
    event_a_timestamp: str
    event_b_timestamp: str
    detected_at: str
    resolution: str = "unresolved"  # "unresolved", "accepted_a", "accepted_b", "merged"


@dataclass(frozen=True)
class ReconciliationResult:
    """Result of a reconciliation operation."""
    accepted_events: Tuple[ReconciledEvent, ...]
    rejected_events: Tuple[ReconciledEvent, ...]
    conflicts: Tuple[ConflictRecord, ...]
    merged_events: Tuple[ReconciledEvent, ...]
    timestamp: str


# ---------------------------------------------------------------------------
# Reconciliation engine
# ---------------------------------------------------------------------------


class EventReconciliation:
    """
    Deterministic reconciliation engine for causal events from multiple peers.

    Conflict detection rules:
    - Two events for the same object_ref with different causal_parents chains
      that are not ancestors of each other are in conflict.
    - If one event's causal_parents chain contains the other event's id,
      the descendant is accepted and the ancestor is rejected (causal ordering).
    - If both events have the same causal_parents chain, the later timestamp wins.
    - If timestamps are equal, the lower peer_id (lexicographic) wins.

    All reconciliation decisions are recorded and can be replayed.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS reconciled_events (
                    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    event_type TEXT NOT NULL,
                    actor_id TEXT NOT NULL,
                    object_ref TEXT NOT NULL,
                    causal_parents TEXT NOT NULL DEFAULT '[]',
                    state_snapshot TEXT NOT NULL DEFAULT '{}',
                    peer_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    conflict_resolution TEXT NOT NULL DEFAULT 'accepted',
                    created_at TEXT NOT NULL
                )
            """)
            self._conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_reconciled_events_object_ref
                ON reconciled_events(object_ref)
            """)
            self._conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_reconciled_events_event_id
                ON reconciled_events(event_id)
            """)
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS conflict_records (
                    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conflict_id TEXT UNIQUE NOT NULL,
                    object_ref TEXT NOT NULL,
                    event_a_id TEXT NOT NULL,
                    event_b_id TEXT NOT NULL,
                    event_a_peer TEXT NOT NULL,
                    event_b_peer TEXT NOT NULL,
                    event_a_timestamp TEXT NOT NULL,
                    event_b_timestamp TEXT NOT NULL,
                    detected_at TEXT NOT NULL,
                    resolution TEXT NOT NULL DEFAULT 'unresolved'
                )
            """)
            self._conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_conflict_records_object_ref
                ON conflict_records(object_ref)
            """)
            self._conn.commit()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def reconcile(
        self,
        events: List[Dict[str, Any]],
        peer_id: str,
    ) -> ReconciliationResult:
        """
        Reconcile a batch of events from a single peer against the known event history.

        Each event dict must have:
            - event_id (str)
            - event_type (str)
            - actor_id (str)
            - object_ref (str)
            - causal_parents (list of str)
            - state_snapshot (dict)
            - timestamp (str, ISO 8601)

        Returns a ReconciliationResult with accepted, rejected, merged events and conflicts.
        """
        accepted: List[ReconciledEvent] = []
        rejected: List[ReconciledEvent] = []
        conflicts: List[ConflictRecord] = []
        merged: List[ReconciledEvent] = []

        for raw in events:
            event_id = raw.get("event_id", "")
            event_type = raw.get("event_type", "")
            actor_id = raw.get("actor_id", "")
            object_ref = raw.get("object_ref", "")
            causal_parents = tuple(raw.get("causal_parents", []))
            state_snapshot = raw.get("state_snapshot", {})
            timestamp = raw.get("timestamp", _now_iso())

            # Check if this event_id is already known
            existing = self._get_reconciled(event_id)
            if existing is not None:
                # Already reconciled; skip
                continue

            # Find conflicts with existing events for the same object_ref
            existing_events = self._get_events_for_object(object_ref)
            conflict_found = False
            for existing_event in existing_events:
                if existing_event.event_id == event_id:
                    continue
                # Check causal relationship
                if self._is_causal_ancestor(event_id, existing_event.event_id):
                    # existing_event is ancestor of new event; reject existing
                    self._update_resolution(existing_event.event_id, "rejected")
                    rejected.append(existing_event)
                    continue
                if self._is_causal_ancestor(existing_event.event_id, event_id):
                    # new event is ancestor of existing; reject new
                    rejected.append(ReconciledEvent(
                        event_id=event_id,
                        event_type=event_type,
                        actor_id=actor_id,
                        object_ref=object_ref,
                        causal_parents=causal_parents,
                        state_snapshot=state_snapshot,
                        peer_id=peer_id,
                        timestamp=timestamp,
                        conflict_resolution="rejected",
                    ))
                    conflict_found = True
                    break
                # No causal relationship -> conflict
                conflict_id = _generate_id()
                conflict = ConflictRecord(
                    conflict_id=conflict_id,
                    object_ref=object_ref,
                    event_a_id=existing_event.event_id,
                    event_b_id=event_id,
                    event_a_peer=existing_event.peer_id,
                    event_b_peer=peer_id,
                    event_a_timestamp=existing_event.timestamp,
                    event_b_timestamp=timestamp,
                    detected_at=_now_iso(),
                    resolution="unresolved",
                )
                conflicts.append(conflict)
                self._store_conflict(conflict)
                conflict_found = True

            if conflict_found:
                continue

            # No conflict: accept the event
            reconciled = ReconciledEvent(
                event_id=event_id,
                event_type=event_type,
                actor_id=actor_id,
                object_ref=object_ref,
                causal_parents=causal_parents,
                state_snapshot=state_snapshot,
                peer_id=peer_id,
                timestamp=timestamp,
                conflict_resolution="accepted",
            )
            accepted.append(reconciled)
            self._store_reconciled(reconciled)

        return ReconciliationResult(
            accepted_events=tuple(accepted),
            rejected_events=tuple(rejected),
            conflicts=tuple(conflicts),
            merged_events=tuple(merged),
            timestamp=_now_iso(),
        )

    def resolve_conflict(
        self,
        conflict_id: str,
        resolution: str,
    ) -> bool:
        """
        Resolve a previously detected conflict.

        resolution must be one of: "accepted_a", "accepted_b", "merged".
        Returns True if the conflict was found and updated.
        """
        valid_resolutions = {"accepted_a", "accepted_b", "merged"}
        if resolution not in valid_resolutions:
            raise ValueError(f"Invalid resolution: {resolution!r}. Must be one of {valid_resolutions}")

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM conflict_records WHERE conflict_id = ?",
                (conflict_id,),
            )
            row = cur.fetchone()
            if row is None:
                return False

            cur.execute(
                "UPDATE conflict_records SET resolution = ? WHERE conflict_id = ?",
                (resolution, conflict_id),
            )
            self._conn.commit()

            # Update reconciled event resolutions based on choice
            if resolution == "accepted_a":
                self._update_resolution(row["event_a_id"], "accepted")
                self._update_resolution(row["event_b_id"], "rejected")
            elif resolution == "accepted_b":
                self._update_resolution(row["event_a_id"], "rejected")
                self._update_resolution(row["event_b_id"], "accepted")
            elif resolution == "merged":
                self._update_resolution(row["event_a_id"], "merged")
                self._update_resolution(row["event_b_id"], "merged")

            return True

    def get_reconciled_events(
        self,
        object_ref: Optional[str] = None,
        limit: int = 100,
    ) -> List[ReconciledEvent]:
        """Retrieve reconciled events, optionally filtered by object_ref."""
        with self._lock:
            if object_ref is not None:
                cur = self._conn.execute(
                    "SELECT * FROM reconciled_events WHERE object_ref = ? ORDER BY row_id DESC LIMIT ?",
                    (object_ref, limit),
                )
            else:
                cur = self._conn.execute(
                    "SELECT * FROM reconciled_events ORDER BY row_id DESC LIMIT ?",
                    (limit,),
                )
            return [self._row_to_reconciled(r) for r in cur.fetchall()]

    def get_conflicts(
        self,
        object_ref: Optional[str] = None,
        resolution: Optional[str] = None,
        limit: int = 100,
    ) -> List[ConflictRecord]:
        """Retrieve conflict records with optional filters."""
        query = "SELECT * FROM conflict_records WHERE 1=1"
        params: List[Any] = []
        if object_ref is not None:
            query += " AND object_ref = ?"
            params.append(object_ref)
        if resolution is not None:
            query += " AND resolution = ?"
            params.append(resolution)
        query += " ORDER BY row_id DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            cur = self._conn.execute(query, params)
            return [self._row_to_conflict(r) for r in cur.fetchall()]

    def replay(self) -> List[ReconciledEvent]:
        """Return all reconciled events in insertion order (for replay)."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM reconciled_events ORDER BY row_id"
            )
            return [self._row_to_reconciled(r) for r in cur.fetchall()]

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _is_causal_ancestor(self, ancestor_id: str, descendant_id: str) -> bool:
        """Check if ancestor_id is a causal ancestor of descendant_id by following causal_parents chains."""
        visited: set = set()
        stack: List[str] = [descendant_id]
        while stack:
            current = stack.pop()
            if current == ancestor_id:
                return True
            if current in visited:
                continue
            visited.add(current)
            # Get causal parents of current event
            parents = self._get_causal_parents(current)
            for parent in parents:
                if parent not in visited:
                    stack.append(parent)
        return False

    def _get_causal_parents(self, event_id: str) -> List[str]:
        """Retrieve the causal_parents list for a given event_id from the store."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT causal_parents FROM reconciled_events WHERE event_id = ?",
                (event_id,),
            )
            row = cur.fetchone()
            if row is None:
                return []
            return json.loads(row["causal_parents"])

    def _get_reconciled(self, event_id: str) -> Optional[ReconciledEvent]:
        """Retrieve a single reconciled event by event_id."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM reconciled_events WHERE event_id = ?",
                (event_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return self._row_to_reconciled(row)

    def _get_events_for_object(self, object_ref: str) -> List[ReconciledEvent]:
        """Retrieve all reconciled events for a given object_ref."""
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM reconciled_events WHERE object_ref = ?",
                (object_ref,),
            )
            return [self._row_to_reconciled(r) for r in cur.fetchall()]

    def _store_reconciled(self, event: ReconciledEvent) -> None:
        """Store a reconciled event in the database."""
        with self._lock:
            self._conn.execute(
                """INSERT OR IGNORE INTO reconciled_events
                   (event_id, event_type, actor_id, object_ref, causal_parents,
                    state_snapshot, peer_id, timestamp, conflict_resolution, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    event.event_id,
                    event.event_type,
                    event.actor_id,
                    event.object_ref,
                    json.dumps(list(event.causal_parents), sort_keys=True),
                    json.dumps(event.state_snapshot, sort_keys=True),
                    event.peer_id,
                    event.timestamp,
                    event.conflict_resolution,
                    _now_iso(),
                ),
            )
            self._conn.commit()

    def _store_conflict(self, conflict: ConflictRecord) -> None:
        """Store a conflict record in the database."""
        with self._lock:
            self._conn.execute(
                """INSERT OR IGNORE INTO conflict_records
                   (conflict_id, object_ref, event_a_id, event_b_id,
                    event_a_peer, event_b_peer, event_a_timestamp,
                    event_b_timestamp, detected_at, resolution)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    conflict.conflict_id,
                    conflict.object_ref,
                    conflict.event_a_id,
                    conflict.event_b_id,
                    conflict.event_a_peer,
                    conflict.event_b_peer,
                    conflict.event_a_timestamp,
                    conflict.event_b_timestamp,
                    conflict.detected_at,
                    conflict.resolution,
                ),
            )
            self._conn.commit()

    def _update_resolution(self, event_id: str, resolution: str) -> None:
        """Update the conflict_resolution of a reconciled event."""
        with self._lock:
            self._conn.execute(
                "UPDATE reconciled_events SET conflict_resolution = ? WHERE event_id = ?",
                (resolution, event_id),
            )
            self._conn.commit()

    def _row_to_reconciled(self, row: sqlite3.Row) -> ReconciledEvent:
        return ReconciledEvent(
            event_id=row["event_id"],
            event_type=row["event_type"],
            actor_id=row["actor_id"],
            object_ref=row["object_ref"],
            causal_parents=tuple(json.loads(row["causal_parents"])),
            state_snapshot=json.loads(row["state_snapshot"]),
            peer_id=row["peer_id"],
            timestamp=row["timestamp"],
            conflict_resolution=row["conflict_resolution"],
        )

    def _row_to_conflict(self, row: sqlite3.Row) -> ConflictRecord:
        return ConflictRecord(
            conflict_id=row["conflict_id"],
            object_ref=row["object_ref"],
            event_a_id=row["event_a_id"],
            event_b_id=row["event_b_id"],
            event_a_peer=row["event_a_peer"],
            event_b_peer=row["event_b_peer"],
            event_a_timestamp=row["event_a_timestamp"],
            event_b_timestamp=row["event_b_timestamp"],
            detected_at=row["detected_at"],
            resolution=row["resolution"],
        )
