"""
CausalLedger: AI-native causal event log.

Replaces ordinary logs. Records who acted, under what authority,
against what object, with what evidence, and what changed.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from .event_envelope import normalize_event


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class CausalEvent:
    """A single causal event in the ledger."""
    event_id: str
    event_type: str
    actor_id: str
    intent_id: str
    object_ref: str
    authority_ref: str
    evidence: dict[str, Any] = field(default_factory=dict)
    before_state: dict[str, Any] = field(default_factory=dict)
    after_state: dict[str, Any] = field(default_factory=dict)
    verifier: str = ""
    passed: bool | None = None
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class CausalLedger:
    """SQLite-backed causal event ledger."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS causal_events (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE NOT NULL,
                event_type TEXT NOT NULL,
                actor_id TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                object_ref TEXT NOT NULL,
                authority_ref TEXT NOT NULL,
                evidence TEXT NOT NULL DEFAULT '{}',
                before_state TEXT NOT NULL DEFAULT '{}',
                after_state TEXT NOT NULL DEFAULT '{}',
                verifier TEXT NOT NULL DEFAULT '',
                passed INTEGER,
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_causal_events_event_type
            ON causal_events(event_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_causal_events_actor_id
            ON causal_events(actor_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_causal_events_intent_id
            ON causal_events(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_causal_events_object_ref
            ON causal_events(object_ref)
        """)
        self._conn.commit()

    def _row_to_event(self, row: sqlite3.Row) -> CausalEvent:
        passed_val: bool | None = None
        if row["passed"] is not None:
            passed_val = bool(row["passed"])
        return CausalEvent(
            event_id=row["event_id"],
            event_type=row["event_type"],
            actor_id=row["actor_id"],
            intent_id=row["intent_id"],
            object_ref=row["object_ref"],
            authority_ref=row["authority_ref"],
            evidence=json.loads(row["evidence"]),
            before_state=json.loads(row["before_state"]),
            after_state=json.loads(row["after_state"]),
            verifier=row["verifier"],
            passed=passed_val,
            created_at=row["created_at"],
            metadata=json.loads(row["metadata"]),
        )

    def append(
        self,
        event_type: str,
        actor_id: str,
        intent_id: str,
        object_ref: str,
        authority_ref: str,
        evidence: dict[str, Any] | None = None,
        before_state: dict[str, Any] | None = None,
        after_state: dict[str, Any] | None = None,
        verifier: str = "",
        passed: bool | None = None,
        metadata: dict[str, Any] | None = None,
        event_id: str | None = None,
        correlation_id: str | None = None,
    ) -> CausalEvent:
        """Append a new causal event to the ledger.

        If correlation_id is not provided, one is generated automatically
        and stored in metadata under "correlation_id".
        """
        # Use normalize_event to build the envelope with correlation tracking
        envelope = normalize_event(
            event_type=event_type,
            actor_id=actor_id,
            intent_id=intent_id,
            object_ref=object_ref,
            authority_ref=authority_ref,
            evidence=evidence,
            before_state=before_state,
            after_state=after_state,
            verifier=verifier,
            passed=passed,
            metadata=metadata,
            event_id=event_id,
            correlation_id=correlation_id,
        )

        now = envelope.created_at
        evidence_json = json.dumps(envelope.evidence, sort_keys=True)
        before_json = json.dumps(envelope.before_state, sort_keys=True)
        after_json = json.dumps(envelope.after_state, sort_keys=True)
        meta_json = json.dumps(envelope.metadata, sort_keys=True)
        passed_int: int | None = None
        if envelope.passed is not None:
            passed_int = 1 if envelope.passed else 0

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO causal_events
               (event_id, event_type, actor_id, intent_id, object_ref, authority_ref,
                evidence, before_state, after_state, verifier, passed, created_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                envelope.event_id,
                envelope.event_type,
                envelope.actor_id,
                envelope.intent_id,
                envelope.object_ref,
                envelope.authority_ref,
                evidence_json,
                before_json,
                after_json,
                envelope.verifier,
                passed_int,
                now,
                meta_json,
            ),
        )
        self._conn.commit()

        return CausalEvent(
            event_id=envelope.event_id,
            event_type=envelope.event_type,
            actor_id=envelope.actor_id,
            intent_id=envelope.intent_id,
            object_ref=envelope.object_ref,
            authority_ref=envelope.authority_ref,
            evidence=envelope.evidence,
            before_state=envelope.before_state,
            after_state=envelope.after_state,
            verifier=envelope.verifier,
            passed=envelope.passed,
            created_at=now,
            metadata=envelope.metadata,
        )

    def get(self, event_id: str) -> CausalEvent | None:
        """Retrieve a causal event by its event_id."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM causal_events WHERE event_id = ?", (event_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_event(row)

    def require(self, event_id: str) -> CausalEvent:
        """Retrieve a causal event or raise KeyError."""
        event = self.get(event_id)
        if event is None:
            raise KeyError(f"CausalEvent with id '{event_id}' not found")
        return event

    def list(
        self,
        event_type: str | None = None,
        actor_id: str | None = None,
        intent_id: str | None = None,
        object_ref: str | None = None,
    ) -> list[CausalEvent]:
        """List causal events with optional filters."""
        query = "SELECT * FROM causal_events WHERE 1=1"
        params: list[Any] = []
        if event_type is not None:
            query += " AND event_type = ?"
            params.append(event_type)
        if actor_id is not None:
            query += " AND actor_id = ?"
            params.append(actor_id)
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if object_ref is not None:
            query += " AND object_ref = ?"
            params.append(object_ref)
        query += " ORDER BY row_id"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def events_for_intent(self, intent_id: str) -> list[CausalEvent]:
        """Return all events for a given intent_id, ordered by insertion."""
        return self.list(intent_id=intent_id)

    def events_for_object(self, object_ref: str) -> list[CausalEvent]:
        """Return all events for a given object_ref, ordered by insertion."""
        return self.list(object_ref=object_ref)

    def replay(self) -> list[CausalEvent]:
        """Return all events ordered by insertion (row_id)."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM causal_events ORDER BY row_id")
        return [self._row_to_event(row) for row in cur.fetchall()]

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
