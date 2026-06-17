"""
Reputation Ledger: track agent reputation scores with SQLite-backed storage.

Records events with score deltas and provides querying/summarization.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class ReputationRecord:
    record_id: str
    agent_id: str
    event_type: str
    score_delta: float
    evidence: str
    subject_ref: str
    created_at: str


class ReputationLedger:
    """SQLite-backed ledger for agent reputation scores."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS reputation_records (
                record_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                score_delta REAL NOT NULL DEFAULT 0.0,
                evidence TEXT NOT NULL DEFAULT '',
                subject_ref TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_reputation_records_agent_id
            ON reputation_records(agent_id)
        """)
        self._conn.commit()

    def record(
        self,
        agent_id: str,
        event_type: str,
        score_delta: float,
        evidence: str | None = None,
        subject_ref: str = "",
    ) -> ReputationRecord:
        now = _now_iso()
        record_id = _generate_id()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO reputation_records
               (record_id, agent_id, event_type, score_delta, evidence, subject_ref, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (record_id, agent_id, event_type, score_delta, evidence or "", subject_ref, now),
        )
        self._conn.commit()
        return ReputationRecord(
            record_id=record_id,
            agent_id=agent_id,
            event_type=event_type,
            score_delta=score_delta,
            evidence=evidence or "",
            subject_ref=subject_ref,
            created_at=now,
        )

    def score(self, agent_id: str) -> float:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT COALESCE(SUM(score_delta), 0.0) FROM reputation_records WHERE agent_id = ?",
            (agent_id,),
        )
        row = cur.fetchone()
        return float(row[0])

    def history(self, agent_id: str) -> list[ReputationRecord]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM reputation_records WHERE agent_id = ? ORDER BY created_at",
            (agent_id,),
        )
        result: list[ReputationRecord] = []
        for row in cur.fetchall():
            result.append(
                ReputationRecord(
                    record_id=row["record_id"],
                    agent_id=row["agent_id"],
                    event_type=row["event_type"],
                    score_delta=row["score_delta"],
                    evidence=row["evidence"],
                    subject_ref=row["subject_ref"],
                    created_at=row["created_at"],
                )
            )
        return result

    def summarize(self, agent_id: str) -> dict[str, Any]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT COALESCE(SUM(score_delta), 0.0) FROM reputation_records WHERE agent_id = ?",
            (agent_id,),
        )
        score = float(cur.fetchone()[0])
        cur.execute(
            "SELECT COUNT(*) FROM reputation_records WHERE agent_id = ? AND score_delta > 0",
            (agent_id,),
        )
        successes = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM reputation_records WHERE agent_id = ? AND score_delta < 0",
            (agent_id,),
        )
        failures = cur.fetchone()[0]
        cur.execute(
            "SELECT COUNT(*) FROM reputation_records WHERE agent_id = ?",
            (agent_id,),
        )
        total_events = cur.fetchone()[0]
        return {
            "score": score,
            "successes": successes,
            "failures": failures,
            "total_events": total_events,
        }

    def close(self) -> None:
        self._conn.close()
