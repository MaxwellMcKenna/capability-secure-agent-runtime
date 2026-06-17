"""
Attention scheduler for human and model work queues.

Provides a SQLite-backed priority queue where items are scored by a formula
that prioritizes high risk, urgency, uncertainty, near deadlines, and irreversibility.
"""

import sqlite3
import json
import time
import math
from dataclasses import dataclass, field, asdict
from typing import Any, Optional


@dataclass
class AttentionItem:
    """A single item in the attention queue."""
    id: Optional[int] = None
    kind: str = ""
    title: str = ""
    urgency: float = 0.0
    risk: float = 0.0
    uncertainty: float = 0.0
    deadline: Optional[float] = None
    reversible: bool = True
    metadata: dict = field(default_factory=dict)
    score: float = 0.0
    created_at: float = 0.0
    deferred_until: Optional[float] = None
    completed_at: Optional[float] = None


@dataclass
class AttentionDecision:
    """Decision record for an attention item."""
    item_id: int
    action: str  # 'complete', 'defer', 'skip'
    timestamp: float
    note: str = ""


class AttentionScheduler:
    """SQLite-backed attention scheduler with priority scoring."""

    def __init__(self, db_path: str = ":memory:"):
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self._db.execute("""
            CREATE TABLE IF NOT EXISTS attention_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                title TEXT NOT NULL,
                urgency REAL NOT NULL DEFAULT 0.0,
                risk REAL NOT NULL DEFAULT 0.0,
                uncertainty REAL NOT NULL DEFAULT 0.0,
                deadline REAL,
                reversible INTEGER NOT NULL DEFAULT 1,
                metadata TEXT NOT NULL DEFAULT '{}',
                score REAL NOT NULL DEFAULT 0.0,
                created_at REAL NOT NULL,
                deferred_until REAL,
                completed_at REAL
            )
        """)
        self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_attention_score
            ON attention_items(score DESC)
        """)
        self._db.commit()

    def enqueue(
        self,
        kind: str,
        title: str,
        urgency: float = 0.0,
        risk: float = 0.0,
        uncertainty: float = 0.0,
        deadline: Optional[float] = None,
        reversible: bool = True,
        metadata: Optional[dict] = None,
    ) -> int:
        """Add a new item to the attention queue.

        Returns the new item's ID.
        """
        now = time.time()
        score = self._compute_score(
            urgency=urgency,
            risk=risk,
            uncertainty=uncertainty,
            deadline=deadline,
            reversible=reversible,
        )
        meta_json = json.dumps(metadata or {})
        cursor = self._db.execute(
            """
            INSERT INTO attention_items
                (kind, title, urgency, risk, uncertainty, deadline,
                 reversible, metadata, score, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (kind, title, urgency, risk, uncertainty, deadline,
             1 if reversible else 0, meta_json, score, now),
        )
        self._db.commit()
        return cursor.lastrowid

    def next(self, limit: int = 10) -> list[AttentionItem]:
        """Retrieve the next highest-scoring items that are ready.

        Items with a deferred_until in the future are excluded.
        Items that are completed are excluded.
        """
        now = time.time()
        rows = self._db.execute(
            """
            SELECT * FROM attention_items
            WHERE completed_at IS NULL
              AND (deferred_until IS NULL OR deferred_until <= ?)
            ORDER BY score DESC
            LIMIT ?
            """,
            (now, limit),
        ).fetchall()
        return [self._row_to_item(r) for r in rows]

    def complete(self, item_id: int) -> bool:
        """Mark an item as completed. Returns True if the item existed."""
        now = time.time()
        cursor = self._db.execute(
            "UPDATE attention_items SET completed_at = ? WHERE id = ?",
            (now, item_id),
        )
        self._db.commit()
        return cursor.rowcount > 0

    def defer(self, item_id: int, until: float) -> bool:
        """Defer an item until a future timestamp. Returns True if the item existed."""
        cursor = self._db.execute(
            "UPDATE attention_items SET deferred_until = ? WHERE id = ?",
            (until, item_id),
        )
        self._db.commit()
        return cursor.rowcount > 0

    def get_item(self, item_id: int) -> Optional[AttentionItem]:
        """Retrieve a single item by ID."""
        row = self._db.execute(
            "SELECT * FROM attention_items WHERE id = ?", (item_id,)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_item(row)

    def _compute_score(
        self,
        urgency: float,
        risk: float,
        uncertainty: float,
        deadline: Optional[float],
        reversible: bool,
    ) -> float:
        """Compute a priority score.

        Formula: score = (urgency * 1.0) + (risk * 2.0) + (uncertainty * 1.5)
                         + (deadline_boost) + (irreversibility_penalty)

        - deadline_boost: if deadline is set, add max(0, 10 - (deadline - now) / 3600)
          (i.e., higher boost the closer the deadline, up to 10 points)
        - irreversibility_penalty: if not reversible, add 5.0
        """
        now = time.time()
        score = (urgency * 1.0) + (risk * 2.0) + (uncertainty * 1.5)

        if deadline is not None:
            hours_until = (deadline - now) / 3600.0
            if hours_until > 0:
                deadline_boost = max(0.0, 10.0 - hours_until)
            else:
                deadline_boost = 10.0  # already past deadline
            score += deadline_boost

        if not reversible:
            score += 5.0

        return score

    def _row_to_item(self, row: sqlite3.Row) -> AttentionItem:
        return AttentionItem(
            id=row["id"],
            kind=row["kind"],
            title=row["title"],
            urgency=row["urgency"],
            risk=row["risk"],
            uncertainty=row["uncertainty"],
            deadline=row["deadline"],
            reversible=bool(row["reversible"]),
            metadata=json.loads(row["metadata"]),
            score=row["score"],
            created_at=row["created_at"],
            deferred_until=row["deferred_until"],
            completed_at=row["completed_at"],
        )

    def close(self) -> None:
        """Close the database connection."""
        self._db.close()
