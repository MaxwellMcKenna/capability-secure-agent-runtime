"""
IntentCell: persistent goal actor.

Replaces the "app/process" mental model at the userland layer.
An IntentCell represents a long-lived goal that an agent is working toward.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


VALID_STATUSES = frozenset({"active", "paused", "completed", "failed", "revoked"})


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class IntentEvent:
    kind: str
    ts: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class IntentCell:
    intent_id: str
    owner: str
    goal: str
    status: str
    budget: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


class IntentCellStore:
    """SQLite-backed store for IntentCell objects."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS intent_cells (
                intent_id TEXT PRIMARY KEY,
                owner TEXT NOT NULL,
                goal TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'active',
                budget REAL,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS intent_events (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                intent_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                ts TEXT NOT NULL,
                data TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (intent_id) REFERENCES intent_cells(intent_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_intent_events_intent_id
            ON intent_events(intent_id)
        """)
        self._conn.commit()

    def _row_to_cell(self, row: sqlite3.Row) -> IntentCell:
        return IntentCell(
            intent_id=row["intent_id"],
            owner=row["owner"],
            goal=row["goal"],
            status=row["status"],
            budget=row["budget"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def create(
        self,
        owner: str,
        goal: str,
        budget: float | None = None,
        metadata: dict | None = None,
        intent_id: str | None = None,
    ) -> IntentCell:
        if intent_id is None:
            intent_id = _generate_id()
        else:
            cur = self._conn.cursor()
            cur.execute("SELECT 1 FROM intent_cells WHERE intent_id = ?", (intent_id,))
            if cur.fetchone() is not None:
                raise ValueError(f"IntentCell with id '{intent_id}' already exists")

        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO intent_cells (intent_id, owner, goal, status, budget, metadata, created_at, updated_at)
               VALUES (?, ?, ?, 'active', ?, ?, ?, ?)""",
            (intent_id, owner, goal, budget, meta_json, now, now),
        )
        self._conn.commit()

        cell = IntentCell(
            intent_id=intent_id,
            owner=owner,
            goal=goal,
            status="active",
            budget=budget,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )
        self.append_event(intent_id, "intent.created", {"goal": goal, "owner": owner})
        return cell

    def get(self, intent_id: str) -> IntentCell | None:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM intent_cells WHERE intent_id = ?", (intent_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_cell(row)

    def require(self, intent_id: str) -> IntentCell:
        cell = self.get(intent_id)
        if cell is None:
            raise KeyError(f"IntentCell with id '{intent_id}' not found")
        return cell

    def list(self, status: str | None = None) -> list[IntentCell]:
        cur = self._conn.cursor()
        if status is not None:
            cur.execute(
                "SELECT * FROM intent_cells WHERE status = ? ORDER BY created_at",
                (status,),
            )
        else:
            cur.execute("SELECT * FROM intent_cells ORDER BY created_at")
        return [self._row_to_cell(row) for row in cur.fetchall()]

    def list_active(self) -> list[IntentCell]:
        return self.list(status="active")

    def transition(
        self, intent_id: str, status: str, reason: str | None = None
    ) -> IntentCell:
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid status '{status}'. Valid statuses: {sorted(VALID_STATUSES)}"
            )

        cell = self.require(intent_id)
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE intent_cells SET status = ?, updated_at = ? WHERE intent_id = ?",
            (status, now, intent_id),
        )
        self._conn.commit()

        event_data: dict[str, Any] = {
            "from": cell.status,
            "to": status,
        }
        if reason is not None:
            event_data["reason"] = reason
        self.append_event(intent_id, "intent.transitioned", event_data)

        cell.status = status
        cell.updated_at = now
        return cell

    def append_event(
        self, intent_id: str, kind: str, data: dict | None = None
    ) -> IntentEvent:
        now = _now_iso()
        data_json = json.dumps(data or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO intent_events (intent_id, kind, ts, data) VALUES (?, ?, ?, ?)",
            (intent_id, kind, now, data_json),
        )
        self._conn.commit()
        return IntentEvent(kind=kind, ts=now, data=data or {})

    def events(self, intent_id: str) -> list[IntentEvent]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT kind, ts, data FROM intent_events WHERE intent_id = ? ORDER BY row_id",
            (intent_id,),
        )
        result: list[IntentEvent] = []
        for row in cur.fetchall():
            result.append(
                IntentEvent(
                    kind=row["kind"],
                    ts=row["ts"],
                    data=json.loads(row["data"]),
                )
            )
        return result

    def close(self) -> None:
        self._conn.close()
