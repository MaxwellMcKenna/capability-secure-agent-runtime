"""
Capsule sync journal for multi-machine transfer.

Provides SQLite-backed metadata tracking for capsule export/import
operations, including conflict detection based on updated_at and hash.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass
class CapsuleSyncRecord:
    """Record of a single capsule export or import operation."""
    record_id: int
    capsule_id: str
    operation: str  # "export" or "import"
    hash: str
    updated_at: str
    timestamp: str
    acknowledged: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CapsuleConflict:
    """Describes a conflict when importing a capsule with differing metadata."""
    capsule_id: str
    local_updated_at: str
    incoming_updated_at: str
    local_hash: str
    incoming_hash: str
    detected_at: str


class CapsuleSyncJournal:
    """SQLite-backed journal for capsule sync metadata."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS capsule_sync_records (
                record_id INTEGER PRIMARY KEY AUTOINCREMENT,
                capsule_id TEXT NOT NULL,
                operation TEXT NOT NULL CHECK(operation IN ('export', 'import')),
                hash TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                acknowledged INTEGER NOT NULL DEFAULT 0,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_sync_records_capsule_id
            ON capsule_sync_records(capsule_id)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS capsule_conflicts (
                conflict_id INTEGER PRIMARY KEY AUTOINCREMENT,
                capsule_id TEXT NOT NULL,
                local_updated_at TEXT NOT NULL,
                incoming_updated_at TEXT NOT NULL,
                local_hash TEXT NOT NULL,
                incoming_hash TEXT NOT NULL,
                detected_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_conflicts_capsule_id
            ON capsule_conflicts(capsule_id)
        """)
        self._conn.commit()

    @staticmethod
    def hash_capsule(capsule_data: dict[str, Any]) -> str:
        """Compute SHA-256 hash of canonical JSON representation."""
        canonical = json.dumps(capsule_data, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def record_export(self, capsule_id: str, capsule_data: dict[str, Any],
                      metadata: dict[str, Any] | None = None) -> CapsuleSyncRecord:
        """Record an export operation and return the record."""
        h = self.hash_capsule(capsule_data)
        updated_at = capsule_data.get("updated_at", _now_iso())
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO capsule_sync_records
               (capsule_id, operation, hash, updated_at, timestamp, acknowledged, metadata)
               VALUES (?, 'export', ?, ?, ?, 0, ?)""",
            (capsule_id, h, updated_at, now, meta_json),
        )
        self._conn.commit()
        record_id = cur.lastrowid
        return CapsuleSyncRecord(
            record_id=record_id,
            capsule_id=capsule_id,
            operation="export",
            hash=h,
            updated_at=updated_at,
            timestamp=now,
            acknowledged=False,
            metadata=metadata or {},
        )

    def record_import(self, capsule_id: str, capsule_data: dict[str, Any],
                      metadata: dict[str, Any] | None = None) -> CapsuleSyncRecord:
        """Record an import operation, detecting conflicts.

        If a previous export/import record exists for the same capsule_id
        with a different updated_at or hash, a CapsuleConflict is recorded.
        Returns the import record.
        """
        h = self.hash_capsule(capsule_data)
        updated_at = capsule_data.get("updated_at", _now_iso())
        now = _now_iso()

        # Check for conflicts against any prior record for this capsule
        cur = self._conn.cursor()
        cur.execute(
            """SELECT hash, updated_at FROM capsule_sync_records
               WHERE capsule_id = ? ORDER BY record_id DESC LIMIT 1""",
            (capsule_id,),
        )
        row = cur.fetchone()
        if row is not None:
            local_hash = row["hash"]
            local_updated_at = row["updated_at"]
            if local_hash != h or local_updated_at != updated_at:
                # Record conflict
                cur.execute(
                    """INSERT INTO capsule_conflicts
                       (capsule_id, local_updated_at, incoming_updated_at,
                        local_hash, incoming_hash, detected_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (capsule_id, local_updated_at, updated_at,
                     local_hash, h, now),
                )
                self._conn.commit()

        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur.execute(
            """INSERT INTO capsule_sync_records
               (capsule_id, operation, hash, updated_at, timestamp, acknowledged, metadata)
               VALUES (?, 'import', ?, ?, ?, 0, ?)""",
            (capsule_id, h, updated_at, now, meta_json),
        )
        self._conn.commit()
        record_id = cur.lastrowid
        return CapsuleSyncRecord(
            record_id=record_id,
            capsule_id=capsule_id,
            operation="import",
            hash=h,
            updated_at=updated_at,
            timestamp=now,
            acknowledged=False,
            metadata=metadata or {},
        )

    def acknowledge(self, record_id: int) -> bool:
        """Mark a sync record as acknowledged. Returns True if updated."""
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE capsule_sync_records SET acknowledged = 1 WHERE record_id = ?",
            (record_id,),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def conflicts(self, capsule_id: str | None = None) -> list[CapsuleConflict]:
        """Return all conflicts, optionally filtered by capsule_id."""
        query = "SELECT * FROM capsule_conflicts"
        params: list[Any] = []
        if capsule_id is not None:
            query += " WHERE capsule_id = ?"
            params.append(capsule_id)
        query += " ORDER BY detected_at"
        cur = self._conn.cursor()
        cur.execute(query, params)
        results: list[CapsuleConflict] = []
        for row in cur.fetchall():
            results.append(CapsuleConflict(
                capsule_id=row["capsule_id"],
                local_updated_at=row["local_updated_at"],
                incoming_updated_at=row["incoming_updated_at"],
                local_hash=row["local_hash"],
                incoming_hash=row["incoming_hash"],
                detected_at=row["detected_at"],
            ))
        return results

    def list_by_capsule(self, capsule_id: str) -> list[CapsuleSyncRecord]:
        """List all sync records for a given capsule_id, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute(
            """SELECT * FROM capsule_sync_records
               WHERE capsule_id = ? ORDER BY timestamp""",
            (capsule_id,),
        )
        results: list[CapsuleSyncRecord] = []
        for row in cur.fetchall():
            results.append(CapsuleSyncRecord(
                record_id=row["record_id"],
                capsule_id=row["capsule_id"],
                operation=row["operation"],
                hash=row["hash"],
                updated_at=row["updated_at"],
                timestamp=row["timestamp"],
                acknowledged=bool(row["acknowledged"]),
                metadata=json.loads(row["metadata"]),
            ))
        return results

    def close(self) -> None:
        self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
