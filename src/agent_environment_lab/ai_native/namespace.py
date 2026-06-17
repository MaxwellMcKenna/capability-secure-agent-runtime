"""
NamespaceCatalog: AI-native namespace for logical paths.

Provides stable logical paths for AI-native userland objects:
/intent, /state, /cap, /agents, /affordances, /instruments,
/contracts, /branches, /verifiers, /events, /oldworld
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


CANONICAL_ROOTS = frozenset({
    "/intent",
    "/state",
    "/cap",
    "/agents",
    "/affordances",
    "/instruments",
    "/contracts",
    "/branches",
    "/verifiers",
    "/events",
    "/oldworld",
})


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _validate_path(path: str) -> None:
    """Validate that path starts with one of the canonical roots."""
    if not path.startswith("/"):
        raise ValueError(f"Path must start with '/': {path}")
    # Check if path starts with any canonical root
    for root in CANONICAL_ROOTS:
        if path == root or path.startswith(root + "/"):
            return
    raise ValueError(
        f"Path '{path}' must start with one of the canonical roots: "
        f"{sorted(CANONICAL_ROOTS)}"
    )


@dataclass
class NamespaceEntry:
    """A single entry in the namespace catalog."""
    path: str
    object_type: str
    object_id: str
    title: str = ""
    target: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class NamespaceCatalog:
    """SQLite-backed namespace catalog for AI-native objects."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS namespace_entries (
                path TEXT PRIMARY KEY,
                object_type TEXT NOT NULL,
                object_id TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '',
                target TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_namespace_entries_object_type
            ON namespace_entries(object_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_namespace_entries_object_id
            ON namespace_entries(object_id)
        """)
        self._conn.commit()

    def _row_to_entry(self, row: sqlite3.Row) -> NamespaceEntry:
        return NamespaceEntry(
            path=row["path"],
            object_type=row["object_type"],
            object_id=row["object_id"],
            title=row["title"],
            target=row["target"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    @staticmethod
    def canonical_roots() -> list[str]:
        """Return the list of canonical root paths."""
        return sorted(CANONICAL_ROOTS)

    def register(
        self,
        path: str,
        object_type: str,
        object_id: str,
        title: str = "",
        target: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> NamespaceEntry:
        """Register a path in the namespace. Upserts if path already exists."""
        _validate_path(path)
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)

        cur = self._conn.cursor()
        # Check if path exists
        cur.execute("SELECT * FROM namespace_entries WHERE path = ?", (path,))
        existing = cur.fetchone()

        if existing is not None:
            # Upsert: update existing entry
            cur.execute(
                """UPDATE namespace_entries
                   SET object_type = ?, object_id = ?, title = ?, target = ?,
                       updated_at = ?, metadata = ?
                   WHERE path = ?""",
                (object_type, object_id, title, target, now, meta_json, path),
            )
            self._conn.commit()
            entry = self.require(path)
        else:
            # Insert new entry
            cur.execute(
                """INSERT INTO namespace_entries
                   (path, object_type, object_id, title, target, created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (path, object_type, object_id, title, target, now, now, meta_json),
            )
            self._conn.commit()
            entry = NamespaceEntry(
                path=path,
                object_type=object_type,
                object_id=object_id,
                title=title,
                target=target,
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

        return entry

    def get(self, path: str) -> NamespaceEntry | None:
        """Retrieve a namespace entry by path."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM namespace_entries WHERE path = ?", (path,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def require(self, path: str) -> NamespaceEntry:
        """Retrieve a namespace entry or raise KeyError."""
        entry = self.get(path)
        if entry is None:
            raise KeyError(f"Namespace entry for path '{path}' not found")
        return entry

    def list(
        self,
        prefix: str | None = None,
        object_type: str | None = None,
    ) -> list[NamespaceEntry]:
        """List namespace entries, optionally filtered by prefix and/or object_type."""
        query = "SELECT * FROM namespace_entries WHERE 1=1"
        params: list[Any] = []
        if prefix is not None:
            query += " AND path LIKE ?"
            params.append(prefix + "%")
        if object_type is not None:
            query += " AND object_type = ?"
            params.append(object_type)
        query += " ORDER BY path"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_entry(row) for row in cur.fetchall()]

    def unregister(self, path: str) -> None:
        """Remove a namespace entry by path."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM namespace_entries WHERE path = ?", (path,))
        self._conn.commit()

    @staticmethod
    def path_for(root: str, object_id: str) -> str:
        """Construct a path from a canonical root and an object_id."""
        if root not in CANONICAL_ROOTS:
            raise ValueError(
                f"Root '{root}' is not a canonical root. "
                f"Valid roots: {sorted(CANONICAL_ROOTS)}"
            )
        return f"{root}/{object_id}"

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
