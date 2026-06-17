"""
Lightweight migration framework for AI-native SQLite stores.

Provides dataclasses for defining and tracking migrations, a runner
that manages a metadata table, and helpers for checksum verification.
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, List


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MigrationError(Exception):
    """Raised when a migration operation fails."""

    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Migration:
    """A single migration unit.

    Attributes:
        id: Unique identifier for the migration (e.g. '001_initial').
        description: Human-readable description of what the migration does.
        statements: SQL statements to execute, in order.
    """

    id: str
    description: str
    statements: tuple[str, ...]


@dataclass(frozen=True)
class AppliedMigration:
    """Record of a migration that has been applied.

    Attributes:
        id: The migration id.
        description: The migration description.
        checksum: SHA-256 hex digest of the migration's statements.
        applied_at: ISO-8601 timestamp when the migration was applied.
    """

    id: str
    description: str
    checksum: str
    applied_at: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def checksum_migration(migration: Migration) -> str:
    """Compute a SHA-256 checksum for a migration's statements.

    The checksum is computed over the concatenation of all statements
    joined by a newline, encoded as UTF-8.
    """
    raw = "\n".join(migration.statements).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# MigrationRunner
# ---------------------------------------------------------------------------


class MigrationRunner:
    """Manages and applies migrations to a SQLite database.

    Creates a metadata table ``ai_native_migrations`` to track applied
    migrations and their checksums.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._ensure_metadata_table()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_metadata_table(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_native_migrations (
                id TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                checksum TEXT NOT NULL,
                applied_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _row_to_applied(self, row: sqlite3.Row) -> AppliedMigration:
        return AppliedMigration(
            id=row["id"],
            description=row["description"],
            checksum=row["checksum"],
            applied_at=row["applied_at"],
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def applied(self) -> list[AppliedMigration]:
        """Return all applied migrations, ordered by id."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT id, description, checksum, applied_at "
            "FROM ai_native_migrations ORDER BY id"
        )
        return [self._row_to_applied(row) for row in cur.fetchall()]

    def pending(self, migrations: Iterable[Migration]) -> list[Migration]:
        """Return migrations that have not yet been applied.

        Migrations are considered pending if their id is not present in
        the metadata table.
        """
        applied_ids = {m.id for m in self.applied()}
        return [m for m in migrations if m.id not in applied_ids]

    def apply(self, migrations: Iterable[Migration]) -> list[AppliedMigration]:
        """Apply migrations that are not yet applied.

        Already-applied migrations are skipped (idempotent). If a
        migration id was applied with a different checksum, a
        MigrationError is raised.

        Each migration's statements are executed in a single transaction.
        """
        applied_records: list[AppliedMigration] = []
        applied_map = {m.id: m for m in self.applied()}

        for migration in migrations:
            existing = applied_map.get(migration.id)
            if existing is not None:
                # Idempotent: skip if checksum matches
                expected_checksum = checksum_migration(migration)
                if existing.checksum == expected_checksum:
                    applied_records.append(existing)
                    continue
                # Checksum mismatch: raise error
                raise MigrationError(
                    f"Migration '{migration.id}' was applied with a different "
                    f"checksum. Expected {expected_checksum!r}, "
                    f"found {existing.checksum!r}."
                )

            # Apply migration in a transaction
            cur = self._conn.cursor()
            try:
                cur.execute("BEGIN")
                for stmt in migration.statements:
                    cur.execute(stmt)
                now = _now_iso()
                chk = checksum_migration(migration)
                cur.execute(
                    "INSERT INTO ai_native_migrations (id, description, checksum, applied_at) "
                    "VALUES (?, ?, ?, ?)",
                    (migration.id, migration.description, chk, now),
                )
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise

            record = AppliedMigration(
                id=migration.id,
                description=migration.description,
                checksum=chk,
                applied_at=now,
            )
            applied_records.append(record)
            applied_map[migration.id] = record

        return applied_records

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
