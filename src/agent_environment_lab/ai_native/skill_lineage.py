"""
Skill lineage: track ancestry, variants, benchmarks, and deployment status of instruments.

Provides dataclasses and a SQLite-backed store for recording instrument
lineage, variant relationships, benchmark results, and deployment state
transitions.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SkillLineageError(Exception):
    """Base exception for skill lineage errors."""
    pass


class DuplicateInstrumentError(SkillLineageError):
    """Raised when an instrument is registered with a duplicate id."""
    pass


class InstrumentNotFoundError(SkillLineageError):
    """Raised when an instrument is not found."""
    pass


class InvalidTransitionError(SkillLineageError):
    """Raised when a deployment status transition is invalid."""
    pass


# ---------------------------------------------------------------------------
# Enums / constants
# ---------------------------------------------------------------------------

VALID_DEPLOYMENT_STATUSES = frozenset({
    "draft",
    "testing",
    "staging",
    "production",
    "deprecated",
    "retired",
})

# Allowed transitions: (from_status, to_status)
ALLOWED_TRANSITIONS: frozenset[tuple[str, str]] = frozenset({
    ("draft", "testing"),
    ("testing", "staging"),
    ("staging", "production"),
    ("production", "deprecated"),
    ("deprecated", "retired"),
    ("testing", "draft"),
    ("staging", "testing"),
    ("production", "staging"),
    ("deprecated", "production"),
})


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class InstrumentAncestry:
    """Ancestry record linking an instrument to its parent."""
    instrument_id: str
    parent_id: Optional[str]
    generation: int
    created_at: str = ""


@dataclass
class InstrumentVariantRecord:
    """A variant of an instrument with metadata."""
    variant_id: str
    instrument_id: str
    variant_name: str
    variant_metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""


@dataclass
class BenchmarkResult:
    """Result of a benchmark run against an instrument."""
    benchmark_id: str
    instrument_id: str
    benchmark_name: str
    score: float
    metrics: dict[str, Any] = field(default_factory=dict)
    passed: bool = True
    created_at: str = ""


@dataclass
class DeploymentRecord:
    """Record of a deployment status transition."""
    deployment_id: str
    instrument_id: str
    from_status: str
    to_status: str
    reason: str = ""
    created_at: str = ""


# ---------------------------------------------------------------------------
# SkillLineageStore
# ---------------------------------------------------------------------------


class SkillLineageStore:
    """
    SQLite-backed store for instrument lineage, variants, benchmarks, and deployment status.

    Tracks ancestry, variants, benchmark results, and deployment state transitions
    for instruments. Provides query methods for lineage traversal and status history.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS instrument_ancestry (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                instrument_id TEXT UNIQUE NOT NULL,
                parent_id TEXT,
                generation INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_ancestry_parent
            ON instrument_ancestry(parent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_ancestry_generation
            ON instrument_ancestry(generation)
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS instrument_variants (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                variant_id TEXT UNIQUE NOT NULL,
                instrument_id TEXT NOT NULL,
                variant_name TEXT NOT NULL,
                variant_metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_variants_instrument
            ON instrument_variants(instrument_id)
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS benchmark_results (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                benchmark_id TEXT UNIQUE NOT NULL,
                instrument_id TEXT NOT NULL,
                benchmark_name TEXT NOT NULL,
                score REAL NOT NULL DEFAULT 0.0,
                metrics TEXT NOT NULL DEFAULT '{}',
                passed INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_benchmarks_instrument
            ON benchmark_results(instrument_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_benchmarks_name
            ON benchmark_results(benchmark_name)
        """)

        cur.execute("""
            CREATE TABLE IF NOT EXISTS deployment_records (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                deployment_id TEXT UNIQUE NOT NULL,
                instrument_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_deployments_instrument
            ON deployment_records(instrument_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_deployments_to_status
            ON deployment_records(to_status)
        """)

        self._conn.commit()

    # -----------------------------------------------------------------------
    # Ancestry
    # -----------------------------------------------------------------------

    def register_ancestry(
        self,
        instrument_id: str,
        parent_id: Optional[str] = None,
    ) -> InstrumentAncestry:
        """Register an instrument's ancestry.

        If parent_id is provided, the generation is parent's generation + 1.
        If parent_id is None, generation is 0.

        Raises DuplicateInstrumentError if instrument_id already registered.
        """
        cur = self._conn.cursor()
        cur.execute(
            "SELECT instrument_id FROM instrument_ancestry WHERE instrument_id = ?",
            (instrument_id,),
        )
        if cur.fetchone() is not None:
            raise DuplicateInstrumentError(
                f"Instrument '{instrument_id}' already has an ancestry record"
            )

        generation = 0
        if parent_id is not None:
            parent = self.get_ancestry(parent_id)
            if parent is None:
                raise InstrumentNotFoundError(f"Parent instrument '{parent_id}' not found")
            generation = parent.generation + 1

        now = _now_iso()
        cur.execute(
            """INSERT INTO instrument_ancestry
               (instrument_id, parent_id, generation, created_at)
               VALUES (?, ?, ?, ?)""",
            (instrument_id, parent_id, generation, now),
        )
        self._conn.commit()

        return InstrumentAncestry(
            instrument_id=instrument_id,
            parent_id=parent_id,
            generation=generation,
            created_at=now,
        )

    def get_ancestry(self, instrument_id: str) -> Optional[InstrumentAncestry]:
        """Retrieve ancestry record for an instrument."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM instrument_ancestry WHERE instrument_id = ?",
            (instrument_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return InstrumentAncestry(
            instrument_id=row["instrument_id"],
            parent_id=row["parent_id"],
            generation=row["generation"],
            created_at=row["created_at"],
        )

    def require_ancestry(self, instrument_id: str) -> InstrumentAncestry:
        """Retrieve ancestry record or raise InstrumentNotFoundError."""
        record = self.get_ancestry(instrument_id)
        if record is None:
            raise InstrumentNotFoundError(f"Instrument '{instrument_id}' not found")
        return record

    def get_lineage(self, instrument_id: str) -> list[InstrumentAncestry]:
        """Return the full lineage from root to the given instrument.

        Returns a list of ancestry records ordered from root (generation 0)
        to the given instrument.
        """
        lineage: list[InstrumentAncestry] = []
        current_id: Optional[str] = instrument_id
        while current_id is not None:
            record = self.get_ancestry(current_id)
            if record is None:
                break
            lineage.append(record)
            current_id = record.parent_id
        lineage.reverse()
        return lineage

    def get_children(self, instrument_id: str) -> list[InstrumentAncestry]:
        """Return all direct children of an instrument."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM instrument_ancestry WHERE parent_id = ? ORDER BY created_at",
            (instrument_id,),
        )
        return [
            InstrumentAncestry(
                instrument_id=row["instrument_id"],
                parent_id=row["parent_id"],
                generation=row["generation"],
                created_at=row["created_at"],
            )
            for row in cur.fetchall()
        ]

    def get_descendants(self, instrument_id: str) -> list[InstrumentAncestry]:
        """Return all descendants of an instrument (recursive)."""
        descendants: list[InstrumentAncestry] = []
        stack = [instrument_id]
        while stack:
            current = stack.pop()
            children = self.get_children(current)
            for child in children:
                descendants.append(child)
                stack.append(child.instrument_id)
        return descendants

    # -----------------------------------------------------------------------
    # Variants
    # -----------------------------------------------------------------------

    def register_variant(
        self,
        instrument_id: str,
        variant_name: str,
        variant_metadata: Optional[dict[str, Any]] = None,
    ) -> InstrumentVariantRecord:
        """Register a variant for an instrument.

        Raises InstrumentNotFoundError if instrument_id has no ancestry record.
        """
        # Ensure instrument exists in ancestry
        self.require_ancestry(instrument_id)

        variant_id = _generate_id()
        now = _now_iso()
        meta_json = json.dumps(variant_metadata or {}, sort_keys=True)

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO instrument_variants
               (variant_id, instrument_id, variant_name, variant_metadata, created_at)
               VALUES (?, ?, ?, ?, ?)""",
            (variant_id, instrument_id, variant_name, meta_json, now),
        )
        self._conn.commit()

        return InstrumentVariantRecord(
            variant_id=variant_id,
            instrument_id=instrument_id,
            variant_name=variant_name,
            variant_metadata=variant_metadata or {},
            created_at=now,
        )

    def get_variants(self, instrument_id: str) -> list[InstrumentVariantRecord]:
        """Return all variants for an instrument."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM instrument_variants WHERE instrument_id = ? ORDER BY created_at",
            (instrument_id,),
        )
        return [
            InstrumentVariantRecord(
                variant_id=row["variant_id"],
                instrument_id=row["instrument_id"],
                variant_name=row["variant_name"],
                variant_metadata=json.loads(row["variant_metadata"]),
                created_at=row["created_at"],
            )
            for row in cur.fetchall()
        ]

    # -----------------------------------------------------------------------
    # Benchmarks
    # -----------------------------------------------------------------------

    def record_benchmark(
        self,
        instrument_id: str,
        benchmark_name: str,
        score: float,
        metrics: Optional[dict[str, Any]] = None,
        passed: bool = True,
    ) -> BenchmarkResult:
        """Record a benchmark result for an instrument.

        Raises InstrumentNotFoundError if instrument_id has no ancestry record.
        """
        self.require_ancestry(instrument_id)

        benchmark_id = _generate_id()
        now = _now_iso()
        metrics_json = json.dumps(metrics or {}, sort_keys=True)

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO benchmark_results
               (benchmark_id, instrument_id, benchmark_name, score, metrics, passed, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (benchmark_id, instrument_id, benchmark_name, score, metrics_json, int(passed), now),
        )
        self._conn.commit()

        return BenchmarkResult(
            benchmark_id=benchmark_id,
            instrument_id=instrument_id,
            benchmark_name=benchmark_name,
            score=score,
            metrics=metrics or {},
            passed=passed,
            created_at=now,
        )

    def get_benchmarks(
        self,
        instrument_id: str,
        benchmark_name: Optional[str] = None,
    ) -> list[BenchmarkResult]:
        """Return benchmark results for an instrument, optionally filtered by name."""
        query = "SELECT * FROM benchmark_results WHERE instrument_id = ?"
        params: list[Any] = [instrument_id]
        if benchmark_name is not None:
            query += " AND benchmark_name = ?"
            params.append(benchmark_name)
        query += " ORDER BY created_at"

        cur = self._conn.cursor()
        cur.execute(query, params)
        return [
            BenchmarkResult(
                benchmark_id=row["benchmark_id"],
                instrument_id=row["instrument_id"],
                benchmark_name=row["benchmark_name"],
                score=row["score"],
                metrics=json.loads(row["metrics"]),
                passed=bool(row["passed"]),
                created_at=row["created_at"],
            )
            for row in cur.fetchall()
        ]

    # -----------------------------------------------------------------------
    # Deployment status
    # -----------------------------------------------------------------------

    def get_current_status(self, instrument_id: str) -> Optional[str]:
        """Return the current deployment status of an instrument.

        Returns None if no deployment records exist.
        """
        cur = self._conn.cursor()
        cur.execute(
            """SELECT to_status FROM deployment_records
               WHERE instrument_id = ?
               ORDER BY row_id DESC LIMIT 1""",
            (instrument_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return row["to_status"]

    def transition_status(
        self,
        instrument_id: str,
        to_status: str,
        reason: str = "",
    ) -> DeploymentRecord:
        """Transition an instrument's deployment status.

        Validates the transition against ALLOWED_TRANSITIONS.
        If no prior status exists, the instrument must start as 'draft'.

        Raises InvalidTransitionError if the transition is not allowed.
        Raises InstrumentNotFoundError if instrument_id has no ancestry record.
        """
        self.require_ancestry(instrument_id)

        if to_status not in VALID_DEPLOYMENT_STATUSES:
            raise InvalidTransitionError(
                f"Invalid deployment status: {to_status!r}. "
                f"Must be one of {sorted(VALID_DEPLOYMENT_STATUSES)}"
            )

        current_status = self.get_current_status(instrument_id)

        if current_status is None:
            # First transition must be to 'draft'
            if to_status != "draft":
                raise InvalidTransitionError(
                    f"First deployment status must be 'draft', got {to_status!r}"
                )
            from_status = ""
        else:
            from_status = current_status
            if (from_status, to_status) not in ALLOWED_TRANSITIONS:
                raise InvalidTransitionError(
                    f"Transition from {from_status!r} to {to_status!r} is not allowed"
                )

        deployment_id = _generate_id()
        now = _now_iso()

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO deployment_records
               (deployment_id, instrument_id, from_status, to_status, reason, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (deployment_id, instrument_id, from_status, to_status, reason, now),
        )
        self._conn.commit()

        return DeploymentRecord(
            deployment_id=deployment_id,
            instrument_id=instrument_id,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            created_at=now,
        )

    def get_deployment_history(self, instrument_id: str) -> list[DeploymentRecord]:
        """Return the deployment history for an instrument, ordered by insertion."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM deployment_records WHERE instrument_id = ? ORDER BY row_id",
            (instrument_id,),
        )
        return [
            DeploymentRecord(
                deployment_id=row["deployment_id"],
                instrument_id=row["instrument_id"],
                from_status=row["from_status"],
                to_status=row["to_status"],
                reason=row["reason"],
                created_at=row["created_at"],
            )
            for row in cur.fetchall()
        ]

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


__all__ = [
    "SkillLineageError",
    "DuplicateInstrumentError",
    "InstrumentNotFoundError",
    "InvalidTransitionError",
    "VALID_DEPLOYMENT_STATUSES",
    "ALLOWED_TRANSITIONS",
    "InstrumentAncestry",
    "InstrumentVariantRecord",
    "BenchmarkResult",
    "DeploymentRecord",
    "SkillLineageStore",
]
