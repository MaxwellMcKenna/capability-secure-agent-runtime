"""
Instrument rollback: roll back evolved instruments that regress quality, safety, or cost.

Provides RollbackReason, RollbackRecord, and InstrumentRollback for
evaluating instrument variants and rolling back those that regress
on quality, safety, or cost metrics.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from .instrument import InstrumentManifest, InstrumentRegistry
from .instrument_evolution import InstrumentVariant, EvolutionRun


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class InstrumentRollbackError(Exception):
    """Base exception for instrument rollback errors."""
    pass


class RollbackDeniedError(InstrumentRollbackError):
    """Raised when a rollback is denied by policy or authority."""
    pass


class RollbackNotFoundError(InstrumentRollbackError):
    """Raised when a rollback record is not found."""
    pass


# ---------------------------------------------------------------------------
# RollbackReason
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RollbackReason:
    """Reason for rolling back an instrument variant."""
    reason_type: str  # "quality", "safety", "cost", "authority", "other"
    description: str
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        valid_types = {"quality", "safety", "cost", "authority", "other"}
        if self.reason_type not in valid_types:
            raise ValueError(f"Invalid reason_type: {self.reason_type!r}. Must be one of {valid_types}")


# ---------------------------------------------------------------------------
# RollbackRecord
# ---------------------------------------------------------------------------


@dataclass
class RollbackRecord:
    """Record of a single instrument rollback."""
    rollback_id: str
    variant_id: str
    instrument_id: str
    reason: RollbackReason
    previous_score: float
    new_score: float
    rolled_back_to_variant_id: str
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Evaluator protocol
# ---------------------------------------------------------------------------


class InstrumentEvaluator:
    """Protocol for evaluating instrument variants on quality, safety, and cost.

    Subclasses should override the evaluate method to return a dict with
    keys 'quality', 'safety', 'cost', and optionally 'overall'.
    Each value should be a float where higher is better for quality/safety,
    and lower is better for cost.
    """

    def evaluate(self, variant: InstrumentVariant) -> dict[str, float]:
        """Evaluate a variant and return scores.

        Returns a dict with keys:
        - quality: float (higher is better)
        - safety: float (higher is better)
        - cost: float (lower is better)
        - overall: float (optional, computed as quality + safety - cost if not provided)
        """
        raise NotImplementedError


class DefaultInstrumentEvaluator(InstrumentEvaluator):
    """Default evaluator that uses the variant's score as overall and derives sub-scores."""

    def evaluate(self, variant: InstrumentVariant) -> dict[str, float]:
        """Derive quality, safety, and cost from variant metadata or defaults."""
        quality = variant.metadata.get("quality", variant.score)
        safety = variant.metadata.get("safety", variant.score)
        cost = variant.metadata.get("cost", 0.0)
        overall = variant.metadata.get("overall", quality + safety - cost)
        return {
            "quality": quality,
            "safety": safety,
            "cost": cost,
            "overall": overall,
        }


# ---------------------------------------------------------------------------
# InstrumentRollback
# ---------------------------------------------------------------------------


class InstrumentRollback:
    """
    Roll back evolved instruments that regress quality, safety, or cost.

    Maintains a SQLite-backed ledger of rollback records and provides
    methods to evaluate variants, detect regressions, and execute rollbacks.
    """

    def __init__(
        self,
        registry: InstrumentRegistry,
        db_path: str | Path,
        evaluator: Optional[InstrumentEvaluator] = None,
    ) -> None:
        self._registry = registry
        self._db_path = str(db_path)
        self._evaluator = evaluator or DefaultInstrumentEvaluator()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS rollback_records (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                rollback_id TEXT UNIQUE NOT NULL,
                variant_id TEXT NOT NULL,
                instrument_id TEXT NOT NULL,
                reason_type TEXT NOT NULL,
                reason_description TEXT NOT NULL,
                reason_details TEXT NOT NULL DEFAULT '{}',
                previous_score REAL NOT NULL,
                new_score REAL NOT NULL,
                rolled_back_to_variant_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_rollback_variant_id
            ON rollback_records(variant_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_rollback_instrument_id
            ON rollback_records(instrument_id)
        """)
        self._conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> RollbackRecord:
        return RollbackRecord(
            rollback_id=row["rollback_id"],
            variant_id=row["variant_id"],
            instrument_id=row["instrument_id"],
            reason=RollbackReason(
                reason_type=row["reason_type"],
                description=row["reason_description"],
                details=json.loads(row["reason_details"]),
            ),
            previous_score=row["previous_score"],
            new_score=row["new_score"],
            rolled_back_to_variant_id=row["rolled_back_to_variant_id"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata"]),
        )

    # -----------------------------------------------------------------------
    # Evaluation and regression detection
    # -----------------------------------------------------------------------

    def evaluate_variant(
        self,
        variant: InstrumentVariant,
        instrument_id: str,
    ) -> dict[str, float]:
        """Evaluate a variant and return scores.

        Args:
            variant: The instrument variant to evaluate.
            instrument_id: The instrument id this variant belongs to.

        Returns:
            A dict with keys 'quality', 'safety', 'cost', 'overall'.
        """
        return self._evaluator.evaluate(variant)

    def detect_regression(
        self,
        variant: InstrumentVariant,
        previous_variant: InstrumentVariant,
        instrument_id: str,
        thresholds: Optional[dict[str, float]] = None,
    ) -> Optional[RollbackReason]:
        """Detect if a variant regresses compared to a previous variant.

        Args:
            variant: The new variant to check.
            previous_variant: The previous variant to compare against.
            instrument_id: The instrument id.
            thresholds: Optional dict with keys 'quality', 'safety', 'cost'
                        specifying the minimum acceptable change. Defaults to
                        quality >= 0, safety >= 0, cost <= 0 (no regression).

        Returns:
            A RollbackReason if regression is detected, None otherwise.
        """
        if thresholds is None:
            thresholds = {"quality": 0.0, "safety": 0.0, "cost": 0.0}

        new_scores = self.evaluate_variant(variant, instrument_id)
        prev_scores = self.evaluate_variant(previous_variant, instrument_id)

        reasons: list[str] = []
        details: dict[str, Any] = {}

        # Quality regression
        quality_change = new_scores["quality"] - prev_scores["quality"]
        if quality_change < thresholds.get("quality", 0.0):
            reasons.append(f"quality regressed by {abs(quality_change):.4f}")
            details["quality_change"] = quality_change
            details["previous_quality"] = prev_scores["quality"]
            details["new_quality"] = new_scores["quality"]

        # Safety regression
        safety_change = new_scores["safety"] - prev_scores["safety"]
        if safety_change < thresholds.get("safety", 0.0):
            reasons.append(f"safety regressed by {abs(safety_change):.4f}")
            details["safety_change"] = safety_change
            details["previous_safety"] = prev_scores["safety"]
            details["new_safety"] = new_scores["safety"]

        # Cost regression (cost should be lower, so positive change is regression)
        cost_change = new_scores["cost"] - prev_scores["cost"]
        if cost_change > thresholds.get("cost", 0.0):
            reasons.append(f"cost regressed by {cost_change:.4f}")
            details["cost_change"] = cost_change
            details["previous_cost"] = prev_scores["cost"]
            details["new_cost"] = new_scores["cost"]

        if not reasons:
            return None

        # Determine primary reason type
        if "safety" in str(reasons):
            reason_type = "safety"
        elif "quality" in str(reasons):
            reason_type = "quality"
        elif "cost" in str(reasons):
            reason_type = "cost"
        else:
            reason_type = "other"

        return RollbackReason(
            reason_type=reason_type,
            description="; ".join(reasons),
            details=details,
        )

    # -----------------------------------------------------------------------
    # Rollback execution
    # -----------------------------------------------------------------------

    def rollback(
        self,
        variant: InstrumentVariant,
        previous_variant: InstrumentVariant,
        instrument_id: str,
        reason: RollbackReason,
        metadata: Optional[dict[str, Any]] = None,
    ) -> RollbackRecord:
        """Execute a rollback from a variant to a previous variant.

        Args:
            variant: The variant being rolled back.
            previous_variant: The variant to roll back to.
            instrument_id: The instrument id.
            reason: The reason for the rollback.
            metadata: Optional metadata to attach to the record.

        Returns:
            A RollbackRecord for the rollback.

        Raises:
            RollbackDeniedError: If the rollback is denied (e.g., same variant).
        """
        if variant.variant_id == previous_variant.variant_id:
            raise RollbackDeniedError(
                "Cannot roll back to the same variant"
            )

        # Ensure the instrument exists in the registry
        try:
            self._registry.require(instrument_id)
        except KeyError as e:
            raise RollbackDeniedError(
                f"Instrument '{instrument_id}' not found in registry"
            ) from e

        new_scores = self.evaluate_variant(variant, instrument_id)
        prev_scores = self.evaluate_variant(previous_variant, instrument_id)

        record = RollbackRecord(
            rollback_id=_generate_id(),
            variant_id=variant.variant_id,
            instrument_id=instrument_id,
            reason=reason,
            previous_score=prev_scores["overall"],
            new_score=new_scores["overall"],
            rolled_back_to_variant_id=previous_variant.variant_id,
            created_at=_now_iso(),
            metadata=metadata or {},
        )

        # Persist to database
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO rollback_records
               (rollback_id, variant_id, instrument_id, reason_type, reason_description,
                reason_details, previous_score, new_score, rolled_back_to_variant_id,
                created_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.rollback_id,
                record.variant_id,
                record.instrument_id,
                record.reason.reason_type,
                record.reason.description,
                json.dumps(record.reason.details, sort_keys=True),
                record.previous_score,
                record.new_score,
                record.rolled_back_to_variant_id,
                record.created_at,
                json.dumps(record.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

        return record

    # -----------------------------------------------------------------------
    # Query methods
    # -----------------------------------------------------------------------

    def get_rollback(self, rollback_id: str) -> RollbackRecord:
        """Retrieve a rollback record by id.

        Raises RollbackNotFoundError if not found.
        """
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM rollback_records WHERE rollback_id = ?",
            (rollback_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise RollbackNotFoundError(
                f"Rollback record with id '{rollback_id}' not found"
            )
        return self._row_to_record(row)

    def list_rollbacks(
        self,
        instrument_id: Optional[str] = None,
        variant_id: Optional[str] = None,
        reason_type: Optional[str] = None,
    ) -> list[RollbackRecord]:
        """List rollback records with optional filters."""
        query = "SELECT * FROM rollback_records WHERE 1=1"
        params: list[Any] = []
        if instrument_id is not None:
            query += " AND instrument_id = ?"
            params.append(instrument_id)
        if variant_id is not None:
            query += " AND variant_id = ?"
            params.append(variant_id)
        if reason_type is not None:
            query += " AND reason_type = ?"
            params.append(reason_type)
        query += " ORDER BY row_id"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    def rollbacks_for_instrument(self, instrument_id: str) -> list[RollbackRecord]:
        """Return all rollback records for a given instrument."""
        return self.list_rollbacks(instrument_id=instrument_id)

    def rollbacks_for_variant(self, variant_id: str) -> list[RollbackRecord]:
        """Return all rollback records for a given variant."""
        return self.list_rollbacks(variant_id=variant_id)

    def count_rollbacks(
        self,
        instrument_id: Optional[str] = None,
        reason_type: Optional[str] = None,
    ) -> int:
        """Count rollback records with optional filters."""
        query = "SELECT COUNT(*) as cnt FROM rollback_records WHERE 1=1"
        params: list[Any] = []
        if instrument_id is not None:
            query += " AND instrument_id = ?"
            params.append(instrument_id)
        if reason_type is not None:
            query += " AND reason_type = ?"
            params.append(reason_type)
        cur = self._conn.cursor()
        cur.execute(query, params)
        row = cur.fetchone()
        return row["cnt"] if row else 0

    # -----------------------------------------------------------------------
    # Evolution run integration
    # -----------------------------------------------------------------------

    def evaluate_evolution_run(
        self,
        run: EvolutionRun,
        instrument_id: str,
        thresholds: Optional[dict[str, float]] = None,
    ) -> list[RollbackRecord]:
        """Evaluate an entire evolution run and roll back regressed variants.

        Compares each variant in the lineage against its parent. If a variant
        regresses, a rollback record is created.

        Args:
            run: The evolution run to evaluate.
            instrument_id: The instrument id.
            thresholds: Optional regression thresholds.

        Returns:
            A list of RollbackRecords for any regressions found.
        """
        rollbacks: list[RollbackRecord] = []
        variants_by_id: dict[str, InstrumentVariant] = {
            v.variant_id: v for v in run.variants
        }

        for variant in run.variants:
            if variant.parent_id is None:
                continue  # Skip initial variants (no parent to compare)
            parent = variants_by_id.get(variant.parent_id)
            if parent is None:
                continue

            reason = self.detect_regression(
                variant, parent, instrument_id, thresholds
            )
            if reason is not None:
                record = self.rollback(
                    variant, parent, instrument_id, reason
                )
                rollbacks.append(record)

        return rollbacks

    # -----------------------------------------------------------------------
    # Lifecycle
    # -----------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
