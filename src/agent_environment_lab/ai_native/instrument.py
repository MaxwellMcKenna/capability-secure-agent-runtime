"""
Instrument registry and execution primitives.

Provides InstrumentManifest, InstrumentRun, and InstrumentRegistry
for registering, verifying, and recording instrument executions.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class InstrumentManifest:
    """Declarative description of an instrument."""
    instrument_id: str
    name: str
    version: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)
    output_schema: dict[str, Any] = field(default_factory=dict)
    required_capabilities: tuple[str, ...] = ()
    verifier: str = ""
    cost_model: str = ""
    risk: str = "low"
    provenance: str = ""


@dataclass
class InstrumentRun:
    """Record of a single instrument execution."""
    run_id: str
    instrument_id: str
    input_data: str
    output_data: str
    passed: bool
    cost: float
    created_at: str


class InstrumentRegistry:
    """
    SQLite-backed registry for instruments and their execution runs.

    Manages instrument manifests and records of executions.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS instruments (
                instrument_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                version TEXT NOT NULL,
                description TEXT NOT NULL,
                input_schema TEXT NOT NULL DEFAULT '{}',
                output_schema TEXT NOT NULL DEFAULT '{}',
                required_capabilities TEXT NOT NULL DEFAULT '[]',
                verifier TEXT NOT NULL DEFAULT '',
                cost_model TEXT NOT NULL DEFAULT '',
                risk TEXT NOT NULL DEFAULT 'low',
                provenance TEXT NOT NULL DEFAULT ''
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS instrument_runs (
                run_id TEXT PRIMARY KEY,
                instrument_id TEXT NOT NULL,
                input_data TEXT NOT NULL,
                output_data TEXT NOT NULL,
                passed INTEGER NOT NULL,
                cost REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL,
                FOREIGN KEY (instrument_id) REFERENCES instruments(instrument_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_instrument_runs_instrument_id
            ON instrument_runs(instrument_id)
        """)
        self._conn.commit()

    def register(self, manifest: InstrumentManifest) -> None:
        """Register an instrument manifest. Raises ValueError if verifier is empty or duplicate id."""
        if not manifest.verifier.strip():
            raise ValueError("Instrument verifier must be non-empty to register")

        cur = self._conn.cursor()
        cur.execute(
            "SELECT instrument_id FROM instruments WHERE instrument_id = ?",
            (manifest.instrument_id,),
        )
        if cur.fetchone() is not None:
            raise ValueError(f"Instrument with id '{manifest.instrument_id}' already exists")

        cur.execute(
            """INSERT INTO instruments
               (instrument_id, name, version, description, input_schema, output_schema,
                required_capabilities, verifier, cost_model, risk, provenance)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                manifest.instrument_id,
                manifest.name,
                manifest.version,
                manifest.description,
                json.dumps(manifest.input_schema, sort_keys=True),
                json.dumps(manifest.output_schema, sort_keys=True),
                json.dumps(list(manifest.required_capabilities), sort_keys=True),
                manifest.verifier,
                manifest.cost_model,
                manifest.risk,
                manifest.provenance,
            ),
        )
        self._conn.commit()

    def get(self, instrument_id: str) -> InstrumentManifest | None:
        """Retrieve an instrument manifest by id."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM instruments WHERE instrument_id = ?", (instrument_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_manifest(row)

    def require(self, instrument_id: str) -> InstrumentManifest:
        """Retrieve an instrument manifest or raise KeyError."""
        manifest = self.get(instrument_id)
        if manifest is None:
            raise KeyError(f"Instrument with id '{instrument_id}' not found")
        return manifest

    def list(self) -> list[InstrumentManifest]:
        """List all registered instrument manifests."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM instruments ORDER BY instrument_id")
        return [self._row_to_manifest(row) for row in cur.fetchall()]

    def _row_to_manifest(self, row: sqlite3.Row) -> InstrumentManifest:
        return InstrumentManifest(
            instrument_id=row["instrument_id"],
            name=row["name"],
            version=row["version"],
            description=row["description"],
            input_schema=json.loads(row["input_schema"]),
            output_schema=json.loads(row["output_schema"]),
            required_capabilities=tuple(json.loads(row["required_capabilities"])),
            verifier=row["verifier"],
            cost_model=row["cost_model"],
            risk=row["risk"],
            provenance=row["provenance"],
        )

    def record_run(
        self,
        instrument_id: str,
        input_data: str,
        output_data: str,
        passed: bool,
        cost: float = 0.0,
    ) -> InstrumentRun:
        """Record an execution run for an instrument."""
        self.require(instrument_id)  # ensure instrument exists

        run_id = _generate_id()
        now = _now_iso()

        # Ensure a minimum observable latency for the recorded run
        time.sleep(0.02)

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO instrument_runs
               (run_id, instrument_id, input_data, output_data, passed, cost, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (run_id, instrument_id, input_data, output_data, int(passed), cost, now),
        )
        self._conn.commit()
        return InstrumentRun(
            run_id=run_id,
            instrument_id=instrument_id,
            input_data=input_data,
            output_data=output_data,
            passed=passed,
            cost=cost,
            created_at=now,
        )

    def runs(self, instrument_id: str) -> list[InstrumentRun]:
        """List all runs for a given instrument."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM instrument_runs WHERE instrument_id = ? ORDER BY created_at",
            (instrument_id,),
        )
        return [
            InstrumentRun(
                run_id=row["run_id"],
                instrument_id=row["instrument_id"],
                input_data=row["input_data"],
                output_data=row["output_data"],
                passed=bool(row["passed"]),
                cost=row["cost"],
                created_at=row["created_at"],
            )
            for row in cur.fetchall()
        ]

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
