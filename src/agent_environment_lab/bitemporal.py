"""Bitemporal durable memory facts.

This module implements the relational-school primitive from the v4 thesis:
durable facts with valid time and transaction time. The SQLite implementation
is intentionally dependency-free for the lab. Production deployments should
migrate the same model to Postgres with range types and pgvector.

The shape follows Snodgrass-style bitemporal modeling from "Developing
Time-Oriented Database Applications in SQL" (1999): valid time records when a
fact was true in the world, transaction time records when the system believed
or recorded that fact, and queries can ask what was known at transaction time
T2 about valid time T1.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.models import Action

MEMORY_ADAPTER = "memory"


class BitemporalError(Exception):
    """Base bitemporal store exception."""


class MemoryPermissionDenied(BitemporalError):
    """The presented capability did not authorize the memory operation."""


class MemoryFactNotFound(BitemporalError):
    """No current version exists for the requested fact id."""


@dataclass(frozen=True)
class MemoryFact:
    """A bitemporal fact version."""

    fact_id: str
    subject: str
    predicate: str
    object_value: Any
    valid_from: str
    valid_to: str | None
    tx_from: str
    tx_to: str | None
    source: str
    confidence: float
    tags: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return memory_fact_json(self)


def utc_now() -> str:
    """Return an ISO-8601 UTC timestamp with microsecond precision."""

    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def memory_fact_json(fact: MemoryFact) -> str:
    """Canonical JSON shared with the TypeScript implementation."""

    return json.dumps(fact.to_dict(), sort_keys=True, separators=(",", ":"))


def memory_fact_from_json(text: str) -> MemoryFact:
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("memory fact JSON must be an object")
    return _fact_from_mapping(raw)


def _json_dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _parse_iso(value: str) -> datetime:
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"timestamp must be ISO-8601: {value}") from exc
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp must include timezone: {value}")
    return parsed.astimezone(timezone.utc)


def _check_interval(start: str, end: str | None, *, name: str) -> None:
    _parse_iso(start)
    if end is not None and _parse_iso(end) <= _parse_iso(start):
        raise ValueError(f"{name} end must be after start")


def _fact_from_mapping(raw: dict[str, Any]) -> MemoryFact:
    tags = raw.get("tags", [])
    if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
        raise ValueError("tags must be a list of strings")
    confidence = float(raw.get("confidence", 1.0))
    if confidence < 0.0 or confidence > 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0")
    return MemoryFact(
        fact_id=str(raw.get("fact_id") or f"fact_{uuid.uuid4().hex[:16]}"),
        subject=str(raw["subject"]),
        predicate=str(raw["predicate"]),
        object_value=raw.get("object_value"),
        valid_from=str(raw["valid_from"]),
        valid_to=None if raw.get("valid_to") is None else str(raw["valid_to"]),
        tx_from=str(raw.get("tx_from") or utc_now()),
        tx_to=None if raw.get("tx_to") is None else str(raw["tx_to"]),
        source=str(raw.get("source") or "system"),
        confidence=confidence,
        tags=[str(tag) for tag in tags],
    )


class BitemporalStore:
    """SQLite-backed bitemporal fact store.

    The table is append-only at the logical level: no operation physically
    deletes rows. Updates and deletes close intervals by setting ``valid_to``
    and ``tx_to`` on the current version. The closed rows remain queryable by
    older transaction-time snapshots.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._conn.execute("PRAGMA synchronous = NORMAL")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def insert(self, fact: MemoryFact, gate: CapabilityGate, capability_id: str) -> MemoryFact:
        """Insert a new fact lineage or independent version at current tx time."""

        self._authorize("memory:write", fact.fact_id, gate, capability_id)
        tx = utc_now()
        stored = MemoryFact(
            fact_id=fact.fact_id or f"fact_{uuid.uuid4().hex[:16]}",
            subject=fact.subject,
            predicate=fact.predicate,
            object_value=fact.object_value,
            valid_from=fact.valid_from,
            valid_to=fact.valid_to,
            tx_from=tx,
            tx_to=None,
            source=capability_id or fact.source or "system",
            confidence=fact.confidence,
            tags=list(fact.tags),
        )
        self._validate_fact(stored)
        with self._conn:
            self._insert_row(stored)
        return stored

    def update(
        self,
        fact_id: str,
        new_object_value: Any,
        valid_from: str,
        gate: CapabilityGate,
        capability_id: str,
    ) -> MemoryFact:
        """Close the current version and insert a successor version."""

        self._authorize("memory:update", fact_id, gate, capability_id)
        tx = utc_now()
        _parse_iso(valid_from)
        with self._conn:
            current = self._current_row(fact_id)
            if current is None:
                raise MemoryFactNotFound(fact_id)
            old = self._row_to_fact(current)
            if _parse_iso(valid_from) < _parse_iso(old.valid_from):
                raise ValueError("update valid_from cannot precede current valid_from")
            self._conn.execute(
                """
                UPDATE facts
                   SET valid_to = ?, tx_to = ?
                 WHERE version_id = ?
                """,
                (valid_from, tx, int(current["version_id"])),
            )
            successor = MemoryFact(
                fact_id=old.fact_id,
                subject=old.subject,
                predicate=old.predicate,
                object_value=new_object_value,
                valid_from=valid_from,
                valid_to=old.valid_to,
                tx_from=tx,
                tx_to=None,
                source=capability_id or old.source,
                confidence=old.confidence,
                tags=list(old.tags),
            )
            self._validate_fact(successor)
            self._insert_row(successor)
        return successor

    def delete(self, fact_id: str, gate: CapabilityGate, capability_id: str) -> MemoryFact:
        """Logically delete a fact by closing its intervals."""

        self._authorize("memory:delete", fact_id, gate, capability_id)
        tx = utc_now()
        with self._conn:
            current = self._current_row(fact_id)
            if current is None:
                raise MemoryFactNotFound(fact_id)
            old = self._row_to_fact(current)
            valid_to = old.valid_to or tx
            self._conn.execute(
                """
                UPDATE facts
                   SET valid_to = ?, tx_to = ?
                 WHERE version_id = ?
                """,
                (valid_to, tx, int(current["version_id"])),
            )
        return MemoryFact(
            fact_id=old.fact_id,
            subject=old.subject,
            predicate=old.predicate,
            object_value=old.object_value,
            valid_from=old.valid_from,
            valid_to=valid_to,
            tx_from=old.tx_from,
            tx_to=tx,
            source=old.source,
            confidence=old.confidence,
            tags=list(old.tags),
        )

    def query(
        self,
        subject: str | None = None,
        predicate: str | None = None,
        valid_at: str | None = None,
        tx_at: str | None = None,
        gate: CapabilityGate | None = None,
        capability_id: str | None = None,
    ) -> list[MemoryFact]:
        """Run a bitemporal AS-OF query."""

        if gate is not None:
            self._authorize("memory:read", subject or predicate or "facts", gate, capability_id)
        valid = valid_at or utc_now()
        tx = tx_at or utc_now()
        _parse_iso(valid)
        _parse_iso(tx)
        clauses = [
            "valid_from <= ?",
            "(valid_to IS NULL OR valid_to > ?)",
            "tx_from <= ?",
            "(tx_to IS NULL OR tx_to > ?)",
        ]
        params: list[Any] = [valid, valid, tx, tx]
        if subject is not None:
            clauses.append("subject = ?")
            params.append(subject)
        if predicate is not None:
            clauses.append("predicate = ?")
            params.append(predicate)
        rows = self._conn.execute(
            f"""
            SELECT * FROM facts
             WHERE {' AND '.join(clauses)}
             ORDER BY subject, predicate, valid_from, tx_from, fact_id, version_id
            """,
            params,
        ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def history(self, fact_id: str, gate: CapabilityGate, capability_id: str) -> list[MemoryFact]:
        """Return every version row for a fact lineage."""

        self._authorize("memory:read", fact_id, gate, capability_id)
        rows = self._conn.execute(
            """
            SELECT * FROM facts
             WHERE fact_id = ?
             ORDER BY tx_from, valid_from, version_id
            """,
            (fact_id,),
        ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def all_known_at(
        self,
        tx_at: str,
        gate: CapabilityGate,
        capability_id: str,
    ) -> list[MemoryFact]:
        """Return every fact version known as of a transaction-time snapshot."""

        self._authorize("memory:read", "all_known_at", gate, capability_id)
        _parse_iso(tx_at)
        rows = self._conn.execute(
            """
            SELECT * FROM facts
             WHERE tx_from <= ?
               AND (tx_to IS NULL OR tx_to > ?)
             ORDER BY subject, predicate, valid_from, fact_id, version_id
            """,
            (tx_at, tx_at),
        ).fetchall()
        return [self._row_to_fact(row) for row in rows]

    def get_current(self, fact_id: str, gate: CapabilityGate, capability_id: str) -> MemoryFact:
        self._authorize("memory:read", fact_id, gate, capability_id)
        row = self._conn.execute(
            """
            SELECT * FROM facts
             WHERE fact_id = ?
               AND tx_to IS NULL
               AND valid_to IS NULL
             ORDER BY valid_from DESC, tx_from DESC, version_id DESC
             LIMIT 1
            """,
            (fact_id,),
        ).fetchone()
        if row is None:
            raise MemoryFactNotFound(fact_id)
        return self._row_to_fact(row)

    def list_fact_ids(self) -> list[str]:
        rows = self._conn.execute("SELECT DISTINCT fact_id FROM facts ORDER BY fact_id").fetchall()
        return [str(row["fact_id"]) for row in rows]

    def list_subjects(self) -> list[str]:
        rows = self._conn.execute("SELECT DISTINCT subject FROM facts ORDER BY subject").fetchall()
        return [str(row["subject"]) for row in rows]

    def predicates_for_subject(self, subject: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT DISTINCT predicate FROM facts WHERE subject = ? ORDER BY predicate",
            (subject,),
        ).fetchall()
        return [str(row["predicate"]) for row in rows]

    def latest_for_subject_predicate(
        self,
        subject: str,
        predicate: str,
        gate: CapabilityGate,
        capability_id: str,
    ) -> list[MemoryFact]:
        return self.query(subject=subject, predicate=predicate, gate=gate, capability_id=capability_id)

    def lineage_ids_for_subject_predicate(self, subject: str, predicate: str) -> list[str]:
        rows = self._conn.execute(
            """
            SELECT DISTINCT fact_id FROM facts
             WHERE subject = ? AND predicate = ?
             ORDER BY fact_id
            """,
            (subject, predicate),
        ).fetchall()
        return [str(row["fact_id"]) for row in rows]

    def audit_rows(self) -> list[dict[str, Any]]:
        """Return low-level rows for demos and audit views."""

        rows = self._conn.execute(
            "SELECT * FROM facts ORDER BY tx_from, fact_id, version_id"
        ).fetchall()
        out: list[dict[str, Any]] = []
        for row in rows:
            data = dict(row)
            data["object_value"] = json.loads(str(row["object_value"]))
            data["tags"] = json.loads(str(row["tags"]))
            out.append(data)
        return out

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    version_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact_id TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    predicate TEXT NOT NULL,
                    object_value TEXT NOT NULL,
                    valid_from TEXT NOT NULL,
                    valid_to TEXT,
                    tx_from TEXT NOT NULL,
                    tx_to TEXT,
                    source TEXT NOT NULL,
                    confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
                    tags TEXT NOT NULL,
                    CHECK(valid_to IS NULL OR valid_to > valid_from),
                    CHECK(tx_to IS NULL OR tx_to > tx_from)
                ) STRICT
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_facts_valid
                    ON facts(subject, predicate, valid_from, valid_to)
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_facts_tx ON facts(tx_from, tx_to)"
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_facts_lineage
                    ON facts(fact_id, tx_from, version_id)
                """
            )

    def _insert_row(self, fact: MemoryFact) -> None:
        self._conn.execute(
            """
            INSERT INTO facts (
                fact_id, subject, predicate, object_value,
                valid_from, valid_to, tx_from, tx_to,
                source, confidence, tags
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                fact.fact_id,
                fact.subject,
                fact.predicate,
                _json_dumps(fact.object_value),
                fact.valid_from,
                fact.valid_to,
                fact.tx_from,
                fact.tx_to,
                fact.source,
                fact.confidence,
                _json_dumps(fact.tags),
            ),
        )

    def _current_row(self, fact_id: str) -> sqlite3.Row | None:
        return self._conn.execute(
            """
            SELECT * FROM facts
             WHERE fact_id = ?
               AND tx_to IS NULL
             ORDER BY tx_from DESC, version_id DESC
             LIMIT 1
            """,
            (fact_id,),
        ).fetchone()

    def _row_to_fact(self, row: sqlite3.Row) -> MemoryFact:
        return MemoryFact(
            fact_id=str(row["fact_id"]),
            subject=str(row["subject"]),
            predicate=str(row["predicate"]),
            object_value=json.loads(str(row["object_value"])),
            valid_from=str(row["valid_from"]),
            valid_to=None if row["valid_to"] is None else str(row["valid_to"]),
            tx_from=str(row["tx_from"]),
            tx_to=None if row["tx_to"] is None else str(row["tx_to"]),
            source=str(row["source"]),
            confidence=float(row["confidence"]),
            tags=[str(tag) for tag in json.loads(str(row["tags"]))],
        )

    def _validate_fact(self, fact: MemoryFact) -> None:
        if not fact.fact_id:
            raise ValueError("fact_id is required")
        if not fact.subject:
            raise ValueError("subject is required")
        if not fact.predicate:
            raise ValueError("predicate is required")
        _check_interval(fact.valid_from, fact.valid_to, name="valid interval")
        _check_interval(fact.tx_from, fact.tx_to, name="transaction interval")
        if fact.confidence < 0.0 or fact.confidence > 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")
        if not all(isinstance(tag, str) for tag in fact.tags):
            raise ValueError("tags must be strings")
        _json_dumps(fact.object_value)

    def _authorize(
        self,
        action_kind: str,
        target_id: str | None,
        gate: CapabilityGate,
        capability_id: str | None,
    ) -> None:
        decision = gate.authorize_action(
            Action(kind=action_kind, target_id=target_id, params={}, capability_id=capability_id),
            MEMORY_ADAPTER,
            None,
            capability_id,
        )
        if not decision.allowed:
            raise MemoryPermissionDenied(decision.reason)


def jsonl(facts: Iterable[MemoryFact]) -> str:
    return "".join(memory_fact_json(fact) + "\n" for fact in facts)


__all__ = [
    "BitemporalError",
    "BitemporalStore",
    "MEMORY_ADAPTER",
    "MemoryFact",
    "MemoryFactNotFound",
    "MemoryPermissionDenied",
    "jsonl",
    "memory_fact_from_json",
    "memory_fact_json",
    "utc_now",
]
