"""
Partial Result Ledger: record partial outputs, checkpoints, proofs, costs,
and open risks without pretending a task fully succeeded.

Provides a SQLite-backed ledger for incomplete work results with explicit
state transitions that can be inspected, replayed, or verified by later waves.
Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.object_ref import is_object_ref

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
VALID_STATUSES = frozenset({"partial", "final", "failed"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PartialResultError(Exception):
    """Base exception for partial result ledger errors."""
    pass


class MissingProofError(PartialResultError):
    """Raised when a required proof is missing for a final result."""
    pass


class InvalidStatusError(PartialResultError):
    """Raised when an invalid status is provided."""
    pass


class InvalidObjectRefError(PartialResultError):
    """Raised when a required object reference is invalid."""
    pass


class EntryNotFoundError(PartialResultError):
    """Raised when a partial result entry is not found."""
    pass


class DuplicateEntryError(PartialResultError):
    """Raised when attempting to create a duplicate entry."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_object_ref(ref: str, field_name: str) -> None:
    """Validate a single object reference string."""
    if not ref:
        raise InvalidObjectRefError(f"{field_name} is empty")
    if not is_object_ref(ref):
        raise InvalidObjectRefError(f"Invalid object reference in {field_name}: {ref!r}")


def _validate_object_refs(refs: list[str], field_name: str) -> None:
    """Validate a list of object reference strings."""
    for r in refs:
        _validate_object_ref(r, field_name)


# ---------------------------------------------------------------------------
# PartialResultEntry dataclass
# ---------------------------------------------------------------------------


@dataclass
class PartialResultEntry:
    """A single partial result checkpoint for an intent.

    Attributes:
        entry_id: Unique identifier for this entry.
        intent_id: The intent this partial result belongs to.
        status: One of 'partial' (default), 'final', or 'failed'.
        output: Partial output dict (arbitrary JSON-serializable data).
        proof_refs: List of object references to proofs supporting this result.
        cost: Accumulated cost so far (optional).
        open_risks: List of open risk descriptions.
        metadata: Additional metadata dict.
        authority_ref: Object reference for the authority granting this recording.
        created_at: ISO timestamp of creation.
        updated_at: ISO timestamp of last update.
    """
    entry_id: str = ""
    intent_id: str = ""
    status: str = "partial"
    output: dict[str, Any] = field(default_factory=dict)
    proof_refs: list[str] = field(default_factory=list)
    cost: Optional[float] = None
    open_risks: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    authority_ref: str = ""
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.entry_id:
            self.entry_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.status not in VALID_STATUSES:
            raise InvalidStatusError(f"Invalid status: {self.status!r}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PartialResultEntry":
        """Deserialize from a dict."""
        return cls(
            entry_id=data.get("entry_id", ""),
            intent_id=data.get("intent_id", ""),
            status=data.get("status", "partial"),
            output=data.get("output", {}),
            proof_refs=data.get("proof_refs", []),
            cost=data.get("cost"),
            open_risks=data.get("open_risks", []),
            metadata=data.get("metadata", {}),
            authority_ref=data.get("authority_ref", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )


# ---------------------------------------------------------------------------
# PartialResultLedger
# ---------------------------------------------------------------------------


class PartialResultLedger:
    """
    SQLite-backed partial result ledger.

    Stores checkpoints of partial work, proofs, costs, and open risks
    for an intent with explicit state transitions. Enforces that recording
    a `final` status requires at least one proof reference.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS partial_results (
                entry_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'partial',
                output TEXT NOT NULL DEFAULT '{}',
                proof_refs TEXT NOT NULL DEFAULT '[]',
                cost REAL,
                open_risks TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                authority_ref TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_partial_results_intent_id
            ON partial_results(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_partial_results_status
            ON partial_results(status)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Entry creation
    # ------------------------------------------------------------------

    def record(
        self,
        intent_id: str,
        output: dict[str, Any],
        *,
        proof_refs: Optional[list[str]] = None,
        cost: Optional[float] = None,
        open_risks: Optional[list[str]] = None,
        status: str = "partial",
        metadata: Optional[dict[str, Any]] = None,
        authority_ref: str = "",
    ) -> PartialResultEntry:
        """Record a partial result checkpoint.

        Args:
            intent_id: The intent this result belongs to.
            output: The partial output dict.
            proof_refs: List of object references to proofs (required if status='final').
            cost: Accumulated cost (optional).
            open_risks: List of open risk descriptions.
            status: Either 'partial' (default), 'final', or 'failed'.
            metadata: Additional metadata dict.
            authority_ref: Object reference for the authority granting this recording
                (must be a valid ai:// object ref).

        Returns:
            The created PartialResultEntry.

        Raises:
            MissingProofError: If status is 'final' and proof_refs is empty.
            InvalidStatusError: If status is not one of the valid strings.
            InvalidObjectRefError: If any proof_ref or authority_ref is invalid.
            DuplicateEntryError: If entry_id already exists (rare).
        """
        if status not in VALID_STATUSES:
            raise InvalidStatusError(f"Invalid status: {status!r}")
        if not intent_id:
            raise ValueError("intent_id must be non-empty")

        # Validate authority and proof references
        if authority_ref:
            _validate_object_ref(authority_ref, "authority_ref")
        if proof_refs:
            _validate_object_refs(proof_refs, "proof_refs")
        else:
            proof_refs = []

        # Enforce that final status requires explicit proof of completion
        if status == "final" and not proof_refs:
            raise MissingProofError(
                "At least one proof reference is required when status is 'final'"
            )

        entry = PartialResultEntry(
            intent_id=intent_id,
            status=status,
            output=output,
            proof_refs=proof_refs,
            cost=cost,
            open_risks=open_risks or [],
            metadata=metadata or {},
            authority_ref=authority_ref,
        )

        cur = self._conn.cursor()
        try:
            cur.execute(
                """INSERT INTO partial_results
                   (entry_id, intent_id, status, output, proof_refs,
                    cost, open_risks, metadata, authority_ref,
                    created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    entry.entry_id,
                    entry.intent_id,
                    entry.status,
                    json.dumps(entry.output, sort_keys=True),
                    json.dumps(entry.proof_refs, sort_keys=True),
                    entry.cost,
                    json.dumps(entry.open_risks),
                    json.dumps(entry.metadata, sort_keys=True),
                    entry.authority_ref,
                    entry.created_at,
                    entry.updated_at,
                ),
            )
        except sqlite3.IntegrityError:
            raise DuplicateEntryError(f"Entry with id '{entry.entry_id}' already exists")
        self._conn.commit()
        return entry

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def get(self, entry_id: str) -> PartialResultEntry:
        """Retrieve an entry by its ID.

        Raises EntryNotFoundError if not found.
        """
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM partial_results WHERE entry_id = ?",
            (entry_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise EntryNotFoundError(f"Entry not found: {entry_id!r}")
        return self._row_to_entry(row)

    def get_by_intent(self, intent_id: str) -> list[PartialResultEntry]:
        """Return all entries for a given intent, ordered by creation time."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM partial_results WHERE intent_id = ? ORDER BY created_at ASC",
            (intent_id,),
        )
        return [self._row_to_entry(row) for row in cur.fetchall()]

    def get_latest(self, intent_id: str) -> Optional[PartialResultEntry]:
        """Return the most recent entry for an intent, or None if no entries."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM partial_results WHERE intent_id = ? ORDER BY created_at DESC LIMIT 1",
            (intent_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def _row_to_entry(self, row: sqlite3.Row) -> PartialResultEntry:
        return PartialResultEntry(
            entry_id=row["entry_id"],
            intent_id=row["intent_id"],
            status=row["status"],
            output=json.loads(row["output"]) if row["output"] else {},
            proof_refs=json.loads(row["proof_refs"]) if row["proof_refs"] else [],
            cost=row["cost"],
            open_risks=json.loads(row["open_risks"]) if row["open_risks"] else [],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            authority_ref=row["authority_ref"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # Status transition (optional)
    # ------------------------------------------------------------------

    def update_status(
        self,
        entry_id: str,
        new_status: str,
        *,
        proof_refs: Optional[list[str]] = None,
    ) -> PartialResultEntry:
        """Update the status of an existing entry.

        Args:
            entry_id: The ID of the entry to update.
            new_status: The new status (must be valid).
            proof_refs: If the new status is 'final', proof_refs must be non-empty.

        Returns:
            The updated PartialResultEntry.

        Raises:
            EntryNotFoundError: If entry does not exist.
            MissingProofError: If transitioning to 'final' without proof_refs.
            InvalidStatusError: If new_status is invalid.
        """
        if new_status not in VALID_STATUSES:
            raise InvalidStatusError(f"Invalid status: {new_status!r}")

        entry = self.get(entry_id)
        if entry.status == new_status:
            return entry

        if new_status == "final":
            if proof_refs:
                _validate_object_refs(proof_refs, "proof_refs")
                entry.proof_refs = list(set(entry.proof_refs + proof_refs))
            if not entry.proof_refs:
                raise MissingProofError(
                    "At least one proof reference is required when status is 'final'"
                )

        now = _now_iso()
        entry.status = new_status
        entry.updated_at = now

        cur = self._conn.cursor()
        cur.execute(
            """UPDATE partial_results SET status = ?, proof_refs = ?, updated_at = ?
               WHERE entry_id = ?""",
            (new_status, json.dumps(entry.proof_refs, sort_keys=True), now, entry_id),
        )
        self._conn.commit()
        return entry

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------

    def count(self, intent_id: str | None = None, status: str | None = None) -> int:
        """Count entries, optionally filtered."""
        query = "SELECT COUNT(*) FROM partial_results"
        conditions: list[str] = []
        params: list[Any] = []
        if intent_id is not None:
            conditions.append("intent_id = ?")
            params.append(intent_id)
        if status is not None:
            conditions.append("status = ?")
            params.append(status)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        cur = self._conn.cursor()
        cur.execute(query, params)
        row = cur.fetchone()
        return row[0] if row else 0

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
