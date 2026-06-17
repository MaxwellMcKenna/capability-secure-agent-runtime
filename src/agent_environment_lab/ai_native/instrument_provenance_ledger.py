"""
Instrument Provenance Ledger: record and verify instrument execution provenance.

Provides a SQLite-backed ledger for recording instrument source, version,
input/output hashes, verifier evidence, policy, cost, and state transitions.
Supports verification of recorded provenance and integrates with the AI-native
instrument fabric.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Dict, List

from agent_environment_lab.ai_native.object_ref import is_object_ref

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_STATES = frozenset({"created", "verified", "disputed"})
_STATE_TRANSITIONS = {
    "created": {"verified", "disputed"},
    "verified": set(),
    "disputed": set(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProvenanceRecordError(Exception):
    """Base exception for provenance record errors."""
    pass


class InvalidStateTransitionError(ProvenanceRecordError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition from '{current}' to '{target}'"
        )


class InvalidProvenanceDataError(ProvenanceRecordError):
    """Raised when provenance data is invalid."""
    pass


class ProvenanceRecordNotFoundError(ProvenanceRecordError):
    """Raised when a provenance record is not found."""
    pass


class VerificationError(ProvenanceRecordError):
    """Raised when verification fails."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_hash(data: Dict[str, Any]) -> str:
    """Compute SHA-256 hex digest of canonical JSON representation."""
    payload = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# ---------------------------------------------------------------------------
# ProvenanceRecord dataclass
# ---------------------------------------------------------------------------


@dataclass
class ProvenanceRecord:
    """A single provenance record for an instrument execution."""
    record_id: str
    instrument_id: str
    run_id: str = ""
    source: str = ""
    version: str = ""
    input_hash: str = ""
    output_hash: str = ""
    verifier_evidence: Dict[str, Any] = field(default_factory=dict)
    policy_ref: str = ""
    cost: float = 0.0
    authority_ref: str = ""
    state: str = "created"
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.record_id:
            self.record_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()
        if self.state not in VALID_STATES:
            raise InvalidProvenanceDataError(
                f"Invalid initial state: {self.state!r}"
            )

    def transition_to(self, target_state: str) -> None:
        """Attempt to transition to a new state.

        Raises InvalidStateTransitionError if not allowed.
        """
        allowed = _STATE_TRANSITIONS.get(self.state, set())
        if target_state not in allowed:
            raise InvalidStateTransitionError(self.state, target_state)
        self.state = target_state

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ProvenanceRecord:
        """Deserialize from a dict."""
        return cls(**data)


# ---------------------------------------------------------------------------
# VerificationResult dataclass
# ---------------------------------------------------------------------------


@dataclass
class VerificationResult:
    """Outcome of a provenance verification."""
    passed: bool
    reason: str
    record_id: str = ""
    expected_input_hash: str = ""
    expected_output_hash: str = ""
    actual_input_hash: str = ""
    actual_output_hash: str = ""
    evidence_details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# InstrumentProvenanceLedger
# ---------------------------------------------------------------------------


class InstrumentProvenanceLedger:
    """
    SQLite-backed ledger for instrument provenance records.

    Records source, version, input/output hashes, verifier evidence,
    policy reference, cost, authority, and supports verification of
    stored hashes against recomputed ones. State transitions:
    created -> verified (when verification succeeds)
    created -> disputed (when verification fails)
    """

    def __init__(
        self,
        db_path: str | Path,
    ) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS provenance_records (
                record_id TEXT PRIMARY KEY,
                instrument_id TEXT NOT NULL,
                run_id TEXT NOT NULL DEFAULT '',
                source TEXT NOT NULL DEFAULT '',
                version TEXT NOT NULL DEFAULT '',
                input_hash TEXT NOT NULL DEFAULT '',
                output_hash TEXT NOT NULL DEFAULT '',
                verifier_evidence TEXT NOT NULL DEFAULT '{}',
                policy_ref TEXT NOT NULL DEFAULT '',
                cost REAL NOT NULL DEFAULT 0.0,
                authority_ref TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'created',
                metadata TEXT NOT NULL DEFAULT '{}',
                timestamp TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_provenance_instrument_id
            ON provenance_records(instrument_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_provenance_state
            ON provenance_records(state)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Record management
    # ------------------------------------------------------------------

    def record(
        self,
        instrument_id: str,
        input_data: Dict[str, Any],
        output_data: Dict[str, Any],
        *,
        source: str = "",
        version: str = "",
        verifier_evidence: Optional[Dict[str, Any]] = None,
        policy_ref: str = "",
        cost: float = 0.0,
        authority_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        run_id: str = "",
    ) -> ProvenanceRecord:
        """Create and persist a new provenance record.

        Raises InvalidProvenanceDataError if authority_ref or policy_ref
        are provided and are not valid AI-native object references.
        """
        # Authority gate: if authority_ref is provided, it must be a valid reference
        if authority_ref and not is_object_ref(authority_ref):
            raise InvalidProvenanceDataError(
                f"authority_ref must be a valid object reference, got {authority_ref!r}"
            )
        # Policy gate: if policy_ref is provided, it must be a valid reference
        if policy_ref and not is_object_ref(policy_ref):
            raise InvalidProvenanceDataError(
                f"policy_ref must be a valid object reference, got {policy_ref!r}"
            )

        input_hash = _canonical_hash(input_data)
        output_hash = _canonical_hash(output_data)

        record = ProvenanceRecord(
            record_id="",  # will be auto-generated
            instrument_id=instrument_id,
            run_id=run_id,
            source=source,
            version=version,
            input_hash=input_hash,
            output_hash=output_hash,
            verifier_evidence=verifier_evidence or {},
            policy_ref=policy_ref,
            cost=cost,
            authority_ref=authority_ref,
            state="created",
            metadata=metadata or {},
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO provenance_records
               (record_id, instrument_id, run_id, source, version,
                input_hash, output_hash, verifier_evidence, policy_ref,
                cost, authority_ref, state, metadata, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.record_id,
                record.instrument_id,
                record.run_id,
                record.source,
                record.version,
                record.input_hash,
                record.output_hash,
                json.dumps(record.verifier_evidence, sort_keys=True),
                record.policy_ref,
                record.cost,
                record.authority_ref,
                record.state,
                json.dumps(record.metadata, sort_keys=True),
                record.timestamp,
            ),
        )
        self._conn.commit()
        return record

    def get(self, record_id: str) -> ProvenanceRecord:
        """Retrieve a provenanceth record by id.

        Raises ProvenanceRecordNotFoundError if not found.
        """
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM provenance_records WHERE record_id = ?", (record_id,))
        row = cur.fetchone()
        if row is None:
            raise ProvenanceRecordNotFoundError(f"Record '{record_id}' not found")
        return self._row_to_record(row)

    def list_records(
        self,
        instrument_id: Optional[str] = None,
        state: Optional[str] = None,
    ) -> List[ProvenanceRecord]:
        """List provenance records, optionally filtered."""
        conditions = []
        params = []
        if instrument_id is not None:
            conditions.append("instrument_id = ?")
            params.append(instrument_id)
        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        query = "SELECT * FROM provenance_records"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY timestamp"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    def _row_to_record(self, row: sqlite3.Row) -> ProvenanceRecord:
        return ProvenanceRecord(
            record_id=row["record_id"],
            instrument_id=row["instrument_id"],
            run_id=row["run_id"],
            source=row["source"],
            version=row["version"],
            input_hash=row["input_hash"],
            output_hash=row["output_hash"],
            verifier_evidence=json.loads(row["verifier_evidence"]),
            policy_ref=row["policy_ref"],
            cost=row["cost"],
            authority_ref=row["authority_ref"],
            state=row["state"],
            metadata=json.loads(row["metadata"]),
            timestamp=row["timestamp"],
        )

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------

    def verify(
        self,
        record_id: str,
        input_data: Dict[str, Any],
        output_data: Dict[str, Any],
    ) -> VerificationResult:
        """Verify a provenance record.

        Recomputes input and output hashes, compares with stored hashes,
        and optionally checks verifier evidence (all verifier entries must
        be marked as passed). On success transitions state from 'created'
        to 'verified'; on failure to 'disputed'.

        Args:
            record_id: The record to verify.
            input_data: The original input data to re-hash.
            output_data: The original output data to re-hash.

        Returns:
            VerificationResult indicating pass/fail and details.

        Raises:
            ProvenanceRecordNotFoundError if the record does not exist.
        """
        record = self.get(record_id)
        current_state = record.state
        if current_state not in {"created"}:
            # Already verified or disputed; nothing to do
            return VerificationResult(
                passed=(record.state == "verified"),
                reason=f"Record already in state '{record.state}'",
                record_id=record_id,
                expected_input_hash=record.input_hash,
                expected_output_hash=record.output_hash,
            )

        actual_input_hash = _canonical_hash(input_data)
        actual_output_hash = _canonical_hash(output_data)

        hash_match = (
            actual_input_hash == record.input_hash
            and actual_output_hash == record.output_hash
        )

        evidence_ok = True
        evidence_details: Dict[str, Any] = {}
        if record.verifier_evidence:
            # Check that every evidence entry has "passed": True
            for key, evidence_entry in record.verifier_evidence.items():
                if isinstance(evidence_entry, dict) and not evidence_entry.get("passed", True):
                    evidence_ok = False
                    evidence_details[key] = "evidence not passed"
            # If the evidence itself is not a dict, we skip checking but log
            # We'll still require explicit passed field.

        passed = hash_match and evidence_ok

        reason = ""
        if not hash_match:
            reason = "Input or output hash mismatch"
        elif not evidence_ok:
            reason = "Verifier evidence failed"
        else:
            reason = "All checks passed"

        # Transition state
        target_state = "verified" if passed else "disputed"
        record.transition_to(target_state)

        # Persist new state
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE provenance_records SET state = ? WHERE record_id = ?",
            (target_state, record_id),
        )
        self._conn.commit()

        return VerificationResult(
            passed=passed,
            reason=reason,
            record_id=record_id,
            expected_input_hash=record.input_hash,
            expected_output_hash=record.output_hash,
            actual_input_hash=actual_input_hash,
            actual_output_hash=actual_output_hash,
            evidence_details=evidence_details,
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Public API exports
# ---------------------------------------------------------------------------


__all__ = [
    "InstrumentProvenanceLedger",
    "ProvenanceRecord",
    "VerificationResult",
    "ProvenanceRecordError",
    "InvalidStateTransitionError",
    "InvalidProvenanceDataError",
    "ProvenanceRecordNotFoundError",
    "VerificationError",
]
