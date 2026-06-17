"""
Dispute Process v2: evidence bundles, verifier witnesses, partial settlement, and appeal.

Extends the base dispute module with a richer state machine, evidence bundles,
verifier witness integration, partial settlement, and appeal support.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from agent_environment_lab.ai_native.dispute import DisputeOutcome
from agent_environment_lab.ai_native.proof_model import Proof, Witness, VerifierResult, Evidence
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DisputeProcessError(Exception):
    """Base exception for dispute process errors."""
    pass


class InvalidStateTransitionError(DisputeProcessError):
    """Raised when an invalid state transition is attempted."""
    pass


class EvidenceBundleError(DisputeProcessError):
    """Raised when evidence bundle operations fail."""
    pass


class PartialSettlementError(DisputeProcessError):
    """Raised when partial settlement operations fail."""
    pass


class AppealError(DisputeProcessError):
    """Raised when appeal operations fail."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class DisputeProcessState(Enum):
    """Possible states of a dispute process."""
    OPEN = "open"
    EVIDENCE_GATHERING = "evidence_gathering"
    VERIFIER_REVIEW = "verifier_review"
    RESOLUTION_PENDING = "resolution_pending"
    PARTIALLY_SETTLED = "partially_settled"
    RESOLVED = "resolved"
    APPEALED = "appealed"
    CLOSED = "closed"


class AppealState(Enum):
    """Possible states of an appeal."""
    PENDING = "pending"
    UNDER_REVIEW = "under_review"
    UPHELD = "upheld"
    OVERTURNED = "overturned"
    DISMISSED = "dismissed"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[DisputeProcessState, set[DisputeProcessState]] = {
    DisputeProcessState.OPEN: {DisputeProcessState.EVIDENCE_GATHERING, DisputeProcessState.CLOSED},
    DisputeProcessState.EVIDENCE_GATHERING: {DisputeProcessState.VERIFIER_REVIEW, DisputeProcessState.CLOSED},
    DisputeProcessState.VERIFIER_REVIEW: {DisputeProcessState.RESOLUTION_PENDING, DisputeProcessState.CLOSED},
    DisputeProcessState.RESOLUTION_PENDING: {DisputeProcessState.PARTIALLY_SETTLED, DisputeProcessState.RESOLVED, DisputeProcessState.APPEALED, DisputeProcessState.CLOSED},
    DisputeProcessState.PARTIALLY_SETTLED: {DisputeProcessState.RESOLVED, DisputeProcessState.APPEALED, DisputeProcessState.CLOSED},
    DisputeProcessState.RESOLVED: {DisputeProcessState.APPEALED, DisputeProcessState.CLOSED},
    DisputeProcessState.APPEALED: {DisputeProcessState.RESOLVED, DisputeProcessState.CLOSED},
    DisputeProcessState.CLOSED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class EvidenceBundle:
    """A bundle of evidence items for a dispute."""
    bundle_id: str = ""
    dispute_id: str = ""
    items: list[dict[str, Any]] = field(default_factory=list)
    submitted_by: str = ""
    submitted_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.bundle_id:
            self.bundle_id = str(uuid.uuid4())
        if not self.submitted_at:
            self.submitted_at = _now_iso()

    def add_item(self, evidence: Evidence) -> None:
        """Add an evidence item to the bundle."""
        self.items.append(asdict(evidence))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvidenceBundle:
        return cls(
            bundle_id=data.get("bundle_id", ""),
            dispute_id=data.get("dispute_id", ""),
            items=data.get("items", []),
            submitted_by=data.get("submitted_by", ""),
            submitted_at=data.get("submitted_at", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class VerifierWitness:
    """A verifier witness record for a dispute."""
    witness_id: str = ""
    dispute_id: str = ""
    verifier_id: str = ""
    verifier_name: str = ""
    result: Optional[dict[str, Any]] = None
    testimony: str = ""
    submitted_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.witness_id:
            self.witness_id = str(uuid.uuid4())
        if not self.submitted_at:
            self.submitted_at = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerifierWitness:
        return cls(
            witness_id=data.get("witness_id", ""),
            dispute_id=data.get("dispute_id", ""),
            verifier_id=data.get("verifier_id", ""),
            verifier_name=data.get("verifier_name", ""),
            result=data.get("result"),
            testimony=data.get("testimony", ""),
            submitted_at=data.get("submitted_at", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class PartialSettlement:
    """A partial settlement record for a dispute."""
    settlement_id: str = ""
    dispute_id: str = ""
    amount: float = 0.0
    currency: str = "FCT"
    recipient: str = ""
    reason: str = ""
    settled_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.settlement_id:
            self.settlement_id = str(uuid.uuid4())
        if not self.settled_at:
            self.settled_at = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PartialSettlement:
        return cls(
            settlement_id=data.get("settlement_id", ""),
            dispute_id=data.get("dispute_id", ""),
            amount=data.get("amount", 0.0),
            currency=data.get("currency", "FCT"),
            recipient=data.get("recipient", ""),
            reason=data.get("reason", ""),
            settled_at=data.get("settled_at", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class Appeal:
    """An appeal record for a dispute resolution."""
    appeal_id: str = ""
    dispute_id: str = ""
    appellant: str = ""
    reason: str = ""
    state: str = AppealState.PENDING.value
    evidence: list[dict[str, Any]] = field(default_factory=list)
    decision: str = ""
    decided_by: str = ""
    created_at: str = ""
    decided_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.appeal_id:
            self.appeal_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Appeal:
        return cls(
            appeal_id=data.get("appeal_id", ""),
            dispute_id=data.get("dispute_id", ""),
            appellant=data.get("appellant", ""),
            reason=data.get("reason", ""),
            state=data.get("state", AppealState.PENDING.value),
            evidence=data.get("evidence", []),
            decision=data.get("decision", ""),
            decided_by=data.get("decided_by", ""),
            created_at=data.get("created_at", ""),
            decided_at=data.get("decided_at", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class DisputeProcessRecord:
    """A full dispute process record with state machine."""
    dispute_id: str = ""
    ref: str = ""
    claimant: str = ""
    respondent: str = ""
    claim: str = ""
    state: str = DisputeProcessState.OPEN.value
    evidence_bundles: list[dict[str, Any]] = field(default_factory=list)
    verifier_witnesses: list[dict[str, Any]] = field(default_factory=list)
    partial_settlements: list[dict[str, Any]] = field(default_factory=list)
    appeals: list[dict[str, Any]] = field(default_factory=list)
    resolution: Optional[dict[str, Any]] = None
    outcome: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.dispute_id:
            self.dispute_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DisputeProcessRecord:
        return cls(
            dispute_id=data.get("dispute_id", ""),
            ref=data.get("ref", ""),
            claimant=data.get("claimant", ""),
            respondent=data.get("respondent", ""),
            claim=data.get("claim", ""),
            state=data.get("state", DisputeProcessState.OPEN.value),
            evidence_bundles=data.get("evidence_bundles", []),
            verifier_witnesses=data.get("verifier_witnesses", []),
            partial_settlements=data.get("partial_settlements", []),
            appeals=data.get("appeals", []),
            resolution=data.get("resolution"),
            outcome=data.get("outcome", ""),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# DisputeProcessEngine
# ---------------------------------------------------------------------------


class DisputeProcessEngine:
    """SQLite-backed dispute process engine with state machine, evidence bundles, verifier witnesses, partial settlement, and appeal support."""

    def __init__(self, db_path: str = ":memory:", verifier_mesh: Optional[VerifierMesh] = None):
        self._db_path = db_path
        self._verifier_mesh = verifier_mesh
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        cursor = self._conn.cursor()
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS dispute_process_records (
                dispute_id TEXT PRIMARY KEY,
                ref TEXT NOT NULL,
                claimant TEXT NOT NULL,
                respondent TEXT NOT NULL,
                claim TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'open',
                evidence_bundles TEXT NOT NULL DEFAULT '[]',
                verifier_witnesses TEXT NOT NULL DEFAULT '[]',
                partial_settlements TEXT NOT NULL DEFAULT '[]',
                appeals TEXT NOT NULL DEFAULT '[]',
                resolution TEXT,
                outcome TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            );
            CREATE TABLE IF NOT EXISTS dispute_process_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                dispute_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                data TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (dispute_id) REFERENCES dispute_process_records(dispute_id)
            );
            CREATE INDEX IF NOT EXISTS idx_dispute_process_events_dispute_id
                ON dispute_process_events(dispute_id);
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Core CRUD
    # ------------------------------------------------------------------

    def open_dispute(
        self,
        ref: str,
        claimant: str,
        respondent: str,
        claim: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> DisputeProcessRecord:
        """Open a new dispute process."""
        record = DisputeProcessRecord(
            ref=ref,
            claimant=claimant,
            respondent=respondent,
            claim=claim,
            metadata=metadata or {},
        )
        cursor = self._conn.cursor()
        cursor.execute(
            "INSERT INTO dispute_process_records "
            "(dispute_id, ref, claimant, respondent, claim, state, evidence_bundles, verifier_witnesses, "
            "partial_settlements, appeals, resolution, outcome, created_at, updated_at, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.dispute_id,
                record.ref,
                record.claimant,
                record.respondent,
                record.claim,
                record.state,
                json.dumps(record.evidence_bundles),
                json.dumps(record.verifier_witnesses),
                json.dumps(record.partial_settlements),
                json.dumps(record.appeals),
                None,
                record.outcome,
                record.created_at,
                record.updated_at,
                json.dumps(record.metadata),
            ),
        )
        self._conn.commit()
        self._append_event(record.dispute_id, "dispute.opened", {"ref": ref, "claimant": claimant, "respondent": respondent})
        return record

    def get_dispute(self, dispute_id: str) -> Optional[DisputeProcessRecord]:
        """Retrieve a dispute process record by ID."""
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM dispute_process_records WHERE dispute_id = ?", (dispute_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def require_dispute(self, dispute_id: str) -> DisputeProcessRecord:
        """Retrieve a dispute process record, raising KeyError if not found."""
        record = self.get_dispute(dispute_id)
        if record is None:
            raise KeyError(f"Dispute process record '{dispute_id}' not found")
        return record

    def list_disputes(self, state: Optional[str] = None) -> list[DisputeProcessRecord]:
        """List all dispute process records, optionally filtered by state."""
        cursor = self._conn.cursor()
        if state is not None:
            cursor.execute("SELECT * FROM dispute_process_records WHERE state = ? ORDER BY created_at", (state,))
        else:
            cursor.execute("SELECT * FROM dispute_process_records ORDER BY created_at")
        return [self._row_to_record(row) for row in cursor.fetchall()]

    def _row_to_record(self, row: sqlite3.Row) -> DisputeProcessRecord:
        return DisputeProcessRecord(
            dispute_id=row["dispute_id"],
            ref=row["ref"],
            claimant=row["claimant"],
            respondent=row["respondent"],
            claim=row["claim"],
            state=row["state"],
            evidence_bundles=json.loads(row["evidence_bundles"]),
            verifier_witnesses=json.loads(row["verifier_witnesses"]),
            partial_settlements=json.loads(row["partial_settlements"]),
            appeals=json.loads(row["appeals"]),
            resolution=json.loads(row["resolution"]) if row["resolution"] else None,
            outcome=row["outcome"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _update_record(self, record: DisputeProcessRecord) -> None:
        cursor = self._conn.cursor()
        cursor.execute(
            "UPDATE dispute_process_records SET "
            "state = ?, evidence_bundles = ?, verifier_witnesses = ?, partial_settlements = ?, "
            "appeals = ?, resolution = ?, outcome = ?, updated_at = ?, metadata = ? "
            "WHERE dispute_id = ?",
            (
                record.state,
                json.dumps(record.evidence_bundles),
                json.dumps(record.verifier_witnesses),
                json.dumps(record.partial_settlements),
                json.dumps(record.appeals),
                json.dumps(record.resolution) if record.resolution else None,
                record.outcome,
                _now_iso(),
                json.dumps(record.metadata),
                record.dispute_id,
            ),
        )
        self._conn.commit()

    def _append_event(self, dispute_id: str, event_type: str, data: dict[str, Any]) -> None:
        cursor = self._conn.cursor()
        cursor.execute(
            "INSERT INTO dispute_process_events (dispute_id, event_type, data, created_at) VALUES (?, ?, ?, ?)",
            (dispute_id, event_type, json.dumps(data), _now_iso()),
        )
        self._conn.commit()

    def get_events(self, dispute_id: str) -> list[dict[str, Any]]:
        """Retrieve all events for a dispute process."""
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT event_id, event_type, data, created_at FROM dispute_process_events WHERE dispute_id = ? ORDER BY event_id",
            (dispute_id,),
        )
        return [
            {
                "event_id": row["event_id"],
                "event_type": row["event_type"],
                "data": json.loads(row["data"]),
                "created_at": row["created_at"],
            }
            for row in cursor.fetchall()
        ]

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, dispute_id: str, new_state: DisputeProcessState, event_type: str, event_data: dict[str, Any]) -> DisputeProcessRecord:
        record = self.require_dispute(dispute_id)
        current = DisputeProcessState(record.state)
        if new_state not in _VALID_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition from {current.value} to {new_state.value}"
            )
        record.state = new_state.value
        record.updated_at = _now_iso()
        self._update_record(record)
        self._append_event(dispute_id, event_type, event_data)
        return record

    def start_evidence_gathering(self, dispute_id: str) -> DisputeProcessRecord:
        """Transition from OPEN to EVIDENCE_GATHERING."""
        return self._transition(dispute_id, DisputeProcessState.EVIDENCE_GATHERING, "dispute.evidence_gathering_started", {})

    def start_verifier_review(self, dispute_id: str) -> DisputeProcessRecord:
        """Transition from EVIDENCE_GATHERING to VERIFIER_REVIEW."""
        return self._transition(dispute_id, DisputeProcessState.VERIFIER_REVIEW, "dispute.verifier_review_started", {})

    def mark_resolution_pending(self, dispute_id: str) -> DisputeProcessRecord:
        """Transition from VERIFIER_REVIEW to RESOLUTION_PENDING."""
        return self._transition(dispute_id, DisputeProcessState.RESOLUTION_PENDING, "dispute.resolution_pending", {})

    def resolve_dispute(
        self,
        dispute_id: str,
        outcome: str,
        reason: str,
        release_to: Optional[str] = None,
    ) -> DisputeProcessRecord:
        """Resolve a dispute with a final outcome."""
        record = self.require_dispute(dispute_id)
        current = DisputeProcessState(record.state)
        if current not in (DisputeProcessState.RESOLUTION_PENDING, DisputeProcessState.PARTIALLY_SETTLED, DisputeProcessState.APPEALED):
            raise InvalidStateTransitionError(
                f"Cannot resolve from state {current.value}"
            )
        if outcome not in [o.value for o in DisputeOutcome]:
            raise ValueError(f"Invalid outcome: {outcome}")
        record.state = DisputeProcessState.RESOLVED.value
        record.outcome = outcome
        record.resolution = {
            "outcome": outcome,
            "reason": reason,
            "release_to": release_to,
            "resolved_at": _now_iso(),
        }
        record.updated_at = _now_iso()
        self._update_record(record)
        self._append_event(dispute_id, "dispute.resolved", {"outcome": outcome, "reason": reason})
        return record

    def close_dispute(self, dispute_id: str) -> DisputeProcessRecord:
        """Transition any non-CLOSED state to CLOSED."""
        record = self.require_dispute(dispute_id)
        current = DisputeProcessState(record.state)
        if current == DisputeProcessState.CLOSED:
            raise InvalidStateTransitionError("Dispute is already closed")
        record.state = DisputeProcessState.CLOSED.value
        record.updated_at = _now_iso()
        self._update_record(record)
        self._append_event(dispute_id, "dispute.closed", {})
        return record

    # ------------------------------------------------------------------
    # Evidence bundles
    # ------------------------------------------------------------------

    def submit_evidence_bundle(
        self,
        dispute_id: str,
        submitted_by: str,
        items: Optional[list[Evidence]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> EvidenceBundle:
        """Submit an evidence bundle for a dispute."""
        record = self.require_dispute(dispute_id)
        current = DisputeProcessState(record.state)
        if current not in (DisputeProcessState.OPEN, DisputeProcessState.EVIDENCE_GATHERING, DisputeProcessState.VERIFIER_REVIEW):
            raise EvidenceBundleError(f"Cannot submit evidence in state {current.value}")

        bundle = EvidenceBundle(
            dispute_id=dispute_id,
            submitted_by=submitted_by,
            metadata=metadata or {},
        )
        if items:
            for item in items:
                bundle.add_item(item)

        record.evidence_bundles.append(bundle.to_dict())
        record.updated_at = _now_iso()
        self._update_record(record)
        self._append_event(dispute_id, "evidence_bundle.submitted", {
            "bundle_id": bundle.bundle_id,
            "submitted_by": submitted_by,
            "item_count": len(bundle.items),
        })
        return bundle

    def get_evidence_bundles(self, dispute_id: str) -> list[EvidenceBundle]:
        """Retrieve all evidence bundles for a dispute."""
        record = self.require_dispute(dispute_id)
        return [EvidenceBundle.from_dict(b) for b in record.evidence_bundles]

    # ------------------------------------------------------------------
    # Verifier witnesses
    # ------------------------------------------------------------------

    def add_verifier_witness(
        self,
        dispute_id: str,
        verifier_id: str,
        testimony: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> VerifierWitness:
        """Add a verifier witness to a dispute.

        If a VerifierMesh is available, runs the verifier and includes the result.
        """
        record = self.require_dispute(dispute_id)
        current = DisputeProcessState(record.state)
        if current not in (DisputeProcessState.EVIDENCE_GATHERING, DisputeProcessState.VERIFIER_REVIEW):
            raise EvidenceBundleError(f"Cannot add verifier witness in state {current.value}")

        verifier_name = ""
        result = None
        if self._verifier_mesh is not None:
            try:
                verifier_spec = self._verifier_mesh.require(verifier_id)
                verifier_name = verifier_spec.name
                run = self._verifier_mesh.run(verifier_id)
                result = {
                    "run_id": run.run_id,
                    "passed": run.passed,
                    "stdout": run.stdout,
                    "stderr": run.stderr,
                    "returncode": run.returncode,
                    "duration": run.duration,
                }
            except KeyError:
                pass  # Verifier not found; proceed without result

        witness = VerifierWitness(
            dispute_id=dispute_id,
            verifier_id=verifier_id,
            verifier_name=verifier_name,
            result=result,
            testimony=testimony,
            metadata=metadata or {},
        )

        record.verifier_witnesses.append(witness.to_dict())
        record.updated_at = _now_iso()
        self._update_record(record)
        self._append_event(dispute_id, "verifier_witness.added", {
            "witness_id": witness.witness_id,
            "verifier_id": verifier_id,
            "verifier_name": verifier_name,
            "passed": result["passed"] if result else None,
        })
        return witness

    def get_verifier_witnesses(self, dispute_id: str) -> list[VerifierWitness]:
        """Retrieve all verifier witnesses for a dispute."""
        record = self.require_dispute(dispute_id)
        return [VerifierWitness.from_dict(w) for w in record.verifier_witnesses]

    # ------------------------------------------------------------------
    # Partial settlement
    # ------------------------------------------------------------------

    def add_partial_settlement(
        self,
        dispute_id: str,
        amount: float,
        currency: str = "FCT",
        recipient: str = "",
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> PartialSettlement:
        """Add a partial settlement to a dispute.

        Transitions the dispute to PARTIALLY_SETTLED if not already.
        """
        record = self.require_dispute(dispute_id)
        current = DisputeProcessState(record.state)
        if current not in (DisputeProcessState.RESOLUTION_PENDING, DisputeProcessState.PARTIALLY_SETTLED):
            raise PartialSettlementError(f"Cannot add partial settlement in state {current.value}")

        if amount <= 0:
            raise PartialSettlementError("Amount must be positive")

        settlement = PartialSettlement(
            dispute_id=dispute_id,
            amount=amount,
            currency=currency,
            recipient=recipient,
            reason=reason,
            metadata=metadata or {},
        )

        record.partial_settlements.append(settlement.to_dict())
        if current != DisputeProcessState.PARTIALLY_SETTLED:
            record.state = DisputeProcessState.PARTIALLY_SETTLED.value
        record.updated_at = _now_iso()
        self._update_record(record)
        self._append_event(dispute_id, "partial_settlement.added", {
            "settlement_id": settlement.settlement_id,
            "amount": amount,
            "currency": currency,
            "recipient": recipient,
        })
        return settlement

    def get_partial_settlements(self, dispute_id: str) -> list[PartialSettlement]:
        """Retrieve all partial settlements for a dispute."""
        record = self.require_dispute(dispute_id)
        return [PartialSettlement.from_dict(s) for s in record.partial_settlements]

    def total_settled_amount(self, dispute_id: str) -> float:
        """Calculate the total amount settled for a dispute."""
        settlements = self.get_partial_settlements(dispute_id)
        return sum(s.amount for s in settlements)

    # ------------------------------------------------------------------
    # Appeal
    # ------------------------------------------------------------------

    def file_appeal(
        self,
        dispute_id: str,
        appellant: str,
        reason: str,
        evidence: Optional[list[Evidence]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Appeal:
        """File an appeal against a dispute resolution.

        Transitions the dispute to APPEALED state.
        """
        record = self.require_dispute(dispute_id)
        current = DisputeProcessState(record.state)
        if current not in (DisputeProcessState.RESOLUTION_PENDING, DisputeProcessState.PARTIALLY_SETTLED, DisputeProcessState.RESOLVED):
            raise AppealError(f"Cannot file appeal in state {current.value}")

        appeal = Appeal(
            dispute_id=dispute_id,
            appellant=appellant,
            reason=reason,
            metadata=metadata or {},
        )
        if evidence:
            for e in evidence:
                appeal.evidence.append(asdict(e))

        record.appeals.append(appeal.to_dict())
        record.state = DisputeProcessState.APPEALED.value
        record.updated_at = _now_iso()
        self._update_record(record)
        self._append_event(dispute_id, "appeal.filed", {
            "appeal_id": appeal.appeal_id,
            "appellant": appellant,
            "reason": reason,
        })
        return appeal

    def decide_appeal(
        self,
        dispute_id: str,
        appeal_id: str,
        decision: str,
        decided_by: str,
    ) -> Appeal:
        """Decide an appeal.

        Args:
            dispute_id: The dispute ID.
            appeal_id: The appeal ID to decide.
            decision: One of 'upheld', 'overturned', 'dismissed'.
            decided_by: The entity making the decision.

        Returns:
            The updated Appeal.

        Raises:
            AppealError: If the appeal is not found or decision is invalid.
        """
        if decision not in [s.value for s in AppealState if s != AppealState.PENDING and s != AppealState.UNDER_REVIEW]:
            raise AppealError(f"Invalid appeal decision: {decision}")

        record = self.require_dispute(dispute_id)
        if DisputeProcessState(record.state) != DisputeProcessState.APPEALED:
            raise AppealError(f"Cannot decide appeal in state {record.state}")

        # Find the appeal
        appeal_dict = None
        for a in record.appeals:
            if a.get("appeal_id") == appeal_id:
                appeal_dict = a
                break
        if appeal_dict is None:
            raise AppealError(f"Appeal '{appeal_id}' not found in dispute '{dispute_id}'")

        appeal = Appeal.from_dict(appeal_dict)
        if AppealState(appeal.state) not in (AppealState.PENDING, AppealState.UNDER_REVIEW):
            raise AppealError(f"Appeal is already in state {appeal.state}")

        appeal.state = decision
        appeal.decision = decision
        appeal.decided_by = decided_by
        appeal.decided_at = _now_iso()

        # Update the appeal in the list
        for i, a in enumerate(record.appeals):
            if a.get("appeal_id") == appeal_id:
                record.appeals[i] = appeal.to_dict()
                break

        record.updated_at = _now_iso()
        self._update_record(record)
        self._append_event(dispute_id, "appeal.decided", {
            "appeal_id": appeal_id,
            "decision": decision,
            "decided_by": decided_by,
        })
        return appeal

    def get_appeals(self, dispute_id: str) -> list[Appeal]:
        """Retrieve all appeals for a dispute."""
        record = self.require_dispute(dispute_id)
        return [Appeal.from_dict(a) for a in record.appeals]

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
