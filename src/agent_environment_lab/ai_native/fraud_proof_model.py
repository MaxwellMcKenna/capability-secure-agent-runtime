"""
Fraud proof model: contradictory evidence, forged claims, invalid proofs,
collusion, and challenge windows.

A narrow module for the AI-native substrate that models fraud suspicion,
investigation, challenge windows, and resolution with explicit state
transitions.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class FraudProofModelError(Exception):
    """Base exception for fraud proof model errors."""
    pass


class InvalidFraudStateTransitionError(FraudProofModelError):
    """Raised when an invalid state transition is attempted."""
    pass


class FraudClaimNotFoundError(FraudProofModelError):
    """Raised when a fraud claim is not found."""
    pass


class ChallengeWindowNotFoundError(FraudProofModelError):
    """Raised when a challenge window is not found."""
    pass


class ChallengeWindowExpiredError(FraudProofModelError):
    """Raised when a challenge is attempted on an expired window."""
    pass


class DuplicateFraudClaimError(FraudProofModelError):
    """Raised when a duplicate fraud claim is reported."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class FraudClaimState(Enum):
    REPORTED = "reported"
    INVESTIGATING = "investigating"
    CONFIRMED = "confirmed"
    DISMISSED = "dismissed"
    APPEALED = "appealed"
    RESOLVED = "resolved"


class EvidenceType(Enum):
    CONTRADICTORY = "contradictory"
    FORGED = "forged"
    INVALID = "invalid"
    COLLUSION = "collusion"


class ChallengeWindowStatus(Enum):
    OPEN = "open"
    CLOSED = "closed"
    CHALLENGED = "challenged"


class ChallengeOutcome(Enum):
    PENDING = "pending"
    UPHELD = "upheld"
    DISMISSED = "dismissed"


# ---------------------------------------------------------------------------
# Valid transitions
# ---------------------------------------------------------------------------

_VALID_CLAIM_TRANSITIONS: dict[FraudClaimState, set[FraudClaimState]] = {
    FraudClaimState.REPORTED: {FraudClaimState.INVESTIGATING, FraudClaimState.DISMISSED},
    FraudClaimState.INVESTIGATING: {FraudClaimState.CONFIRMED, FraudClaimState.DISMISSED},
    FraudClaimState.CONFIRMED: {FraudClaimState.APPEALED, FraudClaimState.RESOLVED},
    FraudClaimState.DISMISSED: {FraudClaimState.APPEALED, FraudClaimState.RESOLVED},
    FraudClaimState.APPEALED: {FraudClaimState.CONFIRMED, FraudClaimState.DISMISSED, FraudClaimState.RESOLVED},
    FraudClaimState.RESOLVED: set(),
}

_VALID_CHALLENGE_OUTCOMES: dict[ChallengeOutcome, set[ChallengeOutcome]] = {
    ChallengeOutcome.PENDING: {ChallengeOutcome.UPHELD, ChallengeOutcome.DISMISSED},
    ChallengeOutcome.UPHELD: set(),
    ChallengeOutcome.DISMISSED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class FraudClaim:
    """A claim that a proof or evidence is fraudulent."""
    claim_id: str = ""
    description: str = ""
    target_proof_id: str = ""
    target_attestation_id: str = ""
    state: str = FraudClaimState.REPORTED.value
    evidence_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.claim_id:
            self.claim_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class FraudEvidence:
    """Evidence supporting or refuting a fraud claim."""
    evidence_id: str = ""
    claim_id: str = ""
    evidence_type: str = EvidenceType.CONTRADICTORY.value
    description: str = ""
    proof_ref_a: str = ""  # For contradictory evidence: first proof ref
    proof_ref_b: str = ""  # For contradictory evidence: second proof ref
    forged_details: dict[str, Any] = field(default_factory=dict)
    invalid_details: dict[str, Any] = field(default_factory=dict)
    collusion_details: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_id:
            self.evidence_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class ChallengeWindow:
    """A time window during which a proof can be challenged."""
    window_id: str = ""
    target_proof_id: str = ""
    start_at: str = ""
    end_at: str = ""
    status: str = ChallengeWindowStatus.OPEN.value
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.window_id:
            self.window_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class Challenge:
    """A specific challenge to a proof within a challenge window."""
    challenge_id: str = ""
    window_id: str = ""
    challenger_ref: str = ""
    reason: str = ""
    outcome: str = ChallengeOutcome.PENDING.value
    evidence_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.challenge_id:
            self.challenge_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


# ---------------------------------------------------------------------------
# FraudProofModel (SQLite-backed)
# ---------------------------------------------------------------------------


class FraudProofModel:
    """
    Manages fraud claims, evidence, contradiction detection, challenge windows,
    and challenge outcomes. Stores state in SQLite for inspection and replay.

    Requires explicit policy/capability/proof inputs where external authority
    or cross-peer communication is involved.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cursor = self._conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS fraud_claims (
                claim_id TEXT PRIMARY KEY,
                description TEXT NOT NULL,
                target_proof_id TEXT NOT NULL DEFAULT '',
                target_attestation_id TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL,
                evidence_ids TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                schema_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS fraud_evidence (
                evidence_id TEXT PRIMARY KEY,
                claim_id TEXT NOT NULL,
                evidence_type TEXT NOT NULL,
                description TEXT NOT NULL,
                proof_ref_a TEXT NOT NULL DEFAULT '',
                proof_ref_b TEXT NOT NULL DEFAULT '',
                forged_details TEXT NOT NULL DEFAULT '{}',
                invalid_details TEXT NOT NULL DEFAULT '{}',
                collusion_details TEXT NOT NULL DEFAULT '{}',
                metadata TEXT NOT NULL DEFAULT '{}',
                schema_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (claim_id) REFERENCES fraud_claims(claim_id)
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS challenge_windows (
                window_id TEXT PRIMARY KEY,
                target_proof_id TEXT NOT NULL,
                start_at TEXT NOT NULL,
                end_at TEXT NOT NULL,
                status TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                schema_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS challenges (
                challenge_id TEXT PRIMARY KEY,
                window_id TEXT NOT NULL,
                challenger_ref TEXT NOT NULL,
                reason TEXT NOT NULL,
                outcome TEXT NOT NULL,
                evidence_ids TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                schema_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (window_id) REFERENCES challenge_windows(window_id)
            )
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Fraud claims
    # ------------------------------------------------------------------

    def report_claim(
        self,
        description: str,
        target_proof_id: str = "",
        target_attestation_id: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> FraudClaim:
        """Report a new fraud claim."""
        claim = FraudClaim(
            description=description,
            target_proof_id=target_proof_id,
            target_attestation_id=target_attestation_id,
            metadata=metadata or {},
        )
        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO fraud_claims
               (claim_id, description, target_proof_id, target_attestation_id, state,
                evidence_ids, metadata, schema_version, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                claim.claim_id,
                claim.description,
                claim.target_proof_id,
                claim.target_attestation_id,
                claim.state,
                json.dumps(claim.evidence_ids),
                json.dumps(claim.metadata, sort_keys=True),
                claim.schema_version,
                claim.created_at,
                claim.updated_at,
            ),
        )
        self._conn.commit()
        return claim

    def get_claim(self, claim_id: str) -> FraudClaim | None:
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM fraud_claims WHERE claim_id = ?", (claim_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_claim(row)

    def require_claim(self, claim_id: str) -> FraudClaim:
        claim = self.get_claim(claim_id)
        if claim is None:
            raise FraudClaimNotFoundError(f"Claim '{claim_id}' not found")
        return claim

    def _row_to_claim(self, row: sqlite3.Row) -> FraudClaim:
        return FraudClaim(
            claim_id=row["claim_id"],
            description=row["description"],
            target_proof_id=row["target_proof_id"],
            target_attestation_id=row["target_attestation_id"],
            state=row["state"],
            evidence_ids=json.loads(row["evidence_ids"]),
            metadata=json.loads(row["metadata"]),
            schema_version=row["schema_version"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _transition_claim(
        self, claim_id: str, new_state: FraudClaimState
    ) -> FraudClaim:
        claim = self.require_claim(claim_id)
        current = FraudClaimState(claim.state)
        if new_state not in _VALID_CLAIM_TRANSITIONS.get(current, set()):
            raise InvalidFraudStateTransitionError(
                f"Cannot transition claim from {current.value} to {new_state.value}"
            )
        now = _now_iso()
        cursor = self._conn.cursor()
        cursor.execute(
            "UPDATE fraud_claims SET state = ?, updated_at = ? WHERE claim_id = ?",
            (new_state.value, now, claim_id),
        )
        self._conn.commit()
        claim.state = new_state.value
        claim.updated_at = now
        return claim

    def start_investigation(self, claim_id: str) -> FraudClaim:
        return self._transition_claim(claim_id, FraudClaimState.INVESTIGATING)

    def confirm_claim(self, claim_id: str) -> FraudClaim:
        return self._transition_claim(claim_id, FraudClaimState.CONFIRMED)

    def dismiss_claim(self, claim_id: str) -> FraudClaim:
        return self._transition_claim(claim_id, FraudClaimState.DISMISSED)

    def appeal_claim(self, claim_id: str) -> FraudClaim:
        return self._transition_claim(claim_id, FraudClaimState.APPEALED)

    def resolve_claim(self, claim_id: str) -> FraudClaim:
        return self._transition_claim(claim_id, FraudClaimState.RESOLVED)

    # ------------------------------------------------------------------
    # Fraud evidence
    # ------------------------------------------------------------------

    def add_evidence(
        self,
        claim_id: str,
        evidence_type: str,
        description: str,
        *,
        proof_ref_a: str = "",
        proof_ref_b: str = "",
        forged_details: Optional[dict[str, Any]] = None,
        invalid_details: Optional[dict[str, Any]] = None,
        collusion_details: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> FraudEvidence:
        claim = self.require_claim(claim_id)
        evidence = FraudEvidence(
            claim_id=claim_id,
            evidence_type=evidence_type,
            description=description,
            proof_ref_a=proof_ref_a,
            proof_ref_b=proof_ref_b,
            forged_details=forged_details or {},
            invalid_details=invalid_details or {},
            collusion_details=collusion_details or {},
            metadata=metadata or {},
        )
        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO fraud_evidence
               (evidence_id, claim_id, evidence_type, description,
                proof_ref_a, proof_ref_b, forged_details, invalid_details,
                collusion_details, metadata, schema_version, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                evidence.evidence_id,
                evidence.claim_id,
                evidence.evidence_type,
                evidence.description,
                evidence.proof_ref_a,
                evidence.proof_ref_b,
                json.dumps(evidence.forged_details, sort_keys=True),
                json.dumps(evidence.invalid_details, sort_keys=True),
                json.dumps(evidence.collusion_details, sort_keys=True),
                json.dumps(evidence.metadata, sort_keys=True),
                evidence.schema_version,
                evidence.created_at,
            ),
        )
        # Update claim evidence_ids
        claim.evidence_ids.append(evidence.evidence_id)
        cursor.execute(
            "UPDATE fraud_claims SET evidence_ids = ?, updated_at = ? WHERE claim_id = ?",
            (json.dumps(claim.evidence_ids), _now_iso(), claim_id),
        )
        self._conn.commit()
        return evidence

    def get_evidence(self, evidence_id: str) -> FraudEvidence | None:
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM fraud_evidence WHERE evidence_id = ?", (evidence_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_evidence(row)

    def _row_to_evidence(self, row: sqlite3.Row) -> FraudEvidence:
        return FraudEvidence(
            evidence_id=row["evidence_id"],
            claim_id=row["claim_id"],
            evidence_type=row["evidence_type"],
            description=row["description"],
            proof_ref_a=row["proof_ref_a"],
            proof_ref_b=row["proof_ref_b"],
            forged_details=json.loads(row["forged_details"]),
            invalid_details=json.loads(row["invalid_details"]),
            collusion_details=json.loads(row["collusion_details"]),
            metadata=json.loads(row["metadata"]),
            schema_version=row["schema_version"],
            created_at=row["created_at"],
        )

    def list_evidence_for_claim(self, claim_id: str) -> list[FraudEvidence]:
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM fraud_evidence WHERE claim_id = ? ORDER BY created_at",
            (claim_id,),
        )
        return [self._row_to_evidence(row) for row in cursor.fetchall()]

    # ------------------------------------------------------------------
    # Challenge windows
    # ------------------------------------------------------------------

    def open_challenge_window(
        self,
        target_proof_id: str,
        start_at: str,
        end_at: str,
        metadata: Optional[dict[str, Any]] = None,
    ) -> ChallengeWindow:
        window = ChallengeWindow(
            target_proof_id=target_proof_id,
            start_at=start_at,
            end_at=end_at,
            status=ChallengeWindowStatus.OPEN.value,
            metadata=metadata or {},
        )
        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO challenge_windows
               (window_id, target_proof_id, start_at, end_at, status,
                metadata, schema_version, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                window.window_id,
                window.target_proof_id,
                window.start_at,
                window.end_at,
                window.status,
                json.dumps(window.metadata, sort_keys=True),
                window.schema_version,
                window.created_at,
            ),
        )
        self._conn.commit()
        return window

    def get_window(self, window_id: str) -> ChallengeWindow | None:
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM challenge_windows WHERE window_id = ?", (window_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_window(row)

    def require_window(self, window_id: str) -> ChallengeWindow:
        window = self.get_window(window_id)
        if window is None:
            raise ChallengeWindowNotFoundError(f"Window '{window_id}' not found")
        return window

    def _row_to_window(self, row: sqlite3.Row) -> ChallengeWindow:
        return ChallengeWindow(
            window_id=row["window_id"],
            target_proof_id=row["target_proof_id"],
            start_at=row["start_at"],
            end_at=row["end_at"],
            status=row["status"],
            metadata=json.loads(row["metadata"]),
            schema_version=row["schema_version"],
            created_at=row["created_at"],
        )

    def close_window(self, window_id: str) -> ChallengeWindow:
        window = self.require_window(window_id)
        if window.status != ChallengeWindowStatus.OPEN.value:
            raise InvalidFraudStateTransitionError(
                f"Window '{window_id}' is not open"
            )
        cursor = self._conn.cursor()
        cursor.execute(
            "UPDATE challenge_windows SET status = ? WHERE window_id = ?",
            (ChallengeWindowStatus.CLOSED.value, window_id),
        )
        self._conn.commit()
        window.status = ChallengeWindowStatus.CLOSED.value
        return window

    def _window_is_open(self, window_id: str) -> bool:
        window = self.get_window(window_id)
        if window is None:
            return False
        if window.status != ChallengeWindowStatus.OPEN.value:
            return False
        # simple time check with ISO strings
        now = _now_iso()
        if window.start_at and now < window.start_at:
            return False
        if window.end_at and now > window.end_at:
            return False
        return True

    # ------------------------------------------------------------------
    # Challenges
    # ------------------------------------------------------------------

    def file_challenge(
        self,
        window_id: str,
        challenger_ref: str,
        reason: str,
        evidence_ids: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Challenge:
        """File a challenge against a proof within an open challenge window.

        Raises:
            ChallengeWindowExpiredError if the window is not open or has expired.
        """
        if not self._window_is_open(window_id):
            raise ChallengeWindowExpiredError(
                f"Challenge window '{window_id}' is not open or has expired"
            )
        challenge = Challenge(
            window_id=window_id,
            challenger_ref=challenger_ref,
            reason=reason,
            evidence_ids=evidence_ids or [],
            metadata=metadata or {},
        )
        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT INTO challenges
               (challenge_id, window_id, challenger_ref, reason, outcome,
                evidence_ids, metadata, schema_version, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                challenge.challenge_id,
                challenge.window_id,
                challenge.challenger_ref,
                challenge.reason,
                challenge.outcome,
                json.dumps(challenge.evidence_ids),
                json.dumps(challenge.metadata, sort_keys=True),
                challenge.schema_version,
                challenge.created_at,
                challenge.updated_at,
            ),
        )
        # mark window as challenged
        cursor.execute(
            "UPDATE challenge_windows SET status = ? WHERE window_id = ?",
            (ChallengeWindowStatus.CHALLENGED.value, window_id),
        )
        self._conn.commit()
        return challenge

    def _require_challenge(self, challenge_id: str) -> Challenge:
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM challenges WHERE challenge_id = ?", (challenge_id,))
        row = cursor.fetchone()
        if row is None:
            raise FraudClaimNotFoundError(f"Challenge '{challenge_id}' not found")
        return self._row_to_challenge(row)

    def _row_to_challenge(self, row: sqlite3.Row) -> Challenge:
        return Challenge(
            challenge_id=row["challenge_id"],
            window_id=row["window_id"],
            challenger_ref=row["challenger_ref"],
            reason=row["reason"],
            outcome=row["outcome"],
            evidence_ids=json.loads(row["evidence_ids"]),
            metadata=json.loads(row["metadata"]),
            schema_version=row["schema_version"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def resolve_challenge(
        self,
        challenge_id: str,
        outcome: str,
    ) -> Challenge:
        challenge = self._require_challenge(challenge_id)
        current = ChallengeOutcome(challenge.outcome)
        new_outcome = ChallengeOutcome(outcome)
        if new_outcome not in _VALID_CHALLENGE_OUTCOMES.get(current, set()):
            raise InvalidFraudStateTransitionError(
                f"Cannot transition challenge outcome from {current.value} to {new_outcome.value}"
            )
        if new_outcome == ChallengeOutcome.UPHELD and outcome != ChallengeOutcome.UPHELD.value:
            pass  # Will use outcome parameter directly
        now = _now_iso()
        cursor = self._conn.cursor()
        cursor.execute(
            "UPDATE challenges SET outcome = ?, updated_at = ? WHERE challenge_id = ?",
            (new_outcome.value, now, challenge_id),
        )
        self._conn.commit()
        challenge.outcome = new_outcome.value
        challenge.updated_at = now
        return challenge

    def get_challenge(self, challenge_id: str) -> Challenge | None:
        cursor = self._conn.cursor()
        cursor.execute("SELECT * FROM challenges WHERE challenge_id = ?", (challenge_id,))
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_challenge(row)

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def claim_to_dict(claim: FraudClaim) -> dict[str, Any]:
        return asdict(claim)

    @staticmethod
    def claim_from_dict(data: dict[str, Any]) -> FraudClaim:
        return FraudClaim(
            claim_id=data.get("claim_id", ""),
            description=data.get("description", ""),
            target_proof_id=data.get("target_proof_id", ""),
            target_attestation_id=data.get("target_attestation_id", ""),
            state=data.get("state", FraudClaimState.REPORTED.value),
            evidence_ids=data.get("evidence_ids", []),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    @staticmethod
    def evidence_to_dict(evidence: FraudEvidence) -> dict[str, Any]:
        return asdict(evidence)

    @staticmethod
    def evidence_from_dict(data: dict[str, Any]) -> FraudEvidence:
        return FraudEvidence(
            evidence_id=data.get("evidence_id", ""),
            claim_id=data.get("claim_id", ""),
            evidence_type=data.get("evidence_type", EvidenceType.CONTRADICTORY.value),
            description=data.get("description", ""),
            proof_ref_a=data.get("proof_ref_a", ""),
            proof_ref_b=data.get("proof_ref_b", ""),
            forged_details=data.get("forged_details", {}),
            invalid_details=data.get("invalid_details", {}),
            collusion_details=data.get("collusion_details", {}),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
        )

    @staticmethod
    def window_to_dict(window: ChallengeWindow) -> dict[str, Any]:
        return asdict(window)

    @staticmethod
    def window_from_dict(data: dict[str, Any]) -> ChallengeWindow:
        return ChallengeWindow(
            window_id=data.get("window_id", ""),
            target_proof_id=data.get("target_proof_id", ""),
            start_at=data.get("start_at", ""),
            end_at=data.get("end_at", ""),
            status=data.get("status", ChallengeWindowStatus.OPEN.value),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
        )

    @staticmethod
    def challenge_to_dict(challenge: Challenge) -> dict[str, Any]:
        return asdict(challenge)

    @staticmethod
    def challenge_from_dict(data: dict[str, Any]) -> Challenge:
        return Challenge(
            challenge_id=data.get("challenge_id", ""),
            window_id=data.get("window_id", ""),
            challenger_ref=data.get("challenger_ref", ""),
            reason=data.get("reason", ""),
            outcome=data.get("outcome", ChallengeOutcome.PENDING.value),
            evidence_ids=data.get("evidence_ids", []),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())
