"""
Dispute records and simple verifier-backed resolution.

Provides dataclasses for dispute cases and resolutions, and an SQLite-backed
DisputeResolver for managing the lifecycle of disputes.
"""

import ast
import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Optional


class DisputeOutcome(Enum):
    """Possible outcomes for a dispute resolution."""
    CLAIMANT_WINS = "claimant_wins"
    RESPONDENT_WINS = "respondent_wins"
    SPLIT = "split"
    UNRESOLVED = "unresolved"


@dataclass
class DisputeCase:
    """A dispute case record."""
    case_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    ref: str = ""
    claimant: str = ""
    respondent: str = ""
    claim: str = ""
    evidence: list = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    resolved: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DisputeResolution:
    """A resolution record for a dispute case."""
    resolution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    case_id: str = ""
    outcome: str = ""
    reason: str = ""
    release_to: Optional[str] = None
    resolved_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return asdict(self)


def _loads_evidence(raw: str) -> list:
    """Load stored evidence without evaluating executable Python."""
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = ast.literal_eval(raw)
    if not isinstance(parsed, list):
        raise ValueError("Dispute evidence must be a list")
    return parsed


def _dumps_evidence(evidence: list) -> str:
    return json.dumps(evidence, sort_keys=True)


class DisputeResolver:
    """SQLite-backed dispute resolver.

    Manages dispute cases and their resolutions.
    """

    def __init__(self, db_path: str = ":memory:"):
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        cursor = self._conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS dispute_cases (
                case_id TEXT PRIMARY KEY,
                ref TEXT NOT NULL,
                claimant TEXT NOT NULL,
                respondent TEXT NOT NULL,
                claim TEXT NOT NULL,
                evidence TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                resolved INTEGER NOT NULL DEFAULT 0
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS dispute_resolutions (
                resolution_id TEXT PRIMARY KEY,
                case_id TEXT NOT NULL,
                outcome TEXT NOT NULL,
                reason TEXT NOT NULL,
                release_to TEXT,
                resolved_at TEXT NOT NULL,
                FOREIGN KEY (case_id) REFERENCES dispute_cases(case_id)
            )
        """)
        self._conn.commit()

    def open_case(
        self,
        ref: str,
        claimant: str,
        respondent: str,
        claim: str,
        evidence: Optional[list] = None,
    ) -> DisputeCase:
        """Open a new dispute case.

        Args:
            ref: Reference identifier for the dispute.
            claimant: The party bringing the claim.
            respondent: The party responding to the claim.
            claim: Description of the claim.
            evidence: Optional list of evidence items.

        Returns:
            The newly created DisputeCase.
        """
        case = DisputeCase(
            ref=ref,
            claimant=claimant,
            respondent=respondent,
            claim=claim,
            evidence=evidence or [],
        )
        cursor = self._conn.cursor()
        cursor.execute(
            "INSERT INTO dispute_cases (case_id, ref, claimant, respondent, claim, evidence, created_at, resolved) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                case.case_id,
                case.ref,
                case.claimant,
                case.respondent,
                case.claim,
                _dumps_evidence(case.evidence),
                case.created_at,
                0,
            ),
        )
        self._conn.commit()
        return case

    def add_evidence(self, case_id: str, evidence_item: str) -> None:
        """Add an evidence item to an existing case.

        Args:
            case_id: The ID of the case.
            evidence_item: The evidence string to add.

        Raises:
            ValueError: If the case does not exist or is already resolved.
        """
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT evidence, resolved FROM dispute_cases WHERE case_id = ?",
            (case_id,),
        )
        row = cursor.fetchone()
        if row is None:
            raise ValueError(f"Case {case_id} not found")
        if row["resolved"]:
            raise ValueError(f"Case {case_id} is already resolved")
        evidence_list = _loads_evidence(row["evidence"])
        evidence_list.append(evidence_item)
        cursor.execute(
            "UPDATE dispute_cases SET evidence = ? WHERE case_id = ?",
            (_dumps_evidence(evidence_list), case_id),
        )
        self._conn.commit()

    def resolve(
        self,
        case_id: str,
        outcome: str,
        reason: str,
        release_to: Optional[str] = None,
    ) -> DisputeResolution:
        """Resolve a dispute case.

        Args:
            case_id: The ID of the case to resolve.
            outcome: One of 'claimant_wins', 'respondent_wins', 'split', 'unresolved'.
            reason: Explanation for the resolution.
            release_to: Optional party to release assets to.

        Returns:
            The created DisputeResolution.

        Raises:
            ValueError: If the case does not exist or is already resolved.
        """
        if outcome not in [o.value for o in DisputeOutcome]:
            raise ValueError(f"Invalid outcome: {outcome}")

        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT resolved FROM dispute_cases WHERE case_id = ?",
            (case_id,),
        )
        row = cursor.fetchone()
        if row is None:
            raise ValueError(f"Case {case_id} not found")
        if row["resolved"]:
            raise ValueError(f"Case {case_id} is already resolved")

        resolution = DisputeResolution(
            case_id=case_id,
            outcome=outcome,
            reason=reason,
            release_to=release_to,
        )
        cursor.execute(
            "INSERT INTO dispute_resolutions (resolution_id, case_id, outcome, reason, release_to, resolved_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (
                resolution.resolution_id,
                resolution.case_id,
                resolution.outcome,
                resolution.reason,
                resolution.release_to,
                resolution.resolved_at,
            ),
        )
        cursor.execute(
            "UPDATE dispute_cases SET resolved = 1 WHERE case_id = ?",
            (case_id,),
        )
        self._conn.commit()
        return resolution

    def get_case(self, case_id: str) -> Optional[DisputeCase]:
        """Retrieve a dispute case by ID.

        Args:
            case_id: The ID of the case.

        Returns:
            The DisputeCase if found, else None.
        """
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM dispute_cases WHERE case_id = ?",
            (case_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return DisputeCase(
            case_id=row["case_id"],
            ref=row["ref"],
            claimant=row["claimant"],
            respondent=row["respondent"],
            claim=row["claim"],
            evidence=_loads_evidence(row["evidence"]),
            created_at=row["created_at"],
            resolved=bool(row["resolved"]),
        )

    def get_resolution(self, case_id: str) -> Optional[DisputeResolution]:
        """Retrieve the resolution for a case.

        Args:
            case_id: The ID of the case.

        Returns:
            The DisputeResolution if found, else None.
        """
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM dispute_resolutions WHERE case_id = ?",
            (case_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return DisputeResolution(
            resolution_id=row["resolution_id"],
            case_id=row["case_id"],
            outcome=row["outcome"],
            reason=row["reason"],
            release_to=row["release_to"],
            resolved_at=row["resolved_at"],
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
