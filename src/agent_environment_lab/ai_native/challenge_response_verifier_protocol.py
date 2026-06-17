"""
Challenge-Response Verifier Protocol: let peers challenge proof claims and
require bounded responses or rollback.

A narrow AI-native module that models peer challenges against proof claims,
bounded response deadlines, and resolution with state transitions.
Integrates with the EvidenceGraph for claim status updates when provided.

State transitions are explicit so later waves can inspect, replay, or verify
decisions. Where authority, side effects, memory, or cross-peer communication
appear, explicit authority_token inputs are required.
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


class ChallengeResponseError(Exception):
    """Base exception for challenge-response protocol errors."""
    pass


class InvalidStateTransitionError(ChallengeResponseError):
    """Raised when an invalid state transition is attempted."""
    def __init__(self, from_state: str, to_state: str, reason: str = "") -> None:
        self.from_state = from_state
        self.to_state = to_state
        msg = f"Cannot transition from {from_state!r} to {to_state!r}"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class AuthorityRequiredError(ChallengeResponseError):
    """Raised when a required authority_token is missing or empty."""
    def __init__(self, operation: str) -> None:
        self.operation = operation
        super().__init__(f"Authority token required for '{operation}'")


class ChallengeNotFoundError(ChallengeResponseError):
    """Raised when a challenge is not found."""
    def __init__(self, challenge_id: str) -> None:
        self.challenge_id = challenge_id
        super().__init__(f"Challenge '{challenge_id}' not found")


class DeadlinePassedError(ChallengeResponseError):
    """Raised when an operation is attempted after the challenge deadline."""
    def __init__(self, challenge_id: str, deadline: str) -> None:
        self.challenge_id = challenge_id
        self.deadline = deadline
        super().__init__(f"Challenge '{challenge_id}' deadline {deadline} has passed")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ChallengeState(Enum):
    """Possible states of a challenge."""
    PENDING = "pending"
    RESPONDED = "responded"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELLED = "cancelled"


# Valid transitions
_VALID_TRANSITIONS: dict[ChallengeState, frozenset[ChallengeState]] = {
    ChallengeState.PENDING: frozenset({
        ChallengeState.RESPONDED, ChallengeState.EXPIRED, ChallengeState.CANCELLED,
    }),
    ChallengeState.RESPONDED: frozenset({
        ChallengeState.ACCEPTED, ChallengeState.REJECTED, ChallengeState.EXPIRED,
    }),
    ChallengeState.ACCEPTED: frozenset(),
    ChallengeState.REJECTED: frozenset(),
    ChallengeState.EXPIRED: frozenset(),
    ChallengeState.CANCELLED: frozenset(),
}


def _validate_transition(current: ChallengeState, new: ChallengeState) -> None:
    if new not in _VALID_TRANSITIONS.get(current, frozenset()):
        raise InvalidStateTransitionError(current.value, new.value)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ChallengeResponse:
    """A peer's response to a challenge."""
    response_id: str = ""
    challenge_id: str = ""
    responder_ref: str = ""
    evidence_refs: list[str] = field(default_factory=list)
    explanation: str = ""
    submitted_at: str = ""

    def __post_init__(self) -> None:
        if not self.response_id:
            self.response_id = str(uuid.uuid4())
        if not self.submitted_at:
            self.submitted_at = _now_iso()


@dataclass
class Challenge:
    """A challenge against a proof claim."""
    challenge_id: str = ""
    claim_ref: str = ""             # ai:// object reference of the claim being challenged
    challenger_ref: str = ""
    reason: str = ""
    required_evidence_types: list[str] = field(default_factory=list)
    deadline: str = ""              # ISO timestamp
    state: str = ChallengeState.PENDING.value
    response: Optional[ChallengeResponse] = None
    resolution_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.challenge_id:
            self.challenge_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _check_authority(token: Optional[str], operation: str) -> None:
    if not token or not isinstance(token, str):
        raise AuthorityRequiredError(operation)


def _deadline_passed(deadline: str) -> bool:
    """Check if an ISO deadline has passed."""
    try:
        dl = datetime.fromisoformat(deadline)
        now = datetime.now(timezone.utc)
        return dl < now
    except (ValueError, TypeError):
        return False


# ---------------------------------------------------------------------------
# ChallengeResponseVerifierProtocol
# ---------------------------------------------------------------------------


class ChallengeResponseVerifierProtocol:
    """
    Manages challenges against proof claims, bounded responses, and rollback.

    Integrates with the EvidenceGraph (optional) to update claim statuses
    when challenges are accepted or expired.

    Every mutation requires an explicit authority_token to enforce that
    actions are authorised.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        evidence_graph: Any = None,
    ) -> None:
        self._db_path = str(db_path)
        self._evidence_graph = evidence_graph
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS challenges (
                challenge_id TEXT PRIMARY KEY,
                claim_ref TEXT NOT NULL,
                challenger_ref TEXT NOT NULL,
                reason TEXT NOT NULL,
                required_evidence_types TEXT NOT NULL DEFAULT '[]',
                deadline TEXT NOT NULL,
                state TEXT NOT NULL,
                response_id TEXT,
                responder_ref TEXT,
                evidence_refs TEXT,
                explanation TEXT,
                submitted_at TEXT,
                resolution_reason TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                schema_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Challenge CRUD
    # ------------------------------------------------------------------

    def create_challenge(
        self,
        claim_ref: str,
        challenger_ref: str,
        reason: str,
        deadline: str,
        *,
        required_evidence_types: Optional[list[str]] = None,
        authority_token: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Challenge:
        """
        Create a new challenge against a proof claim.

        Args:
            claim_ref: ai:// reference to the claim being challenged.
            challenger_ref: Reference to the challenging peer.
            reason: Reason for the challenge.
            deadline: ISO timestamp by which a response must be submitted.
            required_evidence_types: Optional list of evidence types required.
            authority_token: Required non-empty authority token.
            metadata: Optional metadata.

        Returns:
            The newly created Challenge in PENDING state.

        Raises:
            AuthorityRequiredError: If authority_token is missing/empty.
            ValueError: If claim_ref is empty or deadline is in the past.
        """
        _check_authority(authority_token, "create_challenge")
        if not claim_ref:
            raise ValueError("claim_ref must be non-empty")
        if not deadline:
            raise ValueError("deadline must be non-empty")
        if _deadline_passed(deadline):
            raise ValueError("deadline must be in the future")

        challenge = Challenge(
            claim_ref=claim_ref,
            challenger_ref=challenger_ref,
            reason=reason,
            required_evidence_types=required_evidence_types or [],
            deadline=deadline,
            metadata=metadata or {},
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO challenges
               (challenge_id, claim_ref, challenger_ref, reason,
                required_evidence_types, deadline, state,
                resolution_reason, metadata, schema_version,
                created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                challenge.challenge_id,
                challenge.claim_ref,
                challenge.challenger_ref,
                challenge.reason,
                json.dumps(challenge.required_evidence_types),
                challenge.deadline,
                challenge.state,
                "",
                json.dumps(challenge.metadata, sort_keys=True),
                challenge.schema_version,
                challenge.created_at,
                challenge.updated_at,
            ),
        )
        self._conn.commit()
        return challenge

    def get_challenge(self, challenge_id: str) -> Optional[Challenge]:
        """Retrieve a challenge by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM challenges WHERE challenge_id = ?", (challenge_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_challenge(row)

    def require_challenge(self, challenge_id: str) -> Challenge:
        """Retrieve a challenge or raise ChallengeNotFoundError."""
        challenge = self.get_challenge(challenge_id)
        if challenge is None:
            raise ChallengeNotFoundError(challenge_id)
        return challenge

    def _row_to_challenge(self, row: sqlite3.Row) -> Challenge:
        response = None
        if row["response_id"]:
            response = ChallengeResponse(
                response_id=row["response_id"],
                challenge_id=row["challenge_id"],
                responder_ref=row["responder_ref"] or "",
                evidence_refs=json.loads(row["evidence_refs"]) if row["evidence_refs"] else [],
                explanation=row["explanation"] or "",
                submitted_at=row["submitted_at"] or "",
            )
        return Challenge(
            challenge_id=row["challenge_id"],
            claim_ref=row["claim_ref"],
            challenger_ref=row["challenger_ref"],
            reason=row["reason"],
            required_evidence_types=json.loads(row["required_evidence_types"]),
            deadline=row["deadline"],
            state=row["state"],
            response=response,
            resolution_reason=row["resolution_reason"],
            metadata=json.loads(row["metadata"]),
            schema_version=row["schema_version"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _set_state(
        self,
        challenge_id: str,
        new_state: ChallengeState,
        reason: str = "",
        authority_token: Optional[str] = None,
        operation: str = "",
    ) -> Challenge:
        """
        Internal state transition with authority check and deadline validation
        for certain transitions.
        """
        _check_authority(authority_token, operation)
        challenge = self.require_challenge(challenge_id)
        current = ChallengeState(challenge.state)
        _validate_transition(current, new_state)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE challenges SET state = ?, resolution_reason = ?, updated_at = ? WHERE challenge_id = ?",
            (new_state.value, reason, now, challenge_id),
        )
        self._conn.commit()

        challenge.state = new_state.value
        challenge.resolution_reason = reason
        challenge.updated_at = now
        return challenge

    def expire_challenge(
        self,
        challenge_id: str,
        authority_token: Optional[str] = None,
    ) -> Challenge:
        """Expire a challenge if it has passed its deadline.

        Can be called from PENDING or RESPONDED states.
        """
        _check_authority(authority_token, "expire_challenge")
        challenge = self.require_challenge(challenge_id)
        if not _deadline_passed(challenge.deadline) and challenge.state != ChallengeState.RESPONDED.value:
            raise InvalidStateTransitionError(
                challenge.state, ChallengeState.EXPIRED.value,
                reason="Deadline has not yet passed and challenge is not responded"
            )
        # Allow expiration from RESPONDED even if deadline not passed? No, only if expired.
        if challenge.state == ChallengeState.RESPONDED.value and not _deadline_passed(challenge.deadline):
            raise InvalidStateTransitionError(
                challenge.state, ChallengeState.EXPIRED.value,
                reason="Deadline has not yet passed"
            )
        return self._set_state(
            challenge_id, ChallengeState.EXPIRED,
            reason=f"Deadline {challenge.deadline} passed",
            authority_token=authority_token,
            operation="expire_challenge",
        )

    def cancel_challenge(
        self,
        challenge_id: str,
        authority_token: Optional[str] = None,
    ) -> Challenge:
        """Cancel a challenge before response (e.g., challenger withdraws)."""
        return self._set_state(
            challenge_id, ChallengeState.CANCELLED,
            reason="Cancelled by challenger",
            authority_token=authority_token,
            operation="cancel_challenge",
        )

    # ------------------------------------------------------------------
    # Responding
    # ------------------------------------------------------------------

    def respond(
        self,
        challenge_id: str,
        responder_ref: str,
        evidence_refs: list[str],
        explanation: str,
        authority_token: Optional[str] = None,
    ) -> Challenge:
        """
        Submit a response to a pending challenge.

        Args:
            challenge_id: The challenge to respond to.
            responder_ref: Reference to the responding peer.
            evidence_refs: List of ai:// references to evidence/proof.
            explanation: Explanation of the response.
            authority_token: Required non-empty authority token.

        Returns:
            The updated Challenge with state RESPONDED.

        Raises:
            AuthorityRequiredError: If authority_token missing.
            InvalidStateTransitionError: If challenge not in PENDING state.
            DeadlinePassedError: If the deadline has already passed.
        """
        _check_authority(authority_token, "respond")
        challenge = self.require_challenge(challenge_id)
        if challenge.state != ChallengeState.PENDING.value:
            raise InvalidStateTransitionError(
                challenge.state, ChallengeState.RESPONDED.value,
                reason="Challenge must be in PENDING state to respond"
            )
        if _deadline_passed(challenge.deadline):
            raise DeadlinePassedError(challenge_id, challenge.deadline)

        response = ChallengeResponse(
            challenge_id=challenge_id,
            responder_ref=responder_ref,
            evidence_refs=evidence_refs,
            explanation=explanation,
        )

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE challenges
               SET state = ?,
                   response_id = ?, responder_ref = ?, evidence_refs = ?,
                   explanation = ?, submitted_at = ?,
                   updated_at = ?
               WHERE challenge_id = ?""",
            (
                ChallengeState.RESPONDED.value,
                response.response_id,
                response.responder_ref,
                json.dumps(response.evidence_refs),
                response.explanation,
                response.submitted_at,
                now,
                challenge_id,
            ),
        )
        self._conn.commit()

        challenge.state = ChallengeState.RESPONDED.value
        challenge.response = response
        challenge.updated_at = now
        return challenge

    # ------------------------------------------------------------------
    # Resolution
    # ------------------------------------------------------------------

    def accept_challenge(
        self,
        challenge_id: str,
        authority_token: Optional[str] = None,
        reason: str = "",
    ) -> Challenge:
        """
        Accept the challenge (i.e., the claim is deemed invalid/challenged).

        Transitions from RESPONDED to ACCEPTED.
        If an EvidenceGraph is provided, the claim's status will be
        marked as DISPUTED.
        """
        _check_authority(authority_token, "accept_challenge")
        challenge = self.require_challenge(challenge_id)
        if challenge.state != ChallengeState.RESPONDED.value:
            raise InvalidStateTransitionError(
                challenge.state, ChallengeState.ACCEPTED.value,
                reason="Challenge must be RESPONDED to accept"
            )

        # Optionally update claim status via evidence graph
        if self._evidence_graph is not None:
            self._update_claim_disputed(challenge)

        return self._set_state(
            challenge_id, ChallengeState.ACCEPTED,
            reason=reason or "Challenge accepted",
            authority_token=authority_token,
            operation="accept_challenge",
        )

    def reject_challenge(
        self,
        challenge_id: str,
        authority_token: Optional[str] = None,
        reason: str = "",
    ) -> Challenge:
        """
        Reject the challenge (i.e., the claim stands).

        Transitions from RESPONDED to REJECTED.
        """
        _check_authority(authority_token, "reject_challenge")
        challenge = self.require_challenge(challenge_id)
        if challenge.state != ChallengeState.RESPONDED.value:
            raise InvalidStateTransitionError(
                challenge.state, ChallengeState.REJECTED.value,
                reason="Challenge must be RESPONDED to reject"
            )
        return self._set_state(
            challenge_id, ChallengeState.REJECTED,
            reason=reason or "Challenge rejected",
            authority_token=authority_token,
            operation="reject_challenge",
        )

    # ------------------------------------------------------------------
    # Rollback integration
    # ------------------------------------------------------------------

    def _update_claim_disputed(self, challenge: Challenge) -> None:
        """Use the evidence graph to mark the challenged claim as DISPUTED."""
        if self._evidence_graph is None:
            return
        try:
            self._evidence_graph.set_claim_status(
                claim_node_id=challenge.claim_ref,
                new_status=self._evidence_graph.ClaimStatus.DISPUTED,  # type: ignore
                reason=f"Challenge {challenge.challenge_id} accepted",
                authority_ref=challenge.challenger_ref,
            )
        except Exception as e:
            # Log but do not fail the acceptance
            pass

    # ------------------------------------------------------------------
    # Automation: expire past-deadline challenges
    # ------------------------------------------------------------------

    def expire_overdue_challenges(
        self,
        authority_token: str,
    ) -> list[str]:
        """
        Find all PENDING or RESPONDED challenges whose deadline has passed
        and transition them to EXPIRED. Returns the list of expired challenge IDs.
        """
        _check_authority(authority_token, "expire_overdue")
        cur = self._conn.cursor()
        cur.execute(
            "SELECT challenge_id FROM challenges WHERE state IN (?, ?)",
            (ChallengeState.PENDING.value, ChallengeState.RESPONDED.value),
        )
        expired_ids: list[str] = []
        for row in cur.fetchall():
            cid = row["challenge_id"]
            challenge = self.require_challenge(cid)
            if _deadline_passed(challenge.deadline):
                try:
                    self.expire_challenge(cid, authority_token=authority_token)
                    expired_ids.append(cid)
                except Exception:
                    pass
        return expired_ids

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def challenge_to_dict(challenge: Challenge) -> dict[str, Any]:
        """Serialize a Challenge to a dict."""
        d = asdict(challenge)
        if challenge.response:
            d["response"] = asdict(challenge.response)
        else:
            d["response"] = None
        return d

    @staticmethod
    def challenge_from_dict(data: dict[str, Any]) -> Challenge:
        """Deserialize a Challenge from a dict."""
        resp_data = data.get("response")
        response = None
        if resp_data:
            response = ChallengeResponse(
                response_id=resp_data.get("response_id", ""),
                challenge_id=resp_data.get("challenge_id", ""),
                responder_ref=resp_data.get("responder_ref", ""),
                evidence_refs=resp_data.get("evidence_refs", []),
                explanation=resp_data.get("explanation", ""),
                submitted_at=resp_data.get("submitted_at", ""),
            )
        return Challenge(
            challenge_id=data.get("challenge_id", ""),
            claim_ref=data.get("claim_ref", ""),
            challenger_ref=data.get("challenger_ref", ""),
            reason=data.get("reason", ""),
            required_evidence_types=data.get("required_evidence_types", []),
            deadline=data.get("deadline", ""),
            state=data.get("state", ChallengeState.PENDING.value),
            response=response,
            resolution_reason=data.get("resolution_reason", ""),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    @staticmethod
    def response_to_dict(response: ChallengeResponse) -> dict[str, Any]:
        return asdict(response)

    @staticmethod
    def response_from_dict(data: dict[str, Any]) -> ChallengeResponse:
        return ChallengeResponse(
            response_id=data.get("response_id", ""),
            challenge_id=data.get("challenge_id", ""),
            responder_ref=data.get("responder_ref", ""),
            evidence_refs=data.get("evidence_refs", []),
            explanation=data.get("explanation", ""),
            submitted_at=data.get("submitted_at", ""),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()
