"""
Agent Handshake Protocol v2

Explicit negotiation of identity, supported protocols, capabilities, policies,
privacy, proof requirements, cost, and failure handling between two agents.

State machine: CREATED -> PROPOSED -> ACCEPTED | REJECTED | FAILED.
All authority, money, side-effect, memory, and cross-peer communication
require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from agent_environment_lab.ai_native.agent_port import (
    AgentPort,
    AgentPortMessage,
    InProcessAgentTransport,
    SignedEnvelope,
)

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class HandshakeState(str, Enum):
    """Possible states of a handshake."""
    CREATED = "created"        # record created but not yet sent
    PROPOSED = "proposed"      # proposal sent, awaiting response
    ACCEPTED = "accepted"     # both sides accepted the terms
    REJECTED = "rejected"     # responder rejected the proposal
    FAILED = "failed"         # failed due to error / timeout


_VALID_TRANSITIONS: Dict[HandshakeState, frozenset[HandshakeState]] = {
    HandshakeState.CREATED: frozenset({HandshakeState.PROPOSED}),
    HandshakeState.PROPOSED: frozenset({
        HandshakeState.ACCEPTED,
        HandshakeState.REJECTED,
        HandshakeState.FAILED,
    }),
    HandshakeState.ACCEPTED: frozenset(),
    HandshakeState.REJECTED: frozenset(),
    HandshakeState.FAILED: frozenset(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class HandshakeProposal:
    """Offer from the initiator."""
    initiator_id: str
    initiator_identity: str          # object ref
    supported_protocols: List[str] = field(default_factory=list)
    capabilities: List[str] = field(default_factory=list)
    policies: List[str] = field(default_factory=list)
    privacy_level: str = "standard"
    proof_requirements: List[Dict[str, Any]] = field(default_factory=list)
    cost_estimate: float = 0.0
    failure_handling: str = "retry"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> HandshakeProposal:
        return cls(**data)


@dataclass
class HandshakeRecord:
    """Persistent record of a handshake."""
    handshake_id: str
    initiator_id: str
    responder_id: str
    state: str = HandshakeState.CREATED.value
    proposal: Optional[Dict[str, Any]] = None
    accepted_proposal: Optional[Dict[str, Any]] = None
    rejection_reason: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def transition(self, new_state: HandshakeState) -> None:
        current = HandshakeState(self.state)
        allowed = _VALID_TRANSITIONS.get(current, frozenset())
        if new_state not in allowed:
            raise InvalidStateTransitionError(
                current.value, new_state.value
            )
        self.state = new_state.value
        self.updated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> HandshakeRecord:
        return cls(**data)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class HandshakeError(Exception):
    pass

class HandshakeNotFoundError(HandshakeError):
    def __init__(self, handshake_id: str) -> None:
        super().__init__(f"Handshake '{handshake_id}' not found")

class InvalidStateTransitionError(HandshakeError):
    def __init__(self, from_state: str, to_state: str) -> None:
        super().__init__(
            f"Cannot transition from '{from_state}' to '{to_state}'"
        )

class PolicyDeniedError(HandshakeError):
    def __init__(self, reason: str = "") -> None:
        super().__init__(f"Policy denied: {reason}")

class DuplicateHandshakeError(HandshakeError):
    def __init__(self, handshake_id: str) -> None:
        super().__init__(f"Duplicate handshake: {handshake_id}")

class InvalidMessageError(HandshakeError):
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# HandshakeEngine
# ---------------------------------------------------------------------------


class HandshakeEngine:
    """
    Per-agent engine for agent handshake protocol v2.

    Each agent runs its own engine instance bound to an AgentPort.
    The engine stores handshake records for every handshake in which
    this agent participates (as initiator or responder).

    All authority-sensitive operations require explicit policy/capability
    inputs through the `policy_fn` callable and optional `capability_token`
    and `proof_context` arguments.
    """

    def __init__(
        self,
        agent_id: str,
        agent_port: AgentPort,
        db_path: str = ":memory:",
        *,
        policy_fn: Callable[
            [HandshakeProposal, Optional[str], Optional[Dict[str, Any]]],
            bool,
        ] | None = None,
    ) -> None:
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        self.agent_id = agent_id
        self._agent_port = agent_port
        self._policy_fn = policy_fn  # returns True if proposal is acceptable
        self._conn = sqlite3.connect(db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS handshake_records (
                handshake_id TEXT PRIMARY KEY,
                initiator_id TEXT NOT NULL,
                responder_id TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'created',
                proposal TEXT,
                accepted_proposal TEXT,
                rejection_reason TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_hs_records_agent
            ON handshake_records(initiator_id, responder_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Local record access
    # ------------------------------------------------------------------

    def get_record(self, handshake_id: str) -> HandshakeRecord:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM handshake_records WHERE handshake_id = ?",
            (handshake_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise HandshakeNotFoundError(handshake_id)
        return self._row_to_record(row)

    def _row_to_record(self, row: sqlite3.Row) -> HandshakeRecord:
        return HandshakeRecord(
            handshake_id=row["handshake_id"],
            initiator_id=row["initiator_id"],
            responder_id=row["responder_id"],
            state=row["state"],
            proposal=json.loads(row["proposal"]) if row["proposal"] else None,
            accepted_proposal=(
                json.loads(row["accepted_proposal"])
                if row["accepted_proposal"]
                else None
            ),
            rejection_reason=row["rejection_reason"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _save_record(self, record: HandshakeRecord) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO handshake_records
               (handshake_id, initiator_id, responder_id, state,
                proposal, accepted_proposal, rejection_reason,
                created_at, updated_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.handshake_id,
                record.initiator_id,
                record.responder_id,
                record.state,
                json.dumps(record.proposal, default=str) if record.proposal else None,
                (
                    json.dumps(record.accepted_proposal, default=str)
                    if record.accepted_proposal
                    else None
                ),
                record.rejection_reason,
                record.created_at,
                record.updated_at,
                json.dumps(record.metadata, default=str),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Initiate handshake
    # ------------------------------------------------------------------

    def start_handshake(
        self,
        responder_id: str,
        proposal: HandshakeProposal,
        *,
        capability_token: Optional[str] = None,
        proof_context: Optional[Dict[str, Any]] = None,
        handshake_id: Optional[str] = None,
    ) -> HandshakeRecord:
        """
        Initiate a handshake with the given proposal.

        Sends a PROPOSE message to the responder and records the handshake
        with state PROPOSED.

        Args:
            responder_id: The ID of the agent to negotiate with.
            proposal: The proposal terms.
            capability_token: Optional capability token for authority checks.
            proof_context: Optional proof context for policy evaluation.
            handshake_id: Optional explicit handshake ID (auto-generated if not provided).

        Returns:
            The local HandshakeRecord for this handshake.

        Raises:
            PolicyDeniedError: If the local initiator policy blocks the proposal.
            DuplicateHandshakeError: If a handshake with the same ID already exists.
        """
        hsid = handshake_id or _generate_id()

        # Check for duplicates
        cur = self._conn.cursor()
        cur.execute(
            "SELECT 1 FROM handshake_records WHERE handshake_id = ?",
            (hsid,),
        )
        if cur.fetchone() is not None:
            raise DuplicateHandshakeError(hsid)

        # Evaluate initiator-side policy (if any) before sending
        if self._policy_fn is not None:
            allowed = self._policy_fn(proposal, capability_token, proof_context)
            if not allowed:
                raise PolicyDeniedError("Initiator policy denied the handshake")

        record = HandshakeRecord(
            handshake_id=hsid,
            initiator_id=self.agent_id,
            responder_id=responder_id,
            proposal=proposal.to_dict(),
        )
        record.transition(HandshakeState.PROPOSED)
        self._save_record(record)

        # Build payload for the propose message, including any authority inputs
        payload: Dict[str, Any] = {
            "handshake_id": hsid,
            "initiator_id": self.agent_id,
            "proposal": proposal.to_dict(),
        }
        if capability_token is not None:
            payload["capability_token"] = capability_token
        if proof_context is not None:
            payload["proof_context"] = proof_context

        # Send PROPOSE message via agent port
        self._agent_port.send(
            sender_id=self.agent_id,
            recipient_id=responder_id,
            message_type="handshake_v2.propose",
            payload=payload,
        )

        return record

    # ------------------------------------------------------------------
    # Handle incoming messages
    # ------------------------------------------------------------------

    def handle_message(self, envelope: SignedEnvelope) -> None:
        """
        Process a handshake-related SignedEnvelope addressed to this agent.

        Dispatches based on message_type and updates local state accordingly.
        """
        if envelope.recipient_id != self.agent_id:
            # Not for us
            return

        if envelope.message_type == "handshake_v2.propose":
            self._handle_propose(envelope)
        elif envelope.message_type in (
            "handshake_v2.accept",
            "handshake_v2.reject",
        ):
            self._handle_response(envelope)
        else:
            # Unknown message in the handshake namespace; ignore or maybe log
            pass

    def _handle_propose(self, envelope: SignedEnvelope) -> None:
        body = envelope.payload
        handshake_id = body.get("handshake_id")
        if not handshake_id:
            raise InvalidMessageError("Missing handshake_id in propose")

        initiator_id = body.get("initiator_id", "")
        if initiator_id != envelope.sender_id:
            raise InvalidMessageError("initiator_id mismatch")

        proposal_raw = body.get("proposal", {})
        try:
            proposal = HandshakeProposal.from_dict(proposal_raw)
        except Exception as exc:
            raise InvalidMessageError(f"Invalid proposal: {exc}") from exc

        # Check for existing record (duplicate)
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM handshake_records WHERE handshake_id = ?",
            (handshake_id,),
        )
        existing = cur.fetchone()
        if existing is not None:
            # Already processed; idempotent — do nothing
            return

        record = HandshakeRecord(
            handshake_id=handshake_id,
            initiator_id=initiator_id,
            responder_id=self.agent_id,
            proposal=proposal.to_dict(),
        )
        # Transition to PROPOSED to indicate proposal received and is being evaluated
        record.transition(HandshakeState.PROPOSED)
        self._save_record(record)

        # Evaluate responder policy (explicit proof/capability inputs)
        capability_token = body.get("capability_token")   # may be present
        proof_context = body.get("proof_context")         # may be present
        allowed = True
        reason = ""
        if self._policy_fn is not None:
            try:
                allowed = self._policy_fn(proposal, capability_token, proof_context)
            except Exception as exc:
                allowed = False
                reason = str(exc)

        if allowed:
            record.transition(HandshakeState.ACCEPTED)
            record.accepted_proposal = proposal.to_dict()
        else:
            record.transition(HandshakeState.REJECTED)
            record.rejection_reason = reason or "Policy denied"

        self._save_record(record)

        if allowed:
            self._agent_port.send(
                sender_id=self.agent_id,
                recipient_id=initiator_id,
                message_type="handshake_v2.accept",
                payload={
                    "handshake_id": handshake_id,
                    "responder_id": self.agent_id,
                    "accepted": True,
                    "accepted_proposal": proposal.to_dict(),
                },
            )
        else:
            self._agent_port.send(
                sender_id=self.agent_id,
                recipient_id=initiator_id,
                message_type="handshake_v2.reject",
                payload={
                    "handshake_id": handshake_id,
                    "responder_id": self.agent_id,
                    "reason": record.rejection_reason,
                },
            )

    def _handle_response(self, envelope: SignedEnvelope) -> None:
        body = envelope.payload
        handshake_id = body.get("handshake_id")
        if not handshake_id:
            raise InvalidMessageError("Missing handshake_id in response")

        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM handshake_records WHERE handshake_id = ?",
            (handshake_id,),
        )
        row = cur.fetchone()
        if row is None:
            # Unknown handshake; ignore
            return

        record = self._row_to_record(row)

        # Only process responses while in PROPOSED state
        if record.state != HandshakeState.PROPOSED.value:
            return

        if envelope.message_type == "handshake_v2.accept":
            accepted_proposal = body.get("accepted_proposal", {})
            record.accepted_proposal = accepted_proposal
            record.transition(HandshakeState.ACCEPTED)
        elif envelope.message_type == "handshake_v2.reject":
            reason = body.get("reason", "Rejected")
            record.rejection_reason = reason
            record.transition(HandshakeState.REJECTED)

        self._save_record(record)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def list_records(
        self,
        initiator_id: Optional[str] = None,
        responder_id: Optional[str] = None,
        state: Optional[str] = None,
    ) -> List[HandshakeRecord]:
        query = "SELECT * FROM handshake_records WHERE 1=1"
        params: list[Any] = []
        if initiator_id is not None:
            query += " AND initiator_id = ?"
            params.append(initiator_id)
        if responder_id is not None:
            query += " AND responder_id = ?"
            params.append(responder_id)
        if state is not None:
            query += " AND state = ?"
            params.append(state)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()
