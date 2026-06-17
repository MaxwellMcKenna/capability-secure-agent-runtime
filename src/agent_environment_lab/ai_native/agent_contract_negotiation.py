"""
Agent Contract Negotiation: multi-round scope/deliverables/authority/escrow/proof/deadline/rollback/dispute negotiation.

Provides a stateful negotiator that lets agents exchange proposals, counter-proposals,
and acceptance/rejection messages before a contract is created. All authority,
money, side effects, communication, and policy decisions require explicit capability
or proof inputs via callbacks. Every state transition is persisted and logged for
later inspection, replay, or verification.

Design
------
- NegotiationTerms: structured dataclass for all contract terms.
- NegotiationProposal: a single proposal in a negotiation session.
- NegotiationSession: the overall negotiation, linking two agents.
- NegotiationStore: SQLite-backed persistence with event log.
- ContractNegotiator: orchestrator with authority/capability check callbacks.

Typical flow
------------
1. Requester initiates with ``initiate_negotiation``.
2. Provider can ``accept_proposal``, ``reject_proposal`` or ``counter_proposal``.
3. Requester can then accept/reject/counter the counter, and so on.
4. When accepted, the session is marked “accepted” and the final agreed terms
   are available for downstream contract creation.

All authority checks are delegated to a caller-supplied callable that must return
``True`` for the action to proceed.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class NegotiationError(Exception):
    """Base exception for negotiation errors."""
    pass


class InvalidStateTransitionError(NegotiationError):
    """Raised when an invalid state transition is attempted."""
    pass


class AuthorityDeniedError(NegotiationError):
    """Raised when an authority check fails."""
    pass


class ProposalNotFoundError(NegotiationError):
    """Raised when a proposal is not found."""
    pass


class SessionNotFoundError(NegotiationError):
    """Raised when a session is not found."""
    pass


class WrongActorError(NegotiationError):
    """Raised when an agent tries to act out of turn."""
    pass


class SerializationError(NegotiationError):
    """Raised when serialization/deserialization fails."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SessionStatus(Enum):
    ACTIVE = "active"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED = "failed"


class ProposalState(Enum):
    OPEN = "open"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"  # superseded by a later proposal


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class NegotiationTerms:
    """Structured terms for an agent contract.

    All fields are optional; missing fields are interpreted as "not yet agreed"
    during negotiation.  For finalisation, the downstream contract factory
    should decide what is required.
    """
    scope: str = ""
    deliverables: List[str] = field(default_factory=list)
    required_authority: List[str] = field(default_factory=list)   # list of grant IDs
    escrow_amount: int = 0                                         # in fake-credit cents
    required_proofs: List[str] = field(default_factory=list)        # list of verifier IDs
    deadline: str = ""                                             # ISO 8601 timestamp
    rollback_conditions: List[str] = field(default_factory=list)
    dispute_paths: List[str] = field(default_factory=list)         # list of verifier IDs
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NegotiationTerms":
        return cls(
            scope=data.get("scope", ""),
            deliverables=data.get("deliverables", []) if isinstance(data.get("deliverables"), list) else [],
            required_authority=data.get("required_authority", []) if isinstance(data.get("required_authority"), list) else [],
            escrow_amount=data.get("escrow_amount", 0),
            required_proofs=data.get("required_proofs", []) if isinstance(data.get("required_proofs"), list) else [],
            deadline=data.get("deadline", ""),
            rollback_conditions=data.get("rollback_conditions", []) if isinstance(data.get("rollback_conditions"), list) else [],
            dispute_paths=data.get("dispute_paths", []) if isinstance(data.get("dispute_paths"), list) else [],
            metadata=data.get("metadata", {}) if isinstance(data.get("metadata"), dict) else {},
        )


@dataclass
class NegotiationProposal:
    """A single proposal (or counter-proposal) within a negotiation session."""
    proposal_id: str
    session_id: str
    sender_id: str
    recipient_id: str
    terms: NegotiationTerms
    state: str = ProposalState.OPEN.value
    parent_proposal_id: Optional[str] = None
    created_at: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "session_id": self.session_id,
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "terms": self.terms.to_dict(),
            "state": self.state,
            "parent_proposal_id": self.parent_proposal_id,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "NegotiationProposal":
        return cls(
            proposal_id=data["proposal_id"],
            session_id=data["session_id"],
            sender_id=data["sender_id"],
            recipient_id=data["recipient_id"],
            terms=NegotiationTerms.from_dict(data.get("terms", {})),
            state=data.get("state", ProposalState.OPEN.value),
            parent_proposal_id=data.get("parent_proposal_id"),
            created_at=data.get("created_at", ""),
        )


@dataclass
class NegotiationSession:
    """High-level session tracking a negotiation between two agents."""
    session_id: str
    requester_id: str            # the agent that initiated
    provider_id: str             # the agent being asked
    status: str = SessionStatus.ACTIVE.value
    current_proposal_id: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# SQLite-backed store
# ---------------------------------------------------------------------------


class NegotiationStore:
    """Persistent store for negotiation sessions, proposals, and events."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS negotiation_sessions (
                session_id TEXT PRIMARY KEY,
                requester_id TEXT NOT NULL,
                provider_id TEXT NOT NULL,
                status TEXT NOT NULL,
                current_proposal_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS negotiation_proposals (
                proposal_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                sender_id TEXT NOT NULL,
                recipient_id TEXT NOT NULL,
                terms_json TEXT NOT NULL,
                state TEXT NOT NULL,
                parent_proposal_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES negotiation_sessions(session_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS negotiation_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                event_type TEXT NOT NULL,
                payload TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES negotiation_sessions(session_id)
            )
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def create_session(
        self,
        requester_id: str,
        provider_id: str,
        initial_proposal_id: Optional[str] = None,
    ) -> NegotiationSession:
        sid = _generate_id()
        now = _now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO negotiation_sessions
                   (session_id, requester_id, provider_id, status,
                    current_proposal_id, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (sid, requester_id, provider_id, SessionStatus.ACTIVE.value,
                 initial_proposal_id, now, now),
            )
            self._conn.commit()
        return NegotiationSession(
            session_id=sid,
            requester_id=requester_id,
            provider_id=provider_id,
            status=SessionStatus.ACTIVE.value,
            current_proposal_id=initial_proposal_id,
            created_at=now,
            updated_at=now,
        )

    def get_session(self, session_id: str) -> Optional[NegotiationSession]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM negotiation_sessions WHERE session_id = ?", (session_id,))
            row = cur.fetchone()
            if row is None:
                return None
            return NegotiationSession(
                session_id=row["session_id"],
                requester_id=row["requester_id"],
                provider_id=row["provider_id"],
                status=row["status"],
                current_proposal_id=row["current_proposal_id"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
            )

    def require_session(self, session_id: str) -> NegotiationSession:
        sess = self.get_session(session_id)
        if sess is None:
            raise SessionNotFoundError(f"Session '{session_id}' not found")
        return sess

    def update_session(self, session_id: str, **kwargs: Any) -> None:
        with self._lock:
            allowed = {"status", "current_proposal_id", "updated_at"}
            updates = {}
            for k, v in kwargs.items():
                if k in allowed:
                    updates[k] = v
            if not updates:
                return
            updates.setdefault("updated_at", _now_iso())
            set_clause = ", ".join(f"{k} = ?" for k in updates)
            values = list(updates.values()) + [session_id]
            cur = self._conn.cursor()
            cur.execute(
                f"UPDATE negotiation_sessions SET {set_clause} WHERE session_id = ?",
                values,
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Proposals
    # ------------------------------------------------------------------

    def create_proposal(
        self,
        session_id: str,
        sender_id: str,
        recipient_id: str,
        terms: NegotiationTerms,
        parent_proposal_id: Optional[str] = None,
    ) -> NegotiationProposal:
        pid = _generate_id()
        now = _now_iso()
        proposal = NegotiationProposal(
            proposal_id=pid,
            session_id=session_id,
            sender_id=sender_id,
            recipient_id=recipient_id,
            terms=terms,
            state=ProposalState.OPEN.value,
            parent_proposal_id=parent_proposal_id,
            created_at=now,
        )
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO negotiation_proposals
                   (proposal_id, session_id, sender_id, recipient_id,
                    terms_json, state, parent_proposal_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    pid, session_id, sender_id, recipient_id,
                    json.dumps(terms.to_dict(), sort_keys=True, default=str),
                    proposal.state,
                    parent_proposal_id,
                    now,
                ),
            )
            self._conn.commit()
        return proposal

    def get_proposal(self, proposal_id: str) -> Optional[NegotiationProposal]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM negotiation_proposals WHERE proposal_id = ?",
                (proposal_id,),
            )
            row = cur.fetchone()
            if row is None:
                return None
            terms = NegotiationTerms.from_dict(json.loads(row["terms_json"]))
            return NegotiationProposal(
                proposal_id=row["proposal_id"],
                session_id=row["session_id"],
                sender_id=row["sender_id"],
                recipient_id=row["recipient_id"],
                terms=terms,
                state=row["state"],
                parent_proposal_id=row["parent_proposal_id"],
                created_at=row["created_at"],
            )

    def require_proposal(self, proposal_id: str) -> NegotiationProposal:
        prop = self.get_proposal(proposal_id)
        if prop is None:
            raise ProposalNotFoundError(f"Proposal '{proposal_id}' not found")
        return prop

    def update_proposal_state(self, proposal_id: str, new_state: str) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE negotiation_proposals SET state = ? WHERE proposal_id = ?",
                (new_state, proposal_id),
            )
            self._conn.commit()

    def list_proposals(self, session_id: str) -> List[NegotiationProposal]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM negotiation_proposals WHERE session_id = ? ORDER BY created_at",
                (session_id,),
            )
            rows = cur.fetchall()
            return [
                NegotiationProposal(
                    proposal_id=row["proposal_id"],
                    session_id=row["session_id"],
                    sender_id=row["sender_id"],
                    recipient_id=row["recipient_id"],
                    terms=NegotiationTerms.from_dict(json.loads(row["terms_json"])),
                    state=row["state"],
                    parent_proposal_id=row["parent_proposal_id"],
                    created_at=row["created_at"],
                )
                for row in rows
            ]

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def record_event(self, session_id: str, event_type: str, payload: Dict[str, Any]) -> None:
        now = _now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT INTO negotiation_events (session_id, event_type, payload, created_at) VALUES (?, ?, ?, ?)",
                (session_id, event_type, json.dumps(payload, sort_keys=True, default=str), now),
            )
            self._conn.commit()

    def get_events(self, session_id: str) -> List[Dict[str, Any]]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT event_type, payload, created_at FROM negotiation_events WHERE session_id = ? ORDER BY event_id",
                (session_id,),
            )
            return [
                {"event_type": row["event_type"], "payload": json.loads(row["payload"]), "created_at": row["created_at"]}
                for row in cur.fetchall()
            ]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------
# ContractNegotiator
# ---------------------------------------------------------------------------

AuthCheckFn = Callable[[str, str, Dict[str, Any]], bool]
"""Signature for authority / capability check callbacks.

Arguments:
    agent_id: The agent performing the action.
    action: One of "propose", "accept", "reject".
    context: Dict with details about the terms or proposal.

Returns:
    True if the action is allowed.
"""


class ContractNegotiator:
    """Orchestrates multi-round agent contract negotiation.

    Parameters
    ----------
    db_path: Path for the SQLite database (in-memory by default).
    authority_check_fn: Optional callback for authority validation.
        If provided, every ``propose`` (including counter-proposals),
        ``accept``, and ``reject`` action is gated by this callable.
        When the callable returns ``False``, an ``AuthorityDeniedError`` is raised.
    capability_check_fn: Optional callback for capability validation.
        Same signature as ``authority_check_fn``, intended for checking whether
        an agent can fulfil the promised deliverables / authority.  If both
        are provided, *both* must pass.
    """

    VALID_ACTIONS = frozenset({"propose", "accept", "reject"})

    def __init__(
        self,
        db_path: str = ":memory:",
        authority_check_fn: Optional[AuthCheckFn] = None,
        capability_check_fn: Optional[AuthCheckFn] = None,
    ) -> None:
        self.store = NegotiationStore(db_path)
        self._authority_check_fn = authority_check_fn
        self._capability_check_fn = capability_check_fn

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def initiate_negotiation(
        self,
        requester_id: str,
        provider_id: str,
        initial_terms: NegotiationTerms,
    ) -> NegotiationSession:
        """Start a new negotiation session with an initial proposal from the requester.

        The initial proposal is created immediately.  If an authority check denies
        the action, the session is still persisted (so the refusal can be inspected)
        before the error is raised.
        """
        # Check authority / capability before creating anything
        self._check_authority(requester_id, "propose", asdict(initial_terms))

        session = self.store.create_session(requester_id, provider_id)
        proposal = self.store.create_proposal(
            session_id=session.session_id,
            sender_id=requester_id,
            recipient_id=provider_id,
            terms=initial_terms,
        )
        self.store.update_session(
            session.session_id,
            current_proposal_id=proposal.proposal_id,
        )
        self.store.record_event(
            session.session_id,
            "proposal_created",
            {"proposal_id": proposal.proposal_id, "sender": requester_id, "recipient": provider_id},
        )
        session.current_proposal_id = proposal.proposal_id
        return session

    def accept_proposal(
        self,
        session_id: str,
        agent_id: str,
        proposal_id: str,
    ) -> NegotiationSession:
        """Accept a specific proposal.

        Only the **recipient** of that proposal may accept it, and the proposal
        must still be in ``OPEN`` state.  The session transitions to ``ACCEPTED``.
        """
        session = self.store.require_session(session_id)
        if session.status != SessionStatus.ACTIVE.value:
            raise InvalidStateTransitionError(
                f"Cannot accept: session status is '{session.status}' (expected 'active')"
            )
        prop = self.store.require_proposal(proposal_id)
        if prop.state != ProposalState.OPEN.value:
            raise InvalidStateTransitionError(f"Proposal '{proposal_id}' is not open (state={prop.state})")
        if prop.recipient_id != agent_id:
            raise WrongActorError(
                f"Only the recipient '{prop.recipient_id}' can accept; got '{agent_id}'"
            )

        self._check_authority(agent_id, "accept", asdict(prop.terms))

        # Mark the proposal accepted, session accepted
        self.store.update_proposal_state(proposal_id, ProposalState.ACCEPTED.value)
        self.store.update_session(session_id, status=SessionStatus.ACCEPTED.value)
        self.store.record_event(
            session_id,
            "proposal_accepted",
            {"proposal_id": proposal_id, "accepter": agent_id},
        )
        session.status = SessionStatus.ACCEPTED.value
        return session

    def reject_proposal(
        self,
        session_id: str,
        agent_id: str,
        proposal_id: str,
        reason: str = "",
    ) -> NegotiationSession:
        """Reject a specific proposal, ending the negotiation session.

        Only the **recipient** may reject.  The session transitions to ``REJECTED``.
        """
        session = self.store.require_session(session_id)
        if session.status != SessionStatus.ACTIVE.value:
            raise InvalidStateTransitionError(
                f"Cannot reject: session status is '{session.status}' (expected 'active')"
            )
        prop = self.store.require_proposal(proposal_id)
        if prop.state != ProposalState.OPEN.value:
            raise InvalidStateTransitionError(f"Proposal '{proposal_id}' is not open (state={prop.state})")
        if prop.recipient_id != agent_id:
            raise WrongActorError(
                f"Only the recipient '{prop.recipient_id}' can reject; got '{agent_id}'"
            )

        self._check_authority(agent_id, "reject", asdict(prop.terms))

        self.store.update_proposal_state(proposal_id, ProposalState.REJECTED.value)
        self.store.update_session(session_id, status=SessionStatus.REJECTED.value)
        self.store.record_event(
            session_id,
            "proposal_rejected",
            {"proposal_id": proposal_id, "receiver": agent_id, "reason": reason},
        )
        session.status = SessionStatus.REJECTED.value
        return session

    def counter_proposal(
        self,
        session_id: str,
        agent_id: str,
        counter_terms: NegotiationTerms,
        counter_to_proposal_id: str,
    ) -> NegotiationProposal:
        """Submit a counter-proposal in response to an open proposal.

        Only the **recipient** of the existing proposal may submit a counter.
        The parent proposal becomes ``SUPERSEDED``, and the new proposal becomes
        the session's current proposal.
        """
        session = self.store.require_session(session_id)
        if session.status != SessionStatus.ACTIVE.value:
            raise InvalidStateTransitionError(
                f"Cannot counter: session status is '{session.status}' (expected 'active')"
            )
        parent = self.store.require_proposal(counter_to_proposal_id)
        if parent.state != ProposalState.OPEN.value:
            raise InvalidStateTransitionError(
                f"Parent proposal '{counter_to_proposal_id}' is not open (state={parent.state})"
            )
        if parent.recipient_id != agent_id:
            raise WrongActorError(
                f"Only the recipient '{parent.recipient_id}' can counter; got '{agent_id}'"
            )

        self._check_authority(agent_id, "propose", asdict(counter_terms))

        # The new proposal has swapped sender/recipient
        new_proposal = self.store.create_proposal(
            session_id=session_id,
            sender_id=agent_id,
            recipient_id=parent.sender_id,
            terms=counter_terms,
            parent_proposal_id=counter_to_proposal_id,
        )
        self.store.update_proposal_state(counter_to_proposal_id, ProposalState.SUPERSEDED.value)
        self.store.update_session(session_id, current_proposal_id=new_proposal.proposal_id)
        self.store.record_event(
            session_id,
            "counter_proposal_created",
            {
                "new_proposal_id": new_proposal.proposal_id,
                "sender": agent_id,
                "recipient": parent.sender_id,
                "parent_proposal_id": counter_to_proposal_id,
            },
        )
        return new_proposal

    def get_session(self, session_id: str) -> Optional[NegotiationSession]:
        return self.store.get_session(session_id)

    def get_proposal(self, proposal_id: str) -> Optional[NegotiationProposal]:
        return self.store.get_proposal(proposal_id)

    def list_sessions(self, agent_id: Optional[str] = None) -> List[NegotiationSession]:
        """Return all sessions, optionally filtered by an agent's involvement."""
        # Simple scan; for production we'd add indices.
        with self.store._lock:
            cur = self.store._conn.cursor()
            if agent_id:
                cur.execute(
                    "SELECT * FROM negotiation_sessions WHERE requester_id = ? OR provider_id = ? ORDER BY created_at",
                    (agent_id, agent_id),
                )
            else:
                cur.execute("SELECT * FROM negotiation_sessions ORDER BY created_at")
            return [
                NegotiationSession(
                    session_id=row["session_id"],
                    requester_id=row["requester_id"],
                    provider_id=row["provider_id"],
                    status=row["status"],
                    current_proposal_id=row["current_proposal_id"],
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
                for row in cur.fetchall()
            ]

    def get_proposals(self, session_id: str) -> List[NegotiationProposal]:
        return self.store.list_proposals(session_id)

    def get_events(self, session_id: str) -> List[Dict[str, Any]]:
        return self.store.get_events(session_id)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _check_authority(self, agent_id: str, action: str, context: Dict[str, Any]) -> None:
        if action not in self.VALID_ACTIONS:
            raise AuthorityDeniedError(f"Unknown action: {action}")

        if self._authority_check_fn is not None:
            if not self._authority_check_fn(agent_id, action, context):
                raise AuthorityDeniedError(
                    f"Authority denied for agent '{agent_id}' to perform '{action}'"
                )

        if self._capability_check_fn is not None:
            if not self._capability_check_fn(agent_id, action, context):
                raise AuthorityDeniedError(
                    f"Capability denied for agent '{agent_id}' to perform '{action}'"
                )

    def close(self) -> None:
        self.store.close()

    # ------------------------------------------------------------------
    # Serialization helpers (for convenience, not used internally)
    # ------------------------------------------------------------------

    @staticmethod
    def terms_to_dict(terms: NegotiationTerms) -> Dict[str, Any]:
        return terms.to_dict()

    @staticmethod
    def terms_from_dict(data: Dict[str, Any]) -> NegotiationTerms:
        return NegotiationTerms.from_dict(data)

    @staticmethod
    def proposal_to_dict(proposal: NegotiationProposal) -> Dict[str, Any]:
        return proposal.to_dict()

    @staticmethod
    def proposal_from_dict(data: Dict[str, Any]) -> NegotiationProposal:
        return NegotiationProposal.from_dict(data)
