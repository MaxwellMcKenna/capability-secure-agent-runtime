"""
Substrate Black-Box Recorder for AI-native forensics.

Records every important decision, including inputs, policies, authority,
events, proofs, resource choices, route choices, and outputs, so that
post-incident analysis can reconstruct the sequence of events.

The recorder models state transitions explicitly and requires explicit
policy/capability/proof inputs for authority, money, side effects, memory,
and cross-peer communication.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.object_ref import is_object_ref, parse_object_ref
from agent_environment_lab.ai_native.schemas import ValidationError, validate_object

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RECORDER_SCHEMA_VERSION = "1.0.0"

VALID_SESSION_STATES = frozenset({
    "initialized",
    "recording",
    "finalized",
    "archived",
})

VALID_DECISION_KINDS = frozenset({
    "intent_creation",
    "intent_update",
    "capability_grant",
    "capability_revoke",
    "capability_attenuate",
    "contract_create",
    "contract_update",
    "instrument_run",
    "resource_allocate",
    "resource_revoke",
    "route_decision",
    "commit_propose",
    "commit_approve",
    "commit_reject",
    "proof_submit",
    "proof_verify",
    "verifier_run",
    "market_transaction",
    "escrow_hold",
    "escrow_release",
    "dispute_open",
    "dispute_resolve",
    "human_approval",
    "memory_store",
    "memory_update",
    "event_record",
    "peer_discovery",
    "peer_selection",
    "policy_evaluation",
    "state_transition",
    "audit_finding",
})

VALID_SEVERITY_LEVELS = frozenset({"info", "warn", "high", "critical"})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BlackBoxRecorderError(Exception):
    """Base exception for black-box recorder errors."""
    pass


class InvalidSessionStateError(BlackBoxRecorderError):
    """Raised when an invalid session state transition is attempted."""

    def __init__(self, session_id: str, current: str, target: str) -> None:
        self.session_id = session_id
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition session '{session_id}' from '{current}' to '{target}'"
        )


class SessionNotFoundError(BlackBoxRecorderError):
    """Raised when a session is not found."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(f"Recording session '{session_id}' not found")


class DecisionNotFoundError(BlackBoxRecorderError):
    """Raised when a decision is not found."""

    def __init__(self, decision_id: str) -> None:
        self.decision_id = decision_id
        super().__init__(f"Recorded decision '{decision_id}' not found")


class PolicyDeniedError(BlackBoxRecorderError):
    """Raised when a recording action is denied by policy."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Recording denied by policy: {reason}")


class SessionFinalizedError(BlackBoxRecorderError):
    """Raised when attempting to modify a finalized session."""

    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        super().__init__(f"Session '{session_id}' is finalized and cannot be modified")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_iso_timestamp(ts: str) -> bool:
    """Validate that a string is an ISO 8601 timestamp."""
    try:
        datetime.fromisoformat(ts.replace("Z", "+00:00"))
        return True
    except (ValueError, TypeError, AttributeError):
        return False


def _validate_object_ref_or_empty(ref: str) -> bool:
    """Check if a reference is either empty or a valid ai:// object reference."""
    if not ref:
        return True
    return is_object_ref(ref)


# ---------------------------------------------------------------------------
# Valid session state transitions
# ---------------------------------------------------------------------------

_VALID_SESSION_TRANSITIONS: Dict[str, frozenset[str]] = {
    "initialized": frozenset({"recording", "finalized"}),
    "recording": frozenset({"finalized"}),
    "finalized": frozenset({"archived"}),
    "archived": frozenset(),
}


def _validate_session_transition(from_state: str, to_state: str) -> None:
    """Raise InvalidSessionStateError if the transition is not allowed."""
    allowed = _VALID_SESSION_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        raise InvalidSessionStateError("?", from_state, to_state)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class RecordedDecisionInput:
    """The inputs that fed into a recorded decision."""
    intent_id: str = ""
    actor_id: str = ""
    object_ref: str = ""
    action: str = ""
    params: Dict[str, Any] = field(default_factory=dict)
    context: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RecordedPolicy:
    """A policy that was active or evaluated during a decision."""
    policy_ref: str = ""
    policy_type: str = ""  # constraint, grant, rule, etc.
    policy_content: Dict[str, Any] = field(default_factory=dict)
    evaluation_result: Optional[bool] = None
    evaluation_reason: str = ""


@dataclass
class RecordedAuthority:
    """Authority used to authorize a decision."""
    authority_ref: str = ""  # ai://capability reference
    grant_id: str = ""
    token_id: str = ""
    subject: str = ""
    allowed_actions: List[str] = field(default_factory=list)
    caveats: List[str] = field(default_factory=list)
    expires_at: str = ""
    is_active: bool = True


@dataclass
class RecordedEvent:
    """A causal event related to the decision."""
    event_id: str = ""
    event_type: str = ""
    event_data: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""
    correlation_id: str = ""


@dataclass
class RecordedProof:
    """A proof submitted or verified during a decision."""
    proof_id: str = ""
    claim: str = ""
    state: str = ""
    confidence: float = 0.0
    verifier_id: str = ""
    passed: Optional[bool] = None
    evidence: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RecordedResourceChoice:
    """A resource allocation choice made during a decision."""
    allocation_id: str = ""
    resource_type: str = ""
    amount: float = 0.0
    unit: str = ""
    budget_limit: float = 0.0
    budget_remaining: float = 0.0
    reason: str = ""


@dataclass
class RecordedRouteChoice:
    """A route selection choice made during a decision."""
    route_id: str = ""
    target: str = ""
    capability_required: str = ""
    reputation_score: float = 0.0
    listing_price: float = 0.0
    rank_score: float = 0.0
    reason: str = ""
    candidate_list: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class RecordedOutput:
    """The output produced by a decision."""
    status: str = ""  # success, failure, pending, denied
    result: Dict[str, Any] = field(default_factory=dict)
    error: str = ""
    side_effects: List[str] = field(default_factory=list)
    cost: float = 0.0
    duration_ms: float = 0.0


@dataclass
class RecordedDecision:
    """A fully recorded decision with all context needed for reconstruction."""
    decision_id: str = ""
    session_id: str = ""
    kind: str = ""  # one of VALID_DECISION_KINDS
    timestamp: str = ""
    inputs: RecordedDecisionInput = field(default_factory=RecordedDecisionInput)
    policies: List[RecordedPolicy] = field(default_factory=list)
    authority: Optional[RecordedAuthority] = None
    events: List[RecordedEvent] = field(default_factory=list)
    proofs: List[RecordedProof] = field(default_factory=list)
    resource_choices: List[RecordedResourceChoice] = field(default_factory=list)
    route_choices: List[RecordedRouteChoice] = field(default_factory=list)
    output: Optional[RecordedOutput] = None
    severity: str = "info"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.decision_id:
            self.decision_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "decision_id": self.decision_id,
            "session_id": self.session_id,
            "kind": self.kind,
            "timestamp": self.timestamp,
            "inputs": asdict(self.inputs) if self.inputs else {},
            "policies": [asdict(p) for p in self.policies],
            "authority": asdict(self.authority) if self.authority else None,
            "events": [asdict(e) for e in self.events],
            "proofs": [asdict(p) for p in self.proofs],
            "resource_choices": [asdict(rc) for rc in self.resource_choices],
            "route_choices": [asdict(rc) for rc in self.route_choices],
            "output": asdict(self.output) if self.output else None,
            "severity": self.severity,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RecordedDecision:
        """Deserialize from a dict."""
        inputs = RecordedDecisionInput(**data.get("inputs", {}))
        policies = [RecordedPolicy(**p) for p in data.get("policies", [])]
        authority = RecordedAuthority(**data["authority"]) if data.get("authority") else None
        events = [RecordedEvent(**e) for e in data.get("events", [])]
        proofs = [RecordedProof(**p) for p in data.get("proofs", [])]
        resource_choices = [RecordedResourceChoice(**rc) for rc in data.get("resource_choices", [])]
        route_choices = [RecordedRouteChoice(**rc) for rc in data.get("route_choices", [])]
        output = RecordedOutput(**data["output"]) if data.get("output") else None

        return cls(
            decision_id=data.get("decision_id", ""),
            session_id=data.get("session_id", ""),
            kind=data.get("kind", ""),
            timestamp=data.get("timestamp", ""),
            inputs=inputs,
            policies=policies,
            authority=authority,
            events=events,
            proofs=proofs,
            resource_choices=resource_choices,
            route_choices=route_choices,
            output=output,
            severity=data.get("severity", "info"),
            metadata=data.get("metadata", {}),
        )

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), default=str, sort_keys=True)

    @classmethod
    def from_json(cls, json_str: str) -> RecordedDecision:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise BlackBoxRecorderError(f"Failed to parse JSON: {e}") from e
        return cls.from_dict(data)


@dataclass
class RecordingSession:
    """A bounded recording session with explicit state transitions."""
    session_id: str = ""
    label: str = ""
    intent_id: str = ""
    state: str = "initialized"  # initialized, recording, finalized, archived
    created_at: str = ""
    updated_at: str = ""
    finalized_at: str = ""
    decision_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    policy_ref: str = ""  # ai://capability reference that authorizes recording
    recorder_identity: str = ""

    def __post_init__(self) -> None:
        if not self.session_id:
            self.session_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


# ---------------------------------------------------------------------------
# BlackBoxRecorder
# ---------------------------------------------------------------------------


class BlackBoxRecorder:
    """
    SQLite-backed black-box recorder for AI-native substrate decisions.

    Records decisions with full context (inputs, policies, authority, events,
    proofs, resource choices, route choices, and outputs) in bounded sessions
    that support explicit state transitions.  Sessions become immutable upon
    finalization.

    Requires explicit policy/capability/proof inputs when recording decisions
    involving authority, money, side effects, memory, or cross-peer communication.
    """

    def __init__(
        self,
        db_path: str,
        causal_ledger: Optional[CausalLedger] = None,
        capability_wallet: Optional[CapabilityWallet] = None,
    ) -> None:
        self._db_path = db_path
        self._causal_ledger = causal_ledger
        self._capability_wallet = capability_wallet
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS recording_sessions (
                session_id TEXT PRIMARY KEY,
                label TEXT NOT NULL DEFAULT '',
                intent_id TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'initialized',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                finalized_at TEXT NOT NULL DEFAULT '',
                decision_count INTEGER NOT NULL DEFAULT 0,
                metadata TEXT NOT NULL DEFAULT '{}',
                policy_ref TEXT NOT NULL DEFAULT '',
                recorder_identity TEXT NOT NULL DEFAULT ''
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS recorded_decisions (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                decision_id TEXT UNIQUE NOT NULL,
                session_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                inputs_json TEXT NOT NULL DEFAULT '{}',
                policies_json TEXT NOT NULL DEFAULT '[]',
                authority_json TEXT,
                events_json TEXT NOT NULL DEFAULT '[]',
                proofs_json TEXT NOT NULL DEFAULT '[]',
                resource_choices_json TEXT NOT NULL DEFAULT '[]',
                route_choices_json TEXT NOT NULL DEFAULT '[]',
                output_json TEXT,
                severity TEXT NOT NULL DEFAULT 'info',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (session_id) REFERENCES recording_sessions(session_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_recorded_session
            ON recorded_decisions(session_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_recorded_kind
            ON recorded_decisions(kind)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_recorded_timestamp
            ON recorded_decisions(timestamp)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_recorded_severity
            ON recorded_decisions(severity)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_state
            ON recording_sessions(state)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_sessions_intent
            ON recording_sessions(intent_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Session management
    # ------------------------------------------------------------------

    def create_session(
        self,
        label: str = "",
        intent_id: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        policy_ref: str = "",
        recorder_identity: str = "",
    ) -> RecordingSession:
        """
        Create a new recording session in the 'initialized' state.

        Args:
            label: Human-readable label for the session.
            intent_id: The intent this session is scoped to.
            metadata: Optional metadata dict.
            policy_ref: ai:// capability reference that authorizes this recording session.
            recorder_identity: Identity of the entity performing the recording.

        Returns:
            The created RecordingSession.

        Raises:
            PolicyDeniedError: If policy_ref is empty (required).
        """
        if not policy_ref:
            raise PolicyDeniedError("policy_ref is required to create a recording session")

        session = RecordingSession(
            label=label,
            intent_id=intent_id,
            metadata=metadata or {},
            policy_ref=policy_ref,
            recorder_identity=recorder_identity,
        )

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO recording_sessions
                   (session_id, label, intent_id, state, created_at, updated_at,
                    finalized_at, decision_count, metadata, policy_ref, recorder_identity)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    session.session_id,
                    session.label,
                    session.intent_id,
                    session.state,
                    session.created_at,
                    session.updated_at,
                    session.finalized_at,
                    session.decision_count,
                    json.dumps(session.metadata, sort_keys=True),
                    session.policy_ref,
                    session.recorder_identity,
                ),
            )
            self._conn.commit()

        # Optionally record session creation in the causal ledger
        if self._causal_ledger is not None:
            try:
                self._causal_ledger.append(
                    event_type="recording_session_created",
                    actor_id=recorder_identity,
                    intent_id=intent_id,
                    object_ref=f"ai://recording/{session.session_id}",
                    authority_ref=policy_ref,
                    evidence={"session_id": session.session_id, "label": label},
                )
            except Exception:
                pass  # ledger recording is best-effort

        return session

    def start_recording(self, session_id: str) -> RecordingSession:
        """
        Transition a session from 'initialized' to 'recording'.

        Raises:
            SessionNotFoundError: If the session is not found.
            InvalidSessionStateError: If the transition is not allowed.
            SessionFinalizedError: If the session is already finalized.
        """
        return self._transition_session(session_id, "recording")

    def finalize_session(self, session_id: str) -> RecordingSession:
        """
        Transition a session to 'finalized', making it immutable.

        Once finalized, no more decisions can be recorded in this session.

        Raises:
            SessionNotFoundError: If the session is not found.
            InvalidSessionStateError: If the transition is not allowed.
        """
        session = self.require_session(session_id)
        with self._lock:
            _validate_session_transition(session.state, "finalized")

            now = _now_iso()
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE recording_sessions
                   SET state = 'finalized', finalized_at = ?, updated_at = ?
                   WHERE session_id = ?""",
                (now, now, session_id),
            )
            self._conn.commit()

            session.state = "finalized"
            session.finalized_at = now
            session.updated_at = now

        # Optionally record finalization in the causal ledger
        if self._causal_ledger is not None:
            try:
                self._causal_ledger.append(
                    event_type="recording_session_finalized",
                    actor_id=session.recorder_identity,
                    intent_id=session.intent_id,
                    object_ref=f"ai://recording/{session_id}",
                    authority_ref=session.policy_ref,
                    evidence={
                        "session_id": session_id,
                        "decision_count": session.decision_count,
                    },
                )
            except Exception:
                pass

        return session

    def archive_session(self, session_id: str) -> RecordingSession:
        """
        Transition a finalized session to 'archived'.

        Raises:
            SessionNotFoundError: If the session is not found.
            InvalidSessionStateError: If the transition is not allowed.
        """
        return self._transition_session(session_id, "archived")

    def _transition_session(self, session_id: str, new_state: str) -> RecordingSession:
        """Internal: transition a session to a new state."""
        session = self.require_session(session_id)
        with self._lock:
            _validate_session_transition(session.state, new_state)

            now = _now_iso()
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE recording_sessions SET state = ?, updated_at = ? WHERE session_id = ?",
                (new_state, now, session_id),
            )
            self._conn.commit()

        session.state = new_state
        session.updated_at = now
        return session

    def get_session(self, session_id: str) -> Optional[RecordingSession]:
        """Retrieve a session by ID, or None if not found."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM recording_sessions WHERE session_id = ?", (session_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_session(row)

    def require_session(self, session_id: str) -> RecordingSession:
        """Retrieve a session or raise SessionNotFoundError."""
        session = self.get_session(session_id)
        if session is None:
            raise SessionNotFoundError(session_id)
        return session

    def list_sessions(
        self,
        intent_id: Optional[str] = None,
        state: Optional[str] = None,
        limit: int = 100,
    ) -> List[RecordingSession]:
        """List recording sessions with optional filters."""
        query = "SELECT * FROM recording_sessions WHERE 1=1"
        params: List[Any] = []
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if state is not None:
            query += " AND state = ?"
            params.append(state)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_session(row) for row in cur.fetchall()]

    def _row_to_session(self, row: sqlite3.Row) -> RecordingSession:
        return RecordingSession(
            session_id=row["session_id"],
            label=row["label"],
            intent_id=row["intent_id"],
            state=row["state"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            finalized_at=row["finalized_at"],
            decision_count=row["decision_count"],
            metadata=json.loads(row["metadata"]),
            policy_ref=row["policy_ref"],
            recorder_identity=row["recorder_identity"],
        )

    # ------------------------------------------------------------------
    # Decision recording
    # ------------------------------------------------------------------

    def record_decision(
        self,
        session_id: str,
        kind: str,
        inputs: RecordedDecisionInput,
        output: Optional[RecordedOutput] = None,
        policies: Optional[List[RecordedPolicy]] = None,
        authority: Optional[RecordedAuthority] = None,
        events: Optional[List[RecordedEvent]] = None,
        proofs: Optional[List[RecordedProof]] = None,
        resource_choices: Optional[List[RecordedResourceChoice]] = None,
        route_choices: Optional[List[RecordedRouteChoice]] = None,
        severity: str = "info",
        metadata: Optional[Dict[str, Any]] = None,
        timestamp: Optional[str] = None,
    ) -> RecordedDecision:
        """
        Record a decision in a recording session.

        Args:
            session_id: The session to record into.
            kind: One of the valid decision kinds.
            inputs: The inputs that fed into the decision.
            output: The output produced.
            policies: Active or evaluated policies.
            authority: Authority used.
            events: Related causal events.
            proofs: Submitted or verified proofs.
            resource_choices: Resource allocation choices.
            route_choices: Route selection choices.
            severity: Severity level of the decision.
            metadata: Additional metadata.
            timestamp: ISO timestamp (auto-generated if not provided).

        Returns:
            The recorded decision.

        Raises:
            SessionNotFoundError: If the session is not found.
            SessionFinalizedError: If the session is already finalized.
            BlackBoxRecorderError: If kind is invalid.
            PolicyDeniedError: If recording requires explicit policy/proof inputs
                for authority, money, side effects, memory, or cross-peer communication,
                and those are missing.
        """
        if kind not in VALID_DECISION_KINDS:
            raise BlackBoxRecorderError(f"Unknown decision kind: {kind!r}")

        if severity not in VALID_SEVERITY_LEVELS:
            raise BlackBoxRecorderError(f"Unknown severity level: {severity!r}")

        session = self.require_session(session_id)

        if session.state in ("finalized", "archived"):
            raise SessionFinalizedError(session_id)

        # Transition to recording if still initialized
        if session.state == "initialized":
            self._transition_session(session_id, "recording")
            session.state = "recording"

        # Enforce policy/capability/proof requirements for sensitive decisions
        self._enforce_sensitive_recording_policy(
            kind=kind,
            authority=authority,
            proofs=proofs,
            resource_choices=resource_choices,
            route_choices=route_choices,
            output=output,
        )

        decision = RecordedDecision(
            session_id=session_id,
            kind=kind,
            timestamp=timestamp or _now_iso(),
            inputs=inputs,
            policies=policies or [],
            authority=authority,
            events=events or [],
            proofs=proofs or [],
            resource_choices=resource_choices or [],
            route_choices=route_choices or [],
            output=output,
            severity=severity,
            metadata=metadata or {},
        )

        inputs_json = json.dumps(asdict(inputs), sort_keys=True, default=str)
        policies_json = json.dumps(
            [asdict(p) for p in decision.policies], sort_keys=True, default=str
        )
        authority_json = (
            json.dumps(asdict(decision.authority), sort_keys=True, default=str)
            if decision.authority
            else None
        )
        events_json = json.dumps(
            [asdict(e) for e in decision.events], sort_keys=True, default=str
        )
        proofs_json = json.dumps(
            [asdict(p) for p in decision.proofs], sort_keys=True, default=str
        )
        resource_choices_json = json.dumps(
            [asdict(rc) for rc in decision.resource_choices], sort_keys=True, default=str
        )
        route_choices_json = json.dumps(
            [asdict(rc) for rc in decision.route_choices], sort_keys=True, default=str
        )
        output_json = (
            json.dumps(asdict(decision.output), sort_keys=True, default=str)
            if decision.output
            else None
        )
        metadata_json = json.dumps(decision.metadata, sort_keys=True, default=str)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO recorded_decisions
                   (decision_id, session_id, kind, timestamp,
                    inputs_json, policies_json, authority_json,
                    events_json, proofs_json, resource_choices_json,
                    route_choices_json, output_json, severity, metadata_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    decision.decision_id,
                    decision.session_id,
                    decision.kind,
                    decision.timestamp,
                    inputs_json,
                    policies_json,
                    authority_json,
                    events_json,
                    proofs_json,
                    resource_choices_json,
                    route_choices_json,
                    output_json,
                    decision.severity,
                    metadata_json,
                ),
            )

            # Update decision count
            cur.execute(
                "UPDATE recording_sessions SET decision_count = decision_count + 1, updated_at = ? WHERE session_id = ?",
                (_now_iso(), session_id),
            )
            self._conn.commit()

        # Optionally record in the causal ledger
        if self._causal_ledger is not None:
            try:
                self._causal_ledger.append(
                    event_type="substrate_decision_recorded",
                    actor_id=session.recorder_identity,
                    intent_id=session.intent_id,
                    object_ref=f"ai://recording/{session_id}",
                    authority_ref=session.policy_ref,
                    evidence={
                        "decision_id": decision.decision_id,
                        "kind": decision.kind,
                        "severity": decision.severity,
                    },
                )
            except Exception:
                pass

        return decision

    def _enforce_sensitive_recording_policy(
        self,
        kind: str,
        authority: Optional[RecordedAuthority],
        proofs: Optional[List[RecordedProof]],
        resource_choices: Optional[List[RecordedResourceChoice]],
        route_choices: Optional[List[RecordedRouteChoice]],
        output: Optional[RecordedOutput],
    ) -> None:
        """
        Ensure that sensitive decisions have the required policy/capability/proof inputs.

        Where authority, money, side effects, memory, or cross-peer communication
        appear, require explicit policy/capability/proof inputs.
        """
        # Decisions involving authority must have an authority record
        if kind in {
            "capability_grant",
            "capability_revoke",
            "capability_attenuate",
        }:
            if authority is None:
                raise PolicyDeniedError(
                    f"Decision kind '{kind}' requires an explicit authority record"
                )

        # Decisions involving money/resources must have resource_choices
        if kind in {
            "resource_allocate",
            "resource_revoke",
            "market_transaction",
            "escrow_hold",
            "escrow_release",
        }:
            if not resource_choices:
                raise PolicyDeniedError(
                    f"Decision kind '{kind}' requires explicit resource_choices"
                )

        # Decisions with side effects must have output.side_effects documented
        if kind in {
            "commit_approve",
            "commit_reject",
            "instrument_run",
            "market_transaction",
        }:
            if output is None:
                raise PolicyDeniedError(
                    f"Decision kind '{kind}' requires an explicit output record to document side effects"
                )
            if not output.side_effects:
                # Not a hard error, but log a warning
                pass

        # Decisions involving cross-peer communication must have route_choices
        if kind in {"peer_discovery", "peer_selection"}:
            if not route_choices:
                raise PolicyDeniedError(
                    f"Decision kind '{kind}' requires explicit route_choices"
                )

        # Decisions involving proofs must have proofs recorded
        if kind in {"proof_submit", "proof_verify"}:
            if not proofs:
                raise PolicyDeniedError(
                    f"Decision kind '{kind}' requires explicit proofs"
                )

    # ------------------------------------------------------------------
    # Decision retrieval
    # ------------------------------------------------------------------

    def get_decision(self, decision_id: str) -> Optional[RecordedDecision]:
        """Retrieve a recorded decision by ID, or None if not found."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM recorded_decisions WHERE decision_id = ?", (decision_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_decision(row)

    def require_decision(self, decision_id: str) -> RecordedDecision:
        """Retrieve a recorded decision or raise DecisionNotFoundError."""
        decision = self.get_decision(decision_id)
        if decision is None:
            raise DecisionNotFoundError(decision_id)
        return decision

    def list_decisions(
        self,
        session_id: Optional[str] = None,
        kind: Optional[str] = None,
        severity: Optional[str] = None,
        limit: int = 100,
    ) -> List[RecordedDecision]:
        """List recorded decisions with optional filters."""
        query = "SELECT * FROM recorded_decisions WHERE 1=1"
        params: List[Any] = []
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        if kind is not None:
            query += " AND kind = ?"
            params.append(kind)
        if severity is not None:
            query += " AND severity = ?"
            params.append(severity)
        query += " ORDER BY row_id DESC LIMIT ?"
        params.append(limit)

        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_decision(row) for row in cur.fetchall()]

    def count_decisions(
        self,
        session_id: Optional[str] = None,
        kind: Optional[str] = None,
    ) -> int:
        """Count decisions, optionally filtered."""
        query = "SELECT COUNT(*) FROM recorded_decisions WHERE 1=1"
        params: List[Any] = []
        if session_id is not None:
            query += " AND session_id = ?"
            params.append(session_id)
        if kind is not None:
            query += " AND kind = ?"
            params.append(kind)

        cur = self._conn.cursor()
        cur.execute(query, params)
        row = cur.fetchone()
        return row[0] if row else 0

    def _row_to_decision(self, row: sqlite3.Row) -> RecordedDecision:
        inputs = RecordedDecisionInput(**json.loads(row["inputs_json"]))
        policies = [RecordedPolicy(**p) for p in json.loads(row["policies_json"])]
        authority = None
        if row["authority_json"]:
            authority = RecordedAuthority(**json.loads(row["authority_json"]))
        events = [RecordedEvent(**e) for e in json.loads(row["events_json"])]
        proofs = [RecordedProof(**p) for p in json.loads(row["proofs_json"])]
        resource_choices = [
            RecordedResourceChoice(**rc)
            for rc in json.loads(row["resource_choices_json"])
        ]
        route_choices = [
            RecordedRouteChoice(**rc)
            for rc in json.loads(row["route_choices_json"])
        ]
        output = None
        if row["output_json"]:
            output = RecordedOutput(**json.loads(row["output_json"]))

        return RecordedDecision(
            decision_id=row["decision_id"],
            session_id=row["session_id"],
            kind=row["kind"],
            timestamp=row["timestamp"],
            inputs=inputs,
            policies=policies,
            authority=authority,
            events=events,
            proofs=proofs,
            resource_choices=resource_choices,
            route_choices=route_choices,
            output=output,
            severity=row["severity"],
            metadata=json.loads(row["metadata_json"]),
        )

    # ------------------------------------------------------------------
    # Replay and export
    # ------------------------------------------------------------------

    def replay_session(self, session_id: str) -> List[RecordedDecision]:
        """Replay all decisions in a session in chronological order."""
        session = self.require_session(session_id)
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM recorded_decisions WHERE session_id = ? ORDER BY row_id ASC",
            (session_id,),
        )
        return [self._row_to_decision(row) for row in cur.fetchall()]

    def export_session_json(self, session_id: str) -> str:
        """Export a session as a JSON string containing all decisions."""
        decisions = self.replay_session(session_id)
        session = self.require_session(session_id)
        data = {
            "session": {
                "session_id": session.session_id,
                "label": session.label,
                "intent_id": session.intent_id,
                "state": session.state,
                "created_at": session.created_at,
                "updated_at": session.updated_at,
                "finalized_at": session.finalized_at,
                "decision_count": session.decision_count,
                "metadata": session.metadata,
                "policy_ref": session.policy_ref,
                "recorder_identity": session.recorder_identity,
            },
            "decisions": [d.to_dict() for d in decisions],
            "exported_at": _now_iso(),
        }
        return json.dumps(data, default=str, sort_keys=True, indent=2)

    def export_all_json(self) -> str:
        """Export all sessions and decisions as JSON."""
        sessions = self.list_sessions(limit=1000)
        result: Dict[str, Any] = {
            "sessions": [],
            "exported_at": _now_iso(),
        }
        for session in sessions:
            decisions = self.replay_session(session.session_id)
            result["sessions"].append({
                "session": {
                    "session_id": session.session_id,
                    "label": session.label,
                    "intent_id": session.intent_id,
                    "state": session.state,
                    "created_at": session.created_at,
                    "updated_at": session.updated_at,
                    "finalized_at": session.finalized_at,
                    "decision_count": session.decision_count,
                    "metadata": session.metadata,
                    "policy_ref": session.policy_ref,
                    "recorder_identity": session.recorder_identity,
                },
                "decisions": [d.to_dict() for d in decisions],
            })
        return json.dumps(result, default=str, sort_keys=True, indent=2)

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------

    def session_summary(self, session_id: str) -> Dict[str, Any]:
        """Get a summary of a recording session."""
        session = self.require_session(session_id)
        decisions = self.replay_session(session_id)

        kind_counts: Dict[str, int] = {}
        severity_counts: Dict[str, int] = {}
        total_cost = 0.0
        total_duration_ms = 0.0

        for d in decisions:
            kind_counts[d.kind] = kind_counts.get(d.kind, 0) + 1
            severity_counts[d.severity] = severity_counts.get(d.severity, 0) + 1
            if d.output:
                total_cost += d.output.cost
                total_duration_ms += d.output.duration_ms

        return {
            "session_id": session.session_id,
            "label": session.label,
            "state": session.state,
            "decision_count": len(decisions),
            "kind_breakdown": kind_counts,
            "severity_breakdown": severity_counts,
            "total_cost": total_cost,
            "total_duration_ms": total_duration_ms,
            "created_at": session.created_at,
            "updated_at": session.updated_at,
            "finalized_at": session.finalized_at,
        }

    # ------------------------------------------------------------------
    # Validation utilities
    # ------------------------------------------------------------------

    def validate_decision(self, decision: RecordedDecision) -> List[str]:
        """
        Validate a recorded decision and return a list of validation issues.

        An empty list means the decision is valid.
        """
        issues: List[str] = []

        if decision.kind not in VALID_DECISION_KINDS:
            issues.append(f"Unknown decision kind: {decision.kind!r}")

        if decision.severity not in VALID_SEVERITY_LEVELS:
            issues.append(f"Unknown severity level: {decision.severity!r}")

        if not decision.decision_id:
            issues.append("decision_id is empty")

        if not decision.session_id:
            issues.append("session_id is empty")

        if not decision.timestamp:
            issues.append("timestamp is empty")
        elif not _validate_iso_timestamp(decision.timestamp):
            issues.append(f"Invalid timestamp: {decision.timestamp!r}")

        # Validate object references in inputs if present
        if decision.inputs.object_ref:
            if not _validate_object_ref_or_empty(decision.inputs.object_ref):
                issues.append(
                    f"Invalid object_ref in inputs: {decision.inputs.object_ref!r}"
                )

        # Validate authority references
        if decision.authority:
            if decision.authority.authority_ref:
                if not _validate_object_ref_or_empty(decision.authority.authority_ref):
                    issues.append(
                        f"Invalid authority_ref: {decision.authority.authority_ref!r}"
                    )

        # Validate events have required fields
        for i, evt in enumerate(decision.events):
            if not evt.event_id:
                issues.append(f"Event {i} has empty event_id")
            if not evt.event_type:
                issues.append(f"Event {i} has empty event_type")
            if evt.timestamp and not _validate_iso_timestamp(evt.timestamp):
                issues.append(f"Event {i} has invalid timestamp: {evt.timestamp!r}")

        # Validate proofs
        for i, proof in enumerate(decision.proofs):
            if not proof.proof_id:
                issues.append(f"Proof {i} has empty proof_id")
            if not proof.claim:
                issues.append(f"Proof {i} has empty claim")

        # Validate resource choices
        for i, rc in enumerate(decision.resource_choices):
            if not rc.allocation_id:
                issues.append(f"ResourceChoice {i} has empty allocation_id")
            if rc.amount < 0:
                issues.append(f"ResourceChoice {i} has negative amount: {rc.amount}")

        # Validate route choices
        for i, rc in enumerate(decision.route_choices):
            if not rc.route_id:
                issues.append(f"RouteChoice {i} has empty route_id")

        return issues

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    def __enter__(self) -> BlackBoxRecorder:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
