"""
Mesh Observability Timeline: chronological views of route choices, messages,
peer health, proof, and failures across the distributed mesh.

Provides SQLite-backed timeline construction, filtering, and replay.
State transitions are explicit for later inspection, replay, or verification.
Requires explicit policy/capability/proof inputs for authority-sensitive operations.

Integrates with:
- MeshObservability for liveness, queue depth, failure, route data
- VerifierAttestation for proof attestations
- Proof model for proof state transitions
- AgentPort message envelopes for message timeline entries
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
DEFAULT_LIMIT = 100


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class TimelineEventKind(str, Enum):
    """Kinds of timeline events."""
    ROUTE_CHOICE = "route_choice"
    MESSAGE = "message"
    PEER_HEALTH = "peer_health"
    PROOF = "proof"
    FAILURE = "failure"


class TimelineAccessLevel(str, Enum):
    """Access levels for timeline queries."""
    PUBLIC = "public"
    TRUSTED_PEER = "trusted_peer"
    OWNER = "owner"
    AUDITOR = "auditor"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class TimelineError(Exception):
    """Base exception for timeline errors."""
    pass


class TimelinePolicyError(TimelineError):
    """Raised when a timeline policy requirement is not met."""
    pass


class TimelineSerializationError(TimelineError):
    """Raised when serialization/deserialization fails."""
    pass


class TimelineNotFoundError(TimelineError):
    """Raised when a timeline event is not found."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class TimelineEvent:
    """A single event on the mesh observability timeline.

    Fields:
        event_id: Unique identifier for this timeline event.
        kind: The kind of event (route_choice, message, peer_health, proof, failure).
        timestamp: ISO 8601 timestamp when the event occurred.
        agent_id: The agent/peer this event relates to (may be empty for system events).
        peer_id: The peer agent this event relates to (may be empty).
        summary: Human-readable one-line summary of the event.
        data: Structured data payload specific to the event kind.
        causal_parents: List of event_ids that causally precede this event.
        proof_ref: Optional proof reference for verified events.
        capability_ref: Optional capability reference for authorized events.
        metadata: Additional metadata.
        created_at: When this timeline entry was created.
    """
    event_id: str = ""
    kind: str = ""
    timestamp: str = ""
    agent_id: str = ""
    peer_id: str = ""
    summary: str = ""
    data: Dict[str, Any] = field(default_factory=dict)
    causal_parents: List[str] = field(default_factory=list)
    proof_ref: str = ""
    capability_ref: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TimelineEvent:
        """Deserialize from a dict."""
        return cls(
            event_id=data.get("event_id", ""),
            kind=data.get("kind", ""),
            timestamp=data.get("timestamp", ""),
            agent_id=data.get("agent_id", ""),
            peer_id=data.get("peer_id", ""),
            summary=data.get("summary", ""),
            data=data.get("data", {}),
            causal_parents=data.get("causal_parents", []),
            proof_ref=data.get("proof_ref", ""),
            capability_ref=data.get("capability_ref", ""),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
        )

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        try:
            return json.dumps(self.to_dict(), sort_keys=True, default=str)
        except (TypeError, ValueError) as e:
            raise TimelineSerializationError(f"Failed to serialize: {e}") from e

    @classmethod
    def from_json(cls, json_str: str) -> TimelineEvent:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise TimelineSerializationError(f"Failed to parse JSON: {e}") from e
        return cls.from_dict(data)


@dataclass
class TimelineView:
    """A filtered, sorted view of timeline events.

    Fields:
        view_id: Unique identifier for this view.
        events: List of timeline events in chronological order.
        total_count: Total number of events matching the filter (before limit).
        start_time: ISO timestamp of the earliest event in the view.
        end_time: ISO timestamp of the latest event in the view.
        filters_applied: Dict describing the filters that produced this view.
        created_at: When this view was generated.
    """
    view_id: str = ""
    events: List[TimelineEvent] = field(default_factory=list)
    total_count: int = 0
    start_time: str = ""
    end_time: str = ""
    filters_applied: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.view_id:
            self.view_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "view_id": self.view_id,
            "events": [e.to_dict() for e in self.events],
            "total_count": self.total_count,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "filters_applied": self.filters_applied,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TimelineView:
        """Deserialize from a dict."""
        events = [TimelineEvent.from_dict(e) for e in data.get("events", [])]
        return cls(
            view_id=data.get("view_id", ""),
            events=events,
            total_count=data.get("total_count", 0),
            start_time=data.get("start_time", ""),
            end_time=data.get("end_time", ""),
            filters_applied=data.get("filters_applied", {}),
            created_at=data.get("created_at", ""),
        )

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        try:
            return json.dumps(self.to_dict(), sort_keys=True, default=str)
        except (TypeError, ValueError) as e:
            raise TimelineSerializationError(f"Failed to serialize: {e}") from e

    @classmethod
    def from_json(cls, json_str: str) -> TimelineView:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise TimelineSerializationError(f"Failed to parse JSON: {e}") from e
        return cls.from_dict(data)


@dataclass
class TimelinePolicy:
    """Policy controlling access to timeline operations.

    Where authority, money, side effects, memory, or cross-peer communication
    appear, require explicit policy/capability/proof inputs.

    Fields:
        require_capability_token: Whether a capability token is required.
        require_proof: Whether a proof of authority is required.
        require_peer_trust: Whether the requesting peer must be trusted.
        allowed_access_levels: Which access levels are permitted.
        allowed_event_kinds: Which event kinds may be accessed.
        max_events_per_query: Maximum events returned per query.
        require_audit_log: Whether timeline access must be audited.
    """
    require_capability_token: bool = False
    require_proof: bool = False
    require_peer_trust: bool = False
    allowed_access_levels: Tuple[str, ...] = ("public", "trusted_peer", "owner", "auditor")
    allowed_event_kinds: Tuple[str, ...] = ("route_choice", "message", "peer_health", "proof", "failure")
    max_events_per_query: int = 1000
    require_audit_log: bool = True

    def check_access(
        self,
        access_level: str,
        requested_kinds: Optional[List[str]] = None,
        capability_token: Optional[str] = None,
        proof_ref: Optional[str] = None,
        is_trusted_peer: bool = False,
    ) -> None:
        """Check if access is allowed under this policy.

        Raises:
            TimelinePolicyError: If access is denied.
        """
        if access_level not in self.allowed_access_levels:
            raise TimelinePolicyError(
                f"Access level {access_level!r} is not allowed. Allowed: {self.allowed_access_levels}"
            )

        if self.require_capability_token and not capability_token:
            raise TimelinePolicyError("Capability token is required but not provided")

        if self.require_proof and not proof_ref:
            raise TimelinePolicyError("Proof reference is required but not provided")

        if self.require_peer_trust and not is_trusted_peer:
            raise TimelinePolicyError("Trusted peer status is required but not verified")

        if requested_kinds:
            for kind in requested_kinds:
                if kind not in self.allowed_event_kinds:
                    raise TimelinePolicyError(
                        f"Event kind {kind!r} is not allowed. Allowed: {self.allowed_event_kinds}"
                    )


# ---------------------------------------------------------------------------
# MeshObservabilityTimeline
# ---------------------------------------------------------------------------


class MeshObservabilityTimeline:
    """SQLite-backed timeline engine for mesh observability.

    Ingest events from MeshObservability, VerifierAttestation, Proof, and
    AgentPort to produce unified chronological timeline views.

    All state transitions are recorded for later inspection, replay, or verification.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._create_tables()
        self._policy = TimelinePolicy()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS timeline_events (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE NOT NULL,
                kind TEXT NOT NULL CHECK(kind IN ('route_choice','message','peer_health','proof','failure')),
                timestamp TEXT NOT NULL,
                agent_id TEXT NOT NULL DEFAULT '',
                peer_id TEXT NOT NULL DEFAULT '',
                summary TEXT NOT NULL DEFAULT '',
                data TEXT NOT NULL DEFAULT '{}',
                causal_parents TEXT NOT NULL DEFAULT '[]',
                proof_ref TEXT NOT NULL DEFAULT '',
                capability_ref TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_timeline_timestamp
            ON timeline_events(timestamp)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_timeline_kind
            ON timeline_events(kind)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_timeline_agent_id
            ON timeline_events(agent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_timeline_peer_id
            ON timeline_events(peer_id)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS timeline_access_log (
                log_id TEXT PRIMARY KEY,
                accessed_by TEXT NOT NULL,
                access_level TEXT NOT NULL,
                filters_applied TEXT NOT NULL DEFAULT '{}',
                result_count INTEGER NOT NULL DEFAULT 0,
                capability_ref TEXT NOT NULL DEFAULT '',
                proof_ref TEXT NOT NULL DEFAULT '',
                accessed_at TEXT NOT NULL
            )
        """)
        self._conn.commit()

    @property
    def policy(self) -> TimelinePolicy:
        """Return the current timeline policy."""
        return self._policy

    @policy.setter
    def policy(self, new_policy: TimelinePolicy) -> None:
        """Set a new timeline policy."""
        if not isinstance(new_policy, TimelinePolicy):
            raise TimelineError("Policy must be a TimelinePolicy instance")
        self._policy = new_policy

    # ------------------------------------------------------------------
    # Event ingestion
    # ------------------------------------------------------------------

    def record_event(
        self,
        kind: str,
        timestamp: str,
        summary: str,
        agent_id: str = "",
        peer_id: str = "",
        data: Optional[Dict[str, Any]] = None,
        causal_parents: Optional[List[str]] = None,
        proof_ref: str = "",
        capability_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TimelineEvent:
        """Record a single timeline event.

        Args:
            kind: Event kind (route_choice, message, peer_health, proof, failure).
            timestamp: ISO 8601 timestamp.
            summary: Human-readable summary.
            agent_id: Related agent identifier.
            peer_id: Related peer identifier.
            data: Structured event data.
            causal_parents: Causal parent event IDs.
            proof_ref: Optional proof reference.
            capability_ref: Optional capability reference.
            metadata: Additional metadata.

        Returns:
            The created TimelineEvent.

        Raises:
            ValueError: If kind is invalid.
        """
        valid_kinds = {e.value for e in TimelineEventKind}
        if kind not in valid_kinds:
            raise ValueError(f"Invalid event kind: {kind!r}. Must be one of {valid_kinds}")

        event = TimelineEvent(
            kind=kind,
            timestamp=timestamp,
            agent_id=agent_id,
            peer_id=peer_id,
            summary=summary,
            data=data or {},
            causal_parents=causal_parents or [],
            proof_ref=proof_ref,
            capability_ref=capability_ref,
            metadata=metadata or {},
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR IGNORE INTO timeline_events
               (event_id, kind, timestamp, agent_id, peer_id, summary, data,
                causal_parents, proof_ref, capability_ref, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.kind,
                event.timestamp,
                event.agent_id,
                event.peer_id,
                event.summary,
                json.dumps(event.data, sort_keys=True, default=str),
                json.dumps(event.causal_parents, sort_keys=True),
                event.proof_ref,
                event.capability_ref,
                json.dumps(event.metadata, sort_keys=True, default=str),
                event.created_at,
            ),
        )
        self._conn.commit()
        return event

    def ingest_mesh_observability(
        self,
        mesh_obs: Any,
        agent_id: str = "",
    ) -> List[TimelineEvent]:
        """Ingest events from a MeshObservability instance.

        Reads liveness, queue depth, failure, and route history records
        and converts them to timeline events.

        Args:
            mesh_obs: A MeshObservability instance.
            agent_id: Default agent_id to associate with events.

        Returns:
            List of created TimelineEvent objects.
        """
        events: List[TimelineEvent] = []

        # Ingest liveness records
        try:
            liveness_records = mesh_obs.get_liveness_history(limit=1000)
        except Exception:
            liveness_records = []
        for record in liveness_records:
            ev = self.record_event(
                kind=TimelineEventKind.PEER_HEALTH.value,
                timestamp=record.checked_at,
                summary=f"Liveness check: {record.status} (latency={record.latency_ms}ms)",
                agent_id=record.agent_id,
                peer_id=record.agent_id,
                data={
                    "status": record.status,
                    "latency_ms": record.latency_ms,
                    "liveness_record_id": record.record_id,
                    "source": "mesh_observability.liveness",
                },
                metadata=record.metadata,
            )
            events.append(ev)

        # Ingest queue depth records
        try:
            queue_records = mesh_obs.get_queue_depth_history(limit=1000)
        except Exception:
            queue_records = []
        for record in queue_records:
            ev = self.record_event(
                kind=TimelineEventKind.PEER_HEALTH.value,
                timestamp=record.measured_at,
                summary=f"Queue depth: {record.queue_depth} pending",
                agent_id=record.agent_id,
                peer_id=record.agent_id,
                data={
                    "queue_depth": record.queue_depth,
                    "queue_depth_record_id": record.record_id,
                    "source": "mesh_observability.queue_depth",
                },
                metadata=record.metadata,
            )
            events.append(ev)

        # Ingest failure records
        try:
            failure_records = mesh_obs.get_failure_history(limit=1000)
        except Exception:
            failure_records = []
        for record in failure_records:
            ev = self.record_event(
                kind=TimelineEventKind.FAILURE.value,
                timestamp=record.occurred_at,
                summary=f"Failure: {record.operation} - {record.reason}",
                agent_id=record.agent_id,
                peer_id=record.agent_id,
                data={
                    "operation": record.operation,
                    "reason": record.reason,
                    "category": record.category,
                    "failure_record_id": record.record_id,
                    "source": "mesh_observability.failure",
                },
                metadata=record.metadata,
            )
            events.append(ev)

        # Ingest route history records
        try:
            route_records = mesh_obs.get_route_history(limit=1000)
        except Exception:
            route_records = []
        for record in route_records:
            ev = self.record_event(
                kind=TimelineEventKind.ROUTE_CHOICE.value,
                timestamp=record.routed_at,
                summary=f"Route {'accepted' if record.accepted else 'denied'}: {record.capability} -> {record.agent_id or 'none'}",
                agent_id=record.agent_id or "",
                peer_id=record.agent_id or "",
                data={
                    "accepted": record.accepted,
                    "capability": record.capability,
                    "rank_score": record.rank_score,
                    "reason": record.reason,
                    "request_id": record.request_id,
                    "route_record_id": record.record_id,
                    "source": "mesh_observability.route",
                },
                metadata=record.metadata,
            )
            events.append(ev)

        return events

    def ingest_proof(
        self,
        proof: Any,
        agent_id: str = "",
    ) -> TimelineEvent:
        """Ingest a proof state change as a timeline event.

        Args:
            proof: A Proof instance from proof_model.
            agent_id: The agent associated with the proof.

        Returns:
            The created TimelineEvent.

        Raises:
            TimelineError: If the proof object is invalid.
        """
        proof_id = getattr(proof, "proof_id", "")
        claim = getattr(proof, "claim", "")
        state = getattr(proof, "state", "unknown")
        confidence = getattr(proof, "confidence", 0.0)
        timestamp = getattr(proof, "updated_at", "") or getattr(proof, "created_at", _now_iso())

        scope_data: Dict[str, Any] = {}
        if hasattr(proof, "scope") and proof.scope:
            scope_data = dict(proof.scope) if isinstance(proof.scope, dict) else {}

        return self.record_event(
            kind=TimelineEventKind.PROOF.value,
            timestamp=timestamp,
            summary=f"Proof {state}: {claim[:100]}",
            agent_id=agent_id,
            peer_id="",
            data={
                "proof_id": proof_id,
                "claim": claim,
                "state": state,
                "confidence": confidence,
                "scope": scope_data,
                "source": "proof_model",
            },
            proof_ref=f"proof:{proof_id}",
            metadata={
                "verifier_results_count": len(getattr(proof, "verifier_results", [])),
                "evidence_count": len(getattr(proof, "evidence", [])),
            },
        )

    def ingest_verifier_attestation(
        self,
        attestation: Any,
        agent_id: str = "",
    ) -> TimelineEvent:
        """Ingest a verifier attestation as a timeline event.

        Args:
            attestation: A VerifierAttestation instance.
            agent_id: The agent associated with the attestation.

        Returns:
            The created TimelineEvent.
        """
        attestation_id = getattr(attestation, "attestation_id", "")
        verifier_name = getattr(attestation, "verifier_name", "")
        object_ref = getattr(attestation, "object_ref", "")
        passed = getattr(attestation, "passed", False)
        confidence = getattr(attestation, "confidence", 0.0)
        timestamp = getattr(attestation, "created_at", _now_iso())

        return self.record_event(
            kind=TimelineEventKind.PROOF.value,
            timestamp=timestamp,
            summary=f"Attestation {'passed' if passed else 'failed'}: {verifier_name} -> {object_ref}",
            agent_id=agent_id,
            peer_id="",
            data={
                "attestation_id": attestation_id,
                "verifier_name": verifier_name,
                "object_ref": object_ref,
                "passed": passed,
                "confidence": confidence,
                "state_hash": getattr(attestation, "state_hash", ""),
                "source": "verifier_attestation",
            },
            proof_ref=f"attestation:{attestation_id}",
            metadata=getattr(attestation, "metadata", {}),
        )

    def ingest_message_envelope(
        self,
        envelope: Any,
        direction: str = "sent",
        agent_id: str = "",
    ) -> TimelineEvent:
        """Ingest a message envelope as a timeline event.

        Args:
            envelope: A SignedEnvelope or ProtocolEnvelope instance.
            direction: "sent" or "received".
            agent_id: The agent associated with this message.

        Returns:
            The created TimelineEvent.

        Raises:
            ValueError: If direction is invalid.
        """
        if direction not in ("sent", "received"):
            raise ValueError(f"Invalid direction: {direction!r}. Must be 'sent' or 'received'")

        envelope_id = getattr(envelope, "envelope_id", "")
        message_type = getattr(envelope, "message_type", "")
        sender_ref = getattr(envelope, "sender_ref", "")
        recipient_ref = getattr(envelope, "recipient_ref", "")
        timestamp = getattr(envelope, "created_at", _now_iso())

        peer = recipient_ref if direction == "sent" else sender_ref

        return self.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp=timestamp,
            summary=f"Message {direction}: {message_type} ({sender_ref} -> {recipient_ref})",
            agent_id=agent_id,
            peer_id=peer,
            data={
                "envelope_id": envelope_id,
                "message_type": message_type,
                "direction": direction,
                "sender_ref": sender_ref,
                "recipient_ref": recipient_ref,
                "source": "agent_port",
            },
        )

    # ------------------------------------------------------------------
    # Timeline views
    # ------------------------------------------------------------------

    def query(
        self,
        kind: Optional[str] = None,
        agent_id: Optional[str] = None,
        peer_id: Optional[str] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
        limit: int = DEFAULT_LIMIT,
        offset: int = 0,
        access_level: str = TimelineAccessLevel.PUBLIC.value,
        capability_token: Optional[str] = None,
        proof_ref: Optional[str] = None,
        is_trusted_peer: bool = False,
    ) -> TimelineView:
        """Query timeline events with filters.

        Args:
            kind: Optional filter by event kind.
            agent_id: Optional filter by agent ID.
            peer_id: Optional filter by peer ID.
            start_time: Optional ISO timestamp for earliest events.
            end_time: Optional ISO timestamp for latest events.
            limit: Maximum events to return.
            offset: Offset for pagination.
            access_level: Access level of the requester.
            capability_token: Optional capability token for authorization.
            proof_ref: Optional proof reference for authorization.
            is_trusted_peer: Whether the requester is a trusted peer.

        Returns:
            A TimelineView with matching events.

        Raises:
            TimelinePolicyError: If access is denied by policy.
        """
        requested_kinds = [kind] if kind else None
        self._policy.check_access(
            access_level=access_level,
            requested_kinds=requested_kinds,
            capability_token=capability_token,
            proof_ref=proof_ref,
            is_trusted_peer=is_trusted_peer,
        )

        conditions: List[str] = ["1=1"]
        params: List[Any] = []

        if kind is not None:
            conditions.append("kind = ?")
            params.append(kind)
        if agent_id is not None:
            conditions.append("agent_id = ?")
            params.append(agent_id)
        if peer_id is not None:
            conditions.append("peer_id = ?")
            params.append(peer_id)
        if start_time is not None:
            conditions.append("timestamp >= ?")
            params.append(start_time)
        if end_time is not None:
            conditions.append("timestamp <= ?")
            params.append(end_time)

        where_clause = " AND ".join(conditions)

        # Count total
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT COUNT(*) FROM timeline_events WHERE {where_clause}",
            params,
        )
        total_count = cur.fetchone()[0] if cur else 0

        # Apply policy limit
        effective_limit = min(limit, self._policy.max_events_per_query)

        # Fetch events ordered by timestamp
        cur.execute(
            f"SELECT * FROM timeline_events WHERE {where_clause} ORDER BY timestamp ASC, row_id ASC LIMIT ? OFFSET ?",
            params + [effective_limit, offset],
        )
        rows = cur.fetchall()

        events = [self._row_to_event(row) for row in rows]

        # Determine time range
        start = start_time or ""
        end = end_time or ""
        if events:
            if not start_time:
                start = events[0].timestamp
            if not end_time:
                end = events[-1].timestamp

        view = TimelineView(
            events=events,
            total_count=total_count,
            start_time=start,
            end_time=end,
            filters_applied={
                "kind": kind,
                "agent_id": agent_id,
                "peer_id": peer_id,
                "start_time": start_time,
                "end_time": end_time,
                "limit": effective_limit,
                "offset": offset,
                "access_level": access_level,
            },
        )

        # Audit log
        if self._policy.require_audit_log:
            self._log_access(
                accessed_by=agent_id or "unknown",
                access_level=access_level,
                filters_applied=view.filters_applied,
                result_count=len(events),
                capability_ref=capability_token or "",
                proof_ref=proof_ref or "",
            )

        return view

    def replay(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> List[TimelineEvent]:
        """Return all timeline events in insertion order for replay.

        Args:
            start_time: Optional ISO timestamp for earliest events.
            end_time: Optional ISO timestamp for latest events.

        Returns:
            List of TimelineEvent objects in insertion order.
        """
        conditions: List[str] = ["1=1"]
        params: List[Any] = []

        if start_time is not None:
            conditions.append("timestamp >= ?")
            params.append(start_time)
        if end_time is not None:
            conditions.append("timestamp <= ?")
            params.append(end_time)

        where_clause = " AND ".join(conditions)
        cur = self._conn.cursor()
        cur.execute(
            f"SELECT * FROM timeline_events WHERE {where_clause} ORDER BY row_id ASC",
            params,
        )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def get_event(self, event_id: str) -> Optional[TimelineEvent]:
        """Retrieve a single timeline event by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM timeline_events WHERE event_id = ?",
            (event_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_event(row)

    def require_event(self, event_id: str) -> TimelineEvent:
        """Retrieve a timeline event by ID, raising if not found.

        Raises:
            TimelineNotFoundError: If the event is not found.
        """
        event = self.get_event(event_id)
        if event is None:
            raise TimelineNotFoundError(f"Timeline event '{event_id}' not found")
        return event

    def get_causal_chain(
        self,
        event_id: str,
        max_depth: int = 100,
    ) -> List[TimelineEvent]:
        """Follow causal_parents to build a causal chain.

        Args:
            event_id: The event to start from.
            max_depth: Maximum chain length.

        Returns:
            List of TimelineEvent objects in causal order (oldest first).
        """
        seen: set = set()
        chain: List[TimelineEvent] = []
        stack: List[str] = [event_id]

        while stack and len(chain) < max_depth:
            current_id = stack.pop()
            if current_id in seen:
                continue
            seen.add(current_id)
            event = self.get_event(current_id)
            if event is None:
                continue
            chain.append(event)
            for parent_id in event.causal_parents:
                if parent_id not in seen:
                    stack.append(parent_id)

        # Reverse to get chronological order (oldest first)
        chain.reverse()
        return chain

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def count_by_kind(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> Dict[str, int]:
        """Count timeline events by kind.

        Args:
            start_time: Optional ISO timestamp for earliest events.
            end_time: Optional ISO timestamp for latest events.

        Returns:
            Dict mapping event kind to count.
        """
        conditions: List[str] = ["1=1"]
        params: List[Any] = []
        if start_time is not None:
            conditions.append("timestamp >= ?")
            params.append(start_time)
        if end_time is not None:
            conditions.append("timestamp <= ?")
            params.append(end_time)
        where_clause = " AND ".join(conditions)

        cur = self._conn.cursor()
        cur.execute(
            f"SELECT kind, COUNT(*) as cnt FROM timeline_events WHERE {where_clause} GROUP BY kind",
            params,
        )
        result: Dict[str, int] = {}
        for row in cur.fetchall():
            result[row["kind"]] = row["cnt"]
        return result

    def count_by_peer(
        self,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None,
    ) -> Dict[str, int]:
        """Count timeline events by peer ID.

        Args:
            start_time: Optional ISO timestamp for earliest events.
            end_time: Optional ISO timestamp for latest events.

        Returns:
            Dict mapping peer_id to event count.
        """
        conditions: List[str] = ["peer_id != ''"]
        params: List[Any] = []
        if start_time is not None:
            conditions.append("timestamp >= ?")
            params.append(start_time)
        if end_time is not None:
            conditions.append("timestamp <= ?")
            params.append(end_time)
        where_clause = " AND ".join(conditions)

        cur = self._conn.cursor()
        cur.execute(
            f"SELECT peer_id, COUNT(*) as cnt FROM timeline_events WHERE {where_clause} GROUP BY peer_id ORDER BY cnt DESC",
            params,
        )
        result: Dict[str, int] = {}
        for row in cur.fetchall():
            result[row["peer_id"]] = row["cnt"]
        return result

    # ------------------------------------------------------------------
    # Access log
    # ------------------------------------------------------------------

    def _log_access(
        self,
        accessed_by: str,
        access_level: str,
        filters_applied: Dict[str, Any],
        result_count: int,
        capability_ref: str = "",
        proof_ref: str = "",
    ) -> None:
        """Record a timeline access in the audit log."""
        log_id = _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO timeline_access_log
               (log_id, accessed_by, access_level, filters_applied,
                result_count, capability_ref, proof_ref, accessed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                log_id,
                accessed_by,
                access_level,
                json.dumps(filters_applied, sort_keys=True, default=str),
                result_count,
                capability_ref,
                proof_ref,
                now,
            ),
        )
        self._conn.commit()

    def get_access_log(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Retrieve the access log."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM timeline_access_log ORDER BY accessed_at DESC LIMIT ?",
            (limit,),
        )
        results: List[Dict[str, Any]] = []
        for row in cur.fetchall():
            results.append({
                "log_id": row["log_id"],
                "accessed_by": row["accessed_by"],
                "access_level": row["access_level"],
                "filters_applied": json.loads(row["filters_applied"]) if row["filters_applied"] else {},
                "result_count": row["result_count"],
                "capability_ref": row["capability_ref"],
                "proof_ref": row["proof_ref"],
                "accessed_at": row["accessed_at"],
            })
        return results

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _row_to_event(self, row: sqlite3.Row) -> TimelineEvent:
        return TimelineEvent(
            event_id=row["event_id"],
            kind=row["kind"],
            timestamp=row["timestamp"],
            agent_id=row["agent_id"],
            peer_id=row["peer_id"],
            summary=row["summary"],
            data=json.loads(row["data"]) if row["data"] else {},
            causal_parents=json.loads(row["causal_parents"]) if row["causal_parents"] else [],
            proof_ref=row["proof_ref"],
            capability_ref=row["capability_ref"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            created_at=row["created_at"],
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def build_timeline_from_mesh_observability(
    mesh_obs: Any,
    agent_id: str = "",
    db_path: str = ":memory:",
) -> MeshObservabilityTimeline:
    """Build a timeline by ingesting all data from a MeshObservability instance.

    Args:
        mesh_obs: A MeshObservability instance.
        agent_id: Default agent ID for events.
        db_path: SQLite database path.

    Returns:
        A MeshObservabilityTimeline with ingested events.
    """
    timeline = MeshObservabilityTimeline(db_path=db_path)
    timeline.ingest_mesh_observability(mesh_obs, agent_id=agent_id)
    return timeline


def merge_timelines(
    timelines: List[MeshObservabilityTimeline],
    db_path: str = ":memory:",
) -> MeshObservabilityTimeline:
    """Merge multiple timelines into a single unified timeline.

    Events are replayed from each timeline and inserted into the new one.

    Args:
        timelines: List of MeshObservabilityTimeline instances.
        db_path: SQLite database path for the merged timeline.

    Returns:
        A new MeshObservabilityTimeline containing all events.
    """
    merged = MeshObservabilityTimeline(db_path=db_path)
    seen_ids: set = set()

    for timeline in timelines:
        for event in timeline.replay():
            if event.event_id not in seen_ids:
                seen_ids.add(event.event_id)
                merged.record_event(
                    kind=event.kind,
                    timestamp=event.timestamp,
                    summary=event.summary,
                    agent_id=event.agent_id,
                    peer_id=event.peer_id,
                    data=event.data,
                    causal_parents=event.causal_parents,
                    proof_ref=event.proof_ref,
                    capability_ref=event.capability_ref,
                    metadata=event.metadata,
                )

    return merged


__all__ = [
    "TimelineEventKind",
    "TimelineAccessLevel",
    "TimelineEvent",
    "TimelineView",
    "TimelinePolicy",
    "MeshObservabilityTimeline",
    "build_timeline_from_mesh_observability",
    "merge_timelines",
    "TimelineError",
    "TimelinePolicyError",
    "TimelineSerializationError",
    "TimelineNotFoundError",
]
