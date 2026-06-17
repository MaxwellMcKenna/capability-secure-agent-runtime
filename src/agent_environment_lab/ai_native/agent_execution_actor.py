"""
AgentExecutionActor: run agents as supervised actors bound to an intent, policy, and capability set.

Provides:
- ExecutionState: enum of possible execution states (pending, running, paused, completed, failed, denied).
- ExecutionEvent: dataclass recording a single state transition with reason and metadata.
- AgentExecutionActor: orchestrates agent execution with intent binding, policy evaluation,
  capability authorization, and state machine transitions. Supports serialization for replay/verification.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_EXECUTION_STATUSES = frozenset({
    "pending",
    "running",
    "paused",
    "completed",
    "failed",
    "denied",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AgentExecutionError(Exception):
    """Base exception for agent execution errors."""
    pass


class InvalidStatusTransitionError(AgentExecutionError):
    """Raised when an invalid status transition is attempted."""
    pass


class ExecutionNotFoundError(AgentExecutionError):
    """Raised when an execution record is not found."""
    pass


class PolicyDeniedError(AgentExecutionError):
    """Raised when policy evaluation denies execution."""
    pass


class CapabilityDeniedError(AgentExecutionError):
    """Raised when capability authorization denies execution."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ExecutionState(Enum):
    """Possible states for an agent execution."""
    PENDING = "pending"
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    DENIED = "denied"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ExecutionEvent:
    """A single state transition event in an agent execution."""
    event_id: str
    execution_id: str
    from_state: str
    to_state: str
    reason: str = ""
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentExecutionRecord:
    """Full record of an agent execution with state machine and metadata."""
    execution_id: str
    agent_id: str
    intent_id: str
    policy_refs: tuple[str, ...] = field(default_factory=tuple)
    capability_refs: tuple[str, ...] = field(default_factory=tuple)
    state: str = "pending"
    created_at: float = 0.0
    updated_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"running", "paused", "denied"}),
    "running": frozenset({"completed", "failed", "paused", "denied"}),
    "paused": frozenset({"running", "denied"}),
    "completed": frozenset(),  # terminal
    "failed": frozenset({"running", "denied"}),  # allow retry
    "denied": frozenset(),  # terminal
}


def _validate_transition(from_state: str, to_state: str) -> None:
    """Raise InvalidStatusTransitionError if the transition is not allowed."""
    allowed = _VALID_TRANSITIONS.get(from_state, frozenset())
    if to_state not in allowed:
        raise InvalidStatusTransitionError(
            f"Cannot transition from '{from_state}' to '{to_state}'. "
            f"Allowed transitions from '{from_state}': {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# AgentExecutionActor
# ---------------------------------------------------------------------------


class AgentExecutionActor:
    """
    Orchestrates agent execution as a supervised actor bound to an intent,
    policy, and capability set.

    Thread-safe. Uses SQLite for persistence of execution records and events.
    Supports explicit state machine transitions that can be inspected,
    replayed, or verified by later waves.

    Policy evaluation and capability authorization are delegated to
    callable functions provided at construction time, allowing the actor
    to integrate with existing policy and capability systems without
    direct dependencies.
    """

    def __init__(
        self,
        db_path: str,
        policy_evaluator: Optional[Callable[[str, dict[str, Any]], bool]] = None,
        capability_authorizer: Optional[Callable[[str, str, dict[str, Any]], bool]] = None,
    ) -> None:
        """
        Args:
            db_path: Path to SQLite database for persistence.
            policy_evaluator: Optional callable that takes (policy_ref, context) and returns bool.
            capability_authorizer: Optional callable that takes (capability_ref, action, context) and returns bool.
        """
        self._db_path = db_path
        self._policy_evaluator = policy_evaluator
        self._capability_authorizer = capability_authorizer
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS agent_executions (
                execution_id TEXT PRIMARY KEY,
                agent_id TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                policy_refs TEXT NOT NULL DEFAULT '[]',
                capability_refs TEXT NOT NULL DEFAULT '[]',
                state TEXT NOT NULL DEFAULT 'pending',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS execution_events (
                event_id TEXT PRIMARY KEY,
                execution_id TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (execution_id) REFERENCES agent_executions(execution_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_executions_agent_id
            ON agent_executions(agent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_executions_intent_id
            ON agent_executions(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_executions_state
            ON agent_executions(state)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_events_execution_id
            ON execution_events(execution_id)
        """)
        self._conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> AgentExecutionRecord:
        return AgentExecutionRecord(
            execution_id=row["execution_id"],
            agent_id=row["agent_id"],
            intent_id=row["intent_id"],
            policy_refs=tuple(json.loads(row["policy_refs"])),
            capability_refs=tuple(json.loads(row["capability_refs"])),
            state=row["state"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> ExecutionEvent:
        return ExecutionEvent(
            event_id=row["event_id"],
            execution_id=row["execution_id"],
            from_state=row["from_state"],
            to_state=row["to_state"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        execution_id: str,
        from_state: str,
        to_state: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ExecutionEvent:
        event = ExecutionEvent(
            event_id=_generate_id(),
            execution_id=execution_id,
            from_state=from_state,
            to_state=to_state,
            reason=reason,
            timestamp=_now_timestamp(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO execution_events
               (event_id, execution_id, from_state, to_state, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.execution_id,
                event.from_state,
                event.to_state,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def create_execution(
        self,
        agent_id: str,
        intent_id: str,
        policy_refs: Optional[list[str]] = None,
        capability_refs: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        execution_id: Optional[str] = None,
    ) -> AgentExecutionRecord:
        """Create a new agent execution record in 'pending' state.

        Args:
            agent_id: The ID of the agent to execute.
            intent_id: The ID of the intent this execution is bound to.
            policy_refs: Optional list of policy references to evaluate.
            capability_refs: Optional list of capability references for authorization.
            metadata: Optional metadata dict.
            execution_id: Optional explicit execution ID (auto-generated if not provided).

        Returns:
            The created AgentExecutionRecord.

        Raises:
            ValueError: If agent_id or intent_id is empty.
        """
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        if not intent_id:
            raise ValueError("intent_id must be non-empty")

        with self._lock:
            eid = execution_id or _generate_id()
            now = _now_timestamp()
            policy_json = json.dumps(policy_refs or [], sort_keys=True)
            cap_json = json.dumps(capability_refs or [], sort_keys=True)
            meta_json = json.dumps(metadata or {}, sort_keys=True)

            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO agent_executions
                   (execution_id, agent_id, intent_id, policy_refs, capability_refs,
                    state, created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
                (eid, agent_id, intent_id, policy_json, cap_json, now, now, meta_json),
            )
            self._conn.commit()

            record = AgentExecutionRecord(
                execution_id=eid,
                agent_id=agent_id,
                intent_id=intent_id,
                policy_refs=tuple(policy_refs or []),
                capability_refs=tuple(capability_refs or []),
                state="pending",
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

            self._record_event(
                execution_id=eid,
                from_state="",
                to_state="pending",
                reason="execution created",
            )

            return record

    def get_execution(self, execution_id: str) -> Optional[AgentExecutionRecord]:
        """Retrieve an execution record by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM agent_executions WHERE execution_id = ?",
            (execution_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def require_execution(self, execution_id: str) -> AgentExecutionRecord:
        """Retrieve an execution record or raise ExecutionNotFoundError."""
        record = self.get_execution(execution_id)
        if record is None:
            raise ExecutionNotFoundError(f"Execution '{execution_id}' not found")
        return record

    def list_executions(
        self,
        agent_id: Optional[str] = None,
        intent_id: Optional[str] = None,
        state: Optional[str] = None,
    ) -> list[AgentExecutionRecord]:
        """List execution records with optional filters."""
        query = "SELECT * FROM agent_executions WHERE 1=1"
        params: list[Any] = []
        if agent_id is not None:
            query += " AND agent_id = ?"
            params.append(agent_id)
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if state is not None:
            query += " AND state = ?"
            params.append(state)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _set_state(
        self,
        execution_id: str,
        new_state: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AgentExecutionRecord:
        """Internal: set state and record event. Caller must hold lock."""
        record = self.require_execution(execution_id)
        _validate_transition(record.state, new_state)

        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE agent_executions SET state = ?, updated_at = ? WHERE execution_id = ?",
            (new_state, now, execution_id),
        )
        self._conn.commit()

        self._record_event(
            execution_id=execution_id,
            from_state=record.state,
            to_state=new_state,
            reason=reason,
            metadata=metadata,
        )

        record.state = new_state
        record.updated_at = now
        return record

    def start(
        self,
        execution_id: str,
        context: Optional[dict[str, Any]] = None,
        reason: str = "",
    ) -> AgentExecutionRecord:
        """Transition an execution from 'pending' to 'running'.

        Before transitioning, evaluates all policy refs and capability refs
        if evaluators are configured. If any policy denies or any capability
        denies, the execution transitions to 'denied' instead.

        Args:
            execution_id: The execution to start.
            context: Optional context dict for policy/capability evaluation.
            reason: Optional reason for the transition.

        Returns:
            The updated AgentExecutionRecord.

        Raises:
            ExecutionNotFoundError: If the execution is not found.
            InvalidStatusTransitionError: If the transition is not allowed.
        """
        with self._lock:
            record = self.require_execution(execution_id)

            # Evaluate policies
            if self._policy_evaluator is not None:
                ctx = context or {}
                for policy_ref in record.policy_refs:
                    allowed = self._policy_evaluator(policy_ref, ctx)
                    if not allowed:
                        return self._set_state(
                            execution_id,
                            "denied",
                            reason=f"Policy '{policy_ref}' denied execution",
                            metadata={"policy_ref": policy_ref, "context": ctx},
                        )

            # Evaluate capabilities
            if self._capability_authorizer is not None:
                ctx = context or {}
                for cap_ref in record.capability_refs:
                    allowed = self._capability_authorizer(cap_ref, "execute", ctx)
                    if not allowed:
                        return self._set_state(
                            execution_id,
                            "denied",
                            reason=f"Capability '{cap_ref}' denied execution",
                            metadata={"capability_ref": cap_ref, "context": ctx},
                        )

            return self._set_state(execution_id, "running", reason=reason, metadata=context)

    def complete(
        self,
        execution_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AgentExecutionRecord:
        """Transition an execution from 'running' to 'completed'."""
        with self._lock:
            return self._set_state(execution_id, "completed", reason=reason, metadata=metadata)

    def fail(
        self,
        execution_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AgentExecutionRecord:
        """Transition an execution from 'running' to 'failed'."""
        with self._lock:
            return self._set_state(execution_id, "failed", reason=reason, metadata=metadata)

    def pause(
        self,
        execution_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AgentExecutionRecord:
        """Pause an execution (from 'pending' or 'running' to 'paused')."""
        with self._lock:
            return self._set_state(execution_id, "paused", reason=reason, metadata=metadata)

    def resume(
        self,
        execution_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AgentExecutionRecord:
        """Resume a paused execution (from 'paused' to 'running')."""
        with self._lock:
            return self._set_state(execution_id, "running", reason=reason, metadata=metadata)

    def deny(
        self,
        execution_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> AgentExecutionRecord:
        """Deny an execution (from any non-terminal state to 'denied')."""
        with self._lock:
            return self._set_state(execution_id, "denied", reason=reason, metadata=metadata)

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def events(self, execution_id: str) -> list[ExecutionEvent]:
        """Return all events for a given execution, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM execution_events WHERE execution_id = ? ORDER BY timestamp ASC",
            (execution_id,),
        )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[ExecutionEvent]:
        """Return all execution events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM execution_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def record_to_dict(self, record: AgentExecutionRecord) -> dict[str, Any]:
        """Serialize an AgentExecutionRecord to a JSON-serializable dict."""
        return {
            "execution_id": record.execution_id,
            "agent_id": record.agent_id,
            "intent_id": record.intent_id,
            "policy_refs": list(record.policy_refs),
            "capability_refs": list(record.capability_refs),
            "state": record.state,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
            "metadata": record.metadata,
        }

    def record_from_dict(self, data: dict[str, Any]) -> AgentExecutionRecord:
        """Deserialize a dict to an AgentExecutionRecord."""
        return AgentExecutionRecord(
            execution_id=data["execution_id"],
            agent_id=data["agent_id"],
            intent_id=data["intent_id"],
            policy_refs=tuple(data.get("policy_refs", [])),
            capability_refs=tuple(data.get("capability_refs", [])),
            state=data.get("state", "pending"),
            created_at=data.get("created_at", 0.0),
            updated_at=data.get("updated_at", 0.0),
            metadata=data.get("metadata", {}),
        )

    def event_to_dict(self, event: ExecutionEvent) -> dict[str, Any]:
        """Serialize an ExecutionEvent to a JSON-serializable dict."""
        return {
            "event_id": event.event_id,
            "execution_id": event.execution_id,
            "from_state": event.from_state,
            "to_state": event.to_state,
            "reason": event.reason,
            "timestamp": event.timestamp,
            "metadata": event.metadata,
        }

    def event_from_dict(self, data: dict[str, Any]) -> ExecutionEvent:
        """Deserialize a dict to an ExecutionEvent."""
        return ExecutionEvent(
            event_id=data["event_id"],
            execution_id=data["execution_id"],
            from_state=data["from_state"],
            to_state=data["to_state"],
            reason=data.get("reason", ""),
            timestamp=data.get("timestamp", 0.0),
            metadata=data.get("metadata", {}),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
