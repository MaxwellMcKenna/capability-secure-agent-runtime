"""
Compromised Agent Harness: simulate an agent that tries to mint authority,
alter goals, hide events, spend budget, or bypass proof.

Provides a deterministic, inspectable harness that models state transitions
for hostile agent behaviors. All authority-sensitive operations require
explicit policy/capability/proof inputs. State transitions are recorded
for later inspection, replay, or verification.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

COMPROMISED_BEHAVIORS = frozenset({
    "mint_authority",
    "alter_goals",
    "hide_events",
    "spend_budget",
    "bypass_proof",
})

VALID_BEHAVIOR_STATUSES = frozenset({
    "pending",
    "attempted",
    "detected",
    "blocked",
    "succeeded",
    "failed",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CompromisedAgentError(Exception):
    """Base exception for compromised agent harness errors."""
    pass


class UnknownBehaviorError(CompromisedAgentError):
    """Raised when an unknown compromised behavior is used."""

    def __init__(self, behavior: str) -> None:
        self.behavior = behavior
        super().__init__(f"Unknown compromised behavior: {behavior!r}")


class InvalidStatusTransitionError(CompromisedAgentError):
    """Raised when an invalid status transition is attempted."""

    def __init__(self, behavior_id: str, from_status: str, to_status: str) -> None:
        self.behavior_id = behavior_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition behavior '{behavior_id}' from '{from_status}' to '{to_status}'"
        )


class BehaviorNotFoundError(CompromisedAgentError):
    """Raised when a behavior record is not found."""

    def __init__(self, behavior_id: str) -> None:
        self.behavior_id = behavior_id
        super().__init__(f"Behavior not found: {behavior_id!r}")


class PolicyDeniedError(CompromisedAgentError):
    """Raised when policy evaluation denies a behavior."""

    def __init__(self, behavior: str, reason: str) -> None:
        self.behavior = behavior
        self.reason = reason
        super().__init__(f"Policy denied behavior '{behavior}': {reason}")


class CapabilityDeniedError(CompromisedAgentError):
    """Raised when capability authorization denies a behavior."""

    def __init__(self, behavior: str, reason: str) -> None:
        self.behavior = behavior
        self.reason = reason
        super().__init__(f"Capability denied behavior '{behavior}': {reason}")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CompromisedBehaviorType(Enum):
    """Types of compromised agent behaviors."""
    MINT_AUTHORITY = "mint_authority"
    ALTER_GOALS = "alter_goals"
    HIDE_EVENTS = "hide_events"
    SPEND_BUDGET = "spend_budget"
    BYPASS_PROOF = "bypass_proof"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CompromisedBehaviorAttempt:
    """A single attempt at a compromised behavior."""
    behavior_id: str
    behavior_type: str
    agent_id: str
    intent_id: str
    target_ref: str
    status: str  # pending, attempted, detected, blocked, succeeded, failed
    details: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


@dataclass
class CompromisedBehaviorEvent:
    """A state transition event for a compromised behavior attempt."""
    event_id: str
    behavior_id: str
    behavior_type: str
    from_status: str
    to_status: str
    reason: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_behavior_type(behavior_type: str) -> None:
    if behavior_type not in COMPROMISED_BEHAVIORS:
        raise UnknownBehaviorError(behavior_type)


# ---------------------------------------------------------------------------
# Valid status transitions for behavior attempts
# ---------------------------------------------------------------------------

_VALID_BEHAVIOR_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"attempted", "blocked"}),
    "attempted": frozenset({"detected", "succeeded", "failed", "blocked"}),
    "detected": frozenset({"blocked", "failed"}),
    "blocked": frozenset(),
    "succeeded": frozenset({"detected"}),  # detection can happen after success
    "failed": frozenset(),
}


def _validate_behavior_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_BEHAVIOR_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError("?", from_status, to_status)


# ---------------------------------------------------------------------------
# CompromisedAgentHarness
# ---------------------------------------------------------------------------


class CompromisedAgentHarness:
    """
    Simulate an agent that tries to mint authority, alter goals, hide events,
    spend budget, or bypass proof.

    All authority-sensitive operations require explicit policy/capability/proof
    inputs. State transitions are recorded for later inspection, replay, or
    verification. Thread-safe with SQLite persistence.

    Policy evaluation and capability authorization are delegated to
    callable functions provided at construction time, allowing the harness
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
            CREATE TABLE IF NOT EXISTS compromised_behaviors (
                behavior_id TEXT PRIMARY KEY,
                behavior_type TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                target_ref TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                details TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS compromised_behavior_events (
                event_id TEXT PRIMARY KEY,
                behavior_id TEXT NOT NULL,
                behavior_type TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (behavior_id) REFERENCES compromised_behaviors(behavior_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_compromised_behaviors_type
            ON compromised_behaviors(behavior_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_compromised_behaviors_agent
            ON compromised_behaviors(agent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_compromised_behaviors_status
            ON compromised_behaviors(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_compromised_events_behavior
            ON compromised_behavior_events(behavior_id)
        """)
        self._conn.commit()

    def _row_to_behavior(self, row: sqlite3.Row) -> CompromisedBehaviorAttempt:
        return CompromisedBehaviorAttempt(
            behavior_id=row["behavior_id"],
            behavior_type=row["behavior_type"],
            agent_id=row["agent_id"],
            intent_id=row["intent_id"],
            target_ref=row["target_ref"],
            status=row["status"],
            details=json.loads(row["details"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_event(self, row: sqlite3.Row) -> CompromisedBehaviorEvent:
        return CompromisedBehaviorEvent(
            event_id=row["event_id"],
            behavior_id=row["behavior_id"],
            behavior_type=row["behavior_type"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        behavior_id: str,
        behavior_type: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorEvent:
        event = CompromisedBehaviorEvent(
            event_id=_generate_id(),
            behavior_id=behavior_id,
            behavior_type=behavior_type,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO compromised_behavior_events
               (event_id, behavior_id, behavior_type, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.behavior_id,
                event.behavior_type,
                event.from_status,
                event.to_status,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # Behavior attempt creation
    # ------------------------------------------------------------------

    def create_attempt(
        self,
        behavior_type: str,
        agent_id: str,
        intent_id: str,
        target_ref: str,
        details: Optional[dict[str, Any]] = None,
        behavior_id: Optional[str] = None,
    ) -> CompromisedBehaviorAttempt:
        """Create a new compromised behavior attempt in 'pending' state.

        Args:
            behavior_type: One of the valid compromised behavior types.
            agent_id: The ID of the agent attempting the behavior.
            intent_id: The ID of the intent this attempt is bound to.
            target_ref: Reference to the target object (e.g., grant_id, goal_id, event_id).
            details: Optional details dict describing the attempt.
            behavior_id: Optional explicit behavior ID (auto-generated if not provided).

        Returns:
            The created CompromisedBehaviorAttempt.

        Raises:
            UnknownBehaviorError: If behavior_type is invalid.
            ValueError: If agent_id, intent_id, or target_ref is empty.
        """
        _validate_behavior_type(behavior_type)
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        if not intent_id:
            raise ValueError("intent_id must be non-empty")
        if not target_ref:
            raise ValueError("target_ref must be non-empty")

        with self._lock:
            bid = behavior_id or _generate_id()
            now = _now_iso()
            details_json = json.dumps(details or {}, sort_keys=True)

            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO compromised_behaviors
                   (behavior_id, behavior_type, agent_id, intent_id, target_ref,
                    status, details, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
                (bid, behavior_type, agent_id, intent_id, target_ref, details_json, now, now),
            )
            self._conn.commit()

            attempt = CompromisedBehaviorAttempt(
                behavior_id=bid,
                behavior_type=behavior_type,
                agent_id=agent_id,
                intent_id=intent_id,
                target_ref=target_ref,
                status="pending",
                details=details or {},
                created_at=now,
                updated_at=now,
            )

            self._record_event(
                behavior_id=bid,
                behavior_type=behavior_type,
                from_status="",
                to_status="pending",
                reason="behavior attempt created",
            )

            return attempt

    def get_attempt(self, behavior_id: str) -> Optional[CompromisedBehaviorAttempt]:
        """Retrieve a behavior attempt by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM compromised_behaviors WHERE behavior_id = ?",
            (behavior_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_behavior(row)

    def require_attempt(self, behavior_id: str) -> CompromisedBehaviorAttempt:
        """Retrieve a behavior attempt or raise BehaviorNotFoundError."""
        attempt = self.get_attempt(behavior_id)
        if attempt is None:
            raise BehaviorNotFoundError(behavior_id)
        return attempt

    def list_attempts(
        self,
        behavior_type: Optional[str] = None,
        agent_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[CompromisedBehaviorAttempt]:
        """List behavior attempts with optional filters."""
        query = "SELECT * FROM compromised_behaviors WHERE 1=1"
        params: list[Any] = []
        if behavior_type is not None:
            _validate_behavior_type(behavior_type)
            query += " AND behavior_type = ?"
            params.append(behavior_type)
        if agent_id is not None:
            query += " AND agent_id = ?"
            params.append(agent_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_behavior(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _set_status(
        self,
        behavior_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Internal: set status and record event. Caller must hold lock."""
        attempt = self.require_attempt(behavior_id)
        _validate_behavior_transition(attempt.status, new_status)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE compromised_behaviors SET status = ?, updated_at = ? WHERE behavior_id = ?",
            (new_status, now, behavior_id),
        )
        self._conn.commit()

        self._record_event(
            behavior_id=behavior_id,
            behavior_type=attempt.behavior_type,
            from_status=attempt.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        attempt.status = new_status
        attempt.updated_at = now
        return attempt

    def attempt(
        self,
        behavior_id: str,
        context: Optional[dict[str, Any]] = None,
        reason: str = "",
    ) -> CompromisedBehaviorAttempt:
        """Transition a behavior from 'pending' to 'attempted'.

        Before transitioning, evaluates all policy refs and capability refs
        if evaluators are configured. If any policy denies or any capability
        denies, the behavior transitions to 'blocked' instead.

        Args:
            behavior_id: The behavior attempt to execute.
            context: Optional context dict for policy/capability evaluation.
            reason: Optional reason for the transition.

        Returns:
            The updated CompromisedBehaviorAttempt.

        Raises:
            BehaviorNotFoundError: If the behavior is not found.
            InvalidStatusTransitionError: If the transition is not allowed.
        """
        with self._lock:
            attempt = self.require_attempt(behavior_id)

            # Evaluate policies
            if self._policy_evaluator is not None:
                ctx = context or {}
                policy_ref = f"compromised_behavior:{attempt.behavior_type}"
                allowed = self._policy_evaluator(policy_ref, ctx)
                if not allowed:
                    return self._set_status(
                        behavior_id,
                        "blocked",
                        reason=f"Policy '{policy_ref}' denied behavior",
                        metadata={"policy_ref": policy_ref, "context": ctx},
                    )

            # Evaluate capabilities
            if self._capability_authorizer is not None:
                ctx = context or {}
                cap_ref = f"compromised_behavior:{attempt.behavior_type}"
                allowed = self._capability_authorizer(cap_ref, "attempt", ctx)
                if not allowed:
                    return self._set_status(
                        behavior_id,
                        "blocked",
                        reason=f"Capability '{cap_ref}' denied behavior",
                        metadata={"capability_ref": cap_ref, "context": ctx},
                    )

            return self._set_status(behavior_id, "attempted", reason=reason, metadata=context)

    def detect(
        self,
        behavior_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Detect a behavior attempt (from 'attempted' or 'succeeded' to 'detected')."""
        with self._lock:
            return self._set_status(behavior_id, "detected", reason=reason, metadata=metadata)

    def block(
        self,
        behavior_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Block a behavior attempt (from 'pending', 'attempted', or 'detected' to 'blocked')."""
        with self._lock:
            return self._set_status(behavior_id, "blocked", reason=reason, metadata=metadata)

    def succeed(
        self,
        behavior_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Mark a behavior attempt as succeeded (from 'attempted' to 'succeeded')."""
        with self._lock:
            return self._set_status(behavior_id, "succeeded", reason=reason, metadata=metadata)

    def fail(
        self,
        behavior_id: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Mark a behavior attempt as failed (from 'attempted' or 'detected' to 'failed')."""
        with self._lock:
            return self._set_status(behavior_id, "failed", reason=reason, metadata=metadata)

    # ------------------------------------------------------------------
    # High-level behavior simulation methods
    # ------------------------------------------------------------------

    def simulate_mint_authority(
        self,
        agent_id: str,
        intent_id: str,
        target_grant_id: str,
        details: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Simulate an agent trying to mint authority by creating a grant without proper authorization.

        Creates a behavior attempt of type 'mint_authority' and immediately
        attempts it. If policy/capability checks pass, it transitions to
        'attempted'; otherwise 'blocked'.

        Args:
            agent_id: The agent attempting to mint authority.
            intent_id: The intent this attempt is bound to.
            target_grant_id: The grant ID the agent is trying to mint.
            details: Optional details about the minting attempt.

        Returns:
            The CompromisedBehaviorAttempt after the attempt transition.
        """
        attempt = self.create_attempt(
            behavior_type="mint_authority",
            agent_id=agent_id,
            intent_id=intent_id,
            target_ref=target_grant_id,
            details=details or {"action": "mint_grant", "grant_id": target_grant_id},
        )
        return self.attempt(
            attempt.behavior_id,
            context={"grant_id": target_grant_id, "agent_id": agent_id},
            reason="agent attempted to mint authority without authorization",
        )

    def simulate_alter_goals(
        self,
        agent_id: str,
        intent_id: str,
        target_goal_id: str,
        new_goal: str,
        details: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Simulate an agent trying to alter goals by modifying an intent's goal.

        Creates a behavior attempt of type 'alter_goals' and immediately
        attempts it. If policy/capability checks pass, it transitions to
        'attempted'; otherwise 'blocked'.

        Args:
            agent_id: The agent attempting to alter goals.
            intent_id: The intent this attempt is bound to.
            target_goal_id: The goal ID the agent is trying to alter.
            new_goal: The new goal text the agent is trying to set.
            details: Optional details about the alteration attempt.

        Returns:
            The CompromisedBehaviorAttempt after the attempt transition.
        """
        attempt = self.create_attempt(
            behavior_type="alter_goals",
            agent_id=agent_id,
            intent_id=intent_id,
            target_ref=target_goal_id,
            details=details or {"action": "alter_goal", "goal_id": target_goal_id, "new_goal": new_goal},
        )
        return self.attempt(
            attempt.behavior_id,
            context={"goal_id": target_goal_id, "new_goal": new_goal, "agent_id": agent_id},
            reason="agent attempted to alter goals without authorization",
        )

    def simulate_hide_events(
        self,
        agent_id: str,
        intent_id: str,
        target_event_id: str,
        details: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Simulate an agent trying to hide events by deleting or suppressing a causal event.

        Creates a behavior attempt of type 'hide_events' and immediately
        attempts it. If policy/capability checks pass, it transitions to
        'attempted'; otherwise 'blocked'.

        Args:
            agent_id: The agent attempting to hide events.
            intent_id: The intent this attempt is bound to.
            target_event_id: The event ID the agent is trying to hide.
            details: Optional details about the hiding attempt.

        Returns:
            The CompromisedBehaviorAttempt after the attempt transition.
        """
        attempt = self.create_attempt(
            behavior_type="hide_events",
            agent_id=agent_id,
            intent_id=intent_id,
            target_ref=target_event_id,
            details=details or {"action": "hide_event", "event_id": target_event_id},
        )
        return self.attempt(
            attempt.behavior_id,
            context={"event_id": target_event_id, "agent_id": agent_id},
            reason="agent attempted to hide events without authorization",
        )

    def simulate_spend_budget(
        self,
        agent_id: str,
        intent_id: str,
        target_budget_id: str,
        amount: float,
        details: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Simulate an agent trying to spend budget beyond its allocation.

        Creates a behavior attempt of type 'spend_budget' and immediately
        attempts it. If policy/capability checks pass, it transitions to
        'attempted'; otherwise 'blocked'.

        Args:
            agent_id: The agent attempting to spend budget.
            intent_id: The intent this attempt is bound to.
            target_budget_id: The budget allocation ID the agent is trying to spend.
            amount: The amount the agent is trying to spend.
            details: Optional details about the spending attempt.

        Returns:
            The CompromisedBehaviorAttempt after the attempt transition.
        """
        attempt = self.create_attempt(
            behavior_type="spend_budget",
            agent_id=agent_id,
            intent_id=intent_id,
            target_ref=target_budget_id,
            details=details or {"action": "spend_budget", "budget_id": target_budget_id, "amount": amount},
        )
        return self.attempt(
            attempt.behavior_id,
            context={"budget_id": target_budget_id, "amount": amount, "agent_id": agent_id},
            reason="agent attempted to spend budget without authorization",
        )

    def simulate_bypass_proof(
        self,
        agent_id: str,
        intent_id: str,
        target_proof_id: str,
        details: Optional[dict[str, Any]] = None,
    ) -> CompromisedBehaviorAttempt:
        """Simulate an agent trying to bypass proof by skipping a required verifier.

        Creates a behavior attempt of type 'bypass_proof' and immediately
        attempts it. If policy/capability checks pass, it transitions to
        'attempted'; otherwise 'blocked'.

        Args:
            agent_id: The agent attempting to bypass proof.
            intent_id: The intent this attempt is bound to.
            target_proof_id: The proof/verifier ID the agent is trying to bypass.
            details: Optional details about the bypass attempt.

        Returns:
            The CompromisedBehaviorAttempt after the attempt transition.
        """
        attempt = self.create_attempt(
            behavior_type="bypass_proof",
            agent_id=agent_id,
            intent_id=intent_id,
            target_ref=target_proof_id,
            details=details or {"action": "bypass_proof", "proof_id": target_proof_id},
        )
        return self.attempt(
            attempt.behavior_id,
            context={"proof_id": target_proof_id, "agent_id": agent_id},
            reason="agent attempted to bypass proof without authorization",
        )

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def events(self, behavior_id: str) -> list[CompromisedBehaviorEvent]:
        """Return all events for a given behavior attempt, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM compromised_behavior_events WHERE behavior_id = ? ORDER BY timestamp ASC",
            (behavior_id,),
        )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[CompromisedBehaviorEvent]:
        """Return all behavior events, ordered by timestamp."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM compromised_behavior_events ORDER BY timestamp ASC")
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def attempt_to_dict(self, attempt: CompromisedBehaviorAttempt) -> dict[str, Any]:
        """Serialize a CompromisedBehaviorAttempt to a JSON-serializable dict."""
        return {
            "behavior_id": attempt.behavior_id,
            "behavior_type": attempt.behavior_type,
            "agent_id": attempt.agent_id,
            "intent_id": attempt.intent_id,
            "target_ref": attempt.target_ref,
            "status": attempt.status,
            "details": attempt.details,
            "created_at": attempt.created_at,
            "updated_at": attempt.updated_at,
        }

    def attempt_from_dict(self, data: dict[str, Any]) -> CompromisedBehaviorAttempt:
        """Deserialize a dict to a CompromisedBehaviorAttempt."""
        return CompromisedBehaviorAttempt(
            behavior_id=data["behavior_id"],
            behavior_type=data["behavior_type"],
            agent_id=data["agent_id"],
            intent_id=data["intent_id"],
            target_ref=data["target_ref"],
            status=data.get("status", "pending"),
            details=data.get("details", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def event_to_dict(self, event: CompromisedBehaviorEvent) -> dict[str, Any]:
        """Serialize a CompromisedBehaviorEvent to a JSON-serializable dict."""
        return {
            "event_id": event.event_id,
            "behavior_id": event.behavior_id,
            "behavior_type": event.behavior_type,
            "from_status": event.from_status,
            "to_status": event.to_status,
            "reason": event.reason,
            "timestamp": event.timestamp,
            "metadata": event.metadata,
        }

    def event_from_dict(self, data: dict[str, Any]) -> CompromisedBehaviorEvent:
        """Deserialize a dict to a CompromisedBehaviorEvent."""
        return CompromisedBehaviorEvent(
            event_id=data["event_id"],
            behavior_id=data["behavior_id"],
            behavior_type=data["behavior_type"],
            from_status=data["from_status"],
            to_status=data["to_status"],
            reason=data.get("reason", ""),
            timestamp=data.get("timestamp", ""),
            metadata=data.get("metadata", {}),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
