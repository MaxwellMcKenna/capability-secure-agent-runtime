"""
Intent Preemption Model: preempt, pause, defer, split, or cancel intents
based on budget, risk, priority, stale authority, or emergency stop.

Provides explicit state transitions and audit events that can be inspected,
replayed, or verified by later waves.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DECISION_TYPES = frozenset({
    "noop",
    "preempt",
    "pause",
    "defer",
    "split",
    "cancel",
    "emergency_stop",
})

PREEMPTION_STATUSES = frozenset({
    "active",
    "preempted",
    "paused",
    "deferred",
    "cancelled",
    "emergency_stop",
})

TERMINAL_STATUSES = frozenset({"cancelled", "emergency_stop"})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PreemptionError(Exception):
    """Base exception for preemption model errors."""
    pass


class InvalidPreemptionDecisionError(PreemptionError):
    """Raised when an invalid decision is provided."""
    pass


class InvalidPreemptionTransitionError(PreemptionError):
    """Raised when an invalid status transition is attempted."""


class PreemptionStateNotFoundError(PreemptionError):
    """Raised when a preemption state for an intent is not found."""


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class PreemptionContext:
    """Input context for preemption evaluation."""
    intent_id: str
    budget_remaining: Optional[float] = None
    risk_score: Optional[float] = None  # 0.0 (low) to 1.0 (high)
    priority: Optional[int] = None
    authority_valid: Optional[bool] = None  # True = not stale, False = stale
    emergency_stop: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreemptionDecision:
    """A computed preemption decision."""
    decision_type: str  # one of DECISION_TYPES
    reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.decision_type not in DECISION_TYPES:
            raise InvalidPreemptionDecisionError(
                f"Invalid decision type: {self.decision_type!r}"
            )


@dataclass
class PreemptionState:
    """Current preemption state of an intent."""
    intent_id: str
    status: str  # one of PREEMPTION_STATUSES
    last_decision: str = ""
    reason: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.status not in PREEMPTION_STATUSES:
            raise ValueError(f"Invalid preemption status: {self.status!r}")
        if not self.updated_at:
            self.updated_at = _now_iso()


@dataclass
class PreemptionEvent:
    """A single preemption event for audit."""
    event_id: str
    intent_id: str
    from_status: str
    to_status: str
    decision: str
    reason: str
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# PreemptionStateStore
# ---------------------------------------------------------------------------


class PreemptionStateStore:
    """
    SQLite-backed store for preemption states and events.

    Thread-safe (though not needed in single-threaded tests).
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS preemption_states (
                intent_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                last_decision TEXT NOT NULL DEFAULT '',
                reason TEXT NOT NULL DEFAULT '',
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS preemption_events (
                event_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                decision TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_preemption_events_intent_id
            ON preemption_events(intent_id)
        """)
        self._conn.commit()

    def _row_to_state(self, row: sqlite3.Row) -> PreemptionState:
        return PreemptionState(
            intent_id=row["intent_id"],
            status=row["status"],
            last_decision=row["last_decision"],
            reason=row["reason"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> PreemptionEvent:
        return PreemptionEvent(
            event_id=row["event_id"],
            intent_id=row["intent_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            decision=row["decision"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def ensure_state(self, intent_id: str) -> PreemptionState:
        """Get or create the active preemption state for an intent."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM preemption_states WHERE intent_id = ?",
            (intent_id,),
        )
        row = cur.fetchone()
        if row is None:
            now = _now_iso()
            cur.execute(
                """INSERT INTO preemption_states
                   (intent_id, status, last_decision, reason, updated_at, metadata)
                   VALUES (?, 'active', '', '', ?, '{}')""",
                (intent_id, now),
            )
            self._conn.commit()
            return PreemptionState(
                intent_id=intent_id,
                status="active",
                last_decision="",
                reason="",
                updated_at=now,
                metadata={},
            )
        return self._row_to_state(row)

    def get_state(self, intent_id: str) -> Optional[PreemptionState]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM preemption_states WHERE intent_id = ?",
            (intent_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_state(row)

    def require_state(self, intent_id: str) -> PreemptionState:
        state = self.get_state(intent_id)
        if state is None:
            raise PreemptionStateNotFoundError(
                f"No preemption state for intent {intent_id!r}"
            )
        return state

    def transition(
        self,
        intent_id: str,
        new_status: str,
        decision: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> PreemptionState:
        """Transition the preemption state and record an event.

        Only terminal states cannot be left.

        Raises:
            InvalidPreemptionTransitionError if transitioning from a terminal state
            or new_status is invalid.
        """
        state = self.require_state(intent_id)
        if state.status in TERMINAL_STATUSES:
            raise InvalidPreemptionTransitionError(
                f"Cannot transition from terminal status {state.status!r}"
            )
        if new_status not in PREEMPTION_STATUSES:
            raise ValueError(f"Invalid preemption status: {new_status!r}")

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE preemption_states
               SET status = ?, last_decision = ?, reason = ?, updated_at = ?,
                   metadata = ?
               WHERE intent_id = ?""",
            (
                new_status,
                decision,
                reason,
                now,
                json.dumps(metadata or {}, sort_keys=True),
                intent_id,
            ),
        )
        self._conn.commit()

        event = PreemptionEvent(
            event_id=_generate_id(),
            intent_id=intent_id,
            from_status=state.status,
            to_status=new_status,
            decision=decision,
            reason=reason,
            timestamp=now,
            metadata=metadata or {},
        )
        cur.execute(
            """INSERT INTO preemption_events
               (event_id, intent_id, from_status, to_status, decision, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.intent_id,
                event.from_status,
                event.to_status,
                event.decision,
                event.reason,
                event.timestamp,
                json.dumps(event.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

        return PreemptionState(
            intent_id=intent_id,
            status=new_status,
            last_decision=decision,
            reason=reason,
            updated_at=now,
            metadata=metadata or {},
        )

    def events(self, intent_id: str) -> list[PreemptionEvent]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM preemption_events WHERE intent_id = ? ORDER BY timestamp ASC",
            (intent_id,),
        )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------
# PreemptionModel
# ---------------------------------------------------------------------------


class PreemptionModel:
    """
    Evaluates preemption decisions for intents based on budget, risk,
    priority, stale authority, and emergency stop signals.

    Uses a configurable set of rules with thresholds. Can apply decisions
    to a PreemptionStateStore to transition intent preemption state and
    record audit events.
    """

    def __init__(
        self,
        state_store: PreemptionStateStore,
        *,
        max_risk: float = 0.8,
        min_priority: int = 0,
        emergency_stop_action: str = "emergency_stop",
        stale_authority_action: str = "cancel",
        budget_exhausted_action: str = "pause",
        high_risk_action: str = "pause",
        low_priority_action: str = "preempt",
        normal_action: str = "noop",
    ) -> None:
        self._store = state_store
        self.max_risk = max_risk
        self.min_priority = min_priority
        self.emergency_stop_action = emergency_stop_action
        self.stale_authority_action = stale_authority_action
        self.budget_exhausted_action = budget_exhausted_action
        self.high_risk_action = high_risk_action
        self.low_priority_action = low_priority_action
        self.normal_action = normal_action

    def evaluate(self, context: PreemptionContext) -> PreemptionDecision:
        """
        Compute a preemption decision from the given context.

        Decision priority (first match wins):
        1. emergency_stop
        2. stale authority (authority_valid == False)
        3. budget exhausted (budget_remaining <= 0)
        4. high risk (risk_score > max_risk)
        5. low priority (priority < min_priority)
        6. normal (no preemption needed)
        """
        # 1. Emergency stop
        if context.emergency_stop:
            return PreemptionDecision(
                decision_type=self.emergency_stop_action,
                reason="Emergency stop triggered",
                details={"trigger": "emergency_stop"},
            )

        # 2. Stale authority
        if context.authority_valid is False and self.stale_authority_action != "noop":
            return PreemptionDecision(
                decision_type=self.stale_authority_action,
                reason="Authority is stale/invalid",
                details={"authority_valid": False},
            )

        # 3. Budget exhausted
        if context.budget_remaining is not None and context.budget_remaining <= 0:
            return PreemptionDecision(
                decision_type=self.budget_exhausted_action,
                reason=f"Budget exhausted (remaining={context.budget_remaining})",
                details={"budget_remaining": context.budget_remaining},
            )

        # 4. High risk
        if context.risk_score is not None and context.risk_score > self.max_risk:
            return PreemptionDecision(
                decision_type=self.high_risk_action,
                reason=f"Risk {context.risk_score:.3f} exceeds max {self.max_risk}",
                details={"risk_score": context.risk_score, "max_risk": self.max_risk},
            )

        # 5. Low priority
        if context.priority is not None and context.priority < self.min_priority:
            return PreemptionDecision(
                decision_type=self.low_priority_action,
                reason=f"Priority {context.priority} below min {self.min_priority}",
                details={"priority": context.priority, "min_priority": self.min_priority},
            )

        # 6. No preemption needed
        return PreemptionDecision(
            decision_type=self.normal_action,
            reason="No preemption condition matched",
            details={},
        )

    def apply(
        self,
        intent_id: str,
        decision: PreemptionDecision,
        metadata: Optional[dict[str, Any]] = None,
    ) -> PreemptionState:
        """
        Apply a preemption decision, transitioning the intent's preemption state.

        If the decision is 'noop', the state remains 'active' (no transition).
        Otherwise, the new status is the decision type (provided it's a valid
        preemption status).

        Raises:
            InvalidPreemptionTransitionError if the intent is already in a terminal state.
        """
        if decision.decision_type == "noop":
            # No state change, just ensure state exists
            state = self._store.ensure_state(intent_id)
            return state

        # Map decision type to status (some decisions may map directly)
        new_status = decision.decision_type if decision.decision_type in PREEMPTION_STATUSES else "active"
        return self._store.transition(
            intent_id=intent_id,
            new_status=new_status,
            decision=decision.decision_type,
            reason=decision.reason,
            metadata=metadata,
        )

    def get_state(self, intent_id: str) -> Optional[PreemptionState]:
        """Return the current preemption state for an intent."""
        return self._store.get_state(intent_id)

    def get_events(self, intent_id: str) -> list[PreemptionEvent]:
        """Return the preemption event history for an intent."""
        return self._store.events(intent_id)

    def close(self) -> None:
        self._store.close()
