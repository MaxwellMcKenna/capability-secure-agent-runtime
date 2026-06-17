"""
Authority and risk narrative model for the AI-native substrate.

Provides a bounded model that answers: who can do what, why, until when,
through which policy, and with what rollback. All state transitions are
explicit and recorded for later inspection, replay, or verification.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.emergency_stop import EmergencyStop
from agent_environment_lab.ai_native.policy_engine import (
    PolicyEngine,
    PolicyAction,
    PolicyResult,
    ConstraintContext,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_NARRATIVE_STATUSES = frozenset({
    "pending",
    "authorized",
    "denied",
    "expired",
    "revoked",
})

VALID_NARRATIVE_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"authorized", "denied", "expired", "revoked"}),
    "authorized": frozenset({"revoked", "expired"}),
    "denied": frozenset(),
    "expired": frozenset({"revoked"}),
    "revoked": frozenset(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class NarrativeError(Exception):
    """Base exception for narrative model errors."""
    pass


class InvalidStatusTransitionError(NarrativeError):
    """Raised when an invalid status transition is attempted."""
    pass


class NarrativeNotFoundError(NarrativeError):
    """Raised when a narrative record is not found."""
    pass


class AuthorityDeniedError(NarrativeError):
    """Raised when authority is denied."""
    pass


class PolicyDeniedError(NarrativeError):
    """Raised when policy evaluation fails."""
    pass


class StopTriggeredError(NarrativeError):
    """Raised when an emergency stop blocks the operation."""
    pass


class RollbackError(NarrativeError):
    """Raised when rollback fails."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class NarrativeRequest:
    """Input to request an authority narrative evaluation."""
    narrative_id: str
    actor_id: str
    intent_id: str
    action_type: str
    target: str
    reason: str = ""
    expires_at: str = ""  # ISO timestamp
    policy_refs: list[str] = field(default_factory=list)
    rollback_plan: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class NarrativeRecord:
    """Persisted authority narrative with state transitions."""
    narrative_id: str
    actor_id: str
    intent_id: str
    action_type: str
    target: str
    reason: str
    expires_at: str
    policy_refs: list[str]
    rollback_plan: dict[str, Any]
    status: str  # one of VALID_NARRATIVE_STATUSES
    grant_id: Optional[str] = None
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> NarrativeRecord:
        """Deserialize from a dict."""
        return cls(
            narrative_id=data["narrative_id"],
            actor_id=data["actor_id"],
            intent_id=data["intent_id"],
            action_type=data["action_type"],
            target=data["target"],
            reason=data.get("reason", ""),
            expires_at=data.get("expires_at", ""),
            policy_refs=data.get("policy_refs", []),
            rollback_plan=data.get("rollback_plan", {}),
            status=data["status"],
            grant_id=data.get("grant_id"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


@dataclass
class NarrativeEvent:
    """A state transition event for a narrative."""
    event_id: str
    narrative_id: str
    from_status: str
    to_status: str
    reason: str
    timestamp: float  # Unix timestamp
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_timestamp() -> float:
    import time
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_transition(from_status: str, to_status: str) -> None:
    allowed = VALID_NARRATIVE_TRANSITIONS.get(from_status)
    if allowed is None or to_status not in allowed:
        raise InvalidStatusTransitionError(
            f"Cannot transition narrative from '{from_status}' to '{to_status}'"
        )


# ---------------------------------------------------------------------------
# NarrativeService
# ---------------------------------------------------------------------------


class NarrativeService:
    """
    Service that processes authority narratives: evaluating who can do what,
    why, until when, through which policy, and with what rollback.

    All state transitions are recorded as events for later inspection, replay,
    or verification.
    """

    def __init__(
        self,
        db_path: str = ":memory:",
        wallet: CapabilityWallet | None = None,
        policy_engine: PolicyEngine | None = None,
        causal_ledger: CausalLedger | None = None,
        emergency_stop: EmergencyStop | None = None,
    ) -> None:
        self._db_path = db_path
        self._wallet = wallet
        self._policy_engine = policy_engine
        self._causal_ledger = causal_ledger
        self._emergency_stop = emergency_stop

        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS authority_narratives (
                narrative_id TEXT PRIMARY KEY,
                actor_id TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                action_type TEXT NOT NULL,
                target TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                expires_at TEXT NOT NULL DEFAULT '',
                policy_refs TEXT NOT NULL DEFAULT '[]',
                rollback_plan TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'pending',
                grant_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS narrative_events (
                event_id TEXT PRIMARY KEY,
                narrative_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (narrative_id) REFERENCES authority_narratives(narrative_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_narratives_status
            ON authority_narratives(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_narrative_events_narrative
            ON narrative_events(narrative_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def submit(self, request: NarrativeRequest) -> NarrativeRecord:
        """Submit a new authority narrative request (status pending)."""
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO authority_narratives
               (narrative_id, actor_id, intent_id, action_type, target,
                reason, expires_at, policy_refs, rollback_plan,
                status, created_at, updated_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
            (
                request.narrative_id,
                request.actor_id,
                request.intent_id,
                request.action_type,
                request.target,
                request.reason,
                request.expires_at,
                json.dumps(request.policy_refs, sort_keys=True),
                json.dumps(request.rollback_plan, sort_keys=True),
                now,
                now,
                json.dumps(request.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

        record = NarrativeRecord(
            narrative_id=request.narrative_id,
            actor_id=request.actor_id,
            intent_id=request.intent_id,
            action_type=request.action_type,
            target=request.target,
            reason=request.reason,
            expires_at=request.expires_at,
            policy_refs=list(request.policy_refs),
            rollback_plan=dict(request.rollback_plan),
            status="pending",
            created_at=now,
            updated_at=now,
            metadata=request.metadata,
        )
        self._record_event(record.narrative_id, "", "pending", "submitted")
        return record

    def get(self, narrative_id: str) -> Optional[NarrativeRecord]:
        """Retrieve a narrative record by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM authority_narratives WHERE narrative_id = ?",
            (narrative_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def require(self, narrative_id: str) -> NarrativeRecord:
        """Retrieve a narrative record or raise NarrativeNotFoundError."""
        record = self.get(narrative_id)
        if record is None:
            raise NarrativeNotFoundError(f"Narrative '{narrative_id}' not found")
        return record

    def list(
        self,
        status: Optional[str] = None,
        actor_id: Optional[str] = None,
        intent_id: Optional[str] = None,
    ) -> list[NarrativeRecord]:
        """List narratives with optional filters."""
        cur = self._conn.cursor()
        query = "SELECT * FROM authority_narratives WHERE 1=1"
        params: list[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        if actor_id is not None:
            query += " AND actor_id = ?"
            params.append(actor_id)
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        query += " ORDER BY created_at DESC"
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Authorization
    # ------------------------------------------------------------------

    def authorize(
        self,
        narrative_id: str,
        grant_id: str,
        policy_context: Optional[ConstraintContext] = None,
    ) -> NarrativeRecord:
        """
        Authorize a narrative after checking capability, policy, and stops.

        Args:
            narrative_id: The narrative ID.
            grant_id: The wallet grant ID that covers the action.
            policy_context: Optional constraint context for policy evaluation.

        Returns:
            The updated NarrativeRecord with status 'authorized'.

        Raises:
            AuthorityDeniedError: If the grant does not cover the action.
            PolicyDeniedError: If policy evaluation fails.
            StopTriggeredError: If an emergency stop blocks the action.
            InvalidStatusTransitionError: If the narrative is not pending.
        """
        record = self.require(narrative_id)
        if record.status != "pending":
            raise InvalidStatusTransitionError(
                f"Narrative '{narrative_id}' is not pending (status={record.status})"
            )

        # 1. Capability check via wallet
        if self._wallet is not None:
            grant = self._wallet.require(grant_id)
            # Check that grant allows the requested action
            all_actions = set(grant.allowed_actions)
            if "*" not in all_actions and record.action_type not in all_actions:
                raise AuthorityDeniedError(
                    f"Grant '{grant_id}' does not cover action '{record.action_type}'"
                )
            # Check expiry
            try:
                expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
                if expires.tzinfo is None:
                    raise ValueError
            except (ValueError, AttributeError):
                raise AuthorityDeniedError(f"Grant '{grant_id}' has malformed expiry")
            if datetime.now(timezone.utc) > expires:
                raise AuthorityDeniedError(f"Grant '{grant_id}' has expired")
        else:
            # Without a wallet we cannot verify capability; raise error
            raise AuthorityDeniedError("No CapabilityWallet provided; cannot verify grant")

        # 2. Emergency stop check
        if self._emergency_stop is not None:
            stopped, stop_record = self._emergency_stop.is_stopped(
                agent_id=record.actor_id,
                intent_id=record.intent_id,
                capability_id=grant_id,
            )
            if stopped and stop_record is not None:
                raise StopTriggeredError(
                    f"Emergency stop '{stop_record.stop_id}' blocks action: {stop_record.reason}"
                )

        # 3. Policy evaluation
        if self._policy_engine is not None:
            action = PolicyAction(
                action_id=record.narrative_id,
                domain="command",  # could be inferred from action_type but we'll default
                action_type=record.action_type,
                actor=record.actor_id,
                target=record.target,
                payload={"grant_id": grant_id},
                metadata={
                    "narrative_id": narrative_id,
                    "intent_id": record.intent_id,
                },
            )
            result = self._policy_engine.evaluate(action, context=policy_context)
            if not result.allowed:
                raise PolicyDeniedError(
                    f"Policy denied: {result.reason}"
                )

        # 4. All checks passed: transition to authorized
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE authority_narratives
               SET status = 'authorized', grant_id = ?, updated_at = ?
               WHERE narrative_id = ?""",
            (grant_id, now, narrative_id),
        )
        self._conn.commit()

        self._record_event(narrative_id, "pending", "authorized", f"Grant {grant_id}")

        # Log to causal ledger if available
        if self._causal_ledger is not None:
            self._causal_ledger.append(
                event_type="narrative.authorized",
                actor_id=record.actor_id,
                intent_id=record.intent_id,
                object_ref=make_object_ref("constraint", narrative_id),
                authority_ref=make_object_ref("capability", grant_id),
                evidence={
                    "narrative_id": narrative_id,
                    "action_type": record.action_type,
                    "target": record.target,
                },
                after_state={"status": "authorized", "grant_id": grant_id},
                verifier="narrative_service",
                passed=True,
                metadata={"narrative_id": narrative_id},
            )

        record.status = "authorized"
        record.grant_id = grant_id
        record.updated_at = now
        return record

    def deny(
        self,
        narrative_id: str,
        reason: str = "",
    ) -> NarrativeRecord:
        """Deny a pending narrative."""
        record = self.require(narrative_id)
        if record.status != "pending":
            raise InvalidStatusTransitionError(
                f"Cannot deny narrative with status '{record.status}'"
            )
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE authority_narratives SET status = 'denied', updated_at = ? WHERE narrative_id = ?",
            (now, narrative_id),
        )
        self._conn.commit()
        self._record_event(narrative_id, "pending", "denied", reason=reason)
        record.status = "denied"
        record.updated_at = now
        return record

    def rollback(
        self,
        narrative_id: str,
        reason: str = "",
    ) -> NarrativeRecord:
        """
        Rollback an authorized narrative: revoke the associated grant,
        transition status to revoked.

        Raises RollbackError if the narrative was not authorized or if
        the grant revocation fails.
        """
        record = self.require(narrative_id)
        if record.status != "authorized":
            raise RollbackError(
                f"Narrative '{narrative_id}' is not authorized (status={record.status})"
            )
        if record.grant_id and self._wallet is not None:
            try:
                self._wallet.revoke(record.grant_id, reason=reason or "narrative rollback")
            except Exception as exc:
                raise RollbackError(f"Failed to revoke grant {record.grant_id}: {exc}")

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE authority_narratives SET status = 'revoked', updated_at = ? WHERE narrative_id = ?",
            (now, narrative_id),
        )
        self._conn.commit()
        self._record_event(narrative_id, "authorized", "revoked", reason=reason)

        # Log rollback
        if self._causal_ledger is not None and record.grant_id:
            self._causal_ledger.append(
                event_type="narrative.rolled_back",
                actor_id=record.actor_id,
                intent_id=record.intent_id,
                object_ref=make_object_ref("constraint", narrative_id),
                authority_ref=make_object_ref("capability", record.grant_id),
                evidence={"reason": reason},
                after_state={"status": "revoked"},
                verifier="narrative_service",
                passed=True,
                metadata={"narrative_id": narrative_id, "rollback_reason": reason},
            )

        record.status = "revoked"
        record.updated_at = now
        return record

    # ------------------------------------------------------------------
    # Check (dry-run)
    # ------------------------------------------------------------------

    def check(
        self,
        request: NarrativeRequest,
        grant_id: str,
        policy_context: Optional[ConstraintContext] = None,
    ) -> tuple[bool, str]:
        """
        Dry-run authorization checks without persisting state.

        Returns (allowed, reason) tuple.
        """
        # Check grant
        if self._wallet is not None:
            try:
                grant = self._wallet.require(grant_id)
            except KeyError:
                return (False, f"Grant '{grant_id}' not found")
            all_actions = set(grant.allowed_actions)
            if "*" not in all_actions and request.action_type not in all_actions:
                return (False, f"Grant does not cover action '{request.action_type}'")
            try:
                expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
                if expires.tzinfo is None:
                    raise ValueError
            except (ValueError, AttributeError):
                return (False, f"Grant '{grant_id}' has malformed expiry")
            if datetime.now(timezone.utc) > expires:
                return (False, f"Grant '{grant_id}' has expired")
        else:
            return (False, "No CapabilityWallet provided")

        # Check stop
        if self._emergency_stop is not None:
            stopped, stop_record = self._emergency_stop.is_stopped(
                agent_id=request.actor_id,
                intent_id=request.intent_id,
                capability_id=grant_id,
            )
            if stopped and stop_record is not None:
                return (False, f"Emergency stop '{stop_record.stop_id}' blocks action: {stop_record.reason}")

        # Check policy
        if self._policy_engine is not None:
            action = PolicyAction(
                action_id=request.narrative_id,
                domain="command",
                action_type=request.action_type,
                actor=request.actor_id,
                target=request.target,
                payload={"grant_id": grant_id},
                metadata={"narrative_id": request.narrative_id},
            )
            result = self._policy_engine.evaluate(action, context=policy_context)
            if not result.allowed:
                return (False, f"Policy denied: {result.reason}")

        return (True, "All checks passed")

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def events(self, narrative_id: Optional[str] = None) -> list[NarrativeEvent]:
        """Return all events, optionally filtered by narrative_id."""
        cur = self._conn.cursor()
        if narrative_id is not None:
            cur.execute(
                "SELECT * FROM narrative_events WHERE narrative_id = ? ORDER BY timestamp ASC",
                (narrative_id,),
            )
        else:
            cur.execute("SELECT * FROM narrative_events ORDER BY timestamp ASC")
        rows = cur.fetchall()
        return [self._row_to_event(row) for row in rows]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _row_to_record(self, row: sqlite3.Row) -> NarrativeRecord:
        return NarrativeRecord(
            narrative_id=row["narrative_id"],
            actor_id=row["actor_id"],
            intent_id=row["intent_id"],
            action_type=row["action_type"],
            target=row["target"],
            reason=row["reason"],
            expires_at=row["expires_at"],
            policy_refs=json.loads(row["policy_refs"]),
            rollback_plan=json.loads(row["rollback_plan"]),
            status=row["status"],
            grant_id=row["grant_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> NarrativeEvent:
        return NarrativeEvent(
            event_id=row["event_id"],
            narrative_id=row["narrative_id"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    def _record_event(
        self,
        narrative_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        event_id = _generate_id()
        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO narrative_events
               (event_id, narrative_id, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                event_id,
                narrative_id,
                from_status,
                to_status,
                reason,
                now,
                json.dumps(metadata or {}, sort_keys=True),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
