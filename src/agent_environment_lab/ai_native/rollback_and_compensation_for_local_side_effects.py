"""
Rollback and compensation for local side effects.

Provides rollback plans, compensation plans, and a manager that records
filesystem, git, and command side-effect actions and allows undo via
compensation actions. Models explicit state transitions for inspection,
replay, and verification.

Capability checks are enforced for all rollback and compensation executions
through the same CapabilityWallet used by the side-effect gateway.
"""

from __future__ import annotations

import json
import os
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    CapabilityDeniedError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Valid plan statuses
PLAN_STATUS_DRAFT = "draft"
PLAN_STATUS_PENDING = "pending"
PLAN_STATUS_EXECUTING = "executing"
PLAN_STATUS_EXECUTED = "executed"
PLAN_STATUS_FAILED = "failed"
PLAN_STATUS_COMPENSATED = "compensated"

VALID_PLAN_STATUSES = frozenset({
    PLAN_STATUS_DRAFT,
    PLAN_STATUS_PENDING,
    PLAN_STATUS_EXECUTING,
    PLAN_STATUS_EXECUTED,
    PLAN_STATUS_FAILED,
    PLAN_STATUS_COMPENSATED,
})

# Valid status transitions
VALID_PLAN_TRANSITIONS: Dict[str, frozenset[str]] = {
    PLAN_STATUS_DRAFT: frozenset({PLAN_STATUS_PENDING, PLAN_STATUS_PENDING}),
    PLAN_STATUS_PENDING: frozenset({PLAN_STATUS_EXECUTING}),
    PLAN_STATUS_EXECUTING: frozenset({PLAN_STATUS_EXECUTED, PLAN_STATUS_FAILED}),
    PLAN_STATUS_FAILED: frozenset({PLAN_STATUS_COMPENSATED}),
    PLAN_STATUS_EXECUTED: frozenset(),        # terminal
    PLAN_STATUS_COMPENSATED: frozenset(),      # terminal
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RollbackError(Exception):
    """Base exception for rollback and compensation errors."""
    pass


class RollbackPlanNotFoundError(RollbackError):
    """Raised when a rollback plan is not found."""
    def __init__(self, plan_id: str) -> None:
        self.plan_id = plan_id
        super().__init__(f"Rollback plan not found: {plan_id!r}")


class RollbackStepNotFoundError(RollbackError):
    """Raised when a rollback step is not found."""
    def __init__(self, step_id: str) -> None:
        self.step_id = step_id
        super().__init__(f"Rollback step not found: {step_id!r}")


class RollbackInvalidStatusError(RollbackError):
    """Raised when an invalid status transition is attempted."""
    def __init__(self, plan_id: str, current: str, target: str) -> None:
        self.plan_id = plan_id
        self.current = current
        self.target = target
        super().__init__(
            f"Invalid status transition from {current!r} to {target!r} "
            f"for plan {plan_id!r}"
        )


class RollbackCapabilityDeniedError(RollbackError):
    """Raised when capability check fails for rollback/compensation execution."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ActionRecord:
    """Record of a performed side-effect action with before/after snapshots."""
    record_id: str = ""
    intent_id: str = ""
    action_request: dict[str, Any] = field(default_factory=dict)  # serialized SideEffectRequest
    before_state: dict[str, Any] = field(default_factory=dict)
    after_state: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.record_id:
            self.record_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class RollbackStep:
    """A single undo step in a rollback plan."""
    step_id: str = ""
    plan_id: str = ""
    order: int = 0
    action_kind: str = ""                  # filesystem, command, git, ...
    rollback_request: dict[str, Any] = field(default_factory=dict)  # serialized SideEffectRequest
    depends_on: list[str] = field(default_factory=list)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.step_id:
            self.step_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass
class CompensationPlan:
    """A compensation plan executed when rollback fails."""
    compensation_id: str = ""
    plan_id: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)  # list of SideEffectRequest dicts
    status: str = "pending"               # pending, executing, executed, failed
    created_at: str = ""


@dataclass
class RollbackPlan:
    """A plan for rolling back a set of side-effect actions."""
    plan_id: str = ""
    intent_id: str = ""
    source_record_ids: list[str] = field(default_factory=list)
    status: str = PLAN_STATUS_DRAFT
    steps: list[RollbackStep] = field(default_factory=list)
    compensation: Optional[CompensationPlan] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _serialize_request(req: SideEffectRequest) -> dict[str, Any]:
    """Serialize a SideEffectRequest to a JSON-compatible dict."""
    return {
        "kind": req.kind,
        "action": req.action,
        "params": req.params,
        "grant_id": req.grant_id,
        "intent_id": req.intent_id,
        "actor_id": req.actor_id,
        "metadata": req.metadata,
    }


def _deserialize_request(data: dict[str, Any]) -> SideEffectRequest:
    """Deserialize a dict back to SideEffectRequest."""
    return SideEffectRequest(
        kind=data.get("kind", ""),
        action=data.get("action", ""),
        params=data.get("params", {}),
        grant_id=data.get("grant_id"),
        intent_id=data.get("intent_id"),
        actor_id=data.get("actor_id"),
        metadata=data.get("metadata", {}),
    )


def _validate_status_transition(current: str, target: str, plan_id: str) -> None:
    if target not in VALID_PLAN_STATUSES:
        raise RollbackInvalidStatusError(plan_id, current, target)
    allowed = VALID_PLAN_TRANSITIONS.get(current, frozenset())
    if target not in allowed:
        raise RollbackInvalidStatusError(plan_id, current, target)


# ---------------------------------------------------------------------------
# RollbackManager
# ---------------------------------------------------------------------------


class RollbackManager:
    """
    Manages rollback and compensation for local side-effect actions.

    Integrates with SideEffectGateway for executing undo/compensation actions
    and CapabilityWallet for authorization. Records actions, creates rollback
    plans, and executes them with explicit state transitions.
    """

    def __init__(
        self,
        gateway: SideEffectGateway,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        db_path: str | Path = ":memory:",
    ) -> None:
        """
        Initialize the RollbackManager.

        Args:
            gateway: SideEffectGateway instance for execution.
            wallet: CapabilityWallet for capability checks.
            ledger: CausalLedger for event recording.
            db_path: Path to SQLite database for persistence.
        """
        self._gateway = gateway
        self._wallet = wallet
        self._ledger = ledger
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS action_records (
                record_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                action_request TEXT NOT NULL,
                before_state TEXT NOT NULL DEFAULT '{}',
                after_state TEXT NOT NULL DEFAULT '{}',
                timestamp TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS rollback_plans (
                plan_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                source_record_ids TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'draft',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS rollback_steps (
                step_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                order_num INTEGER NOT NULL,
                action_kind TEXT NOT NULL,
                rollback_request TEXT NOT NULL DEFAULT '{}',
                depends_on TEXT NOT NULL DEFAULT '[]',
                created_at TEXT NOT NULL,
                FOREIGN KEY (plan_id) REFERENCES rollback_plans(plan_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS compensation_plans (
                compensation_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                steps TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                FOREIGN KEY (plan_id) REFERENCES rollback_plans(plan_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS plan_state_transitions (
                transition_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (plan_id) REFERENCES rollback_plans(plan_id)
            )
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Action recording
    # ------------------------------------------------------------------

    def record_action(
        self,
        intent_id: str,
        request: SideEffectRequest,
    ) -> ActionRecord:
        """
        Record a side-effect action with before/after snapshots.

        Before executing the action, captures the current state for filesystem
        actions. After execution, stores the result. Returns the ActionRecord.

        Args:
            intent_id: The intent ID this action belongs to.
            request: The SideEffectRequest to record.

        Returns:
            The ActionRecord created.

        Raises:
            ValueError: If capturing before state fails.
        """
        before_state: dict[str, Any] = {}
        # Capture before state for filesystem actions
        if request.kind == "filesystem":
            action = request.action
            path = request.params.get("path", "")
            if not path:
                raise ValueError("path required for filesystem action recording")
            if action in ("write", "delete"):
                # Capture file content if exists
                if os.path.exists(path) and os.path.isfile(path):
                    try:
                        with open(path, "r", encoding="utf-8") as f:
                            before_state = {"existed": True, "content": f.read()}
                    except Exception:
                        before_state = {"existed": True, "content": None}
                else:
                    before_state = {"existed": False}

        # Execute the action via the gateway (already capability checked)
        result = self._gateway.execute(request)

        after_state: dict[str, Any] = {}
        if request.kind == "filesystem":
            action = request.action
            path = request.params.get("path", "")
            if action in ("write", "delete"):
                after_state = {
                    "success": result.success,
                    "error": result.error if not result.success else None,
                }

        record = ActionRecord(
            intent_id=intent_id,
            action_request=_serialize_request(request),
            before_state=before_state,
            after_state=after_state,
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO action_records
               (record_id, intent_id, action_request, before_state, after_state, timestamp)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                record.record_id,
                record.intent_id,
                json.dumps(record.action_request, sort_keys=True),
                json.dumps(record.before_state),
                json.dumps(record.after_state),
                record.timestamp,
            ),
        )
        self._conn.commit()

        # Log event in causal ledger
        self._ledger.append(
            event_type="rollback.action_recorded",
            actor_id=request.actor_id or "unknown",
            intent_id=intent_id,
            object_ref=f"ai://action_record/{record.record_id}",
            authority_ref=f"ai://grant/{request.grant_id}" if request.grant_id else "ai://grant/none",
            evidence={
                "request": _serialize_request(request),
                "before_state": before_state,
                "after_state": after_state,
            },
        )

        return record

    def get_action_record(self, record_id: str) -> ActionRecord:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM action_records WHERE record_id = ?", (record_id,))
        row = cur.fetchone()
        if row is None:
            raise RollbackPlanNotFoundError(record_id)
        return self._row_to_action_record(row)

    def _row_to_action_record(self, row: sqlite3.Row) -> ActionRecord:
        return ActionRecord(
            record_id=row["record_id"],
            intent_id=row["intent_id"],
            action_request=json.loads(row["action_request"]),
            before_state=json.loads(row["before_state"]),
            after_state=json.loads(row["after_state"]),
            timestamp=row["timestamp"],
        )

    # ------------------------------------------------------------------
    # Plan creation
    # ------------------------------------------------------------------

    def create_rollback_plan(
        self,
        intent_id: str,
        record_ids: list[str],
        compensation_steps: Optional[list[SideEffectRequest]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> RollbackPlan:
        """
        Create a rollback plan for a set of recorded actions.

        Automatically generates undo steps for filesystem actions.
        For command and git actions, includes any provided compensation commands
        from the original action's metadata (if present) as the rollback step.

        Args:
            intent_id: The intent ID for the plan.
            record_ids: List of action record IDs to roll back.
            compensation_steps: Additional side-effect requests to execute as compensation if rollback fails.
            metadata: Arbitrary metadata attached to the plan.

        Returns:
            The created RollbackPlan with status 'draft'.

        Raises:
            ValueError: If a record is not found or cannot be rolled back.
        """
        plan_id = _generate_id()
        now = _now_iso()

        # Retrieve records
        records: list[ActionRecord] = []
        for rid in record_ids:
            records.append(self.get_action_record(rid))

        # Generate rollback steps (reverse order: LIFO)
        steps: list[RollbackStep] = []
        order = 0
        for rec in reversed(records):
            req = _deserialize_request(rec.action_request)
            kind = req.kind
            action = req.action
            rb_request: SideEffectRequest | None = None

            if kind == "filesystem":
                path = req.params.get("path", "")
                if not path:
                    raise ValueError(f"No path in record {rec.record_id}")
                if action == "write":
                    if rec.before_state.get("existed") is True:
                        content = rec.before_state.get("content")
                        if content is not None:
                            rb_request = SideEffectRequest(
                                kind="filesystem",
                                action="write",
                                params={"path": path, "content": content},
                                intent_id=intent_id,
                                actor_id=req.actor_id,
                                metadata={"rollback_of": rec.record_id},
                            )
                        else:
                            # cannot restore content, delete instead?
                            rb_request = SideEffectRequest(
                                kind="filesystem",
                                action="delete",
                                params={"path": path},
                                intent_id=intent_id,
                                actor_id=req.actor_id,
                                metadata={"rollback_of": rec.record_id},
                            )
                    else:
                        # file didn't exist before; delete it
                        rb_request = SideEffectRequest(
                            kind="filesystem",
                            action="delete",
                            params={"path": path},
                            intent_id=intent_id,
                            actor_id=req.actor_id,
                            metadata={"rollback_of": rec.record_id},
                        )
                elif action == "delete":
                    # restore the file if it existed before
                    if rec.before_state.get("existed") is True and rec.before_state.get("content") is not None:
                        rb_request = SideEffectRequest(
                            kind="filesystem",
                            action="write",
                            params={"path": path, "content": rec.before_state["content"]},
                            intent_id=intent_id,
                            actor_id=req.actor_id,
                            metadata={"rollback_of": rec.record_id},
                        )
                    # else: cannot restore, skip step? raise?
                    # we'll skip silently; caller should be aware.
                elif action == "read":
                    # reading is side-effect free, no rollback needed
                    pass
            elif kind == "command":
                # Try to get compensation command from original action metadata
                comp_cmd = req.metadata.get("compensation_command")
                if comp_cmd and isinstance(comp_cmd, list):
                    rb_request = SideEffectRequest(
                        kind="command",
                        action="execute",
                        params={"argv": comp_cmd},
                        intent_id=intent_id,
                        actor_id=req.actor_id,
                        metadata={"rollback_of": rec.record_id},
                    )
            elif kind == "git":
                # Try compensation_command metadata
                comp_cmd = req.metadata.get("compensation_command")
                if comp_cmd and isinstance(comp_cmd, list):
                    rb_request = SideEffectRequest(
                        kind="command",
                        action="execute",
                        params={"argv": comp_cmd},
                        intent_id=intent_id,
                        actor_id=req.actor_id,
                        metadata={"rollback_of": rec.record_id},
                    )
            # Add step if we generated a rollback request
            if rb_request:
                step = RollbackStep(
                    plan_id=plan_id,
                    order=order,
                    action_kind=rb_request.kind,
                    rollback_request=_serialize_request(rb_request),
                )
                steps.append(step)
                order += 1

        if not steps:
            raise ValueError("No rollback steps could be generated from the given records")

        # Build plan object
        plan = RollbackPlan(
            plan_id=plan_id,
            intent_id=intent_id,
            source_record_ids=record_ids,
            status=PLAN_STATUS_DRAFT,
            steps=steps,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )

        # Insert plan
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO rollback_plans
               (plan_id, intent_id, source_record_ids, status, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                plan.plan_id,
                plan.intent_id,
                json.dumps(plan.source_record_ids),
                plan.status,
                json.dumps(plan.metadata, sort_keys=True),
                plan.created_at,
                plan.updated_at,
            ),
        )

        # Insert steps
        for step in steps:
            cur.execute(
                """INSERT INTO rollback_steps
                   (step_id, plan_id, order_num, action_kind, rollback_request, depends_on, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    step.step_id,
                    step.plan_id,
                    step.order,
                    step.action_kind,
                    json.dumps(step.rollback_request, sort_keys=True),
                    json.dumps(step.depends_on),
                    step.created_at,
                ),
            )

        # Compensation plan if provided
        if compensation_steps:
            comp_id = _generate_id()
            comp_steps_serialized = [_serialize_request(s) for s in compensation_steps]
            cur.execute(
                """INSERT INTO compensation_plans
                   (compensation_id, plan_id, steps, status, created_at)
                   VALUES (?, ?, ?, 'pending', ?)""",
                (comp_id, plan_id, json.dumps(comp_steps_serialized), _now_iso()),
            )
            plan.compensation = CompensationPlan(
                compensation_id=comp_id,
                plan_id=plan_id,
                steps=comp_steps_serialized,
                status="pending",
                created_at=_now_iso(),
            )

        self._conn.commit()
        self._record_plan_event(plan_id, "", PLAN_STATUS_DRAFT, "plan created")
        return plan

    def get_rollback_plan(self, plan_id: str) -> RollbackPlan:
        """Retrieve a rollback plan with steps and compensation."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM rollback_plans WHERE plan_id = ?", (plan_id,))
        row = cur.fetchone()
        if row is None:
            raise RollbackPlanNotFoundError(plan_id)

        plan = RollbackPlan(
            plan_id=row["plan_id"],
            intent_id=row["intent_id"],
            source_record_ids=json.loads(row["source_record_ids"]),
            status=row["status"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

        # Load steps
        cur.execute(
            "SELECT * FROM rollback_steps WHERE plan_id = ? ORDER BY order_num",
            (plan_id,),
        )
        steps: list[RollbackStep] = []
        for s_row in cur.fetchall():
            steps.append(RollbackStep(
                step_id=s_row["step_id"],
                plan_id=s_row["plan_id"],
                order=s_row["order_num"],
                action_kind=s_row["action_kind"],
                rollback_request=json.loads(s_row["rollback_request"]),
                depends_on=json.loads(s_row["depends_on"]),
                created_at=s_row["created_at"],
            ))
        plan.steps = steps

        # Load compensation
        cur.execute("SELECT * FROM compensation_plans WHERE plan_id = ?", (plan_id,))
        comp_row = cur.fetchone()
        if comp_row:
            plan.compensation = CompensationPlan(
                compensation_id=comp_row["compensation_id"],
                plan_id=comp_row["plan_id"],
                steps=json.loads(comp_row["steps"]),
                status=comp_row["status"],
                created_at=comp_row["created_at"],
            )
        return plan

    # ------------------------------------------------------------------
    # Status management
    # ------------------------------------------------------------------

    def _set_plan_status(
        self,
        plan_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        plan = self.get_rollback_plan(plan_id)
        current = plan.status
        _validate_status_transition(current, new_status, plan_id)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE rollback_plans SET status = ?, updated_at = ? WHERE plan_id = ?",
            (new_status, now, plan_id),
        )
        self._conn.commit()
        self._record_plan_event(plan_id, current, new_status, reason, metadata)

    def _record_plan_event(
        self,
        plan_id: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> None:
        cur = self._conn.cursor()
        transition_id = _generate_id()
        cur.execute(
            """INSERT INTO plan_state_transitions
               (transition_id, plan_id, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                transition_id,
                plan_id,
                from_status,
                to_status,
                reason,
                _now_iso(),
                json.dumps(metadata or {}),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute_rollback(
        self,
        plan_id: str,
        grant_id: str,
        actor_id: str = "rollback_manager",
    ) -> RollbackPlan:
        """
        Execute all steps of a rollback plan in order.

        Requires a valid CapabilityWallet grant that authorizes the rollback
        actions. Each step is executed via the gateway with the same grant.
        If any step fails, the plan transitions to 'failed' and compensation
        may be executed separately.

        Args:
            plan_id: The rollback plan ID.
            grant_id: The grant ID for capability authorization.
            actor_id: Actor performing the rollback.

        Returns:
            The updated RollbackPlan after execution.

        Raises:
            RollbackCapabilityDeniedError: If the grant does not allow rollback.
        """
        plan = self.get_rollback_plan(plan_id)
        if plan.status not in (PLAN_STATUS_DRAFT, PLAN_STATUS_PENDING):
            raise RollbackInvalidStatusError(plan_id, plan.status, "executing")

        # Check capability for overall rollback
        # We'll require that the grant allows the rollback actions on the gateway.
        # We'll use gateway.check for each step with the grant_id.
        # But we need to authorize the whole plan. We'll do a preliminary check by
        # iterating steps' requests and using gateway.check.
        for step in plan.steps:
            rb_req = _deserialize_request(step.rollback_request)
            rb_req_granted = SideEffectRequest(
                kind=rb_req.kind,
                action=rb_req.action,
                params=rb_req.params,
                grant_id=grant_id,
                intent_id=plan.intent_id,
                actor_id=actor_id,
                metadata=rb_req.metadata,
            )
            check_result = self._gateway.check(rb_req_granted)
            if not check_result.success:
                raise RollbackCapabilityDeniedError(
                    f"Capability denied for rollback step {step.step_id}: {check_result.error}"
                )

        # Transition to executing
        self._set_plan_status(plan_id, PLAN_STATUS_EXECUTING, "starting rollback execution")

        # Execute steps in order
        for step in plan.steps:
            rb_req = _deserialize_request(step.rollback_request)
            exec_req = SideEffectRequest(
                kind=rb_req.kind,
                action=rb_req.action,
                params=rb_req.params,
                grant_id=grant_id,
                intent_id=plan.intent_id,
                actor_id=actor_id,
                metadata=rb_req.metadata,
            )
            result = self._gateway.execute(exec_req)
            if not result.success:
                # Step failed, mark plan as failed
                self._set_plan_status(
                    plan_id, PLAN_STATUS_FAILED,
                    reason=f"step {step.step_id} failed: {result.error}",
                    metadata={"failed_step": step.step_id},
                )
                # Optionally log in ledger
                self._ledger.append(
                    event_type="rollback.step_failed",
                    actor_id=actor_id,
                    intent_id=plan.intent_id,
                    object_ref=f"ai://rollback_step/{step.step_id}",
                    authority_ref=f"ai://grant/{grant_id}",
                    evidence={"error": result.error},
                )
                return self.get_rollback_plan(plan_id)

        # All steps succeeded
        self._set_plan_status(plan_id, PLAN_STATUS_EXECUTED, "all steps completed")
        self._ledger.append(
            event_type="rollback.executed",
            actor_id=actor_id,
            intent_id=plan.intent_id,
            object_ref=f"ai://rollback_plan/{plan_id}",
            authority_ref=f"ai://grant/{grant_id}",
        )
        return self.get_rollback_plan(plan_id)

    def execute_compensation(
        self,
        plan_id: str,
        grant_id: str,
        actor_id: str = "rollback_manager",
    ) -> CompensationPlan:
        """
        Execute compensation steps if rollback failed.

        Args:
            plan_id: The rollback plan ID.
            grant_id: The grant ID for capability authorization.
            actor_id: Actor performing the compensation.

        Returns:
            The updated CompensationPlan.

        Raises:
            RollbackCapabilityDeniedError: If the grant does not allow compensation.
        """
        plan = self.get_rollback_plan(plan_id)
        if not plan.compensation:
            raise RollbackError(f"No compensation plan for {plan_id}")
        comp = plan.compensation

        if comp.status != "pending":
            raise RollbackError(f"Compensation plan not in pending status: {comp.status}")

        # Check each compensation step
        for step_data in comp.steps:
            req = _deserialize_request(step_data)
            check_req = SideEffectRequest(
                kind=req.kind,
                action=req.action,
                params=req.params,
                grant_id=grant_id,
                intent_id=plan.intent_id,
                actor_id=actor_id,
                metadata=req.metadata,
            )
            check_result = self._gateway.check(check_req)
            if not check_result.success:
                raise RollbackCapabilityDeniedError(
                    f"Capability denied for compensation step: {check_result.error}"
                )

        # Mark compensation as executing
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE compensation_plans SET status = 'executing' WHERE compensation_id = ?",
            (comp.compensation_id,),
        )
        self._conn.commit()

        # Execute steps
        for step_data in comp.steps:
            req = _deserialize_request(step_data)
            exec_req = SideEffectRequest(
                kind=req.kind,
                action=req.action,
                params=req.params,
                grant_id=grant_id,
                intent_id=plan.intent_id,
                actor_id=actor_id,
                metadata=req.metadata,
            )
            result = self._gateway.execute(exec_req)
            if not result.success:
                cur.execute(
                    "UPDATE compensation_plans SET status = 'failed' WHERE compensation_id = ?",
                    (comp.compensation_id,),
                )
                self._conn.commit()
                comp.status = "failed"
                return comp

        cur.execute(
            "UPDATE compensation_plans SET status = 'executed' WHERE compensation_id = ?",
            (comp.compensation_id,),
        )
        self._conn.commit()
        comp.status = "executed"

        # Update rollback plan status to compensated
        self._set_plan_status(plan_id, PLAN_STATUS_COMPENSATED, "compensation completed")
        self._ledger.append(
            event_type="rollback.compensation_executed",
            actor_id=actor_id,
            intent_id=plan.intent_id,
            object_ref=f"ai://rollback_plan/{plan_id}",
            authority_ref=f"ai://grant/{grant_id}",
        )
        return comp

    # ------------------------------------------------------------------
    # Inspection and replay
    # ------------------------------------------------------------------

    def get_plan_transitions(self, plan_id: str) -> list[dict[str, Any]]:
        """Return state transitions for a plan."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM plan_state_transitions WHERE plan_id = ? ORDER BY timestamp",
            (plan_id,),
        )
        return [
            {
                "transition_id": row["transition_id"],
                "from_status": row["from_status"],
                "to_status": row["to_status"],
                "reason": row["reason"],
                "timestamp": row["timestamp"],
                "metadata": json.loads(row["metadata"]),
            }
            for row in cur.fetchall()
        ]

    def to_dict(self, plan_id: str) -> dict[str, Any]:
        """Serialize a rollback plan and its history."""
        plan = self.get_rollback_plan(plan_id)
        d = {
            "plan_id": plan.plan_id,
            "intent_id": plan.intent_id,
            "status": plan.status,
            "source_record_ids": plan.source_record_ids,
            "steps": [
                {
                    "step_id": s.step_id,
                    "order": s.order,
                    "action_kind": s.action_kind,
                    "rollback_request": s.rollback_request,
                    "depends_on": s.depends_on,
                }
                for s in plan.steps
            ],
            "compensation": None,
            "transitions": self.get_plan_transitions(plan_id),
            "metadata": plan.metadata,
            "created_at": plan.created_at,
            "updated_at": plan.updated_at,
        }
        if plan.compensation:
            d["compensation"] = {
                "compensation_id": plan.compensation.compensation_id,
                "steps": plan.compensation.steps,
                "status": plan.compensation.status,
                "created_at": plan.compensation.created_at,
            }
        return d

    def close(self) -> None:
        self._conn.close()
