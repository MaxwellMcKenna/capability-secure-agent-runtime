"""
Rollback plans and compensating actions for commits.

Provides RollbackPlan, CompensatingAction, and RollbackCoordinator for
defining, executing, and tracking rollback and compensation workflows
after commit failures or policy denials.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from agent_environment_lab.ai_native.commit_protocol import CommitProposal, CommitRecord
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.schemas import validate_object


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_ROLLBACK_TRIGGERS = frozenset({
    "commit_failure",
    "policy_denial",
    "verifier_failure",
    "human_rejection",
    "timeout",
    "manual",
})

VALID_COMPENSATION_TYPES = frozenset({
    "revert_file",
    "restore_capsule",
    "release_escrow",
    "revoke_capability",
    "notify_peer",
    "log_event",
    "custom",
})

VALID_ROLLBACK_STATES = frozenset({
    "pending",
    "executing",
    "completed",
    "failed",
    "skipped",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RollbackError(Exception):
    """Base exception for rollback errors."""
    pass


class UnknownTriggerError(RollbackError):
    """Raised when an unknown rollback trigger is used."""

    def __init__(self, trigger: str) -> None:
        self.trigger = trigger
        super().__init__(f"Unknown rollback trigger: {trigger!r}")


class UnknownCompensationTypeError(RollbackError):
    """Raised when an unknown compensation type is used."""

    def __init__(self, comp_type: str) -> None:
        self.comp_type = comp_type
        super().__init__(f"Unknown compensation type: {comp_type!r}")


class CompensationExecutionError(RollbackError):
    """Raised when a compensating action fails."""

    def __init__(self, action_id: str, message: str) -> None:
        self.action_id = action_id
        super().__init__(f"Compensation action '{action_id}' failed: {message}")


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class CompensatingAction:
    """A single compensating action to undo or mitigate a commit."""
    action_id: str = ""
    plan_id: str = ""
    compensation_type: str = ""  # one of VALID_COMPENSATION_TYPES
    target_ref: str = ""  # ai:// reference to the affected object
    params: dict[str, Any] = field(default_factory=dict)
    description: str = ""
    status: str = "pending"  # pending, completed, failed, skipped
    result: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    completed_at: str = ""

    def __post_init__(self) -> None:
        if not self.action_id:
            self.action_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        if self.compensation_type and self.compensation_type not in VALID_COMPENSATION_TYPES:
            raise UnknownCompensationTypeError(self.compensation_type)


@dataclass
class RollbackPlan:
    """A plan for rolling back a commit with compensating actions."""
    plan_id: str = ""
    proposal_id: str = ""
    commit_record_id: str = ""
    trigger: str = ""  # one of VALID_ROLLBACK_TRIGGERS
    reason: str = ""
    actions: list[CompensatingAction] = field(default_factory=list)
    status: str = "pending"  # pending, executing, completed, failed, skipped
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.plan_id:
            self.plan_id = str(uuid.uuid4())
        if not self.created_at:
            now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
            self.created_at = now
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.trigger and self.trigger not in VALID_ROLLBACK_TRIGGERS:
            raise UnknownTriggerError(self.trigger)


@dataclass
class RollbackRecord:
    """Record of a completed rollback execution."""
    record_id: str = ""
    plan_id: str = ""
    proposal_id: str = ""
    commit_record_id: str = ""
    trigger: str = ""
    reason: str = ""
    overall_status: str = ""  # completed, partially_completed, failed
    action_results: list[dict[str, Any]] = field(default_factory=list)
    executed_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.record_id:
            self.record_id = str(uuid.uuid4())
        if not self.executed_at:
            self.executed_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Built-in compensation executors
# ---------------------------------------------------------------------------

def _exec_revert_file(
    action: CompensatingAction,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Revert a file to a previous state (stub)."""
    target = action.target_ref
    backup_path = action.params.get("backup_path", "")
    if not backup_path:
        return {"success": False, "error": "No backup_path specified"}
    # In a real implementation, this would restore from backup
    return {"success": True, "restored_from": backup_path}


def _exec_restore_capsule(
    action: CompensatingAction,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Restore a capsule to a previous state (stub)."""
    target = action.target_ref
    previous_state = action.params.get("previous_state", {})
    if not previous_state:
        return {"success": False, "error": "No previous_state specified"}
    return {"success": True, "capsule_id": target, "restored": True}


def _exec_release_escrow(
    action: CompensatingAction,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Release escrow funds (stub)."""
    hold_id = action.params.get("hold_id", "")
    if not hold_id:
        return {"success": False, "error": "No hold_id specified"}
    return {"success": True, "hold_id": hold_id, "released": True}


def _exec_revoke_capability(
    action: CompensatingAction,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Revoke a capability (stub)."""
    capability_id = action.params.get("capability_id", "")
    if not capability_id:
        return {"success": False, "error": "No capability_id specified"}
    return {"success": True, "capability_id": capability_id, "revoked": True}


def _exec_notify_peer(
    action: CompensatingAction,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Notify a peer about the rollback (stub)."""
    peer_ref = action.params.get("peer_ref", "")
    message = action.params.get("message", "Rollback executed")
    if not peer_ref:
        return {"success": False, "error": "No peer_ref specified"}
    return {"success": True, "peer_ref": peer_ref, "notified": True, "message": message}


def _exec_log_event(
    action: CompensatingAction,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Log a rollback event (stub)."""
    event_data = action.params.get("event_data", {})
    return {"success": True, "logged": True, "event_data": event_data}


def _exec_custom(
    action: CompensatingAction,
    context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a custom compensating action via a registered callable."""
    callable_name = action.params.get("callable_name", "")
    callable_registry = (context or {}).get("callable_registry", {})
    if not callable_name:
        return {"success": False, "error": "No callable_name specified"}
    func = callable_registry.get(callable_name)
    if func is None:
        return {"success": False, "error": f"Callable '{callable_name}' not found in registry"}
    try:
        result = func(action)
        return {"success": True, "result": result}
    except Exception as e:
        return {"success": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Executor registry
# ---------------------------------------------------------------------------

_EXECUTORS: dict[str, Callable[[CompensatingAction, dict[str, Any] | None], dict[str, Any]]] = {
    "revert_file": _exec_revert_file,
    "restore_capsule": _exec_restore_capsule,
    "release_escrow": _exec_release_escrow,
    "revoke_capability": _exec_revoke_capability,
    "notify_peer": _exec_notify_peer,
    "log_event": _exec_log_event,
    "custom": _exec_custom,
}


# ---------------------------------------------------------------------------
# RollbackCoordinator
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class RollbackCoordinator:
    """
    Coordinates rollback plans and compensating actions for commits.

    Provides SQLite-backed persistence for plans, actions, and records.
    Integrates with CommitProtocol for proposal/record lookups.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        callable_registry: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._callable_registry: dict[str, Callable[..., Any]] = callable_registry or {}
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS rollback_plans (
                plan_id TEXT PRIMARY KEY,
                proposal_id TEXT NOT NULL,
                commit_record_id TEXT NOT NULL DEFAULT '',
                trigger TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_rollback_plans_proposal
            ON rollback_plans(proposal_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_rollback_plans_status
            ON rollback_plans(status)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS compensating_actions (
                action_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                compensation_type TEXT NOT NULL,
                target_ref TEXT NOT NULL DEFAULT '',
                params TEXT NOT NULL DEFAULT '{}',
                description TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                result TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                completed_at TEXT NOT NULL DEFAULT '',
                FOREIGN KEY (plan_id) REFERENCES rollback_plans(plan_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_compensating_actions_plan
            ON compensating_actions(plan_id)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS rollback_records (
                record_id TEXT PRIMARY KEY,
                plan_id TEXT NOT NULL,
                proposal_id TEXT NOT NULL,
                commit_record_id TEXT NOT NULL DEFAULT '',
                trigger TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                overall_status TEXT NOT NULL,
                action_results TEXT NOT NULL DEFAULT '[]',
                executed_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (plan_id) REFERENCES rollback_plans(plan_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_rollback_records_plan
            ON rollback_records(plan_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Plan management
    # ------------------------------------------------------------------

    def create_plan(
        self,
        proposal_id: str,
        trigger: str,
        reason: str = "",
        commit_record_id: str = "",
        actions: list[CompensatingAction] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RollbackPlan:
        """Create a new rollback plan with optional compensating actions."""
        if trigger not in VALID_ROLLBACK_TRIGGERS:
            raise UnknownTriggerError(trigger)

        plan = RollbackPlan(
            proposal_id=proposal_id,
            commit_record_id=commit_record_id,
            trigger=trigger,
            reason=reason,
            actions=actions or [],
            metadata=metadata or {},
            status="pending",
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO rollback_plans
               (plan_id, proposal_id, commit_record_id, trigger, reason,
                status, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                plan.plan_id,
                plan.proposal_id,
                plan.commit_record_id,
                plan.trigger,
                plan.reason,
                plan.status,
                json.dumps(plan.metadata, sort_keys=True),
                plan.created_at,
                plan.updated_at,
            ),
        )
        self._conn.commit()

        # Persist any pre-defined actions
        for action in plan.actions:
            self._add_action_to_db(action, plan.plan_id)

        return plan

    def get_plan(self, plan_id: str) -> RollbackPlan | None:
        """Retrieve a rollback plan by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM rollback_plans WHERE plan_id = ?", (plan_id,))
        row = cur.fetchone()
        if row is None:
            return None
        plan = self._row_to_plan(row)
        plan.actions = self._get_actions_for_plan(plan_id)
        return plan

    def _row_to_plan(self, row: sqlite3.Row) -> RollbackPlan:
        return RollbackPlan(
            plan_id=row["plan_id"],
            proposal_id=row["proposal_id"],
            commit_record_id=row["commit_record_id"],
            trigger=row["trigger"],
            reason=row["reason"],
            status=row["status"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def list_plans(
        self,
        proposal_id: str | None = None,
        status: str | None = None,
    ) -> list[RollbackPlan]:
        """List rollback plans, optionally filtered."""
        cur = self._conn.cursor()
        query = "SELECT * FROM rollback_plans"
        conditions: list[str] = []
        params: list[Any] = []
        if proposal_id is not None:
            conditions.append("proposal_id = ?")
            params.append(proposal_id)
        if status is not None:
            conditions.append("status = ?")
            params.append(status)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC"
        cur.execute(query, params)
        plans = [self._row_to_plan(row) for row in cur.fetchall()]
        for plan in plans:
            plan.actions = self._get_actions_for_plan(plan.plan_id)
        return plans

    # ------------------------------------------------------------------
    # Action management
    # ------------------------------------------------------------------

    def add_action(
        self,
        plan_id: str,
        compensation_type: str,
        target_ref: str = "",
        params: dict[str, Any] | None = None,
        description: str = "",
    ) -> CompensatingAction:
        """Add a compensating action to an existing plan."""
        if compensation_type not in VALID_COMPENSATION_TYPES:
            raise UnknownCompensationTypeError(compensation_type)

        plan = self.get_plan(plan_id)
        if plan is None:
            raise RollbackError(f"Plan '{plan_id}' not found")
        if plan.status != "pending":
            raise RollbackError(f"Cannot add action to plan with status '{plan.status}'")

        action = CompensatingAction(
            plan_id=plan_id,
            compensation_type=compensation_type,
            target_ref=target_ref,
            params=params or {},
            description=description,
            status="pending",
        )
        self._add_action_to_db(action, plan_id)
        return action

    def _add_action_to_db(self, action: CompensatingAction, plan_id: str) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO compensating_actions
               (action_id, plan_id, compensation_type, target_ref, params,
                description, status, result, created_at, completed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                action.action_id,
                plan_id,
                action.compensation_type,
                action.target_ref,
                json.dumps(action.params, sort_keys=True),
                action.description,
                action.status,
                json.dumps(action.result, sort_keys=True),
                action.created_at,
                action.completed_at,
            ),
        )
        self._conn.commit()

    def _get_actions_for_plan(self, plan_id: str) -> list[CompensatingAction]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM compensating_actions WHERE plan_id = ? ORDER BY created_at",
            (plan_id,),
        )
        return [self._row_to_action(row) for row in cur.fetchall()]

    def _row_to_action(self, row: sqlite3.Row) -> CompensatingAction:
        return CompensatingAction(
            action_id=row["action_id"],
            plan_id=row["plan_id"],
            compensation_type=row["compensation_type"],
            target_ref=row["target_ref"],
            params=json.loads(row["params"]),
            description=row["description"],
            status=row["status"],
            result=json.loads(row["result"]),
            created_at=row["created_at"],
            completed_at=row["completed_at"],
        )

    # ------------------------------------------------------------------
    # Execution
    # ------------------------------------------------------------------

    def execute_plan(self, plan_id: str) -> RollbackRecord:
        """Execute all compensating actions in a rollback plan."""
        plan = self.get_plan(plan_id)
        if plan is None:
            raise RollbackError(f"Plan '{plan_id}' not found")
        if plan.status != "pending":
            raise RollbackError(f"Cannot execute plan with status '{plan.status}'")

        # Update plan status to executing
        self._update_plan_status(plan_id, "executing")

        action_results: list[dict[str, Any]] = []
        all_succeeded = True
        any_failed = False

        for action in plan.actions:
            executor = _EXECUTORS.get(action.compensation_type)
            if executor is None:
                result = {"success": False, "error": f"No executor for type '{action.compensation_type}'"}
                all_succeeded = False
                any_failed = True
            else:
                context = {"callable_registry": self._callable_registry}
                try:
                    result = executor(action, context)
                except Exception as e:
                    result = {"success": False, "error": str(e)}
                    all_succeeded = False
                    any_failed = True

            action_result = {
                "action_id": action.action_id,
                "compensation_type": action.compensation_type,
                "target_ref": action.target_ref,
                "success": result.get("success", False),
                "details": result,
            }
            action_results.append(action_result)

            # Update action status in DB
            action_status = "completed" if result.get("success") else "failed"
            completed_at = _now_iso() if action_status == "completed" else ""
            cur = self._conn.cursor()
            cur.execute(
                """UPDATE compensating_actions
                   SET status = ?, result = ?, completed_at = ?
                   WHERE action_id = ?""",
                (action_status, json.dumps(result, default=str), completed_at, action.action_id),
            )
            self._conn.commit()

        # Determine overall status
        if all_succeeded:
            overall_status = "completed"
        elif any_failed and len(action_results) > 0:
            overall_status = "partially_completed"
        else:
            overall_status = "failed"

        # Create rollback record
        record = RollbackRecord(
            plan_id=plan_id,
            proposal_id=plan.proposal_id,
            commit_record_id=plan.commit_record_id,
            trigger=plan.trigger,
            reason=plan.reason,
            overall_status=overall_status,
            action_results=action_results,
            metadata=plan.metadata,
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO rollback_records
               (record_id, plan_id, proposal_id, commit_record_id, trigger,
                reason, overall_status, action_results, executed_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.record_id,
                record.plan_id,
                record.proposal_id,
                record.commit_record_id,
                record.trigger,
                record.reason,
                record.overall_status,
                json.dumps(record.action_results, default=str),
                record.executed_at,
                json.dumps(record.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

        # Update plan status
        self._update_plan_status(plan_id, overall_status)

        return record

    def _update_plan_status(self, plan_id: str, status: str) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE rollback_plans SET status = ?, updated_at = ? WHERE plan_id = ?",
            (status, _now_iso(), plan_id),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Convenience: create plan from commit failure
    # ------------------------------------------------------------------

    def create_plan_for_commit_failure(
        self,
        proposal_id: str,
        commit_record_id: str = "",
        reason: str = "Commit failed during execution",
        metadata: dict[str, Any] | None = None,
    ) -> RollbackPlan:
        """Create a rollback plan triggered by a commit failure."""
        return self.create_plan(
            proposal_id=proposal_id,
            trigger="commit_failure",
            reason=reason,
            commit_record_id=commit_record_id,
            metadata=metadata,
        )

    def create_plan_for_policy_denial(
        self,
        proposal_id: str,
        reason: str = "Commit denied by policy",
        metadata: dict[str, Any] | None = None,
    ) -> RollbackPlan:
        """Create a rollback plan triggered by a policy denial."""
        return self.create_plan(
            proposal_id=proposal_id,
            trigger="policy_denial",
            reason=reason,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def get_records(
        self,
        plan_id: str | None = None,
        proposal_id: str | None = None,
    ) -> list[RollbackRecord]:
        """Retrieve rollback records, optionally filtered."""
        cur = self._conn.cursor()
        query = "SELECT * FROM rollback_records"
        conditions: list[str] = []
        params: list[Any] = []
        if plan_id is not None:
            conditions.append("plan_id = ?")
            params.append(plan_id)
        if proposal_id is not None:
            conditions.append("proposal_id = ?")
            params.append(proposal_id)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY executed_at DESC"
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    def _row_to_record(self, row: sqlite3.Row) -> RollbackRecord:
        return RollbackRecord(
            record_id=row["record_id"],
            plan_id=row["plan_id"],
            proposal_id=row["proposal_id"],
            commit_record_id=row["commit_record_id"],
            trigger=row["trigger"],
            reason=row["reason"],
            overall_status=row["overall_status"],
            action_results=json.loads(row["action_results"]),
            executed_at=row["executed_at"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
