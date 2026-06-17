"""
AutonomousCampaignSimulator: simulate multi-wave execution with recoverable failures,
unrecoverable failures, budget limits, and checkpoint handoff.

Provides a deterministic, state-machine-based simulator that models campaign execution
as a sequence of waves. Each wave can succeed, fail recoverably, or fail unrecoverably.
Budget limits are enforced per wave and across the entire campaign. Checkpoints allow
handoff between waves and later replay/verification.

Where authority, money, side effects, memory, or cross-peer communication appear,
require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_WAVE_STATUSES = frozenset({
    "pending",
    "running",
    "completed",
    "failed_recoverable",
    "failed_unrecoverable",
    "skipped",
})

VALID_CAMPAIGN_STATUSES = frozenset({
    "pending",
    "running",
    "completed",
    "failed",
    "aborted",
})

DEFAULT_MAX_RETRIES = 3
DEFAULT_BUDGET_PER_WAVE = 100.0
DEFAULT_CAMPAIGN_BUDGET = 1000.0


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CampaignSimulatorError(Exception):
    """Base exception for campaign simulator errors."""
    pass


class InvalidWaveStatusTransitionError(CampaignSimulatorError):
    """Raised when an invalid wave status transition is attempted."""
    pass


class InvalidCampaignStatusTransitionError(CampaignSimulatorError):
    """Raised when an invalid campaign status transition is attempted."""
    pass


class BudgetExceededError(CampaignSimulatorError):
    """Raised when a budget limit is exceeded."""
    pass


class WaveNotFoundError(CampaignSimulatorError):
    """Raised when a wave is not found."""
    pass


class CampaignNotFoundError(CampaignSimulatorError):
    """Raised when a campaign is not found."""
    pass


class PolicyDeniedError(CampaignSimulatorError):
    """Raised when a policy denies an operation."""
    pass


class CapabilityDeniedError(CampaignSimulatorError):
    """Raised when a capability denies an operation."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class WaveFailureType(Enum):
    """Type of failure for a wave."""
    RECOVERABLE = "recoverable"
    UNRECOVERABLE = "unrecoverable"


class CampaignState(Enum):
    """Possible states for a campaign."""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    ABORTED = "aborted"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class WaveDefinition:
    """Definition of a single wave in a campaign."""
    wave_id: str
    campaign_id: str
    name: str
    sequence_number: int
    budget: float
    max_retries: int = DEFAULT_MAX_RETRIES
    dependencies: tuple[str, ...] = field(default_factory=tuple)
    required_capabilities: tuple[str, ...] = field(default_factory=tuple)
    required_policies: tuple[str, ...] = field(default_factory=tuple)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class WaveExecution:
    """Execution record for a single wave."""
    execution_id: str
    wave_id: str
    campaign_id: str
    status: str  # pending, running, completed, failed_recoverable, failed_unrecoverable, skipped
    attempt_number: int
    budget_used: float
    checkpoint_data: dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    started_at: float = 0.0
    completed_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CampaignDefinition:
    """Definition of a campaign."""
    campaign_id: str
    name: str
    total_budget: float
    status: str  # pending, running, completed, failed, aborted
    created_at: float = 0.0
    updated_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CampaignExecution:
    """Full execution record for a campaign."""
    campaign_id: str
    name: str
    total_budget: float
    budget_used: float
    status: str
    waves: list[WaveExecution] = field(default_factory=list)
    created_at: float = 0.0
    updated_at: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Checkpoint:
    """A checkpoint for handoff between waves."""
    checkpoint_id: str
    campaign_id: str
    wave_id: str
    execution_id: str
    data: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0


@dataclass
class CampaignEvent:
    """A state transition event for a campaign or wave."""
    event_id: str
    campaign_id: str
    wave_id: str
    entity_type: str  # "campaign" or "wave"
    from_status: str
    to_status: str
    reason: str = ""
    timestamp: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

_VALID_WAVE_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"running", "skipped"}),
    "running": frozenset({"completed", "failed_recoverable", "failed_unrecoverable"}),
    "completed": frozenset(),  # terminal
    "failed_recoverable": frozenset({"running", "skipped"}),  # retry or skip
    "failed_unrecoverable": frozenset(),  # terminal
    "skipped": frozenset(),  # terminal
}

_VALID_CAMPAIGN_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"running", "aborted"}),
    "running": frozenset({"completed", "failed", "aborted"}),
    "completed": frozenset(),  # terminal
    "failed": frozenset(),  # terminal
    "aborted": frozenset(),  # terminal
}


def _validate_wave_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_WAVE_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidWaveStatusTransitionError(
            f"Cannot transition wave from '{from_status}' to '{to_status}'. "
            f"Allowed transitions from '{from_status}': {sorted(allowed)}"
        )


def _validate_campaign_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_CAMPAIGN_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidCampaignStatusTransitionError(
            f"Cannot transition campaign from '{from_status}' to '{to_status}'. "
            f"Allowed transitions from '{from_status}': {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# AutonomousCampaignSimulator
# ---------------------------------------------------------------------------


class AutonomousCampaignSimulator:
    """
    Simulate multi-wave execution with recoverable failures, unrecoverable
    failures, budget limits, and checkpoint handoff.

    Thread-safe. Uses SQLite for persistence of campaigns, waves, executions,
    checkpoints, and events. Supports explicit state machine transitions that
    can be inspected, replayed, or verified by later waves.

    Where authority, money, side effects, memory, or cross-peer communication
    appear, require explicit policy/capability/proof inputs via callable
    evaluators provided at construction time.
    """

    def __init__(
        self,
        db_path: str,
        policy_evaluator: Optional[callable] = None,
        capability_authorizer: Optional[callable] = None,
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
            CREATE TABLE IF NOT EXISTS campaigns (
                campaign_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                total_budget REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS waves (
                wave_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL,
                name TEXT NOT NULL,
                sequence_number INTEGER NOT NULL,
                budget REAL NOT NULL,
                max_retries INTEGER NOT NULL DEFAULT 3,
                dependencies TEXT NOT NULL DEFAULT '[]',
                required_capabilities TEXT NOT NULL DEFAULT '[]',
                required_policies TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (campaign_id) REFERENCES campaigns(campaign_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS wave_executions (
                execution_id TEXT PRIMARY KEY,
                wave_id TEXT NOT NULL,
                campaign_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                attempt_number INTEGER NOT NULL DEFAULT 1,
                budget_used REAL NOT NULL DEFAULT 0.0,
                checkpoint_data TEXT NOT NULL DEFAULT '{}',
                error_message TEXT NOT NULL DEFAULT '',
                started_at REAL NOT NULL DEFAULT 0.0,
                completed_at REAL NOT NULL DEFAULT 0.0,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (wave_id) REFERENCES waves(wave_id),
                FOREIGN KEY (campaign_id) REFERENCES campaigns(campaign_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS checkpoints (
                checkpoint_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL,
                wave_id TEXT NOT NULL,
                execution_id TEXT NOT NULL,
                data TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL,
                FOREIGN KEY (campaign_id) REFERENCES campaigns(campaign_id),
                FOREIGN KEY (wave_id) REFERENCES waves(wave_id),
                FOREIGN KEY (execution_id) REFERENCES wave_executions(execution_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS campaign_events (
                event_id TEXT PRIMARY KEY,
                campaign_id TEXT NOT NULL,
                wave_id TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (campaign_id) REFERENCES campaigns(campaign_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_waves_campaign_id
            ON waves(campaign_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_wave_executions_wave_id
            ON wave_executions(wave_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_wave_executions_campaign_id
            ON wave_executions(campaign_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_checkpoints_campaign_id
            ON checkpoints(campaign_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_campaign_events_campaign_id
            ON campaign_events(campaign_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Row to dataclass helpers
    # ------------------------------------------------------------------

    def _row_to_campaign(self, row: sqlite3.Row) -> CampaignDefinition:
        return CampaignDefinition(
            campaign_id=row["campaign_id"],
            name=row["name"],
            total_budget=row["total_budget"],
            status=row["status"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_wave(self, row: sqlite3.Row) -> WaveDefinition:
        return WaveDefinition(
            wave_id=row["wave_id"],
            campaign_id=row["campaign_id"],
            name=row["name"],
            sequence_number=row["sequence_number"],
            budget=row["budget"],
            max_retries=row["max_retries"],
            dependencies=tuple(json.loads(row["dependencies"])),
            required_capabilities=tuple(json.loads(row["required_capabilities"])),
            required_policies=tuple(json.loads(row["required_policies"])),
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_execution(self, row: sqlite3.Row) -> WaveExecution:
        return WaveExecution(
            execution_id=row["execution_id"],
            wave_id=row["wave_id"],
            campaign_id=row["campaign_id"],
            status=row["status"],
            attempt_number=row["attempt_number"],
            budget_used=row["budget_used"],
            checkpoint_data=json.loads(row["checkpoint_data"]),
            error_message=row["error_message"],
            started_at=row["started_at"],
            completed_at=row["completed_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_checkpoint(self, row: sqlite3.Row) -> Checkpoint:
        return Checkpoint(
            checkpoint_id=row["checkpoint_id"],
            campaign_id=row["campaign_id"],
            wave_id=row["wave_id"],
            execution_id=row["execution_id"],
            data=json.loads(row["data"]),
            created_at=row["created_at"],
        )

    def _row_to_event(self, row: sqlite3.Row) -> CampaignEvent:
        return CampaignEvent(
            event_id=row["event_id"],
            campaign_id=row["campaign_id"],
            wave_id=row["wave_id"],
            entity_type=row["entity_type"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_event(
        self,
        campaign_id: str,
        wave_id: str,
        entity_type: str,
        from_status: str,
        to_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CampaignEvent:
        event = CampaignEvent(
            event_id=_generate_id(),
            campaign_id=campaign_id,
            wave_id=wave_id,
            entity_type=entity_type,
            from_status=from_status,
            to_status=to_status,
            reason=reason,
            timestamp=_now_timestamp(),
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO campaign_events
               (event_id, campaign_id, wave_id, entity_type, from_status, to_status, reason, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.campaign_id,
                event.wave_id,
                event.entity_type,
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
    # Campaign CRUD
    # ------------------------------------------------------------------

    def create_campaign(
        self,
        name: str,
        total_budget: float = DEFAULT_CAMPAIGN_BUDGET,
        metadata: Optional[dict[str, Any]] = None,
        campaign_id: Optional[str] = None,
    ) -> CampaignDefinition:
        """Create a new campaign.

        Args:
            name: Human-readable campaign name.
            total_budget: Total budget for the entire campaign.
            metadata: Optional metadata dict.
            campaign_id: Optional explicit campaign ID (auto-generated if not provided).

        Returns:
            The created CampaignDefinition.

        Raises:
            ValueError: If name is empty or total_budget is negative.
        """
        if not name:
            raise ValueError("name must be non-empty")
        if total_budget < 0:
            raise ValueError(f"total_budget must be non-negative, got {total_budget}")

        with self._lock:
            cid = campaign_id or _generate_id()
            now = _now_timestamp()
            meta_json = json.dumps(metadata or {}, sort_keys=True)

            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO campaigns
                   (campaign_id, name, total_budget, status, created_at, updated_at, metadata)
                   VALUES (?, ?, ?, 'pending', ?, ?, ?)""",
                (cid, name, total_budget, now, now, meta_json),
            )
            self._conn.commit()

            self._record_event(
                campaign_id=cid,
                wave_id="",
                entity_type="campaign",
                from_status="",
                to_status="pending",
                reason="campaign created",
            )

            return CampaignDefinition(
                campaign_id=cid,
                name=name,
                total_budget=total_budget,
                status="pending",
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

    def get_campaign(self, campaign_id: str) -> Optional[CampaignDefinition]:
        """Retrieve a campaign by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM campaigns WHERE campaign_id = ?",
            (campaign_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_campaign(row)

    def require_campaign(self, campaign_id: str) -> CampaignDefinition:
        """Retrieve a campaign or raise CampaignNotFoundError."""
        campaign = self.get_campaign(campaign_id)
        if campaign is None:
            raise CampaignNotFoundError(f"Campaign '{campaign_id}' not found")
        return campaign

    def list_campaigns(
        self,
        status: Optional[str] = None,
    ) -> list[CampaignDefinition]:
        """List campaigns, optionally filtered by status."""
        query = "SELECT * FROM campaigns WHERE 1=1"
        params: list[Any] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_campaign(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Wave CRUD
    # ------------------------------------------------------------------

    def add_wave(
        self,
        campaign_id: str,
        name: str,
        sequence_number: int,
        budget: float = DEFAULT_BUDGET_PER_WAVE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        dependencies: Optional[list[str]] = None,
        required_capabilities: Optional[list[str]] = None,
        required_policies: Optional[list[str]] = None,
        metadata: Optional[dict[str, Any]] = None,
        wave_id: Optional[str] = None,
    ) -> WaveDefinition:
        """Add a wave to a campaign.

        Args:
            campaign_id: The campaign to add the wave to.
            name: Human-readable wave name.
            sequence_number: Order of this wave in the campaign.
            budget: Budget allocated to this wave.
            max_retries: Maximum number of retries for recoverable failures.
            dependencies: List of wave_ids that must complete before this wave.
            required_capabilities: List of capability refs required for this wave.
            required_policies: List of policy refs required for this wave.
            metadata: Optional metadata dict.
            wave_id: Optional explicit wave ID.

        Returns:
            The created WaveDefinition.

        Raises:
            CampaignNotFoundError: If the campaign does not exist.
            ValueError: If name is empty or budget is negative.
        """
        if not name:
            raise ValueError("name must be non-empty")
        if budget < 0:
            raise ValueError(f"budget must be non-negative, got {budget}")

        with self._lock:
            # Verify campaign exists
            self.require_campaign(campaign_id)

            wid = wave_id or _generate_id()
            deps_json = json.dumps(dependencies or [], sort_keys=True)
            caps_json = json.dumps(required_capabilities or [], sort_keys=True)
            pol_json = json.dumps(required_policies or [], sort_keys=True)
            meta_json = json.dumps(metadata or {}, sort_keys=True)

            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO waves
                   (wave_id, campaign_id, name, sequence_number, budget, max_retries,
                    dependencies, required_capabilities, required_policies, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (wid, campaign_id, name, sequence_number, budget, max_retries,
                 deps_json, caps_json, pol_json, meta_json),
            )
            self._conn.commit()

            return WaveDefinition(
                wave_id=wid,
                campaign_id=campaign_id,
                name=name,
                sequence_number=sequence_number,
                budget=budget,
                max_retries=max_retries,
                dependencies=tuple(dependencies or []),
                required_capabilities=tuple(required_capabilities or []),
                required_policies=tuple(required_policies or []),
                metadata=metadata or {},
            )

    def get_wave(self, wave_id: str) -> Optional[WaveDefinition]:
        """Retrieve a wave by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM waves WHERE wave_id = ?",
            (wave_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_wave(row)

    def require_wave(self, wave_id: str) -> WaveDefinition:
        """Retrieve a wave or raise WaveNotFoundError."""
        wave = self.get_wave(wave_id)
        if wave is None:
            raise WaveNotFoundError(f"Wave '{wave_id}' not found")
        return wave

    def list_waves(
        self,
        campaign_id: Optional[str] = None,
    ) -> list[WaveDefinition]:
        """List waves, optionally filtered by campaign_id."""
        query = "SELECT * FROM waves WHERE 1=1"
        params: list[Any] = []
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        query += " ORDER BY sequence_number ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_wave(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Campaign status transitions
    # ------------------------------------------------------------------

    def _set_campaign_status(
        self,
        campaign_id: str,
        new_status: str,
        reason: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> CampaignDefinition:
        """Internal: set campaign status and record event. Caller must hold lock."""
        campaign = self.require_campaign(campaign_id)
        _validate_campaign_transition(campaign.status, new_status)

        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE campaigns SET status = ?, updated_at = ? WHERE campaign_id = ?",
            (new_status, now, campaign_id),
        )
        self._conn.commit()

        self._record_event(
            campaign_id=campaign_id,
            wave_id="",
            entity_type="campaign",
            from_status=campaign.status,
            to_status=new_status,
            reason=reason,
            metadata=metadata,
        )

        campaign.status = new_status
        campaign.updated_at = now
        return campaign

    def start_campaign(
        self,
        campaign_id: str,
        reason: str = "",
    ) -> CampaignDefinition:
        """Transition a campaign from 'pending' to 'running'."""
        with self._lock:
            return self._set_campaign_status(campaign_id, "running", reason=reason)

    def complete_campaign(
        self,
        campaign_id: str,
        reason: str = "",
    ) -> CampaignDefinition:
        """Transition a campaign from 'running' to 'completed'."""
        with self._lock:
            return self._set_campaign_status(campaign_id, "completed", reason=reason)

    def fail_campaign(
        self,
        campaign_id: str,
        reason: str = "",
    ) -> CampaignDefinition:
        """Transition a campaign from 'running' to 'failed'."""
        with self._lock:
            return self._set_campaign_status(campaign_id, "failed", reason=reason)

    def abort_campaign(
        self,
        campaign_id: str,
        reason: str = "",
    ) -> CampaignDefinition:
        """Abort a campaign (from 'pending' or 'running' to 'aborted')."""
        with self._lock:
            return self._set_campaign_status(campaign_id, "aborted", reason=reason)

    # ------------------------------------------------------------------
    # Wave execution
    # ------------------------------------------------------------------

    def _check_wave_dependencies(self, wave: WaveDefinition) -> None:
        """Check that all dependencies are completed. Raises if not."""
        for dep_id in wave.dependencies:
            dep_wave = self.get_wave(dep_id)
            if dep_wave is None:
                raise CampaignSimulatorError(
                    f"Dependency wave '{dep_id}' not found for wave '{wave.wave_id}'"
                )
            # Check the latest execution of the dependency
            cur = self._conn.cursor()
            cur.execute(
                """SELECT * FROM wave_executions
                   WHERE wave_id = ? ORDER BY attempt_number DESC LIMIT 1""",
                (dep_id,),
            )
            row = cur.fetchone()
            if row is None:
                raise CampaignSimulatorError(
                    f"Dependency wave '{dep_id}' has no executions for wave '{wave.wave_id}'"
                )
            dep_exec = self._row_to_execution(row)
            if dep_exec.status != "completed":
                raise CampaignSimulatorError(
                    f"Dependency wave '{dep_id}' is not completed (status: {dep_exec.status})"
                )

    def _check_wave_policies(
        self,
        wave: WaveDefinition,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        """Evaluate all required policies. Raises PolicyDeniedError if any fails."""
        if self._policy_evaluator is None:
            return
        ctx = context or {}
        for policy_ref in wave.required_policies:
            allowed = self._policy_evaluator(policy_ref, ctx)
            if not allowed:
                raise PolicyDeniedError(
                    f"Policy '{policy_ref}' denied execution of wave '{wave.wave_id}'"
                )

    def _check_wave_capabilities(
        self,
        wave: WaveDefinition,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        """Authorize all required capabilities. Raises CapabilityDeniedError if any fails."""
        if self._capability_authorizer is None:
            return
        ctx = context or {}
        for cap_ref in wave.required_capabilities:
            allowed = self._capability_authorizer(cap_ref, "execute", ctx)
            if not allowed:
                raise CapabilityDeniedError(
                    f"Capability '{cap_ref}' denied execution of wave '{wave.wave_id}'"
                )

    def _check_campaign_budget(
        self,
        campaign_id: str,
        wave_budget: float,
    ) -> float:
        """Check if the campaign has enough remaining budget for a wave.

        Returns the remaining budget after allocating for this wave.
        Raises BudgetExceededError if insufficient.
        """
        campaign = self.require_campaign(campaign_id)
        # Compute total budget used so far
        cur = self._conn.cursor()
        cur.execute(
            """SELECT COALESCE(SUM(budget_used), 0.0) as total_used
               FROM wave_executions WHERE campaign_id = ?""",
            (campaign_id,),
        )
        row = cur.fetchone()
        total_used = row["total_used"] if row else 0.0

        if total_used + wave_budget > campaign.total_budget:
            raise BudgetExceededError(
                f"Campaign '{campaign_id}' budget exceeded: "
                f"used {total_used} + requested {wave_budget} > limit {campaign.total_budget}"
            )
        return campaign.total_budget - total_used - wave_budget

    def execute_wave(
        self,
        wave_id: str,
        context: Optional[dict[str, Any]] = None,
        simulate_fn: Optional[callable] = None,
    ) -> WaveExecution:
        """Execute a wave.

        This method:
        1. Checks dependencies are met.
        2. Evaluates policies and capabilities.
        3. Checks campaign budget.
        4. Creates a new execution record.
        5. Runs the wave (via simulate_fn if provided, otherwise marks as completed).
        6. Records the result.

        Args:
            wave_id: The wave to execute.
            context: Optional context dict for policy/capability evaluation.
            simulate_fn: Optional callable that takes (wave, execution, context) and
                        returns a dict with keys:
                        - "status": "completed", "failed_recoverable", or "failed_unrecoverable"
                        - "budget_used": float
                        - "checkpoint_data": dict (optional)
                        - "error_message": str (optional)
                        - "metadata": dict (optional)
                        If None, the wave is automatically completed.

        Returns:
            The created WaveExecution.

        Raises:
            WaveNotFoundError: If the wave does not exist.
            CampaignSimulatorError: If dependencies are not met.
            PolicyDeniedError: If a policy denies execution.
            CapabilityDeniedError: If a capability denies execution.
            BudgetExceededError: If the campaign budget is exceeded.
        """
        with self._lock:
            wave = self.require_wave(wave_id)
            campaign = self.require_campaign(wave.campaign_id)

            # Check campaign is running
            if campaign.status != "running":
                raise CampaignSimulatorError(
                    f"Campaign '{wave.campaign_id}' is not running (status: {campaign.status})"
                )

            # Check dependencies
            self._check_wave_dependencies(wave)

            # Check policies and capabilities
            self._check_wave_policies(wave, context)
            self._check_wave_capabilities(wave, context)

            # Check budget
            remaining = self._check_campaign_budget(wave.campaign_id, wave.budget)

            # Determine attempt number
            cur = self._conn.cursor()
            cur.execute(
                "SELECT COUNT(*) as cnt FROM wave_executions WHERE wave_id = ?",
                (wave_id,),
            )
            row = cur.fetchone()
            attempt_number = (row["cnt"] if row else 0) + 1

            # Create execution record
            execution_id = _generate_id()
            now = _now_timestamp()

            cur.execute(
                """INSERT INTO wave_executions
                   (execution_id, wave_id, campaign_id, status, attempt_number,
                    budget_used, checkpoint_data, error_message, started_at, completed_at, metadata)
                   VALUES (?, ?, ?, 'running', ?, 0.0, '{}', '', ?, 0.0, '{}')""",
                (execution_id, wave_id, wave.campaign_id, attempt_number, now),
            )
            self._conn.commit()

            self._record_event(
                campaign_id=wave.campaign_id,
                wave_id=wave_id,
                entity_type="wave",
                from_status="pending",
                to_status="running",
                reason=f"attempt {attempt_number}",
                metadata={"attempt_number": attempt_number},
            )

            # Run the wave
            if simulate_fn is not None:
                result = simulate_fn(wave, execution_id, context)
            else:
                result = {
                    "status": "completed",
                    "budget_used": wave.budget,
                    "checkpoint_data": {},
                    "error_message": "",
                    "metadata": {},
                }

            # Validate result
            status = result.get("status", "completed")
            if status not in ("completed", "failed_recoverable", "failed_unrecoverable"):
                status = "failed_unrecoverable"

            budget_used = result.get("budget_used", wave.budget)
            if budget_used < 0:
                budget_used = 0.0
            if budget_used > wave.budget:
                budget_used = wave.budget

            checkpoint_data = result.get("checkpoint_data", {})
            error_message = result.get("error_message", "")
            exec_metadata = result.get("metadata", {})

            # Update execution record
            completed_at = _now_timestamp()
            cur.execute(
                """UPDATE wave_executions
                   SET status = ?, budget_used = ?, checkpoint_data = ?,
                       error_message = ?, completed_at = ?, metadata = ?
                   WHERE execution_id = ?""",
                (
                    status,
                    budget_used,
                    json.dumps(checkpoint_data, sort_keys=True),
                    error_message,
                    completed_at,
                    json.dumps(exec_metadata, sort_keys=True),
                    execution_id,
                ),
            )
            self._conn.commit()

            self._record_event(
                campaign_id=wave.campaign_id,
                wave_id=wave_id,
                entity_type="wave",
                from_status="running",
                to_status=status,
                reason=error_message or f"wave {status}",
                metadata={
                    "attempt_number": attempt_number,
                    "budget_used": budget_used,
                    "remaining_budget": remaining,
                },
            )

            # If unrecoverable failure, fail the campaign
            if status == "failed_unrecoverable":
                self._set_campaign_status(
                    wave.campaign_id,
                    "failed",
                    reason=f"Wave '{wave.name}' failed unrecoverably: {error_message}",
                )

            # Create checkpoint if data provided
            if checkpoint_data:
                checkpoint_id = _generate_id()
                cur.execute(
                    """INSERT INTO checkpoints
                       (checkpoint_id, campaign_id, wave_id, execution_id, data, created_at)
                       VALUES (?, ?, ?, ?, ?, ?)""",
                    (
                        checkpoint_id,
                        wave.campaign_id,
                        wave_id,
                        execution_id,
                        json.dumps(checkpoint_data, sort_keys=True),
                        completed_at,
                    ),
                )
                self._conn.commit()

            # Fetch and return the execution
            cur.execute(
                "SELECT * FROM wave_executions WHERE execution_id = ?",
                (execution_id,),
            )
            return self._row_to_execution(cur.fetchone())

    def retry_wave(
        self,
        wave_id: str,
        context: Optional[dict[str, Any]] = None,
        simulate_fn: Optional[callable] = None,
    ) -> WaveExecution:
        """Retry a wave that failed with a recoverable failure.

        Checks that the wave has not exceeded its max_retries.
        Delegates to execute_wave for the actual execution.

        Args:
            wave_id: The wave to retry.
            context: Optional context dict.
            simulate_fn: Optional simulate function.

        Returns:
            The new WaveExecution.

        Raises:
            WaveNotFoundError: If the wave does not exist.
            CampaignSimulatorError: If the wave is not in a retryable state
                                    or has exceeded max retries.
        """
        with self._lock:
            wave = self.require_wave(wave_id)

            # Check the latest execution
            cur = self._conn.cursor()
            cur.execute(
                """SELECT * FROM wave_executions
                   WHERE wave_id = ? ORDER BY attempt_number DESC LIMIT 1""",
                (wave_id,),
            )
            row = cur.fetchone()
            if row is None:
                raise CampaignSimulatorError(
                    f"Wave '{wave_id}' has no previous executions to retry"
                )
            last_exec = self._row_to_execution(row)

            if last_exec.status != "failed_recoverable":
                raise CampaignSimulatorError(
                    f"Wave '{wave_id}' last execution status is '{last_exec.status}', "
                    "cannot retry (must be 'failed_recoverable')"
                )

            if last_exec.attempt_number >= wave.max_retries:
                # Mark as unrecoverable
                cur.execute(
                    """UPDATE wave_executions
                       SET status = 'failed_unrecoverable',
                           error_message = 'Exceeded max retries'
                       WHERE execution_id = ?""",
                    (last_exec.execution_id,),
                )
                self._conn.commit()

                self._record_event(
                    campaign_id=wave.campaign_id,
                    wave_id=wave_id,
                    entity_type="wave",
                    from_status="failed_recoverable",
                    to_status="failed_unrecoverable",
                    reason="exceeded max retries",
                    metadata={"max_retries": wave.max_retries},
                )

                self._set_campaign_status(
                    wave.campaign_id,
                    "failed",
                    reason=f"Wave '{wave.name}' exceeded max retries ({wave.max_retries})",
                )

                raise CampaignSimulatorError(
                    f"Wave '{wave_id}' has exceeded max retries ({wave.max_retries})"
                )

        # Execute the retry (outside the lock to avoid deadlock with execute_wave)
        return self.execute_wave(wave_id, context=context, simulate_fn=simulate_fn)

    def skip_wave(
        self,
        wave_id: str,
        reason: str = "",
    ) -> WaveExecution:
        """Skip a wave (mark as skipped without executing).

        Args:
            wave_id: The wave to skip.
            reason: Optional reason for skipping.

        Returns:
            A WaveExecution with status 'skipped'.

        Raises:
            WaveNotFoundError: If the wave does not exist.
        """
        with self._lock:
            wave = self.require_wave(wave_id)

            execution_id = _generate_id()
            now = _now_timestamp()

            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO wave_executions
                   (execution_id, wave_id, campaign_id, status, attempt_number,
                    budget_used, checkpoint_data, error_message, started_at, completed_at, metadata)
                   VALUES (?, ?, ?, 'skipped', 1, 0.0, '{}', ?, ?, ?, '{}')""",
                (execution_id, wave_id, wave.campaign_id, reason, now, now),
            )
            self._conn.commit()

            self._record_event(
                campaign_id=wave.campaign_id,
                wave_id=wave_id,
                entity_type="wave",
                from_status="pending",
                to_status="skipped",
                reason=reason,
            )

            cur.execute(
                "SELECT * FROM wave_executions WHERE execution_id = ?",
                (execution_id,),
            )
            return self._row_to_execution(cur.fetchone())

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_execution(self, execution_id: str) -> Optional[WaveExecution]:
        """Retrieve a wave execution by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM wave_executions WHERE execution_id = ?",
            (execution_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_execution(row)

    def list_executions(
        self,
        wave_id: Optional[str] = None,
        campaign_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[WaveExecution]:
        """List wave executions with optional filters."""
        query = "SELECT * FROM wave_executions WHERE 1=1"
        params: list[Any] = []
        if wave_id is not None:
            query += " AND wave_id = ?"
            params.append(wave_id)
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY attempt_number ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_execution(row) for row in cur.fetchall()]

    def get_campaign_execution(self, campaign_id: str) -> CampaignExecution:
        """Get the full execution record for a campaign.

        Returns a CampaignExecution with all wave executions and budget summary.
        """
        campaign = self.require_campaign(campaign_id)

        # Compute total budget used
        cur = self._conn.cursor()
        cur.execute(
            """SELECT COALESCE(SUM(budget_used), 0.0) as total_used
               FROM wave_executions WHERE campaign_id = ?""",
            (campaign_id,),
        )
        row = cur.fetchone()
        total_used = row["total_used"] if row else 0.0

        # Get all wave executions
        cur.execute(
            "SELECT * FROM wave_executions WHERE campaign_id = ? ORDER BY attempt_number ASC",
            (campaign_id,),
        )
        waves = [self._row_to_execution(r) for r in cur.fetchall()]

        return CampaignExecution(
            campaign_id=campaign.campaign_id,
            name=campaign.name,
            total_budget=campaign.total_budget,
            budget_used=total_used,
            status=campaign.status,
            waves=waves,
            created_at=campaign.created_at,
            updated_at=campaign.updated_at,
            metadata=campaign.metadata,
        )

    def get_checkpoints(
        self,
        campaign_id: Optional[str] = None,
        wave_id: Optional[str] = None,
    ) -> list[Checkpoint]:
        """Get checkpoints, optionally filtered."""
        query = "SELECT * FROM checkpoints WHERE 1=1"
        params: list[Any] = []
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        if wave_id is not None:
            query += " AND wave_id = ?"
            params.append(wave_id)
        query += " ORDER BY created_at ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_checkpoint(row) for row in cur.fetchall()]

    def get_events(
        self,
        campaign_id: Optional[str] = None,
        wave_id: Optional[str] = None,
    ) -> list[CampaignEvent]:
        """Get campaign events, optionally filtered."""
        query = "SELECT * FROM campaign_events WHERE 1=1"
        params: list[Any] = []
        if campaign_id is not None:
            query += " AND campaign_id = ?"
            params.append(campaign_id)
        if wave_id is not None:
            query += " AND wave_id = ?"
            params.append(wave_id)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def wave_to_dict(self, wave: WaveDefinition) -> dict[str, Any]:
        return {
            "wave_id": wave.wave_id,
            "campaign_id": wave.campaign_id,
            "name": wave.name,
            "sequence_number": wave.sequence_number,
            "budget": wave.budget,
            "max_retries": wave.max_retries,
            "dependencies": list(wave.dependencies),
            "required_capabilities": list(wave.required_capabilities),
            "required_policies": list(wave.required_policies),
            "metadata": wave.metadata,
        }

    def execution_to_dict(self, execution: WaveExecution) -> dict[str, Any]:
        return {
            "execution_id": execution.execution_id,
            "wave_id": execution.wave_id,
            "campaign_id": execution.campaign_id,
            "status": execution.status,
            "attempt_number": execution.attempt_number,
            "budget_used": execution.budget_used,
            "checkpoint_data": execution.checkpoint_data,
            "error_message": execution.error_message,
            "started_at": execution.started_at,
            "completed_at": execution.completed_at,
            "metadata": execution.metadata,
        }

    def campaign_execution_to_dict(self, exec_: CampaignExecution) -> dict[str, Any]:
        return {
            "campaign_id": exec_.campaign_id,
            "name": exec_.name,
            "total_budget": exec_.total_budget,
            "budget_used": exec_.budget_used,
            "status": exec_.status,
            "waves": [self.execution_to_dict(w) for w in exec_.waves],
            "created_at": exec_.created_at,
            "updated_at": exec_.updated_at,
            "metadata": exec_.metadata,
        }

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        try:
            self._conn.close()
        except Exception:
            pass
