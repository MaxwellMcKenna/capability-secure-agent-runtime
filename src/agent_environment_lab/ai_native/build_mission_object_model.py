"""
Build Mission Object Model: portable AI-native objects for mission, wave, task,
checkpoint, proof, reviewer, and stop/go decision.

Provides dataclasses and state machine transitions for autonomous build
campaigns. Supports serialization for replay, inspection, and verification.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_MISSION_STATUSES = frozenset({
    "draft",
    "active",
    "paused",
    "completed",
    "failed",
    "cancelled",
})

VALID_WAVE_STATUSES = frozenset({
    "pending",
    "active",
    "paused",
    "completed",
    "failed",
    "cancelled",
})

VALID_TASK_STATUSES = frozenset({
    "pending",
    "active",
    "paused",
    "completed",
    "failed",
    "cancelled",
})

VALID_CHECKPOINT_STATUSES = frozenset({
    "pending",
    "active",
    "passed",
    "failed",
    "skipped",
})

VALID_REVIEWER_KINDS = frozenset({
    "human",
    "verifier",
    "policy",
    "peer",
})

VALID_DECISION_TYPES = frozenset({
    "go",
    "stop",
    "pause",
    "retry",
    "escalate",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BuildMissionError(Exception):
    """Base exception for build mission object model errors."""
    pass


class InvalidStatusTransitionError(BuildMissionError):
    """Raised when an invalid status transition is attempted."""
    pass


class SerializationError(BuildMissionError):
    """Raised when serialization/deserialization fails."""
    pass


class ValidationError(BuildMissionError):
    """Raised when object validation fails."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class MissionStatus(Enum):
    """Possible states of a mission."""
    DRAFT = "draft"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class WaveStatus(Enum):
    """Possible states of a wave."""
    PENDING = "pending"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskStatus(Enum):
    """Possible states of a task."""
    PENDING = "pending"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class CheckpointStatus(Enum):
    """Possible states of a checkpoint."""
    PENDING = "pending"
    ACTIVE = "active"
    PASSED = "passed"
    FAILED = "failed"
    SKIPPED = "skipped"


class ReviewerKind(Enum):
    """Kinds of reviewers."""
    HUMAN = "human"
    VERIFIER = "verifier"
    POLICY = "policy"
    PEER = "peer"


class DecisionType(Enum):
    """Types of stop/go decisions."""
    GO = "go"
    STOP = "stop"
    PAUSE = "pause"
    RETRY = "retry"
    ESCALATE = "escalate"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_MISSION_TRANSITIONS: dict[MissionStatus, set[MissionStatus]] = {
    MissionStatus.DRAFT: {MissionStatus.ACTIVE, MissionStatus.CANCELLED},
    MissionStatus.ACTIVE: {MissionStatus.PAUSED, MissionStatus.COMPLETED, MissionStatus.FAILED, MissionStatus.CANCELLED},
    MissionStatus.PAUSED: {MissionStatus.ACTIVE, MissionStatus.CANCELLED},
    MissionStatus.COMPLETED: set(),
    MissionStatus.FAILED: {MissionStatus.ACTIVE},  # allow retry
    MissionStatus.CANCELLED: set(),
}

_WAVE_TRANSITIONS: dict[WaveStatus, set[WaveStatus]] = {
    WaveStatus.PENDING: {WaveStatus.ACTIVE, WaveStatus.CANCELLED},
    WaveStatus.ACTIVE: {WaveStatus.PAUSED, WaveStatus.COMPLETED, WaveStatus.FAILED, WaveStatus.CANCELLED},
    WaveStatus.PAUSED: {WaveStatus.ACTIVE, WaveStatus.CANCELLED},
    WaveStatus.COMPLETED: set(),
    WaveStatus.FAILED: {WaveStatus.ACTIVE},
    WaveStatus.CANCELLED: set(),
}

_TASK_TRANSITIONS: dict[TaskStatus, set[TaskStatus]] = {
    TaskStatus.PENDING: {TaskStatus.ACTIVE, TaskStatus.CANCELLED},
    TaskStatus.ACTIVE: {TaskStatus.PAUSED, TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED},
    TaskStatus.PAUSED: {TaskStatus.ACTIVE, TaskStatus.CANCELLED},
    TaskStatus.COMPLETED: set(),
    TaskStatus.FAILED: {TaskStatus.ACTIVE},
    TaskStatus.CANCELLED: set(),
}

_CHECKPOINT_TRANSITIONS: dict[CheckpointStatus, set[CheckpointStatus]] = {
    CheckpointStatus.PENDING: {CheckpointStatus.ACTIVE, CheckpointStatus.SKIPPED},
    CheckpointStatus.ACTIVE: {CheckpointStatus.PASSED, CheckpointStatus.FAILED, CheckpointStatus.SKIPPED},
    CheckpointStatus.PASSED: set(),
    CheckpointStatus.FAILED: {CheckpointStatus.ACTIVE},  # allow retry
    CheckpointStatus.SKIPPED: set(),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_status(status: str, valid_set: frozenset, label: str) -> None:
    if status not in valid_set:
        raise ValidationError(f"Invalid {label} status: {status!r}. Must be one of {sorted(valid_set)}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Proof:
    """Evidence that a claim about work, state, cost, safety, or outcome is true."""
    proof_id: str = ""
    claim: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    verifier: str = ""
    confidence: float = 0.0
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.proof_id:
            self.proof_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class Reviewer:
    """A reviewer that evaluates a checkpoint or decision."""
    reviewer_id: str = ""
    kind: str = "verifier"
    name: str = ""
    decision: Optional[str] = None  # go, stop, pause, retry, escalate
    reason: str = ""
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.reviewer_id:
            self.reviewer_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()
        if self.kind not in VALID_REVIEWER_KINDS:
            raise ValidationError(f"Invalid reviewer kind: {self.kind!r}")
        if self.decision is not None and self.decision not in VALID_DECISION_TYPES:
            raise ValidationError(f"Invalid decision type: {self.decision!r}")


@dataclass
class StopGoDecision:
    """A stop/go decision with reviewer input and proofs."""
    decision_id: str = ""
    decision_type: str = "go"
    reason: str = ""
    reviewers: list[dict[str, Any]] = field(default_factory=list)
    proofs: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.decision_id:
            self.decision_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if self.decision_type not in VALID_DECISION_TYPES:
            raise ValidationError(f"Invalid decision type: {self.decision_type!r}")


@dataclass
class Checkpoint:
    """A checkpoint within a task that gates progress."""
    checkpoint_id: str = ""
    name: str = ""
    description: str = ""
    status: str = "pending"
    proofs: list[dict[str, Any]] = field(default_factory=list)
    reviewers: list[dict[str, Any]] = field(default_factory=list)
    decision: Optional[dict[str, Any]] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.checkpoint_id:
            self.checkpoint_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        _validate_status(self.status, VALID_CHECKPOINT_STATUSES, "checkpoint")

    def _transition(self, new_status: CheckpointStatus) -> None:
        current = CheckpointStatus(self.status)
        if new_status not in _CHECKPOINT_TRANSITIONS.get(current, set()):
            raise InvalidStatusTransitionError(
                f"Cannot transition checkpoint '{self.checkpoint_id}' from '{current.value}' to '{new_status.value}'"
            )
        self.status = new_status.value
        self.updated_at = _now_iso()

    def activate(self) -> None:
        """Transition from pending to active."""
        self._transition(CheckpointStatus.ACTIVE)

    def mark_passed(self) -> None:
        """Transition from active to passed."""
        self._transition(CheckpointStatus.PASSED)

    def mark_failed(self) -> None:
        """Transition from active to failed."""
        self._transition(CheckpointStatus.FAILED)

    def skip(self) -> None:
        """Transition from pending or active to skipped."""
        self._transition(CheckpointStatus.SKIPPED)

    def add_proof(self, proof: Proof) -> None:
        """Add a proof to this checkpoint."""
        self.proofs.append(asdict(proof))
        self.updated_at = _now_iso()

    def add_reviewer(self, reviewer: Reviewer) -> None:
        """Add a reviewer to this checkpoint."""
        self.reviewers.append(asdict(reviewer))
        self.updated_at = _now_iso()

    def set_decision(self, decision: StopGoDecision) -> None:
        """Set the stop/go decision for this checkpoint."""
        self.decision = asdict(decision)
        self.updated_at = _now_iso()


@dataclass
class Task:
    """A single task within a wave."""
    task_id: str = ""
    name: str = ""
    description: str = ""
    status: str = "pending"
    checkpoints: list[dict[str, Any]] = field(default_factory=list)
    proofs: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.task_id:
            self.task_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        _validate_status(self.status, VALID_TASK_STATUSES, "task")

    def _transition(self, new_status: TaskStatus) -> None:
        current = TaskStatus(self.status)
        if new_status not in _TASK_TRANSITIONS.get(current, set()):
            raise InvalidStatusTransitionError(
                f"Cannot transition task '{self.task_id}' from '{current.value}' to '{new_status.value}'"
            )
        self.status = new_status.value
        self.updated_at = _now_iso()

    def activate(self) -> None:
        """Transition from pending to active."""
        self._transition(TaskStatus.ACTIVE)

    def complete(self) -> None:
        """Transition from active to completed."""
        self._transition(TaskStatus.COMPLETED)

    def fail(self) -> None:
        """Transition from active to failed."""
        self._transition(TaskStatus.FAILED)

    def pause(self) -> None:
        """Transition from active to paused."""
        self._transition(TaskStatus.PAUSED)

    def resume(self) -> None:
        """Transition from paused to active."""
        self._transition(TaskStatus.ACTIVE)

    def cancel(self) -> None:
        """Transition from any non-terminal state to cancelled."""
        self._transition(TaskStatus.CANCELLED)

    def add_checkpoint(self, checkpoint: Checkpoint) -> None:
        """Add a checkpoint to this task."""
        self.checkpoints.append(asdict(checkpoint))
        self.updated_at = _now_iso()

    def add_proof(self, proof: Proof) -> None:
        """Add a proof to this task."""
        self.proofs.append(asdict(proof))
        self.updated_at = _now_iso()


@dataclass
class Wave:
    """A wave within a mission, containing tasks."""
    wave_id: str = ""
    name: str = ""
    description: str = ""
    status: str = "pending"
    tasks: list[dict[str, Any]] = field(default_factory=list)
    proofs: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.wave_id:
            self.wave_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        _validate_status(self.status, VALID_WAVE_STATUSES, "wave")

    def _transition(self, new_status: WaveStatus) -> None:
        current = WaveStatus(self.status)
        if new_status not in _WAVE_TRANSITIONS.get(current, set()):
            raise InvalidStatusTransitionError(
                f"Cannot transition wave '{self.wave_id}' from '{current.value}' to '{new_status.value}'"
            )
        self.status = new_status.value
        self.updated_at = _now_iso()

    def activate(self) -> None:
        """Transition from pending to active."""
        self._transition(WaveStatus.ACTIVE)

    def complete(self) -> None:
        """Transition from active to completed."""
        self._transition(WaveStatus.COMPLETED)

    def fail(self) -> None:
        """Transition from active to failed."""
        self._transition(WaveStatus.FAILED)

    def pause(self) -> None:
        """Transition from active to paused."""
        self._transition(WaveStatus.PAUSED)

    def resume(self) -> None:
        """Transition from paused to active."""
        self._transition(WaveStatus.ACTIVE)

    def cancel(self) -> None:
        """Transition from any non-terminal state to cancelled."""
        self._transition(WaveStatus.CANCELLED)

    def add_task(self, task: Task) -> None:
        """Add a task to this wave."""
        self.tasks.append(asdict(task))
        self.updated_at = _now_iso()

    def add_proof(self, proof: Proof) -> None:
        """Add a proof to this wave."""
        self.proofs.append(asdict(proof))
        self.updated_at = _now_iso()


@dataclass
class Mission:
    """A mission containing waves, with overall status and decisions."""
    mission_id: str = ""
    name: str = ""
    description: str = ""
    status: str = "draft"
    waves: list[dict[str, Any]] = field(default_factory=list)
    proofs: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.mission_id:
            self.mission_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        _validate_status(self.status, VALID_MISSION_STATUSES, "mission")

    def _transition(self, new_status: MissionStatus) -> None:
        current = MissionStatus(self.status)
        if new_status not in _MISSION_TRANSITIONS.get(current, set()):
            raise InvalidStatusTransitionError(
                f"Cannot transition mission '{self.mission_id}' from '{current.value}' to '{new_status.value}'"
            )
        self.status = new_status.value
        self.updated_at = _now_iso()

    def activate(self) -> None:
        """Transition from draft to active."""
        self._transition(MissionStatus.ACTIVE)

    def complete(self) -> None:
        """Transition from active to completed."""
        self._transition(MissionStatus.COMPLETED)

    def fail(self) -> None:
        """Transition from active to failed."""
        self._transition(MissionStatus.FAILED)

    def pause(self) -> None:
        """Transition from active to paused."""
        self._transition(MissionStatus.PAUSED)

    def resume(self) -> None:
        """Transition from paused to active."""
        self._transition(MissionStatus.ACTIVE)

    def cancel(self) -> None:
        """Transition from any non-terminal state to cancelled."""
        self._transition(MissionStatus.CANCELLED)

    def add_wave(self, wave: Wave) -> None:
        """Add a wave to this mission."""
        self.waves.append(asdict(wave))
        self.updated_at = _now_iso()

    def add_proof(self, proof: Proof) -> None:
        """Add a proof to this mission."""
        self.proofs.append(asdict(proof))
        self.updated_at = _now_iso()

    def add_decision(self, decision: StopGoDecision) -> None:
        """Add a stop/go decision to this mission."""
        self.decisions.append(asdict(decision))
        self.updated_at = _now_iso()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Mission:
        """Deserialize from a dict, filling missing fields with defaults."""
        return cls(
            mission_id=data.get("mission_id", ""),
            name=data.get("name", ""),
            description=data.get("description", ""),
            status=data.get("status", "draft"),
            waves=data.get("waves", []),
            proofs=data.get("proofs", []),
            decisions=data.get("decisions", []),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        try:
            return json.dumps(self.to_dict(), sort_keys=True, default=str)
        except (TypeError, ValueError) as e:
            raise SerializationError(f"Failed to serialize to JSON: {e}") from e

    @classmethod
    def from_json(cls, json_str: str) -> Mission:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise SerializationError(f"Failed to parse JSON: {e}") from e
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def create_mission(
    name: str,
    description: str = "",
    metadata: Optional[dict[str, Any]] = None,
) -> Mission:
    """Create a new mission in draft status."""
    return Mission(
        name=name,
        description=description,
        metadata=metadata or {},
    )


def create_wave(
    name: str,
    description: str = "",
    metadata: Optional[dict[str, Any]] = None,
) -> Wave:
    """Create a new wave in pending status."""
    return Wave(
        name=name,
        description=description,
        metadata=metadata or {},
    )


def create_task(
    name: str,
    description: str = "",
    metadata: Optional[dict[str, Any]] = None,
) -> Task:
    """Create a new task in pending status."""
    return Task(
        name=name,
        description=description,
        metadata=metadata or {},
    )


def create_checkpoint(
    name: str,
    description: str = "",
    metadata: Optional[dict[str, Any]] = None,
) -> Checkpoint:
    """Create a new checkpoint in pending status."""
    return Checkpoint(
        name=name,
        description=description,
        metadata=metadata or {},
    )


def create_proof(
    claim: str,
    evidence: Optional[dict[str, Any]] = None,
    verifier: str = "",
    confidence: float = 0.0,
) -> Proof:
    """Create a new proof."""
    return Proof(
        claim=claim,
        evidence=evidence or {},
        verifier=verifier,
        confidence=confidence,
    )


def create_reviewer(
    kind: str = "verifier",
    name: str = "",
    decision: Optional[str] = None,
    reason: str = "",
) -> Reviewer:
    """Create a new reviewer."""
    return Reviewer(
        kind=kind,
        name=name,
        decision=decision,
        reason=reason,
    )


def create_decision(
    decision_type: str = "go",
    reason: str = "",
    reviewers: Optional[list[Reviewer]] = None,
    proofs: Optional[list[Proof]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> StopGoDecision:
    """Create a new stop/go decision."""
    return StopGoDecision(
        decision_type=decision_type,
        reason=reason,
        reviewers=[asdict(r) for r in (reviewers or [])],
        proofs=[asdict(p) for p in (proofs or [])],
        metadata=metadata or {},
    )


def all_tasks_completed(wave: Wave) -> bool:
    """Check if all tasks in a wave are completed."""
    if not wave.tasks:
        return False
    return all(t.get("status") == "completed" for t in wave.tasks)


def all_waves_completed(mission: Mission) -> bool:
    """Check if all waves in a mission are completed."""
    if not mission.waves:
        return False
    return all(w.get("status") == "completed" for w in mission.waves)


def all_checkpoints_passed(task: Task) -> bool:
    """Check if all checkpoints in a task are passed or skipped."""
    if not task.checkpoints:
        return True
    return all(
        c.get("status") in ("passed", "skipped")
        for c in task.checkpoints
    )


def get_latest_decision(mission: Mission) -> Optional[dict[str, Any]]:
    """Get the most recent stop/go decision for a mission."""
    if not mission.decisions:
        return None
    return mission.decisions[-1]


def count_proofs(mission: Mission) -> int:
    """Count total proofs across a mission, its waves, and their tasks."""
    count = len(mission.proofs)
    for wave_dict in mission.waves:
        wave = Wave.from_dict(wave_dict)
        count += len(wave.proofs)
        for task_dict in wave.tasks:
            task = Task.from_dict(task_dict)
            count += len(task.proofs)
            for cp_dict in task.checkpoints:
                cp = Checkpoint.from_dict(cp_dict)
                count += len(cp.proofs)
    return count
