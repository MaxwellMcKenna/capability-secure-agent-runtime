"""
Mission Command API: human command plane for missions, goals, constraints,
resources, risk tolerance, approval policies, and stop conditions.

Provides a narrow, typed module for modeling and controlling missions with
explicit state transitions that can be inspected, replayed, or verified by
later waves. Where authority, money, side effects, memory, or cross-peer
communication appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_MISSION_STATUSES = frozenset({
    "defined",
    "pending_approval",
    "approved",
    "active",
    "paused",
    "completed",
    "failed",
    "cancelled",
})

VALID_GOAL_PRIORITIES = frozenset({"low", "normal", "high", "critical"})

VALID_STOP_CONDITION_TYPES = frozenset({
    "time_limit",
    "cost_limit",
    "resource_limit",
    "risk_threshold",
    "approval_denied",
    "manual_stop",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MissionCommandError(Exception):
    """Base exception for mission command errors."""
    pass


class InvalidStatusTransitionError(MissionCommandError):
    """Raised when an invalid mission status transition is attempted."""

    def __init__(self, mission_id: str, from_status: str, to_status: str) -> None:
        self.mission_id = mission_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition mission '{mission_id}' from '{from_status}' to '{to_status}'"
        )


class MissionNotFoundError(MissionCommandError):
    """Raised when a mission is not found."""

    def __init__(self, mission_id: str) -> None:
        self.mission_id = mission_id
        super().__init__(f"Mission not found: {mission_id!r}")


class ConstraintViolationError(MissionCommandError):
    """Raised when a constraint is violated."""

    def __init__(self, constraint_id: str, reason: str) -> None:
        self.constraint_id = constraint_id
        self.reason = reason
        super().__init__(f"Constraint '{constraint_id}' violated: {reason}")


class StopConditionTriggeredError(MissionCommandError):
    """Raised when a stop condition is triggered."""

    def __init__(self, stop_condition_id: str, reason: str) -> None:
        self.stop_condition_id = stop_condition_id
        self.reason = reason
        super().__init__(f"Stop condition '{stop_condition_id}' triggered: {reason}")


class ApprovalRequiredError(MissionCommandError):
    """Raised when a required approval is missing."""
    pass


class ResourceShortfallError(MissionCommandError):
    """Raised when resources are insufficient."""
    pass


class RiskThresholdExceededError(MissionCommandError):
    """Raised when risk exceeds allowed tolerance."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class MissionStatus(Enum):
    """Status of a mission."""
    DEFINED = "defined"
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    ACTIVE = "active"
    PAUSED = "paused"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class GoalPriority(Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


class StopConditionType(Enum):
    TIME_LIMIT = "time_limit"
    COST_LIMIT = "cost_limit"
    RESOURCE_LIMIT = "resource_limit"
    RISK_THRESHOLD = "risk_threshold"
    APPROVAL_DENIED = "approval_denied"
    MANUAL_STOP = "manual_stop"


# ---------------------------------------------------------------------------
# Valid status transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[MissionStatus, set[MissionStatus]] = {
    MissionStatus.DEFINED: {
        MissionStatus.PENDING_APPROVAL,
        MissionStatus.CANCELLED,
    },
    MissionStatus.PENDING_APPROVAL: {
        MissionStatus.APPROVED,
        MissionStatus.CANCELLED,
    },
    MissionStatus.APPROVED: {
        MissionStatus.ACTIVE,
        MissionStatus.CANCELLED,
    },
    MissionStatus.ACTIVE: {
        MissionStatus.PAUSED,
        MissionStatus.COMPLETED,
        MissionStatus.FAILED,
        MissionStatus.CANCELLED,
    },
    MissionStatus.PAUSED: {
        MissionStatus.ACTIVE,
        MissionStatus.CANCELLED,
    },
    MissionStatus.COMPLETED: frozenset(),
    MissionStatus.FAILED: {
        MissionStatus.DEFINED,
        MissionStatus.CANCELLED,
    },
    MissionStatus.CANCELLED: frozenset(),
}


def _validate_transition(from_status: MissionStatus, to_status: MissionStatus) -> None:
    allowed = _VALID_TRANSITIONS.get(from_status, frozenset())
    if to_status not in allowed:
        raise InvalidStatusTransitionError(
            "", from_status.value, to_status.value
        )


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class Goal:
    """A single goal within a mission."""
    goal_id: str = ""
    description: str = ""
    priority: str = GoalPriority.NORMAL.value
    success_criteria: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.priority not in VALID_GOAL_PRIORITIES:
            raise ValueError(f"Invalid priority '{self.priority}'")
        if not self.goal_id:
            self.goal_id = _generate_id()
        if not self.description.strip():
            raise ValueError("Goal description must be non-empty")


@dataclass
class Constraint:
    """A constraint or rule that must be satisfied during a mission."""
    constraint_id: str = ""
    constraint_type: str = ""  # e.g., "max_cost", "require_capability", "deny_risk_above"
    config: Dict[str, Any] = field(default_factory=dict)
    description: str = ""
    enabled: bool = True

    def __post_init__(self) -> None:
        if not self.constraint_id:
            self.constraint_id = _generate_id()


@dataclass
class ResourceNeeds:
    """Resources required for a mission."""
    resource_type: str = ""  # one of VALID_RESOURCE_TYPES from resource_allocator
    amount: float = 0.0
    unit: str = ""
    is_hard_limit: bool = True  # if True, mission fails if limit exceeded


@dataclass
class RiskTolerance:
    """Risk tolerance configuration for a mission."""
    max_overall_score: float = 0.7
    per_category_max: Dict[str, float] = field(default_factory=dict)
    require_rollback_plan: bool = True


@dataclass
class ApprovalPolicy:
    """Approval policy for mission actions."""
    require_approval_for_start: bool = True
    require_approval_for_complete: bool = False
    require_approval_for_fail: bool = False
    require_approval_for_cancel: bool = True
    require_approval_for_pause: bool = False
    auto_approve_after_seconds: Optional[float] = None


@dataclass
class StopCondition:
    """A condition that, if met, will halt or cancel the mission."""
    stop_id: str = ""
    stop_type: str = ""  # one of VALID_STOP_CONDITION_TYPES
    target: str = ""  # e.g., resource type or metric name
    threshold: Any = None
    description: str = ""

    def __post_init__(self) -> None:
        if not self.stop_id:
            self.stop_id = _generate_id()
        if self.stop_type not in VALID_STOP_CONDITION_TYPES:
            raise ValueError(f"Invalid stop type '{self.stop_type}'")


@dataclass
class MissionEvent:
    """A state transition event for a mission."""
    event_id: str
    mission_id: str
    from_status: str
    to_status: str
    reason: str
    timestamp: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Mission:
    """A mission: a container for goals, constraints, resources, risk, approval,
    and stop conditions, with explicit state transitions."""
    mission_id: str = ""
    name: str = ""
    description: str = ""
    owner: str = ""
    status: str = MissionStatus.DEFINED.value
    goals: List[Goal] = field(default_factory=list)
    constraints: List[Constraint] = field(default_factory=list)
    resources: List[ResourceNeeds] = field(default_factory=list)
    risk_tolerance: Optional[RiskTolerance] = None
    approval_policy: Optional[ApprovalPolicy] = None
    stop_conditions: List[StopCondition] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""
    _events: List[MissionEvent] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        if not self.mission_id:
            self.mission_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if not self.risk_tolerance:
            self.risk_tolerance = RiskTolerance()
        if not self.approval_policy:
            self.approval_policy = ApprovalPolicy()

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(
        self,
        new_status: MissionStatus,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        *,
        grant_id: Optional[str] = None,
        proof: Optional[Any] = None,
        approval_signature: Optional[str] = None,
    ) -> None:
        """
        Transition to a new status with explicit authority, proof, and
        approval inputs when required by policy.
        """
        current = MissionStatus(self.status)
        if new_status not in _VALID_TRANSITIONS.get(current, set()):
            raise InvalidStatusTransitionError(
                self.mission_id, current.value, new_status.value
            )

        # Authority check: require a grant_id for privileged transitions
        if grant_id is None and new_status not in {
            MissionStatus.DEFINED, MissionStatus.PENDING_APPROVAL
        }:
            raise MissionCommandError(
                f"grant_id is required to transition mission to '{new_status.value}'"
            )

        # Approval check for start/complete/fail/cancel/pause per policy
        policy = self.approval_policy
        require_approval = False
        if new_status == MissionStatus.ACTIVE and policy.require_approval_for_start:
            require_approval = True
        elif new_status == MissionStatus.COMPLETED and policy.require_approval_for_complete:
            require_approval = True
        elif new_status == MissionStatus.FAILED and policy.require_approval_for_fail:
            require_approval = True
        elif new_status == MissionStatus.CANCELLED and policy.require_approval_for_cancel:
            require_approval = True
        elif new_status == MissionStatus.PAUSED and policy.require_approval_for_pause:
            require_approval = True

        if require_approval and not approval_signature:
            raise ApprovalRequiredError(
                f"Approval is required to transition to '{new_status.value}'. "
                "Provide an approval_signature."
            )

        # Record event
        event = MissionEvent(
            event_id=_generate_id(),
            mission_id=self.mission_id,
            from_status=current.value,
            to_status=new_status.value,
            reason=reason,
            timestamp=_now_iso(),
            metadata=metadata or {},
        )
        self._events.append(event)

        self.status = new_status.value
        self.updated_at = _now_iso()

    def submit_for_approval(
        self,
        reason: str = "",
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> None:
        """Transition from DEFINED to PENDING_APPROVAL."""
        self._transition(
            MissionStatus.PENDING_APPROVAL,
            reason=reason,
            grant_id=grant_id,
            approval_signature=approval_signature,
        )

    def approve(
        self,
        reason: str = "",
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> None:
        """Transition from PENDING_APPROVAL to APPROVED."""
        self._transition(
            MissionStatus.APPROVED,
            reason=reason,
            grant_id=grant_id,
            approval_signature=approval_signature,
        )

    def start(
        self,
        reason: str = "",
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> None:
        """Transition from APPROVED to ACTIVE."""
        self._transition(
            MissionStatus.ACTIVE,
            reason=reason,
            grant_id=grant_id,
            approval_signature=approval_signature,
        )

    def pause(
        self,
        reason: str = "",
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> None:
        """Transition from ACTIVE to PAUSED."""
        self._transition(
            MissionStatus.PAUSED,
            reason=reason,
            grant_id=grant_id,
            approval_signature=approval_signature,
        )

    def resume(
        self,
        reason: str = "",
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> None:
        """Transition from PAUSED to ACTIVE."""
        self._transition(
            MissionStatus.ACTIVE,
            reason=reason,
            grant_id=grant_id,
            approval_signature=approval_signature,
        )

    def complete(
        self,
        reason: str = "",
        grant_id: Optional[str] = None,
        proof: Optional[Any] = None,
        approval_signature: Optional[str] = None,
    ) -> None:
        """Transition from ACTIVE to COMPLETED."""
        self._transition(
            MissionStatus.COMPLETED,
            reason=reason,
            grant_id=grant_id,
            proof=proof,
            approval_signature=approval_signature,
        )

    def fail(
        self,
        reason: str = "",
        grant_id: Optional[str] = None,
        proof: Optional[Any] = None,
        approval_signature: Optional[str] = None,
    ) -> None:
        """Transition from ACTIVE to FAILED."""
        self._transition(
            MissionStatus.FAILED,
            reason=reason,
            grant_id=grant_id,
            proof=proof,
            approval_signature=approval_signature,
        )

    def cancel(
        self,
        reason: str = "",
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> None:
        """Transition to CANCELLED from any allowed source state."""
        self._transition(
            MissionStatus.CANCELLED,
            reason=reason,
            grant_id=grant_id,
            approval_signature=approval_signature,
        )

    # ------------------------------------------------------------------
    # Constraints check
    # ------------------------------------------------------------------

    def check_constraints(
        self,
        context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, List[str]]:
        """Evaluate enabled constraints against a context dict.

        Returns (passed, list of violation messages). If no constraints
        are defined, returns (True, []).
        """
        violations: List[str] = []
        ctx = context or {}
        for c in self.constraints:
            if not c.enabled:
                continue
            passed = _evaluate_constraint(c, ctx)
            if not passed:
                violations.append(f"Constraint '{c.constraint_id}' failed: {c.description or c.constraint_type}")
        return len(violations) == 0, violations

    # ------------------------------------------------------------------
    # Stop conditions check
    # ------------------------------------------------------------------

    def check_stop_conditions(
        self,
        current_metrics: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, List[StopCondition]]:
        """Check if any enabled stop condition is triggered by the current metrics.

        Returns (any_triggered, list of triggered StopCondition).
        """
        triggered: List[StopCondition] = []
        metrics = current_metrics or {}
        for sc in self.stop_conditions:
            if _check_stop_condition(sc, metrics):
                triggered.append(sc)
        return len(triggered) > 0, triggered

    # ------------------------------------------------------------------
    # Resource check
    # ------------------------------------------------------------------

    def check_resource_sufficiency(
        self,
        available_resources: Dict[str, float],
    ) -> Tuple[bool, List[str]]:
        """Check if available_resources satisfy all hard-limit ResourceNeeds.

        Returns (sufficient, list of shortfall messages).
        """
        shortfalls: List[str] = []
        for r in self.resources:
            if r.is_hard_limit:
                available = available_resources.get(r.resource_type, 0.0)
                if available < r.amount:
                    shortfalls.append(
                        f"Resource '{r.resource_type}' needs {r.amount} {r.unit} "
                        f"but only {available} available"
                    )
        return len(shortfalls) == 0, shortfalls

    # ------------------------------------------------------------------
    # Risk check
    # ------------------------------------------------------------------

    def check_risk(
        self,
        overall_score: float,
        category_scores: Optional[Dict[str, float]] = None,
    ) -> Tuple[bool, str]:
        """Check if a given risk profile is acceptable according to this
        mission's RiskTolerance.

        Returns (acceptable, reason).
        """
        rt = self.risk_tolerance
        if rt is None:
            return True, "No risk tolerance defined"

        if overall_score > rt.max_overall_score:
            return False, f"Overall risk {overall_score:.2f} exceeds max {rt.max_overall_score:.2f}"

        if category_scores and rt.per_category_max:
            for cat, score in category_scores.items():
                cat_max = rt.per_category_max.get(cat)
                if cat_max is not None and score > cat_max:
                    return False, f"Category '{cat}' risk {score:.2f} exceeds max {cat_max:.2f}"

        return True, "Risk within tolerance"

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize this Mission to a JSON-compatible dict."""
        return {
            "mission_id": self.mission_id,
            "name": self.name,
            "description": self.description,
            "owner": self.owner,
            "status": self.status,
            "goals": [asdict(g) for g in self.goals],
            "constraints": [asdict(c) for c in self.constraints],
            "resources": [asdict(r) for r in self.resources],
            "risk_tolerance": asdict(self.risk_tolerance) if self.risk_tolerance else None,
            "approval_policy": asdict(self.approval_policy) if self.approval_policy else None,
            "stop_conditions": [asdict(sc) for sc in self.stop_conditions],
            "metadata": dict(self.metadata),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> Mission:
        """Deserialize a Mission from a dict (typically created by to_dict)."""
        return cls(
            mission_id=data["mission_id"],
            name=data["name"],
            description=data["description"],
            owner=data["owner"],
            status=data.get("status", MissionStatus.DEFINED.value),
            goals=[Goal(**g) for g in data.get("goals", [])],
            constraints=[Constraint(**c) for c in data.get("constraints", [])],
            resources=[ResourceNeeds(**r) for r in data.get("resources", [])],
            risk_tolerance=RiskTolerance(**data["risk_tolerance"]) if data.get("risk_tolerance") else None,
            approval_policy=ApprovalPolicy(**data["approval_policy"]) if data.get("approval_policy") else None,
            stop_conditions=[StopCondition(**s) for s in data.get("stop_conditions", [])],
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def events(self) -> List[MissionEvent]:
        """Return the ordered list of state transition events."""
        return list(self._events)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _evaluate_constraint(constraint: Constraint, context: Dict[str, Any]) -> bool:
    """Evaluate a single constraint against a context. Simplified implementation."""
    ctype = constraint.constraint_type
    config = constraint.config
    if ctype == "max_cost":
        cost = context.get("cost", 0.0)
        max_cost = config.get("max_cost", 0.0)
        return cost <= max_cost
    elif ctype == "require_capability":
        required = set(config.get("capabilities", []))
        present = set(context.get("capabilities", []))
        return required.issubset(present)
    elif ctype == "deny_risk_above":
        risk = context.get("risk_score", 0.0)
        max_risk = config.get("max_risk", 1.0)
        return risk <= max_risk
    elif ctype == "human_approval_required":
        return context.get("human_approval", False) is True
    elif ctype == "metadata_equals":
        key = config.get("key", "")
        expected = config.get("value")
        actual = context.get(key)
        return actual == expected
    # Unknown constraint type defaults to pass
    return True


def _check_stop_condition(stop: StopCondition, metrics: Dict[str, Any]) -> bool:
    """Check if a stop condition is triggered by the given metrics."""
    stype = stop.stop_type
    target = stop.target
    threshold = stop.threshold
    current = metrics.get(target)
    if current is None:
        return False

    if stype == StopConditionType.TIME_LIMIT.value:
        # threshold is max seconds; current is elapsed seconds
        return float(current) >= float(threshold)
    elif stype == StopConditionType.COST_LIMIT.value:
        return float(current) >= float(threshold)
    elif stype == StopConditionType.RESOURCE_LIMIT.value:
        return float(current) >= float(threshold)
    elif stype == StopConditionType.RISK_THRESHOLD.value:
        return float(current) >= float(threshold)
    elif stype == StopConditionType.APPROVAL_DENIED.value:
        # Boolean context: triggered if the target approval is denied
        return bool(current)
    elif stype == StopConditionType.MANUAL_STOP.value:
        # Manual stop: if current is truthy, trigger
        return bool(current)
    return False


# ---------------------------------------------------------------------------
# MissionCommand - unified command plane
# ---------------------------------------------------------------------------


class MissionCommand:
    """
    Unified mission command API for human operators.

    Provides methods to define, approve, start, pause, resume, complete,
    fail, and cancel missions with explicit policy/capability/proof inputs.
    Delegates detailed constraint, resource, risk, and stop condition
    evaluation to composable modules.
    """

    def __init__(self) -> None:
        self._missions: Dict[str, Mission] = {}

    def define_mission(
        self,
        name: str,
        description: str,
        owner: str,
        goals: Optional[List[Goal]] = None,
        constraints: Optional[List[Constraint]] = None,
        resources: Optional[List[ResourceNeeds]] = None,
        risk_tolerance: Optional[RiskTolerance] = None,
        approval_policy: Optional[ApprovalPolicy] = None,
        stop_conditions: Optional[List[StopCondition]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Mission:
        """Create a new mission in DEFINED status."""
        mission = Mission(
            mission_id=_generate_id(),
            name=name.strip(),
            description=description.strip(),
            owner=owner.strip(),
            goals=goals or [],
            constraints=constraints or [],
            resources=resources or [],
            risk_tolerance=risk_tolerance,
            approval_policy=approval_policy,
            stop_conditions=stop_conditions or [],
            metadata=metadata or {},
        )
        self._missions[mission.mission_id] = mission
        return mission

    def get_mission(self, mission_id: str) -> Mission:
        """Retrieve a mission by ID. Raises MissionNotFoundError if missing."""
        m = self._missions.get(mission_id)
        if m is None:
            raise MissionNotFoundError(mission_id)
        return m

    def list_missions(
        self,
        status: Optional[str] = None,
        owner: Optional[str] = None,
    ) -> List[Mission]:
        """List missions, optionally filtered by status and/or owner."""
        result = list(self._missions.values())
        if status is not None:
            result = [m for m in result if m.status == status]
        if owner is not None:
            result = [m for m in result if m.owner == owner]
        return result

    def submit_for_approval(
        self,
        mission_id: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> Mission:
        """Move mission from DEFINED to PENDING_APPROVAL."""
        mission = self.get_mission(mission_id)
        mission.submit_for_approval(reason=reason, grant_id=grant_id,
                                   approval_signature=approval_signature)
        return mission

    def approve(
        self,
        mission_id: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> Mission:
        """Move mission from PENDING_APPROVAL to APPROVED."""
        mission = self.get_mission(mission_id)
        mission.approve(reason=reason, grant_id=grant_id,
                        approval_signature=approval_signature)
        return mission

    def start(
        self,
        mission_id: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> Mission:
        """Start the mission (APPROVED -> ACTIVE)."""
        mission = self.get_mission(mission_id)
        mission.start(reason=reason, grant_id=grant_id,
                      approval_signature=approval_signature)
        return mission

    def pause(
        self,
        mission_id: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> Mission:
        """Pause the mission (ACTIVE -> PAUSED)."""
        mission = self.get_mission(mission_id)
        mission.pause(reason=reason, grant_id=grant_id,
                      approval_signature=approval_signature)
        return mission

    def resume(
        self,
        mission_id: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> Mission:
        """Resume the mission (PAUSED -> ACTIVE)."""
        mission = self.get_mission(mission_id)
        mission.resume(reason=reason, grant_id=grant_id,
                       approval_signature=approval_signature)
        return mission

    def complete(
        self,
        mission_id: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        proof: Optional[Any] = None,
        approval_signature: Optional[str] = None,
    ) -> Mission:
        """Complete the mission (ACTIVE -> COMPLETED)."""
        mission = self.get_mission(mission_id)
        mission.complete(reason=reason, grant_id=grant_id,
                         proof=proof, approval_signature=approval_signature)
        return mission

    def fail(
        self,
        mission_id: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        proof: Optional[Any] = None,
        approval_signature: Optional[str] = None,
    ) -> Mission:
        """Fail the mission (ACTIVE -> FAILED)."""
        mission = self.get_mission(mission_id)
        mission.fail(reason=reason, grant_id=grant_id,
                     proof=proof, approval_signature=approval_signature)
        return mission

    def cancel(
        self,
        mission_id: str,
        reason: str = "",
        *,
        grant_id: Optional[str] = None,
        approval_signature: Optional[str] = None,
    ) -> Mission:
        """Cancel the mission (any source -> CANCELLED)."""
        mission = self.get_mission(mission_id)
        mission.cancel(reason=reason, grant_id=grant_id,
                       approval_signature=approval_signature)
        return mission

    def check_mission(
        self,
        mission_id: str,
        context: Optional[Dict[str, Any]] = None,
        available_resources: Optional[Dict[str, float]] = None,
        risk_score: float = 0.0,
        risk_categories: Optional[Dict[str, float]] = None,
        stop_metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Run a comprehensive check: constraints, resources, risk, and stop conditions.

        Returns a dict with 'passed' bool and lists of violations.
        """
        mission = self.get_mission(mission_id)
        result: Dict[str, Any] = {"passed": True, "violations": []}

        # Constraints
        constraints_passed, constraint_msgs = mission.check_constraints(context)
        if not constraints_passed:
            result["passed"] = False
            result["violations"].append({"type": "constraint", "messages": constraint_msgs})

        # Resources
        if available_resources is not None:
            resources_sufficient, resource_msgs = mission.check_resource_sufficiency(available_resources)
            if not resources_sufficient:
                result["passed"] = False
                result["violations"].append({"type": "resource", "messages": resource_msgs})

        # Risk
        risk_ok, risk_reason = mission.check_risk(risk_score, risk_categories)
        if not risk_ok:
            result["passed"] = False
            result["violations"].append({"type": "risk", "messages": [risk_reason]})

        # Stop conditions
        if stop_metrics is not None:
            stop_triggered, triggered_list = mission.check_stop_conditions(stop_metrics)
            if stop_triggered:
                result["passed"] = False
                result["violations"].append({
                    "type": "stop_condition",
                    "messages": [f"Stop condition '{sc.stop_id}' triggered" for sc in triggered_list],
                })

        return result
