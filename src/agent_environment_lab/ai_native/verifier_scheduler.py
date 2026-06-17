"""
Verifier Scheduler: order verifier runs by risk, cost, coverage, independence,
reputation, deadline, and required quorum.

Provides a pure scheduling engine that selects and orders verifier candidates
to meet quorum and budget/time constraints. Integrates with VerifierMesh,
CostModel, and ReputationLedger via explicit policy inputs when fetching
candidates.

Where authority, side effects, money, or cross-peer communication appear,
explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VerifierSchedulerError(Exception):
    """Base exception for verifier scheduler errors."""
    pass


class InsufficientCandidatesError(VerifierSchedulerError):
    """Raised when too few candidates meet the constraints to satisfy quorum."""
    pass


class AuthorizationError(VerifierSchedulerError):
    """Raised when a required authorization token is missing or invalid."""
    pass


class InvalidStateTransitionError(VerifierSchedulerError):
    """Raised when an invalid state transition is attempted."""
    pass


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class ScheduleState(Enum):
    """States of a scheduling process."""
    IDLE = "idle"
    BUILDING = "building"
    READY = "ready"
    FAILED = "failed"


# Valid transitions for ScheduleState
_VALID_SCHEDULE_TRANSITIONS: Dict[ScheduleState, frozenset] = {
    ScheduleState.IDLE: frozenset({ScheduleState.BUILDING}),
    ScheduleState.BUILDING: frozenset({ScheduleState.READY, ScheduleState.FAILED}),
    ScheduleState.READY: frozenset(),
    ScheduleState.FAILED: frozenset(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class VerifierCandidate:
    """A single verifier with scheduling attributes."""
    verifier_id: str
    risk_score: float               # 0.0 (safe) .. 1.0 (risky)
    estimated_cost: float
    coverage_score: float           # 0.0 .. 1.0
    independence_score: float       # 0.0 .. 1.0
    reputation: float
    execution_time_estimate: float  # seconds
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScheduleConstraints:
    """Constraints and weights for the scheduling algorithm."""
    quorum: int
    max_cost: float = float("inf")
    deadline: Optional[float] = None  # Unix timestamp; verifiers must complete before this
    risk_threshold: float = 1.0
    min_coverage: float = 0.0
    min_independence: float = 0.0
    min_reputation: float = -float("inf")
    # Scoring weights (negative encourages lower values)
    weight_risk: float = -1.0
    weight_cost: float = -1.0
    weight_coverage: float = 1.0
    weight_independence: float = 1.0
    weight_reputation: float = 1.0
    weight_time: float = 0.0  # negative favours fast verifiers
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ScheduleEvent:
    """A state transition during scheduling."""
    event_id: str
    schedule_id: str
    from_state: str
    to_state: str
    reason: str = ""
    timestamp: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifierSchedule:
    """Result of a scheduling run."""
    schedule_id: str
    candidates: List[VerifierCandidate] = field(default_factory=list)
    state: ScheduleState = ScheduleState.IDLE
    events: List[ScheduleEvent] = field(default_factory=list)
    created_at: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def _add_event(
        self,
        from_state: ScheduleState,
        to_state: ScheduleState,
        reason: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if to_state not in _VALID_SCHEDULE_TRANSITIONS.get(from_state, frozenset()):
            raise InvalidStateTransitionError(
                f"Cannot transition from {from_state.value} to {to_state.value}"
            )
        event = ScheduleEvent(
            event_id=str(uuid.uuid4()),
            schedule_id=self.schedule_id,
            from_state=from_state.value,
            to_state=to_state.value,
            reason=reason,
            timestamp=time.time(),
            metadata=metadata or {},
        )
        self.events.append(event)
        self.state = to_state

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "schedule_id": self.schedule_id,
            "candidates": [c.__dict__ for c in self.candidates],
            "state": self.state.value,
            "events": [e.__dict__ for e in self.events],
            "created_at": self.created_at,
            "metadata": self.metadata,
        }


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


# ---------------------------------------------------------------------------
# VerifierScheduler
# ---------------------------------------------------------------------------


class VerifierScheduler:
    """
    Scheduler that selects and orders verifier candidates to meet quorum and
    constraints while maximising a weighted score.

    The scheduling process is pure given the candidate data and constraints;
    side-effect issues (fetching candidates from VerifierMesh, cost estimation,
    reputation) are handled externally. A dedicated function
    `fetch_verifier_candidates` is provided for that purpose, requiring
    explicit authorization.
    """

    def __init__(self) -> None:
        pass

    def schedule(
        self,
        candidates: Sequence[VerifierCandidate],
        constraints: ScheduleConstraints,
    ) -> VerifierSchedule:
        """
        Build a schedule from the given candidates and constraints.

        Steps:
        1. Filter candidates by individual thresholds.
        2. Score remaining candidates.
        3. Greedily select highest-scoring candidates up to quorum,
           respecting max_cost and deadline (time budget).
        4. Record state transitions: IDLE -> BUILDING, then READY or FAILED.

        Args:
            candidates: List of verifier candidates to choose from.
            constraints: Scheduling constraints and weights.

        Returns:
            A VerifierSchedule containing the ordered selected candidates
            and state transitions. State will be READY if quorum met,
            otherwise FAILED.

        Raises:
            ValueError: If constraints.quorum <= 0.
        """
        if constraints.quorum <= 0:
            raise ValueError("quorum must be positive")

        schedule = VerifierSchedule(
            schedule_id=str(uuid.uuid4()),
            created_at=_now_timestamp(),
        )

        # Transition: IDLE -> BUILDING
        schedule._add_event(
            from_state=ScheduleState.IDLE,
            to_state=ScheduleState.BUILDING,
            reason="scheduling started",
        )

        # --- Filtering ---
        filtered: List[VerifierCandidate] = []
        for c in candidates:
            if c.risk_score > constraints.risk_threshold:
                continue
            if c.coverage_score < constraints.min_coverage:
                continue
            if c.independence_score < constraints.min_independence:
                continue
            if c.reputation < constraints.min_reputation:
                continue
            # Individual cost can exceed max_cost? We check total later.
            filtered.append(c)

        if len(filtered) < constraints.quorum:
            schedule._add_event(
                from_state=ScheduleState.BUILDING,
                to_state=ScheduleState.FAILED,
                reason=(
                    f"After filtering, only {len(filtered)} candidates remain, "
                    f"quorum is {constraints.quorum}"
                ),
            )
            return schedule

        # --- Scoring ---
        def score(candidate: VerifierCandidate) -> float:
            return (
                constraints.weight_risk * candidate.risk_score
                + constraints.weight_cost * candidate.estimated_cost
                + constraints.weight_coverage * candidate.coverage_score
                + constraints.weight_independence * candidate.independence_score
                + constraints.weight_reputation * candidate.reputation
                + constraints.weight_time * candidate.execution_time_estimate
            )

        scored = sorted(filtered, key=score, reverse=True)

        # --- Greedy selection ---
        now = _now_timestamp()
        time_budget = float("inf")
        if constraints.deadline is not None:
            time_budget = max(0.0, constraints.deadline - now)
            if time_budget <= 0.0:
                schedule._add_event(
                    from_state=ScheduleState.BUILDING,
                    to_state=ScheduleState.FAILED,
                    reason="deadline already passed",
                )
                return schedule

        selected: List[VerifierCandidate] = []
        total_cost = 0.0
        total_time = 0.0

        for cand in scored:
            if len(selected) >= constraints.quorum:
                break
            if total_cost + cand.estimated_cost > constraints.max_cost:
                continue
            if total_time + cand.execution_time_estimate > time_budget:
                continue
            selected.append(cand)
            total_cost += cand.estimated_cost
            total_time += cand.execution_time_estimate

        if len(selected) < constraints.quorum:
            schedule._add_event(
                from_state=ScheduleState.BUILDING,
                to_state=ScheduleState.FAILED,
                reason=(
                    f"Could not assemble quorum of {constraints.quorum}; "
                    f"selected {len(selected)} within cost/time budgets"
                ),
            )
            return schedule

        schedule.candidates = selected
        schedule._add_event(
            from_state=ScheduleState.BUILDING,
            to_state=ScheduleState.READY,
            reason=f"schedule ready with {len(selected)} verifiers",
            metadata={
                "selected_count": len(selected),
                "total_cost": total_cost,
                "total_time": total_time,
            },
        )

        return schedule


# ---------------------------------------------------------------------------
# External integration (requires explicit authorization)
# ---------------------------------------------------------------------------


def fetch_verifier_candidates(
    verifier_mesh: Any,
    authorization_token: str,
    *,
    cost_model: Any = None,
    reputation_ledger: Any = None,
    risk_estimates: Optional[Dict[str, float]] = None,
    coverage_estimates: Optional[Dict[str, float]] = None,
    independence_estimates: Optional[Dict[str, float]] = None,
    execution_time_estimates: Optional[Dict[str, float]] = None,
) -> List[VerifierCandidate]:
    """
    Fetch verifier candidates from the verifier mesh, optionally enriched
    with cost, reputation, risk, coverage, independence, and execution time.

    Args:
        verifier_mesh: A VerifierMesh instance.
        authorization_token: A non-empty token proving authority to access the mesh.
        cost_model: Optional object with method `estimate_verifier_cost(verifier_id) -> CostEstimate`
                    (CostEstimate expected to have a `.total` attribute).
        reputation_ledger: Optional object with method `score(agent_id) -> float`.
        risk_estimates: Optional mapping from verifier_id to risk score (0-1).
        coverage_estimates: Optional mapping from verifier_id to coverage score.
        independence_estimates: Optional mapping from verifier_id to independence score.
        execution_time_estimates: Optional mapping from verifier_id to execution time in seconds.

    Returns:
        A list of VerifierCandidate objects.

    Raises:
        AuthorizationError: If authorization_token is empty or invalid.
    """
    if not authorization_token or not isinstance(authorization_token, str):
        raise AuthorizationError("authorization_token must be a non-empty string")

    # Fetch verifier specs from mesh (side effect gated by auth token)
    try:
        verifiers = verifier_mesh.list()
    except AttributeError:
        raise VerifierSchedulerError(
            "verifier_mesh does not have a list() method"
        )

    candidates: List[VerifierCandidate] = []
    for spec in verifiers:
        verifier_id = spec.verifier_id

        # Cost
        estimated_cost = 0.0
        if cost_model is not None:
            try:
                # Expect CostEstimate with .total
                cost_est = cost_model.estimate_verifier_cost(verifier_id)
                estimated_cost = float(getattr(cost_est, "total", 0.0))
            except Exception:
                estimated_cost = 0.0  # fallback

        # Reputation
        rep = 0.0
        if reputation_ledger is not None:
            # The verifier may be associated with a seller id; we use spec.name for now
            try:
                rep = float(reputation_ledger.score(spec.name))
            except Exception:
                rep = 0.0

        risk = risk_estimates.get(verifier_id, 0.5) if risk_estimates else 0.5
        coverage = coverage_estimates.get(verifier_id, 0.5) if coverage_estimates else 0.5
        independence = independence_estimates.get(verifier_id, 0.5) if independence_estimates else 0.5
        exec_time = execution_time_estimates.get(verifier_id, 1.0) if execution_time_estimates else 1.0

        candidates.append(
            VerifierCandidate(
                verifier_id=verifier_id,
                risk_score=risk,
                estimated_cost=estimated_cost,
                coverage_score=coverage,
                independence_score=independence,
                reputation=rep,
                execution_time_estimate=exec_time,
                metadata={
                    "name": spec.name,
                    "type": spec.verifier_type,
                },
            )
        )

    return candidates
