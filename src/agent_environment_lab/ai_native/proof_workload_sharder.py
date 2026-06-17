"""
Proof Workload Sharder: shard verifier work by risk, cost, independence,
data locality, and quorum.

Provides dataclasses for workloads and verifier attributes, a deterministic
sharding planner, and explicit state transitions for plan lifecycle.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProofSharderError(Exception):
    """Base exception for proof workload sharder errors."""
    pass


class InsufficientVerifiersError(ProofSharderError):
    """Raised when not enough verifiers meet the requirements for a workload."""

    def __init__(self, proof_id: str, required: int, available: int) -> None:
        super().__init__(
            f"Proof {proof_id} requires {required} verifiers, "
            f"but only {available} are eligible"
        )


class IndependenceConstraintError(ProofSharderError):
    """Raised when independence constraints cannot be satisfied."""

    def __init__(self, proof_id: str, message: str) -> None:
        super().__init__(f"Independence constraint failed for proof {proof_id}: {message}")


class InvalidShardPlanError(ProofSharderError):
    """Raised when a sharding plan is invalid."""

    pass


class PlanStateTransitionError(ProofSharderError):
    """Raised when an invalid plan state transition is attempted."""

    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProofWorkload:
    """Describes a proof that needs verifier work distribution.

    Attributes:
        proof_id: Unique identifier of the proof.
        risk_score: Estimated risk of the verification (0.0 = safe, 1.0 = critical).
        estimated_cost: Base cost estimate for verification (informational).
        data_locality: Optional tag (e.g., region, namespace) to prefer colocated verifiers.
        required_quorum: Minimum number of distinct verifiers that must pass.
        independence_constraint: If True, no two assigned verifiers may belong to the same
            independence group (e.g., provider). If False, no constraint.
    """
    proof_id: str
    risk_score: float = 0.5
    estimated_cost: float = 1.0
    data_locality: str | None = None
    required_quorum: int = 1
    independence_constraint: bool = True

    def __post_init__(self) -> None:
        if not self.proof_id:
            raise ValueError("proof_id must be non-empty")
        if not (0.0 <= self.risk_score <= 1.0):
            raise ValueError("risk_score must be between 0.0 and 1.0")
        if self.required_quorum < 1:
            raise ValueError("required_quorum must be at least 1")


@dataclass(frozen=True)
class VerifierAttributes:
    """Attributes of a verifier node used for sharding decisions.

    Attributes:
        verifier_id: Unique identifier of the verifier (references a VerifierSpec).
        trust_score: Continuous trustworthiness measure, roughly -1.0 (untrusted) to 1.0 (trusted).
        cost_per_verification: Estimated cost to run this verifier once.
        location: Optional location tag (e.g., 'us-east', 'eu-west') for data locality.
        independence_group: Optional group identifier (e.g., provider name). Verifiers in the
            same group are considered not independent.
    """
    verifier_id: str
    trust_score: float = 0.0
    cost_per_verification: float = 0.0
    location: str | None = None
    independence_group: str | None = None

    def __post_init__(self) -> None:
        if not self.verifier_id:
            raise ValueError("verifier_id must be non-empty")
        if not (-1.0 <= self.trust_score <= 1.0):
            raise ValueError("trust_score must be between -1.0 and 1.0")


@dataclass(frozen=True)
class ShardAssignment:
    """A single shard assignment: which verifier is assigned to a proof.

    This models a discrete, auditable assignment decision.
    """
    assignment_id: str
    proof_id: str
    verifier_id: str
    reason: str = ""

    @classmethod
    def create(cls, proof_id: str, verifier_id: str, reason: str = "") -> ShardAssignment:
        return cls(
            assignment_id=str(uuid.uuid4()),
            proof_id=proof_id,
            verifier_id=verifier_id,
            reason=reason,
        )


# Valid plan states
PLAN_STATE_PLANNED = "planned"
PLAN_STATE_COMMITTED = "committed"
PLAN_STATE_EXECUTED = "executed"
PLAN_STATE_ERROR = "error"

VALID_PLAN_STATES = frozenset({PLAN_STATE_PLANNED, PLAN_STATE_COMMITTED, PLAN_STATE_EXECUTED, PLAN_STATE_ERROR})

_VALID_PLAN_TRANSITIONS: dict[str, set[str]] = {
    PLAN_STATE_PLANNED: {PLAN_STATE_COMMITTED, PLAN_STATE_ERROR},
    PLAN_STATE_COMMITTED: {PLAN_STATE_EXECUTED, PLAN_STATE_ERROR},
    PLAN_STATE_EXECUTED: set(),
    PLAN_STATE_ERROR: set(),
}


@dataclass
class ShardingPlan:
    """A complete sharding plan for a set of proofs.

    State transitions: planned -> committed -> executed, or to error.
    """
    plan_id: str
    assignments: list[ShardAssignment] = field(default_factory=list)
    state: str = PLAN_STATE_PLANNED
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.plan_id:
            self.plan_id = str(uuid.uuid4())
        if self.state not in VALID_PLAN_STATES:
            raise ValueError(f"Invalid plan state: {self.state!r}")

    def transition_to(self, new_state: str) -> None:
        allowed = _VALID_PLAN_TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise PlanStateTransitionError(
                f"Cannot transition from '{self.state}' to '{new_state}'"
            )
        self.state = new_state

    def commit(self) -> None:
        """Transition from planned to committed."""
        self.transition_to(PLAN_STATE_COMMITTED)

    def mark_executed(self) -> None:
        """Transition from committed to executed."""
        self.transition_to(PLAN_STATE_EXECUTED)

    def mark_error(self) -> None:
        """Transition to error state."""
        self.transition_to(PLAN_STATE_ERROR)


# ---------------------------------------------------------------------------
# Sharding logic
# ---------------------------------------------------------------------------


def _trust_threshold(risk_score: float) -> float:
    """Derive the minimum trust score required for a given risk level.

    Higher risk demands higher trust.
    Maps risk [0,1] to trust requirement [0,1].
    """
    # Linear mapping, but could be tuned.
    return risk_score


def _eligible_verifiers(
    workload: ProofWorkload,
    verifiers: Sequence[VerifierAttributes],
) -> list[VerifierAttributes]:
    """Return verifiers eligible for the given workload based on risk and locality."""
    min_trust = _trust_threshold(workload.risk_score)
    candidates = []
    for attr in verifiers:
        if attr.trust_score < min_trust:
            continue
        if workload.data_locality is not None and attr.location != workload.data_locality:
            continue
        candidates.append(attr)
    return candidates


def _select_independent_subset(
    candidates: list[VerifierAttributes],
    quorum: int,
) -> list[VerifierAttributes]:
    """Select a subset of verifiers meeting independence and cost objectives.

    Sorts by cost, then greedily picks distinct independence groups until
    the quorum is met.  If independence_constraint is False, simply picks
    the cheapest quorum verifiers without group restriction.

    Returns the selected list or raises InsufficientVerifiersError if
    not enough distinct groups exist.
    """
    if quorum <= 0:
        raise ValueError("quorum must be positive")

    sorted_by_cost = sorted(candidates, key=lambda a: a.cost_per_verification)
    selected: list[VerifierAttributes] = []
    used_groups: set[str | None] = set()

    for attr in sorted_by_cost:
        if len(selected) >= quorum:
            break
        group = attr.independence_group
        if group in used_groups:
            # Already used a verifier from this group,
            # but the caller can decide if we allow duplicates.
            # For strict independence, we skip; otherwise we could add.
            continue
        selected.append(attr)
        used_groups.add(group)

    if len(selected) < quorum:
        raise InsufficientVerifiersError("", quorum, len(selected))
    return selected


def _build_assignments(
    workload: ProofWorkload,
    selected_verifiers: list[VerifierAttributes],
) -> list[ShardAssignment]:
    assignments = []
    for attr in selected_verifiers:
        reason = (
            f"risk={workload.risk_score}, trust={attr.trust_score}, "
            f"cost={attr.cost_per_verification}, group={attr.independence_group}"
        )
        assignments.append(
            ShardAssignment.create(workload.proof_id, attr.verifier_id, reason)
        )
    return assignments


def create_shard_plan(
    workloads: Sequence[ProofWorkload],
    verifiers: Sequence[VerifierAttributes],
    fail_fast: bool = True,
) -> ShardingPlan:
    """Build a deterministic sharding plan for a set of proof workloads.

    Args:
        workloads: List of proof workloads with risk, quorum, locality, independence.
        verifiers: Available verifiers with attributes.
        fail_fast: If True, raises on the first workload that cannot be satisfied.

    Returns:
        A ShardingPlan with state 'planned', containing all assignments.

    Raises:
        InsufficientVerifiersError: If any workload cannot be satisfied.
    """
    all_assignments: list[ShardAssignment] = []

    for wl in workloads:
        eligible = _eligible_verifiers(wl, verifiers)
        if len(eligible) < wl.required_quorum:
            if fail_fast:
                raise InsufficientVerifiersError(
                    wl.proof_id, wl.required_quorum, len(eligible)
                )
            else:
                # Skip this workload, but could record error in metadata.
                continue

        if wl.independence_constraint:
            # Ensure enough distinct groups exist
            distinct_groups = {a.independence_group for a in eligible}
            # We need at least quorum distinct groups.
            if len(distinct_groups) < wl.required_quorum:
                if fail_fast:
                    raise IndependenceConstraintError(
                        wl.proof_id,
                        f"Needed {wl.required_quorum} distinct groups, "
                        f"but only {len(distinct_groups)} are available: "
                        f"{sorted(str(g) for g in distinct_groups)}",
                    )
                else:
                    continue

            selected = _select_independent_subset(eligible, wl.required_quorum)
        else:
            # Without independence, just pick the cheapest quorum verifiers.
            sorted_by_cost = sorted(eligible, key=lambda a: a.cost_per_verification)
            selected = sorted_by_cost[: wl.required_quorum]
            if len(selected) < wl.required_quorum:
                if fail_fast:
                    raise InsufficientVerifiersError(
                        wl.proof_id, wl.required_quorum, len(selected)
                    )
                else:
                    continue

        assignments = _build_assignments(wl, selected)
        all_assignments.extend(assignments)

    plan = ShardingPlan(
        assignments=all_assignments,
        state=PLAN_STATE_PLANNED,
        metadata={
            "workload_count": len(workloads),
            "verifier_count": len(verifiers),
            "total_assignments": len(all_assignments),
        },
    )
    return plan


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def shard_assignment_to_dict(assignment: ShardAssignment) -> dict[str, Any]:
    return asdict(assignment)


def shard_assignment_from_dict(data: dict[str, Any]) -> ShardAssignment:
    return ShardAssignment(
        assignment_id=data["assignment_id"],
        proof_id=data["proof_id"],
        verifier_id=data["verifier_id"],
        reason=data.get("reason", ""),
    )


def shard_plan_to_dict(plan: ShardingPlan) -> dict[str, Any]:
    return {
        "plan_id": plan.plan_id,
        "state": plan.state,
        "assignments": [shard_assignment_to_dict(a) for a in plan.assignments],
        "metadata": plan.metadata,
    }


def shard_plan_from_dict(data: dict[str, Any]) -> ShardingPlan:
    plan = ShardingPlan(
        plan_id=data["plan_id"],
        state=data.get("state", PLAN_STATE_PLANNED),
        metadata=data.get("metadata", {}),
    )
    plan.assignments = [
        shard_assignment_from_dict(a) for a in data.get("assignments", [])
    ]
    return plan


def workload_to_dict(wl: ProofWorkload) -> dict[str, Any]:
    return asdict(wl)


def workload_from_dict(data: dict[str, Any]) -> ProofWorkload:
    return ProofWorkload(**data)


def verifier_attrs_to_dict(attr: VerifierAttributes) -> dict[str, Any]:
    return asdict(attr)


def verifier_attrs_from_dict(data: dict[str, Any]) -> VerifierAttributes:
    return VerifierAttributes(**data)
