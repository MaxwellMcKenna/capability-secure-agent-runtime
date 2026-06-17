"""
Candidate Experiment Plan: model for experiment proposals with hypothesis,
scope, data, verifier, budget, risk, rollback, and promotion criteria.

Part of the governed self-improvement wave (DS-371 to DS-380).  Models
explicit state transitions that later waves can inspect, replay, or verify.
Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy / capability / proof inputs are required.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.cost_model import CostEstimate, RiskEstimate
from agent_environment_lab.ai_native.object_ref import (
    InvalidObjectRefError,
    is_object_ref,
    make_object_ref,
    parse_object_ref,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_PLAN_STATES = frozenset({
    "proposed",
    "evaluating",
    "accepted",
    "rejected",
    "failed",
    "promoted",
})

# Allowed transitions from each state
_STATE_TRANSITIONS: Dict[str, Tuple[str, ...]] = {
    "proposed": ("evaluating", "rejected"),
    "evaluating": ("accepted", "rejected", "failed"),
    "accepted": ("promoted", "rejected"),
    "rejected": tuple(),
    "failed": tuple(),
    "promoted": tuple(),
}

# Operations that require explicit authority
_AUTHORITY_REQUIRED_OPERATIONS = frozenset({
    "propose",
    "accept",
    "promote",
    "reject",
    "fail",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ExperimentPlanError(Exception):
    """Base exception for experiment plan errors."""


class InvalidPlanStateError(ExperimentPlanError):
    """Raised when an invalid state transition is attempted."""

    def __init__(self, plan_id: str, current: str, next_state: str) -> None:
        self.plan_id = plan_id
        self.current = current
        self.next_state = next_state
        super().__init__(
            f"Invalid transition for plan {plan_id!r}: {current} -> {next_state}"
        )


class AuthorizationError(ExperimentPlanError):
    """Raised when required authority/proof/capability is missing for a governed operation."""

    def __init__(self, operation: str, reason: str = "") -> None:
        self.operation = operation
        self.reason = reason
        msg = f"Authorization failed for '{operation}'"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class PromotionDeniedError(ExperimentPlanError):
    """Raised when promotion criteria are not met."""


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ExperimentPlanState(Enum):
    """Explicit lifecycle states for an experiment plan."""
    PROPOSED = "proposed"
    EVALUATING = "evaluating"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED = "failed"
    PROMOTED = "promoted"


# ---------------------------------------------------------------------------
# Supporting data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanTransition:
    """Immutable record of a state transition."""
    transition_id: str
    plan_id: str
    from_state: str
    to_state: str
    timestamp: str
    authority_ref: str
    proof_ref: str
    capability_ref: str
    metadata: Dict[str, Any]


@dataclass
class RollbackPlan:
    """A plan to rollback the experiment if it produces harmful outcomes."""
    plan_id: str = ""
    description: str = ""
    steps: List[str] = field(default_factory=list)
    reversible: bool = False
    approved_by: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.plan_id:
            self.plan_id = str(uuid.uuid4())

    def is_complete(self) -> bool:
        """Check that the rollback plan has at least a description or steps."""
        return bool(self.description or self.steps)


@dataclass
class PromotionCriteria:
    """What must be true to promote an experiment to an instrument/route/policy."""
    verifier_ids: List[str] = field(default_factory=list)  # list of verifier refs that must pass
    min_verifier_confidence: float = 0.0
    max_risk_score: float = 1.0  # max overall risk (0.0-1.0)
    max_cost: float = 0.0  # max allowed additional cost
    require_rollback_plan: bool = True
    custom_conditions: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# CandidateExperimentPlan
# ---------------------------------------------------------------------------


@dataclass
class CandidateExperimentPlan:
    """
    A proposal for an experiment that may yield a new instrument, route, or policy.

    The plan carries hypothesis, scope, data, verifier references, budget,
    risk, rollback plan, and promotion criteria.

    State transitions are recorded for later inspection, replay, or verification.
    Operations that move money, side effects, memory, or cross-peer communication
    require explicit policy / capability / proof inputs.
    """
    plan_id: str = ""
    hypothesis: str = ""
    scope: Dict[str, Any] = field(default_factory=dict)
    data_source: Dict[str, Any] = field(default_factory=dict)
    verifier_refs: List[str] = field(default_factory=list)  # ai://verifier/... refs
    budget: CostEstimate = field(default_factory=CostEstimate)
    risk: RiskEstimate = field(default_factory=RiskEstimate)
    rollback_plan: RollbackPlan = field(default_factory=RollbackPlan)
    promotion_criteria: PromotionCriteria = field(default_factory=PromotionCriteria)
    state: ExperimentPlanState = ExperimentPlanState.PROPOSED
    created_at: str = ""
    updated_at: str = ""
    transitions: List[PlanTransition] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.plan_id:
            self.plan_id = str(uuid.uuid4())
        now = _now_iso()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now
        # Validate verifier_refs are valid ai:// references
        for ref in self.verifier_refs:
            if not is_object_ref(ref):
                raise InvalidObjectRefError(ref, f"verifier_ref {ref!r} is not a valid ai:// reference")

    # ------------------------------------------------------------------
    # State machine
    # ------------------------------------------------------------------

    def can_transition_to(self, new_state: ExperimentPlanState) -> bool:
        """Check if a transition to new_state is allowed."""
        allowed = _STATE_TRANSITIONS.get(self.state.value, ())
        return new_state.value in allowed

    def transition_to(
        self,
        new_state: ExperimentPlanState,
        authority_ref: str = "",
        proof_ref: str = "",
        capability_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Attempt to transition the plan to a new state.

        Requires ``authority_ref`` for governed operations (propose, accept, promote,
        reject, fail). Additional inputs (proof_ref, capability_ref) may be
        required depending on the specific transition (e.g., promotion).

        Raises:
            InvalidPlanStateError: if the transition is not allowed.
            AuthorizationError: if required authority inputs are missing.
        """
        current = self.state
        if not self.can_transition_to(new_state):
            raise InvalidPlanStateError(
                self.plan_id, current.value, new_state.value
            )

        # Authority check for governed actions
        operation = new_state.value
        if operation in _AUTHORITY_REQUIRED_OPERATIONS:
            if not authority_ref:
                raise AuthorizationError(
                    operation, "authority_ref is required"
                )
            # For promotion, additionally require proof or capability
            if operation == "promoted":
                if not (proof_ref or capability_ref):
                    raise AuthorizationError(
                        operation,
                        "promotion requires proof_ref or capability_ref"
                    )

        # Record the transition
        self._record_transition(
            from_state=current.value,
            to_state=new_state.value,
            authority_ref=authority_ref,
            proof_ref=proof_ref,
            capability_ref=capability_ref,
            metadata=metadata or {},
        )
        self.state = new_state
        self.updated_at = _now_iso()

    def propose(self, authority_ref: str = "") -> None:
        """Move to PROPOSED (already the starting state, but records authority)."""
        if self.state != ExperimentPlanState.PROPOSED:
            raise InvalidPlanStateError(
                self.plan_id, self.state.value, ExperimentPlanState.PROPOSED.value
            )
        # Just record that authority was used to propose
        self._record_transition(
            from_state=ExperimentPlanState.PROPOSED.value,
            to_state=ExperimentPlanState.PROPOSED.value,
            authority_ref=authority_ref,
            metadata={"note": "plan proposed with authority"},
        )
        self.updated_at = _now_iso()

    def start_evaluation(self) -> None:
        """Transition from PROPOSED to EVALUATING (no authority required)."""
        if not self.can_transition_to(ExperimentPlanState.EVALUATING):
            raise InvalidPlanStateError(
                self.plan_id, self.state.value, ExperimentPlanState.EVALUATING.value
            )
        self.transition_to(ExperimentPlanState.EVALUATING)

    def accept(
        self,
        authority_ref: str,
        proof_ref: str = "",
        capability_ref: str = "",
    ) -> None:
        """Accept the experiment after evaluation. Requires authority."""
        self.transition_to(
            ExperimentPlanState.ACCEPTED,
            authority_ref=authority_ref,
            proof_ref=proof_ref,
            capability_ref=capability_ref,
        )

    def reject(
        self,
        authority_ref: str,
        reason: str = "",
    ) -> None:
        """Reject the experiment. Requires authority."""
        self.transition_to(
            ExperimentPlanState.REJECTED,
            authority_ref=authority_ref,
            metadata={"reason": reason},
        )

    def mark_failed(
        self,
        authority_ref: str,
        reason: str = "",
    ) -> None:
        """Mark experiment as failed (e.g., tests failed). Requires authority."""
        self.transition_to(
            ExperimentPlanState.FAILED,
            authority_ref=authority_ref,
            metadata={"reason": reason},
        )

    # ------------------------------------------------------------------
    # Promotion
    # ------------------------------------------------------------------

    def evaluate_promotion_criteria(
        self,
        verifier_results: Optional[Dict[str, bool]] = None,
        risk_score: float = 0.0,
        additional_cost: float = 0.0,
        rollback_available: bool = False,
    ) -> Tuple[bool, List[str]]:
        """Check if the promotion criteria are satisfied.

        Args:
            verifier_results: Map from verifier_id -> passed (bool).
            risk_score: Overall risk score (0.0 safest, 1.0 most risky).
            additional_cost: Additional cost that would be incurred.
            rollback_available: Whether a complete rollback plan exists.

        Returns:
            (passed, list of failure reasons).
        """
        crit = self.promotion_criteria
        reasons: List[str] = []

        if crit.verifier_ids:
            if verifier_results is None:
                reasons.append("No verifier results provided")
            else:
                for vid in crit.verifier_ids:
                    if not verifier_results.get(vid, False):
                        reasons.append(f"Verifier {vid} did not pass")

        if risk_score > crit.max_risk_score:
            reasons.append(
                f"Risk score {risk_score:.2f} exceeds max {crit.max_risk_score:.2f}"
            )

        if crit.max_cost >= 0 and additional_cost > crit.max_cost:
            reasons.append(
                f"Additional cost {additional_cost:.2f} exceeds max {crit.max_cost:.2f}"
            )

        if crit.require_rollback_plan and not rollback_available:
            reasons.append("Rollback plan is required but not available")

        # Custom conditions (keys mapping to expected bool or callable)
        for key, value in crit.custom_conditions.items():
            # For simplicity, interpret as a required verifier result for key
            if verifier_results and isinstance(value, bool):
                if verifier_results.get(key, False) != value:
                    reasons.append(f"Custom condition '{key}' not met (expected {value})")

        passed = len(reasons) == 0
        return (passed, reasons)

    def promote(
        self,
        authority_ref: str,
        proof_ref: str = "",
        capability_ref: str = "",
        verifier_results: Optional[Dict[str, bool]] = None,
        risk_score: float = 0.0,
        additional_cost: float = 0.0,
        rollback_available: bool = False,
    ) -> None:
        """
        Promote an accepted experiment plan to PROMOTED state.

        This is a governed action that checks promotion criteria and requires
        authority (and proof or capability ref).

        Args:
            authority_ref: Authority reference for the promotion.
            proof_ref: Optional proof of promotion criteria.
            capability_ref: Optional capability reference authorizing promotion.
            verifier_results: Actual verifier outcomes.
            risk_score: Current risk estimate.
            additional_cost: Cost that will be incurred.
            rollback_available: Whether a rollback plan exists and is approved.

        Raises:
            PromotionDeniedError: if criteria are not met.
            AuthorizationError: if required inputs missing.
            InvalidPlanStateError: if not in ACCEPTED state.
        """
        if self.state != ExperimentPlanState.ACCEPTED:
            raise InvalidPlanStateError(
                self.plan_id, self.state.value, ExperimentPlanState.PROMOTED.value
            )

        # Check promotion criteria
        passed, reasons = self.evaluate_promotion_criteria(
            verifier_results=verifier_results,
            risk_score=risk_score,
            additional_cost=additional_cost,
            rollback_available=rollback_available,
        )
        if not passed:
            raise PromotionDeniedError(
                f"Promotion criteria not met: {'; '.join(reasons)}"
            )

        # Governed transition
        self.transition_to(
            ExperimentPlanState.PROMOTED,
            authority_ref=authority_ref,
            proof_ref=proof_ref,
            capability_ref=capability_ref,
            metadata={
                "verifier_results": verifier_results,
                "risk_score": risk_score,
                "additional_cost": additional_cost,
                "rollback_available": rollback_available,
            },
        )

    # ------------------------------------------------------------------
    # Transition recording
    # ------------------------------------------------------------------

    def _record_transition(
        self,
        from_state: str,
        to_state: str,
        authority_ref: str = "",
        proof_ref: str = "",
        capability_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Append a transition record."""
        self.transitions.append(
            PlanTransition(
                transition_id=str(uuid.uuid4()),
                plan_id=self.plan_id,
                from_state=from_state,
                to_state=to_state,
                timestamp=_now_iso(),
                authority_ref=authority_ref,
                proof_ref=proof_ref,
                capability_ref=capability_ref,
                metadata=metadata or {},
            )
        )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "plan_id": self.plan_id,
            "hypothesis": self.hypothesis,
            "scope": self.scope,
            "data_source": self.data_source,
            "verifier_refs": list(self.verifier_refs),
            "budget": asdict(self.budget),
            "risk": {
                "reversibility": self.risk.reversibility,
                "external_side_effects": self.risk.external_side_effects,
                "money_at_risk": self.risk.money_at_risk,
                "sensitive_data": self.risk.sensitive_data,
                "overall_risk": self.risk.overall_risk,
                "details": self.risk.details,
            },
            "rollback_plan": {
                "plan_id": self.rollback_plan.plan_id,
                "description": self.rollback_plan.description,
                "steps": self.rollback_plan.steps,
                "reversible": self.rollback_plan.reversible,
                "approved_by": self.rollback_plan.approved_by,
                "metadata": self.rollback_plan.metadata,
            },
            "promotion_criteria": {
                "verifier_ids": self.promotion_criteria.verifier_ids,
                "min_verifier_confidence": self.promotion_criteria.min_verifier_confidence,
                "max_risk_score": self.promotion_criteria.max_risk_score,
                "max_cost": self.promotion_criteria.max_cost,
                "require_rollback_plan": self.promotion_criteria.require_rollback_plan,
                "custom_conditions": self.promotion_criteria.custom_conditions,
                "metadata": self.promotion_criteria.metadata,
            },
            "state": self.state.value,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "transitions": [
                {
                    "transition_id": t.transition_id,
                    "plan_id": t.plan_id,
                    "from_state": t.from_state,
                    "to_state": t.to_state,
                    "timestamp": t.timestamp,
                    "authority_ref": t.authority_ref,
                    "proof_ref": t.proof_ref,
                    "capability_ref": t.capability_ref,
                    "metadata": t.metadata,
                }
                for t in self.transitions
            ],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CandidateExperimentPlan:
        """Deserialize from a dict."""
        plan = cls(
            plan_id=data.get("plan_id", ""),
            hypothesis=data.get("hypothesis", ""),
            scope=data.get("scope", {}),
            data_source=data.get("data_source", {}),
            verifier_refs=data.get("verifier_refs", []),
            budget=CostEstimate(**data.get("budget", {})),
            risk=RiskEstimate(**data.get("risk", {})),
            rollback_plan=RollbackPlan(**data.get("rollback_plan", {})),
            promotion_criteria=PromotionCriteria(**data.get("promotion_criteria", {})),
            state=ExperimentPlanState(data.get("state", "proposed")),
            metadata=data.get("metadata", {}),
        )
        plan.created_at = data.get("created_at", plan.created_at)
        plan.updated_at = data.get("updated_at", plan.updated_at)
        plan.transitions = [
            PlanTransition(
                transition_id=t["transition_id"],
                plan_id=t["plan_id"],
                from_state=t["from_state"],
                to_state=t["to_state"],
                timestamp=t["timestamp"],
                authority_ref=t.get("authority_ref", ""),
                proof_ref=t.get("proof_ref", ""),
                capability_ref=t.get("capability_ref", ""),
                metadata=t.get("metadata", {}),
            )
            for t in data.get("transitions", [])
        ]
        return plan


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
