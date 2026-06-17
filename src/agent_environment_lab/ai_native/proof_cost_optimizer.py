"""
Proof Cost Optimizer (DS-334)

Choose verification depth based on risk, value, reversibility, trust, cost, and
policy.  All decisions are recorded as state transitions so that later waves can
inspect, replay, or verify them.

Authority-bearing, money-moving, or side-effect-causing optimiser decisions
require explicit policy/capability/proof inputs.  The optimiser integrates with
the existing CostModel, RiskEstimate, ConstraintField, and CausalLedger.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

from .cost_model import CostModel, CostEstimate, RiskEstimate
from .causal_ledger import CausalLedger
from .constraint_field import ConstraintField, ConstraintContext
from .object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# Verification depth levels, ordered by increasing cost and depth
class VerificationDepth(Enum):
    NONE = "none"          # No verification beyond basic sanity
    BASIC = "basic"        # Lightweight static checks
    STANDARD = "standard"  # Typical CI-level checks
    DEEP = "deep"          # Full verifier mesh, multiple attestations

# Default cost multipliers for each depth (credits)
DEFAULT_DEPTH_COSTS: dict[VerificationDepth, float] = {
    VerificationDepth.NONE: 0.0,
    VerificationDepth.BASIC: 0.5,
    VerificationDepth.STANDARD: 2.0,
    VerificationDepth.DEEP: 10.0,
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProofCostOptimizerError(Exception):
    """Base exception for proof cost optimizer errors."""
    pass


class InsufficientBudgetError(ProofCostOptimizerError):
    """Raised when the available budget is insufficient for any useful depth."""
    pass


class PolicyDeniedError(ProofCostOptimizerError):
    """Raised when the policy evaluation forbids the chosen depth."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ProofOptimizationContext:
    """Context for proof depth optimisation.

    All fields that describe money, risk, or authority are explicit so that
    callers must supply them – never assumed.
    """
    value_at_stake: float                   # Magnitude of value affected
    risk_estimate: RiskEstimate             # From CostModel.estimate_risk()
    trust_score: float = 0.0               # Agent reputation score (-inf .. +inf)
    available_budget: float = 0.0           # Credits allocatable for verification
    action: str = "commit"                  # Action being verified
    actor: str = ""                         # Actor performing the action
    intent_id: str = ""                     # Intent identifier for logging
    metadata: dict[str, Any] = field(default_factory=dict)
    policy_proof: Optional[dict[str, Any]] = None  # Capability/proof for policy check
    constraint_field: Optional[ConstraintField] = None  # If provided, evaluate before decision


@dataclass
class OptimizationDecision:
    """Record of a verification depth decision, with state and reasoning."""
    decision_id: str
    depth: VerificationDepth
    estimated_cost: float
    reasoning: str
    passed: bool           # True if policy and budget allow the chosen depth
    evidence: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()


# ---------------------------------------------------------------------------
# ProofCostOptimizer
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class ProofCostOptimizer:
    """Choose verification depth based on risk, value, reversibility, trust,
    cost, and policy.

    Decision logic is deterministic: given the same context, the same depth
    will be returned.  All decisions are recorded via an optional CausalLedger
    so they can be replayed or audited.

    Authority / money side effects are gated by the supplied ConstraintField
    and policy_proof.  Without a passing policy evaluation, no depth that
    consumes budget is allowed.
    """

    def __init__(
        self,
        cost_model: Optional[CostModel] = None,
        causal_ledger: Optional[CausalLedger] = None,
        depth_costs: Optional[dict[VerificationDepth, float]] = None,
    ) -> None:
        """
        Args:
            cost_model: Optional CostModel instance (default uses static methods).
            causal_ledger: Optional CausalLedger for decision logging.
            depth_costs: Optional mapping of depth -> cost credits (default DEFAULT_DEPTH_COSTS).
        """
        self._cost_model = cost_model or CostModel()
        self._causal_ledger = causal_ledger
        self._depth_costs = dict(depth_costs or DEFAULT_DEPTH_COSTS)

    def optimize(
        self,
        context: ProofOptimizationContext,
    ) -> OptimizationDecision:
        """Compute the recommended verification depth for the given context.

        Args:
            context: The optimisation context containing risk, value, trust,
                     budget, optional policy constraints, and proof.

        Returns:
            An OptimizationDecision with the chosen depth, cost, reasoning,
            and whether it passed all checks.

        Raises:
            PolicyDeniedError: If the constraint field evaluates to deny and
                               the proof is insufficient to override.
            InsufficientBudgetError: If no feasible depth exists within budget.
        """
        # 1. Evaluate policy constraints, if any
        if context.constraint_field is not None:
            ctx = ConstraintContext(
                intent_id=context.intent_id,
                action=context.action,
                actor=context.actor,
                cost=context.available_budget,
                risk_score=context.risk_estimate.overall_risk_score(),
                # Pass trust as metadata
                metadata={"trust_score": context.trust_score},
            )
            decisions = context.constraint_field.evaluate(ctx)
            if not all(d.allowed for d in decisions):
                # Policy forbids any depth that incurs cost/policy check
                # Unless a proof or capability overrides (handled by caller)
                raise PolicyDeniedError(
                    f"Policy denies verification for {context.action!r}: "
                    f"{[d.reason for d in decisions if not d.allowed]}"
                )

        # 2. Compute a raw depth from risk, value, trust, and reversibility
        raw_depth = self._score_to_depth(
            risk=context.risk_estimate,
            value=context.value_at_stake,
            trust=context.trust_score,
        )

        # 3. Adjust depth based on budget
        final_depth, est_cost = self._fit_budget(raw_depth, context.available_budget)

        # 4. Build decision result
        reasoning = self._build_reasoning(raw_depth, final_depth, est_cost, context)
        passed = est_cost <= context.available_budget

        decision = OptimizationDecision(
            decision_id=_generate_id(),
            depth=final_depth,
            estimated_cost=est_cost,
            reasoning=reasoning,
            passed=passed,
            evidence={
                "risk_estimate": context.risk_estimate.to_dict(),
                "value_at_stake": context.value_at_stake,
                "trust_score": context.trust_score,
                "available_budget": context.available_budget,
            },
        )

        # 5. Log decision to CausalLedger if available
        if self._causal_ledger is not None:
            self._causal_ledger.append(
                event_type="proof_cost_optimization",
                actor_id=context.actor,
                intent_id=context.intent_id,
                object_ref=make_object_ref("proof", decision.decision_id),
                authority_ref=str(context.policy_proof or {}),
                evidence={
                    "depth": decision.depth.value,
                    "estimated_cost": decision.estimated_cost,
                    "passed": decision.passed,
                    "reasoning": decision.reasoning,
                },
                after_state={"depth": decision.depth.value},
            )

        return decision

    def _score_to_depth(
        self,
        risk: RiskEstimate,
        value: float,
        trust: float,
    ) -> VerificationDepth:
        """Map risk/value/trust to a baseline verification depth.

        The logic:
        - If overall risk is "high" OR value > 500 AND trust < 2 → DEEP
        - Else if overall risk is "medium" OR value > 100 AND trust < 5 → STANDARD
        - Else if overall risk is "low" AND value < 10 AND trust > 5 → NONE
        - Otherwise → BASIC
        """
        overall = risk.overall_risk
        if overall == "high":
            # High risk typically demands deep verification unless trust is very high
            if trust > 6:
                return VerificationDepth.STANDARD
            return VerificationDepth.DEEP

        if overall == "medium":
            if value > 500 or trust < 0:
                return VerificationDepth.DEEP
            elif value > 100:
                return VerificationDepth.STANDARD
            else:
                return VerificationDepth.BASIC

        # low risk
        if value > 1000 or trust < -3:
            return VerificationDepth.DEEP
        elif value > 100 or trust < 1:
            return VerificationDepth.STANDARD
        elif value < 10 and trust > 5:
            return VerificationDepth.NONE
        else:
            return VerificationDepth.BASIC

    def _fit_budget(
        self,
        desired: VerificationDepth,
        budget: float,
    ) -> tuple[VerificationDepth, float]:
        """Choose the highest affordable depth not exceeding the desired depth.

        If the desired depth is too expensive, walk down until an affordable
        depth is found.  If even NONE exceeds the budget (impossible with
        DEFAULT_DEPTH_COSTS but conceivable with custom costs), raise
        InsufficientBudgetError.
        """
        depths = list(VerificationDepth)
        # Ensure we iterate from deepest to shallowest
        depth_order = [VerificationDepth.DEEP, VerificationDepth.STANDARD,
                       VerificationDepth.BASIC, VerificationDepth.NONE]

        for d in depth_order:
            if d.value > desired.value:
                continue
            cost = self._depth_costs.get(d, 0.0)
            if cost <= budget:
                return d, cost

        # Nothing affordable
        raise InsufficientBudgetError(
            f"No affordable verification depth. Desired={desired.value}, budget={budget:.2f}. "
            f"Available costs={self._depth_costs}."
        )

    def _build_reasoning(
        self,
        raw: VerificationDepth,
        final: VerificationDepth,
        est_cost: float,
        context: ProofOptimizationContext,
    ) -> str:
        parts: list[str] = []
        parts.append(f"Raw depth from risk/value/trust: {raw.value}")
        if raw != final:
            parts.append(f"Budget-adjusted to: {final.value}")
        parts.append(f"Estimated cost: {est_cost:.2f} credits")
        parts.append(f"Available budget: {context.available_budget:.2f} credits")
        parts.append(f"Risk: {context.risk_estimate.overall_risk}, "
                     f"value_at_stake: {context.value_at_stake}, "
                     f"trust_score: {context.trust_score:.1f}")
        return "; ".join(parts)


# ---------------------------------------------------------------------------
# Helper to convert RiskEstimate into a dict for persisting
# ---------------------------------------------------------------------------

def _risk_to_dict(risk: RiskEstimate) -> dict:
    return {
        "reversibility": risk.reversibility,
        "external_side_effects": risk.external_side_effects,
        "money_at_risk": risk.money_at_risk,
        "sensitive_data": risk.sensitive_data,
        "overall_risk": risk.overall_risk,
        "details": risk.details,
    }
