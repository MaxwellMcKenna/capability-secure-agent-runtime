"""
Cost-aware admission control: deny, defer, split, or route intents when
budget, attention, model, latency, or risk limits would be exceeded.

Provides a deterministic controller that evaluates incoming intents against
resource budgets, risk thresholds, attention availability, and latency limits.
Integrates with ResourceAllocator, AttentionScheduler, and CausalLedger for
state tracking and auditability.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    BudgetExhaustedError,
)
from agent_environment_lab.ai_native.cost_model import CostEstimate, RiskEstimate
from agent_environment_lab.ai_native.causal_ledger import CausalLedger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Valid admission decisions
_VALID_DECISIONS = frozenset({"admit", "deny", "defer", "split", "route"})

# Resource types used for admission checks
_ADMISSION_RESOURCE_TYPES = frozenset({
    "money_credits",
    "human_attention",
    "model_calls",
    "wall_time",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AdmissionControlError(Exception):
    """Base exception for admission control errors."""
    pass


class InvalidDecisionError(AdmissionControlError):
    """Raised when an invalid decision is used."""

    def __init__(self, decision: str) -> None:
        self.decision = decision
        super().__init__(f"Invalid admission decision: {decision!r}")


# ---------------------------------------------------------------------------
# AdmissionDecision enum
# ---------------------------------------------------------------------------


class AdmissionDecision(str, Enum):
    """Admission decision for an intent."""
    ADMIT = "admit"
    DENY = "deny"
    DEFER = "defer"
    SPLIT = "split"
    ROUTE = "route"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AdmissionThresholds:
    """Thresholds for admission control checks.

    All thresholds are inclusive: a value equal to the threshold is allowed.
    Set to float('inf') to disable a threshold.
    """
    max_total_cost: float = float("inf")
    max_risk_score: float = 1.0
    max_model_calls: float = float("inf")
    max_wall_time_seconds: float = float("inf")
    max_attention: float = float("inf")
    min_reputation: float = float("-inf")


@dataclass
class AdmissionRequest:
    """Request to admit an intent with estimated resource usage and risk."""
    request_id: str
    intent_id: str
    actor_id: str
    goal: str
    estimated_cost: CostEstimate = field(default_factory=CostEstimate)
    estimated_risk: RiskEstimate = field(default_factory=RiskEstimate)
    required_model_calls: float = 0.0
    required_wall_time_seconds: float = 0.0
    required_attention: float = 0.0
    required_capabilities: list[str] = field(default_factory=list)
    priority: int = 0
    splittable: bool = False
    max_subtasks: int = 4
    routable: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdmissionResult:
    """Result of an admission evaluation."""
    decision: AdmissionDecision
    reason: str
    request_id: str
    intent_id: str
    suggested_subtasks: list[dict[str, Any]] = field(default_factory=list)
    suggested_route_targets: list[str] = field(default_factory=list)
    checked_limits: dict[str, bool] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AdmissionEvent:
    """A recorded admission decision event."""
    event_id: str
    request_id: str
    intent_id: str
    actor_id: str
    decision: str
    reason: str
    cost_total: float
    risk_score: str
    model_calls: float
    wall_time_seconds: float
    attention: float
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_decision(decision: str) -> None:
    if decision not in _VALID_DECISIONS:
        raise InvalidDecisionError(decision)


# ---------------------------------------------------------------------------
# CostAwareAdmissionController
# ---------------------------------------------------------------------------


class CostAwareAdmissionController:
    """
    Controller that admits, denies, defers, splits, or routes intents based on
    cost, risk, model, latency, and attention limits.

    Integrates with ResourceAllocator for budget tracking, AttentionScheduler
    for human attention, and CausalLedger for audit logging. Can also operate
    in a standalone mode with static thresholds.

    Deterministic: given the same state and request, always returns the same decision.
    """

    def __init__(
        self,
        thresholds: Optional[AdmissionThresholds] = None,
        resource_allocator: Optional[ResourceAllocator] = None,
        attention_scheduler: Any = None,
        causal_ledger: Optional[CausalLedger] = None,
    ) -> None:
        """
        Args:
            thresholds: Admission thresholds. Defaults to unlimited.
            resource_allocator: Optional ResourceAllocator for budget tracking.
            attention_scheduler: Optional AttentionScheduler for human attention limits.
            causal_ledger: Optional CausalLedger for audit events.
        """
        self._thresholds = thresholds or AdmissionThresholds()
        self._resource_allocator = resource_allocator
        self._attention_scheduler = attention_scheduler
        self._causal_ledger = causal_ledger

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, request: AdmissionRequest) -> AdmissionResult:
        """Evaluate an admission request and return a decision.

        Checks are performed in order of severity:
        1. Risk score check
        2. Total cost check
        3. Model calls check
        4. Wall time (latency) check
        5. Attention check
        6. If all pass -> ADMIT
        7. If any fail, attempt alternatives: DEFER (attention first), SPLIT, ROUTE,
           DEFER (model/wall-time), DENY

        Args:
            request: The admission request to evaluate.

        Returns:
            An AdmissionResult with the decision and reasoning.

        Raises:
            InvalidDecisionError: Never, but validates internal decision strings.
        """
        checked_limits: dict[str, bool] = {}
        denial_reasons: list[str] = []

        # 1. Risk check
        risk_ok = self._check_risk(request)
        checked_limits["risk"] = risk_ok
        if not risk_ok:
            denial_reasons.append(
                f"Risk score '{request.estimated_risk.overall_risk}' exceeds maximum"
            )

        # 2. Total cost check
        cost_ok = self._check_cost(request)
        checked_limits["cost"] = cost_ok
        if not cost_ok:
            denial_reasons.append("Total cost exceeds budget limit")

        # 3. Model calls check
        model_ok = self._check_model_calls(request)
        checked_limits["model_calls"] = model_ok
        if not model_ok:
            denial_reasons.append("Model calls exceed limit")

        # 4. Wall time check
        wall_time_ok = self._check_wall_time(request)
        checked_limits["wall_time"] = wall_time_ok
        if not wall_time_ok:
            denial_reasons.append("Wall time (latency) exceeds limit")

        # 5. Attention check
        attention_ok = self._check_attention(request)
        checked_limits["attention"] = attention_ok
        if not attention_ok:
            denial_reasons.append("Attention exceeds available budget")

        # 6. All passed -> ADMIT
        if all(checked_limits.values()):
            result = self._make_result(
                request,
                AdmissionDecision.ADMIT,
                "All admission checks passed",
                checked_limits,
            )
            self._record_event(request, result)
            return result

        # 7. Attempt alternatives in order:
        #    DEFER (attention only), SPLIT (cost+risk ok), ROUTE (risk ok),
        #    DEFER (model/wall-time only), DENY

        # DEFER: if only attention failed and attention may become available later
        if not attention_ok and risk_ok and cost_ok and model_ok and wall_time_ok:
            result = self._make_result(
                request,
                AdmissionDecision.DEFER,
                "Human attention not currently available; defer for later",
                checked_limits,
            )
            self._record_event(request, result)
            return result

        # SPLIT: if splittable, cost is too high, and risk is acceptable
        if request.splittable and not cost_ok and risk_ok:
            subtasks = self._suggest_split(request)
            if subtasks:
                result = self._make_result(
                    request,
                    AdmissionDecision.SPLIT,
                    f"Intent cost exceeds limit but can be split into {len(subtasks)} subtasks",
                    checked_limits,
                    suggested_subtasks=subtasks,
                )
                self._record_event(request, result)
                return result

        # ROUTE: if routable and risk is acceptable
        if request.routable and risk_ok:
            result = self._make_result(
                request,
                AdmissionDecision.ROUTE,
                "Local resource limits exceeded; route to another agent",
                checked_limits,
                suggested_route_targets=["peer_router"],
            )
            self._record_event(request, result)
            return result

        # DEFER: if model_calls or wall_time alone fails and everything else ok
        if risk_ok and cost_ok and attention_ok and \
           ((not model_ok and wall_time_ok) or (model_ok and not wall_time_ok)):
            result = self._make_result(
                request,
                AdmissionDecision.DEFER,
                f"Resource limit temporarily exceeded: {'; '.join(denial_reasons)}. Defer for later.",
                checked_limits,
            )
            self._record_event(request, result)
            return result

        # DENY: hard failure
        result = self._make_result(
            request,
            AdmissionDecision.DENY,
            f"Admission denied: {'; '.join(denial_reasons)}",
            checked_limits,
        )
        self._record_event(request, result)
        return result

    def admit_only(self, request: AdmissionRequest) -> AdmissionResult:
        """Evaluates and returns ADMIT only if all checks pass; otherwise DENY.

        This is a simplified version that does not attempt defer, split, or route.
        """
        result = self.evaluate(request)
        if result.decision != AdmissionDecision.ADMIT:
            result = self._make_result(
                request,
                AdmissionDecision.DENY,
                result.reason,
                result.checked_limits,
            )
            self._record_event(request, result)
        return result

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_risk(self, request: AdmissionRequest) -> bool:
        """Check if the estimated risk is within the acceptable threshold."""
        max_risk = self._thresholds.max_risk_score
        risk_score = self._risk_to_numeric(request.estimated_risk.overall_risk)
        return risk_score <= max_risk

    def _check_cost(self, request: AdmissionRequest) -> bool:
        """Check if the total cost is within budget limits."""
        total_cost = request.estimated_cost.total_cost

        # 1. Check static threshold
        if total_cost > self._thresholds.max_total_cost:
            return False

        # 2. Check against ResourceAllocator money_credits budget
        if self._resource_allocator is not None:
            try:
                usage = self._resource_allocator.get_usage(
                    request.intent_id, "money_credits"
                )
                if usage.budget_limit > 0 and usage.total_used + total_cost > usage.budget_limit:
                    return False
            except Exception:
                pass  # If we can't check, don't fail

        return True

    def _check_model_calls(self, request: AdmissionRequest) -> bool:
        """Check if model calls are within limits."""
        required = request.required_model_calls

        # 1. Check static threshold
        if required > self._thresholds.max_model_calls:
            return False

        # 2. Check against ResourceAllocator model_calls budget
        if self._resource_allocator is not None:
            try:
                usage = self._resource_allocator.get_usage(
                    request.intent_id, "model_calls"
                )
                if usage.budget_limit > 0 and usage.total_used + required > usage.budget_limit:
                    return False
            except Exception:
                pass

        return True

    def _check_wall_time(self, request: AdmissionRequest) -> bool:
        """Check if wall time (latency) is within limits."""
        required = request.required_wall_time_seconds

        # 1. Check static threshold
        if required > self._thresholds.max_wall_time_seconds:
            return False

        # 2. Check against ResourceAllocator wall_time budget
        if self._resource_allocator is not None:
            try:
                usage = self._resource_allocator.get_usage(
                    request.intent_id, "wall_time"
                )
                if usage.budget_limit > 0 and usage.total_used + required > usage.budget_limit:
                    return False
            except Exception:
                pass

        return True

    def _check_attention(self, request: AdmissionRequest) -> bool:
        """Check if human attention is available."""
        required = request.required_attention

        # 1. Check static threshold
        if required > self._thresholds.max_attention:
            return False

        # 2. Check against ResourceAllocator human_attention budget
        if self._resource_allocator is not None:
            try:
                usage = self._resource_allocator.get_usage(
                    request.intent_id, "human_attention"
                )
                if usage.budget_limit > 0 and usage.total_used + required > usage.budget_limit:
                    return False
            except Exception:
                pass

        # 3. Check against AttentionScheduler if available
        if self._attention_scheduler is not None:
            try:
                # AttentionScheduler returns a decision about whether attention is available
                # We import AttentionItem dynamically to avoid hard dependency
                from agent_environment_lab.ai_native.attention_scheduler import (
                    AttentionItem,
                )
                item = AttentionItem(
                    item_id=request.request_id,
                    intent_id=request.intent_id,
                    required_attention=required,
                    priority=request.priority,
                )
                decision = self._attention_scheduler.schedule(item)
                # If the scheduler denies or defers, attention is not available now
                if decision.outcome == "denied":
                    return False
            except Exception:
                pass

        return True

    # ------------------------------------------------------------------
    # Alternative suggestion helpers
    # ------------------------------------------------------------------

    def _suggest_split(self, request: AdmissionRequest) -> list[dict[str, Any]]:
        """Suggest how to split an intent into smaller subtasks.

        Returns a list of subtask descriptions, each with a portion of the
        original cost. Only returns a suggestion if splitting is feasible.
        """
        total_cost = request.estimated_cost.total_cost
        max_per_task = self._thresholds.max_total_cost

        if max_per_task >= total_cost or max_per_task <= 0:
            return []

        num_subtasks = min(
            request.max_subtasks,
            max(2, int(total_cost / max_per_task) + 1),
        )

        if num_subtasks < 2:
            return []

        subtask_cost = total_cost / num_subtasks
        subtasks: list[dict[str, Any]] = []
        for i in range(num_subtasks):
            subtasks.append({
                "subtask_index": i + 1,
                "intent_id": f"{request.intent_id}_part_{i + 1}",
                "estimated_cost": round(subtask_cost, 6),
                "model_calls": round(request.required_model_calls / num_subtasks, 6),
                "wall_time_seconds": round(request.required_wall_time_seconds / num_subtasks, 6),
                "goal": f"{request.goal} (part {i + 1}/{num_subtasks})",
            })

        return subtasks

    # ------------------------------------------------------------------
    # Result construction and event recording
    # ------------------------------------------------------------------

    def _make_result(
        self,
        request: AdmissionRequest,
        decision: AdmissionDecision,
        reason: str,
        checked_limits: dict[str, bool],
        suggested_subtasks: Optional[list[dict[str, Any]]] = None,
        suggested_route_targets: Optional[list[str]] = None,
    ) -> AdmissionResult:
        return AdmissionResult(
            decision=decision,
            reason=reason,
            request_id=request.request_id,
            intent_id=request.intent_id,
            suggested_subtasks=suggested_subtasks or [],
            suggested_route_targets=suggested_route_targets or [],
            checked_limits=checked_limits,
            metadata={
                "actor_id": request.actor_id,
                "goal": request.goal,
                "priority": request.priority,
            },
        )

    def _record_event(
        self,
        request: AdmissionRequest,
        result: AdmissionResult,
    ) -> None:
        """Record the admission decision as a causal event."""
        if self._causal_ledger is None:
            return

        try:
            self._causal_ledger.append(
                event_type="admission.decided",
                actor_id=request.actor_id,
                intent_id=request.intent_id,
                object_ref=f"ai://intent/{request.intent_id}",
                authority_ref=request.metadata.get("authority_ref", ""),
                evidence={
                    "decision": result.decision.value,
                    "reason": result.reason,
                    "checked_limits": result.checked_limits,
                    "total_cost": request.estimated_cost.total_cost,
                    "risk": request.estimated_risk.overall_risk,
                },
                before_state={
                    "status": "evaluating",
                },
                after_state={
                    "status": result.decision.value,
                    "reason": result.reason,
                },
                passed=result.decision == AdmissionDecision.ADMIT,
                metadata={
                    "request_id": request.request_id,
                    **request.metadata,
                },
            )
        except Exception:
            pass  # Don't fail admission due to logging

    # ------------------------------------------------------------------
    # Convenience: resource budget registration
    # ------------------------------------------------------------------

    def set_intent_budget(
        self,
        intent_id: str,
        resource_type: str,
        limit: float,
        unit: str = "",
    ) -> None:
        """Set a budget for an intent in the resource allocator.

        Requires a configured resource_allocator. Raises ValueError if not configured.

        Args:
            intent_id: The intent ID.
            resource_type: One of 'money_credits', 'model_calls', 'wall_time', 'human_attention'.
            limit: The budget limit.
            unit: Optional unit string.
        """
        if self._resource_allocator is None:
            raise ValueError("ResourceAllocator not configured")

        if resource_type not in _ADMISSION_RESOURCE_TYPES:
            raise ValueError(
                f"Invalid resource type '{resource_type}'. "
                f"Must be one of: {sorted(_ADMISSION_RESOURCE_TYPES)}"
            )

        self._resource_allocator.set_budget(intent_id, resource_type, limit, unit=unit)

    def allocate_resource(
        self,
        intent_id: str,
        resource_type: str,
        amount: float,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Any:
        """Allocate resources for an admitted intent.

        Requires a configured resource_allocator. Records the allocation.

        Args:
            intent_id: The intent ID.
            resource_type: The resource type.
            amount: The amount to allocate.
            metadata: Optional metadata.

        Returns:
            The created ResourceAllocation.

        Raises:
            ValueError: If ResourceAllocator not configured.
            BudgetExhaustedError: If the allocation would exceed the budget.
        """
        if self._resource_allocator is None:
            raise ValueError("ResourceAllocator not configured")

        return self._resource_allocator.allocate(
            intent_id=intent_id,
            resource_type=resource_type,
            amount=amount,
            unit="",
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Getter for thresholds
    # ------------------------------------------------------------------

    @property
    def thresholds(self) -> AdmissionThresholds:
        """Return the current admission thresholds."""
        return self._thresholds


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def _risk_to_numeric(risk: str) -> float:
    """Convert a risk level string to a numeric score.

    Mapping:
        'low' -> 0.25
        'medium' -> 0.55
        'high' -> 0.85
        unknown -> 0.5
    """
    mapping = {
        "low": 0.25,
        "medium": 0.55,
        "high": 0.85,
    }
    return mapping.get(risk.lower(), 0.5)


def admission_result_to_dict(result: AdmissionResult) -> dict[str, Any]:
    """Serialize an AdmissionResult to a dict."""
    return {
        "decision": result.decision.value,
        "reason": result.reason,
        "request_id": result.request_id,
        "intent_id": result.intent_id,
        "suggested_subtasks": result.suggested_subtasks,
        "suggested_route_targets": result.suggested_route_targets,
        "checked_limits": result.checked_limits,
        "metadata": result.metadata,
    }


def admission_result_from_dict(data: dict[str, Any]) -> AdmissionResult:
    """Deserialize an AdmissionResult from a dict."""
    return AdmissionResult(
        decision=AdmissionDecision(data.get("decision", "deny")),
        reason=data.get("reason", ""),
        request_id=data.get("request_id", ""),
        intent_id=data.get("intent_id", ""),
        suggested_subtasks=data.get("suggested_subtasks", []),
        suggested_route_targets=data.get("suggested_route_targets", []),
        checked_limits=data.get("checked_limits", {}),
        metadata=data.get("metadata", {}),
    )


def admission_request_to_dict(request: AdmissionRequest) -> dict[str, Any]:
    """Serialize an AdmissionRequest to a dict."""
    return {
        "request_id": request.request_id,
        "intent_id": request.intent_id,
        "actor_id": request.actor_id,
        "goal": request.goal,
        "estimated_cost": {
            "compute_cost": request.estimated_cost.compute_cost,
            "model_cost": request.estimated_cost.model_cost,
            "instrument_cost": request.estimated_cost.instrument_cost,
            "total_cost": request.estimated_cost.total_cost,
            "currency": request.estimated_cost.currency,
        },
        "estimated_risk": {
            "reversibility": request.estimated_risk.reversibility,
            "external_side_effects": request.estimated_risk.external_side_effects,
            "money_at_risk": request.estimated_risk.money_at_risk,
            "sensitive_data": request.estimated_risk.sensitive_data,
            "overall_risk": request.estimated_risk.overall_risk,
        },
        "required_model_calls": request.required_model_calls,
        "required_wall_time_seconds": request.required_wall_time_seconds,
        "required_attention": request.required_attention,
        "required_capabilities": request.required_capabilities,
        "priority": request.priority,
        "splittable": request.splittable,
        "max_subtasks": request.max_subtasks,
        "routable": request.routable,
        "metadata": request.metadata,
    }


def admission_request_from_dict(data: dict[str, Any]) -> AdmissionRequest:
    """Deserialize an AdmissionRequest from a dict."""
    cost_data = data.get("estimated_cost", {})
    risk_data = data.get("estimated_risk", {})

    estimated_cost = CostEstimate(
        compute_cost=cost_data.get("compute_cost", 0.0),
        model_cost=cost_data.get("model_cost", 0.0),
        instrument_cost=cost_data.get("instrument_cost", 0.0),
        total_cost=cost_data.get("total_cost", 0.0),
        currency=cost_data.get("currency", "credits"),
    )

    estimated_risk = RiskEstimate(
        reversibility=risk_data.get("reversibility", 0.0),
        external_side_effects=risk_data.get("external_side_effects", 0.0),
        money_at_risk=risk_data.get("money_at_risk", 0.0),
        sensitive_data=risk_data.get("sensitive_data", 0.0),
        overall_risk=risk_data.get("overall_risk", "low"),
    )

    return AdmissionRequest(
        request_id=data.get("request_id", ""),
        intent_id=data.get("intent_id", ""),
        actor_id=data.get("actor_id", ""),
        goal=data.get("goal", ""),
        estimated_cost=estimated_cost,
        estimated_risk=estimated_risk,
        required_model_calls=data.get("required_model_calls", 0.0),
        required_wall_time_seconds=data.get("required_wall_time_seconds", 0.0),
        required_attention=data.get("required_attention", 0.0),
        required_capabilities=data.get("required_capabilities", []),
        priority=data.get("priority", 0),
        splittable=data.get("splittable", False),
        max_subtasks=data.get("max_subtasks", 4),
        routable=data.get("routable", False),
        metadata=data.get("metadata", {}),
    )
