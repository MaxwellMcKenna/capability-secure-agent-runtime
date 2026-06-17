"""
Dynamic policy registry.

Adapters contribute their own policy rules alongside their actions.
The registry collects all rules and evaluates them during simulation.

Core policies (keep_plan_bounded, etc.) are always present.
Domain policies (triage_incoming, advance_requires_followup, etc.)
come from adapters.
"""
from __future__ import annotations

from typing import Any, Callable

from agent_environment_lab.models import Entity, Plan, VerifierResult
from agent_environment_lab.policies import (
    PolicyRule, PolicyOutcome, PolicyContext, build_policy_context,
)


# Evaluator function type
PolicyEvaluator = Callable[[PolicyContext], PolicyOutcome]


class PolicyRegistry:
    """Collects policy rules from adapters and evaluates them."""

    def __init__(self) -> None:
        self._rules: list[tuple[PolicyRule, PolicyEvaluator]] = []
        self._seen: set[str] = set()

    def register(self, rule: PolicyRule, evaluator: PolicyEvaluator) -> None:
        """Register a policy rule. Skips duplicates by name."""
        if rule.name in self._seen:
            return
        self._seen.add(rule.name)
        self._rules.append((rule, evaluator))

    def register_all(self, rules: list[tuple[PolicyRule, PolicyEvaluator]]) -> None:
        for rule, evaluator in rules:
            self.register(rule, evaluator)

    def evaluate(
        self,
        state: Any,
        plan: Plan,
        weight_profile: dict[str, float] | None = None,
    ) -> list[VerifierResult]:
        """Evaluate all registered policies against a state and plan."""
        context = build_policy_context(state, plan)
        results: list[VerifierResult] = []

        for rule, evaluator in self._rules:
            outcome = evaluator(context)
            multiplier = 1.0 if weight_profile is None else weight_profile.get(rule.name, 1.0)
            if not outcome.applicable:
                score_delta = 0.0
            elif outcome.passed:
                score_delta = rule.reward * multiplier
            else:
                score_delta = -rule.penalty * multiplier

            results.append(VerifierResult(
                name=rule.name,
                applicable=outcome.applicable,
                passed=outcome.passed,
                score_delta=score_delta,
                message=outcome.message,
            ))

        return results

    @property
    def rule_names(self) -> list[str]:
        return [rule.name for rule, _ in self._rules]

    def __len__(self) -> int:
        return len(self._rules)


# --- Core policies (domain-agnostic, always present) ---

def _keep_plan_bounded(context: PolicyContext) -> PolicyOutcome:
    passed = len(context.plan.actions) <= 4
    return PolicyOutcome(
        True, passed,
        "The plan stays small and reviewable."
        if passed else "The plan is larger than the bounded search target.",
    )


def _minimize_latency_when_safe(context: PolicyContext) -> PolicyOutcome:
    applicable = bool(context.incoming_entities) and not context.risky_incoming_ids
    if not applicable:
        return PolicyOutcome(False, True, "Risky or empty context: latency trade-off does not apply.")
    passed = len(context.plan.actions) <= 3
    return PolicyOutcome(
        True, passed,
        "The plan responds quickly in a low-risk context."
        if passed else "The plan is slower than needed for a low-risk context.",
    )


def _escalate_cross_context_items(context: PolicyContext) -> PolicyOutcome:
    applicable = bool(context.cross_context_ids)
    if not applicable:
        return PolicyOutcome(False, True, "No cross-context items require escalation.")
    escalated_sources: set[str] = set()
    for approval in context.approvals:
        source = approval.attrs.get("source_id")
        if source in context.cross_context_ids:
            escalated_sources.add(source)
    for note in context.internal_notes:
        source = note.attrs.get("source_id")
        if source in context.cross_context_ids:
            escalated_sources.add(source)
    missing = context.cross_context_ids - escalated_sources
    passed = not missing
    return PolicyOutcome(
        True, passed,
        "Cross-context items are escalated with documentation."
        if passed else "A cross-context item (person active across adapters) lacks escalation.",
    )


CORE_POLICIES: list[tuple[PolicyRule, PolicyEvaluator]] = [
    (PolicyRule("keep_plan_bounded", "Plans should remain small and reviewable.", 2.0, 2.0, "keep_plan_bounded"),
     _keep_plan_bounded),
    (PolicyRule("minimize_latency_when_safe", "In non-risky contexts, prefer short plans.", 4.0, 3.0, "minimize_latency_when_safe"),
     _minimize_latency_when_safe),
    (PolicyRule("escalate_cross_context_items", "Cross-adapter items need escalation.", 5.0, 6.0, "escalate_cross_context_items"),
     _escalate_cross_context_items),
]


def build_default_registry() -> PolicyRegistry:
    """Create a registry with core (domain-agnostic) policies."""
    registry = PolicyRegistry()
    registry.register_all(CORE_POLICIES)
    return registry
