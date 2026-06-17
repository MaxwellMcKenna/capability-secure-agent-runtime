"""
Policy lattice engine: deterministic evaluation of allow, deny, require-proof,
require-approval, rate-limit, quarantine, and emergency-stop policies.
"""

from __future__ import annotations

import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


VALID_RULE_TYPES = frozenset({
    "allow",
    "deny",
    "require-proof",
    "require-approval",
    "rate-limit",
    "quarantine",
    "emergency-stop",
})


@dataclass
class PolicyLatticeRule:
    """A single rule in the policy lattice."""
    rule_id: str
    type: str
    priority: int
    config: dict
    enabled: bool = True
    created_at: str = ""

    def __post_init__(self):
        if not self.rule_id:
            self.rule_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        # Unknown types are allowed at construction time and are
        # evaluated fail-closed during decision-time.


@dataclass
class PolicyLatticeEvaluation:
    """Result of evaluating a single rule."""
    rule_id: str
    rule_type: str
    priority: int
    applies: bool
    allowed: bool  # True only if this rule grants permission (or requirement satisfied)
    reason: str
    details: dict = field(default_factory=dict)


@dataclass
class PolicyLatticeDecision:
    """Overall decision after evaluating all matching rules."""
    request_id: str
    overall_allowed: bool
    reason: str
    evaluations: List[PolicyLatticeEvaluation] = field(default_factory=list)
    created_at: str = ""

    def __post_init__(self):
        if not self.created_at:
            self.created_at = _now_iso()


class RateLimitStore:
    """In-memory rate limit counter store."""

    def __init__(self) -> None:
        self._counters: Dict[str, deque] = {}

    def check_and_increment(self, key: str, max_requests: int, window_seconds: float) -> bool:
        now = time.time()
        window_start = now - window_seconds
        if key not in self._counters:
            self._counters[key] = deque()
        dq = self._counters[key]
        # Remove expired entries
        while dq and dq[0] < window_start:
            dq.popleft()
        if len(dq) >= max_requests:
            return False
        dq.append(now)
        return True


class PolicyLatticeEngine:
    """Deterministic policy lattice evaluation engine.

    Combines allow, deny, require-proof, require-approval, rate-limit,
    quarantine, and emergency-stop policies.  The decision is denied if
    any applicable rule denies, allowed only if some applicable rule
    allows and no rule denies, and denied by default if no rule matches.
    """

    def __init__(self) -> None:
        self._rules: Dict[str, PolicyLatticeRule] = {}

    # ------------------------------------------------------------------
    # Rule management
    # ------------------------------------------------------------------

    def add_rule(
        self,
        rule_type: str,
        priority: int,
        config: Optional[Dict[str, Any]] = None,
        enabled: bool = True,
        rule_id: Optional[str] = None,
    ) -> PolicyLatticeRule:
        """Add a new policy rule."""
        if rule_type not in VALID_RULE_TYPES:
            raise ValueError(f"Invalid rule type: {rule_type}")
        if config is None:
            config = {}
        rule = PolicyLatticeRule(
            rule_id=rule_id or _generate_id(),
            type=rule_type,
            priority=priority,
            config=config,
            enabled=enabled,
        )
        self._rules[rule.rule_id] = rule
        return rule

    def remove_rule(self, rule_id: str) -> bool:
        """Remove a rule by id. Returns True if found and removed."""
        return self._rules.pop(rule_id, None) is not None

    def list_rules(self) -> List[PolicyLatticeRule]:
        """Return all rules sorted by priority (ascending)."""
        return sorted(self._rules.values(), key=lambda r: r.priority)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        request_id: str,
        actor: str,
        action: str,
        target: str = "",
        context: Optional[Dict[str, Any]] = None,
        rate_limit_store: Optional[RateLimitStore] = None,
    ) -> PolicyLatticeDecision:
        """Evaluate the request against all enabled rules.

        The context dict may contain:
        - ``proofs``: list of satisfied proof IDs
        - ``approval_granted``: bool

        Returns a ``PolicyLatticeDecision`` with overall_allowed and per-rule
        evaluations.
        """
        if context is None:
            context = {}

        # 1. Emergency-stop takes precedence over everything
        for rule in self._rules.values():
            if rule.type == "emergency-stop" and rule.enabled:
                evaluation = PolicyLatticeEvaluation(
                    rule_id=rule.rule_id,
                    rule_type=rule.type,
                    priority=rule.priority,
                    applies=True,
                    allowed=False,
                    reason="Emergency stop active",
                )
                return PolicyLatticeDecision(
                    request_id=request_id,
                    overall_allowed=False,
                    reason="Emergency stop active",
                    evaluations=[evaluation],
                )

        # 2. Evaluate all non-emergency rules in priority order
        evaluations: List[PolicyLatticeEvaluation] = []
        any_denied = False
        any_allowed = False

        sorted_rules = sorted(
            [r for r in self._rules.values()
             if r.type != "emergency-stop" and r.enabled],
            key=lambda r: r.priority,
        )

        for rule in sorted_rules:
            eval_result = self._evaluate_rule(rule, actor, action, target, context, rate_limit_store)
            evaluations.append(eval_result)
            if eval_result.applies:
                if not eval_result.allowed:
                    any_denied = True
                else:
                    any_allowed = True

        # 3. Derive overall decision (fail-closed default)
        if any_denied:
            overall_allowed = False
            reason = "At least one deny-type policy rejected the request"
        elif any_allowed:
            overall_allowed = True
            reason = "An allow policy granted the request and no deny policy rejected it"
        else:
            overall_allowed = False
            reason = "No policy authorised the request (default deny)"

        return PolicyLatticeDecision(
            request_id=request_id,
            overall_allowed=overall_allowed,
            reason=reason,
            evaluations=evaluations,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _evaluate_rule(
        self,
        rule: PolicyLatticeRule,
        actor: str,
        action: str,
        target: str,
        context: Dict[str, Any],
        rate_limit_store: Optional[RateLimitStore],
    ) -> PolicyLatticeEvaluation:
        """Evaluate a single rule against the request context."""
        # Check generic scope conditions (action / actor filters)
        if not self._matches_scope(rule, actor, action):
            return PolicyLatticeEvaluation(
                rule_id=rule.rule_id,
                rule_type=rule.type,
                priority=rule.priority,
                applies=False,
                allowed=True,  # irrelevant when not applied
                reason="Scope conditions not met",
            )

        # Type-specific evaluation
        if rule.type == "allow":
            return PolicyLatticeEvaluation(
                rule_id=rule.rule_id,
                rule_type=rule.type,
                priority=rule.priority,
                applies=True,
                allowed=True,
                reason="Allow rule matched",
            )

        if rule.type == "deny":
            return PolicyLatticeEvaluation(
                rule_id=rule.rule_id,
                rule_type=rule.type,
                priority=rule.priority,
                applies=True,
                allowed=False,
                reason="Deny rule matched",
            )

        if rule.type == "require-proof":
            required = set(rule.config.get("required_proofs", []))
            provided = set(context.get("proofs", []))
            missing = required - provided
            allowed = len(missing) == 0
            reason = "All required proofs present" if allowed else f"Missing proofs: {sorted(missing)}"
            return PolicyLatticeEvaluation(
                rule_id=rule.rule_id,
                rule_type=rule.type,
                priority=rule.priority,
                applies=True,
                allowed=allowed,
                reason=reason,
            )

        if rule.type == "require-approval":
            approved = bool(context.get("approval_granted", False))
            allowed = approved
            reason = "Approval granted" if allowed else "Approval not granted"
            return PolicyLatticeEvaluation(
                rule_id=rule.rule_id,
                rule_type=rule.type,
                priority=rule.priority,
                applies=True,
                allowed=allowed,
                reason=reason,
            )

        if rule.type == "rate-limit":
            max_requests = int(rule.config.get("max_requests", 1))
            window_seconds = float(rule.config.get("window_seconds", 60.0))
            key_prefix = rule.config.get("key_prefix", "default")
            limit_key = f"{key_prefix}:{actor}:{action}"
            if rate_limit_store is None:
                # Fail closed when no store is available
                return PolicyLatticeEvaluation(
                    rule_id=rule.rule_id,
                    rule_type=rule.type,
                    priority=rule.priority,
                    applies=True,
                    allowed=False,
                    reason="Rate-limit store not available",
                )
            within_limit = rate_limit_store.check_and_increment(limit_key, max_requests, window_seconds)
            reason = "Within rate limit" if within_limit else "Rate limit exceeded"
            return PolicyLatticeEvaluation(
                rule_id=rule.rule_id,
                rule_type=rule.type,
                priority=rule.priority,
                applies=True,
                allowed=within_limit,
                reason=reason,
            )

        if rule.type == "quarantine":
            quarantined_actors = set(rule.config.get("quarantined_actors", []))
            quarantined_actions = set(rule.config.get("quarantined_actions", []))
            quarantined = actor in quarantined_actors or action in quarantined_actions
            allowed = not quarantined
            reason = "Quarantine matched" if quarantined else "No quarantine match"
            return PolicyLatticeEvaluation(
                rule_id=rule.rule_id,
                rule_type=rule.type,
                priority=rule.priority,
                applies=True,
                allowed=allowed,
                reason=reason,
            )

        # Unknown type – fail closed
        return PolicyLatticeEvaluation(
            rule_id=rule.rule_id,
            rule_type=rule.type,
            priority=rule.priority,
            applies=True,
            allowed=False,
            reason=f"Unknown rule type: {rule.type}",
        )

    def _matches_scope(self, rule: PolicyLatticeRule, actor: str, action: str) -> bool:
        """Check whether the rule’s optional action/actor filters match."""
        config = rule.config

        # Action filters
        if rule.type == "allow":
            allowed_actions = config.get("allowed_actions")
            if allowed_actions is not None and action not in allowed_actions:
                return False
        elif rule.type == "deny":
            denied_actions = config.get("denied_actions")
            if denied_actions is not None and action not in denied_actions:
                return False
        # Quarantine filters are handled inside the type-specific evaluator,
        # not as scope does-not-apply short-circuits.

        # Actor filters
        if rule.type == "allow":
            allowed_actors = config.get("allowed_actors")
            if allowed_actors is not None and actor not in allowed_actors:
                return False
        elif rule.type == "deny":
            denied_actors = config.get("denied_actors")
            if denied_actors is not None and actor not in denied_actors:
                return False

        return True


__all__ = [
    "PolicyLatticeRule",
    "PolicyLatticeEvaluation",
    "PolicyLatticeDecision",
    "RateLimitStore",
    "PolicyLatticeEngine",
]
