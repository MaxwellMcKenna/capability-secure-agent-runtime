"""
Policy engine: centralized constraint evaluation across command, market, mesh,
memory, and commit actions.

Provides a unified interface for evaluating policies against actions and
contexts, integrating with existing modules like ConstraintField, VerifierMesh,
and CausalLedger.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from agent_environment_lab.ai_native.constraint_field import (
    ConstraintContext,
    ConstraintDecision,
    ConstraintField,
    ConstraintRule,
    VALID_RULE_TYPES,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.schemas import validate_object


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_ACTION_DOMAINS = frozenset({
    "command",
    "market",
    "mesh",
    "memory",
    "commit",
})

VALID_POLICY_EFFECTS = frozenset({
    "allow",
    "deny",
    "audit",
    "require_human_approval",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PolicyEngineError(Exception):
    """Base exception for policy engine errors."""
    pass


class UnknownActionDomainError(PolicyEngineError):
    """Raised when an unknown action domain is used."""

    def __init__(self, domain: str) -> None:
        self.domain = domain
        super().__init__(f"Unknown action domain: {domain!r}")


class UnknownPolicyEffectError(PolicyEngineError):
    """Raised when an unknown policy effect is used."""

    def __init__(self, effect: str) -> None:
        self.effect = effect
        super().__init__(f"Unknown policy effect: {effect!r}")


class PolicyEvaluationError(PolicyEngineError):
    """Raised when policy evaluation fails."""

    def __init__(self, message: str) -> None:
        super().__init__(message)


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyAction:
    """A policy-gated action to be evaluated."""
    action_id: str
    domain: str  # one of VALID_ACTION_DOMAINS
    action_type: str
    actor: str
    target: str
    payload: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyEvaluation:
    """Result of evaluating a single policy rule against an action."""
    rule_id: str
    rule_name: str
    effect: str  # one of VALID_POLICY_EFFECTS
    allowed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PolicyResult:
    """Overall result of evaluating all policies against an action."""
    action_id: str
    allowed: bool
    reason: str
    evaluations: list[PolicyEvaluation] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# PolicyRule (extended for policy engine)
# ---------------------------------------------------------------------------


@dataclass
class PolicyRuleRecord:
    """A persisted policy rule with domain, effect, and evaluator."""
    rule_id: str
    domain: str
    rule_name: str
    effect: str
    config: dict[str, Any]
    enabled: bool = True
    description: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        if self.domain not in VALID_ACTION_DOMAINS:
            raise UnknownActionDomainError(self.domain)
        if self.effect not in VALID_POLICY_EFFECTS:
            raise UnknownPolicyEffectError(self.effect)


# ---------------------------------------------------------------------------
# Built-in evaluators
# ---------------------------------------------------------------------------

def _eval_allow_all(
    rule: PolicyRuleRecord,
    action: PolicyAction,
    context: ConstraintContext | None = None,
) -> PolicyEvaluation:
    """Allow all actions in the domain."""
    return PolicyEvaluation(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        effect=rule.effect,
        allowed=True,
        reason="Allow-all rule matched",
        details={"domain": rule.domain},
    )


def _eval_deny_all(
    rule: PolicyRuleRecord,
    action: PolicyAction,
    context: ConstraintContext | None = None,
) -> PolicyEvaluation:
    """Deny all actions in the domain."""
    return PolicyEvaluation(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        effect=rule.effect,
        allowed=False,
        reason="Deny-all rule matched",
        details={"domain": rule.domain},
    )


def _eval_deny_action_type(
    rule: PolicyRuleRecord,
    action: PolicyAction,
    context: ConstraintContext | None = None,
) -> PolicyEvaluation:
    """Deny specific action types."""
    denied_types = set(rule.config.get("denied_action_types", []))
    if action.action_type in denied_types:
        return PolicyEvaluation(
            rule_id=rule.rule_id,
            rule_name=rule.rule_name,
            effect=rule.effect,
            allowed=False,
            reason=f"Action type '{action.action_type}' is denied",
            details={"denied_action_types": sorted(denied_types), "action_type": action.action_type},
        )
    return PolicyEvaluation(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        effect=rule.effect,
        allowed=True,
        reason=f"Action type '{action.action_type}' is not denied",
        details={"denied_action_types": sorted(denied_types), "action_type": action.action_type},
    )


def _eval_require_capability(
    rule: PolicyRuleRecord,
    action: PolicyAction,
    context: ConstraintContext | None = None,
) -> PolicyEvaluation:
    """Require specific capabilities in the context."""
    required = set(rule.config.get("required_capabilities", []))
    if context is None:
        return PolicyEvaluation(
            rule_id=rule.rule_id,
            rule_name=rule.rule_name,
            effect=rule.effect,
            allowed=False,
            reason="No context provided for capability check",
            details={"required_capabilities": sorted(required)},
        )
    present = context.capabilities
    missing = required - present
    if missing:
        return PolicyEvaluation(
            rule_id=rule.rule_id,
            rule_name=rule.rule_name,
            effect=rule.effect,
            allowed=False,
            reason=f"Missing capabilities: {sorted(missing)}",
            details={
                "required_capabilities": sorted(required),
                "present_capabilities": sorted(present),
                "missing_capabilities": sorted(missing),
            },
        )
    return PolicyEvaluation(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        effect=rule.effect,
        allowed=True,
        reason="All required capabilities present",
        details={
            "required_capabilities": sorted(required),
            "present_capabilities": sorted(present),
        },
    )


def _eval_max_cost(
    rule: PolicyRuleRecord,
    action: PolicyAction,
    context: ConstraintContext | None = None,
) -> PolicyEvaluation:
    """Deny if cost exceeds max_cost."""
    max_cost = rule.config.get("max_cost", 0.0)
    if context is None:
        return PolicyEvaluation(
            rule_id=rule.rule_id,
            rule_name=rule.rule_name,
            effect=rule.effect,
            allowed=False,
            reason="No context provided for cost check",
            details={"max_cost": max_cost},
        )
    allowed = context.cost <= max_cost
    return PolicyEvaluation(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        effect=rule.effect,
        allowed=allowed,
        reason=f"Cost {context.cost} {'<=' if allowed else '>'} max_cost {max_cost}",
        details={"cost": context.cost, "max_cost": max_cost},
    )


def _eval_require_verifier_passed(
    rule: PolicyRuleRecord,
    action: PolicyAction,
    context: ConstraintContext | None = None,
) -> PolicyEvaluation:
    """Require a specific verifier to have passed."""
    verifier_name = rule.config.get("verifier_name", "")
    if not verifier_name:
        return PolicyEvaluation(
            rule_id=rule.rule_id,
            rule_name=rule.rule_name,
            effect=rule.effect,
            allowed=False,
            reason="verifier_name not specified in rule config",
            details={},
        )
    if context is None:
        return PolicyEvaluation(
            rule_id=rule.rule_id,
            rule_name=rule.rule_name,
            effect=rule.effect,
            allowed=False,
            reason="No context provided for verifier check",
            details={"verifier_name": verifier_name},
        )
    passed = context.verifier_results.get(verifier_name, False)
    return PolicyEvaluation(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        effect=rule.effect,
        allowed=passed,
        reason=f"Verifier '{verifier_name}' {'passed' if passed else 'failed or not found'}",
        details={"verifier_name": verifier_name, "passed": passed},
    )


def _eval_deny_risk_above(
    rule: PolicyRuleRecord,
    action: PolicyAction,
    context: ConstraintContext | None = None,
) -> PolicyEvaluation:
    """Deny if risk score exceeds max_risk."""
    max_risk = rule.config.get("max_risk", 1.0)
    if context is None:
        return PolicyEvaluation(
            rule_id=rule.rule_id,
            rule_name=rule.rule_name,
            effect=rule.effect,
            allowed=False,
            reason="No context provided for risk check",
            details={"max_risk": max_risk},
        )
    allowed = context.risk_score <= max_risk
    return PolicyEvaluation(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        effect=rule.effect,
        allowed=allowed,
        reason=f"Risk score {context.risk_score} {'<=' if allowed else '>'} max_risk {max_risk}",
        details={"risk_score": context.risk_score, "max_risk": max_risk},
    )


def _eval_require_human_approval(
    rule: PolicyRuleRecord,
    action: PolicyAction,
    context: ConstraintContext | None = None,
) -> PolicyEvaluation:
    """Require human approval."""
    if context is None:
        return PolicyEvaluation(
            rule_id=rule.rule_id,
            rule_name=rule.rule_name,
            effect=rule.effect,
            allowed=False,
            reason="No context provided for human approval check",
            details={},
        )
    allowed = context.human_approval
    return PolicyEvaluation(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        effect=rule.effect,
        allowed=allowed,
        reason="Human approval granted" if allowed else "Human approval required but not granted",
        details={"human_approval": context.human_approval},
    )


def _eval_metadata_equals(
    rule: PolicyRuleRecord,
    action: PolicyAction,
    context: ConstraintContext | None = None,
) -> PolicyEvaluation:
    """Check if metadata field equals expected value."""
    key = rule.config.get("key", "")
    expected = rule.config.get("value")
    actual = action.payload.get(key) if key in action.payload else (context.metadata.get(key) if context else None)
    allowed = actual == expected
    return PolicyEvaluation(
        rule_id=rule.rule_id,
        rule_name=rule.rule_name,
        effect=rule.effect,
        allowed=allowed,
        reason=f"Field '{key}' = {actual!r} {'==' if allowed else '!='} expected {expected!r}",
        details={"key": key, "expected": expected, "actual": actual},
    )


# ---------------------------------------------------------------------------
# Evaluator registry
# ---------------------------------------------------------------------------

_EVALUATORS: dict[str, Callable[[PolicyRuleRecord, PolicyAction, ConstraintContext | None], PolicyEvaluation]] = {
    "allow_all": _eval_allow_all,
    "deny_all": _eval_deny_all,
    "deny_action_type": _eval_deny_action_type,
    "require_capability": _eval_require_capability,
    "max_cost": _eval_max_cost,
    "require_verifier_passed": _eval_require_verifier_passed,
    "deny_risk_above": _eval_deny_risk_above,
    "require_human_approval": _eval_require_human_approval,
    "metadata_equals": _eval_metadata_equals,
}


# ---------------------------------------------------------------------------
# PolicyEngine
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class PolicyEngine:
    """
    Centralized policy engine for evaluating actions across domains.

    Integrates with ConstraintField, VerifierMesh, and CausalLedger for
    comprehensive policy evaluation and audit logging.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        constraint_field: ConstraintField | None = None,
        causal_ledger: CausalLedger | None = None,
    ) -> None:
        self._db_path = str(db_path)
        self._constraint_field = constraint_field
        self._causal_ledger = causal_ledger
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS policy_rules (
                rule_id TEXT PRIMARY KEY,
                domain TEXT NOT NULL,
                rule_name TEXT NOT NULL,
                effect TEXT NOT NULL,
                config TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_policy_rules_domain
            ON policy_rules(domain)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_policy_rules_enabled
            ON policy_rules(enabled)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS policy_evaluations (
                eval_id TEXT PRIMARY KEY,
                action_id TEXT NOT NULL,
                rule_id TEXT NOT NULL,
                domain TEXT NOT NULL,
                action_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                target TEXT NOT NULL,
                effect TEXT NOT NULL,
                allowed INTEGER NOT NULL,
                reason TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_policy_evaluations_action_id
            ON policy_evaluations(action_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_policy_evaluations_domain
            ON policy_evaluations(domain)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Rule management
    # ------------------------------------------------------------------

    def add_rule(
        self,
        domain: str,
        rule_name: str,
        effect: str,
        config: dict[str, Any],
        *,
        enabled: bool = True,
        description: str = "",
        rule_id: str | None = None,
    ) -> PolicyRuleRecord:
        """Add a new policy rule."""
        if domain not in VALID_ACTION_DOMAINS:
            raise UnknownActionDomainError(domain)
        if effect not in VALID_POLICY_EFFECTS:
            raise UnknownPolicyEffectError(effect)
        if rule_name not in _EVALUATORS:
            raise PolicyEvaluationError(f"Unknown evaluator: {rule_name!r}")

        rid = rule_id or _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO policy_rules
               (rule_id, domain, rule_name, effect, config, enabled, description, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (rid, domain, rule_name, effect, json.dumps(config, sort_keys=True),
             int(enabled), description, now),
        )
        self._conn.commit()
        return PolicyRuleRecord(
            rule_id=rid,
            domain=domain,
            rule_name=rule_name,
            effect=effect,
            config=config,
            enabled=enabled,
            description=description,
            created_at=now,
        )

    def remove_rule(self, rule_id: str) -> bool:
        """Remove a rule by ID. Returns True if removed."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM policy_rules WHERE rule_id = ?", (rule_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def list_rules(self, domain: str | None = None) -> list[PolicyRuleRecord]:
        """List all rules, optionally filtered by domain."""
        cur = self._conn.cursor()
        if domain is not None:
            cur.execute(
                "SELECT * FROM policy_rules WHERE domain = ? ORDER BY created_at",
                (domain,),
            )
        else:
            cur.execute("SELECT * FROM policy_rules ORDER BY created_at")
        return [self._row_to_rule(row) for row in cur.fetchall()]

    def get_rule(self, rule_id: str) -> PolicyRuleRecord | None:
        """Retrieve a single rule by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM policy_rules WHERE rule_id = ?", (rule_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_rule(row)

    def _row_to_rule(self, row: sqlite3.Row) -> PolicyRuleRecord:
        return PolicyRuleRecord(
            rule_id=row["rule_id"],
            domain=row["domain"],
            rule_name=row["rule_name"],
            effect=row["effect"],
            config=json.loads(row["config"]),
            enabled=bool(row["enabled"]),
            description=row["description"],
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(
        self,
        action: PolicyAction,
        context: ConstraintContext | None = None,
    ) -> PolicyResult:
        """
        Evaluate an action against all enabled rules for its domain.

        Returns a PolicyResult with the overall decision and per-rule evaluations.
        """
        if action.domain not in VALID_ACTION_DOMAINS:
            raise UnknownActionDomainError(action.domain)

        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM policy_rules WHERE domain = ? AND enabled = 1 ORDER BY created_at",
            (action.domain,),
        )
        rules = [self._row_to_rule(row) for row in cur.fetchall()]

        evaluations: list[PolicyEvaluation] = []
        overall_allowed = True
        denial_reasons: list[str] = []

        for rule in rules:
            evaluator = _EVALUATORS.get(rule.rule_name)
            if evaluator is None:
                evaluation = PolicyEvaluation(
                    rule_id=rule.rule_id,
                    rule_name=rule.rule_name,
                    effect=rule.effect,
                    allowed=False,
                    reason=f"No evaluator for rule_name '{rule.rule_name}'",
                )
            else:
                try:
                    evaluation = evaluator(rule, action, context)
                except Exception as exc:
                    evaluation = PolicyEvaluation(
                        rule_id=rule.rule_id,
                        rule_name=rule.rule_name,
                        effect=rule.effect,
                        allowed=False,
                        reason=f"Evaluation error: {exc}",
                        details={"error": str(exc)},
                    )

            evaluations.append(evaluation)

            # Determine overall decision based on effect
            if rule.effect == "deny" and not evaluation.allowed:
                overall_allowed = False
                denial_reasons.append(evaluation.reason)
            elif rule.effect == "require_human_approval" and not evaluation.allowed:
                overall_allowed = False
                denial_reasons.append(evaluation.reason)
            elif rule.effect == "audit":
                # Audit rules don't affect the decision
                pass

        # If no rules matched, default to allow
        if not rules:
            overall_allowed = True

        reason = "; ".join(denial_reasons) if denial_reasons else "All policies passed"

        result = PolicyResult(
            action_id=action.action_id,
            allowed=overall_allowed,
            reason=reason,
            evaluations=evaluations,
            metadata={
                "domain": action.domain,
                "action_type": action.action_type,
                "actor": action.actor,
                "target": action.target,
                "rules_evaluated": len(evaluations),
            },
        )

        # Persist evaluation
        self._store_evaluation(result, action)

        # Log to causal ledger if configured
        if self._causal_ledger is not None:
            try:
                object_ref = make_object_ref("constraint", action.action_id)
                self._causal_ledger.append(
                    event_type="policy.evaluate",
                    actor_id=action.actor,
                    intent_id=action.metadata.get("intent_id", ""),
                    object_ref=object_ref,
                    authority_ref=action.metadata.get("authority_ref", ""),
                    evidence={
                        "domain": action.domain,
                        "action_type": action.action_type,
                        "target": action.target,
                        "allowed": overall_allowed,
                        "reason": reason,
                    },
                    after_state={"allowed": overall_allowed, "reason": reason},
                    verifier="policy_engine",
                    passed=overall_allowed,
                    metadata=action.metadata,
                )
            except Exception:
                # Don't fail the evaluation if logging fails
                pass

        return result

    def _store_evaluation(self, result: PolicyResult, action: PolicyAction) -> None:
        """Persist evaluation results to the database."""
        now = _now_iso()
        cur = self._conn.cursor()
        for eval_item in result.evaluations:
            cur.execute(
                """INSERT INTO policy_evaluations
                   (eval_id, action_id, rule_id, domain, action_type, actor, target,
                    effect, allowed, reason, details, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    _generate_id(),
                    result.action_id,
                    eval_item.rule_id,
                    action.domain,
                    action.action_type,
                    action.actor,
                    action.target,
                    eval_item.effect,
                    1 if eval_item.allowed else 0,
                    eval_item.reason,
                    json.dumps(eval_item.details, default=str),
                    now,
                ),
            )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Convenience methods for specific domains
    # ------------------------------------------------------------------

    def evaluate_command(
        self,
        actor: str,
        command: str,
        argv: list[str],
        context: ConstraintContext | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PolicyResult:
        """Evaluate a command action."""
        action = PolicyAction(
            action_id=_generate_id(),
            domain="command",
            action_type="execute",
            actor=actor,
            target=command,
            payload={"argv": argv},
            metadata=metadata or {},
        )
        return self.evaluate(action, context)

    def evaluate_market(
        self,
        actor: str,
        action_type: str,
        listing_id: str,
        payload: dict[str, Any] | None = None,
        context: ConstraintContext | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PolicyResult:
        """Evaluate a market action."""
        action = PolicyAction(
            action_id=_generate_id(),
            domain="market",
            action_type=action_type,
            actor=actor,
            target=listing_id,
            payload=payload or {},
            metadata=metadata or {},
        )
        return self.evaluate(action, context)

    def evaluate_mesh(
        self,
        actor: str,
        action_type: str,
        target_agent: str,
        payload: dict[str, Any] | None = None,
        context: ConstraintContext | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PolicyResult:
        """Evaluate a mesh routing action."""
        action = PolicyAction(
            action_id=_generate_id(),
            domain="mesh",
            action_type=action_type,
            actor=actor,
            target=target_agent,
            payload=payload or {},
            metadata=metadata or {},
        )
        return self.evaluate(action, context)

    def evaluate_memory(
        self,
        actor: str,
        action_type: str,
        memory_id: str,
        payload: dict[str, Any] | None = None,
        context: ConstraintContext | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PolicyResult:
        """Evaluate a memory action."""
        action = PolicyAction(
            action_id=_generate_id(),
            domain="memory",
            action_type=action_type,
            actor=actor,
            target=memory_id,
            payload=payload or {},
            metadata=metadata or {},
        )
        return self.evaluate(action, context)

    def evaluate_commit(
        self,
        actor: str,
        action_type: str,
        proposal_id: str,
        payload: dict[str, Any] | None = None,
        context: ConstraintContext | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> PolicyResult:
        """Evaluate a commit action."""
        action = PolicyAction(
            action_id=_generate_id(),
            domain="commit",
            action_type=action_type,
            actor=actor,
            target=proposal_id,
            payload=payload or {},
            metadata=metadata or {},
        )
        return self.evaluate(action, context)

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def get_evaluation_history(
        self,
        action_id: str | None = None,
        domain: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Retrieve evaluation history."""
        cur = self._conn.cursor()
        query = "SELECT * FROM policy_evaluations"
        conditions: list[str] = []
        params: list[Any] = []
        if action_id is not None:
            conditions.append("action_id = ?")
            params.append(action_id)
        if domain is not None:
            conditions.append("domain = ?")
            params.append(domain)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [dict(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
