"""
AI-native constraint field for intent/capsule/contract commits.

Provides a SQLite-backed constraint evaluation system that can be attached
to any commit-like operation to enforce policies before allowing the commit.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

VALID_RULE_TYPES = frozenset({
    "max_cost",
    "require_capability",
    "require_verifier_passed",
    "deny_risk_above",
    "human_approval_required",
    "metadata_equals",
})


@dataclass
class ConstraintRule:
    """A single constraint rule with a type, config, and optional metadata."""
    rule_id: str
    rule_type: str
    config: dict[str, Any]
    enabled: bool = True
    description: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        if self.rule_type not in VALID_RULE_TYPES:
            raise ValueError(
                f"Invalid rule_type '{self.rule_type}'. "
                f"Must be one of {sorted(VALID_RULE_TYPES)}"
            )


@dataclass
class ConstraintDecision:
    """Result of evaluating a single rule against a context."""
    rule_id: str
    rule_type: str
    allowed: bool
    reason: str
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ConstraintContext:
    """Contextual data for constraint evaluation."""
    intent_id: str | None = None
    capsule_id: str | None = None
    contract_id: str | None = None
    action: str = ""
    actor: str = ""
    cost: float = 0.0
    risk_score: float = 0.0
    capabilities: set[str] = field(default_factory=set)
    verifier_results: dict[str, bool] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    human_approval: bool = False


# ---------------------------------------------------------------------------
# Rule evaluation helpers
# ---------------------------------------------------------------------------

def _eval_max_cost(rule: ConstraintRule, ctx: ConstraintContext) -> ConstraintDecision:
    max_cost = rule.config.get("max_cost", 0.0)
    allowed = ctx.cost <= max_cost
    return ConstraintDecision(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=allowed,
        reason=f"cost {ctx.cost} {'<=' if allowed else '>'} max_cost {max_cost}",
        details={"cost": ctx.cost, "max_cost": max_cost},
    )


def _eval_require_capability(rule: ConstraintRule, ctx: ConstraintContext) -> ConstraintDecision:
    required = set(rule.config.get("capabilities", []))
    missing = required - ctx.capabilities
    allowed = len(missing) == 0
    return ConstraintDecision(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=allowed,
        reason=f"missing capabilities: {sorted(missing)}" if missing else "all required capabilities present",
        details={"required": sorted(required), "present": sorted(ctx.capabilities), "missing": sorted(missing)},
    )


def _eval_require_verifier_passed(rule: ConstraintRule, ctx: ConstraintContext) -> ConstraintDecision:
    verifier_name = rule.config.get("verifier_name", "")
    if not verifier_name:
        return ConstraintDecision(
            rule_id=rule.rule_id,
            rule_type=rule.rule_type,
            allowed=False,
            reason="verifier_name not specified in rule config",
            details={},
        )
    passed = ctx.verifier_results.get(verifier_name, False)
    return ConstraintDecision(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=passed,
        reason=f"verifier '{verifier_name}' {'passed' if passed else 'failed or not found'}",
        details={"verifier_name": verifier_name, "passed": passed},
    )


def _eval_deny_risk_above(rule: ConstraintRule, ctx: ConstraintContext) -> ConstraintDecision:
    max_risk = rule.config.get("max_risk", 1.0)
    allowed = ctx.risk_score <= max_risk
    return ConstraintDecision(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=allowed,
        reason=f"risk_score {ctx.risk_score} {'<=' if allowed else '>'} max_risk {max_risk}",
        details={"risk_score": ctx.risk_score, "max_risk": max_risk},
    )


def _eval_human_approval_required(rule: ConstraintRule, ctx: ConstraintContext) -> ConstraintDecision:
    allowed = ctx.human_approval
    return ConstraintDecision(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=allowed,
        reason="human approval granted" if allowed else "human approval required but not granted",
        details={"human_approval": ctx.human_approval},
    )


def _eval_metadata_equals(rule: ConstraintRule, ctx: ConstraintContext) -> ConstraintDecision:
    key = rule.config.get("key", "")
    expected = rule.config.get("value")
    actual = ctx.metadata.get(key)
    allowed = actual == expected
    return ConstraintDecision(
        rule_id=rule.rule_id,
        rule_type=rule.rule_type,
        allowed=allowed,
        reason=f"metadata['{key}'] = {actual!r} {'==' if allowed else '!='} expected {expected!r}",
        details={"key": key, "expected": expected, "actual": actual},
    )


_EVALUATORS: dict[str, Callable[[ConstraintRule, ConstraintContext], ConstraintDecision]] = {
    "max_cost": _eval_max_cost,
    "require_capability": _eval_require_capability,
    "require_verifier_passed": _eval_require_verifier_passed,
    "deny_risk_above": _eval_deny_risk_above,
    "human_approval_required": _eval_human_approval_required,
    "metadata_equals": _eval_metadata_equals,
}


# ---------------------------------------------------------------------------
# ConstraintField
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class ConstraintField:
    """
    SQLite-backed constraint field for intent/capsule/contract commits.

    Manages a set of ConstraintRules and provides evaluation methods.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS constraint_rules (
                rule_id TEXT PRIMARY KEY,
                rule_type TEXT NOT NULL,
                config TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                description TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_constraint_rules_type
            ON constraint_rules(rule_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_constraint_rules_enabled
            ON constraint_rules(enabled)
        """)
        self._conn.commit()

    def _row_to_rule(self, row: sqlite3.Row) -> ConstraintRule:
        return ConstraintRule(
            rule_id=row["rule_id"],
            rule_type=row["rule_type"],
            config=json.loads(row["config"]),
            enabled=bool(row["enabled"]),
            description=row["description"],
            created_at=row["created_at"],
        )

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def add_rule(
        self,
        rule_type: str,
        config: dict[str, Any],
        *,
        enabled: bool = True,
        description: str = "",
        rule_id: str | None = None,
    ) -> ConstraintRule:
        """Add a new constraint rule. Returns the created rule."""
        if rule_type not in VALID_RULE_TYPES:
            raise ValueError(
                f"Invalid rule_type '{rule_type}'. "
                f"Must be one of {sorted(VALID_RULE_TYPES)}"
            )
        rid = rule_id or _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO constraint_rules
               (rule_id, rule_type, config, enabled, description, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (rid, rule_type, json.dumps(config, sort_keys=True),
             int(enabled), description, now),
        )
        self._conn.commit()
        return ConstraintRule(
            rule_id=rid,
            rule_type=rule_type,
            config=config,
            enabled=enabled,
            description=description,
            created_at=now,
        )

    def remove_rule(self, rule_id: str) -> bool:
        """Remove a rule by ID. Returns True if removed, False if not found."""
        cur = self._conn.cursor()
        cur.execute("DELETE FROM constraint_rules WHERE rule_id = ?", (rule_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def list_rules(self) -> list[ConstraintRule]:
        """Return all rules."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM constraint_rules ORDER BY created_at")
        return [self._row_to_rule(row) for row in cur.fetchall()]

    def get_rule(self, rule_id: str) -> ConstraintRule | None:
        """Retrieve a single rule by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM constraint_rules WHERE rule_id = ?", (rule_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_rule(row)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, context: ConstraintContext) -> list[ConstraintDecision]:
        """
        Evaluate all enabled rules against the given context.

        Returns a list of ConstraintDecision objects, one per enabled rule.
        """
        decisions: list[ConstraintDecision] = []
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM constraint_rules WHERE enabled = 1")
        for row in cur.fetchall():
            rule = self._row_to_rule(row)
            evaluator = _EVALUATORS.get(rule.rule_type)
            if evaluator is None:
                decisions.append(ConstraintDecision(
                    rule_id=rule.rule_id,
                    rule_type=rule.rule_type,
                    allowed=False,
                    reason=f"no evaluator for rule_type '{rule.rule_type}'",
                ))
                continue
            try:
                decision = evaluator(rule, context)
            except Exception as exc:
                decisions.append(ConstraintDecision(
                    rule_id=rule.rule_id,
                    rule_type=rule.rule_type,
                    allowed=False,
                    reason=f"evaluation error: {exc}",
                    details={"error": str(exc)},
                ))
                continue
            decisions.append(decision)
        return decisions

    def allowed(self, context: ConstraintContext) -> bool:
        """
        Return True only if all enabled rules pass.
        """
        decisions = self.evaluate(context)
        return all(d.allowed for d in decisions)

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
