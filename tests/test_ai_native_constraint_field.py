"""
Tests for the AI-native constraint field module.
"""

import json
import os
import sqlite3
import tempfile
import uuid
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.constraint_field import (
    ConstraintField,
    ConstraintRule,
    ConstraintDecision,
    ConstraintContext,
    VALID_RULE_TYPES,
    _EVALUATORS,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def db_path() -> str:
    """Create a temporary database file path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def field(db_path: str) -> ConstraintField:
    """Create a ConstraintField backed by a temporary database."""
    cf = ConstraintField(db_path)
    yield cf
    cf.close()


# ---------------------------------------------------------------------------
# ConstraintRule validation
# ---------------------------------------------------------------------------

class TestConstraintRule:
    def test_valid_rule_types(self) -> None:
        for rt in VALID_RULE_TYPES:
            rule = ConstraintRule(
                rule_id=str(uuid.uuid4()),
                rule_type=rt,
                config={},
            )
            assert rule.rule_type == rt

    def test_invalid_rule_type_raises(self) -> None:
        with pytest.raises(ValueError, match="Invalid rule_type"):
            ConstraintRule(
                rule_id=str(uuid.uuid4()),
                rule_type="nonexistent_type",
                config={},
            )

    def test_defaults(self) -> None:
        rule = ConstraintRule(
            rule_id="r1",
            rule_type="max_cost",
            config={"max_cost": 10.0},
        )
        assert rule.enabled is True
        assert rule.description == ""
        assert rule.created_at == ""


# ---------------------------------------------------------------------------
# ConstraintField CRUD
# ---------------------------------------------------------------------------

class TestConstraintFieldCRUD:
    def test_add_and_list_rules(self, field: ConstraintField) -> None:
        r1 = field.add_rule("max_cost", {"max_cost": 100.0}, description="cost limit")
        r2 = field.add_rule("require_capability", {"capabilities": ["read"]})
        rules = field.list_rules()
        assert len(rules) == 2
        assert rules[0].rule_id == r1.rule_id
        assert rules[1].rule_id == r2.rule_id

    def test_add_rule_invalid_type_raises(self, field: ConstraintField) -> None:
        with pytest.raises(ValueError, match="Invalid rule_type"):
            field.add_rule("bad_type", {})

    def test_remove_rule(self, field: ConstraintField) -> None:
        r = field.add_rule("max_cost", {"max_cost": 50.0})
        assert field.remove_rule(r.rule_id) is True
        assert field.get_rule(r.rule_id) is None
        assert len(field.list_rules()) == 0

    def test_remove_nonexistent_rule(self, field: ConstraintField) -> None:
        assert field.remove_rule("nonexistent") is False

    def test_get_rule(self, field: ConstraintField) -> None:
        r = field.add_rule("deny_risk_above", {"max_risk": 0.7})
        fetched = field.get_rule(r.rule_id)
        assert fetched is not None
        assert fetched.rule_id == r.rule_id
        assert fetched.rule_type == "deny_risk_above"
        assert fetched.config == {"max_risk": 0.7}

    def test_get_nonexistent_rule(self, field: ConstraintField) -> None:
        assert field.get_rule("nonexistent") is None

    def test_list_rules_empty(self, field: ConstraintField) -> None:
        assert field.list_rules() == []

    def test_persistence(self, db_path: str) -> None:
        """Rules survive ConstraintField close/reopen."""
        cf1 = ConstraintField(db_path)
        cf1.add_rule("max_cost", {"max_cost": 10.0})
        cf1.add_rule("require_capability", {"capabilities": ["write"]})
        cf1.close()

        cf2 = ConstraintField(db_path)
        rules = cf2.list_rules()
        assert len(rules) == 2
        cf2.close()


# ---------------------------------------------------------------------------
# Rule evaluation
# ---------------------------------------------------------------------------

class TestEvaluateMaxCost:
    def test_allowed(self, field: ConstraintField) -> None:
        field.add_rule("max_cost", {"max_cost": 100.0})
        ctx = ConstraintContext(cost=50.0)
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is True
        assert "cost 50.0 <= max_cost 100.0" in decisions[0].reason

    def test_denied(self, field: ConstraintField) -> None:
        field.add_rule("max_cost", {"max_cost": 10.0})
        ctx = ConstraintContext(cost=20.0)
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False
        assert "cost 20.0 > max_cost 10.0" in decisions[0].reason


class TestEvaluateRequireCapability:
    def test_allowed(self, field: ConstraintField) -> None:
        field.add_rule("require_capability", {"capabilities": ["read", "write"]})
        ctx = ConstraintContext(capabilities={"read", "write", "execute"})
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is True

    def test_denied(self, field: ConstraintField) -> None:
        field.add_rule("require_capability", {"capabilities": ["admin"]})
        ctx = ConstraintContext(capabilities={"read"})
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False
        assert "admin" in decisions[0].reason


class TestEvaluateRequireVerifierPassed:
    def test_allowed(self, field: ConstraintField) -> None:
        field.add_rule("require_verifier_passed", {"verifier_name": "safety_check"})
        ctx = ConstraintContext(verifier_results={"safety_check": True})
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is True

    def test_denied(self, field: ConstraintField) -> None:
        field.add_rule("require_verifier_passed", {"verifier_name": "safety_check"})
        ctx = ConstraintContext(verifier_results={"safety_check": False})
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False

    def test_missing_verifier(self, field: ConstraintField) -> None:
        field.add_rule("require_verifier_passed", {"verifier_name": "missing_check"})
        ctx = ConstraintContext(verifier_results={})
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False

    def test_no_verifier_name(self, field: ConstraintField) -> None:
        field.add_rule("require_verifier_passed", {})
        ctx = ConstraintContext(verifier_results={"x": True})
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False
        assert "verifier_name not specified" in decisions[0].reason


class TestEvaluateDenyRiskAbove:
    def test_allowed(self, field: ConstraintField) -> None:
        field.add_rule("deny_risk_above", {"max_risk": 0.8})
        ctx = ConstraintContext(risk_score=0.5)
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is True

    def test_denied(self, field: ConstraintField) -> None:
        field.add_rule("deny_risk_above", {"max_risk": 0.3})
        ctx = ConstraintContext(risk_score=0.9)
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False


class TestEvaluateHumanApprovalRequired:
    def test_allowed(self, field: ConstraintField) -> None:
        field.add_rule("human_approval_required", {})
        ctx = ConstraintContext(human_approval=True)
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is True

    def test_denied(self, field: ConstraintField) -> None:
        field.add_rule("human_approval_required", {})
        ctx = ConstraintContext(human_approval=False)
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False


class TestEvaluateMetadataEquals:
    def test_allowed(self, field: ConstraintField) -> None:
        field.add_rule("metadata_equals", {"key": "env", "value": "production"})
        ctx = ConstraintContext(metadata={"env": "production"})
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is True

    def test_denied(self, field: ConstraintField) -> None:
        field.add_rule("metadata_equals", {"key": "env", "value": "production"})
        ctx = ConstraintContext(metadata={"env": "staging"})
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False

    def test_missing_key(self, field: ConstraintField) -> None:
        field.add_rule("metadata_equals", {"key": "env", "value": "production"})
        ctx = ConstraintContext(metadata={})
        decisions = field.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False


# ---------------------------------------------------------------------------
# allowed() method
# ---------------------------------------------------------------------------

class TestAllowed:
    def test_all_true(self, field: ConstraintField) -> None:
        field.add_rule("max_cost", {"max_cost": 100.0})
        field.add_rule("require_capability", {"capabilities": ["read"]})
        ctx = ConstraintContext(cost=50.0, capabilities={"read"})
        assert field.allowed(ctx) is True

    def test_one_false(self, field: ConstraintField) -> None:
        field.add_rule("max_cost", {"max_cost": 10.0})
        field.add_rule("require_capability", {"capabilities": ["read"]})
        ctx = ConstraintContext(cost=20.0, capabilities={"read"})
        assert field.allowed(ctx) is False

    def test_no_rules(self, field: ConstraintField) -> None:
        ctx = ConstraintContext()
        assert field.allowed(ctx) is True

    def test_disabled_rules_ignored(self, field: ConstraintField) -> None:
        field.add_rule("max_cost", {"max_cost": 10.0}, enabled=False)
        ctx = ConstraintContext(cost=100.0)
        assert field.allowed(ctx) is True


# ---------------------------------------------------------------------------
# Malformed rule config denial
# ---------------------------------------------------------------------------

class TestMalformedConfig:
    def test_missing_max_cost_key(self, field: ConstraintField) -> None:
        """max_cost rule with missing config key defaults to 0.0, so cost > 0 is denied."""
        field.add_rule("max_cost", {})
        ctx = ConstraintContext(cost=1.0)
        assert field.allowed(ctx) is False

    def test_missing_capabilities_list(self, field: ConstraintField) -> None:
        """require_capability with missing capabilities list => no requirements => always allowed."""
        field.add_rule("require_capability", {})
        ctx = ConstraintContext(capabilities=set())
        assert field.allowed(ctx) is True

    def test_missing_verifier_name(self, field: ConstraintField) -> None:
        """require_verifier_passed with missing verifier_name => denied."""
        field.add_rule("require_verifier_passed", {})
        ctx = ConstraintContext(verifier_results={"x": True})
        assert field.allowed(ctx) is False

    def test_missing_max_risk_key(self, field: ConstraintField) -> None:
        """deny_risk_above with missing max_risk defaults to 1.0, so risk <= 1 is allowed."""
        field.add_rule("deny_risk_above", {})
        ctx = ConstraintContext(risk_score=0.5)
        assert field.allowed(ctx) is True

    def test_missing_metadata_key(self, field: ConstraintField) -> None:
        """metadata_equals with missing key => actual is None, expected is None => allowed."""
        field.add_rule("metadata_equals", {"key": "missing"})
        ctx = ConstraintContext(metadata={})
        # actual is None, expected is None => allowed
        assert field.allowed(ctx) is True

    def test_malformed_config_type(self, field: ConstraintField) -> None:
        """max_cost with non-numeric config should not crash; it will compare with 0.0."""
        field.add_rule("max_cost", {"max_cost": "not_a_number"})
        ctx = ConstraintContext(cost=5.0)
        # Comparison with string and float in Python 3 raises TypeError
        with pytest.raises(TypeError):
            field.allowed(ctx)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_context(self, field: ConstraintField) -> None:
        field.add_rule("max_cost", {"max_cost": 0.0})
        ctx = ConstraintContext()
        # cost defaults to 0.0, max_cost is 0.0 => allowed
        assert field.allowed(ctx) is True

    def test_unknown_rule_type_in_db(self, db_path: str) -> None:
        """If a rule with an unknown type is in the DB, it should be denied."""
        # Manually insert a rule with an invalid type
        conn = sqlite3.connect(db_path)
        conn.execute(
            """INSERT INTO constraint_rules (rule_id, rule_type, config, enabled, description, created_at)
               VALUES (?, ?, ?, 1, '', '2024-01-01T00:00:00Z')""",
            ("bad_rule", "unknown_type", "{}"),
        )
        conn.commit()
        conn.close()

        cf = ConstraintField(db_path)
        ctx = ConstraintContext()
        decisions = cf.evaluate(ctx)
        assert len(decisions) == 1
        assert decisions[0].allowed is False
        assert "no evaluator" in decisions[0].reason
        cf.close()

    def test_multiple_rules_mixed_results(self, field: ConstraintField) -> None:
        field.add_rule("max_cost", {"max_cost": 100.0})
        field.add_rule("require_capability", {"capabilities": ["admin"]})
        field.add_rule("deny_risk_above", {"max_risk": 0.5})
        ctx = ConstraintContext(
            cost=50.0,
            capabilities={"user"},
            risk_score=0.3,
        )
        decisions = field.evaluate(ctx)
        assert len(decisions) == 3
        # max_cost passes, require_capability fails, deny_risk_above passes
        assert decisions[0].allowed is True
        assert decisions[1].allowed is False
        assert decisions[2].allowed is True
        assert field.allowed(ctx) is False

    def test_rule_with_custom_id(self, field: ConstraintField) -> None:
        custom_id = "my-custom-rule-id"
        r = field.add_rule("max_cost", {"max_cost": 10.0}, rule_id=custom_id)
        assert r.rule_id == custom_id
        assert field.get_rule(custom_id) is not None
