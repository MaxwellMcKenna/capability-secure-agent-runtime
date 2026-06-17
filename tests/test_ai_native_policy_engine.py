"""
Tests for the policy engine module.

Covers:
- Rule CRUD (add, remove, list, get)
- Evaluation with built-in evaluators (allow_all, deny_all, deny_action_type,
  require_capability, max_cost, require_verifier_passed, deny_risk_above,
  require_human_approval, metadata_equals)
- Domain-specific convenience methods (command, market, mesh, memory, commit)
- Edge cases: empty rules, unknown domain, unknown evaluator, evaluation error
- Serialization of PolicyAction and PolicyResult
- Integration with ConstraintContext
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.policy_engine import (
    PolicyAction,
    PolicyEngine,
    PolicyEngineError,
    PolicyEvaluation,
    PolicyEvaluationError,
    PolicyResult,
    PolicyRuleRecord,
    UnknownActionDomainError,
    UnknownPolicyEffectError,
    VALID_ACTION_DOMAINS,
    VALID_POLICY_EFFECTS,
)
from agent_environment_lab.ai_native.constraint_field import ConstraintContext


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def engine() -> PolicyEngine:
    """Create a fresh in-memory policy engine for each test."""
    eng = PolicyEngine(db_path=":memory:")
    yield eng
    eng.close()


@pytest.fixture
def engine_with_rules(engine: PolicyEngine) -> PolicyEngine:
    """Add a set of test rules to the engine."""
    # Command domain rules
    engine.add_rule(
        domain="command",
        rule_name="deny_action_type",
        effect="deny",
        config={"denied_action_types": ["rm", "shutdown"]},
        description="Deny dangerous commands",
    )
    engine.add_rule(
        domain="command",
        rule_name="max_cost",
        effect="deny",
        config={"max_cost": 100.0},
        description="Deny expensive commands",
    )
    # Market domain rules
    engine.add_rule(
        domain="market",
        rule_name="require_capability",
        effect="deny",
        config={"required_capabilities": ["market:bid"]},
        description="Require market bid capability",
    )
    # Mesh domain rules
    engine.add_rule(
        domain="mesh",
        rule_name="require_verifier_passed",
        effect="deny",
        config={"verifier_name": "mesh_health_check"},
        description="Require mesh health check verifier",
    )
    # Memory domain rules
    engine.add_rule(
        domain="memory",
        rule_name="deny_risk_above",
        effect="deny",
        config={"max_risk": 0.5},
        description="Deny high-risk memory operations",
    )
    # Commit domain rules
    engine.add_rule(
        domain="commit",
        rule_name="require_human_approval",
        effect="require_human_approval",
        config={},
        description="Require human approval for commits",
    )
    return engine


# ---------------------------------------------------------------------------
# Rule CRUD tests
# ---------------------------------------------------------------------------


class TestRuleCRUD:
    def test_add_rule(self, engine: PolicyEngine) -> None:
        rule = engine.add_rule(
            domain="command",
            rule_name="allow_all",
            effect="allow",
            config={},
            description="Allow all commands",
        )
        assert rule.rule_id
        assert rule.domain == "command"
        assert rule.rule_name == "allow_all"
        assert rule.effect == "allow"
        assert rule.config == {}
        assert rule.enabled is True
        assert rule.description == "Allow all commands"
        assert rule.created_at

    def test_add_rule_with_custom_id(self, engine: PolicyEngine) -> None:
        rule = engine.add_rule(
            domain="market",
            rule_name="deny_all",
            effect="deny",
            config={},
            rule_id="my-custom-rule-id",
        )
        assert rule.rule_id == "my-custom-rule-id"

    def test_add_rule_invalid_domain(self, engine: PolicyEngine) -> None:
        with pytest.raises(UnknownActionDomainError):
            engine.add_rule(
                domain="invalid_domain",
                rule_name="allow_all",
                effect="allow",
                config={},
            )

    def test_add_rule_invalid_effect(self, engine: PolicyEngine) -> None:
        with pytest.raises(UnknownPolicyEffectError):
            engine.add_rule(
                domain="command",
                rule_name="allow_all",
                effect="invalid_effect",
                config={},
            )

    def test_add_rule_unknown_evaluator(self, engine: PolicyEngine) -> None:
        with pytest.raises(PolicyEvaluationError, match="Unknown evaluator"):
            engine.add_rule(
                domain="command",
                rule_name="nonexistent_evaluator",
                effect="allow",
                config={},
            )

    def test_remove_rule(self, engine: PolicyEngine) -> None:
        rule = engine.add_rule(
            domain="command",
            rule_name="allow_all",
            effect="allow",
            config={},
        )
        assert engine.remove_rule(rule.rule_id) is True
        assert engine.remove_rule("nonexistent") is False

    def test_list_rules(self, engine: PolicyEngine) -> None:
        assert engine.list_rules() == []
        r1 = engine.add_rule(domain="command", rule_name="allow_all", effect="allow", config={})
        r2 = engine.add_rule(domain="market", rule_name="deny_all", effect="deny", config={})
        rules = engine.list_rules()
        assert len(rules) == 2
        assert rules[0].rule_id == r1.rule_id
        assert rules[1].rule_id == r2.rule_id

    def test_list_rules_by_domain(self, engine: PolicyEngine) -> None:
        engine.add_rule(domain="command", rule_name="allow_all", effect="allow", config={})
        engine.add_rule(domain="market", rule_name="deny_all", effect="deny", config={})
        command_rules = engine.list_rules(domain="command")
        assert len(command_rules) == 1
        assert command_rules[0].domain == "command"
        market_rules = engine.list_rules(domain="market")
        assert len(market_rules) == 1
        assert market_rules[0].domain == "market"
        assert engine.list_rules(domain="mesh") == []

    def test_get_rule(self, engine: PolicyEngine) -> None:
        rule = engine.add_rule(domain="command", rule_name="allow_all", effect="allow", config={})
        fetched = engine.get_rule(rule.rule_id)
        assert fetched is not None
        assert fetched.rule_id == rule.rule_id
        assert fetched.domain == "command"
        assert engine.get_rule("nonexistent") is None


# ---------------------------------------------------------------------------
# Evaluation tests
# ---------------------------------------------------------------------------


class TestEvaluation:
    def test_evaluate_no_rules_allows(self, engine: PolicyEngine) -> None:
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
            payload={"argv": ["echo", "hello"]},
        )
        result = engine.evaluate(action)
        assert result.allowed is True
        assert result.reason == "All policies passed"
        assert result.evaluations == []

    def test_evaluate_allow_all(self, engine: PolicyEngine) -> None:
        engine.add_rule(domain="command", rule_name="allow_all", effect="allow", config={})
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        result = engine.evaluate(action)
        assert result.allowed is True

    def test_evaluate_deny_all(self, engine: PolicyEngine) -> None:
        engine.add_rule(domain="command", rule_name="deny_all", effect="deny", config={})
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        result = engine.evaluate(action)
        assert result.allowed is False
        assert "Deny-all rule matched" in result.reason

    def test_evaluate_deny_action_type_blocked(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="deny_action_type",
            effect="deny",
            config={"denied_action_types": ["rm"]},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="rm",
            actor="test-agent",
            target="/etc/passwd",
        )
        result = engine.evaluate(action)
        assert result.allowed is False
        assert "rm" in result.reason

    def test_evaluate_deny_action_type_allowed(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="deny_action_type",
            effect="deny",
            config={"denied_action_types": ["rm"]},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="echo",
            actor="test-agent",
            target="hello",
        )
        result = engine.evaluate(action)
        assert result.allowed is True

    def test_evaluate_require_capability_present(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="market",
            rule_name="require_capability",
            effect="deny",
            config={"required_capabilities": ["market:bid"]},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="market",
            action_type="bid",
            actor="test-agent",
            target="listing-1",
        )
        context = ConstraintContext(capabilities={"market:bid"})
        result = engine.evaluate(action, context)
        assert result.allowed is True

    def test_evaluate_require_capability_missing(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="market",
            rule_name="require_capability",
            effect="deny",
            config={"required_capabilities": ["market:bid"]},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="market",
            action_type="bid",
            actor="test-agent",
            target="listing-1",
        )
        context = ConstraintContext(capabilities={"market:list"})
        result = engine.evaluate(action, context)
        assert result.allowed is False
        assert "market:bid" in result.reason

    def test_evaluate_require_capability_no_context(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="market",
            rule_name="require_capability",
            effect="deny",
            config={"required_capabilities": ["market:bid"]},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="market",
            action_type="bid",
            actor="test-agent",
            target="listing-1",
        )
        result = engine.evaluate(action)
        assert result.allowed is False
        assert "No context provided" in result.reason

    def test_evaluate_max_cost_allowed(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="max_cost",
            effect="deny",
            config={"max_cost": 100.0},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        context = ConstraintContext(cost=50.0)
        result = engine.evaluate(action, context)
        assert result.allowed is True

    def test_evaluate_max_cost_denied(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="max_cost",
            effect="deny",
            config={"max_cost": 100.0},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        context = ConstraintContext(cost=150.0)
        result = engine.evaluate(action, context)
        assert result.allowed is False
        assert "150.0 > max_cost 100.0" in result.reason

    def test_evaluate_require_verifier_passed(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="mesh",
            rule_name="require_verifier_passed",
            effect="deny",
            config={"verifier_name": "mesh_health_check"},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="mesh",
            action_type="route",
            actor="test-agent",
            target="peer-1",
        )
        context = ConstraintContext(verifier_results={"mesh_health_check": True})
        result = engine.evaluate(action, context)
        assert result.allowed is True

    def test_evaluate_require_verifier_failed(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="mesh",
            rule_name="require_verifier_passed",
            effect="deny",
            config={"verifier_name": "mesh_health_check"},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="mesh",
            action_type="route",
            actor="test-agent",
            target="peer-1",
        )
        context = ConstraintContext(verifier_results={"mesh_health_check": False})
        result = engine.evaluate(action, context)
        assert result.allowed is False
        assert "failed or not found" in result.reason

    def test_evaluate_deny_risk_above_allowed(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="memory",
            rule_name="deny_risk_above",
            effect="deny",
            config={"max_risk": 0.5},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="memory",
            action_type="read",
            actor="test-agent",
            target="mem-1",
        )
        context = ConstraintContext(risk_score=0.3)
        result = engine.evaluate(action, context)
        assert result.allowed is True

    def test_evaluate_deny_risk_above_denied(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="memory",
            rule_name="deny_risk_above",
            effect="deny",
            config={"max_risk": 0.5},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="memory",
            action_type="read",
            actor="test-agent",
            target="mem-1",
        )
        context = ConstraintContext(risk_score=0.8)
        result = engine.evaluate(action, context)
        assert result.allowed is False
        assert "0.8 > max_risk 0.5" in result.reason

    def test_evaluate_require_human_approval_granted(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="commit",
            rule_name="require_human_approval",
            effect="require_human_approval",
            config={},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="commit",
            action_type="commit",
            actor="test-agent",
            target="proposal-1",
        )
        context = ConstraintContext(human_approval=True)
        result = engine.evaluate(action, context)
        assert result.allowed is True

    def test_evaluate_require_human_approval_denied(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="commit",
            rule_name="require_human_approval",
            effect="require_human_approval",
            config={},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="commit",
            action_type="commit",
            actor="test-agent",
            target="proposal-1",
        )
        context = ConstraintContext(human_approval=False)
        result = engine.evaluate(action, context)
        assert result.allowed is False
        assert "Human approval required" in result.reason

    def test_evaluate_metadata_equals_match(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="metadata_equals",
            effect="allow",
            config={"key": "env", "value": "production"},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="deploy",
            payload={"env": "production"},
        )
        result = engine.evaluate(action)
        assert result.allowed is True

    def test_evaluate_metadata_equals_no_match(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="metadata_equals",
            effect="deny",
            config={"key": "env", "value": "production"},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="deploy",
            payload={"env": "staging"},
        )
        result = engine.evaluate(action)
        assert result.allowed is False
        assert "staging != expected 'production'" in result.reason

    def test_evaluate_multiple_rules_all_pass(self, engine_with_rules: PolicyEngine) -> None:
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="echo",
            actor="test-agent",
            target="hello",
        )
        context = ConstraintContext(cost=50.0)
        result = engine_with_rules.evaluate(action, context)
        assert result.allowed is True
        assert len(result.evaluations) == 2  # deny_action_type + max_cost

    def test_evaluate_multiple_rules_one_fails(self, engine_with_rules: PolicyEngine) -> None:
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="rm",
            actor="test-agent",
            target="/tmp/foo",
        )
        context = ConstraintContext(cost=50.0)
        result = engine_with_rules.evaluate(action, context)
        assert result.allowed is False
        assert "rm" in result.reason

    def test_evaluate_unknown_domain(self, engine: PolicyEngine) -> None:
        action = PolicyAction(
            action_id="test-1",
            domain="unknown",
            action_type="test",
            actor="test-agent",
            target="test",
        )
        with pytest.raises(UnknownActionDomainError):
            engine.evaluate(action)

    def test_evaluate_disabled_rule_skipped(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="deny_all",
            effect="deny",
            config={},
            enabled=False,
        )
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        result = engine.evaluate(action)
        assert result.allowed is True
        assert result.evaluations == []


# ---------------------------------------------------------------------------
# Domain-specific convenience methods
# ---------------------------------------------------------------------------


class TestDomainConvenienceMethods:
    def test_evaluate_command(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="deny_action_type",
            effect="deny",
            config={"denied_action_types": ["rm"]},
        )
        result = engine.evaluate_command(
            actor="test-agent",
            command="rm",
            argv=["rm", "-rf", "/"],
        )
        assert result.allowed is False
        assert result.metadata["domain"] == "command"

    def test_evaluate_market(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="market",
            rule_name="require_capability",
            effect="deny",
            config={"required_capabilities": ["market:bid"]},
        )
        context = ConstraintContext(capabilities={"market:bid"})
        result = engine.evaluate_market(
            actor="test-agent",
            action_type="bid",
            listing_id="listing-1",
            context=context,
        )
        assert result.allowed is True
        assert result.metadata["domain"] == "market"

    def test_evaluate_mesh(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="mesh",
            rule_name="require_verifier_passed",
            effect="deny",
            config={"verifier_name": "health_check"},
        )
        context = ConstraintContext(verifier_results={"health_check": True})
        result = engine.evaluate_mesh(
            actor="test-agent",
            action_type="route",
            target_agent="peer-1",
            context=context,
        )
        assert result.allowed is True
        assert result.metadata["domain"] == "mesh"

    def test_evaluate_memory(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="memory",
            rule_name="deny_risk_above",
            effect="deny",
            config={"max_risk": 0.5},
        )
        context = ConstraintContext(risk_score=0.3)
        result = engine.evaluate_memory(
            actor="test-agent",
            action_type="read",
            memory_id="mem-1",
            context=context,
        )
        assert result.allowed is True
        assert result.metadata["domain"] == "memory"

    def test_evaluate_commit(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="commit",
            rule_name="require_human_approval",
            effect="require_human_approval",
            config={},
        )
        context = ConstraintContext(human_approval=True)
        result = engine.evaluate_commit(
            actor="test-agent",
            action_type="commit",
            proposal_id="proposal-1",
            context=context,
        )
        assert result.allowed is True
        assert result.metadata["domain"] == "commit"


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_action_id(self, engine: PolicyEngine) -> None:
        action = PolicyAction(
            action_id="",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        result = engine.evaluate(action)
        assert result.action_id == ""

    def test_empty_payload(self, engine: PolicyEngine) -> None:
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
            payload={},
        )
        result = engine.evaluate(action)
        assert result.allowed is True

    def test_large_payload(self, engine: PolicyEngine) -> None:
        large_payload = {"data": "x" * 10000}
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
            payload=large_payload,
        )
        result = engine.evaluate(action)
        assert result.allowed is True

    def test_evaluation_error_handling(self, engine: PolicyEngine) -> None:
        # Add a rule with a config that will cause an error in the evaluator
        engine.add_rule(
            domain="command",
            rule_name="max_cost",
            effect="deny",
            config={"max_cost": "not_a_number"},  # Will cause comparison error
        )
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        context = ConstraintContext(cost=50.0)
        result = engine.evaluate(action, context)
        # The evaluator should handle the error gracefully
        assert result.allowed is False
        assert any("error" in e.reason.lower() for e in result.evaluations)

    def test_policy_action_serialization(self) -> None:
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
            payload={"key": "value"},
            metadata={"intent_id": "intent-1"},
        )
        d = {
            "action_id": action.action_id,
            "domain": action.domain,
            "action_type": action.action_type,
            "actor": action.actor,
            "target": action.target,
            "payload": action.payload,
            "metadata": action.metadata,
        }
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["action_id"] == "test-1"
        assert loaded["domain"] == "command"
        assert loaded["payload"]["key"] == "value"

    def test_policy_result_serialization(self) -> None:
        evaluation = PolicyEvaluation(
            rule_id="rule-1",
            rule_name="deny_all",
            effect="deny",
            allowed=False,
            reason="Denied",
            details={"key": "value"},
        )
        result = PolicyResult(
            action_id="test-1",
            allowed=False,
            reason="Denied by rule-1",
            evaluations=[evaluation],
            metadata={"domain": "command"},
        )
        d = {
            "action_id": result.action_id,
            "allowed": result.allowed,
            "reason": result.reason,
            "evaluations": [
                {
                    "rule_id": e.rule_id,
                    "rule_name": e.rule_name,
                    "effect": e.effect,
                    "allowed": e.allowed,
                    "reason": e.reason,
                    "details": e.details,
                }
                for e in result.evaluations
            ],
            "metadata": result.metadata,
        }
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["allowed"] is False
        assert len(loaded["evaluations"]) == 1
        assert loaded["evaluations"][0]["rule_id"] == "rule-1"

    def test_persistent_db(self) -> None:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        try:
            eng = PolicyEngine(db_path=db_path)
            eng.add_rule(
                domain="command",
                rule_name="deny_all",
                effect="deny",
                config={},
            )
            eng.close()

            # Re-open and verify rule persists
            eng2 = PolicyEngine(db_path=db_path)
            rules = eng2.list_rules()
            assert len(rules) == 1
            assert rules[0].domain == "command"
            eng2.close()
        finally:
            Path(db_path).unlink(missing_ok=True)

    def test_evaluation_history(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="deny_all",
            effect="deny",
            config={},
        )
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        engine.evaluate(action)
        history = engine.get_evaluation_history()
        assert len(history) >= 1
        assert history[0]["action_id"] == "test-1"
        assert history[0]["domain"] == "command"

    def test_evaluation_history_filtered(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="deny_all",
            effect="deny",
            config={},
        )
        engine.add_rule(
            domain="market",
            rule_name="deny_all",
            effect="deny",
            config={},
        )
        action1 = PolicyAction(
            action_id="cmd-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        action2 = PolicyAction(
            action_id="mkt-1",
            domain="market",
            action_type="bid",
            actor="test-agent",
            target="listing-1",
        )
        engine.evaluate(action1)
        engine.evaluate(action2)

        cmd_history = engine.get_evaluation_history(domain="command")
        assert len(cmd_history) >= 1
        assert all(h["domain"] == "command" for h in cmd_history)

        mkt_history = engine.get_evaluation_history(domain="market")
        assert len(mkt_history) >= 1
        assert all(h["domain"] == "market" for h in mkt_history)

    def test_valid_action_domains(self) -> None:
        assert "command" in VALID_ACTION_DOMAINS
        assert "market" in VALID_ACTION_DOMAINS
        assert "mesh" in VALID_ACTION_DOMAINS
        assert "memory" in VALID_ACTION_DOMAINS
        assert "commit" in VALID_ACTION_DOMAINS
        assert len(VALID_ACTION_DOMAINS) == 5

    def test_valid_policy_effects(self) -> None:
        assert "allow" in VALID_POLICY_EFFECTS
        assert "deny" in VALID_POLICY_EFFECTS
        assert "audit" in VALID_POLICY_EFFECTS
        assert "require_human_approval" in VALID_POLICY_EFFECTS
        assert len(VALID_POLICY_EFFECTS) == 4


# ---------------------------------------------------------------------------
# Integration with ConstraintContext
# ---------------------------------------------------------------------------


class TestConstraintContextIntegration:
    def test_context_with_all_fields(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="max_cost",
            effect="deny",
            config={"max_cost": 100.0},
        )
        engine.add_rule(
            domain="command",
            rule_name="require_capability",
            effect="deny",
            config={"required_capabilities": ["admin"]},
        )
        engine.add_rule(
            domain="command",
            rule_name="deny_risk_above",
            effect="deny",
            config={"max_risk": 0.5},
        )
        engine.add_rule(
            domain="command",
            rule_name="require_verifier_passed",
            effect="deny",
            config={"verifier_name": "safety_check"},
        )
        engine.add_rule(
            domain="command",
            rule_name="require_human_approval",
            effect="require_human_approval",
            config={},
        )

        context = ConstraintContext(
            intent_id="intent-1",
            action="execute",
            actor="test-agent",
            cost=50.0,
            risk_score=0.3,
            capabilities={"admin"},
            verifier_results={"safety_check": True},
            human_approval=True,
            metadata={"env": "test"},
        )

        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="deploy",
            actor="test-agent",
            target="app",
        )
        result = engine.evaluate(action, context)
        assert result.allowed is True
        assert len(result.evaluations) == 5

    def test_context_missing_fields(self, engine: PolicyEngine) -> None:
        engine.add_rule(
            domain="command",
            rule_name="max_cost",
            effect="deny",
            config={"max_cost": 100.0},
        )
        # Context with no cost field - should fail
        context = ConstraintContext()
        action = PolicyAction(
            action_id="test-1",
            domain="command",
            action_type="execute",
            actor="test-agent",
            target="echo",
        )
        result = engine.evaluate(action, context)
        # cost defaults to 0.0, so max_cost 100.0 should pass
        assert result.allowed is True
