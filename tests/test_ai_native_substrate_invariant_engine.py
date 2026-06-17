"""
Tests for Substrate Invariant Engine.

Covers success, denial/failure, serialization, and edge cases for
intent, capsule, capability, proof, event, memory, contract, route,
and instrument objects.
"""

import json

import pytest

from agent_environment_lab.ai_native.substrate_invariant_engine import (
    InvariantEngine,
    InvariantViolation,
    ViolationSeverity,
    _object_id,
    check_schema_validation,
    check_required_references,
    check_contract_state_transitions,
    check_proof_confidence_range,
    check_event_causal_parents,
)
from agent_environment_lab.ai_native.schemas import ObjectSchema, schema_for

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def valid_intent():
    return {
        "intent_id": "ai://intent/test-1",
        "owner": "agent-1",
        "goal": "test goal",
        "state": "active",
        "priority": 5,
        "constraints": [],
        "capsule_refs": [],
    }

def valid_capsule():
    return {
        "capsule_id": "test-capsule-1",
        "owner": "agent-1",
        "artifacts": {},
        "provenance": [],
        "constraints": [],
        "export_policy": {},
    }

def valid_capability():
    return {
        "capability_id": "test-cap-1",
        "issuer": "agent-1",
        "holder": "agent-2",
        "target": "resource-1",
        "action": "read",
        "caveats": [],
        "revoked": False,
    }

def valid_proof():
    return {
        "proof_id": "test-proof-1",
        "claim": "something is true",
        "evidence": {},
        "verifier": "verifier-1",
        "confidence": 0.95,
        "timestamp": "2025-01-01T00:00:00Z",
    }

def valid_event():
    return {
        "event_id": "evt-1",
        "kind": "test",
        "source": "agent-1",
        "timestamp": "2025-01-01T00:00:00Z",
        "data": {},
        "causal_parents": [],
    }

def valid_memory():
    return {
        "memory_id": "mem-1",
        "scope": "test",
        "content": {},
        "provenance": [],
        "confidence": 0.8,
        "timestamp": "2025-01-01T00:00:00Z",
    }

def valid_contract():
    return {
        "contract_id": "ctr-1",
        "requester": "agent-1",
        "provider": "agent-2",
        "task": "test task",
        "price": {},
        "deadline": "",
        "state": "draft",
        "proofs": [],
        "verifier_refs": [],
    }

def valid_route():
    return {
        "route_id": "route-1",
        "request": "ai://intent/test-1",
        "target": "agent-2",
        "reason": "best match",
        "confidence": 0.9,
        "cost_estimate": {},
    }

def valid_instrument():
    return {
        "instrument_id": "instr-1",
        "name": "test instrument",
        "version": "1.0",
        "manifest": {},
        "required_capabilities": [],
        "cost_model": {},
        "risk_model": {},
        "verifier_refs": [],
    }


# ---------------------------------------------------------------------------
# Tests for basic engine setup
# ---------------------------------------------------------------------------

class TestInvariantEngineSetup:
    def test_register_rule_and_list(self):
        engine = InvariantEngine()
        rules = engine.list_rules()
        # All standard kinds should be present
        for kind in ("intent", "capsule", "capability", "proof", "event", "memory", "contract", "route", "instrument"):
            assert kind in rules
        # Each kind should have at least schema_validation rule
        for kind, rule_ids in rules.items():
            assert any("check_schema_validation" in rid for rid in rule_ids)

    def test_unregister_rule(self):
        engine = InvariantEngine()
        kind = "intent"
        rule_ids_before = engine.list_rules()[kind]
        # Remove schema validation rule
        target = [rid for rid in rule_ids_before if "check_schema_validation" in rid][0]
        engine.unregister_rule(target, kind)
        rule_ids_after = engine.list_rules()[kind]
        assert target not in rule_ids_after

    def test_register_custom_rule(self):
        engine = InvariantEngine()

        def custom_always_fail(data, schema):
            return InvariantViolation(
                kind=schema.kind,
                object_id=_object_id(data, schema),
                rule_id="custom_always_fail",
                description="Custom rule always fails",
            )

        engine.register_rule("intent", custom_always_fail)
        violations = engine.check_object("intent", valid_intent())
        assert any(v.rule_id == "custom_always_fail" for v in violations)


# ---------------------------------------------------------------------------
# Schema validation success / failure
# ---------------------------------------------------------------------------

class TestSchemaValidation:
    def test_valid_intent_passes(self):
        engine = InvariantEngine()
        violations = engine.check_object("intent", valid_intent())
        assert len(violations) == 0

    def test_missing_required_field_fails(self):
        engine = InvariantEngine()
        data = valid_intent()
        del data["owner"]
        violations = engine.check_object("intent", data)
        assert len(violations) > 0
        assert any("owner" in v.description for v in violations)

    def test_wrong_type_field_fails(self):
        engine = InvariantEngine()
        data = valid_intent()
        data["priority"] = "high"  # should be number
        violations = engine.check_object("intent", data)
        assert any("priority" in v.description for v in violations)

    def test_valid_capsule_passes(self):
        engine = InvariantEngine()
        violations = engine.check_object("capsule", valid_capsule())
        assert len(violations) == 0

    def test_valid_capability_passes(self):
        engine = InvariantEngine()
        violations = engine.check_object("capability", valid_capability())
        assert len(violations) == 0

    def test_valid_proof_passes(self):
        engine = InvariantEngine()
        violations = engine.check_object("proof", valid_proof())
        assert len(violations) == 0

    def test_valid_event_passes(self):
        engine = InvariantEngine()
        violations = engine.check_object("event", valid_event())
        assert len(violations) == 0

    def test_valid_memory_passes(self):
        engine = InvariantEngine()
        violations = engine.check_object("memory", valid_memory())
        assert len(violations) == 0

    def test_valid_contract_passes(self):
        engine = InvariantEngine()
        violations = engine.check_object("contract", valid_contract())
        assert len(violations) == 0

    def test_valid_route_passes(self):
        engine = InvariantEngine()
        violations = engine.check_object("route", valid_route())
        assert len(violations) == 0

    def test_valid_instrument_passes(self):
        engine = InvariantEngine()
        violations = engine.check_object("instrument", valid_instrument())
        assert len(violations) == 0


# ---------------------------------------------------------------------------
# Reference checking
# ---------------------------------------------------------------------------

class TestReferenceChecking:
    def test_invalid_ref_field_fails(self):
        engine = InvariantEngine()
        data = valid_intent()
        data["capsule_refs"] = ["not a ref"]
        violations = engine.check_object("intent", data)
        assert any("capsule_refs" in v.field for v in violations)

    def test_valid_refs_pass(self):
        engine = InvariantEngine()
        data = valid_intent()
        data["capsule_refs"] = ["ai://capsule/test-1"]
        violations = engine.check_object("intent", data)
        # There might be other violations but not from refs
        ref_violations = [v for v in violations if v.field == "capsule_refs"]
        assert len(ref_violations) == 0


# ---------------------------------------------------------------------------
# Proof confidence range
# ---------------------------------------------------------------------------

class TestProofConfidence:
    def test_confidence_within_range_passes(self):
        engine = InvariantEngine()
        data = valid_proof()
        data["confidence"] = 0.5
        violations = engine.check_object("proof", data)
        # Should not have confidence error
        confidence_violations = [v for v in violations if "confidence" in v.description.lower() and "range" in v.description.lower()]
        assert len(confidence_violations) == 0

    def test_confidence_out_of_range_high_fails(self):
        engine = InvariantEngine()
        data = valid_proof()
        data["confidence"] = 1.5
        violations = engine.check_object("proof", data)
        assert any(v.field == "confidence" for v in violations)

    def test_confidence_out_of_range_negative_fails(self):
        engine = InvariantEngine()
        data = valid_proof()
        data["confidence"] = -0.1
        violations = engine.check_object("proof", data)
        assert any(v.field == "confidence" for v in violations)


# ---------------------------------------------------------------------------
# Contract state transitions
# ---------------------------------------------------------------------------

class TestContractStateTransitions:
    def test_valid_state_passes(self):
        engine = InvariantEngine()
        data = valid_contract()
        data["state"] = "draft"
        violations = engine.check_object("contract", data)
        state_violations = [v for v in violations if v.field == "state"]
        assert len(state_violations) == 0

    def test_invalid_state_fails(self):
        engine = InvariantEngine()
        data = valid_contract()
        data["state"] = "completed"  # not valid
        violations = engine.check_object("contract", data)
        state_violations = [v for v in violations if v.field == "state"]
        assert any("Invalid contract state" in v.description for v in state_violations)

    def test_valid_transition_passes(self):
        engine = InvariantEngine()
        data = valid_contract()
        data["previous_state"] = "draft"
        data["state"] = "offered"
        violations = engine.check_object("contract", data)
        state_violations = [v for v in violations if v.field == "state"]
        # Should be none, as draft->offered is valid
        assert len(state_violations) == 0

    def test_invalid_transition_fails(self):
        engine = InvariantEngine()
        data = valid_contract()
        data["previous_state"] = "settled"  # terminal
        data["state"] = "offered"
        violations = engine.check_object("contract", data)
        state_violations = [v for v in violations if v.field == "state"]
        assert any("Invalid state transition" in v.description for v in state_violations)


# ---------------------------------------------------------------------------
# Event causal_parents checks
# ---------------------------------------------------------------------------

class TestEventCausalParents:
    def test_empty_parents_passes(self):
        engine = InvariantEngine()
        data = valid_event()
        violations = engine.check_object("event", data)
        parents_violations = [v for v in violations if v.field == "causal_parents"]
        assert len(parents_violations) == 0

    def test_invalid_ref_in_parents_fails(self):
        engine = InvariantEngine()
        data = valid_event()
        data["causal_parents"] = ["bad-ref"]
        violations = engine.check_object("event", data)
        parents_violations = [v for v in violations if v.field == "causal_parents"]
        assert any("causal_parent" in v.description for v in parents_violations)

    def test_valid_refs_in_parents_pass(self):
        engine = InvariantEngine()
        data = valid_event()
        data["causal_parents"] = ["ai://event/evt-2"]
        violations = engine.check_object("event", data)
        parents_violations = [v for v in violations if v.field == "causal_parents"]
        assert len(parents_violations) == 0


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_violation_to_dict_and_back(self):
        v = InvariantViolation(
            kind="intent",
            object_id="id1",
            rule_id="rule_x",
            description="something wrong",
            severity=ViolationSeverity.WARNING,
            field="priority",
            evidence={"val": 1},
        )
        d = v.to_dict()
        v2 = InvariantViolation.from_dict(d)
        assert v == v2

    def test_engine_violations_serialization(self):
        engine = InvariantEngine()
        data = valid_intent()
        del data["goal"]
        violations = engine.check_object("intent", data)
        dlist = engine.violations_to_dict(violations)
        assert isinstance(dlist, list)
        assert len(dlist) > 0
        for d in dlist:
            assert "description" in d
            assert "rule_id" in d

    def test_violations_to_json(self):
        engine = InvariantEngine()
        data = valid_intent()
        del data["owner"]
        violations = engine.check_object("intent", data)
        js = engine.violations_to_json(violations)
        parsed = json.loads(js)
        assert isinstance(parsed, list)
        assert len(parsed) > 0

    def test_replay_check(self):
        engine = InvariantEngine()
        result = engine.replay_check("intent", valid_intent())
        assert result["passed"] is True
        assert "violations" in result
        assert result["object_id"] == valid_intent()["intent_id"]


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_unknown_kind_raises(self):
        engine = InvariantEngine()
        with pytest.raises(Exception):
            engine.check_object("nonexistent", {})

    def test_check_empty_data_causes_schema_error(self):
        engine = InvariantEngine()
        violations = engine.check_object("intent", {})
        assert len(violations) > 0

    def test_custom_rule_with_authority_context(self):
        # Example: a rule that requires a 'proof' input for sensitive operations
        engine = InvariantEngine()

        def require_proof_for_financial(data, schema):
            if schema.kind == "contract" and data.get("price", {}).get("amount", 0) > 0:
                if not data.get("proofs"):
                    return InvariantViolation(
                        kind="contract",
                        object_id=data.get("contract_id", "?"),
                        rule_id="require_proof_for_financial",
                        description="Financial contracts require at least one proof",
                        severity=ViolationSeverity.ERROR,
                    )
            return None

        engine.register_rule("contract", require_proof_for_financial)
        data = valid_contract()
        data["price"] = {"amount": 100}
        data["proofs"] = []
        violations = engine.check_object("contract", data)
        assert any(v.rule_id == "require_proof_for_financial" for v in violations)
        # With proofs
        data["proofs"] = [{"proof_id": "prf-1"}]
        violations2 = engine.check_object("contract", data)
        assert all(v.rule_id != "require_proof_for_financial" for v in violations2)

    def test_many_rules_consolidated(self):
        engine = InvariantEngine()
        # Add a duplicate (by id) rule; should not crash and we'll test override
        def extra_check(data, schema):
            if data.get("goal") == "bad":
                return InvariantViolation(kind=schema.kind, object_id="x", rule_id="my_check", description="bad goal")
            return None

        engine.register_rule("intent", extra_check, rule_id="my_check")
        data = valid_intent()
        violations = engine.check_object("intent", data)
        assert all(v.rule_id != "my_check" for v in violations)

        data["goal"] = "bad"
        violations = engine.check_object("intent", data)
        assert any(v.rule_id == "my_check" for v in violations)
