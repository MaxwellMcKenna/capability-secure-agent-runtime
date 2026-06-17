"""Tests for enterprise_policy_simulation."""

import json
import pytest

from agent_environment_lab.ai_native.enterprise_policy_simulation import (
    ApprovalRule,
    EgressPolicy,
    EnterpriseAction,
    EnterpriseContext,
    EnterprisePolicyResult,
    EnterprisePolicySet,
    EnterprisePolicySimulator,
    PolicyDecision,
    PrivacyZone,
    RetentionPolicy,
    RoutingPolicy,
    StateTransitionRecord,
    make_default_policy_set,
    make_default_privacy_zones,
    make_default_egress_policies,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _basic_context() -> EnterpriseContext:
    return EnterpriseContext(
        actor="agent_1",
        capabilities=frozenset({"capability:internal_route", "capability:send_data"}),
        risk_score=0.2,
        cost_estimate=10.0,
    )


def _internal_action(**kwargs) -> EnterpriseAction:
    defaults = dict(
        action_id="act-1",
        action_type="data_access",
        source_zone="internal",
        target_zone="internal",
        data_classification="internal",
        proof_refs=frozenset(),
        approval_refs=frozenset(),
    )
    defaults.update(kwargs)
    return EnterpriseAction(**defaults)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestPrivacyZone:
    def test_access_allowed(self):
        zones = make_default_privacy_zones()
        policies = EnterprisePolicySet(privacy_zones=zones)
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(source_zone="internal", data_classification="internal")
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        assert result.allowed

    def test_access_denied_for_classification_out_of_zone(self):
        zones = make_default_privacy_zones()
        policies = EnterprisePolicySet(privacy_zones=zones)
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(source_zone="dmz", data_classification="confidential")
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        assert not result.allowed
        assert any(
            d.policy_type == "privacy_zone" and not d.allowed for d in result.decisions
        )

    def test_restricted_egress_blocks_untrusted_zone(self):
        zones = make_default_privacy_zones()
        policies = EnterprisePolicySet(privacy_zones=zones)
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="internal",
            target_zone="external",
            data_classification="internal",
        )
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        assert not result.allowed
        assert any(
            d.policy_type == "privacy_egress" and not d.allowed for d in result.decisions
        )

    def test_trusted_egress_allowed(self):
        zones = make_default_privacy_zones()
        policies = EnterprisePolicySet(privacy_zones=zones)
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="internal",
            target_zone="dmz",
            data_classification="internal",
        )
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        # privacy egress should allow because dmz is trusted
        privacy_egress = [d for d in result.decisions if d.policy_type == "privacy_egress"]
        assert privacy_egress
        assert privacy_egress[0].allowed

    def test_no_restriction_when_zone_not_restricted(self):
        zones = {
            "unrestricted": PrivacyZone(
                zone_id="unrestricted",
                name="Unrestricted",
                restricted_egress=False,
                allowed_classifications=frozenset({"public"}),
            ),
        }
        policies = EnterprisePolicySet(privacy_zones=zones)
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="unrestricted",
            target_zone="any",
            data_classification="public",
        )
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        assert result.allowed


class TestApprovalRule:
    def test_high_risk_triggers_approval_missing_proof(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            data_classification="confidential",
            proof_refs=frozenset(),  # missing required proof
        )
        ctx = _basic_context()
        ctx = EnterpriseContext(
            actor=ctx.actor,
            capabilities=ctx.capabilities,
            risk_score=0.8,  # also triggers high risk
        )
        result = sim.evaluate(action, ctx)
        assert not result.allowed
        assert any(
            d.policy_type == "approval" and not d.allowed for d in result.decisions
        )

    def test_approval_passes_with_required_proof(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            data_classification="confidential",
            proof_refs=frozenset({"proof:security_review"}),
        )
        ctx = _basic_context()
        ctx = EnterpriseContext(
            actor=ctx.actor,
            capabilities=ctx.capabilities,
            risk_score=0.9,
        )
        result = sim.evaluate(action, ctx)
        # still may be blocked by egress if destination not trusted, but approval itself passes
        approval_decisions = [d for d in result.decisions if d.policy_type == "approval"]
        assert all(d.allowed for d in approval_decisions), [
            d.reason for d in approval_decisions if not d.allowed
        ]

    def test_audit_only_approval_does_not_block(self):
        policies = make_default_policy_set()
        # Add a non‑enforcing rule
        policies.approval_rules.append(
            ApprovalRule(
                rule_id="audit-rule",
                description="Audit only",
                condition=lambda a, c: True,
                required_authority="ai://principal/auditor",
                enforce=False,
                required_proofs=frozenset(),
            )
        )
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action()
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        assert result.allowed


class TestRoutingPolicy:
    def test_routing_allowed_with_capabilities(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="internal",
            target_zone="internal",
            data_classification="internal",
        )
        ctx = _basic_context()
        ctx = EnterpriseContext(
            actor=ctx.actor,
            capabilities=frozenset({"capability:internal_route"}),
        )
        result = sim.evaluate(action, ctx)
        assert result.allowed

    def test_routing_denied_missing_capability(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="internal",
            target_zone="internal",
            data_classification="internal",
        )
        ctx = EnterpriseContext(
            actor="agent_no_caps",
            capabilities=frozenset(),  # missing
        )
        result = sim.evaluate(action, ctx)
        # routing will be denied
        routing_dec = [d for d in result.decisions if d.policy_type == "routing"]
        assert any(not d.allowed for d in routing_dec)

    def test_routing_denied_classification_not_allowed(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="internal",
            target_zone="dmz",
            data_classification="confidential",
        )
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        # routing policy for internal->dmz does not allow confidential
        routing_dec = [d for d in result.decisions if d.policy_type == "routing"]
        assert any(not d.allowed for d in routing_dec)


class TestRetentionPolicy:
    def test_retention_policy_not_applicable_for_data_access(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(action_type="data_access")
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        ret = [d for d in result.decisions if d.policy_type == "retention"]
        assert all(d.allowed for d in ret)

    def test_delete_confidential_requires_approval(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            action_type="delete",
            data_classification="confidential",
            approval_refs=frozenset({"ai://principal/data_governance"}),
        )
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        ret = [d for d in result.decisions if d.policy_type == "retention"]
        assert all(d.allowed for d in ret)

    def test_delete_confidential_without_approval_denied(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            action_type="delete",
            data_classification="confidential",
            approval_refs=frozenset(),  # missing
        )
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        ret = [d for d in result.decisions if d.policy_type == "retention"]
        assert any(not d.allowed for d in ret)


class TestEgressPolicy:
    def test_egress_default_deny_blocks_unknown_path(self):
        policies = EnterprisePolicySet(
            privacy_zones=make_default_privacy_zones(),
            egress_policies=make_default_egress_policies(),
        )
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="internal",
            target_zone="some_unknown",
            data_classification="public",
        )
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        egress = [d for d in result.decisions if d.policy_type == "egress"]
        assert any(not d.allowed for d in egress)

    def test_egress_allowed_with_caps_and_proofs(self):
        policies = EnterprisePolicySet(
            privacy_zones=make_default_privacy_zones(),
            egress_policies=make_default_egress_policies(),
        )
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="internal",
            target_zone="external",
            data_classification="public",
            proof_refs=frozenset({"proof:data_review"}),
            required_capabilities=frozenset({"capability:send_external"}),
        )
        ctx = EnterpriseContext(
            actor="agent",
            capabilities=frozenset({"capability:send_external"}),
        )
        result = sim.evaluate(action, ctx)
        assert result.allowed

    def test_egress_denied_explicit(self):
        policies = EnterprisePolicySet(
            privacy_zones=make_default_privacy_zones(),
            egress_policies=[
                EgressPolicy(
                    policy_id="block-all",
                    source_zone="internal",
                    target_zone="external",
                    denied=True,
                ),
            ],
        )
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="internal",
            target_zone="external",
        )
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        assert not result.allowed


class TestStateTransitionRecording:
    def test_transition_recorded_after_evaluation(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action()
        ctx = _basic_context()
        before = {"counter": 0}
        after = {"counter": 1}
        result = sim.evaluate(action, ctx, before_state=before, after_state=after)
        log = sim.transition_log()
        assert len(log) == 1
        t = log[0]
        assert t.action_id == action.action_id
        assert t.before_state == before
        assert t.after_state == after
        assert t.policy_result.action_id == action.action_id


class TestSerialization:
    def test_policy_set_to_from_dict(self):
        policies = make_default_policy_set()
        data = policies.to_dict()
        # Callable conditions are not serialised, so approval rules will be inert
        restored = EnterprisePolicySet.from_dict(data)
        assert len(restored.privacy_zones) == len(policies.privacy_zones)
        assert len(restored.approval_rules) == len(policies.approval_rules)
        assert len(restored.routing_policies) == len(policies.routing_policies)
        assert len(restored.retention_policies) == len(policies.retention_policies)
        assert len(restored.egress_policies) == len(policies.egress_policies)

    def test_result_and_transition_as_dict(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action()
        ctx = _basic_context()
        before = {"value": 42}
        after = {"value": 99}
        result = sim.evaluate(action, ctx, before_state=before, after_state=after)
        # result is a dataclass
        d = result.__dict__
        assert d["action_id"] == action.action_id
        # transition
        t = sim.transition_log()[0]
        t_dict = t.__dict__
        assert t_dict["before_state"] == before

    def test_json_roundtrip_policy_set(self):
        policies = make_default_policy_set()
        data = policies.to_dict()
        json_str = json.dumps(data, sort_keys=True)
        loaded = json.loads(json_str)
        restored = EnterprisePolicySet.from_dict(loaded)
        # verify structure
        assert set(restored.privacy_zones.keys()) == {"internal", "dmz", "external"}


class TestEdgeCase:
    def test_evaluation_with_empty_policies(self):
        """When no policies are defined, every action should be allowed."""
        sim = EnterprisePolicySimulator(EnterprisePolicySet())
        action = _internal_action()
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        assert result.allowed

    def test_missing_zone_reference(self):
        """If source zone does not exist, should not crash."""
        sim = EnterprisePolicySimulator(EnterprisePolicySet())
        action = _internal_action(source_zone="ghost")
        ctx = _basic_context()
        result = sim.evaluate(action, ctx)
        assert result.allowed  # default no privacy zone means no restriction

    def test_actor_with_no_capabilities_still_checked_for_egress_default(self):
        policies = make_default_policy_set()
        sim = EnterprisePolicySimulator(policies)
        action = _internal_action(
            source_zone="internal",
            target_zone="external",
            data_classification="public",
            proof_refs=frozenset(),
        )
        ctx = EnterpriseContext(actor="weak", capabilities=frozenset(), risk_score=0.0)
        result = sim.evaluate(action, ctx)
        # should be denied because missing capabilities and proofs for egress
        assert not result.allowed
        reasons = [d.reason for d in result.decisions if not d.allowed]
        assert any("Missing capabilities" in r for r in reasons) or any(
            "Missing proofs" in r for r in reasons
        )
