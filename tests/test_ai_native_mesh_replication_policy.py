"""
Tests for the mesh_replication_policy module.

Covers success, denial, serialization, edge cases, and authority checks.
"""

import json
import uuid

import pytest

from agent_environment_lab.ai_native.mesh_replication_policy import (
    ReplicationItem,
    ReplicationRequest,
    ReplicationPolicyRule,
    ReplicationDecision,
    MeshReplicationPolicy,
    InvalidRequestError,
    MeshReplicationPolicyError,
    VALID_ITEM_TYPES,
)
from agent_environment_lab.ai_native.trust_domain_topology import DomainType


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def policy_engine():
    """Provide a fresh in-memory policy engine."""
    engine = MeshReplicationPolicy(db_path=":memory:")
    yield engine
    engine.close()


@pytest.fixture
def sample_item():
    return ReplicationItem(item_type="capsule", item_ref="ai://capsule/test-1")


@pytest.fixture
def sample_request(sample_item):
    return ReplicationRequest(
        source_domain=DomainType.PERSONAL.value,
        target_domain=DomainType.TEAM.value,
        purpose="backup",
        items=(sample_item,),
        authorization={"capability_id": "ai://capability/backup-cap"},
    )


@pytest.fixture
def allow_rule():
    return ReplicationPolicyRule(
        rule_id="rule-1",
        source_domain=DomainType.PERSONAL.value,
        target_domain=DomainType.TEAM.value,
        purpose="backup",
        allowed=True,
        required_capability_id="ai://capability/backup-cap",
        priority=10,
    )


# ---------------------------------------------------------------------------
# Tests: ReplicationItem
# ---------------------------------------------------------------------------


class TestReplicationItem:
    def test_valid_item(self):
        item = ReplicationItem(item_type="capsule", item_ref="ai://capsule/123")
        assert item.item_type == "capsule"
        assert item.item_ref == "ai://capsule/123"

    def test_invalid_item_type(self):
        with pytest.raises(InvalidRequestError):
            ReplicationItem(item_type="unknown", item_ref="ai://capsule/123")

    def test_invalid_ref(self):
        with pytest.raises(InvalidRequestError):
            ReplicationItem(item_type="event", item_ref="bad://ref")

    def test_empty_ref(self):
        with pytest.raises(InvalidRequestError):
            ReplicationItem(item_type="event", item_ref="")


# ---------------------------------------------------------------------------
# Tests: ReplicationRequest
# ---------------------------------------------------------------------------


class TestReplicationRequest:
    def test_create_valid(self, sample_item):
        req = ReplicationRequest(
            source_domain="personal",
            target_domain="team",
            purpose="sync",
            items=(sample_item,),
        )
        assert req.state == "pending"
        assert req.purpose == "sync"
        assert len(req.items) == 1

    def test_empty_items(self):
        with pytest.raises(InvalidRequestError):
            ReplicationRequest(
                source_domain="personal",
                target_domain="team",
                purpose="sync",
                items=(),
            )

    def test_empty_purpose(self, sample_item):
        with pytest.raises(InvalidRequestError):
            ReplicationRequest(
                source_domain="personal",
                target_domain="team",
                purpose="",
                items=(sample_item,),
            )

    def test_invalid_domain(self, sample_item):
        with pytest.raises(InvalidRequestError):
            ReplicationRequest(
                source_domain="invalid_domain",
                target_domain="team",
                purpose="sync",
                items=(sample_item,),
            )

    def test_serialization_roundtrip(self, sample_request):
        d = sample_request.to_dict()
        req2 = ReplicationRequest.from_dict(d)
        assert req2.request_id == sample_request.request_id
        assert req2.items == sample_request.items

    def test_default_ids_generated(self, sample_item):
        req = ReplicationRequest(
            source_domain="personal",
            target_domain="team",
            purpose="sync",
            items=(sample_item,),
        )
        assert req.request_id.startswith("repl_")


# ---------------------------------------------------------------------------
# Tests: ReplicationPolicyRule
# ---------------------------------------------------------------------------


class TestReplicationPolicyRule:
    def test_create_rule(self):
        rule = ReplicationPolicyRule(
            rule_id="r1",
            source_domain="*",
            target_domain="local",
            purpose="backup",
            allowed=True,
        )
        assert rule.source_domain == "*"
        assert rule.enabled is True

    def test_serialization_roundtrip(self, allow_rule):
        d = allow_rule.to_dict()
        rule2 = ReplicationPolicyRule.from_dict(d)
        assert rule2.rule_id == allow_rule.rule_id
        assert rule2.required_capability_id == allow_rule.required_capability_id

    def test_invalid_domain(self):
        with pytest.raises(InvalidRequestError):
            ReplicationPolicyRule(
                rule_id="r1",
                source_domain="invalid",
                target_domain="local",
                purpose="backup",
                allowed=True,
            )

    def test_empty_purpose(self):
        with pytest.raises(ValueError):
            ReplicationPolicyRule(
                rule_id="r1",
                source_domain="*",
                target_domain="local",
                purpose="",
                allowed=True,
            )


# ---------------------------------------------------------------------------
# Tests: MeshReplicationPolicy
# ---------------------------------------------------------------------------


class TestMeshReplicationPolicy:
    def test_add_and_get_rule(self, policy_engine, allow_rule):
        policy_engine.add_rule(allow_rule)
        fetched = policy_engine.get_rule("rule-1")
        assert fetched is not None
        assert fetched.allowed is True

    def test_remove_rule(self, policy_engine, allow_rule):
        policy_engine.add_rule(allow_rule)
        assert policy_engine.remove_rule("rule-1") is True
        assert policy_engine.get_rule("rule-1") is None

    def test_list_rules(self, policy_engine, allow_rule):
        policy_engine.add_rule(allow_rule)
        rules = policy_engine.list_rules()
        assert len(rules) == 1

    def test_list_enabled_only(self, policy_engine, allow_rule):
        rule_disabled = ReplicationPolicyRule(
            rule_id="rule-2",
            source_domain="*",
            target_domain="*",
            purpose="audit",
            allowed=True,
            enabled=False,
        )
        policy_engine.add_rule(allow_rule)
        policy_engine.add_rule(rule_disabled)
        enabled_rules = policy_engine.list_rules(enabled=True)
        assert len(enabled_rules) == 1
        assert enabled_rules[0].rule_id == "rule-1"

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def test_evaluate_allowed(self, policy_engine, allow_rule, sample_request):
        policy_engine.add_rule(allow_rule)
        decision = policy_engine.evaluate(sample_request)
        assert decision.allowed is True
        assert decision.matched_rule_id == "rule-1"

    def test_evaluate_denied_no_rule(self, policy_engine, sample_request):
        # No rule added -> default deny
        decision = policy_engine.evaluate(sample_request)
        assert decision.allowed is False
        assert decision.matched_rule_id is None

    def test_evaluate_denied_wrong_purpose(self, policy_engine, allow_rule, sample_item):
        policy_engine.add_rule(allow_rule)
        req = ReplicationRequest(
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="audit",  # rule is for "backup"
            items=(sample_item,),
        )
        decision = policy_engine.evaluate(req)
        assert decision.allowed is False

    def test_evaluate_denied_missing_capability(self, policy_engine, allow_rule, sample_item):
        policy_engine.add_rule(allow_rule)
        # Request lacks the required capability
        req = ReplicationRequest(
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="backup",
            items=(sample_item,),
            authorization={},  # no capability_id
        )
        decision = policy_engine.evaluate(req)
        assert decision.allowed is False
        assert "capability" in decision.reason.lower()

    def test_evaluate_denied_wildcard_does_not_match_rule_with_specific_domain(self, policy_engine, sample_item):
        # Rule with specific source_domain="personal", request with "local" won't match
        rule = ReplicationPolicyRule(
            rule_id="rule-local",
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="backup",
            allowed=True,
        )
        policy_engine.add_rule(rule)
        req = ReplicationRequest(
            source_domain=DomainType.LOCAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="backup",
            items=(sample_item,),
        )
        decision = policy_engine.evaluate(req)
        assert decision.allowed is False

    def test_evaluate_allowed_with_wildcard_rule(self, policy_engine, sample_item):
        rule = ReplicationPolicyRule(
            rule_id="rule-any",
            source_domain="*",
            target_domain="*",
            purpose="sync",
            allowed=True,
        )
        policy_engine.add_rule(rule)
        req = ReplicationRequest(
            source_domain=DomainType.PUBLIC.value,
            target_domain=DomainType.ENTERPRISE.value,
            purpose="sync",
            items=(sample_item,),
        )
        decision = policy_engine.evaluate(req)
        assert decision.allowed is True

    def test_evaluate_denied_explicit_deny_rule(self, policy_engine, sample_item):
        deny_rule = ReplicationPolicyRule(
            rule_id="deny-1",
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="backup",
            allowed=False,
            priority=1,  # highest
        )
        allow_rule = ReplicationPolicyRule(
            rule_id="allow-1",
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="backup",
            allowed=True,
            priority=10,
        )
        policy_engine.add_rule(deny_rule)
        policy_engine.add_rule(allow_rule)
        req = ReplicationRequest(
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="backup",
            items=(sample_item,),
        )
        decision = policy_engine.evaluate(req)
        assert decision.allowed is False
        assert decision.matched_rule_id == "deny-1"

    def test_evaluate_priority_respected(self, policy_engine, sample_item):
        # Lower priority wins
        rule_low = ReplicationPolicyRule(
            rule_id="low",
            source_domain="*",
            target_domain="*",
            purpose="backup",
            allowed=False,
            priority=1,
        )
        rule_high = ReplicationPolicyRule(
            rule_id="high",
            source_domain="*",
            target_domain="*",
            purpose="backup",
            allowed=True,
            priority=5,
        )
        policy_engine.add_rule(rule_low)
        policy_engine.add_rule(rule_high)
        req = ReplicationRequest(
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="backup",
            items=(sample_item,),
        )
        decision = policy_engine.evaluate(req)
        assert decision.allowed is False  # lowest priority = 1
        assert decision.matched_rule_id == "low"

    # ------------------------------------------------------------------
    # Audit trail
    # ------------------------------------------------------------------

    def test_audit_recording(self, policy_engine, allow_rule, sample_request):
        policy_engine.add_rule(allow_rule)
        decision = policy_engine.evaluate(sample_request)
        history = policy_engine.get_audit_history(request_id=sample_request.request_id)
        assert len(history) == 1
        record = history[0]
        assert record["allowed"] == 1
        assert record["matched_rule_id"] == "rule-1"

    def test_audit_records_denial(self, policy_engine, sample_request):
        decision = policy_engine.evaluate(sample_request)
        history = policy_engine.get_audit_history(request_id=sample_request.request_id)
        assert len(history) == 1
        assert history[0]["allowed"] == 0

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_allow_without_required_authorization_when_rule_none(self, policy_engine, sample_item):
        # Rule without required_capability or proof, and request has no auth -> allowed
        rule = ReplicationPolicyRule(
            rule_id="no-auth",
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="backup",
            allowed=True,
        )
        policy_engine.add_rule(rule)
        req = ReplicationRequest(
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="backup",
            items=(sample_item,),
            authorization={},
        )
        decision = policy_engine.evaluate(req)
        assert decision.allowed is True

    def test_missing_proof_in_authorization(self, policy_engine, sample_item):
        rule = ReplicationPolicyRule(
            rule_id="need-proof",
            source_domain="*",
            target_domain="*",
            purpose="sync",
            allowed=True,
            required_proof_id="ai://proof/hard-proof",
        )
        policy_engine.add_rule(rule)
        req = ReplicationRequest(
            source_domain=DomainType.PERSONAL.value,
            target_domain=DomainType.TEAM.value,
            purpose="sync",
            items=(sample_item,),
            authorization={"capability_id": "ai://capability/other"},
        )
        decision = policy_engine.evaluate(req)
        assert decision.allowed is False
        assert "proof" in decision.reason.lower()


@pytest.mark.parametrize("item_type", sorted(VALID_ITEM_TYPES))
def test_all_valid_item_types(item_type):
    item = ReplicationItem(item_type=item_type, item_ref="ai://capsule/test")
    assert item.item_type == item_type
