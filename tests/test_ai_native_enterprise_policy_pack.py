"""
Tests for the enterprise policy pack module.

Covers data, approval, routing, and audit policy templates, evaluation,
state transitions, serialization, and edge cases.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.enterprise_policy_pack import (
    VALID_DATA_CLASSIFICATIONS,
    VALID_APPROVAL_TYPES,
    VALID_ROUTING_STRATEGIES,
    VALID_AUDIT_LEVELS,
    VALID_POLICY_STATES,
    UnknownClassificationError,
    UnknownApprovalTypeError,
    UnknownRoutingStrategyError,
    UnknownAuditLevelError,
    UnknownPolicyStateError,
    DataPolicyTemplate,
    ApprovalPolicyTemplate,
    RoutingPolicyTemplate,
    AuditPolicyTemplate,
    EnterprisePolicyPack,
    EnterprisePolicyEngine,
    create_default_enterprise_policy_pack,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def engine() -> EnterprisePolicyEngine:
    """Create an in-memory enterprise policy engine."""
    return EnterprisePolicyEngine(":memory:")


@pytest.fixture
def db_path() -> Path:
    """Create a temporary database file path."""
    with tempfile.NamedTemporaryFile(suffix=".sqlite", delete=False) as f:
        path = Path(f.name)
    yield path
    if path.exists():
        path.unlink()


@pytest.fixture
def file_engine(db_path: Path) -> EnterprisePolicyEngine:
    """Create a file-backed enterprise policy engine."""
    return EnterprisePolicyEngine(str(db_path))


# ---------------------------------------------------------------------------
# Data policy tests
# ---------------------------------------------------------------------------


class TestDataPolicy:
    """Tests for data policy templates."""

    def test_valid_classifications(self) -> None:
        """All valid classifications should be accepted."""
        for classification in VALID_DATA_CLASSIFICATIONS:
            policy = DataPolicyTemplate(
                policy_id=f"dp-{classification}",
                name=f"{classification.title()} Data",
                description=f"Test {classification} policy",
                classification=classification,
            )
            assert policy.classification == classification

    def test_invalid_classification(self) -> None:
        """Invalid classification should raise."""
        with pytest.raises(UnknownClassificationError):
            DataPolicyTemplate(
                policy_id="dp-invalid",
                name="Invalid",
                description="Invalid classification",
                classification="invalid_class",
            )

    def test_invalid_state(self) -> None:
        """Invalid state should raise."""
        with pytest.raises(UnknownPolicyStateError):
            DataPolicyTemplate(
                policy_id="dp-bad-state",
                name="Bad State",
                description="Bad state",
                classification="public",
                state="nonexistent",
            )

    def test_default_values(self) -> None:
        """Default values should be sensible."""
        policy = DataPolicyTemplate(
            policy_id="dp-defaults",
            name="Defaults",
            description="Test defaults",
            classification="internal",
        )
        assert policy.require_encryption is True
        assert policy.require_audit is True
        assert policy.require_approval_for_export is False
        assert policy.max_retention_days == 365
        assert policy.state == "active"

    def test_custom_values(self) -> None:
        """Custom values should be preserved."""
        policy = DataPolicyTemplate(
            policy_id="dp-custom",
            name="Custom",
            description="Custom policy",
            classification="confidential",
            allowed_actions=frozenset({"read"}),
            denied_actions=frozenset({"write", "delete"}),
            require_encryption=True,
            require_audit=True,
            require_approval_for_export=True,
            max_retention_days=90,
            require_masking=True,
            masking_patterns=frozenset({"email", "ssn"}),
            notify_on_access=True,
            notify_on_export=True,
        )
        assert policy.allowed_actions == frozenset({"read"})
        assert policy.denied_actions == frozenset({"write", "delete"})
        assert policy.require_masking is True
        assert policy.masking_patterns == frozenset({"email", "ssn"})
        assert policy.notify_on_access is True


class TestDataPolicyCRUD:
    """Tests for data policy CRUD operations."""

    def test_add_and_get(self, engine: EnterprisePolicyEngine) -> None:
        """Adding and retrieving a data policy should work."""
        policy = engine.add_data_policy(
            name="Test Data Policy",
            classification="confidential",
            description="A test policy",
        )
        assert policy.policy_id is not None
        assert policy.name == "Test Data Policy"
        assert policy.classification == "confidential"

        retrieved = engine.get_data_policy(policy.policy_id)
        assert retrieved is not None
        assert retrieved.policy_id == policy.policy_id
        assert retrieved.name == policy.name
        assert retrieved.classification == policy.classification

    def test_list(self, engine: EnterprisePolicyEngine) -> None:
        """Listing data policies should return all added policies."""
        engine.add_data_policy(name="Policy 1", classification="public")
        engine.add_data_policy(name="Policy 2", classification="internal")
        engine.add_data_policy(name="Policy 3", classification="confidential")

        policies = engine.list_data_policies()
        assert len(policies) == 3

    def test_list_by_state(self, engine: EnterprisePolicyEngine) -> None:
        """Listing by state should filter correctly."""
        engine.add_data_policy(name="Active Policy", classification="public", state="active")
        engine.add_data_policy(name="Draft Policy", classification="internal", state="draft")

        active = engine.list_data_policies(state="active")
        assert len(active) == 1
        assert active[0].name == "Active Policy"

        draft = engine.list_data_policies(state="draft")
        assert len(draft) == 1
        assert draft[0].name == "Draft Policy"

    def test_remove(self, engine: EnterprisePolicyEngine) -> None:
        """Removing a data policy should work."""
        policy = engine.add_data_policy(name="To Remove", classification="public")
        assert engine.get_data_policy(policy.policy_id) is not None

        removed = engine.remove_data_policy(policy.policy_id)
        assert removed is True
        assert engine.get_data_policy(policy.policy_id) is None

    def test_remove_nonexistent(self, engine: EnterprisePolicyEngine) -> None:
        """Removing a nonexistent policy should return False."""
        removed = engine.remove_data_policy("nonexistent")
        assert removed is False


class TestDataPolicyEvaluation:
    """Tests for data policy evaluation."""

    def test_allow_read(self, engine: EnterprisePolicyEngine) -> None:
        """Reading public data should be allowed."""
        policy = engine.add_data_policy(
            name="Public Data",
            classification="public",
            allowed_actions=frozenset({"read", "write"}),
        )
        result = engine.evaluate_data_policy(policy.policy_id, "read")
        assert result.allowed is True
        assert len(result.violations) == 0

    def test_deny_export(self, engine: EnterprisePolicyEngine) -> None:
        """Exporting internal data should be denied."""
        policy = engine.add_data_policy(
            name="Internal Data",
            classification="internal",
            allowed_actions=frozenset({"read", "write"}),
            denied_actions=frozenset({"export"}),
        )
        result = engine.evaluate_data_policy(policy.policy_id, "export")
        assert result.allowed is False
        assert any("denied" in v.lower() for v in result.violations)

    def test_deny_unlisted_action(self, engine: EnterprisePolicyEngine) -> None:
        """Actions not in allowed_actions should be denied."""
        policy = engine.add_data_policy(
            name="Read Only",
            classification="public",
            allowed_actions=frozenset({"read"}),
        )
        result = engine.evaluate_data_policy(policy.policy_id, "write")
        assert result.allowed is False
        assert any("not in allowed" in v.lower() for v in result.violations)

    def test_require_encryption(self, engine: EnterprisePolicyEngine) -> None:
        """Missing encryption should be flagged."""
        policy = engine.add_data_policy(
            name="Encrypted Only",
            classification="confidential",
            require_encryption=True,
        )
        result = engine.evaluate_data_policy(policy.policy_id, "read", has_encryption=False)
        assert result.allowed is False
        assert any("encryption" in v.lower() for v in result.violations)

    def test_blocked_destination(self, engine: EnterprisePolicyEngine) -> None:
        """Blocked destinations should be denied."""
        policy = engine.add_data_policy(
            name="No External",
            classification="internal",
            blocked_destinations=frozenset({"external-server"}),
        )
        result = engine.evaluate_data_policy(policy.policy_id, "read", destination="external-server")
        assert result.allowed is False
        assert any("blocked" in v.lower() for v in result.violations)

    def test_allowed_destination(self, engine: EnterprisePolicyEngine) -> None:
        """Non-allowed destinations should be denied."""
        policy = engine.add_data_policy(
            name="Internal Only",
            classification="confidential",
            allowed_destinations=frozenset({"internal-server"}),
        )
        result = engine.evaluate_data_policy(policy.policy_id, "read", destination="external-server")
        assert result.allowed is False
        assert any("not in allowed" in v.lower() for v in result.violations)

    def test_policy_not_found(self, engine: EnterprisePolicyEngine) -> None:
        """Evaluating a nonexistent policy should return denied."""
        result = engine.evaluate_data_policy("nonexistent", "read")
        assert result.allowed is False
        assert any("not found" in v.lower() for v in result.violations)

    def test_inactive_policy(self, engine: EnterprisePolicyEngine) -> None:
        """Inactive policies should be denied."""
        policy = engine.add_data_policy(
            name="Archived",
            classification="public",
            state="archived",
        )
        result = engine.evaluate_data_policy(policy.policy_id, "read")
        assert result.allowed is False
        assert any("archived" in v.lower() for v in result.violations)

    def test_export_requires_approval(self, engine: EnterprisePolicyEngine) -> None:
        """Export actions should flag requires_approval."""
        policy = engine.add_data_policy(
            name="Export Controlled",
            classification="confidential",
            require_approval_for_export=True,
        )
        result = engine.evaluate_data_policy(policy.policy_id, "export")
        assert result.requires_approval is True

    def test_notify_on_export(self, engine: EnterprisePolicyEngine) -> None:
        """Export actions should flag notify."""
        policy = engine.add_data_policy(
            name="Notify on Export",
            classification="internal",
            notify_on_export=True,
        )
        result = engine.evaluate_data_policy(policy.policy_id, "export")
        assert result.notify is True


# ---------------------------------------------------------------------------
# Approval policy tests
# ---------------------------------------------------------------------------


class TestApprovalPolicy:
    """Tests for approval policy templates."""

    def test_valid_types(self) -> None:
        """All valid approval types should be accepted."""
        for atype in VALID_APPROVAL_TYPES:
            policy = ApprovalPolicyTemplate(
                policy_id=f"ap-{atype}",
                name=f"{atype.title()} Approval",
                description=f"Test {atype} approval",
                approval_type=atype,
            )
            assert policy.approval_type == atype

    def test_invalid_type(self) -> None:
        """Invalid approval type should raise."""
        with pytest.raises(UnknownApprovalTypeError):
            ApprovalPolicyTemplate(
                policy_id="ap-invalid",
                name="Invalid",
                description="Invalid type",
                approval_type="invalid_type",
            )

    def test_default_values(self) -> None:
        """Default values should be sensible."""
        policy = ApprovalPolicyTemplate(
            policy_id="ap-defaults",
            name="Defaults",
            description="Test defaults",
            approval_type="single",
        )
        assert policy.required_approvers == 1
        assert policy.require_justification is True
        assert policy.max_pending_duration_minutes == 10080


class TestApprovalPolicyCRUD:
    """Tests for approval policy CRUD operations."""

    def test_add_and_get(self, engine: EnterprisePolicyEngine) -> None:
        """Adding and retrieving an approval policy should work."""
        policy = engine.add_approval_policy(
            name="Test Approval",
            approval_type="dual",
            description="Dual approval test",
            required_approvers=2,
            approver_roles=frozenset({"manager", "director"}),
        )
        assert policy.policy_id is not None
        assert policy.approval_type == "dual"
        assert policy.required_approvers == 2

        retrieved = engine.get_approval_policy(policy.policy_id)
        assert retrieved is not None
        assert retrieved.policy_id == policy.policy_id
        assert retrieved.approval_type == policy.approval_type

    def test_list(self, engine: EnterprisePolicyEngine) -> None:
        """Listing approval policies should work."""
        engine.add_approval_policy(name="Single", approval_type="single")
        engine.add_approval_policy(name="Dual", approval_type="dual")
        policies = engine.list_approval_policies()
        assert len(policies) == 2

    def test_remove(self, engine: EnterprisePolicyEngine) -> None:
        """Removing an approval policy should work."""
        policy = engine.add_approval_policy(name="To Remove", approval_type="single")
        assert engine.get_approval_policy(policy.policy_id) is not None
        removed = engine.remove_approval_policy(policy.policy_id)
        assert removed is True
        assert engine.get_approval_policy(policy.policy_id) is None


class TestApprovalPolicyEvaluation:
    """Tests for approval policy evaluation."""

    def test_auto_approve(self, engine: EnterprisePolicyEngine) -> None:
        """Auto-approve conditions should be evaluated."""
        policy = engine.add_approval_policy(
            name="Auto Approve",
            approval_type="auto",
            auto_approve_conditions={"risk_level": "low", "amount": 1000},
        )
        result = engine.evaluate_approval_policy(
            policy.policy_id,
            request_value={"risk_level": "low", "amount": 1000},
        )
        assert result.allowed is True
        assert result.auto_approved is True

    def test_auto_approve_mismatch(self, engine: EnterprisePolicyEngine) -> None:
        """Auto-approve should not trigger on mismatch."""
        policy = engine.add_approval_policy(
            name="Auto Approve",
            approval_type="auto",
            auto_approve_conditions={"risk_level": "low"},
        )
        result = engine.evaluate_approval_policy(
            policy.policy_id,
            request_value={"risk_level": "high"},
        )
        assert result.auto_approved is False

    def test_role_check(self, engine: EnterprisePolicyEngine) -> None:
        """Role-based approval should check roles."""
        policy = engine.add_approval_policy(
            name="Manager Only",
            approval_type="single",
            approver_roles=frozenset({"manager", "director"}),
        )
        result = engine.evaluate_approval_policy(
            policy.policy_id,
            requester_role="intern",
        )
        assert result.allowed is False
        assert any("role" in v.lower() for v in result.violations)

    def test_role_allowed(self, engine: EnterprisePolicyEngine) -> None:
        """Matching role should be allowed."""
        policy = engine.add_approval_policy(
            name="Manager Only",
            approval_type="single",
            approver_roles=frozenset({"manager", "director"}),
        )
        result = engine.evaluate_approval_policy(
            policy.policy_id,
            requester_role="manager",
        )
        assert result.allowed is True

    def test_policy_not_found(self, engine: EnterprisePolicyEngine) -> None:
        """Evaluating a nonexistent policy should return denied."""
        result = engine.evaluate_approval_policy("nonexistent", requester_role="manager")
        assert result.allowed is False
        assert any("not found" in v.lower() for v in result.violations)

    def test_escalation_roles(self, engine: EnterprisePolicyEngine) -> None:
        """Escalation roles should be reported."""
        policy = engine.add_approval_policy(
            name="Escalation",
            approval_type="escalation",
            escalation_roles=frozenset({"director", "vp"}),
        )
        result = engine.evaluate_approval_policy(policy.policy_id)
        assert result.requires_escalation is True
        assert "director" in result.escalation_roles


# ---------------------------------------------------------------------------
# Routing policy tests
# ---------------------------------------------------------------------------


class TestRoutingPolicy:
    """Tests for routing policy templates."""

    def test_valid_strategies(self) -> None:
        """All valid routing strategies should be accepted."""
        for strategy in VALID_ROUTING_STRATEGIES:
            policy = RoutingPolicyTemplate(
                policy_id=f"rp-{strategy}",
                name=f"{strategy.title()} Routing",
                description=f"Test {strategy} routing",
                strategy=strategy,
            )
            assert policy.strategy == strategy

    def test_invalid_strategy(self) -> None:
        """Invalid routing strategy should raise."""
        with pytest.raises(UnknownRoutingStrategyError):
            RoutingPolicyTemplate(
                policy_id="rp-invalid",
                name="Invalid",
                description="Invalid strategy",
                strategy="invalid_strategy",
            )

    def test_invalid_fallback(self) -> None:
        """Invalid fallback strategy should raise."""
        with pytest.raises(UnknownRoutingStrategyError):
            RoutingPolicyTemplate(
                policy_id="rp-bad-fallback",
                name="Bad Fallback",
                description="Bad fallback",
                strategy="round_robin",
                fallback_strategy="invalid_fallback",
            )


class TestRoutingPolicyCRUD:
    """Tests for routing policy CRUD operations."""

    def test_add_and_get(self, engine: EnterprisePolicyEngine) -> None:
        """Adding and retrieving a routing policy should work."""
        policy = engine.add_routing_policy(
            name="Test Routing",
            strategy="round_robin",
            description="Round robin test",
            target_pools=frozenset({"pool-a", "pool-b"}),
        )
        assert policy.policy_id is not None
        assert policy.strategy == "round_robin"
        assert "pool-a" in policy.target_pools

        retrieved = engine.get_routing_policy(policy.policy_id)
        assert retrieved is not None
        assert retrieved.policy_id == policy.policy_id
        assert retrieved.strategy == policy.strategy

    def test_list(self, engine: EnterprisePolicyEngine) -> None:
        """Listing routing policies should work."""
        engine.add_routing_policy(name="Round Robin", strategy="round_robin")
        engine.add_routing_policy(name="Capability", strategy="capability_match")
        policies = engine.list_routing_policies()
        assert len(policies) == 2

    def test_remove(self, engine: EnterprisePolicyEngine) -> None:
        """Removing a routing policy should work."""
        policy = engine.add_routing_policy(name="To Remove", strategy="random")
        assert engine.get_routing_policy(policy.policy_id) is not None
        removed = engine.remove_routing_policy(policy.policy_id)
        assert removed is True
        assert engine.get_routing_policy(policy.policy_id) is None


class TestRoutingPolicyEvaluation:
    """Tests for routing policy evaluation."""

    def test_allow_matching_domain(self, engine: EnterprisePolicyEngine) -> None:
        """Matching source domain should be allowed."""
        policy = engine.add_routing_policy(
            name="Support Routing",
            strategy="round_robin",
            source_domains=frozenset({"support", "general"}),
        )
        result = engine.evaluate_routing_policy(policy.policy_id, source_domain="support")
        assert result.allowed is True

    def test_deny_nonmatching_domain(self, engine: EnterprisePolicyEngine) -> None:
        """Non-matching source domain should be denied."""
        policy = engine.add_routing_policy(
            name="Support Only",
            strategy="round_robin",
            source_domains=frozenset({"support"}),
        )
        result = engine.evaluate_routing_policy(policy.policy_id, source_domain="engineering")
        assert result.allowed is False
        assert any("domain" in v.lower() for v in result.violations)

    def test_missing_capabilities(self, engine: EnterprisePolicyEngine) -> None:
        """Missing required capabilities should be denied."""
        policy = engine.add_routing_policy(
            name="Expert Only",
            strategy="capability_match",
            capability_requirements=frozenset({"analyze", "resolve"}),
        )
        result = engine.evaluate_routing_policy(
            policy.policy_id,
            required_capabilities=frozenset({"analyze"}),
        )
        assert result.allowed is False
        assert any("capabilities" in v.lower() for v in result.violations)

    def test_all_capabilities_present(self, engine: EnterprisePolicyEngine) -> None:
        """All required capabilities should be allowed."""
        policy = engine.add_routing_policy(
            name="Expert Only",
            strategy="capability_match",
            capability_requirements=frozenset({"analyze", "resolve"}),
        )
        result = engine.evaluate_routing_policy(
            policy.policy_id,
            required_capabilities=frozenset({"analyze", "resolve", "report"}),
        )
        assert result.allowed is True

    def test_target_pool_selection(self, engine: EnterprisePolicyEngine) -> None:
        """Target pool should be selected from available pools."""
        policy = engine.add_routing_policy(
            name="Pooled Routing",
            strategy="round_robin",
            target_pools=frozenset({"team-a", "team-b"}),
        )
        result = engine.evaluate_routing_policy(policy.policy_id)
        assert result.target_pool in ("team-a", "team-b")

    def test_human_approval_flag(self, engine: EnterprisePolicyEngine) -> None:
        """Human approval requirement should be reported."""
        policy = engine.add_routing_policy(
            name="Requires Approval",
            strategy="reputation_weighted",
            require_human_approval=True,
        )
        result = engine.evaluate_routing_policy(policy.policy_id)
        assert result.requires_human_approval is True

    def test_policy_not_found(self, engine: EnterprisePolicyEngine) -> None:
        """Evaluating a nonexistent policy should return denied."""
        result = engine.evaluate_routing_policy("nonexistent")
        assert result.allowed is False
        assert any("not found" in v.lower() for v in result.violations)


# ---------------------------------------------------------------------------
# Audit policy tests
# ---------------------------------------------------------------------------


class TestAuditPolicy:
    """Tests for audit policy templates."""

    def test_valid_levels(self) -> None:
        """All valid audit levels should be accepted."""
        for level in VALID_AUDIT_LEVELS:
            policy = AuditPolicyTemplate(
                policy_id=f"aud-{level}",
                name=f"{level.title()} Audit",
                description=f"Test {level} audit",
                audit_level=level,
            )
            assert policy.audit_level == level

    def test_invalid_level(self) -> None:
        """Invalid audit level should raise."""
        with pytest.raises(UnknownAuditLevelError):
            AuditPolicyTemplate(
                policy_id="aud-invalid",
                name="Invalid",
                description="Invalid level",
                audit_level="invalid_level",
            )


class TestAuditPolicyCRUD:
    """Tests for audit policy CRUD operations."""

    def test_add_and_get(self, engine: EnterprisePolicyEngine) -> None:
        """Adding and retrieving an audit policy should work."""
        policy = engine.add_audit_policy(
            name="Test Audit",
            audit_level="full",
            description="Full audit test",
            tracked_actions=frozenset({"create", "delete"}),
        )
        assert policy.policy_id is not None
        assert policy.audit_level == "full"
        assert "create" in policy.tracked_actions

        retrieved = engine.get_audit_policy(policy.policy_id)
        assert retrieved is not None
        assert retrieved.policy_id == policy.policy_id
        assert retrieved.audit_level == policy.audit_level

    def test_list(self, engine: EnterprisePolicyEngine) -> None:
        """Listing audit policies should work."""
        engine.add_audit_policy(name="Full", audit_level="full")
        engine.add_audit_policy(name="Metadata", audit_level="metadata")
        policies = engine.list_audit_policies()
        assert len(policies) == 2

    def test_remove(self, engine: EnterprisePolicyEngine) -> None:
        """Removing an audit policy should work."""
        policy = engine.add_audit_policy(name="To Remove", audit_level="none")
        assert engine.get_audit_policy(policy.policy_id) is not None
        removed = engine.remove_audit_policy(policy.policy_id)
        assert removed is True
        assert engine.get_audit_policy(policy.policy_id) is None


class TestAuditPolicyEvaluation:
    """Tests for audit policy evaluation."""

    def test_tracked_action(self, engine: EnterprisePolicyEngine) -> None:
        """Tracked actions should be allowed."""
        policy = engine.add_audit_policy(
            name="Track Creates",
            audit_level="full",
            tracked_actions=frozenset({"create", "delete"}),
        )
        result = engine.evaluate_audit_policy(policy.policy_id, "create")
        assert result.allowed is True

    def test_untracked_action(self, engine: EnterprisePolicyEngine) -> None:
        """Untracked actions should be denied."""
        policy = engine.add_audit_policy(
            name="Track Creates Only",
            audit_level="full",
            tracked_actions=frozenset({"create"}),
        )
        result = engine.evaluate_audit_policy(policy.policy_id, "read")
        assert result.allowed is False
        assert any("not in tracked" in v.lower() for v in result.violations)

    def test_tracked_domain(self, engine: EnterprisePolicyEngine) -> None:
        """Tracked domains should be allowed."""
        policy = engine.add_audit_policy(
            name="Security Domain",
            audit_level="full",
            tracked_domains=frozenset({"security"}),
        )
        result = engine.evaluate_audit_policy(policy.policy_id, "create", domain="security")
        assert result.allowed is True

    def test_untracked_domain(self, engine: EnterprisePolicyEngine) -> None:
        """Untracked domains should be denied."""
        policy = engine.add_audit_policy(
            name="Security Only",
            audit_level="full",
            tracked_domains=frozenset({"security"}),
        )
        result = engine.evaluate_audit_policy(policy.policy_id, "create", domain="support")
        assert result.allowed is False
        assert any("domain" in v.lower() for v in result.violations)

    def test_requires_logging(self, engine: EnterprisePolicyEngine) -> None:
        """Full audit level should require logging."""
        policy = engine.add_audit_policy(name="Full Audit", audit_level="full")
        result = engine.evaluate_audit_policy(policy.policy_id, "create")
        assert result.requires_logging is True

    def test_no_logging_for_none(self, engine: EnterprisePolicyEngine) -> None:
        """None audit level should not require logging."""
        policy = engine.add_audit_policy(name="No Audit", audit_level="none")
        result = engine.evaluate_audit_policy(policy.policy_id, "create")
        assert result.requires_logging is False

    def test_alert_on_anomaly(self, engine: EnterprisePolicyEngine) -> None:
        """Alert on anomaly should be reported."""
        policy = engine.add_audit_policy(
            name="Anomaly Alert",
            audit_level="realtime",
            alert_on_anomaly=True,
            anomaly_threshold=0.5,
        )
        result = engine.evaluate_audit_policy(policy.policy_id, "create")
        assert result.requires_alert is True

    def test_policy_not_found(self, engine: EnterprisePolicyEngine) -> None:
        """Evaluating a nonexistent policy should return denied."""
        result = engine.evaluate_audit_policy("nonexistent", "create")
        assert result.allowed is False
        assert any("not found" in v.lower() for v in result.violations)


# ---------------------------------------------------------------------------
# Policy pack tests
# ---------------------------------------------------------------------------


class TestPolicyPack:
    """Tests for enterprise policy packs."""

    def test_create_pack(self, engine: EnterprisePolicyEngine) -> None:
        """Creating a policy pack should work."""
        dp = engine.add_data_policy(name="Data", classification="public")
        ap = engine.add_approval_policy(name="Approval", approval_type="single")
        rp = engine.add_routing_policy(name="Routing", strategy="round_robin")
        aud = engine.add_audit_policy(name="Audit", audit_level="full")

        pack = engine.create_pack(
            name="Test Pack",
            description="A test pack",
            data_policy_ids=[dp.policy_id],
            approval_policy_ids=[ap.policy_id],
            routing_policy_ids=[rp.policy_id],
            audit_policy_ids=[aud.policy_id],
        )
        assert pack.pack_id is not None
        assert pack.name == "Test Pack"
        assert len(pack.data_policies) == 1
        assert len(pack.approval_policies) == 1
        assert len(pack.routing_policies) == 1
        assert len(pack.audit_policies) == 1

    def test_get_pack(self, engine: EnterprisePolicyEngine) -> None:
        """Retrieving a policy pack should work."""
        dp = engine.add_data_policy(name="Data", classification="public")
        pack = engine.create_pack(
            name="Get Test",
            data_policy_ids=[dp.policy_id],
        )
        retrieved = engine.get_pack(pack.pack_id)
        assert retrieved is not None
        assert retrieved.pack_id == pack.pack_id
        assert retrieved.name == "Get Test"

    def test_list_packs(self, engine: EnterprisePolicyEngine) -> None:
        """Listing policy packs should work."""
        engine.create_pack(name="Pack 1")
        engine.create_pack(name="Pack 2")
        packs = engine.list_packs()
        assert len(packs) == 2

    def test_remove_pack(self, engine: EnterprisePolicyEngine) -> None:
        """Removing a policy pack should work."""
        pack = engine.create_pack(name="To Remove")
        assert engine.get_pack(pack.pack_id) is not None
        removed = engine.remove_pack(pack.pack_id)
        assert removed is True
        assert engine.get_pack(pack.pack_id) is None

    def test_pack_with_nonexistent_policies(self, engine: EnterprisePolicyEngine) -> None:
        """Creating a pack with nonexistent policy IDs should skip them."""
        pack = engine.create_pack(
            name="Partial Pack",
            data_policy_ids=["nonexistent-dp"],
            approval_policy_ids=["nonexistent-ap"],
        )
        assert len(pack.data_policies) == 0
        assert len(pack.approval_policies) == 0


# ---------------------------------------------------------------------------
# Default pack tests
# ---------------------------------------------------------------------------


class TestDefaultPack:
    """Tests for the default enterprise policy pack."""

    def test_create_default_pack(self, engine: EnterprisePolicyEngine) -> None:
        """Creating the default pack should work."""
        pack = create_default_enterprise_policy_pack(engine)
        assert pack is not None
        assert pack.name == "Default Enterprise Policy Pack"
        assert len(pack.data_policies) == 5  # public, internal, confidential, restricted, critical
        assert len(pack.approval_policies) == 5  # single, dual, escalation, committee, auto
        assert len(pack.routing_policies) == 4  # round_robin, capability, reputation, cost
        assert len(pack.audit_policies) == 3  # full, metadata, realtime

    def test_default_pack_can_be_retrieved(self, engine: EnterprisePolicyEngine) -> None:
        """The default pack should be retrievable."""
        pack = create_default_enterprise_policy_pack(engine)
        retrieved = engine.get_pack(pack.pack_id)
        assert retrieved is not None
        assert retrieved.pack_id == pack.pack_id

    def test_default_pack_policies_are_active(self, engine: EnterprisePolicyEngine) -> None:
        """All policies in the default pack should be active."""
        pack = create_default_enterprise_policy_pack(engine)
        for policy in pack.data_policies:
            assert policy.state == "active"
        for policy in pack.approval_policies:
            assert policy.state == "active"
        for policy in pack.routing_policies:
            assert policy.state == "active"
        for policy in pack.audit_policies:
            assert policy.state == "active"

    def test_default_pack_evaluations(self, engine: EnterprisePolicyEngine) -> None:
        """Default pack policies should evaluate correctly."""
        pack = create_default_enterprise_policy_pack(engine)

        # Public data: read should be allowed
        public_dp = [p for p in pack.data_policies if p.classification == "public"][0]
        result = engine.evaluate_data_policy(public_dp.policy_id, "read")
        assert result.allowed is True

        # Confidential data: export should be denied
        confidential_dp = [p for p in pack.data_policies if p.classification == "confidential"][0]
        result = engine.evaluate_data_policy(confidential_dp.policy_id, "export")
        assert result.allowed is False

        # Auto approval: low risk should auto-approve
        auto_ap = [p for p in pack.approval_policies if p.approval_type == "auto"][0]
        result = engine.evaluate_approval_policy(
            auto_ap.policy_id,
            request_value={"risk_level": "low", "amount": 1000},
        )
        assert result.auto_approved is True


# ---------------------------------------------------------------------------
# State transition tests
# ---------------------------------------------------------------------------


class TestStateTransitions:
    """Tests for policy state transition recording."""

    def test_data_policy_transition(self, engine: EnterprisePolicyEngine) -> None:
        """Data policy evaluations should record transitions."""
        policy = engine.add_data_policy(name="Test", classification="public")
        engine.evaluate_data_policy(policy.policy_id, "read", actor="test-user")

        transitions = engine.get_transitions(policy_type="data")
        assert len(transitions) == 1
        assert transitions[0].policy_id == policy.policy_id
        assert transitions[0].action == "read"
        assert transitions[0].actor == "test-user"
        assert transitions[0].allowed is True

    def test_approval_policy_transition(self, engine: EnterprisePolicyEngine) -> None:
        """Approval policy evaluations should record transitions."""
        policy = engine.add_approval_policy(name="Test", approval_type="single")
        engine.evaluate_approval_policy(policy.policy_id, actor="approver-1")

        transitions = engine.get_transitions(policy_type="approval")
        assert len(transitions) == 1
        assert transitions[0].policy_id == policy.policy_id
        assert transitions[0].actor == "approver-1"

    def test_routing_policy_transition(self, engine: EnterprisePolicyEngine) -> None:
        """Routing policy evaluations should record transitions."""
        policy = engine.add_routing_policy(name="Test", strategy="round_robin")
        engine.evaluate_routing_policy(policy.policy_id, actor="router-1")

        transitions = engine.get_transitions(policy_type="routing")
        assert len(transitions) == 1
        assert transitions[0].policy_id == policy.policy_id
        assert transitions[0].actor == "router-1"

    def test_audit_policy_transition(self, engine: EnterprisePolicyEngine) -> None:
        """Audit policy evaluations should record transitions."""
        policy = engine.add_audit_policy(name="Test", audit_level="full")
        engine.evaluate_audit_policy(policy.policy_id, "create", actor="auditor-1")

        transitions = engine.get_transitions(policy_type="audit")
        assert len(transitions) == 1
        assert transitions[0].policy_id == policy.policy_id
        assert transitions[0].actor == "auditor-1"

    def test_transition_filter_by_policy_id(self, engine: EnterprisePolicyEngine) -> None:
        """Transitions should be filterable by policy_id."""
        p1 = engine.add_data_policy(name="P1", classification="public")
        p2 = engine.add_data_policy(name="P2", classification="internal")

        engine.evaluate_data_policy(p1.policy_id, "read")
        engine.evaluate_data_policy(p2.policy_id, "read")

        transitions = engine.get_transitions(policy_id=p1.policy_id)
        assert len(transitions) == 1
        assert transitions[0].policy_id == p1.policy_id

    def test_transition_filter_by_actor(self, engine: EnterprisePolicyEngine) -> None:
        """Transitions should be filterable by actor."""
        policy = engine.add_data_policy(name="Test", classification="public")
        engine.evaluate_data_policy(policy.policy_id, "read", actor="alice")
        engine.evaluate_data_policy(policy.policy_id, "write", actor="bob")

        transitions = engine.get_transitions(actor="alice")
        assert len(transitions) == 1
        assert transitions[0].actor == "alice"

    def test_transition_before_after_state(self, engine: EnterprisePolicyEngine) -> None:
        """Transitions should record before and after state."""
        policy = engine.add_data_policy(
            name="Test",
            classification="confidential",
            denied_actions=frozenset({"export"}),
        )
        result = engine.evaluate_data_policy(policy.policy_id, "export", actor="tester")

        transitions = engine.get_transitions()
        assert len(transitions) == 1
        t = transitions[0]
        assert "classification" in t.before_state
        assert t.before_state["classification"] == "confidential"
        assert "allowed" in t.after_state
        assert t.after_state["allowed"] is False
        assert t.allowed is False


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for policy serialization."""

    def test_data_policy_to_dict(self) -> None:
        """DataPolicyTemplate should be serializable."""
        policy = DataPolicyTemplate(
            policy_id="dp-test",
            name="Test",
            description="Test policy",
            classification="confidential",
            allowed_actions=frozenset({"read"}),
            denied_actions=frozenset({"write"}),
            require_encryption=True,
            require_audit=True,
            require_approval_for_export=True,
            max_retention_days=90,
            require_masking=True,
            masking_patterns=frozenset({"email"}),
            notify_on_access=True,
            notify_on_export=True,
        )
        d = {
            "policy_id": policy.policy_id,
            "name": policy.name,
            "description": policy.description,
            "classification": policy.classification,
            "allowed_actions": sorted(policy.allowed_actions),
            "denied_actions": sorted(policy.denied_actions),
            "require_encryption": policy.require_encryption,
            "require_audit": policy.require_audit,
            "require_approval_for_export": policy.require_approval_for_export,
            "max_retention_days": policy.max_retention_days,
            "require_masking": policy.require_masking,
            "masking_patterns": sorted(policy.masking_patterns),
            "notify_on_access": policy.notify_on_access,
            "notify_on_export": policy.notify_on_export,
            "state": policy.state,
        }
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["classification"] == "confidential"
        assert loaded["require_encryption"] is True
        assert loaded["max_retention_days"] == 90

    def test_approval_policy_to_dict(self) -> None:
        """ApprovalPolicyTemplate should be serializable."""
        policy = ApprovalPolicyTemplate(
            policy_id="ap-test",
            name="Test Approval",
            description="Test",
            approval_type="dual",
            required_approvers=2,
            approver_roles=frozenset({"manager", "director"}),
            escalation_roles=frozenset({"vp"}),
            escalation_timeout_minutes=1440,
            auto_approve_conditions={"risk_level": "low"},
            require_justification=True,
            require_evidence=True,
            max_pending_duration_minutes=10080,
        )
        d = {
            "policy_id": policy.policy_id,
            "name": policy.name,
            "description": policy.description,
            "approval_type": policy.approval_type,
            "required_approvers": policy.required_approvers,
            "approver_roles": sorted(policy.approver_roles),
            "escalation_roles": sorted(policy.escalation_roles),
            "escalation_timeout_minutes": policy.escalation_timeout_minutes,
            "auto_approve_conditions": policy.auto_approve_conditions,
            "require_justification": policy.require_justification,
            "require_evidence": policy.require_evidence,
            "max_pending_duration_minutes": policy.max_pending_duration_minutes,
            "state": policy.state,
        }
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["approval_type"] == "dual"
        assert loaded["required_approvers"] == 2

    def test_routing_policy_to_dict(self) -> None:
        """RoutingPolicyTemplate should be serializable."""
        policy = RoutingPolicyTemplate(
            policy_id="rp-test",
            name="Test Routing",
            description="Test",
            strategy="capability_match",
            source_domains=frozenset({"support"}),
            target_pools=frozenset({"team-a"}),
            capability_requirements=frozenset({"respond"}),
            min_reputation=0.5,
            max_cost=100.0,
            require_human_approval=False,
            require_audit=True,
            max_queue_depth=50,
            timeout_seconds=120,
            fallback_strategy="random",
        )
        d = {
            "policy_id": policy.policy_id,
            "name": policy.name,
            "description": policy.description,
            "strategy": policy.strategy,
            "source_domains": sorted(policy.source_domains),
            "target_pools": sorted(policy.target_pools),
            "capability_requirements": sorted(policy.capability_requirements),
            "min_reputation": policy.min_reputation,
            "max_cost": policy.max_cost,
            "require_human_approval": policy.require_human_approval,
            "require_audit": policy.require_audit,
            "max_queue_depth": policy.max_queue_depth,
            "timeout_seconds": policy.timeout_seconds,
            "fallback_strategy": policy.fallback_strategy,
            "state": policy.state,
        }
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["strategy"] == "capability_match"
        assert loaded["min_reputation"] == 0.5

    def test_audit_policy_to_dict(self) -> None:
        """AuditPolicyTemplate should be serializable."""
        policy = AuditPolicyTemplate(
            policy_id="aud-test",
            name="Test Audit",
            description="Test",
            audit_level="realtime",
            tracked_actions=frozenset({"create", "delete"}),
            tracked_domains=frozenset({"security"}),
            retention_days=730,
            require_checksum=True,
            require_actor_identity=True,
            require_timestamp=True,
            require_evidence=True,
            alert_on_anomaly=True,
            anomaly_threshold=0.5,
            notify_on_violation=True,
            notify_roles=frozenset({"security-team"}),
        )
        d = {
            "policy_id": policy.policy_id,
            "name": policy.name,
            "description": policy.description,
            "audit_level": policy.audit_level,
            "tracked_actions": sorted(policy.tracked_actions),
            "tracked_domains": sorted(policy.tracked_domains),
            "retention_days": policy.retention_days,
            "require_checksum": policy.require_checksum,
            "require_actor_identity": policy.require_actor_identity,
            "require_timestamp": policy.require_timestamp,
            "require_evidence": policy.require_evidence,
            "alert_on_anomaly": policy.alert_on_anomaly,
            "anomaly_threshold": policy.anomaly_threshold,
            "notify_on_violation": policy.notify_on_violation,
            "notify_roles": sorted(policy.notify_roles),
            "state": policy.state,
        }
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["audit_level"] == "realtime"
        assert loaded["retention_days"] == 730


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_pack(self, engine: EnterprisePolicyEngine) -> None:
        """Creating a pack with no policies should work."""
        pack = engine.create_pack(name="Empty Pack")
        assert len(pack.data_policies) == 0
        assert len(pack.approval_policies) == 0
        assert len(pack.routing_policies) == 0
        assert len(pack.audit_policies) == 0

    def test_duplicate_policy_ids(self, engine: EnterprisePolicyEngine) -> None:
        """Adding a policy with a duplicate ID should overwrite."""
        dp1 = engine.add_data_policy(name="Original", classification="public", policy_id="dup-id")
        dp2 = engine.add_data_policy(name="Override", classification="internal", policy_id="dup-id")
        assert dp1.policy_id == dp2.policy_id
        retrieved = engine.get_data_policy("dup-id")
        assert retrieved is not None
        assert retrieved.name == "Override"

    def test_large_number_of_policies(self, engine: EnterprisePolicyEngine) -> None:
        """Adding many policies should work."""
        for i in range(100):
            engine.add_data_policy(name=f"Policy {i}", classification="public")
        policies = engine.list_data_policies()
        assert len(policies) == 100

    def test_transition_limit(self, engine: EnterprisePolicyEngine) -> None:
        """Transition retrieval should respect limit."""
        policy = engine.add_data_policy(name="Test", classification="public")
        for i in range(10):
            engine.evaluate_data_policy(policy.policy_id, "read", actor=f"user-{i}")

        transitions = engine.get_transitions(limit=5)
        assert len(transitions) == 5

    def test_file_backed_engine(self, db_path: Path) -> None:
        """File-backed engine should persist data."""
        engine1 = EnterprisePolicyEngine(str(db_path))
        dp = engine1.add_data_policy(name="Persisted", classification="public")
        engine1.close()

        engine2 = EnterprisePolicyEngine(str(db_path))
        retrieved = engine2.get_data_policy(dp.policy_id)
        assert retrieved is not None
        assert retrieved.name == "Persisted"
        engine2.close()

    def test_evaluate_with_metadata(self, engine: EnterprisePolicyEngine) -> None:
        """Evaluation metadata should be recorded in transitions."""
        policy = engine.add_data_policy(name="Test", classification="public")
        engine.evaluate_data_policy(
            policy.policy_id,
            "read",
            actor="tester",
            target="/some/data",
            metadata={"request_id": "req-123", "source": "test"},
        )
        transitions = engine.get_transitions()
        assert len(transitions) == 1
        assert transitions[0].metadata.get("request_id") == "req-123"
        assert transitions[0].metadata.get("source") == "test"

    def test_all_policy_types_invalid_state(self) -> None:
        """All policy types should reject invalid states."""
        with pytest.raises(UnknownPolicyStateError):
            DataPolicyTemplate(
                policy_id="dp-bad",
                name="Bad",
                description="Bad",
                classification="public",
                state="invalid",
            )
        with pytest.raises(UnknownPolicyStateError):
            ApprovalPolicyTemplate(
                policy_id="ap-bad",
                name="Bad",
                description="Bad",
                approval_type="single",
                state="invalid",
            )
        with pytest.raises(UnknownPolicyStateError):
            RoutingPolicyTemplate(
                policy_id="rp-bad",
                name="Bad",
                description="Bad",
                strategy="round_robin",
                state="invalid",
            )
        with pytest.raises(UnknownPolicyStateError):
            AuditPolicyTemplate(
                policy_id="aud-bad",
                name="Bad",
                description="Bad",
                audit_level="full",
                state="invalid",
            )
        with pytest.raises(UnknownPolicyStateError):
            EnterprisePolicyPack(
                pack_id="pack-bad",
                name="Bad",
                description="Bad",
                state="invalid",
            )
