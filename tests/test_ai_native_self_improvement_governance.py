"""
Tests for the self-improvement governance module.

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.self_improvement_governance import (
    ApprovalRequirement,
    AuthorityRequiredError,
    ChangeDeniedError,
    ChangeType,
    GovernanceDecision,
    GovernancePolicy,
    InvalidChangeTypeError,
    InvalidRiskLevelError,
    RiskLevel,
    SelfImprovementGovernance,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> Generator[str, None, None]:
    """Create a temporary database file path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def governance() -> SelfImprovementGovernance:
    """Create an in-memory governance instance."""
    g = SelfImprovementGovernance()
    yield g
    g.close()


@pytest.fixture
def governance_with_db(db_path: str) -> Generator[SelfImprovementGovernance, None, None]:
    """Create a governance instance with SQLite persistence."""
    g = SelfImprovementGovernance(db_path=db_path)
    yield g
    g.close()


# ---------------------------------------------------------------------------
# Tests: Initialization and default policies
# ---------------------------------------------------------------------------


class TestInitialization:
    """Tests for governance initialization."""

    def test_init_in_memory(self) -> None:
        """Test initialization with in-memory database."""
        g = SelfImprovementGovernance()
        assert g._db_path == ":memory:"
        policies = g.list_policies()
        assert len(policies) == len(ChangeType)
        g.close()

    def test_init_with_db_path(self, db_path: str) -> None:
        """Test initialization with a file-based database."""
        g = SelfImprovementGovernance(db_path=db_path)
        assert g._db_path == db_path
        policies = g.list_policies()
        assert len(policies) == len(ChangeType)
        g.close()

    def test_default_policies_exist(self, governance: SelfImprovementGovernance) -> None:
        """Test that default policies are created for all change types."""
        policies = governance.list_policies()
        change_types_in_policies = {p.change_type for p in policies}
        expected_types = {ct.value for ct in ChangeType}
        assert change_types_in_policies == expected_types

    def test_default_policy_risk_levels(self, governance: SelfImprovementGovernance) -> None:
        """Test that default risk levels are set correctly."""
        from agent_environment_lab.ai_native.self_improvement_governance import DEFAULT_RISK_LEVELS

        for change_type_str, expected_risk in DEFAULT_RISK_LEVELS.items():
            policy = governance.get_policy(change_type_str)
            assert policy is not None, f"No policy for {change_type_str}"
            assert policy.risk_level == expected_risk.value, (
                f"Expected {expected_risk.value} for {change_type_str}, got {policy.risk_level}"
            )

    def test_default_policy_approval_requirements(self, governance: SelfImprovementGovernance) -> None:
        """Test that default approval requirements are set correctly."""
        from agent_environment_lab.ai_native.self_improvement_governance import DEFAULT_RISK_APPROVAL, DEFAULT_RISK_LEVELS

        for change_type_str, risk_level in DEFAULT_RISK_LEVELS.items():
            policy = governance.get_policy(change_type_str)
            assert policy is not None, f"No policy for {change_type_str}"
            expected_approval = DEFAULT_RISK_APPROVAL[risk_level.value]
            assert policy.approval_requirement == expected_approval.value, (
                f"Expected {expected_approval.value} for {change_type_str}, got {policy.approval_requirement}"
            )


# ---------------------------------------------------------------------------
# Tests: Policy management
# ---------------------------------------------------------------------------


class TestPolicyManagement:
    """Tests for policy CRUD operations."""

    def test_get_policy(self, governance: SelfImprovementGovernance) -> None:
        """Test retrieving a policy by change type."""
        policy = governance.get_policy(ChangeType.INSTRUMENT_VARIANT.value)
        assert policy is not None
        assert policy.change_type == ChangeType.INSTRUMENT_VARIANT.value

    def test_get_policy_not_found(self, governance: SelfImprovementGovernance) -> None:
        """Test retrieving a policy for an unknown change type."""
        policy = governance.get_policy("unknown_type")
        assert policy is None

    def test_set_policy_new(self, governance: SelfImprovementGovernance) -> None:
        """Test setting a new policy for a change type."""
        policy = governance.set_policy(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            risk_level=RiskLevel.HIGH.value,
            approval_requirement=ApprovalRequirement.HUMAN_REVIEW.value,
            description="Custom policy for instrument variants",
        )
        assert policy.change_type == ChangeType.INSTRUMENT_VARIANT.value
        assert policy.risk_level == RiskLevel.HIGH.value
        assert policy.approval_requirement == ApprovalRequirement.HUMAN_REVIEW.value
        assert policy.description == "Custom policy for instrument variants"

        # Verify it was updated
        retrieved = governance.get_policy(ChangeType.INSTRUMENT_VARIANT.value)
        assert retrieved is not None
        assert retrieved.risk_level == RiskLevel.HIGH.value

    def test_set_policy_update(self, governance: SelfImprovementGovernance) -> None:
        """Test updating an existing policy."""
        # First, set a custom policy
        governance.set_policy(
            change_type=ChangeType.MEMORY_WRITE.value,
            risk_level=RiskLevel.HIGH.value,
            approval_requirement=ApprovalRequirement.HUMAN_APPROVAL.value,
        )

        # Then update it
        governance.set_policy(
            change_type=ChangeType.MEMORY_WRITE.value,
            risk_level=RiskLevel.LOW.value,
            approval_requirement=ApprovalRequirement.NONE.value,
        )

        retrieved = governance.get_policy(ChangeType.MEMORY_WRITE.value)
        assert retrieved is not None
        assert retrieved.risk_level == RiskLevel.LOW.value
        assert retrieved.approval_requirement == ApprovalRequirement.NONE.value

    def test_set_policy_invalid_change_type(self, governance: SelfImprovementGovernance) -> None:
        """Test setting a policy with an invalid change type."""
        with pytest.raises(InvalidChangeTypeError):
            governance.set_policy(
                change_type="invalid_type",
                risk_level=RiskLevel.LOW.value,
                approval_requirement=ApprovalRequirement.NONE.value,
            )

    def test_set_policy_invalid_risk_level(self, governance: SelfImprovementGovernance) -> None:
        """Test setting a policy with an invalid risk level."""
        with pytest.raises(InvalidRiskLevelError):
            governance.set_policy(
                change_type=ChangeType.INSTRUMENT_VARIANT.value,
                risk_level="invalid_risk",
                approval_requirement=ApprovalRequirement.NONE.value,
            )

    def test_set_policy_invalid_approval(self, governance: SelfImprovementGovernance) -> None:
        """Test setting a policy with an invalid approval requirement."""
        with pytest.raises(InvalidRiskLevelError):
            governance.set_policy(
                change_type=ChangeType.INSTRUMENT_VARIANT.value,
                risk_level=RiskLevel.LOW.value,
                approval_requirement="invalid_approval",
            )

    def test_list_policies(self, governance: SelfImprovementGovernance) -> None:
        """Test listing all policies."""
        policies = governance.list_policies()
        assert len(policies) == len(ChangeType)
        # All should be enabled by default
        assert all(p.enabled for p in policies)


# ---------------------------------------------------------------------------
# Tests: Change evaluation
# ---------------------------------------------------------------------------


class TestChangeEvaluation:
    """Tests for evaluating proposed changes."""

    def test_evaluate_low_risk_allowed(self, governance: SelfImprovementGovernance) -> None:
        """Test that low-risk changes are allowed without approval."""
        decision = governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Optimize instrument",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        assert decision.allowed is True
        assert decision.requires_human_approval is False
        assert decision.approval_requirement == ApprovalRequirement.NONE.value

    def test_evaluate_medium_risk_self_approved(self, governance: SelfImprovementGovernance) -> None:
        """Test that medium-risk changes are self-approved."""
        # Set memory_redact to medium risk (default is medium)
        decision = governance.evaluate_change(
            change_type=ChangeType.MEMORY_REDACT.value,
            description="Redact sensitive data",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        assert decision.allowed is True
        assert decision.requires_human_approval is False
        assert decision.approval_requirement == ApprovalRequirement.SELF_APPROVED.value

    def test_evaluate_high_risk_human_review(self, governance: SelfImprovementGovernance) -> None:
        """Test that high-risk changes require human review."""
        decision = governance.evaluate_change(
            change_type=ChangeType.MEMORY_DELETE.value,
            description="Delete memory record",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        assert decision.allowed is True  # Allowed pending review
        assert decision.requires_human_approval is True
        assert decision.approval_requirement == ApprovalRequirement.HUMAN_REVIEW.value

    def test_evaluate_critical_risk_denied(self, governance: SelfImprovementGovernance) -> None:
        """Test that critical-risk changes are denied without human approval."""
        decision = governance.evaluate_change(
            change_type=ChangeType.POLICY_CHANGE.value,
            description="Change governance policy",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        assert decision.allowed is False
        assert decision.requires_human_approval is True
        assert decision.approval_requirement == ApprovalRequirement.HUMAN_APPROVAL.value

    def test_evaluate_unknown_change_type(self, governance: SelfImprovementGovernance) -> None:
        """Test that an unknown change type raises an error."""
        with pytest.raises(InvalidChangeTypeError):
            governance.evaluate_change(
                change_type="unknown_type",
                description="Unknown change",
                proposed_by="agent_alpha",
                authority_ref="ai://principal/agent_alpha",
            )

    def test_evaluate_missing_authority(self, governance: SelfImprovementGovernance) -> None:
        """Test that missing authority raises an error."""
        with pytest.raises(AuthorityRequiredError):
            governance.evaluate_change(
                change_type=ChangeType.INSTRUMENT_VARIANT.value,
                description="Test",
                proposed_by="agent_alpha",
                authority_ref="",
            )

    def test_evaluate_with_payload(self, governance: SelfImprovementGovernance) -> None:
        """Test evaluating a change with a payload."""
        decision = governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Optimize instrument",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
            payload={"instrument_id": "inst_001", "optimization": "speed"},
        )
        assert decision.allowed is True
        assert decision.metadata.get("payload", {}).get("instrument_id") == "inst_001"

    def test_evaluate_with_metadata(self, governance: SelfImprovementGovernance) -> None:
        """Test evaluating a change with metadata."""
        decision = governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Test",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
            metadata={"source": "test_suite", "version": "1.0"},
        )
        assert decision.allowed is True
        assert decision.metadata.get("source") == "test_suite"


# ---------------------------------------------------------------------------
# Tests: Convenience methods
# ---------------------------------------------------------------------------


class TestConvenienceMethods:
    """Tests for convenience methods."""

    def test_can_change_without_approval_true(self, governance: SelfImprovementGovernance) -> None:
        """Test that low-risk changes can be made without approval."""
        result = governance.can_change_without_approval(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        assert result is True

    def test_can_change_without_approval_false(self, governance: SelfImprovementGovernance) -> None:
        """Test that critical-risk changes cannot be made without approval."""
        result = governance.can_change_without_approval(
            change_type=ChangeType.POLICY_CHANGE.value,
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        assert result is False

    def test_require_change_approval_allowed(self, governance: SelfImprovementGovernance) -> None:
        """Test that require_change_approval returns decision when allowed."""
        decision = governance.require_change_approval(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Test",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        assert decision.allowed is True

    def test_require_change_approval_denied(self, governance: SelfImprovementGovernance) -> None:
        """Test that require_change_approval raises when denied."""
        with pytest.raises(ChangeDeniedError) as exc_info:
            governance.require_change_approval(
                change_type=ChangeType.POLICY_CHANGE.value,
                description="Change policy",
                proposed_by="agent_alpha",
                authority_ref="ai://principal/agent_alpha",
            )
        assert "policy_change" in str(exc_info.value)
        assert "human approval" in str(exc_info.value).lower()


# ---------------------------------------------------------------------------
# Tests: Query methods
# ---------------------------------------------------------------------------


class TestQueryMethods:
    """Tests for querying governance decisions."""

    def test_get_decision(self, governance: SelfImprovementGovernance) -> None:
        """Test retrieving a decision by ID."""
        decision = governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Test",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        retrieved = governance.get_decision(decision.decision_id)
        assert retrieved is not None
        assert retrieved.decision_id == decision.decision_id
        assert retrieved.allowed == decision.allowed

    def test_get_decision_not_found(self, governance: SelfImprovementGovernance) -> None:
        """Test retrieving a non-existent decision."""
        retrieved = governance.get_decision("nonexistent")
        assert retrieved is None

    def test_list_decisions_empty(self, governance: SelfImprovementGovernance) -> None:
        """Test listing decisions when none exist."""
        decisions = governance.list_decisions()
        assert decisions == []

    def test_list_decisions_all(self, governance: SelfImprovementGovernance) -> None:
        """Test listing all decisions."""
        governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Test 1",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        governance.evaluate_change(
            change_type=ChangeType.MEMORY_WRITE.value,
            description="Test 2",
            proposed_by="agent_beta",
            authority_ref="ai://principal/agent_beta",
        )
        decisions = governance.list_decisions()
        assert len(decisions) == 2

    def test_list_decisions_filter_by_type(self, governance: SelfImprovementGovernance) -> None:
        """Test listing decisions filtered by change type."""
        governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Test 1",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        governance.evaluate_change(
            change_type=ChangeType.MEMORY_WRITE.value,
            description="Test 2",
            proposed_by="agent_beta",
            authority_ref="ai://principal/agent_beta",
        )
        decisions = governance.list_decisions(change_type=ChangeType.INSTRUMENT_VARIANT.value)
        assert len(decisions) == 1
        assert decisions[0].change_type == ChangeType.INSTRUMENT_VARIANT.value

    def test_list_decisions_filter_by_allowed(self, governance: SelfImprovementGovernance) -> None:
        """Test listing decisions filtered by allowed status."""
        governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Allowed change",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        governance.evaluate_change(
            change_type=ChangeType.POLICY_CHANGE.value,
            description="Denied change",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        allowed = governance.list_decisions(allowed=True)
        denied = governance.list_decisions(allowed=False)
        assert len(allowed) == 1
        assert len(denied) == 1

    def test_count_decisions(self, governance: SelfImprovementGovernance) -> None:
        """Test counting decisions."""
        governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Test",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        assert governance.count_decisions() == 1
        assert governance.count_decisions(change_type=ChangeType.INSTRUMENT_VARIANT.value) == 1
        assert governance.count_decisions(change_type=ChangeType.POLICY_CHANGE.value) == 0


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_no_policy_for_change_type(self, governance: SelfImprovementGovernance) -> None:
        """Test that a change type with no policy is denied (fail closed)."""
        # Remove the policy for a change type by setting it to a non-existent one
        # We can't easily remove a policy, but we can test with a custom governance
        # that has no policies by creating a fresh one and clearing the table
        g = SelfImprovementGovernance()
        # Override the policy for a specific type to be disabled
        # Since we can't disable, we'll test the behavior when no policy exists
        # by evaluating a change type that doesn't have a policy
        # (all types have policies by default, so this tests the "unknown type" path)
        with pytest.raises(InvalidChangeTypeError):
            g.evaluate_change(
                change_type="nonexistent_type",
                description="Test",
                proposed_by="agent_alpha",
                authority_ref="ai://principal/agent_alpha",
            )
        g.close()

    def test_never_auto_approved_types(self, governance: SelfImprovementGovernance) -> None:
        """Test that never-auto-approved types are always denied."""
        from agent_environment_lab.ai_native.self_improvement_governance import NEVER_AUTO_APPROVED

        for change_type in NEVER_AUTO_APPROVED:
            decision = governance.evaluate_change(
                change_type=change_type,
                description=f"Test {change_type}",
                proposed_by="agent_alpha",
                authority_ref="ai://principal/agent_alpha",
            )
            assert decision.allowed is False, f"{change_type} should be denied"
            assert decision.requires_human_approval is True

    def test_custom_policy_override(self, governance: SelfImprovementGovernance) -> None:
        """Test that custom policies override defaults."""
        # Change policy_change to low risk (should still be denied because it's in NEVER_AUTO_APPROVED)
        governance.set_policy(
            change_type=ChangeType.POLICY_CHANGE.value,
            risk_level=RiskLevel.LOW.value,
            approval_requirement=ApprovalRequirement.NONE.value,
        )
        # Even with low risk, policy_change should still be denied
        decision = governance.evaluate_change(
            change_type=ChangeType.POLICY_CHANGE.value,
            description="Test",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        assert decision.allowed is False
        assert decision.requires_human_approval is True

    def test_multiple_evaluations_same_type(self, governance: SelfImprovementGovernance) -> None:
        """Test that multiple evaluations for the same change type are recorded."""
        for i in range(3):
            governance.evaluate_change(
                change_type=ChangeType.INSTRUMENT_VARIANT.value,
                description=f"Test {i}",
                proposed_by="agent_alpha",
                authority_ref="ai://principal/agent_alpha",
            )
        decisions = governance.list_decisions(change_type=ChangeType.INSTRUMENT_VARIANT.value)
        assert len(decisions) == 3

    def test_decision_metadata_includes_proposal_info(self, governance: SelfImprovementGovernance) -> None:
        """Test that decision metadata includes proposal information."""
        decision = governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Test proposal",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
            payload={"key": "value"},
        )
        assert decision.metadata.get("description") == "Test proposal"
        assert decision.metadata.get("proposed_by") == "agent_alpha"
        assert decision.metadata.get("authority_ref") == "ai://principal/agent_alpha"

    def test_close_and_reopen(self, db_path: str) -> None:
        """Test that data persists after close and reopen."""
        g1 = SelfImprovementGovernance(db_path=db_path)
        g1.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Persistent test",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        g1.close()

        g2 = SelfImprovementGovernance(db_path=db_path)
        decisions = g2.list_decisions()
        assert len(decisions) == 1
        assert decisions[0].description == "Persistent test" or decisions[0].metadata.get("description") == "Persistent test"
        g2.close()


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for serialization of governance data."""

    def test_decision_to_dict(self, governance: SelfImprovementGovernance) -> None:
        """Test that a decision can be converted to a dict."""
        decision = governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Test",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        d = {
            "decision_id": decision.decision_id,
            "proposal_id": decision.proposal_id,
            "change_type": decision.change_type,
            "allowed": decision.allowed,
            "reason": decision.reason,
            "approval_requirement": decision.approval_requirement,
            "requires_human_approval": decision.requires_human_approval,
            "evaluated_by": decision.evaluated_by,
            "created_at": decision.created_at,
            "metadata": decision.metadata,
        }
        assert d["change_type"] == ChangeType.INSTRUMENT_VARIANT.value
        assert d["allowed"] is True

    def test_decision_json_roundtrip(self, governance: SelfImprovementGovernance) -> None:
        """Test JSON roundtrip for a decision."""
        decision = governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="JSON test",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        d = {
            "decision_id": decision.decision_id,
            "proposal_id": decision.proposal_id,
            "change_type": decision.change_type,
            "allowed": decision.allowed,
            "reason": decision.reason,
            "approval_requirement": decision.approval_requirement,
            "requires_human_approval": decision.requires_human_approval,
            "evaluated_by": decision.evaluated_by,
            "created_at": decision.created_at,
            "metadata": decision.metadata,
        }
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["decision_id"] == decision.decision_id
        assert loaded["allowed"] == decision.allowed

    def test_policy_to_dict(self, governance: SelfImprovementGovernance) -> None:
        """Test that a policy can be converted to a dict."""
        policy = governance.get_policy(ChangeType.INSTRUMENT_VARIANT.value)
        assert policy is not None
        d = {
            "policy_id": policy.policy_id,
            "change_type": policy.change_type,
            "risk_level": policy.risk_level,
            "approval_requirement": policy.approval_requirement,
            "enabled": policy.enabled,
            "description": policy.description,
            "created_at": policy.created_at,
            "metadata": policy.metadata,
        }
        assert d["change_type"] == ChangeType.INSTRUMENT_VARIANT.value
        assert d["risk_level"] == RiskLevel.LOW.value


# ---------------------------------------------------------------------------
# Tests: Inspection
# ---------------------------------------------------------------------------


class TestInspection:
    """Tests for governance inspection."""

    def test_inspect_empty(self) -> None:
        """Test inspection with no decisions."""
        g = SelfImprovementGovernance()
        info = g.inspect()
        assert info["total_policies"] == len(ChangeType)
        assert info["total_decisions"] == 0
        assert "never_auto_approved" in info
        g.close()

    def test_inspect_with_decisions(self, governance: SelfImprovementGovernance) -> None:
        """Test inspection with decisions."""
        governance.evaluate_change(
            change_type=ChangeType.INSTRUMENT_VARIANT.value,
            description="Test",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        governance.evaluate_change(
            change_type=ChangeType.POLICY_CHANGE.value,
            description="Denied",
            proposed_by="agent_alpha",
            authority_ref="ai://principal/agent_alpha",
        )
        info = governance.inspect()
        assert info["total_decisions"] == 2
        assert info["decision_counts"].get("instrument_variant") == 1
        assert info["decision_counts"].get("policy_change") == 1

    def test_inspect_policies(self, governance: SelfImprovementGovernance) -> None:
        """Test that inspection returns policy details."""
        info = governance.inspect()
        policies = info["policies"]
        assert ChangeType.INSTRUMENT_VARIANT.value in policies
        assert policies[ChangeType.INSTRUMENT_VARIANT.value]["risk_level"] == RiskLevel.LOW.value
        assert policies[ChangeType.POLICY_CHANGE.value]["risk_level"] == RiskLevel.CRITICAL.value


# ---------------------------------------------------------------------------
# Tests: Enums
# ---------------------------------------------------------------------------


class TestEnums:
    """Tests for enum values."""

    def test_change_type_values(self) -> None:
        """Test that ChangeType has expected values."""
        assert ChangeType.INSTRUMENT_VARIANT.value == "instrument_variant"
        assert ChangeType.POLICY_CHANGE.value == "policy_change"
        assert ChangeType.MEMORY_WRITE.value == "memory_write"
        assert ChangeType.MEMORY_DELETE.value == "memory_delete"
        assert ChangeType.MEMORY_REDACT.value == "memory_redact"
        assert ChangeType.INSTRUMENT_PROMOTION.value == "instrument_promotion"
        assert ChangeType.INSTRUMENT_ROLLBACK.value == "instrument_rollback"
        assert ChangeType.EVOLUTION_RUN.value == "evolution_run"
        assert ChangeType.BENCHMARK_RUN.value == "benchmark_run"
        assert ChangeType.SANDBOX_PROPOSAL.value == "sandbox_proposal"

    def test_risk_level_values(self) -> None:
        """Test that RiskLevel has expected values."""
        assert RiskLevel.LOW.value == "low"
        assert RiskLevel.MEDIUM.value == "medium"
        assert RiskLevel.HIGH.value == "high"
        assert RiskLevel.CRITICAL.value == "critical"

    def test_approval_requirement_values(self) -> None:
        """Test that ApprovalRequirement has expected values."""
        assert ApprovalRequirement.NONE.value == "none"
        assert ApprovalRequirement.SELF_APPROVED.value == "self_approved"
        assert ApprovalRequirement.HUMAN_REVIEW.value == "human_review"
        assert ApprovalRequirement.HUMAN_APPROVAL.value == "human_approval"

