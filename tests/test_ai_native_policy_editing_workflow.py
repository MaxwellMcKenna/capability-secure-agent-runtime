"""Tests for the policy editing workflow (DS-347)."""

import pytest
from datetime import datetime, timezone

from agent_environment_lab.ai_native.policy_editing_workflow import (
    PolicyEditWorkflow,
    PolicyEditRequest,
    PolicyRuleStore,
    PolicyRuleVersion,
    InvalidStatusTransitionError,
    AuthorityDeniedError,
    VerificationFailedError,
    RollbackNotPossibleError,
    EditNotFoundError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def wallet():
    return CapabilityWallet(":memory:")


@pytest.fixture
def verifier_mesh():
    mesh = VerifierMesh(":memory:")
    spec = VerifierSpec(
        verifier_id="always-pass",
        name="Always Pass",
        verifier_type="static_check",
        check_data="true",
    )
    mesh.register(spec)
    return mesh


@pytest.fixture
def ledger():
    return CausalLedger(":memory:")


@pytest.fixture
def store():
    """Pre-populated store with an initial rule."""
    st = PolicyRuleStore()
    st._rules["rule-1"] = {"name": "old_name", "domain": "command", "config": {"max_cost": 100}}
    # Initial version 0 (placeholder)
    st._versions.setdefault("rule-1", []).append(
        PolicyRuleVersion(
            rule_id="rule-1",
            version=0,
            rule_data={"name": "old_name", "domain": "command", "config": {"max_cost": 100}},
            created_at="2024-01-01T00:00:00Z",
        )
    )
    return st


@pytest.fixture
def workflow(wallet, verifier_mesh, ledger, store):
    return PolicyEditWorkflow(
        wallet=wallet,
        verifier_mesh=verifier_mesh,
        ledger=ledger,
        rule_store=store,
        consequence_simulator=None,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _issue_grant(wallet, actions):
    grant = wallet.issue_for_intent(
        intent_id="intent-1",
        subject="tester",
        allowed_actions=actions,
        ttl_seconds=3600,
    )
    return grant.grant_id


# ---------------------------------------------------------------------------
# Success path tests
# ---------------------------------------------------------------------------

class TestSuccess:
    def test_create_simulate_approve_apply(self, workflow, wallet):
        gid_approve = _issue_grant(wallet, ["policy_edit:approve", "policy_edit:apply"])
        # Create draft
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={"name": "new_name", "domain": "command", "config": {"max_cost": 200}},
            reason="Increase limit",
        )
        assert edit.status == "draft"

        # Simulate
        sim = workflow.simulate(edit.edit_id)
        assert sim.status == "simulated"
        assert sim.simulation_result is not None

        # Approve
        app = workflow.approve(edit.edit_id, grant_id=gid_approve)
        assert app.status == "approved"

        # Apply
        result = workflow.apply(edit.edit_id, grant_id=gid_approve)
        assert result.status == "applied"
        assert result.applied_version == 1
        # Verify store updated
        rule = workflow._store.get_rule("rule-1")
        assert rule["name"] == "new_name"
        assert rule["config"]["max_cost"] == 200

    def test_rollback_after_apply(self, workflow, wallet, store):
        gid = _issue_grant(wallet, [
            "policy_edit:approve", "policy_edit:apply", "policy_edit:rollback"
        ])
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={"name": "new_name", "domain": "command", "config": {"max_cost": 200}},
            reason="Increase",
        )
        workflow.simulate(edit.edit_id)
        workflow.approve(edit.edit_id, grant_id=gid)
        workflow.apply(edit.edit_id, grant_id=gid)
        assert workflow._store.get_rule("rule-1")["name"] == "new_name"

        # Rollback
        rollback = workflow.rollback(edit.edit_id, grant_id=gid)
        assert rollback.status == "rolled_back"
        # Store should have old name
        rule = workflow._store.get_rule("rule-1")
        assert rule["name"] == "old_name"
        # Version count should be 3: initial 0, edit 1, rollback 2
        versions = workflow._store.get_versions("rule-1")
        assert len(versions) == 3
        assert versions[-1].metadata["reason"] == "rollback"

    def test_serialization_roundtrip(self, workflow):
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={"name": "test"},
            reason="test",
        )
        d = edit.to_dict()
        restored = PolicyEditRequest.from_dict(d)
        assert restored.edit_id == edit.edit_id
        assert restored.reason == edit.reason
        assert restored.status == edit.status


# ---------------------------------------------------------------------------
# Denial / failure tests
# ---------------------------------------------------------------------------

class TestDenial:
    def test_approve_without_correct_grant_fails(self, workflow, wallet):
        gid_wrong = _issue_grant(wallet, ["policy_edit:apply"])  # missing approve
        gid_correct = _issue_grant(wallet, ["policy_edit:approve"])
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={},
            reason="test",
        )
        workflow.simulate(edit.edit_id)
        with pytest.raises(AuthorityDeniedError):
            workflow.approve(edit.edit_id, grant_id=gid_wrong)
        # Should still be simulated
        assert workflow.get_request(edit.edit_id).status == "simulated"

    def test_apply_without_approval_fails(self, workflow, wallet):
        gid = _issue_grant(wallet, ["policy_edit:apply", "policy_edit:approve"])
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={},
            reason="test",
        )
        workflow.simulate(edit.edit_id)
        with pytest.raises(InvalidStatusTransitionError):
            workflow.apply(edit.edit_id, grant_id=gid)

    def test_apply_with_failed_verifier(self, workflow, wallet, verifier_mesh):
        # Register a verifier that always fails
        fail_spec = VerifierSpec(
            verifier_id="always-fail",
            name="Always Fail",
            verifier_type="static_check",
            check_data="",  # empty -> false
        )
        verifier_mesh.register(fail_spec)
        gid = _issue_grant(wallet, ["policy_edit:approve", "policy_edit:apply"])
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={},
            reason="test",
            required_verifiers=["always-fail"],
        )
        workflow.simulate(edit.edit_id)
        workflow.approve(edit.edit_id, grant_id=gid)
        with pytest.raises(VerificationFailedError, match="always-fail"):
            workflow.apply(edit.edit_id, grant_id=gid)

    def test_reject_from_draft(self, workflow, wallet):
        gid = _issue_grant(wallet, ["policy_edit:reject"])
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={},
            reason="test",
        )
        result = workflow.reject(edit.edit_id, grant_id=gid, reason="not needed")
        assert result.status == "rejected"
        assert "rejection_reason" in result.metadata


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_simulate_before_approve_required(self, workflow, wallet):
        # Cannot approve from draft, must simulate first
        gid = _issue_grant(wallet, ["policy_edit:approve"])
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={},
            reason="test",
        )
        with pytest.raises(InvalidStatusTransitionError):
            workflow.approve(edit.edit_id, grant_id=gid)

    def test_rollback_without_previous_version_fails(self, workflow, wallet, store):
        # Remove the initial version to simulate a rule with no history
        store._versions.clear()
        store._rules["rule-1"] = {"name": "only", "domain": "command", "config": {}}
        gid = _issue_grant(wallet, [
            "policy_edit:approve", "policy_edit:apply", "policy_edit:rollback"
        ])
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={"name": "new"},
            reason="test",
        )
        workflow.simulate(edit.edit_id)
        workflow.approve(edit.edit_id, grant_id=gid)
        workflow.apply(edit.edit_id, grant_id=gid)
        # Now we have exactly one version (the one just created).  Rollback
        # requires at least two versions.
        with pytest.raises(RollbackNotPossibleError):
            workflow.rollback(edit.edit_id, grant_id=gid)

    def test_reapply_after_rollback_not_allowed(self, workflow, wallet):
        gid = _issue_grant(wallet, [
            "policy_edit:approve", "policy_edit:apply", "policy_edit:rollback"
        ])
        edit = workflow.create_request(
            rule_id="rule-1",
            new_rule_data={"name": "new"},
            reason="test",
        )
        workflow.simulate(edit.edit_id)
        workflow.approve(edit.edit_id, grant_id=gid)
        workflow.apply(edit.edit_id, grant_id=gid)
        workflow.rollback(edit.edit_id, grant_id=gid)
        # Now status is rolled_back; apply is not a valid transition
        with pytest.raises(InvalidStatusTransitionError):
            workflow.apply(edit.edit_id, grant_id=gid)
