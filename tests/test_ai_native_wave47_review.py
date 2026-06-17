"""Tests verifying the private deployment moat claims from DS-430 Ralph review.

These tests exercise the PrivateDeploymentAcceptanceSuite end-to-end and also
check specific policy-enforcement behaviours that underpin the moat.

All tests are deterministic, use only existing modules, and do not depend on
external services.
"""

from __future__ import annotations

import json
import tempfile
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.private_deployment_acceptance_suite import (
    PrivateDeploymentAcceptanceSuite,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.key_management import KeyManagementStore
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.deployment_backup_policy import (
    BackupPolicy,
    BackupScopeDefinition,
    BackupRetentionPolicy,
    BackupEncryptionPolicy,
    KeyDependency,
    DeploymentBackupPolicyEnforcer,
)
from agent_environment_lab.ai_native.operations_health_dashboard_model import (
    OperationsHealthDashboard,
    CapabilityDeniedError as HealthCapabilityDeniedError,
)
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ledger():
    return CausalLedger(":memory:")


@pytest.fixture
def key_store():
    return KeyManagementStore()


@pytest.fixture
def suite(ledger, key_store):
    return PrivateDeploymentAcceptanceSuite(
        causal_ledger=ledger,
        key_store=key_store,
    )


# ---------------------------------------------------------------------------
# 1. Full acceptance suite passes (moat viability proof)
# ---------------------------------------------------------------------------


def test_full_acceptance_suite_passes(suite: PrivateDeploymentAcceptanceSuite):
    """The complete private deployment acceptance suite should pass,
    demonstrating that all components integrate correctly."""
    result = suite.run_all()
    assert result.all_passed, (
        f"Some checks failed: "
        f"{ {k: v.message for k, v in result.checks.items() if not v.success} }"
    )
    # Every check must succeed
    for check_name, check in result.checks.items():
        assert check.success, f"{check_name} failed: {check.message}"


# ---------------------------------------------------------------------------
# 2. Policy enforcement: backup requires a token (denial case)
# ---------------------------------------------------------------------------


def test_backup_without_token_is_denied():
    """Without a capability grant, a backup operation should be denied."""
    # The operator CLI relies on the daemon's wallet to authorize backups.
    # We test the underlying authorisation logic directly.
    wallet = CapabilityWallet()
    # No intent means no grants — any request should be denied.
    result = wallet.authorize_action(
        grant_id="nonexistent",   # type: ignore
        action=Action(kind="operator.backup", target_id="test"),
        adapter_name="operator_cli",
    )
    assert not result.allowed
    assert "not found" in result.reason.lower() or "denied" in result.reason.lower()


def test_health_snapshot_without_grant_is_denied(ledger: CausalLedger):
    """The health dashboard enforces that a grant_id must be supplied if a wallet is present."""
    wallet = CapabilityWallet()
    dashboard = OperationsHealthDashboard(wallet=wallet, causal_ledger=ledger)
    with pytest.raises(HealthCapabilityDeniedError, match="grant_id is required"):
        dashboard.snapshot()


# ---------------------------------------------------------------------------
# 3. Backup policy enforcement (encryption requirement, key dependency)
# ---------------------------------------------------------------------------


def test_backup_policy_requires_encryption(key_store: KeyManagementStore):
    """A backup policy can require encryption; a request without encryption is denied."""
    policy = BackupPolicy(
        name="encrypted",
        scope=BackupScopeDefinition(name="all"),
        encryption=BackupEncryptionPolicy(required=True, algorithm="HMAC-SHA256"),
    )
    enforcer = DeploymentBackupPolicyEnforcer(policy, key_store=key_store)
    result = enforcer.validate_backup_request(
        requested_scope="all",
        encryption_enabled=False,   # violates policy
    )
    assert not result.allowed
    assert "encryption" in result.reason.lower()


def test_backup_policy_key_dependency_missing(key_store: KeyManagementStore):
    """When a required key is not found, the backup request is denied."""
    policy = BackupPolicy(
        name="keyed",
        key_dependencies=[KeyDependency(key_id="backup-key-missing", purpose="backup_encryption")],
        scope=BackupScopeDefinition(name="all"),
    )
    # The key does not exist in the store
    enforcer = DeploymentBackupPolicyEnforcer(policy, key_store=key_store)
    result = enforcer.validate_backup_request(
        requested_scope="all",
        encryption_enabled=True,
        encryption_algorithm="HMAC-SHA256",
    )
    assert not result.allowed
    assert "missing_keys" in result.details
    assert "backup-key-missing" in result.details["missing_keys"]


# ---------------------------------------------------------------------------
# 4. Update channel rollback integrity
# ---------------------------------------------------------------------------


def test_update_channel_rollback_last_state():
    """After a successful rollback, the update record must be in ROLLED_BACK state."""
    from agent_environment_lab.ai_native.secure_update_channel import (
        UpdateChannel,
        CanaryPolicy,
        generate_update_keypair,
        UpdateState,
    )

    seed, pub = generate_update_keypair()
    channel = UpdateChannel("stable", pub, private_key_seed=seed)
    meta = channel.propose_update("1.0.0", {})
    record = channel.apply_update(meta)
    rolled = channel.rollback(record.record_id)
    assert rolled.state == UpdateState.ROLLED_BACK


def test_apply_update_twice_raises():
    """Applying the same update twice must be rejected."""
    from agent_environment_lab.ai_native.secure_update_channel import (
        UpdateChannel,
        CanaryPolicy,
        generate_update_keypair,
        UpdateAlreadyAppliedError,
    )

    seed, pub = generate_update_keypair()
    channel = UpdateChannel("stable", pub, private_key_seed=seed)
    meta = channel.propose_update("2.0.0", {})
    channel.apply_update(meta)
    with pytest.raises(UpdateAlreadyAppliedError):
        channel.apply_update(meta)


# ---------------------------------------------------------------------------
# 5. Serialisation roundtrip of acceptance suite result
# ---------------------------------------------------------------------------


def test_acceptance_suite_result_serialization(suite: PrivateDeploymentAcceptanceSuite):
    """The aggregated suite result can be serialised to/from a dict without loss."""
    result = suite.run_all()
    data = result.to_dict()
    # Reconstruct
    from agent_environment_lab.ai_native.private_deployment_acceptance_suite import (
        AcceptanceCheckResult,
        AcceptanceSuiteResult,
    )
    reconstructed = AcceptanceSuiteResult(
        suite_id=data["suite_id"],
        checks={
            k: AcceptanceCheckResult(**v) for k, v in data["checks"].items()
        },
        all_passed=data["all_passed"],
    )
    assert reconstructed.suite_id == result.suite_id
    assert reconstructed.all_passed == result.all_passed
    # Check each check name present
    assert set(reconstructed.checks.keys()) == set(result.checks.keys())


# ---------------------------------------------------------------------------
# 6. Edge case: expired mesh invitation is properly rejected
# ---------------------------------------------------------------------------


def test_expired_mesh_invitation_is_rejected():
    """An expired invitation cannot be accepted, safeguarding the mesh."""
    from agent_environment_lab.ai_native.private_mesh_bootstrap import (
        PrivateMeshBootstrap,
        InvitationExpiredError,
    )
    from agent_environment_lab.ai_native.proof_model import create_proof

    mesh = PrivateMeshBootstrap(":memory:")
    zone = mesh.create_trust_zone(name="edge-zone", trust_level="low")
    invitation = mesh.create_invitation(
        inviter_agent_id="inviter",
        invitee_agent_id="peer-expired",
        trust_zone_id=zone.zone_id,
        ttl_seconds=0,   # expires immediately
    )
    import time
    time.sleep(0.1)

    proof = create_proof(claim="identity", metadata={"proof_type": "identity"})
    proof.start_verification()
    proof.mark_passed()

    with pytest.raises(InvitationExpiredError):
        mesh.accept_invitation(invitation.invitation_id, proofs=[proof])


# ---------------------------------------------------------------------------
# 7. Causal ledger records acceptance suite events
# ---------------------------------------------------------------------------


def test_suite_emits_events(ledger: CausalLedger, key_store: KeyManagementStore):
    """Running the acceptance suite populates the causal ledger."""
    suite = PrivateDeploymentAcceptanceSuite(
        causal_ledger=ledger,
        key_store=key_store,
    )
    # Only run a single check to keep it fast
    suite.check_install_profile()
    events = ledger.replay()
    install_events = [
        e for e in events
        if "acceptance_suite.install_profile" in e.event_type
    ]
    assert install_events, "No install_profile event recorded"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
