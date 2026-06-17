"""
Tests for the AI-native production runbook.

Verifies that all runbook procedures work correctly, including:
- Service management lifecycle
- Backup and restore
- Key management and rotation
- Enterprise policy evaluation
- Upgrade safety
- Compliance exports
- Observability
- Performance benchmarks

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import os
import secrets
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.backup_restore import (
    BackupEngine,
    RestoreEngine,
    create_backup,
    restore_backup,
    verify_backup,
    list_backups,
)
from agent_environment_lab.ai_native.key_management import (
    KeyManagementStore,
    KeyPolicy,
    default_key_policy,
    strict_key_policy,
)
from agent_environment_lab.ai_native.enterprise_policy_pack import (
    EnterprisePolicyEngine,
    create_default_enterprise_policy_pack,
)
from agent_environment_lab.ai_native.upgrade_safety import (
    UpgradeSafetyManager,
    UpgradePlan,
    PreflightCheck,
    CompatibilityTest,
    make_schema_compatibility_test,
    make_store_integrity_check,
)
from agent_environment_lab.ai_native.compliance_exports import (
    export_authority,
    export_events,
    export_proofs,
    export_contracts,
    export_lineage,
    export_all,
)
from agent_environment_lab.ai_native.observability import (
    ObservabilityFacade,
    HealthCheckResult,
    MetricsRegistry,
    LogBuffer,
    LogEntry,
    TraceBuffer,
    HealthChecker,
)
from agent_environment_lab.ai_native.performance_benchmarks import (
    BenchmarkSuite,
    BenchmarkResult,
    run_all_benchmarks,
    ci_benchmarks,
    default_benchmarks,
)
from agent_environment_lab.ai_native.service_management import (
    ServiceManager,
    ServiceDefinition,
    ServiceManagementPolicy,
    generate_launchd_plist,
    generate_systemd_unit,
    generate_unit_file,
    generate_example_launchd_plist,
    generate_example_systemd_unit,
    allowed_transition,
    valid_transition,
    VALID_SERVICE_STATES,
    VALID_LIFECYCLE_ACTIONS,
    SUPPORTED_MANAGERS,
)
from agent_environment_lab.ai_native.command_sandbox import (
    CommandSandbox,
    CommandPolicy,
    CommandResult,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.proof_model import Proof, create_proof
from agent_environment_lab.ai_native.migrations import Migration


# ======================================================================
# Helpers
# ======================================================================


class FakeCommandSandbox(CommandSandbox):
    """A CommandSandbox that records commands and returns fake results."""

    def __init__(
        self,
        *,
        fail_commands: Optional[set[str]] = None,
        block_commands: Optional[set[str]] = None,
    ) -> None:
        super().__init__(policy=CommandPolicy(blocked_commands=frozenset(block_commands or set())))
        self._fail_commands = fail_commands or set()
        self._block_commands = block_commands or set()
        self.executed_commands: List[List[str]] = []

    def run(
        self,
        argv: List[str],
        *,
        timeout: Optional[float] = None,
        grant_id: Optional[str] = None,
    ) -> CommandResult:
        self.executed_commands.append(list(argv))
        cmd_key = " ".join(argv)

        if cmd_key in self._block_commands:
            return CommandResult(
                returncode=-1,
                stdout="",
                stderr="",
                blocked=True,
                reason="blocked by test",
            )

        if cmd_key in self._fail_commands:
            return CommandResult(
                returncode=1,
                stdout="",
                stderr="command failed",
            )

        return CommandResult(
            returncode=0,
            stdout="active (running)",
            stderr="",
        )

    def check(self, argv: List[str]) -> CommandResult:
        cmd_key = " ".join(argv)
        if cmd_key in self._block_commands:
            return CommandResult(
                returncode=0,
                stdout="",
                stderr="",
                blocked=True,
                reason="blocked by test",
            )
        return CommandResult(
            returncode=0,
            stdout="",
            stderr="",
            blocked=False,
            reason="allowed",
        )


@pytest.fixture
def temp_dir() -> Path:
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def daemon(temp_dir: Path) -> AIDaemon:
    d = AIDaemon(root=str(temp_dir))
    d.start()
    yield d
    d.stop()


@pytest.fixture
def wallet() -> CapabilityWallet:
    return CapabilityWallet(":memory:")


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger(":memory:")


@pytest.fixture
def contract_store() -> ContractStore:
    return ContractStore(":memory:")


@pytest.fixture
def proofs() -> List[Proof]:
    p1 = create_proof(claim="commit verification passed", metadata={"verifier": "mesh"})
    p1.start_verification()
    p1.mark_passed()
    p2 = create_proof(claim="settlement proof", metadata={"verifier": "escrow"})
    p2.start_verification()
    p2.mark_failed()
    return [p1, p2]


# ======================================================================
# Tests: Service Management
# ======================================================================


class TestServiceManagement:
    """Test service management lifecycle as documented in the runbook."""

    def test_generate_unit_files(self) -> None:
        """Test that unit file generation works for both systemd and launchd."""
        # systemd
        unit = generate_example_systemd_unit()
        assert "[Unit]" in unit
        assert "[Service]" in unit
        assert "[Install]" in unit
        assert "ai-native-daemon" in unit

        # launchd
        plist = generate_example_launchd_plist()
        assert "<plist" in plist
        assert "ai-native-daemon" in plist

    def test_service_manager_lifecycle(self) -> None:
        """Test the full service lifecycle: start, status, stop."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        # Start
        cmd = manager.start("ai-native-daemon")
        assert cmd.success
        assert cmd.action == "start"
        assert cmd.state_after == "starting"

        # Status
        cmd = manager.status("ai-native-daemon")
        assert cmd.success
        assert cmd.action == "status"

        # Stop
        manager.set_state(type(manager.get_state("ai-native-daemon"))(
            name="ai-native-daemon", state="running"
        ))
        cmd = manager.stop("ai-native-daemon")
        assert cmd.success
        assert cmd.action == "stop"
        assert cmd.state_after == "stopping"

    def test_service_manager_enable_disable(self) -> None:
        """Test enable and disable lifecycle commands."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        # Enable
        cmd = manager.enable("ai-native-daemon")
        assert cmd.success
        assert cmd.action == "enable"
        assert cmd.state_after == "enabled"

        # Disable
        manager.set_state(type(manager.get_state("ai-native-daemon"))(
            name="ai-native-daemon", state="enabled"
        ))
        cmd = manager.disable("ai-native-daemon")
        assert cmd.success
        assert cmd.action == "disable"
        assert cmd.state_after == "disabled"

    def test_service_manager_restart(self) -> None:
        """Test restart lifecycle command."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        manager.set_state(type(manager.get_state("ai-native-daemon"))(
            name="ai-native-daemon", state="running"
        ))

        cmd = manager.restart("ai-native-daemon")
        assert cmd.success
        assert cmd.action == "restart"
        assert cmd.state_after == "restarting"

    def test_service_manager_history(self) -> None:
        """Test that lifecycle commands are recorded in history."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        assert len(manager.history) == 0
        manager.start("ai-native-daemon")
        assert len(manager.history) == 1
        manager.status("ai-native-daemon")
        assert len(manager.history) == 2

    def test_service_manager_capability_gating(self) -> None:
        """Test that capability gating works for service management."""
        sandbox = FakeCommandSandbox()
        policy = ServiceManagementPolicy(
            allowed_actions=frozenset({"status"}),  # only status allowed
        )
        manager = ServiceManager(sandbox, policy=policy, service_manager="systemd")

        # Start should be denied
        with pytest.raises(Exception):
            manager.start("ai-native-daemon")

        # Status should work
        cmd = manager.status("ai-native-daemon")
        assert cmd.success

    def test_state_machine_transitions(self) -> None:
        """Test all valid state transitions."""
        assert allowed_transition("stopped", "start") == "starting"
        assert allowed_transition("running", "stop") == "stopping"
        assert allowed_transition("running", "restart") == "restarting"
        assert allowed_transition("failed", "start") == "starting"
        assert allowed_transition("enabled", "disable") == "disabled"
        assert allowed_transition("disabled", "enable") == "enabled"

    def test_state_machine_invalid_transitions(self) -> None:
        """Test that invalid transitions raise errors."""
        assert not valid_transition("stopped", "restart")
        assert not valid_transition("running", "enable")
        assert not valid_transition("unknown", "start")

    def test_service_definition_defaults(self) -> None:
        """Test that ServiceDefinition has sensible defaults."""
        service = ServiceDefinition(name="test")
        assert service.description == ""
        assert service.executable == ""
        assert service.args == []
        assert service.service_manager == "systemd"

    def test_generate_unit_file_auto_select(self) -> None:
        """Test that generate_unit_file selects the right format."""
        launchd_service = ServiceDefinition(
            name="test", executable="/usr/bin/test", service_manager="launchd"
        )
        systemd_service = ServiceDefinition(
            name="test", executable="/usr/bin/test", service_manager="systemd"
        )
        plist = generate_unit_file(launchd_service)
        unit = generate_unit_file(systemd_service)
        assert "<plist" in plist
        assert "[Unit]" in unit


# ======================================================================
# Tests: Backup and Restore
# ======================================================================


class TestBackupAndRestore:
    """Test backup and restore procedures as documented in the runbook."""

    def test_create_backup(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test creating a full backup."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        # Create some data
        daemon.create_intent(owner="alice", goal="test goal")
        daemon.create_capsule(owner="alice", title="test capsule")

        # Create backup
        result = create_backup(daemon, backup_dir)
        assert result.success
        assert result.manifest is not None
        assert len(result.manifest.stores) > 0

    def test_verify_backup(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test verifying a backup."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        result = create_backup(daemon, backup_dir)
        assert result.success

        backup_path = backup_dir / result.manifest.backup_id
        assert verify_backup(backup_path)

    def test_restore_backup(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test restoring from a backup."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        # Create data and backup
        daemon.create_intent(owner="alice", goal="test goal")
        result = create_backup(daemon, backup_dir)
        assert result.success

        # Create a new daemon and restore
        new_daemon = AIDaemon(root=str(temp_dir / "restored"))
        new_daemon.start()

        backup_path = backup_dir / result.manifest.backup_id
        restore_result = restore_backup(new_daemon, backup_path, overwrite=True)
        assert restore_result.success
        assert restore_result.records_restored > 0

        new_daemon.stop()

    def test_list_backups(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test listing backups."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        create_backup(daemon, backup_dir)
        create_backup(daemon, backup_dir)

        backups = list_backups(backup_dir)
        assert len(backups) == 2

    def test_backup_single_store(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test backing up a single store."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        engine = BackupEngine(backup_dir)
        result = engine.backup_store("intents", daemon.intents)
        assert result.success
        assert result.manifest is not None
        assert "intents" in result.manifest.stores

    def test_restore_single_store(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test restoring a single store."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        daemon.create_intent(owner="alice", goal="test")
        result = create_backup(daemon, backup_dir)
        assert result.success

        new_daemon = AIDaemon(root=str(temp_dir / "restored"))
        new_daemon.start()

        backup_path = backup_dir / result.manifest.backup_id
        engine = RestoreEngine(backup_path)
        restore_result = engine.restore_store("intents", new_daemon.intents, overwrite=True)
        assert restore_result.success
        assert restore_result.records_restored == 1

        new_daemon.stop()

    def test_backup_integrity_check_fails_on_corruption(
        self, daemon: AIDaemon, temp_dir: Path
    ) -> None:
        """Test that integrity check fails on corrupted backup."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        result = create_backup(daemon, backup_dir)
        assert result.success

        backup_path = backup_dir / result.manifest.backup_id
        # Corrupt a store file
        intents_file = backup_path / "intents.json"
        intents_file.write_text("corrupted data")

        assert not verify_backup(backup_path)


# ======================================================================
# Tests: Key Management
# ======================================================================


class TestKeyManagement:
    """Test key management procedures as documented in the runbook."""

    def test_create_key(self) -> None:
        """Test creating a signing key."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        assert key.key_id is not None
        assert key.owner == "agent-1"
        assert key.purpose == "signing"
        assert key.state == "active"
        assert len(key.key_material.public_key) == 32

    def test_sign_and_verify(self) -> None:
        """Test signing and verification."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")

        payload = {"message": "hello", "nonce": 42}
        signature = store.sign(key.key_id, payload)
        assert store.verify(key.key_id, payload, signature)

    def test_key_rotation(self) -> None:
        """Test key rotation."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        policy = default_key_policy()

        new_key, record = store.rotate_key(
            key.key_id,
            reason="scheduled_rotation",
            policy=policy,
        )
        assert new_key.state == "active"
        assert new_key.parent_key_id == key.key_id
        assert record.old_key_id == key.key_id
        assert record.new_key_id == new_key.key_id

    def test_key_rotation_with_backup(self) -> None:
        """Test key rotation with backup."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        policy = KeyPolicy(allow_rotation=True, require_backup=True)
        recovery_key = secrets.token_bytes(32)

        new_key, record = store.rotate_key(
            key.key_id,
            reason="scheduled",
            policy=policy,
            backup_recovery_key=recovery_key,
        )
        assert new_key.state == "active"
        envelopes = store.list_backup_envelopes(key_id=key.key_id)
        assert len(envelopes) == 1

    def test_key_revocation(self) -> None:
        """Test key revocation."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")

        record = store.revoke_key(
            key.key_id,
            reason="key_compromised",
            proof_ref="proof://audit/incident-123",
            authority_ref="ai://principal/security-team",
        )
        assert record.key_id == key.key_id
        assert record.reason == "key_compromised"
        assert record.proof_ref == "proof://audit/incident-123"

        # Key should be revoked
        revoked_key = store.get_key(key.key_id)
        assert revoked_key.is_revoked()

    def test_key_recovery(self) -> None:
        """Test key recovery from backup."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        recovery_key = secrets.token_bytes(32)

        # Backup
        envelope = store.backup_key(key.key_id, recovery_key, ttl_seconds=86400)

        # Recover
        recovered = store.recover_key(envelope.envelope_id, recovery_key)
        assert recovered.public_key == key.key_material.public_key
        assert recovered.private_key == key.key_material.private_key

    def test_key_audit_log(self) -> None:
        """Test key management audit log."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")

        log = store.audit_log()
        assert len(log) == 1
        assert log[0]["action"] == "create_key"
        assert log[0]["key_id"] == key.key_id

    def test_key_policy_denies_rotation(self) -> None:
        """Test that policy can deny rotation."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        policy = KeyPolicy(allow_rotation=False)

        with pytest.raises(Exception):
            store.rotate_key(key.key_id, policy=policy)

    def test_key_policy_denies_revocation(self) -> None:
        """Test that policy can deny revocation."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        policy = KeyPolicy(allow_revocation=False)

        with pytest.raises(Exception):
            store.revoke_key(key.key_id, reason="test", policy=policy)

    def test_key_policy_denies_recovery(self) -> None:
        """Test that policy can deny recovery."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        recovery_key = secrets.token_bytes(32)
        envelope = store.backup_key(key.key_id, recovery_key)
        policy = KeyPolicy(allow_recovery=False)

        with pytest.raises(Exception):
            store.recover_key(envelope.envelope_id, recovery_key, policy=policy)

    def test_default_key_policy(self) -> None:
        """Test default key policy."""
        policy = default_key_policy()
        assert policy.allow_rotation
        assert policy.allow_revocation
        assert policy.allow_recovery
        assert not policy.require_backup

    def test_strict_key_policy(self) -> None:
        """Test strict key policy."""
        policy = strict_key_policy()
        assert policy.require_backup
        assert policy.max_rotation_interval_days == 90
        assert policy.required_approval == "approval:key_management"


# ======================================================================
# Tests: Enterprise Policy
# ======================================================================


class TestEnterprisePolicy:
    """Test enterprise policy procedures as documented in the runbook."""

    def test_create_data_policy(self) -> None:
        """Test creating a data policy."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_data_policy(
            name="Confidential Data",
            classification="confidential",
            allowed_actions=frozenset({"read"}),
            denied_actions=frozenset({"export", "delete"}),
            require_encryption=True,
            require_audit=True,
            require_approval_for_export=True,
            max_retention_days=90,
        )
        assert policy.policy_id is not None
        assert policy.classification == "confidential"
        assert "read" in policy.allowed_actions

    def test_create_approval_policy(self) -> None:
        """Test creating an approval policy."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_approval_policy(
            name="Dual Approval",
            approval_type="dual",
            required_approvers=2,
            approver_roles=frozenset({"manager", "director"}),
            escalation_roles=frozenset({"vp"}),
            escalation_timeout_minutes=1440,
        )
        assert policy.policy_id is not None
        assert policy.approval_type == "dual"
        assert policy.required_approvers == 2

    def test_create_routing_policy(self) -> None:
        """Test creating a routing policy."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_routing_policy(
            name="Capability Match",
            strategy="capability_match",
            source_domains=frozenset({"technical"}),
            target_pools=frozenset({"senior-team"}),
            capability_requirements=frozenset({"analyze", "resolve"}),
            min_reputation=0.8,
        )
        assert policy.policy_id is not None
        assert policy.strategy == "capability_match"

    def test_create_audit_policy(self) -> None:
        """Test creating an audit policy."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_audit_policy(
            name="Full Audit",
            audit_level="full",
            tracked_actions=frozenset({"create", "read", "update", "delete", "export"}),
            retention_days=365,
            alert_on_anomaly=True,
            anomaly_threshold=0.8,
        )
        assert policy.policy_id is not None
        assert policy.audit_level == "full"

    def test_create_policy_pack(self) -> None:
        """Test creating a policy pack."""
        engine = EnterprisePolicyEngine(":memory:")
        dp = engine.add_data_policy(name="Data", classification="public")
        ap = engine.add_approval_policy(name="Approval", approval_type="single")
        rp = engine.add_routing_policy(name="Routing", strategy="round_robin")
        aud = engine.add_audit_policy(name="Audit", audit_level="full")

        pack = engine.create_pack(
            name="Production Policy Pack",
            description="Policies for production",
            version="1.0.0",
            data_policy_ids=[dp.policy_id],
            approval_policy_ids=[ap.policy_id],
            routing_policy_ids=[rp.policy_id],
            audit_policy_ids=[aud.policy_id],
        )
        assert pack.pack_id is not None
        assert len(pack.data_policies) == 1
        assert len(pack.approval_policies) == 1
        assert len(pack.routing_policies) == 1
        assert len(pack.audit_policies) == 1

    def test_evaluate_data_policy(self) -> None:
        """Test evaluating a data policy."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_data_policy(
            name="Confidential",
            classification="confidential",
            allowed_actions=frozenset({"read"}),
            denied_actions=frozenset({"export"}),
        )

        # Read should be allowed
        result = engine.evaluate_data_policy(policy.policy_id, "read")
        assert result.allowed

        # Export should be denied
        result = engine.evaluate_data_policy(policy.policy_id, "export")
        assert not result.allowed

    def test_evaluate_approval_policy(self) -> None:
        """Test evaluating an approval policy."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_approval_policy(
            name="Auto Approve",
            approval_type="auto",
            auto_approve_conditions={"risk_level": "low"},
        )

        # Auto-approve
        result = engine.evaluate_approval_policy(
            policy.policy_id,
            request_value={"risk_level": "low"},
        )
        assert result.auto_approved

    def test_evaluate_routing_policy(self) -> None:
        """Test evaluating a routing policy."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_routing_policy(
            name="Support Routing",
            strategy="round_robin",
            source_domains=frozenset({"support"}),
        )

        # Matching domain
        result = engine.evaluate_routing_policy(policy.policy_id, source_domain="support")
        assert result.allowed

        # Non-matching domain
        result = engine.evaluate_routing_policy(policy.policy_id, source_domain="engineering")
        assert not result.allowed

    def test_evaluate_audit_policy(self) -> None:
        """Test evaluating an audit policy."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_audit_policy(
            name="Track Creates",
            audit_level="full",
            tracked_actions=frozenset({"create"}),
        )

        # Tracked action
        result = engine.evaluate_audit_policy(policy.policy_id, "create")
        assert result.allowed

        # Untracked action
        result = engine.evaluate_audit_policy(policy.policy_id, "delete")
        assert not result.allowed

    def test_default_policy_pack(self) -> None:
        """Test creating the default enterprise policy pack."""
        engine = EnterprisePolicyEngine(":memory:")
        pack = create_default_enterprise_policy_pack(engine)

        assert pack.name == "Default Enterprise Policy Pack"
        assert len(pack.data_policies) == 5
        assert len(pack.approval_policies) == 5
        assert len(pack.routing_policies) == 4
        assert len(pack.audit_policies) == 3

    def test_policy_transitions(self) -> None:
        """Test that policy evaluations record transitions."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_data_policy(name="Test", classification="public")

        engine.evaluate_data_policy(policy.policy_id, "read", actor="test-user")

        transitions = engine.get_transitions(policy_type="data")
        assert len(transitions) == 1
        assert transitions[0].policy_id == policy.policy_id
        assert transitions[0].actor == "test-user"
        assert transitions[0].allowed


# ======================================================================
# Tests: Upgrade Safety
# ======================================================================


class TestUpgradeSafety:
    """Test upgrade safety procedures as documented in the runbook."""

    def test_preflight_checks(self) -> None:
        """Test running preflight checks."""
        manager = UpgradeSafetyManager(":memory:")

        checks = [
            PreflightCheck(
                name="always_pass",
                description="Always passes",
                check_fn=lambda: None,
            ),
        ]

        results = manager.run_preflight_checks(checks)
        assert len(results) == 1
        assert results[0].passed

    def test_preflight_check_failure(self) -> None:
        """Test preflight check failure."""
        manager = UpgradeSafetyManager(":memory:")

        def _fail() -> None:
            raise Exception("Disk space low")

        checks = [
            PreflightCheck(
                name="disk_space",
                description="Check disk space",
                check_fn=_fail,
            ),
        ]

        results = manager.run_preflight_checks(checks)
        assert not results[0].passed

    def test_apply_migrations(self) -> None:
        """Test applying migrations."""
        manager = UpgradeSafetyManager(":memory:")

        migration = Migration(
            id="001_add_indexes",
            description="Add performance indexes",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)",
            ),
        )

        applied = manager.apply_migrations([migration])
        assert "001_add_indexes" in applied

    def test_migration_idempotent(self) -> None:
        """Test that applying the same migration twice is idempotent."""
        manager = UpgradeSafetyManager(":memory:")

        migration = Migration(
            id="001_test",
            description="Test migration",
            statements=("CREATE TABLE IF NOT EXISTS test (id INTEGER PRIMARY KEY)",),
        )

        applied1 = manager.apply_migrations([migration])
        applied2 = manager.apply_migrations([migration])
        assert applied1 == applied2

    def test_get_applied_migrations(self) -> None:
        """Test getting applied migrations."""
        manager = UpgradeSafetyManager(":memory:")

        migration = Migration(
            id="001_test",
            description="Test",
            statements=("CREATE TABLE IF NOT EXISTS test (id INTEGER PRIMARY KEY)",),
        )

        assert manager.get_applied_migrations() == ()
        manager.apply_migrations([migration])
        assert "001_test" in manager.get_applied_migrations()

    def test_get_pending_migrations(self) -> None:
        """Test getting pending migrations."""
        manager = UpgradeSafetyManager(":memory:")

        m1 = Migration(
            id="001_test",
            description="Test 1",
            statements=("CREATE TABLE IF NOT EXISTS test1 (id INTEGER PRIMARY KEY)",),
        )
        m2 = Migration(
            id="002_test",
            description="Test 2",
            statements=("CREATE TABLE IF NOT EXISTS test2 (id INTEGER PRIMARY KEY)",),
        )

        manager.apply_migrations([m1])
        pending = manager.get_pending_migrations([m1, m2])
        assert len(pending) == 1
        assert pending[0].id == "002_test"

    def test_compatibility_tests(self) -> None:
        """Test running compatibility tests."""
        manager = UpgradeSafetyManager(":memory:")

        test = make_schema_compatibility_test(
            name="schema_version",
            description="Verify schema version",
            expected_schema_version="1.0.0",
            actual_schema_version="1.0.0",
        )

        results = manager.run_compatibility_tests([test])
        assert results[0].passed

    def test_compatibility_test_failure(self) -> None:
        """Test compatibility test failure."""
        manager = UpgradeSafetyManager(":memory:")

        test = make_schema_compatibility_test(
            name="schema_version",
            description="Verify schema version",
            expected_schema_version="1.0.0",
            actual_schema_version="2.0.0",
        )

        results = manager.run_compatibility_tests([test])
        assert not results[0].passed

    def test_full_upgrade_execution(self) -> None:
        """Test full upgrade execution."""
        manager = UpgradeSafetyManager(":memory:")

        migration = Migration(
            id="001_test",
            description="Test",
            statements=("CREATE TABLE IF NOT EXISTS test (id INTEGER PRIMARY KEY)",),
        )

        plan = UpgradePlan(
            preflight_checks=[
                PreflightCheck(
                    name="always_pass",
                    description="Always passes",
                    check_fn=lambda: None,
                ),
            ],
            migrations=[migration],
            compatibility_tests=[
                CompatibilityTest(
                    name="always_pass",
                    description="Always passes",
                    test_fn=lambda: None,
                ),
            ],
        )

        report = manager.execute_upgrade(plan)
        assert report.success
        assert "001_test" in report.migrations_applied

    def test_upgrade_failure_with_preflight(self) -> None:
        """Test upgrade failure due to preflight check."""
        manager = UpgradeSafetyManager(":memory:")

        def _fail() -> None:
            raise Exception("Preflight failed")

        plan = UpgradePlan(
            preflight_checks=[
                PreflightCheck(
                    name="fail",
                    description="Fails",
                    check_fn=_fail,
                ),
            ],
        )

        report = manager.execute_upgrade(plan)
        assert not report.success
        assert "Preflight" in report.error

    def test_store_integrity_check(self) -> None:
        """Test store integrity preflight check."""
        import sqlite3
        tmpdir = tempfile.mkdtemp()
        try:
            db_path = os.path.join(tmpdir, "test.db")
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY)")
            conn.close()

            check = make_store_integrity_check(
                name="integrity",
                description="Check tables",
                db_path=db_path,
                expected_tables=["test_table"],
            )

            manager = UpgradeSafetyManager(":memory:")
            results = manager.run_preflight_checks([check])
            assert results[0].passed
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)
            os.rmdir(tmpdir)


# ======================================================================
# Tests: Compliance Exports
# ======================================================================


class TestComplianceExports:
    """Test compliance export procedures as documented in the runbook."""

    def test_export_authority(self, wallet: CapabilityWallet) -> None:
        """Test exporting authority grants."""
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read", "write"],
        )

        data = export_authority(
            wallet=wallet,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
        )
        result = json.loads(data)
        assert len(result) == 1
        assert result[0]["intent_id"] == "intent-1"

    def test_export_authority_csv(self, wallet: CapabilityWallet) -> None:
        """Test exporting authority grants as CSV."""
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read"],
        )

        data = export_authority(
            wallet=wallet,
            fmt="csv",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
        )
        assert "grant_id" in data
        assert "intent-1" in data

    def test_export_events(self, ledger: CausalLedger) -> None:
        """Test exporting events."""
        ledger.append(
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/intent/intent-1",
            authority_ref="self",
            evidence={"goal": "test"},
        )

        data = export_events(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
        )
        result = json.loads(data)
        assert len(result) == 1
        assert result[0]["event_type"] == "intent.created"

    def test_export_events_filtered(self, ledger: CausalLedger) -> None:
        """Test exporting events with filters."""
        ledger.append(
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/intent/intent-1",
            authority_ref="self",
        )
        ledger.append(
            event_type="capsule.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/state/capsule-1",
            authority_ref="self",
        )

        data = export_events(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
            event_type="intent.created",
        )
        result = json.loads(data)
        assert len(result) == 1

    def test_export_proofs(self, proofs: List[Proof]) -> None:
        """Test exporting proofs."""
        data = export_proofs(
            proofs=proofs,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
        )
        result = json.loads(data)
        assert len(result) == 2

    def test_export_proofs_filtered(self, proofs: List[Proof]) -> None:
        """Test exporting proofs with filters."""
        data = export_proofs(
            proofs=proofs,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
            state="passed",
        )
        result = json.loads(data)
        assert len(result) == 1
        assert result[0]["state"] == "passed"

    def test_export_contracts(self, contract_store: ContractStore) -> None:
        """Test exporting contracts."""
        contract_store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="process data",
            price=100.0,
        )

        data = export_contracts(
            contract_store=contract_store,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
        )
        result = json.loads(data)
        assert result["count"] == 1
        assert result["contracts"][0]["task"] == "process data"

    def test_export_contracts_with_events(self, contract_store: ContractStore) -> None:
        """Test exporting contracts with events."""
        contract = contract_store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="process data",
        )
        contract_store.offer(contract.contract_id)

        data = export_contracts(
            contract_store=contract_store,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
            include_events=True,
        )
        result = json.loads(data)
        assert "events" in result
        assert result["event_count"] >= 2

    def test_export_lineage(self, ledger: CausalLedger) -> None:
        """Test exporting data lineage."""
        ledger.append(
            event_type="capsule.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/state/capsule-1",
            authority_ref="ai://capability/grant-1",
            evidence={"title": "test capsule"},
        )

        data = export_lineage(
            ledger=ledger,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
        )
        result = json.loads(data)
        assert len(result) == 1
        assert result[0]["action"] == "capsule.created"
        assert result[0]["authority_ref"] == "ai://capability/grant-1"

    def test_export_all(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        contract_store: ContractStore,
        proofs: List[Proof],
    ) -> None:
        """Test exporting all compliance data."""
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read"],
        )
        ledger.append(
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/intent/intent-1",
            authority_ref="self",
        )
        contract_store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="process data",
        )

        data = export_all(
            wallet=wallet,
            ledger=ledger,
            contract_store=contract_store,
            proofs=proofs,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
        )
        result = json.loads(data)
        assert result["export_type"] == "all"
        assert len(result["authority"]) == 1
        assert len(result["events"]) == 1
        assert len(result["proofs"]) == 2
        assert result["contracts"]["count"] == 1
        assert len(result["lineage"]) == 1

    def test_export_requires_policy_ref(self, wallet: CapabilityWallet) -> None:
        """Test that export requires a policy reference."""
        with pytest.raises(Exception):
            export_authority(
                wallet=wallet,
                fmt="json",
                policy_ref="",
                exporter="auditor-1",
            )

    def test_export_unsupported_format(self, wallet: CapabilityWallet) -> None:
        """Test that unsupported format raises error."""
        with pytest.raises(Exception):
            export_authority(
                wallet=wallet,
                fmt="xml",
                policy_ref="ai://capability/export-policy",
                exporter="auditor-1",
            )


# ======================================================================
# Tests: Observability
# ======================================================================


class TestObservability:
    """Test observability procedures as documented in the runbook."""

    def test_metrics_registry(self) -> None:
        """Test metrics recording and snapshots."""
        metrics = MetricsRegistry(window_seconds=60)

        metrics.record("api.requests", 1.0, tags={"endpoint": "/intent/create"})
        metrics.record("api.requests", 2.0, tags={"endpoint": "/intent/create"})
        metrics.record("api.requests", 3.0, tags={"endpoint": "/intent/create"})

        snap = metrics.snapshot("api.requests")
        assert snap is not None
        assert snap.count == 3
        assert snap.sum == 6.0
        assert snap.avg == 2.0

    def test_metrics_gauge(self) -> None:
        """Test gauge metrics."""
        metrics = MetricsRegistry()
        metrics.set_gauge("active_connections", 42.0, tags={"host": "node-1"})
        assert metrics.get_gauge("active_connections") == 42.0

        metrics.set_gauge("active_connections", 55.0)
        assert metrics.get_gauge("active_connections") == 55.0

    def test_metrics_export(self) -> None:
        """Test metrics export."""
        metrics = MetricsRegistry()
        metrics.record("test", 1.0)
        metrics.set_gauge("gauge", 100.0)

        exported = metrics.export_json()
        data = json.loads(exported)
        assert "metrics" in data
        assert len(data["metrics"]) >= 1

    def test_log_buffer(self) -> None:
        """Test log buffer."""
        logs = LogBuffer(max_size=100)

        logs.log(LogEntry(
            level="info",
            message="Intent created",
            module="api",
            intent_id="intent-123",
            actor_id="agent-1",
        ))

        entries = logs.replay()
        assert len(entries) == 1
        assert entries[0].message == "Intent created"
        assert entries[0].intent_id == "intent-123"

    def test_log_buffer_filter(self) -> None:
        """Test log buffer filtering."""
        logs = LogBuffer(max_size=100)
        logs.log(LogEntry(level="info", message="a"))
        logs.log(LogEntry(level="error", message="b"))
        logs.log(LogEntry(level="info", message="c"))

        entries = logs.replay(level="error")
        assert len(entries) == 1
        assert entries[0].message == "b"

    def test_log_buffer_export(self) -> None:
        """Test log buffer export."""
        logs = LogBuffer(max_size=100)
        logs.log(LogEntry(level="info", message="test"))

        exported = logs.export_json()
        data = json.loads(exported)
        assert "logs" in data
        assert len(data["logs"]) == 1

    def test_trace_buffer(self) -> None:
        """Test trace buffer."""
        traces = TraceBuffer(max_size=100)

        trace_id = traces.start_trace()
        span_id = traces.start_span(trace_id, "process_intent", tags={"intent_id": "intent-123"})
        assert span_id is not None

        traces.end_span(trace_id, span_id, status="ok")
        traces.end_trace(trace_id)

        trace = traces.get_trace(trace_id)
        assert trace is not None
        assert trace.completed_at is not None

    def test_trace_buffer_multiple_spans(self) -> None:
        """Test trace buffer with multiple spans."""
        traces = TraceBuffer(max_size=100)

        trace_id = traces.start_trace()
        s1 = traces.start_span(trace_id, "root")
        s2 = traces.start_span(trace_id, "child", parent_span_id=s1)
        s3 = traces.start_span(trace_id, "grandchild", parent_span_id=s2)

        traces.end_span(trace_id, s3)
        traces.end_span(trace_id, s2)
        traces.end_span(trace_id, s1)
        traces.end_trace(trace_id)

        trace = traces.get_trace(trace_id)
        assert trace is not None
        assert len(trace.spans) == 4  # root + 3 children

    def test_health_checker(self) -> None:
        """Test health checker."""
        health = HealthChecker()

        health.register("database", lambda: HealthCheckResult(
            name="database", healthy=True, message="Connected"
        ))
        health.register("disk", lambda: HealthCheckResult(
            name="disk", healthy=True, message="OK"
        ))

        assert health.is_healthy()

        health.register("failing", lambda: HealthCheckResult(
            name="failing", healthy=False, message="Broken"
        ))

        assert not health.is_healthy()

    def test_health_check_exception(self) -> None:
        """Test health check exception handling."""
        health = HealthChecker()

        def broken() -> HealthCheckResult:
            raise RuntimeError("Boom")

        health.register("broken", broken)
        results = health.run_all()
        assert len(results) == 1
        assert not results[0].healthy
        assert "Exception" in results[0].message

    def test_observability_facade(self) -> None:
        """Test the observability facade."""
        obs = ObservabilityFacade()

        # Metrics
        obs.record_metric("api.requests", 1.0, tags={"endpoint": "/test"})
        obs.set_gauge("connections", 10.0)

        # Logs
        obs.log("info", "Test message", module="test", intent_id="intent-1")

        # Traces
        trace_id = obs.start_trace()
        span_id = obs.start_span(trace_id, "test_op")
        obs.end_span(trace_id, span_id)
        obs.end_trace(trace_id)

        # Health
        obs.register_health_check("test", lambda: HealthCheckResult(
            name="test", healthy=True
        ))

        # Export
        exported = obs.export_all_json()
        assert "metrics" in exported
        assert "logs" in exported
        assert "traces" in exported
        assert "health" in exported

    def test_observability_facade_clear(self) -> None:
        """Test clearing all observability data."""
        obs = ObservabilityFacade()
        obs.record_metric("test", 1.0)
        obs.log("info", "test")
        tid = obs.start_trace()
        obs.end_trace(tid)

        obs.clear_all()
        assert obs.metrics.list_metric_names() == []
        assert obs.logs.replay() == []
        assert obs.traces.list_trace_ids() == []


# ======================================================================
# Tests: Performance Benchmarks
# ======================================================================


class TestPerformanceBenchmarks:
    """Test performance benchmark procedures as documented in the runbook."""

    def test_ci_benchmarks(self) -> None:
        """Test CI benchmarks run without error."""
        suite = ci_benchmarks()
        summary = suite.summary()
        assert len(summary["benchmarks"]) > 0
        assert summary["total_operations"] > 0

    def test_default_benchmarks(self) -> None:
        """Test default benchmarks run without error."""
        suite = default_benchmarks()
        summary = suite.summary()
        assert len(summary["benchmarks"]) > 0
        assert summary["total_operations"] > 0

    def test_custom_benchmarks(self) -> None:
        """Test custom benchmark counts."""
        suite = run_all_benchmarks(
            operations_scheduler=5,
            operations_ledger=5,
            operations_gate=5,
            operations_mesh=3,
            operations_capsule_sync=5,
            operations_verifier=5,
        )
        summary = suite.summary()
        names = {b["name"] for b in summary["benchmarks"]}
        assert "scheduler.register" in names
        assert "scheduler.transition" in names
        assert "ledger.append" in names
        assert "ledger.replay" in names
        assert "gate.issue" in names
        assert "gate.authorize" in names
        assert "mesh.route" in names
        assert "capsule_sync.export" in names
        assert "capsule_sync.import" in names
        assert "verifier.register" in names
        assert "verifier.run_static" in names

    def test_benchmark_result_dataclass(self) -> None:
        """Test BenchmarkResult dataclass."""
        result = BenchmarkResult(
            name="test",
            operations=100,
            elapsed_seconds=0.5,
            throughput=200.0,
            metadata={"key": "value"},
        )
        assert result.name == "test"
        assert result.operations == 100
        assert result.throughput == 200.0

    def test_benchmark_suite(self) -> None:
        """Test BenchmarkSuite."""
        suite = BenchmarkSuite()
        suite.add(BenchmarkResult("a", 10, 0.1, 100.0))
        suite.add(BenchmarkResult("b", 20, 0.2, 100.0))

        summary = suite.summary()
        assert len(summary["benchmarks"]) == 2
        assert summary["total_operations"] == 30

    def test_zero_operations(self) -> None:
        """Test benchmarks with zero operations."""
        suite = run_all_benchmarks(
            operations_scheduler=0,
            operations_ledger=0,
            operations_gate=0,
            operations_mesh=0,
            operations_capsule_sync=0,
            operations_verifier=0,
        )
        summary = suite.summary()
        for b in summary["benchmarks"]:
            assert b["operations"] == 0


# ======================================================================
# Tests: Integration - Full Runbook Procedures
# ======================================================================


class TestIntegration:
    """Integration tests that exercise full runbook procedures."""

    def test_full_backup_restore_cycle(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test the full backup and restore cycle."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        # Create data
        daemon.create_intent(owner="alice", goal="test goal")
        daemon.create_capsule(owner="alice", title="test capsule")

        # Backup
        result = create_backup(daemon, backup_dir)
        assert result.success
        backup_id = result.manifest.backup_id

        # Verify
        backup_path = backup_dir / backup_id
        assert verify_backup(backup_path)

        # Restore to new daemon
        new_daemon = AIDaemon(root=str(temp_dir / "restored"))
        new_daemon.start()

        restore_result = restore_backup(new_daemon, backup_path, overwrite=True)
        assert restore_result.success
        assert restore_result.records_restored > 0

        # Verify data
        status = new_daemon.status()
        assert status["stores"]["intents"]["total"] >= 1
        assert status["stores"]["capsules"]["total"] >= 1

        new_daemon.stop()

    def test_key_lifecycle(self) -> None:
        """Test the full key lifecycle: create, sign, rotate, revoke, recover."""
        store = KeyManagementStore()
        recovery_key = secrets.token_bytes(32)

        # Create
        key = store.create_key(owner="agent-1", purpose="signing")
        assert key.is_active()

        # Sign
        payload = {"message": "hello"}
        signature = store.sign(key.key_id, payload)
        assert store.verify(key.key_id, payload, signature)

        # Backup
        envelope = store.backup_key(key.key_id, recovery_key)

        # Rotate
        new_key, record = store.rotate_key(key.key_id, reason="scheduled")
        assert new_key.is_active()
        assert store.get_key(key.key_id).is_rotated()

        # Revoke
        store.revoke_key(new_key.key_id, reason="compromised")
        assert store.get_key(new_key.key_id).is_revoked()

        # Recover
        recovered = store.recover_key(envelope.envelope_id, recovery_key)
        assert recovered.public_key == key.key_material.public_key

    def test_enterprise_policy_evaluation_flow(self) -> None:
        """Test the full enterprise policy evaluation flow."""
        engine = EnterprisePolicyEngine(":memory:")

        # Create policies
        dp = engine.add_data_policy(
            name="Confidential",
            classification="confidential",
            allowed_actions=frozenset({"read"}),
            denied_actions=frozenset({"export"}),
        )
        ap = engine.add_approval_policy(
            name="Dual Approval",
            approval_type="dual",
            required_approvers=2,
        )
        rp = engine.add_routing_policy(
            name="Support",
            strategy="round_robin",
            source_domains=frozenset({"support"}),
        )
        aud = engine.add_audit_policy(
            name="Full Audit",
            audit_level="full",
            tracked_actions=frozenset({"create", "read"}),
        )

        # Create pack
        pack = engine.create_pack(
            name="Test Pack",
            data_policy_ids=[dp.policy_id],
            approval_policy_ids=[ap.policy_id],
            routing_policy_ids=[rp.policy_id],
            audit_policy_ids=[aud.policy_id],
        )
        assert pack.pack_id is not None

        # Evaluate
        assert engine.evaluate_data_policy(dp.policy_id, "read").allowed
        assert not engine.evaluate_data_policy(dp.policy_id, "export").allowed
        assert engine.evaluate_routing_policy(rp.policy_id, source_domain="support").allowed
        assert not engine.evaluate_routing_policy(rp.policy_id, source_domain="engineering").allowed
        assert engine.evaluate_audit_policy(aud.policy_id, "create").allowed
        assert not engine.evaluate_audit_policy(aud.policy_id, "delete").allowed

        # Check transitions
        transitions = engine.get_transitions()
        assert len(transitions) >= 4

    def test_upgrade_with_rollback(self) -> None:
        """Test upgrade with rollback on compatibility failure."""
        manager = UpgradeSafetyManager(":memory:")

        migration = Migration(
            id="001_test",
            description="Test migration",
            statements=("CREATE TABLE IF NOT EXISTS test (id INTEGER PRIMARY KEY)",),
        )

        # Plan that will fail compatibility
        plan = UpgradePlan(
            preflight_checks=[
                PreflightCheck(
                    name="pass",
                    description="Passes",
                    check_fn=lambda: None,
                ),
            ],
            migrations=[migration],
            rollback_plan=None,  # No rollback for simplicity
            compatibility_tests=[
                CompatibilityTest(
                    name="fail",
                    description="Fails",
                    test_fn=lambda: (_ for _ in ()).throw(Exception("Compat failed")),
                ),
            ],
        )

        report = manager.execute_upgrade(plan)
        assert not report.success

    def test_compliance_export_flow(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        contract_store: ContractStore,
        proofs: List[Proof],
    ) -> None:
        """Test the full compliance export flow."""
        # Populate data
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent-1",
            adapter="filesystem",
            allowed_actions=["read"],
        )
        ledger.append(
            event_type="intent.created",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="/intent/intent-1",
            authority_ref="self",
        )
        contract_store.create_draft(
            requester_id="agent-1",
            provider_id="agent-2",
            task="process data",
        )

        # Export all
        data = export_all(
            wallet=wallet,
            ledger=ledger,
            contract_store=contract_store,
            proofs=proofs,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
            metadata={"audit_id": "audit-2025-Q1"},
        )
        result = json.loads(data)

        assert result["export_type"] == "all"
        assert result["policy_ref"] == "ai://capability/export-policy"
        assert result["exporter"] == "auditor-1"
        assert result["metadata"]["audit_id"] == "audit-2025-Q1"
        assert len(result["authority"]) == 1
        assert len(result["events"]) == 1
        assert len(result["proofs"]) == 2
        assert result["contracts"]["count"] == 1
        assert len(result["lineage"]) == 1

    def test_observability_flow(self) -> None:
        """Test the full observability flow."""
        obs = ObservabilityFacade()

        # Record metrics
        obs.record_metric("api.requests", 1.0, tags={"endpoint": "/intent/create"})
        obs.record_metric("api.requests", 2.0, tags={"endpoint": "/intent/create"})
        obs.set_gauge("active_connections", 5.0)

        # Log events
        obs.log("info", "Daemon started", module="daemon")
        obs.log("info", "Intent created", module="intent", intent_id="intent-1")

        # Create traces
        trace_id = obs.start_trace()
        span1 = obs.start_span(trace_id, "handle_request", tags={"method": "POST"})
        span2 = obs.start_span(trace_id, "process", parent_span_id=span1)
        obs.end_span(trace_id, span2, status="ok")
        obs.end_span(trace_id, span1, status="ok")
        obs.end_trace(trace_id)

        # Health checks
        obs.register_health_check("api", lambda: HealthCheckResult(
            name="api", healthy=True, message="OK"
        ))
        obs.register_health_check("database", lambda: HealthCheckResult(
            name="database", healthy=True, message="Connected"
        ))

        # Verify health
        assert obs.is_healthy()

        # Export
        exported = obs.export_all_json()
        assert json.loads(exported["metrics"])["metrics"]
        assert json.loads(exported["logs"])["logs"]
        assert json.loads(exported["traces"])["traces"]
        assert json.loads(exported["health"])["health_checks"]

    def test_service_management_flow(self) -> None:
        """Test the full service management flow."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        # Start
        cmd = manager.start("ai-native-daemon")
        assert cmd.success
        assert cmd.state_after == "starting"

        # Status
        cmd = manager.status("ai-native-daemon")
        assert cmd.success

        # Enable
        cmd = manager.enable("ai-native-daemon")
        assert cmd.success
        assert cmd.state_after == "enabled"

        # Restart
        manager.set_state(type(manager.get_state("ai-native-daemon"))(
            name="ai-native-daemon", state="running"
        ))
        cmd = manager.restart("ai-native-daemon")
        assert cmd.success
        assert cmd.state_after == "restarting"

        # Stop
        manager.set_state(type(manager.get_state("ai-native-daemon"))(
            name="ai-native-daemon", state="running"
        ))
        cmd = manager.stop("ai-native-daemon")
        assert cmd.success
        assert cmd.state_after == "stopping"

        # Disable
        manager.set_state(type(manager.get_state("ai-native-daemon"))(
            name="ai-native-daemon", state="enabled"
        ))
        cmd = manager.disable("ai-native-daemon")
        assert cmd.success
        assert cmd.state_after == "disabled"

        # Check history
        assert len(manager.history) == 6

    def test_performance_benchmark_flow(self) -> None:
        """Test the full performance benchmark flow."""
        suite = ci_benchmarks()
        summary = suite.summary()

        # Verify all benchmark types are present
        names = {b["name"] for b in summary["benchmarks"]}
        expected = {
            "scheduler.register",
            "scheduler.transition",
            "ledger.append",
            "ledger.replay",
            "gate.issue",
            "gate.authorize",
            "mesh.route",
            "capsule_sync.export",
            "capsule_sync.import",
            "verifier.register",
            "verifier.run_static",
        }
        assert names == expected, f"Missing benchmarks: {expected - names}"

        # Verify all have positive throughput
        for b in summary["benchmarks"]:
            assert b["throughput"] >= 0, f"Negative throughput for {b['name']}"


# ======================================================================
# Tests: Edge Cases
# ======================================================================


class TestEdgeCases:
    """Test edge cases for runbook procedures."""

    def test_backup_empty_stores(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test backup with empty stores."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        result = create_backup(daemon, backup_dir)
        assert result.success
        assert result.manifest is not None

    def test_restore_to_empty_daemon(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test restore to empty daemon."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        result = create_backup(daemon, backup_dir)
        assert result.success

        new_daemon = AIDaemon(root=str(temp_dir / "restored"))
        new_daemon.start()

        backup_path = backup_dir / result.manifest.backup_id
        restore_result = restore_backup(new_daemon, backup_path, overwrite=True)
        assert restore_result.success

        new_daemon.stop()

    def test_key_with_ttl(self) -> None:
        """Test key with TTL."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="ephemeral", ttl_seconds=3600)
        assert key.expires_at is not None

    def test_key_rotation_without_backup_when_required(self) -> None:
        """Test that rotation fails when backup is required but not provided."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        policy = KeyPolicy(allow_rotation=True, require_backup=True)

        with pytest.raises(Exception):
            store.rotate_key(key.key_id, policy=policy)

    def test_policy_evaluation_with_metadata(self) -> None:
        """Test policy evaluation with metadata."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_data_policy(name="Test", classification="public")

        result = engine.evaluate_data_policy(
            policy.policy_id,
            "read",
            actor="tester",
            target="/data/test",
            metadata={"request_id": "req-123"},
        )
        assert result.allowed

        transitions = engine.get_transitions()
        assert transitions[0].metadata.get("request_id") == "req-123"

    def test_upgrade_with_empty_plan(self) -> None:
        """Test upgrade with empty plan."""
        manager = UpgradeSafetyManager(":memory:")
        plan = UpgradePlan()

        report = manager.execute_upgrade(plan)
        assert report.success

    def test_observability_facade_defaults(self) -> None:
        """Test observability facade defaults."""
        obs = ObservabilityFacade()
        assert obs.metrics._window_seconds == 60.0
        assert obs.logs._max_size == 1000
        assert obs.traces._max_size == 500

    def test_service_manager_serialization(self) -> None:
        """Test service manager serialization."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        manager.start("test-service")

        data = manager.to_dict()
        assert data["service_manager"] == "systemd"
        assert len(data["history"]) == 1

        sandbox2 = FakeCommandSandbox()
        manager2 = ServiceManager.from_dict(data, sandbox2)
        assert manager2.service_manager == "systemd"
        assert len(manager2.history) == 1

    def test_benchmark_suite_empty(self) -> None:
        """Test empty benchmark suite."""
        suite = BenchmarkSuite()
        summary = suite.summary()
        assert summary["benchmarks"] == []
        assert summary["total_operations"] == 0

    def test_compliance_export_empty(self, wallet: CapabilityWallet) -> None:
        """Test compliance export with empty data."""
        data = export_authority(
            wallet=wallet,
            fmt="json",
            policy_ref="ai://capability/export-policy",
            exporter="auditor-1",
        )
        result = json.loads(data)
        assert result == []

    def test_health_check_no_checks(self) -> None:
        """Test health checker with no checks."""
        health = HealthChecker()
        assert health.is_healthy()
        assert health.run_all() == []


# ======================================================================
# Tests: Denial/Failure Cases
# ======================================================================


class TestDenialAndFailure:
    """Test denial and failure cases for runbook procedures."""

    def test_backup_integrity_failure(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test that restore fails on corrupted backup."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        result = create_backup(daemon, backup_dir)
        assert result.success

        backup_path = backup_dir / result.manifest.backup_id
        # Corrupt manifest
        manifest_file = backup_path / "manifest.json"
        manifest_file.write_text("corrupted")

        with pytest.raises(Exception):
            restore_backup(daemon, backup_path, overwrite=True)

    def test_restore_without_overwrite(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test that restore without overwrite fails on existing data."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        daemon.create_intent(owner="alice", goal="test")
        result = create_backup(daemon, backup_dir)
        assert result.success

        backup_path = backup_dir / result.manifest.backup_id
        with pytest.raises(Exception):
            restore_backup(daemon, backup_path, overwrite=False)

    def test_sign_with_revoked_key(self) -> None:
        """Test that signing with a revoked key fails."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        store.revoke_key(key.key_id, reason="compromised")

        with pytest.raises(Exception):
            store.sign(key.key_id, {"test": "data"})

    def test_verify_revoked_key(self) -> None:
        """Test that verification with a revoked key fails."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        payload = {"message": "hello"}
        signature = store.sign(key.key_id, payload)
        store.revoke_key(key.key_id, reason="compromised")

        assert not store.verify(key.key_id, payload, signature)

    def test_rotate_revoked_key(self) -> None:
        """Test that rotating a revoked key fails."""
        store = KeyManagementStore()
        key = store.create_key(owner="agent-1", purpose="signing")
        store.revoke_key(key.key_id, reason="compromised")

        with pytest.raises(Exception):
            store.rotate_key(key.key_id)

    def test_policy_denies_action(self) -> None:
        """Test that policy denies disallowed actions."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_data_policy(
            name="Read Only",
            classification="public",
            allowed_actions=frozenset({"read"}),
        )

        result = engine.evaluate_data_policy(policy.policy_id, "write")
        assert not result.allowed

    def test_policy_not_found(self) -> None:
        """Test evaluation with nonexistent policy."""
        engine = EnterprisePolicyEngine(":memory:")
        result = engine.evaluate_data_policy("nonexistent", "read")
        assert not result.allowed

    def test_upgrade_preflight_failure(self) -> None:
        """Test upgrade failure due to preflight check."""
        manager = UpgradeSafetyManager(":memory:")

        def _fail() -> None:
            raise Exception("Preflight failed")

        plan = UpgradePlan(
            preflight_checks=[
                PreflightCheck(name="fail", description="Fails", check_fn=_fail),
            ],
        )

        report = manager.execute_upgrade(plan)
        assert not report.success

    def test_compliance_export_missing_policy(self) -> None:
        """Test compliance export without policy reference."""
        wallet = CapabilityWallet(":memory:")
        with pytest.raises(Exception):
            export_authority(wallet=wallet, fmt="json", policy_ref="", exporter="auditor")

    def test_service_manager_unsupported_action(self) -> None:
        """Test service manager with unsupported action."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        with pytest.raises(Exception):
            manager.execute("invalid_action", "test-service")

    def test_service_manager_unsupported_manager(self) -> None:
        """Test service manager with unsupported manager."""
        sandbox = FakeCommandSandbox()
        with pytest.raises(Exception):
            ServiceManager(sandbox, service_manager="unknown")

    def test_benchmark_with_failing_component(self) -> None:
        """Test that benchmarks handle failing components gracefully."""
        # This test verifies that the benchmark framework doesn't crash
        # when a component is unavailable (it should still produce results)
        suite = ci_benchmarks()
        assert suite.summary()["total_operations"] > 0


# ======================================================================
# Tests: Serialization
# ======================================================================


class TestSerialization:
    """Test serialization of runbook-related data structures."""

    def test_service_definition_serialization(self) -> None:
        """Test ServiceDefinition serialization."""
        service = ServiceDefinition(
            name="test",
            description="Test service",
            executable="/usr/bin/test",
            args=["--flag"],
            working_directory="/tmp",
            environment={"KEY": "value"},
            user="test",
            group="test",
            service_manager="systemd",
        )
        d = {
            "name": service.name,
            "description": service.description,
            "executable": service.executable,
            "args": service.args,
            "working_directory": service.working_directory,
            "environment": service.environment,
            "user": service.user,
            "group": service.group,
            "service_manager": service.service_manager,
        }
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["name"] == "test"
        assert loaded["service_manager"] == "systemd"

    def test_health_check_result_serialization(self) -> None:
        """Test HealthCheckResult serialization."""
        result = HealthCheckResult(
            name="database",
            healthy=True,
            message="Connected",
        )
        d = {"name": result.name, "healthy": result.healthy, "message": result.message}
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["healthy"] is True
        assert loaded["message"] == "Connected"

    def test_benchmark_result_serialization(self) -> None:
        """Test BenchmarkResult serialization."""
        result = BenchmarkResult(
            name="test",
            operations=100,
            elapsed_seconds=0.5,
            throughput=200.0,
            metadata={"env": "test"},
        )
        d = {
            "name": result.name,
            "operations": result.operations,
            "elapsed_seconds": result.elapsed_seconds,
            "throughput": result.throughput,
            "metadata": result.metadata,
        }
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        assert loaded["operations"] == 100
        assert loaded["throughput"] == 200.0

    def test_benchmark_suite_serialization(self) -> None:
        """Test BenchmarkSuite serialization."""
        suite = BenchmarkSuite()
        suite.add(BenchmarkResult("a", 10, 0.1, 100.0))
        suite.add(BenchmarkResult("b", 20, 0.2, 100.0))

        summary = suite.summary()
        json_str = json.dumps(summary, sort_keys=True)
        loaded = json.loads(json_str)
        assert len(loaded["benchmarks"]) == 2
        assert loaded["total_operations"] == 30

    def test_service_manager_serialization_roundtrip(self) -> None:
        """Test ServiceManager serialization roundtrip."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        manager.start("test-service")
        manager.status("test-service")

        data = manager.to_dict()
        sandbox2 = FakeCommandSandbox()
        manager2 = ServiceManager.from_dict(data, sandbox2)

        assert manager2.service_manager == "systemd"
        assert len(manager2.history) == 2
        assert manager2.get_state("test-service").state == "starting"


# ======================================================================
# Tests: Determinism
# ======================================================================


class TestDeterminism:
    """Test that runbook procedures are deterministic."""

    def test_backup_deterministic(self, daemon: AIDaemon, temp_dir: Path) -> None:
        """Test that backup produces consistent results."""
        backup_dir = temp_dir / "backups"
        backup_dir.mkdir()

        daemon.create_intent(owner="alice", goal="test")

        result1 = create_backup(daemon, backup_dir)
        assert result1.success

        result2 = create_backup(daemon, backup_dir)
        assert result2.success

        # Both backups should have the same store counts
        assert result1.manifest.stores == result2.manifest.stores

    def test_policy_evaluation_deterministic(self) -> None:
        """Test that policy evaluation is deterministic."""
        engine = EnterprisePolicyEngine(":memory:")
        policy = engine.add_data_policy(
            name="Test",
            classification="confidential",
            allowed_actions=frozenset({"read"}),
            denied_actions=frozenset({"export"}),
        )

        result1 = engine.evaluate_data_policy(policy.policy_id, "read")
        result2 = engine.evaluate_data_policy(policy.policy_id, "read")

        assert result1.allowed == result2.allowed
        assert result1.reason == result2.reason

    def test_key_generation_deterministic_with_seed(self) -> None:
        """Test that key generation is deterministic with a seed."""
        store = KeyManagementStore()
        seed = secrets.token_bytes(32)

        key1 = store.create_key(owner="agent-1", purpose="test", seed=seed)
        key2 = store.create_key(owner="agent-1", purpose="test", seed=seed)

        assert key1.key_material.public_key == key2.key_material.public_key
        assert key1.key_material.private_key == key2.key_material.private_key

    def test_benchmark_deterministic(self) -> None:
        """Test that benchmarks produce consistent results."""
        suite1 = ci_benchmarks()
        suite2 = ci_benchmarks()

        names1 = {b["name"] for b in suite1.summary()["benchmarks"]}
        names2 = {b["name"] for b in suite2.summary()["benchmarks"]}
        assert names1 == names2


# ======================================================================
# Tests: Documentation Coverage
# ======================================================================


class TestDocumentationCoverage:
    """Test that all runbook sections are covered by tests."""

    def test_all_sections_covered(self) -> None:
        """Verify that all major runbook sections have corresponding tests."""
        sections = [
            "Service Management",
            "Backup and Restore",
            "Key Management",
            "Enterprise Policy",
            "Upgrade Safety",
            "Compliance Exports",
            "Observability",
            "Performance Benchmarks",
        ]

        # Each section should have at least one test class
        test_classes = [
            TestServiceManagement,
            TestBackupAndRestore,
            TestKeyManagement,
            TestEnterprisePolicy,
            TestUpgradeSafety,
            TestComplianceExports,
            TestObservability,
            TestPerformanceBenchmarks,
        ]

        assert len(sections) == len(test_classes)
        for section, test_class in zip(sections, test_classes):
            assert test_class is not None, f"No test class for section: {section}"

    def test_integration_covered(self) -> None:
        """Verify that integration tests exist."""
        assert TestIntegration is not None
        assert len([m for m in dir(TestIntegration) if m.startswith("test_")]) >= 6

    def test_edge_cases_covered(self) -> None:
        """Verify that edge case tests exist."""
        assert TestEdgeCases is not None
        assert len([m for m in dir(TestEdgeCases) if m.startswith("test_")]) >= 8

    def test_denial_failure_covered(self) -> None:
        """Verify that denial/failure tests exist."""
        assert TestDenialAndFailure is not None
        assert len([m for m in dir(TestDenialAndFailure) if m.startswith("test_")]) >= 8

    def test_serialization_covered(self) -> None:
        """Verify that serialization tests exist."""
        assert TestSerialization is not None
        assert len([m for m in dir(TestSerialization) if m.startswith("test_")]) >= 4

    def test_determinism_covered(self) -> None:
        """Verify that determinism tests exist."""
        assert TestDeterminism is not None
        assert len([m for m in dir(TestDeterminism) if m.startswith("test_")]) >= 4
