"""
Tests for the disaster recovery runbook scenarios.
"""

import json
import tempfile
import unittest
from pathlib import Path
from typing import Optional

from agent_environment_lab.ai_native.disaster_recovery_runbook_tests import (
    runbook_restore,
    runbook_key_loss,
    runbook_corrupted_store,
    runbook_failed_migration,
    runbook_revoked_peer,
    runbook_emergency_stop,
    DisasterRecoveryTestResult,
    StepResult,
)
from agent_environment_lab.ai_native.backup_restore import BackupEngine, RestoreEngine
from agent_environment_lab.ai_native.key_management import (
    KeyManagementStore,
    KeyPolicy,
    default_key_policy,
)
from agent_environment_lab.ai_native.upgrade_safety import (
    UpgradeSafetyManager,
)
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card, verify_card
from agent_environment_lab.ai_native.mesh_router import MeshRouter, RouteRequest
from agent_environment_lab.ai_native.service_management import (
    ServiceManager,
    ServiceManagementPolicy,
    ServiceState,
)
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy, CommandResult
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.namespace import NamespaceCatalog
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market import AgentMarket


def _make_mock_daemon():
    """Create a daemon-like object with in-memory stores for testing."""
    intents = IntentCellStore(":memory:")
    capsules = StateCapsuleStore(":memory:")
    wallet = CapabilityWallet(":memory:")
    contracts = ContractStore(":memory:")
    instruments = InstrumentRegistry(":memory:")
    ledger = CausalLedger(":memory:")
    namespace = NamespaceCatalog(":memory:")

    # Seed an intent (the capsule store is left empty; backup/restore tests
    # do not require any pre-existing capsules).
    intents.create(owner="tester", goal="test restore")

    return type(
        "MockDaemon",
        (),
        {
            "intents": intents,
            "capsules": capsules,
            "wallet": wallet,
            "contracts": contracts,
            "instruments": instruments,
            "ledger": ledger,
            "namespace": namespace,
            "identity_store": None,
        },
    )()


class TestDisasterRecoveryRunbookTests(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.backup_root = Path(self.temp_dir.name) / "backups"
        self.backup_root.mkdir(parents=True, exist_ok=True)
        self.daemon = _make_mock_daemon()

        # Key management
        self.key_store = KeyManagementStore()
        self.key = self.key_store.create_key(
            owner="admin",
            purpose="disaster-recovery-test",
            ttl_seconds=None,
        )
        self.recovery_key = b"a" * 32

        # Upgrade safety
        self.upgrade_db = Path(self.temp_dir.name) / "upgrade.db"
        self.upgrade_manager = UpgradeSafetyManager(str(self.upgrade_db))

        # Peer discovery and router
        self.peer_registry = PeerRegistry(":memory:")
        # Need reputation ledger and market for MeshRouter
        rep_ledger = ReputationLedger(":memory:")
        market = AgentMarket(":memory:")
        self.router = MeshRouter(
            peer_registry=self.peer_registry,
            reputation_ledger=rep_ledger,
            agent_market=market,
        )
        self.revoked_agent_id = "revoked_agent"

        # Service management: sandbox that allows commands
        allow_policy = CommandPolicy(blocked_commands=())
        sandbox = CommandSandbox(policy=allow_policy)
        self.service_manager = ServiceManager(
            sandbox=sandbox,
            policy=ServiceManagementPolicy(require_capability=False),
        )
        self.service_name = "emergency_service"

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_restore_success(self):
        result = runbook_restore(
            self.daemon,
            self.backup_root,
            overwrite=True,
        )
        self.assertTrue(result.overall_success, f"Restore failed: {result.error}")
        self.assertEqual(len(result.steps), 4)  # backup, corrupt, restore, check
        # Check that each step succeeded
        for step in result.steps:
            self.assertTrue(step.success, f"Step {step.step_name} failed")

    def test_restore_fail_on_missing_backup(self):
        # Remove backup directory
        bad_result = runbook_restore(
            self.daemon,
            Path(self.temp_dir.name) / "nonexistent",
        )
        self.assertFalse(bad_result.overall_success)

    def test_key_loss_recovery(self):
        result = runbook_key_loss(
            self.key_store,
            self.key.key_id,
            self.recovery_key,
            policy=default_key_policy(),
        )
        self.assertTrue(result.overall_success, f"Key loss recovery failed: {result.error}")
        step_names = [s.step_name for s in result.steps]
        self.assertIn("create_backup_envelope", step_names)
        self.assertIn("revoke_key", step_names)
        self.assertIn("recover_key", step_names)

    def test_key_loss_recovery_policy_denial(self):
        strict_policy = KeyPolicy(allow_recovery=False)
        key2 = self.key_store.create_key(owner="admin", purpose="test", policy=strict_policy)
        with self.assertRaises(Exception):
            result = runbook_key_loss(
                self.key_store,
                key2.key_id,
                self.recovery_key,
                policy=strict_policy,
            )
            self.assertFalse(result.overall_success)
            self.assertIn("Policy denied", result.error)

    def test_corrupted_store_detected(self):
        result = runbook_corrupted_store(
            self.daemon,
            self.backup_root,
            corrupt_store_name="intents",
        )
        self.assertTrue(result.overall_success)
        restore_step = result.steps[2]
        self.assertTrue(restore_step.success, f"restore_attempt step should succeed (corruption detection)")
        health_step = result.steps[3]
        self.assertTrue(health_step.success)

    def test_failed_migration_rollback(self):
        self.assertEqual(len(self.upgrade_manager.get_applied_migrations()), 0)
        result = runbook_failed_migration(
            self.upgrade_manager,
            self.upgrade_db,
            rollback_plan=type("RollbackPlan", (), {"migrations_to_revert": ("bad_migration",), "revert_statements": {"bad_migration": ()}})(),
        )
        self.assertTrue(result.overall_success, f"Failed migration test failed: {result.error}")
        self.assertEqual(len(self.upgrade_manager.get_applied_migrations()), 0)

    def test_failed_migration_without_rollback(self):
        result = runbook_failed_migration(
            self.upgrade_manager,
            self.upgrade_db,
        )
        final = self.upgrade_manager.get_applied_migrations()
        self.assertEqual(len(final), 0)

    def test_revoked_peer_route_denied(self):
        result = runbook_revoked_peer(
            self.peer_registry,
            self.router,
            self.revoked_agent_id,
        )
        self.assertTrue(result.overall_success, f"Revoked peer test failed: {result.error}")

    def test_emergency_stop_success(self):
        # Replace the sandbox with a mock that returns success for the stop command
        mock_sandbox = type("MockSandbox", (), {
            "run": lambda self, cmd, timeout=None: CommandResult(
                returncode=0, stdout="mock success", stderr="", blocked=False
            ),
        })()
        original_sandbox = self.service_manager._sandbox
        self.service_manager._sandbox = mock_sandbox
        try:
            result = runbook_emergency_stop(
                self.service_manager,
                self.service_name,
                grant_id=None,
            )
            self.assertTrue(result.overall_success, f"Emergency stop failed: {result.error}")
            self.assertEqual(self.service_manager.get_state(self.service_name).state, "stopped")
        finally:
            self.service_manager._sandbox = original_sandbox

    def test_emergency_stop_capability_denied(self):
        # Create a sandbox that blocks everything
        deny_policy = CommandPolicy(blocked_commands=("*",))
        deny_sandbox = CommandSandbox(policy=deny_policy)
        deny_manager = ServiceManager(
            sandbox=deny_sandbox,
            policy=ServiceManagementPolicy(require_capability=False),
        )
        # Force running state using the proper ServiceState object
        deny_manager.set_state(ServiceState(name=self.service_name, state="running"))
        result = runbook_emergency_stop(deny_manager, self.service_name)
        # Should produce overall failure because stop command fails
        self.assertFalse(result.overall_success)

    def test_serialization_roundtrip(self):
        original = DisasterRecoveryTestResult(
            scenario_name="test",
            overall_success=True,
            steps=[StepResult(step_name="step1", success=True)],
        )
        data = original.to_dict()
        restored = DisasterRecoveryTestResult.from_dict(data)
        self.assertEqual(original, restored)

    def test_edge_case_no_stores(self):
        # Create a daemon with fresh empty stores (no initial data)
        stores = {
            "intents": IntentCellStore(":memory:"),
            "capsules": StateCapsuleStore(":memory:"),
            "wallet": CapabilityWallet(":memory:"),
            "contracts": ContractStore(":memory:"),
            "instruments": InstrumentRegistry(":memory:"),
            "ledger": CausalLedger(":memory:"),
            "namespace": NamespaceCatalog(":memory:"),
            "identity_store": None,
        }
        empty_daemon = type("MockDaemon", (), stores)()
        result = runbook_restore(empty_daemon, self.backup_root)
        self.assertTrue(result.overall_success, f"Restore on empty daemon failed: {result.error}")


if __name__ == "__main__":
    unittest.main()
