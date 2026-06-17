"""Tests for the operator acceptance suite."""

import json
import tempfile
from pathlib import Path
from typing import Any, Dict

import pytest

from agent_environment_lab.ai_native.operator_acceptance_suite import (
    OperatorAcceptanceSuite,
    WorkflowResult,
    AcceptanceSuiteResult,
    run_default_acceptance_suite,
)
from agent_environment_lab.ai_native.install_profile_validator import (
    InstallProfile,
    MissingRequiredFieldError,
)
from agent_environment_lab.ai_native.service_management import (
    ServiceManager,
    ServiceManagementPolicy,
    ServiceState,
    CapabilityDeniedError,
)
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy
from agent_environment_lab.ai_native.backup_restore import BackupEngine, RestoreEngine
from agent_environment_lab.ai_native.upgrade_safety import (
    UpgradeSafetyManager,
    UpgradePlan,
    PreflightCheck,
    UpgradeReport,
)
from agent_environment_lab.ai_native.key_management import KeyManagementStore
from agent_environment_lab.ai_native.observability import ObservabilityFacade
from agent_environment_lab.ai_native.compliance_exports import ExportManifest
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.namespace import NamespaceCatalog
from agent_environment_lab.ai_native.proof_model import Proof, create_proof


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _test_daemon():
    """Create a minimal daemon-like object with in-memory stores."""
    intents = IntentCellStore(":memory:")
    capsules = StateCapsuleStore(":memory:")
    wallet = CapabilityWallet(":memory:")
    contracts = ContractStore(":memory:")
    instruments = InstrumentRegistry(":memory:")
    ledger = CausalLedger(":memory:")
    namespace = NamespaceCatalog(":memory:")

    # Populate minimal data (intent) for non-empty backups
    intents.create(owner="test", goal="acceptance test")

    return type("Daemon", (), {
        "intents": intents,
        "capsules": capsules,
        "wallet": wallet,
        "contracts": contracts,
        "instruments": instruments,
        "ledger": ledger,
        "namespace": namespace,
        "identity_store": None,
    })()

def _allow_all_sandbox():
    return CommandSandbox(policy=CommandPolicy(blocked_commands=()))

def _service_manager():
    return ServiceManager(sandbox=_allow_all_sandbox(), policy=ServiceManagementPolicy(require_capability=False))

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestInstallProfileWorkflow:
    def test_valid_profile(self):
        suite = OperatorAcceptanceSuite()
        profile = {
            "profile_type": "local",
            "name": "test-local",
            "version": "1.0.0",
            "port": 8080,
        }
        result = suite.verify_install_profile(profile)
        assert result.success
        assert result.details["profile_type"] == "local"

    def test_invalid_profile(self):
        suite = OperatorAcceptanceSuite()
        result = suite.verify_install_profile({})
        assert not result.success
        assert isinstance(result.error, str)

    def test_causal_ledger_records_transition(self):
        ledger = CausalLedger(":memory:")
        suite = OperatorAcceptanceSuite(causal_ledger=ledger)
        suite.verify_install_profile({"profile_type": "local", "name": "ok", "version": "1"})
        events = ledger.replay()
        assert any("operator_acceptance:install_profile" == e.event_type for e in events)


class TestServiceWorkflows:
    def test_start_stop_success(self):
        cm = _service_manager()
        suite = OperatorAcceptanceSuite()
        svc = "test-daemon"
        cm.set_state(ServiceState(name=svc, state="stopped"))
        start_res = suite.verify_service_start(cm, svc)
        assert start_res.success
        stop_res = suite.verify_service_stop(cm, svc)
        assert stop_res.success

    def test_start_denied_capability(self):
        # Create a sandbox that blocks all commands
        deny_policy = CommandPolicy(blocked_commands=("*",))
        deny_sandbox = CommandSandbox(policy=deny_policy)
        cm = ServiceManager(sandbox=deny_sandbox, policy=ServiceManagementPolicy(require_capability=False))
        suite = OperatorAcceptanceSuite()
        svc = "blocked"
        cm.set_state(ServiceState(name=svc, state="stopped"))
        result = suite.verify_service_start(cm, svc)
        assert not result.success
        assert "blocked" in result.error.lower() or result.error

    def test_stop_denied_capability(self):
        # Similar setup
        deny_policy = CommandPolicy(blocked_commands=("*",))
        deny_sandbox = CommandSandbox(policy=deny_policy)
        cm = ServiceManager(sandbox=deny_sandbox, policy=ServiceManagementPolicy(require_capability=False))
        suite = OperatorAcceptanceSuite()
        svc = "blocked"
        cm.set_state(ServiceState(name=svc, state="running"))
        result = suite.verify_service_stop(cm, svc)
        assert not result.success


class TestBackupRestoreWorkflows:
    def test_backup_and_restore(self):
        daemon = _test_daemon()
        suite = OperatorAcceptanceSuite()
        with tempfile.TemporaryDirectory() as tmp:
            backup_out = Path(tmp) / "backups"
            backup_out.mkdir()
            # Backup
            backup_result = suite.verify_backup(daemon, str(backup_out))
            assert backup_result.success
            # Now corrupt the intents store by replacing it
            daemon.intents = IntentCellStore(":memory:")
            # Restore from the backup we just created
            backups = list_backups(str(backup_out))
            assert len(backups) == 1
            restore_result = suite.verify_restore(daemon, backups[0]["path"], overwrite=True)
            assert restore_result.success
            assert restore_result.details["records_restored"] > 0

    def test_backup_requires_policy_check(self):
        daemon = _test_daemon()
        # Suite with a policy check that denies if no token
        def policy(action, ctx):
            if not ctx.get("token"):
                raise PermissionError("no token")
        suite = OperatorAcceptanceSuite(policy_check=policy)
        with tempfile.TemporaryDirectory() as tmp:
            result = suite.verify_backup(daemon, tmp)
            assert not result.success
            assert "token" in result.error.lower()

    def test_restore_policy_check(self):
        daemon = _test_daemon()
        suite_no_token = OperatorAcceptanceSuite(policy_check=lambda a, c: (_ for _ in ()).throw(PermissionError("denied")))
        with tempfile.TemporaryDirectory() as tmp:
            backup_out = Path(tmp) / "backups"
            backup_out.mkdir()
            engine = BackupEngine(backup_out)
            engine.backup_all(daemon)
            backups = list_backups(str(backup_out))
            result = suite_no_token.verify_restore(daemon, backups[0]["path"])
            assert not result.success
            assert "denied" in result.error.lower()

    def test_restore_integrity_failure(self):
        daemon = _test_daemon()
        suite = OperatorAcceptanceSuite()
        with tempfile.TemporaryDirectory() as tmp:
            backup_out = Path(tmp) / "backups"
            backup_out.mkdir()
            engine = BackupEngine(backup_out)
            engine.backup_all(daemon)
            backups = list_backups(str(backup_out))
            # Corrupt the backup
            corrupt_dir = Path(backups[0]["path"])
            (corrupt_dir / "intents.json").write_text("not json")
            result = suite.verify_restore(daemon, str(corrupt_dir), overwrite=True)
            assert not result.success
            assert "integrity" in result.error.lower() or "failed" in result.error.lower()


def list_backups(root):
    from agent_environment_lab.ai_native.backup_restore import list_backups as _list
    return _list(root)


class TestUpgradeWorkflow:
    def test_upgrade_success(self):
        from agent_environment_lab.ai_native.upgrade_safety import make_store_integrity_check
        with tempfile.NamedTemporaryFile(delete=False) as db_file:
            db_path = db_file.name
        import sqlite3
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE IF NOT EXISTS ai_native_migrations (id TEXT PRIMARY KEY, description TEXT, checksum TEXT, applied_at TEXT)")
        conn.commit()
        conn.close()
        upgrade_mgr = UpgradeSafetyManager(db_path)
        plan = UpgradePlan(
            preflight_checks=(PreflightCheck("check1", "always pass", lambda: None),),
            migrations=(),
            compatibility_tests=(),
        )
        suite = OperatorAcceptanceSuite()
        result = suite.verify_upgrade(upgrade_mgr, plan)
        assert result.success
        upgrade_mgr.close()

    def test_upgrade_preflight_failure(self):
        with tempfile.NamedTemporaryFile(delete=False) as db_file:
            db_path = db_file.name
        import sqlite3
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE IF NOT EXISTS ai_native_migrations (id TEXT PRIMARY KEY, description TEXT, checksum TEXT, applied_at TEXT)")
        conn.commit()
        conn.close()
        upgrade_mgr = UpgradeSafetyManager(db_path)
        def fail_fn():
            raise Exception("preflight failed")
        plan = UpgradePlan(
            preflight_checks=(PreflightCheck("fail", "always fail", fail_fn),),
        )
        suite = OperatorAcceptanceSuite()
        result = suite.verify_upgrade(upgrade_mgr, plan)
        assert not result.success
        assert "preflight" in result.error.lower() or any(not r[1] for r in result.details["preflight"])
        upgrade_mgr.close()


class TestObservabilityWorkflow:
    def test_healthy(self):
        obs = ObservabilityFacade()
        suite = OperatorAcceptanceSuite()
        result = suite.verify_observability(obs)
        assert result.success

    def test_unhealthy_after_check_failure(self):
        obs = ObservabilityFacade()
        obs.register_health_check("failing", lambda: HealthCheckResult(name="failing", healthy=False, message="fail"))
        suite = OperatorAcceptanceSuite()
        result = suite.verify_observability(obs)
        assert not result.success

    def test_required_metrics_missing(self):
        obs = ObservabilityFacade()
        suite = OperatorAcceptanceSuite()
        result = suite.verify_observability(obs, required_metrics=["nonexistent_metric"])
        assert not result.success
        assert "missing" in str(result.details)


class TestKeyRotationWorkflow:
    def test_success(self):
        store = KeyManagementStore()
        key = store.create_key(owner="tester", purpose="rotation")
        suite = OperatorAcceptanceSuite()
        result = suite.verify_key_rotation(store, key.key_id)
        assert result.success
        new_id = result.details["new_key_id"]
        assert store.get_key(new_id).state == "active"
        assert store.get_key(key.key_id).state == "rotated"

    def test_failure_on_nonexistent_key(self):
        store = KeyManagementStore()
        suite = OperatorAcceptanceSuite()
        result = suite.verify_key_rotation(store, "ghost")
        assert not result.success
        assert "not found" in result.error.lower()

    def test_policy_denies_rotation(self):
        store = KeyManagementStore()
        key = store.create_key(owner="tester", purpose="rotation")
        strict_policy = KeyPolicy(allow_rotation=False)
        suite = OperatorAcceptanceSuite()
        result = suite.verify_key_rotation(store, key.key_id, policy=strict_policy)
        assert not result.success
        assert "not allowed" in result.error.lower()


class TestComplianceExportWorkflow:
    def test_export_requires_policy_ref(self):
        suite = OperatorAcceptanceSuite()
        # Without a policy ref, the method should fail (no wallet check unless wallet configured)
        wallet = CapabilityWallet(":memory:")
        ledger = CausalLedger(":memory:")
        contract_store = ContractStore(":memory:")
        proofs = []
        result = suite.verify_compliance_export(wallet, ledger, contract_store, proofs, policy_ref="")
        # This will fail because export_all requires policy_ref
        assert not result.success
        assert "policy_ref" in result.error.lower()

    def test_export_success(self):
        # Set up some data
        wallet = CapabilityWallet(":memory:")
        wallet.issue_for_intent(intent_id="int1", subject="agent1", adapter="*", allowed_actions=("*",))
        ledger = CausalLedger(":memory:")
        ledger.append(event_type="test", actor_id="a1", intent_id="int1", object_ref="ai://capsule/1", authority_ref="")
        contract_store = ContractStore(":memory:")
        contract_store.create_draft(requester_id="r1", provider_id="p1", task="test", price=10)
        proofs = [create_proof(claim="proof1")]
        suite = OperatorAcceptanceSuite()
        result = suite.verify_compliance_export(
            wallet, ledger, contract_store, proofs, policy_ref="ai://capability/export"
        )
        assert result.success
        assert result.details["format"] == "json"

    def test_export_denied_by_wallet(self):
        from agent_environment_lab.models import Action
        class MockWallet:
            def __init__(self):
                self.calls = []
            def authorize_action(self, grant_id, action, adapter_name):
                self.calls.append((grant_id, action, adapter_name))
                return type("Decision", (), {"allowed": False, "reason": "denied for test"})()
        wallet = MockWallet()
        ledger = CausalLedger(":memory:")
        contract_store = ContractStore(":memory:")
        suite = OperatorAcceptanceSuite(capability_wallet=wallet)
        result = suite.verify_compliance_export(
            wallet, ledger, contract_store, [], policy_ref="some_ref"
        )
        assert not result.success
        assert "denied" in result.error.lower()


class TestRunAll:
    def test_run_all_with_valid_config(self):
        daemon = _test_daemon()
        key_store = KeyManagementStore()
        key = key_store.create_key(owner="admin", purpose="acceptance")
        with tempfile.TemporaryDirectory() as tmp:
            backup_out = Path(tmp) / "backups"
            backup_out.mkdir()
            # run_default_acceptance_suite excludes service_start/stop (no obs_facade, etc)
            # but we'll test a partial run_all
            suite = OperatorAcceptanceSuite(
                # no causal ledger for simplicity
            )
            result = suite.run_all(
                install_profile={"profile_type": "local", "name": "test", "version": "1.0"},
                service_manager=_service_manager(),
                service_name="ai-service",
                daemon=daemon,
                backup_output_dir=str(backup_out),
                backup_dir=None,  # no restore
                upgrade_manager=None,
                upgrad_plan=None,
                obs_facade=None,
                key_store=key_store,
                key_id=key.key_id,
                wallet=None,
                ledger=None,
                contract_store=None,
                proofs=None,
                policy_ref="",
            )
            assert result.all_passed
            assert "install" in result.workflows
            assert result.workflows["install"].success

    def test_run_all_failure_propagates(self):
        suite = OperatorAcceptanceSuite()
        result = suite.run_all(
            install_profile={"profile_type": "invalid"},  # will fail
            service_manager=None, service_name="", daemon=None,
            backup_output_dir=None, backup_dir=None,
            upgrade_manager=None, upgrade_plan=None,
            obs_facade=None, key_store=None, key_id="",
            wallet=None, ledger=None, contract_store=None, proofs=None,
            policy_ref="",
        )
        assert not result.all_passed
        # Should have install failure
        assert "install" in result.workflows
        assert not result.workflows["install"].success


class TestSerialization:
    def test_workflow_result_roundtrip(self):
        original = WorkflowResult(
            workflow="test_workflow",
            success=True,
            message="ok",
            details={"count": 5},
            state_transitions=[{"before": 0, "after": 1}],
        )
        data = original.to_dict()
        restored = WorkflowResult.from_dict(data)
        assert restored.workflow == original.workflow
        assert restored.success == original.success
        assert restored.details == original.details
        assert restored.state_transitions == original.state_transitions

    def test_acceptance_suite_result_roundtrip(self):
        wf = WorkflowResult(workflow="wf1", success=False, error="failed")
        suite_result = AcceptanceSuiteResult(
            suite_id="s1",
            workflows={"wf1": wf},
            all_passed=False,
            error="some failure",
        )
        data = suite_result.to_dict()
        restored = AcceptanceSuiteResult.from_dict(data)
        assert restored.suite_id == suite_result.suite_id
        assert not restored.all_passed
        assert restored.workflows["wf1"].error == "failed"

    def test_workflow_result_json(self):
        wf = WorkflowResult(workflow="w", success=True)
        js = json.dumps(wf.to_dict(), sort_keys=True)
        loaded = json.loads(js)
        assert loaded["workflow"] == "w"


class TestEdgeCases:
    def test_empty_daemon_backup(self):
        # Daemon with empty stores
        empty_daemon = type("EmptyDaemon", (), {
            "intents": IntentCellStore(":memory:"),
            "capsules": StateCapsuleStore(":memory:"),
            "wallet": CapabilityWallet(":memory:"),
            "contracts": ContractStore(":memory:"),
            "instruments": InstrumentRegistry(":memory:"),
            "ledger": CausalLedger(":memory:"),
            "namespace": NamespaceCatalog(":memory:"),
            "identity_store": None,
        })()
        suite = OperatorAcceptanceSuite()
        with tempfile.TemporaryDirectory() as tmp:
            result = suite.verify_backup(empty_daemon, tmp)
            assert result.success
            backups = list_backups(tmp)
            assert len(backups) == 1
            # Verify integrity (should pass)
            engine = RestoreEngine(backups[0]["path"])
            assert engine.verify_integrity()

    def test_nonexistent_backup_dir_for_restore(self):
        daemon = _test_daemon()
        suite = OperatorAcceptanceSuite()
        result = suite.verify_restore(daemon, "/nonexistent/dir")
        assert not result.success
        assert "not found" in result.error.lower() or "manifest" in result.error.lower()

    def test_non_serializable_details_handled(self):
        # Ensure that WorkflowResult to_dict works even with non-serializable details
        import datetime
        wf = WorkflowResult(
            workflow="edge", success=True, details={"now": datetime.datetime.now()}
        )
        # Should not raise
        d = wf.to_dict()
        assert "now" in d["details"]
