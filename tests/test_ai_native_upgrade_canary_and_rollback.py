"""
Tests for upgrade_canary_and_rollback module.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

from agent_environment_lab.ai_native.upgrade_safety import (
    UpgradeSafetyManager,
    PreflightCheck,
    PreflightResult,
    CompatibilityTest,
    CompatibilityResult,
    RollbackPlan,
    make_store_integrity_check,
    make_migration_checksum_check,
    make_data_integrity_test,
)
from agent_environment_lab.ai_native.migrations import Migration, MigrationRunner
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.upgrade_canary_and_rollback import (
    CanaryDeploymentConfig,
    CanaryDeploymentError,
    CanaryPhase,
    CanaryOrchestrator,
    CanaryState,
    FailureReport,
    InvalidStateTransitionError,
    PolicyDeniedError,
    RollbackReport,
    CanaryCheckResult,
    create_default_preflight_checks,
    create_basic_canary_checks,
    create_basic_compatibility_tests,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_temp_db() -> str:
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    return path


def _create_tables(db_path: str) -> None:
    """Create minimal tables needed by UpgradeSafetyManager."""
    import sqlite3
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS ai_native_migrations (
            id TEXT PRIMARY KEY,
            description TEXT NOT NULL DEFAULT '',
            checksum TEXT NOT NULL DEFAULT '',
            applied_at TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.commit()
    conn.close()


def _simple_migration(mid: str, sql: str) -> Migration:
    return Migration(id=mid, statements=(sql,), description="test migration")


def _simple_rollback_plan(migrations_to_revert, revert_sql) -> RollbackPlan:
    return RollbackPlan(
        migrations_to_revert=tuple(migrations_to_revert),
        revert_statements={mid: (revert_sql,) for mid in migrations_to_revert},
    )


# ---------------------------------------------------------------------------
# Test Cases
# ---------------------------------------------------------------------------


class TestCanaryOrchestratorSuccessPath(unittest.TestCase):

    def setUp(self):
        self.db_path = _make_temp_db()
        _create_tables(self.db_path)
        self.ledger_path = _make_temp_db()
        self.upgrade_manager = UpgradeSafetyManager(self.db_path)
        self.ledger = CausalLedger(db_path=self.ledger_path)
        self.orchestrator = CanaryOrchestrator(
            self.upgrade_manager, self.ledger, auth_check=None
        )

    def tearDown(self):
        try:
            self.upgrade_manager.close()
        except Exception:
            pass
        try:
            self.ledger.close()
        except Exception:
            pass
        try:
            os.unlink(self.db_path)
        except Exception:
            pass
        try:
            os.unlink(self.ledger_path)
        except Exception:
            pass

    def test_full_successful_canary_and_promote(self):
        # Create a preflight check that passes
        preflight = PreflightCheck(
            name="test_preflight",
            description="always passes",
            check_fn=lambda: None,
        )
        canary_test = CompatibilityTest(
            name="canary_smoke",
            description="canary smoke test",
            test_fn=lambda: None,
        )
        compat_test = CompatibilityTest(
            name="post_upgrade_compat",
            description="post-upgrade compat",
            test_fn=lambda: None,
        )
        migration = _simple_migration("m1", "SELECT 1")
        config = CanaryDeploymentConfig(
            target_version="2.0.0",
            preflight_checks=(preflight,),
            canary_checks=(canary_test,),
            compatibility_tests=(compat_test,),
            migrations=(migration,),
            rollback_plan=None,
        )

        # start deployment
        state = self.orchestrator.start_deployment(config)
        self.assertEqual(state.state, CanaryPhase.PRECHECK)
        self.assertIsNotNone(state.deployment_id)

        # deploy canary
        state = self.orchestrator.deploy_canary()
        self.assertEqual(state.state, CanaryPhase.CANARY_CHECK)
        self.assertEqual(len(state.canary_results), 1)
        self.assertTrue(all(r.passed for r in state.canary_results))

        # promote
        state = self.orchestrator.promote_to_full()
        self.assertEqual(state.state, CanaryPhase.COMPLETE)
        self.assertEqual(len(state.promote_results), 1)
        self.assertTrue(all(r.passed for r in state.promote_results))

        # verify migration was applied
        applied = self.upgrade_manager.get_applied_migrations()
        self.assertIn("m1", applied)


class TestCanaryOrchestratorFailureAndRollback(unittest.TestCase):

    def setUp(self):
        self.db_path = _make_temp_db()
        _create_tables(self.db_path)
        self.ledger_path = _make_temp_db()
        self.upgrade_manager = UpgradeSafetyManager(self.db_path)
        self.ledger = CausalLedger(db_path=self.ledger_path)
        self.orchestrator = CanaryOrchestrator(
            self.upgrade_manager, self.ledger, auth_check=None
        )

    def tearDown(self):
        try:
            self.upgrade_manager.close()
        except Exception:
            pass
        try:
            self.ledger.close()
        except Exception:
            pass
        try:
            os.unlink(self.db_path)
        except Exception:
            pass
        try:
            os.unlink(self.ledger_path)
        except Exception:
            pass

    def test_preflight_failure_causes_failed_state(self):
        preflight = PreflightCheck(
            name="failing_preflight",
            description="always fails",
            check_fn=lambda: (_ for _ in ()).throw(Exception("fail")),
        )
        config = CanaryDeploymentConfig(
            target_version="1.0",
            preflight_checks=(preflight,),
        )
        state = self.orchestrator.start_deployment(config)
        self.assertEqual(state.state, CanaryPhase.FAILED)
        self.assertIsNotNone(state.failure_report)
        self.assertIn("Preflight checks failed", state.failure_report.error_message)

    def test_canary_check_failure_triggers_rollback(self):
        preflight = PreflightCheck(
            name="pass", description="pass", check_fn=lambda: None,
        )
        canary_fail = CompatibilityTest(
            name="failing_canary",
            description="always fails",
            test_fn=lambda: (_ for _ in ()).throw(Exception("canary fail")),
        )
        rollback_plan = _simple_rollback_plan(("m1",), "SELECT 1")
        config = CanaryDeploymentConfig(
            target_version="1.0",
            preflight_checks=(preflight,),
            canary_checks=(canary_fail,),
            rollback_plan=rollback_plan,
        )

        self.orchestrator.start_deployment(config)
        state = self.orchestrator.deploy_canary()
        self.assertEqual(state.state, CanaryPhase.FAILED)
        self.assertIn("Canary checks failed", state.failure_report.error_message)
        rb = state.rollback_report
        self.assertIsNotNone(rb)
        self.assertTrue(rb.success)
        self.assertIn("m1", rb.reverted_migration_ids)

    def test_promote_compatibility_failure_triggers_rollback(self):
        preflight = PreflightCheck(
            name="pass", description="pass", check_fn=lambda: None,
        )
        canary_ok = CompatibilityTest(
            name="ok", description="ok", test_fn=lambda: None,
        )
        compat_fail = CompatibilityTest(
            name="fail", description="fail",
            test_fn=lambda: (_ for _ in ()).throw(Exception("compat fail")),
        )
        migration = _simple_migration("m1", "SELECT 1")
        rollback_plan = _simple_rollback_plan(("m1",), "SELECT 1")
        config = CanaryDeploymentConfig(
            target_version="2.0",
            preflight_checks=(preflight,),
            canary_checks=(canary_ok,),
            compatibility_tests=(compat_fail,),
            migrations=(migration,),
            rollback_plan=rollback_plan,
        )
        self.orchestrator.start_deployment(config)
        self.orchestrator.deploy_canary()
        state = self.orchestrator.promote_to_full()
        self.assertEqual(state.state, CanaryPhase.FAILED)
        self.assertIn("Compatibility tests failed", state.failure_report.error_message)
        rb = state.rollback_report
        self.assertIsNotNone(rb)
        self.assertTrue(rb.success)
        # migration should have been applied but then rolled back
        applied = self.upgrade_manager.get_applied_migrations()
        self.assertNotIn("m1", applied)


class TestStateMachineTransitions(unittest.TestCase):

    def setUp(self):
        self.db_path = _make_temp_db()
        _create_tables(self.db_path)
        self.ledger_path = _make_temp_db()
        self.ledger = CausalLedger(db_path=self.ledger_path)
        self.upgrade_manager = UpgradeSafetyManager(self.db_path)
        self.orchestrator = CanaryOrchestrator(
            self.upgrade_manager, self.ledger, auth_check=None
        )

    def tearDown(self):
        try:
            self.upgrade_manager.close()
        except Exception:
            pass
        try:
            self.ledger.close()
        except Exception:
            pass
        try:
            os.unlink(self.db_path)
        except Exception:
            pass
        try:
            os.unlink(self.ledger_path)
        except Exception:
            pass

    def test_cannot_deploy_canary_before_precheck(self):
        with self.assertRaises(InvalidStateTransitionError):
            self.orchestrator.deploy_canary()

    def test_cannot_promote_before_canary_check(self):
        # skip to precheck
        config = CanaryDeploymentConfig(
            target_version="1.0",
            preflight_checks=(PreflightCheck("ok", "", lambda: None),),
        )
        self.orchestrator.start_deployment(config)
        with self.assertRaises(InvalidStateTransitionError):
            self.orchestrator.promote_to_full()

    def test_cannot_start_twice(self):
        config = CanaryDeploymentConfig(
            target_version="1.0",
            preflight_checks=(PreflightCheck("ok", "", lambda: None),),
        )
        self.orchestrator.start_deployment(config)
        with self.assertRaises(InvalidStateTransitionError):
            self.orchestrator.start_deployment(config)


class TestAuthorityCheck(unittest.TestCase):

    def setUp(self):
        self.db_path = _make_temp_db()
        _create_tables(self.db_path)
        self.ledger_path = _make_temp_db()
        self.ledger = CausalLedger(db_path=self.ledger_path)
        self.upgrade_manager = UpgradeSafetyManager(self.db_path)

    def tearDown(self):
        try:
            self.upgrade_manager.close()
        except Exception:
            pass
        try:
            self.ledger.close()
        except Exception:
            pass
        try:
            os.unlink(self.db_path)
        except Exception:
            pass
        try:
            os.unlink(self.ledger_path)
        except Exception:
            pass

    def _deny_auth(self, action: str, token: Optional[str]) -> None:
        if not token:
            raise PolicyDeniedError(action, "missing capability token")

    def test_start_deployment_requires_authority(self):
        orchestrator = CanaryOrchestrator(
            self.upgrade_manager, self.ledger, auth_check=self._deny_auth,
        )
        # without token the start should raise
        config_no_token = CanaryDeploymentConfig(
            target_version="1.0",
            preflight_checks=(PreflightCheck("ok", "", lambda: None),),
            required_authority=None,
        )
        with self.assertRaises(PolicyDeniedError):
            orchestrator.start_deployment(config_no_token)

        # with token it should succeed
        orchestrator2 = CanaryOrchestrator(
            self.upgrade_manager, self.ledger, auth_check=self._deny_auth,
        )
        config_with_token = CanaryDeploymentConfig(
            target_version="1.0",
            preflight_checks=(PreflightCheck("ok", "", lambda: None),),
            required_authority="my_token",
        )
        state = orchestrator2.start_deployment(config_with_token)
        self.assertEqual(state.state, CanaryPhase.PRECHECK)


class TestSerialization(unittest.TestCase):

    def setUp(self):
        self.db_path = _make_temp_db()
        _create_tables(self.db_path)
        self.ledger_path = _make_temp_db()
        self.ledger = CausalLedger(db_path=self.ledger_path)
        self.upgrade_manager = UpgradeSafetyManager(self.db_path)
        self.orchestrator = CanaryOrchestrator(
            self.upgrade_manager, self.ledger, auth_check=None
        )

    def tearDown(self):
        try:
            self.upgrade_manager.close()
        except Exception:
            pass
        try:
            self.ledger.close()
        except Exception:
            pass
        try:
            os.unlink(self.db_path)
        except Exception:
            pass
        try:
            os.unlink(self.ledger_path)
        except Exception:
            pass

    def test_state_roundtrip_via_dict(self):
        config = CanaryDeploymentConfig(
            target_version="1.0",
            preflight_checks=(PreflightCheck("ok", "", lambda: None),),
            canary_checks=(CompatibilityTest("c", "", lambda: None),),
            compatibility_tests=(CompatibilityTest("p", "", lambda: None),),
        )
        self.orchestrator.start_deployment(config)
        self.orchestrator.deploy_canary()
        self.orchestrator.promote_to_full()

        exported = self.orchestrator.export_state()
        self.assertIn("deployment_id", exported)

        # restore
        orchestrator2 = CanaryOrchestrator.from_state_dict(
            exported, self.upgrade_manager, self.ledger,
        )
        self.assertEqual(orchestrator2.state.state, CanaryPhase.COMPLETE)
        self.assertEqual(orchestrator2.state.deployment_id, self.orchestrator.state.deployment_id)

    def test_failure_report_roundtrip(self):
        report = FailureReport(
            deployment_id="dep1",
            phase=CanaryPhase.CANARY_CHECK,
            error_message="test error",
            evidence={"key": "value"},
            rollback=RollbackReport(
                rollback_id="rb1",
                success=True,
                reverted_migration_ids=("m1",),
                message="rolled back",
            ),
        )
        data = report.to_dict()
        report2 = FailureReport.from_dict(data)
        self.assertEqual(report2.deployment_id, report.deployment_id)
        self.assertEqual(report2.phase, report.phase)
        self.assertEqual(report2.error_message, report.error_message)
        self.assertEqual(report2.rollback.reverted_migration_ids, report.rollback.reverted_migration_ids)

    def test_canary_state_roundtrip_with_failure(self):
        config = CanaryDeploymentConfig(
            target_version="1.0",
            preflight_checks=(PreflightCheck("fail", "", lambda: (_ for _ in ()).throw(Exception("nope"))),),
        )
        self.orchestrator.start_deployment(config)
        exported = self.orchestrator.export_state()
        orchestrator2 = CanaryOrchestrator.from_state_dict(
            exported, self.upgrade_manager, self.ledger,
        )
        self.assertEqual(orchestrator2.state.state, CanaryPhase.FAILED)
        self.assertIsNotNone(orchestrator2.state.failure_report)


if __name__ == "__main__":
    unittest.main()
