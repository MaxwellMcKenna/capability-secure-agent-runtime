"""
Tests for the upgrade_safety module.

Covers preflight checks, migrations, rollback, compatibility tests,
and the full upgrade execution flow.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.ai_native.upgrade_safety import (
    CompatibilityError,
    CompatibilityResult,
    CompatibilityTest,
    PreflightCheck,
    PreflightCheckError,
    PreflightResult,
    RollbackError,
    RollbackPlan,
    UpgradePlan,
    UpgradeReport,
    UpgradeSafetyError,
    UpgradeSafetyManager,
    make_data_integrity_test,
    make_migration_checksum_check,
    make_schema_compatibility_test,
    make_store_integrity_check,
)
from agent_environment_lab.ai_native.migrations import Migration, checksum_migration


class TestPreflightCheck(unittest.TestCase):
    """Tests for PreflightCheck and PreflightResult."""

    def test_preflight_check_passes(self) -> None:
        """A check that does not raise should pass."""
        check = PreflightCheck(
            name="test_check",
            description="A test check",
            check_fn=lambda: None,
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            results = manager.run_preflight_checks([check])
            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].passed)
            self.assertEqual(results[0].name, "test_check")
            self.assertEqual(results[0].message, "")
        finally:
            manager.close()

    def test_preflight_check_fails(self) -> None:
        """A check that raises PreflightCheckError should fail."""
        def _fail() -> None:
            raise PreflightCheckError("test_check", "Something went wrong")

        check = PreflightCheck(
            name="test_check",
            description="A failing check",
            check_fn=_fail,
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            results = manager.run_preflight_checks([check])
            self.assertEqual(len(results), 1)
            self.assertFalse(results[0].passed)
            self.assertIn("Something went wrong", results[0].message)
        finally:
            manager.close()

    def test_preflight_check_unexpected_exception(self) -> None:
        """An unexpected exception should be caught and reported."""
        def _crash() -> None:
            raise ValueError("Unexpected error")

        check = PreflightCheck(
            name="crash_check",
            description="A crashing check",
            check_fn=_crash,
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            results = manager.run_preflight_checks([check])
            self.assertEqual(len(results), 1)
            self.assertFalse(results[0].passed)
            self.assertIn("Unexpected error", results[0].message)
        finally:
            manager.close()

    def test_all_preflight_checks_passed(self) -> None:
        """all_preflight_checks_passed should return True only if all passed."""
        results = (
            PreflightResult(name="a", passed=True),
            PreflightResult(name="b", passed=True),
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            self.assertTrue(manager.all_preflight_checks_passed(results))
        finally:
            manager.close()

    def test_all_preflight_checks_failed(self) -> None:
        """all_preflight_checks_passed should return False if any failed."""
        results = (
            PreflightResult(name="a", passed=True),
            PreflightResult(name="b", passed=False, message="fail"),
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            self.assertFalse(manager.all_preflight_checks_passed(results))
        finally:
            manager.close()


class TestMigrationApplication(unittest.TestCase):
    """Tests for migration application via UpgradeSafetyManager."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test.db")

    def tearDown(self) -> None:
        if os.path.exists(self._db_path):
            os.unlink(self._db_path)
        os.rmdir(self._tmpdir)

    def test_apply_migration(self) -> None:
        """A migration should be applied and recorded."""
        migration = Migration(
            id="001_create_test_table",
            description="Create a test table",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)",
            ),
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            applied = manager.apply_migrations([migration])
            self.assertEqual(applied, ("001_create_test_table",))

            # Verify the table exists
            conn = sqlite3.connect(self._db_path)
            try:
                cur = conn.cursor()
                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='test_table'")
                self.assertIsNotNone(cur.fetchone())
            finally:
                conn.close()
        finally:
            manager.close()

    def test_apply_migration_idempotent(self) -> None:
        """Applying the same migration twice should be idempotent."""
        migration = Migration(
            id="001_create_test_table",
            description="Create a test table",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)",
            ),
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            applied1 = manager.apply_migrations([migration])
            self.assertEqual(applied1, ("001_create_test_table",))

            applied2 = manager.apply_migrations([migration])
            self.assertEqual(applied2, ("001_create_test_table",))
        finally:
            manager.close()

    def test_apply_migration_checksum_mismatch(self) -> None:
        """Applying a migration with a different checksum should raise."""
        migration1 = Migration(
            id="001_create_test_table",
            description="Create a test table",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)",
            ),
        )
        migration2 = Migration(
            id="001_create_test_table",
            description="Create a test table (modified)",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT, extra TEXT)",
            ),
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            manager.apply_migrations([migration1])
            with self.assertRaises(UpgradeSafetyError):
                manager.apply_migrations([migration2])
        finally:
            manager.close()

    def test_get_applied_migrations(self) -> None:
        """get_applied_migrations should return applied migration IDs."""
        migration = Migration(
            id="001_create_test_table",
            description="Create a test table",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)",
            ),
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            self.assertEqual(manager.get_applied_migrations(), ())
            manager.apply_migrations([migration])
            self.assertEqual(manager.get_applied_migrations(), ("001_create_test_table",))
        finally:
            manager.close()

    def test_get_pending_migrations(self) -> None:
        """get_pending_migrations should return unapplied migrations."""
        migration1 = Migration(
            id="001_create_test_table",
            description="Create a test table",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)",
            ),
        )
        migration2 = Migration(
            id="002_add_column",
            description="Add a column",
            statements=(
                "ALTER TABLE test_table ADD COLUMN extra TEXT",
            ),
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            manager.apply_migrations([migration1])
            pending = manager.get_pending_migrations([migration1, migration2])
            self.assertEqual(len(pending), 1)
            self.assertEqual(pending[0].id, "002_add_column")
        finally:
            manager.close()


class TestRollback(unittest.TestCase):
    """Tests for rollback functionality."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test.db")

    def tearDown(self) -> None:
        if os.path.exists(self._db_path):
            os.unlink(self._db_path)
        os.rmdir(self._tmpdir)

    def test_rollback_success(self) -> None:
        """A rollback should revert a migration and remove its record."""
        migration = Migration(
            id="001_create_test_table",
            description="Create a test table",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)",
            ),
        )
        plan = RollbackPlan(
            migrations_to_revert=("001_create_test_table",),
            revert_statements={
                "001_create_test_table": ("DROP TABLE IF EXISTS test_table",),
            },
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            manager.apply_migrations([migration])
            self.assertIn("001_create_test_table", manager.get_applied_migrations())

            manager.rollback(plan)
            self.assertNotIn("001_create_test_table", manager.get_applied_migrations())

            # Verify the table is dropped
            conn = sqlite3.connect(self._db_path)
            try:
                cur = conn.cursor()
                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='test_table'")
                self.assertIsNone(cur.fetchone())
            finally:
                conn.close()
        finally:
            manager.close()

    def test_rollback_missing_revert_statements(self) -> None:
        """Rollback should raise if revert statements are missing."""
        plan = RollbackPlan(
            migrations_to_revert=("001_nonexistent",),
            revert_statements={},
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            with self.assertRaises(RollbackError):
                manager.rollback(plan)
        finally:
            manager.close()


class TestCompatibilityTests(unittest.TestCase):
    """Tests for compatibility tests."""

    def test_compatibility_test_passes(self) -> None:
        """A test that does not raise should pass."""
        test = CompatibilityTest(
            name="test_compat",
            description="A test that passes",
            test_fn=lambda: None,
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            results = manager.run_compatibility_tests([test])
            self.assertEqual(len(results), 1)
            self.assertTrue(results[0].passed)
            self.assertEqual(results[0].name, "test_compat")
            self.assertEqual(results[0].message, "")
        finally:
            manager.close()

    def test_compatibility_test_fails(self) -> None:
        """A test that raises CompatibilityError should fail."""
        def _fail() -> None:
            raise CompatibilityError("test_compat", "Compatibility issue")

        test = CompatibilityTest(
            name="test_compat",
            description="A failing test",
            test_fn=_fail,
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            results = manager.run_compatibility_tests([test])
            self.assertEqual(len(results), 1)
            self.assertFalse(results[0].passed)
            self.assertIn("Compatibility issue", results[0].message)
        finally:
            manager.close()

    def test_all_compatibility_tests_passed(self) -> None:
        """all_compatibility_tests_passed should return True only if all passed."""
        results = (
            CompatibilityResult(name="a", passed=True),
            CompatibilityResult(name="b", passed=True),
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            self.assertTrue(manager.all_compatibility_tests_passed(results))
        finally:
            manager.close()

    def test_all_compatibility_tests_failed(self) -> None:
        """all_compatibility_tests_passed should return False if any failed."""
        results = (
            CompatibilityResult(name="a", passed=True),
            CompatibilityResult(name="b", passed=False, message="fail"),
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            self.assertFalse(manager.all_compatibility_tests_passed(results))
        finally:
            manager.close()


class TestFullUpgradeExecution(unittest.TestCase):
    """Tests for the full upgrade execution flow."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test.db")

    def tearDown(self) -> None:
        if os.path.exists(self._db_path):
            os.unlink(self._db_path)
        os.rmdir(self._tmpdir)

    def test_successful_upgrade(self) -> None:
        """A full upgrade with passing checks and tests should succeed."""
        migration = Migration(
            id="001_create_test_table",
            description="Create a test table",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)",
            ),
        )
        plan = UpgradePlan(
            preflight_checks=(
                PreflightCheck(
                    name="always_pass",
                    description="Always passes",
                    check_fn=lambda: None,
                ),
            ),
            migrations=(migration,),
            compatibility_tests=(
                CompatibilityTest(
                    name="always_pass_test",
                    description="Always passes",
                    test_fn=lambda: None,
                ),
            ),
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            report = manager.execute_upgrade(plan)
            self.assertTrue(report.success)
            self.assertEqual(len(report.preflight_results), 1)
            self.assertTrue(report.preflight_results[0].passed)
            self.assertIn("001_create_test_table", report.migrations_applied)
            self.assertEqual(len(report.compatibility_results), 1)
            self.assertTrue(report.compatibility_results[0].passed)
            self.assertEqual(report.error, "")
        finally:
            manager.close()

    def test_preflight_failure(self) -> None:
        """If preflight checks fail, the upgrade should not proceed."""
        def _fail() -> None:
            raise PreflightCheckError("fail_check", "Preflight failed")

        plan = UpgradePlan(
            preflight_checks=(
                PreflightCheck(
                    name="fail_check",
                    description="Fails",
                    check_fn=_fail,
                ),
            ),
            migrations=(),
            compatibility_tests=(),
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            report = manager.execute_upgrade(plan)
            self.assertFalse(report.success)
            self.assertIn("Preflight checks failed", report.error)
            self.assertEqual(len(report.migrations_applied), 0)
        finally:
            manager.close()

    def test_compatibility_failure_with_rollback(self) -> None:
        """If compatibility tests fail, rollback should be attempted."""
        migration = Migration(
            id="001_create_test_table",
            description="Create a test table",
            statements=(
                "CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY, value TEXT)",
            ),
        )
        def _fail_test() -> None:
            raise CompatibilityError("fail_test", "Compat test failed")

        plan = UpgradePlan(
            preflight_checks=(
                PreflightCheck(
                    name="always_pass",
                    description="Always passes",
                    check_fn=lambda: None,
                ),
            ),
            migrations=(migration,),
            rollback_plan=RollbackPlan(
                migrations_to_revert=("001_create_test_table",),
                revert_statements={
                    "001_create_test_table": ("DROP TABLE IF EXISTS test_table",),
                },
            ),
            compatibility_tests=(
                CompatibilityTest(
                    name="fail_test",
                    description="Fails",
                    test_fn=_fail_test,
                ),
            ),
        )
        manager = UpgradeSafetyManager(self._db_path)
        try:
            report = manager.execute_upgrade(plan)
            self.assertFalse(report.success)
            self.assertIn("Compatibility tests failed", report.error)
            # Migration should have been rolled back
            self.assertNotIn("001_create_test_table", manager.get_applied_migrations())
        finally:
            manager.close()


class TestFactoryHelpers(unittest.TestCase):
    """Tests for factory helper functions."""

    def test_make_schema_compatibility_test_pass(self) -> None:
        """Schema compatibility test should pass when versions match."""
        test = make_schema_compatibility_test(
            name="schema_test",
            description="Check schema version",
            expected_schema_version="1.0.0",
            actual_schema_version="1.0.0",
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            results = manager.run_compatibility_tests([test])
            self.assertTrue(results[0].passed)
        finally:
            manager.close()

    def test_make_schema_compatibility_test_fail(self) -> None:
        """Schema compatibility test should fail when versions mismatch."""
        test = make_schema_compatibility_test(
            name="schema_test",
            description="Check schema version",
            expected_schema_version="1.0.0",
            actual_schema_version="2.0.0",
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            results = manager.run_compatibility_tests([test])
            self.assertFalse(results[0].passed)
            self.assertIn("Schema version mismatch", results[0].message)
        finally:
            manager.close()

    def test_make_store_integrity_check_pass(self) -> None:
        """Store integrity check should pass when all tables exist."""
        tmpdir = tempfile.mkdtemp()
        try:
            db_path = os.path.join(tmpdir, "test.db")
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE IF NOT EXISTS test_table (id INTEGER PRIMARY KEY)")
            conn.close()

            check = make_store_integrity_check(
                name="integrity_check",
                description="Check tables exist",
                db_path=db_path,
                expected_tables=["test_table"],
            )
            manager = UpgradeSafetyManager(":memory:")
            try:
                results = manager.run_preflight_checks([check])
                self.assertTrue(results[0].passed)
            finally:
                manager.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)
            os.rmdir(tmpdir)

    def test_make_store_integrity_check_fail(self) -> None:
        """Store integrity check should fail when tables are missing."""
        tmpdir = tempfile.mkdtemp()
        try:
            db_path = os.path.join(tmpdir, "test.db")
            # Create an empty database
            conn = sqlite3.connect(db_path)
            conn.close()

            check = make_store_integrity_check(
                name="integrity_check",
                description="Check tables exist",
                db_path=db_path,
                expected_tables=["missing_table"],
            )
            manager = UpgradeSafetyManager(":memory:")
            try:
                results = manager.run_preflight_checks([check])
                self.assertFalse(results[0].passed)
                self.assertIn("Missing tables", results[0].message)
            finally:
                manager.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)
            os.rmdir(tmpdir)

    def test_make_migration_checksum_check_pass(self) -> None:
        """Migration checksum check should pass when checksums match."""
        migration = Migration(
            id="001_test",
            description="Test migration",
            statements=("CREATE TABLE test (id INTEGER)",),
        )
        expected = checksum_migration(migration)
        check = make_migration_checksum_check(
            name="checksum_check",
            description="Verify migration checksum",
            migration=migration,
            expected_checksum=expected,
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            results = manager.run_preflight_checks([check])
            self.assertTrue(results[0].passed)
        finally:
            manager.close()

    def test_make_migration_checksum_check_fail(self) -> None:
        """Migration checksum check should fail when checksums mismatch."""
        migration = Migration(
            id="001_test",
            description="Test migration",
            statements=("CREATE TABLE test (id INTEGER)",),
        )
        check = make_migration_checksum_check(
            name="checksum_check",
            description="Verify migration checksum",
            migration=migration,
            expected_checksum="wrong_checksum",
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            results = manager.run_preflight_checks([check])
            self.assertFalse(results[0].passed)
            self.assertIn("checksum mismatch", results[0].message)
        finally:
            manager.close()

    def test_make_data_integrity_test_pass(self) -> None:
        """Data integrity test should pass when count matches."""
        tmpdir = tempfile.mkdtemp()
        try:
            db_path = os.path.join(tmpdir, "test.db")
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)")
            conn.execute("INSERT INTO test VALUES (1, 'a')")
            conn.execute("INSERT INTO test VALUES (2, 'b')")
            conn.commit()
            conn.close()

            test = make_data_integrity_test(
                name="data_test",
                description="Check row count",
                db_path=db_path,
                query="SELECT COUNT(*) FROM test",
                expected_count=2,
            )
            manager = UpgradeSafetyManager(":memory:")
            try:
                results = manager.run_compatibility_tests([test])
                self.assertTrue(results[0].passed)
            finally:
                manager.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)
            os.rmdir(tmpdir)

    def test_make_data_integrity_test_fail(self) -> None:
        """Data integrity test should fail when count mismatches."""
        tmpdir = tempfile.mkdtemp()
        try:
            db_path = os.path.join(tmpdir, "test.db")
            conn = sqlite3.connect(db_path)
            conn.execute("CREATE TABLE test (id INTEGER PRIMARY KEY, value TEXT)")
            conn.execute("INSERT INTO test VALUES (1, 'a')")
            conn.commit()
            conn.close()

            test = make_data_integrity_test(
                name="data_test",
                description="Check row count",
                db_path=db_path,
                query="SELECT COUNT(*) FROM test",
                expected_count=99,
            )
            manager = UpgradeSafetyManager(":memory:")
            try:
                results = manager.run_compatibility_tests([test])
                self.assertFalse(results[0].passed)
                self.assertIn("Row count mismatch", results[0].message)
            finally:
                manager.close()
        finally:
            if os.path.exists(db_path):
                os.unlink(db_path)
            os.rmdir(tmpdir)


class TestUpgradeHistory(unittest.TestCase):
    """Tests for upgrade history tracking."""

    def test_get_upgrade_history(self) -> None:
        """get_upgrade_history should return stored metadata."""
        manager = UpgradeSafetyManager(":memory:")
        try:
            history = manager.get_upgrade_history()
            self.assertIsInstance(history, dict)
        finally:
            manager.close()


class TestEdgeCases(unittest.TestCase):
    """Tests for edge cases."""

    def test_empty_upgrade_plan(self) -> None:
        """An empty upgrade plan should succeed trivially."""
        plan = UpgradePlan()
        manager = UpgradeSafetyManager(":memory:")
        try:
            report = manager.execute_upgrade(plan)
            self.assertTrue(report.success)
            self.assertEqual(len(report.preflight_results), 0)
            self.assertEqual(len(report.migrations_applied), 0)
            self.assertEqual(len(report.compatibility_results), 0)
        finally:
            manager.close()

    def test_rollback_empty_plan(self) -> None:
        """Rolling back an empty plan should succeed."""
        plan = RollbackPlan(
            migrations_to_revert=(),
            revert_statements={},
        )
        manager = UpgradeSafetyManager(":memory:")
        try:
            # Should not raise
            manager.rollback(plan)
        finally:
            manager.close()

    def test_serialization_of_results(self) -> None:
        """PreflightResult and CompatibilityResult should be serializable."""
        result = PreflightResult(name="test", passed=True, message="")
        d = {"name": result.name, "passed": result.passed, "message": result.message}
        self.assertEqual(d["name"], "test")
        self.assertTrue(d["passed"])

        result2 = CompatibilityResult(name="test2", passed=False, message="fail")
        d2 = {"name": result2.name, "passed": result2.passed, "message": result2.message}
        self.assertEqual(d2["name"], "test2")
        self.assertFalse(d2["passed"])
        self.assertEqual(d2["message"], "fail")


if __name__ == "__main__":
    unittest.main()
