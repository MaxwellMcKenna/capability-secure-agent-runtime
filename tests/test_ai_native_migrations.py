"""
Tests for the AI-native SQLite migration framework.
"""

from __future__ import annotations

import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.ai_native.migrations import (
    AppliedMigration,
    Migration,
    MigrationError,
    MigrationRunner,
    checksum_migration,
)


class TestChecksumMigration(unittest.TestCase):
    def test_checksum_consistency(self) -> None:
        m = Migration(
            id="001",
            description="test",
            statements=("CREATE TABLE foo (id INT)",),
        )
        c1 = checksum_migration(m)
        c2 = checksum_migration(m)
        self.assertEqual(c1, c2)

    def test_checksum_different_statements(self) -> None:
        m1 = Migration(
            id="001",
            description="test",
            statements=("CREATE TABLE foo (id INT)",),
        )
        m2 = Migration(
            id="001",
            description="test",
            statements=("CREATE TABLE bar (id INT)",),
        )
        self.assertNotEqual(checksum_migration(m1), checksum_migration(m2))

    def test_checksum_multiple_statements(self) -> None:
        m = Migration(
            id="001",
            description="test",
            statements=(
                "CREATE TABLE foo (id INT)",
                "INSERT INTO foo VALUES (1)",
            ),
        )
        c = checksum_migration(m)
        self.assertIsInstance(c, str)
        self.assertEqual(len(c), 64)  # SHA-256 hex digest length


class TestMigrationRunner(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test.db")
        self.runner = MigrationRunner(self._db_path)

    def tearDown(self) -> None:
        self.runner.close()
        # Clean up temp directory
        import shutil
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _assert_table_exists(self, table_name: str) -> None:
        conn = sqlite3.connect(self._db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,),
            )
            self.assertIsNotNone(cur.fetchone())
        finally:
            conn.close()

    def _assert_table_not_exists(self, table_name: str) -> None:
        conn = sqlite3.connect(self._db_path)
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name=?",
                (table_name,),
            )
            self.assertIsNone(cur.fetchone())
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # Metadata table creation
    # ------------------------------------------------------------------

    def test_metadata_table_created(self) -> None:
        self._assert_table_exists("ai_native_migrations")

    def test_metadata_table_columns(self) -> None:
        conn = sqlite3.connect(self._db_path)
        try:
            cur = conn.cursor()
            cur.execute("PRAGMA table_info(ai_native_migrations)")
            columns = {row[1] for row in cur.fetchall()}
            self.assertIn("id", columns)
            self.assertIn("description", columns)
            self.assertIn("checksum", columns)
            self.assertIn("applied_at", columns)
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # applied()
    # ------------------------------------------------------------------

    def test_applied_empty(self) -> None:
        self.assertEqual(self.runner.applied(), [])

    def test_applied_after_apply(self) -> None:
        m = Migration(
            id="001",
            description="create test table",
            statements=("CREATE TABLE test_001 (id INT)",),
        )
        applied = self.runner.apply([m])
        self.assertEqual(len(applied), 1)
        self.assertEqual(applied[0].id, "001")
        self.assertEqual(applied[0].description, "create test table")
        self.assertEqual(applied[0].checksum, checksum_migration(m))
        self.assertIsInstance(applied[0].applied_at, str)
        self.assertGreater(len(applied[0].applied_at), 0)

        applied_list = self.runner.applied()
        self.assertEqual(len(applied_list), 1)
        self.assertEqual(applied_list[0], applied[0])

    # ------------------------------------------------------------------
    # pending()
    # ------------------------------------------------------------------

    def test_pending_all(self) -> None:
        migrations = [
            Migration(id="001", description="a", statements=("SELECT 1",)),
            Migration(id="002", description="b", statements=("SELECT 2",)),
        ]
        pending = self.runner.pending(migrations)
        self.assertEqual(len(pending), 2)

    def test_pending_some_applied(self) -> None:
        m1 = Migration(id="001", description="a", statements=("SELECT 1",))
        m2 = Migration(id="002", description="b", statements=("SELECT 2",))
        self.runner.apply([m1])
        pending = self.runner.pending([m1, m2])
        self.assertEqual(len(pending), 1)
        self.assertEqual(pending[0].id, "002")

    def test_pending_none(self) -> None:
        m = Migration(id="001", description="a", statements=("SELECT 1",))
        self.runner.apply([m])
        pending = self.runner.pending([m])
        self.assertEqual(pending, [])

    # ------------------------------------------------------------------
    # apply() - basic
    # ------------------------------------------------------------------

    def test_apply_creates_table(self) -> None:
        m = Migration(
            id="001",
            description="create test table",
            statements=("CREATE TABLE test_apply (id INT, name TEXT)",),
        )
        self.runner.apply([m])
        self._assert_table_exists("test_apply")

    def test_apply_inserts_data(self) -> None:
        m = Migration(
            id="001",
            description="create and insert",
            statements=(
                "CREATE TABLE test_data (id INT)",
                "INSERT INTO test_data VALUES (42)",
            ),
        )
        self.runner.apply([m])
        conn = sqlite3.connect(self._db_path)
        try:
            cur = conn.cursor()
            cur.execute("SELECT id FROM test_data")
            rows = cur.fetchall()
            self.assertEqual(rows, [(42,)])
        finally:
            conn.close()

    # ------------------------------------------------------------------
    # apply() - idempotency
    # ------------------------------------------------------------------

    def test_apply_idempotent_skip(self) -> None:
        m = Migration(
            id="001",
            description="create test table",
            statements=("CREATE TABLE test_idem (id INT)",),
        )
        applied1 = self.runner.apply([m])
        applied2 = self.runner.apply([m])
        # Should return the same record without re-executing
        self.assertEqual(len(applied2), 1)
        self.assertEqual(applied2[0].id, applied1[0].id)
        self.assertEqual(applied2[0].checksum, applied1[0].checksum)
        self.assertEqual(applied2[0].applied_at, applied1[0].applied_at)

    def test_apply_idempotent_no_duplicate_table(self) -> None:
        m = Migration(
            id="001",
            description="create test table",
            statements=("CREATE TABLE test_idem2 (id INT)",),
        )
        self.runner.apply([m])
        # Applying again should not raise (table already exists)
        self.runner.apply([m])

    # ------------------------------------------------------------------
    # apply() - checksum mismatch
    # ------------------------------------------------------------------

    def test_apply_checksum_mismatch_raises(self) -> None:
        m1 = Migration(
            id="001",
            description="original",
            statements=("CREATE TABLE foo (id INT)",),
        )
        self.runner.apply([m1])

        m2 = Migration(
            id="001",
            description="modified",
            statements=("CREATE TABLE bar (id INT)",),
        )
        with self.assertRaises(MigrationError) as ctx:
            self.runner.apply([m2])
        self.assertIn("001", str(ctx.exception))
        self.assertIn("checksum", str(ctx.exception))

    # ------------------------------------------------------------------
    # apply() - transactional failure
    # ------------------------------------------------------------------

    def test_apply_transactional_rollback_on_failure(self) -> None:
        # First migration succeeds
        m1 = Migration(
            id="001",
            description="create table",
            statements=("CREATE TABLE test_txn (id INT)",),
        )
        self.runner.apply([m1])

        # Second migration has a bad statement
        m2 = Migration(
            id="002",
            description="bad migration",
            statements=(
                "INSERT INTO test_txn VALUES (1)",
                "INVALID SQL HERE",
            ),
        )
        with self.assertRaises(sqlite3.OperationalError):
            self.runner.apply([m2])

        # The insert should not have been committed
        conn = sqlite3.connect(self._db_path)
        try:
            cur = conn.cursor()
            cur.execute("SELECT id FROM test_txn")
            rows = cur.fetchall()
            self.assertEqual(rows, [])
        finally:
            conn.close()

        # The migration should not be recorded as applied
        applied = self.runner.applied()
        self.assertEqual(len(applied), 1)
        self.assertEqual(applied[0].id, "001")

    def test_apply_transactional_rollback_metadata(self) -> None:
        # Migration with valid first statement but invalid second
        m = Migration(
            id="001",
            description="failing migration",
            statements=(
                "CREATE TABLE test_fail (id INT)",
                "INVALID SQL",
            ),
        )
        with self.assertRaises(sqlite3.OperationalError):
            self.runner.apply([m])

        # The metadata table should not contain this migration
        applied = self.runner.applied()
        self.assertEqual(applied, [])

        # The table should not have been created (rolled back)
        self._assert_table_not_exists("test_fail")

    # ------------------------------------------------------------------
    # apply() - ordering
    # ------------------------------------------------------------------

    def test_apply_ordering(self) -> None:
        migrations = [
            Migration(id="002", description="second", statements=("SELECT 2",)),
            Migration(id="001", description="first", statements=("SELECT 1",)),
            Migration(id="003", description="third", statements=("SELECT 3",)),
        ]
        applied = self.runner.apply(migrations)
        # applied() returns ordered by id
        applied_list = self.runner.applied()
        self.assertEqual([a.id for a in applied_list], ["001", "002", "003"])

    # ------------------------------------------------------------------
    # Persistence across runner instances
    # ------------------------------------------------------------------

    def test_persistence_across_instances(self) -> None:
        m = Migration(
            id="001",
            description="persistent migration",
            statements=("CREATE TABLE test_persist (id INT)",),
        )
        self.runner.apply([m])
        self.runner.close()

        # Open a new runner on the same database
        runner2 = MigrationRunner(self._db_path)
        try:
            applied = runner2.applied()
            self.assertEqual(len(applied), 1)
            self.assertEqual(applied[0].id, "001")

            # pending should be empty
            pending = runner2.pending([m])
            self.assertEqual(pending, [])

            # Re-applying should be idempotent
            applied2 = runner2.apply([m])
            self.assertEqual(len(applied2), 1)
            self.assertEqual(applied2[0].id, "001")
        finally:
            runner2.close()

    # ------------------------------------------------------------------
    # close()
    # ------------------------------------------------------------------

    def test_close(self) -> None:
        runner = MigrationRunner(self._db_path)
        runner.close()
        # Should not raise; subsequent operations on the connection will fail
        # but that's acceptable.

    # ------------------------------------------------------------------
    # Multiple migrations
    # ------------------------------------------------------------------

    def test_apply_multiple_migrations(self) -> None:
        migrations = [
            Migration(
                id="001",
                description="table a",
                statements=("CREATE TABLE multi_a (id INT)",),
            ),
            Migration(
                id="002",
                description="table b",
                statements=("CREATE TABLE multi_b (id INT)",),
            ),
        ]
        applied = self.runner.apply(migrations)
        self.assertEqual(len(applied), 2)
        self._assert_table_exists("multi_a")
        self._assert_table_exists("multi_b")

    def test_apply_partial_already_applied(self) -> None:
        m1 = Migration(id="001", description="a", statements=("SELECT 1",))
        m2 = Migration(id="002", description="b", statements=("SELECT 2",))
        self.runner.apply([m1])
        applied = self.runner.apply([m1, m2])
        self.assertEqual(len(applied), 2)
        self.assertEqual(applied[0].id, "001")
        self.assertEqual(applied[1].id, "002")


if __name__ == "__main__":
    unittest.main()
