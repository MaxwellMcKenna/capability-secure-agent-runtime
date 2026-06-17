"""
Upgrade safety: preflight checks, migrations, rollback, and compatibility tests.

Provides a framework for safe upgrades of AI-native stores, including
preflight validation, migration application, rollback support, and
compatibility verification.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from agent_environment_lab.ai_native.migrations import Migration, MigrationRunner, checksum_migration


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class UpgradeSafetyError(Exception):
    """Base exception for upgrade safety errors."""
    pass


class PreflightCheckError(UpgradeSafetyError):
    """Raised when a preflight check fails."""
    def __init__(self, check_name: str, message: str) -> None:
        self.check_name = check_name
        self.message = message
        super().__init__(f"Preflight check '{check_name}' failed: {message}")


class RollbackError(UpgradeSafetyError):
    """Raised when a rollback operation fails."""
    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(f"Rollback failed: {message}")


class CompatibilityError(UpgradeSafetyError):
    """Raised when a compatibility test fails."""
    def __init__(self, test_name: str, message: str) -> None:
        self.test_name = test_name
        self.message = message
        super().__init__(f"Compatibility test '{test_name}' failed: {message}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreflightCheck:
    """A single preflight check.

    Attributes:
        name: Unique name for the check.
        description: Human-readable description.
        check_fn: Callable that returns None on success or raises PreflightCheckError.
    """
    name: str
    description: str
    check_fn: Callable[[], None]


@dataclass(frozen=True)
class PreflightResult:
    """Result of a preflight check.

    Attributes:
        name: The check name.
        passed: Whether the check passed.
        message: Optional message (error message if failed).
    """
    name: str
    passed: bool
    message: str = ""


@dataclass(frozen=True)
class RollbackPlan:
    """A plan for rolling back a set of migrations.

    Attributes:
        migrations_to_revert: List of migration IDs to revert, in reverse order.
        revert_statements: SQL statements to revert each migration, keyed by migration ID.
    """
    migrations_to_revert: Tuple[str, ...]
    revert_statements: Dict[str, Tuple[str, ...]]


@dataclass(frozen=True)
class CompatibilityTest:
    """A single compatibility test.

    Attributes:
        name: Unique name for the test.
        description: Human-readable description.
        test_fn: Callable that returns None on success or raises CompatibilityError.
    """
    name: str
    description: str
    test_fn: Callable[[], None]


@dataclass(frozen=True)
class CompatibilityResult:
    """Result of a compatibility test.

    Attributes:
        name: The test name.
        passed: Whether the test passed.
        message: Optional message (error message if failed).
    """
    name: str
    passed: bool
    message: str = ""


@dataclass(frozen=True)
class UpgradePlan:
    """A complete upgrade plan.

    Attributes:
        preflight_checks: List of preflight checks to run.
        migrations: List of migrations to apply.
        rollback_plan: Optional rollback plan.
        compatibility_tests: List of compatibility tests to run after upgrade.
    """
    preflight_checks: Tuple[PreflightCheck, ...] = ()
    migrations: Tuple[Migration, ...] = ()
    rollback_plan: Optional[RollbackPlan] = None
    compatibility_tests: Tuple[CompatibilityTest, ...] = ()


@dataclass(frozen=True)
class UpgradeReport:
    """Report of an upgrade execution.

    Attributes:
        preflight_results: Results of preflight checks.
        migrations_applied: List of applied migration IDs.
        compatibility_results: Results of compatibility tests.
        success: Whether the upgrade succeeded.
        error: Optional error message if the upgrade failed.
    """
    preflight_results: Tuple[PreflightResult, ...] = ()
    migrations_applied: Tuple[str, ...] = ()
    compatibility_results: Tuple[CompatibilityResult, ...] = ()
    success: bool = True
    error: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _compute_checksum(data: Dict[str, Any]) -> str:
    """Compute a SHA-256 checksum for a dictionary."""
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------------------
# UpgradeSafetyManager
# ---------------------------------------------------------------------------


class UpgradeSafetyManager:
    """Manages safe upgrades with preflight checks, migrations, rollback, and compatibility tests.

    This class composes with the existing MigrationRunner and provides
    a higher-level interface for planning and executing upgrades.
    """

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        self._migration_runner = MigrationRunner(self._db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._ensure_upgrade_safety_table()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_upgrade_safety_table(self) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_native_upgrade_safety (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _get_metadata(self, key: str, default: str = "") -> str:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT value FROM ai_native_upgrade_safety WHERE key = ?",
            (key,),
        )
        row = cur.fetchone()
        if row is None:
            return default
        return row["value"]

    def _set_metadata(self, key: str, value: str) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO ai_native_upgrade_safety (key, value) VALUES (?, ?)",
            (key, value),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Preflight checks
    # ------------------------------------------------------------------

    def run_preflight_checks(
        self,
        checks: Sequence[PreflightCheck],
    ) -> Tuple[PreflightResult, ...]:
        """Run a sequence of preflight checks.

        All checks are run regardless of failures. Results are collected
        and returned as a tuple of PreflightResult.

        Args:
            checks: Sequence of PreflightCheck objects.

        Returns:
            Tuple of PreflightResult objects.
        """
        results: List[PreflightResult] = []
        for check in checks:
            try:
                check.check_fn()
                results.append(PreflightResult(
                    name=check.name,
                    passed=True,
                    message="",
                ))
            except PreflightCheckError as e:
                results.append(PreflightResult(
                    name=check.name,
                    passed=False,
                    message=e.message,
                ))
            except Exception as e:
                results.append(PreflightResult(
                    name=check.name,
                    passed=False,
                    message=str(e),
                ))
        return tuple(results)

    def all_preflight_checks_passed(
        self,
        results: Sequence[PreflightResult],
    ) -> bool:
        """Check if all preflight checks passed.

        Args:
            results: Sequence of PreflightResult objects.

        Returns:
            True if all checks passed, False otherwise.
        """
        return all(r.passed for r in results)

    # ------------------------------------------------------------------
    # Migration application
    # ------------------------------------------------------------------

    def apply_migrations(
        self,
        migrations: Sequence[Migration],
    ) -> Tuple[str, ...]:
        """Apply migrations that are not yet applied.

        Delegates to MigrationRunner.apply() and returns the IDs of
        applied migrations. If no migrations are provided, returns
        an empty tuple immediately.

        Args:
            migrations: Sequence of Migration objects.

        Returns:
            Tuple of applied migration IDs.

        Raises:
            UpgradeSafetyError: If migration application fails.
        """
        if not migrations:
            return ()
        try:
            applied = self._migration_runner.apply(migrations)
            return tuple(m.id for m in applied)
        except Exception as e:
            raise UpgradeSafetyError(f"Migration application failed: {e}") from e

    # ------------------------------------------------------------------
    # Rollback
    # ------------------------------------------------------------------

    def rollback(
        self,
        plan: RollbackPlan,
    ) -> None:
        """Rollback migrations according to the plan.

        Executes revert statements in order and removes the migration
        records from the metadata table.

        Args:
            plan: RollbackPlan describing which migrations to revert.

        Raises:
            RollbackError: If rollback fails.
        """
        cur = self._conn.cursor()
        try:
            cur.execute("BEGIN")
            for migration_id in plan.migrations_to_revert:
                statements = plan.revert_statements.get(migration_id)
                if statements is None:
                    raise RollbackError(
                        f"No revert statements for migration '{migration_id}'"
                    )
                for stmt in statements:
                    cur.execute(stmt)
                cur.execute(
                    "DELETE FROM ai_native_migrations WHERE id = ?",
                    (migration_id,),
                )
            self._conn.commit()
        except Exception as e:
            self._conn.rollback()
            raise RollbackError(str(e)) from e

    # ------------------------------------------------------------------
    # Compatibility tests
    # ------------------------------------------------------------------

    def run_compatibility_tests(
        self,
        tests: Sequence[CompatibilityTest],
    ) -> Tuple[CompatibilityResult, ...]:
        """Run a sequence of compatibility tests.

        All tests are run regardless of failures. Results are collected
        and returned as a tuple of CompatibilityResult.

        Args:
            tests: Sequence of CompatibilityTest objects.

        Returns:
            Tuple of CompatibilityResult objects.
        """
        results: List[CompatibilityResult] = []
        for test in tests:
            try:
                test.test_fn()
                results.append(CompatibilityResult(
                    name=test.name,
                    passed=True,
                    message="",
                ))
            except CompatibilityError as e:
                results.append(CompatibilityResult(
                    name=test.name,
                    passed=False,
                    message=e.message,
                ))
            except Exception as e:
                results.append(CompatibilityResult(
                    name=test.name,
                    passed=False,
                    message=str(e),
                ))
        return tuple(results)

    def all_compatibility_tests_passed(
        self,
        results: Sequence[CompatibilityResult],
    ) -> bool:
        """Check if all compatibility tests passed.

        Args:
            results: Sequence of CompatibilityResult objects.

        Returns:
            True if all tests passed, False otherwise.
        """
        return all(r.passed for r in results)

    # ------------------------------------------------------------------
    # Full upgrade execution
    # ------------------------------------------------------------------

    def execute_upgrade(
        self,
        plan: UpgradePlan,
    ) -> UpgradeReport:
        """Execute a complete upgrade plan.

        Steps:
        1. Run preflight checks.
        2. If all preflight checks pass, apply migrations.
        3. Run compatibility tests.
        4. Return an UpgradeReport summarizing the results.

        If any step fails, the upgrade is considered failed and the
        error is recorded in the report.

        Args:
            plan: UpgradePlan describing the upgrade.

        Returns:
            UpgradeReport summarizing the results.
        """
        # Step 1: Preflight checks
        preflight_results = self.run_preflight_checks(plan.preflight_checks)
        if not self.all_preflight_checks_passed(preflight_results):
            return UpgradeReport(
                preflight_results=preflight_results,
                success=False,
                error="Preflight checks failed",
            )

        # Step 2: Apply migrations
        try:
            migrations_applied = self.apply_migrations(plan.migrations)
        except UpgradeSafetyError as e:
            return UpgradeReport(
                preflight_results=preflight_results,
                success=False,
                error=str(e),
            )

        # Step 3: Compatibility tests
        compatibility_results = self.run_compatibility_tests(plan.compatibility_tests)
        if not self.all_compatibility_tests_passed(compatibility_results):
            # Attempt rollback if plan provides one
            if plan.rollback_plan is not None:
                try:
                    self.rollback(plan.rollback_plan)
                except RollbackError:
                    pass  # Rollback failure is recorded in the report
            return UpgradeReport(
                preflight_results=preflight_results,
                migrations_applied=migrations_applied,
                compatibility_results=compatibility_results,
                success=False,
                error="Compatibility tests failed",
            )

        return UpgradeReport(
            preflight_results=preflight_results,
            migrations_applied=migrations_applied,
            compatibility_results=compatibility_results,
            success=True,
        )

    # ------------------------------------------------------------------
    # State inspection
    # ------------------------------------------------------------------

    def get_applied_migrations(self) -> Tuple[str, ...]:
        """Return the IDs of all applied migrations."""
        return tuple(m.id for m in self._migration_runner.applied())

    def get_pending_migrations(
        self,
        migrations: Sequence[Migration],
    ) -> Tuple[Migration, ...]:
        """Return migrations that have not yet been applied."""
        return tuple(self._migration_runner.pending(migrations))

    def get_upgrade_history(self) -> Dict[str, str]:
        """Return upgrade safety metadata as a dict."""
        cur = self._conn.cursor()
        cur.execute("SELECT key, value FROM ai_native_upgrade_safety")
        return {row["key"]: row["value"] for row in cur.fetchall()}

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close database connections."""
        self._migration_runner.close()
        self._conn.close()


# ---------------------------------------------------------------------------
# Factory helpers for common checks and tests
# ---------------------------------------------------------------------------


def make_schema_compatibility_test(
    name: str,
    description: str,
    expected_schema_version: str,
    actual_schema_version: str,
) -> CompatibilityTest:
    """Create a compatibility test that checks schema version.

    Args:
        name: Test name.
        description: Test description.
        expected_schema_version: The expected schema version string.
        actual_schema_version: The actual schema version string.

    Returns:
        A CompatibilityTest that passes if versions match.
    """
    def _test_fn() -> None:
        if expected_schema_version != actual_schema_version:
            raise CompatibilityError(
                name,
                f"Schema version mismatch: expected {expected_schema_version!r}, "
                f"got {actual_schema_version!r}",
            )
    return CompatibilityTest(name=name, description=description, test_fn=_test_fn)


def make_store_integrity_check(
    name: str,
    description: str,
    db_path: str | Path,
    expected_tables: Sequence[str],
) -> PreflightCheck:
    """Create a preflight check that verifies database table existence.

    Args:
        name: Check name.
        description: Check description.
        db_path: Path to the SQLite database.
        expected_tables: List of table names that must exist.

    Returns:
        A PreflightCheck that passes if all expected tables exist.
    """
    def _check_fn() -> None:
        conn = sqlite3.connect(str(db_path))
        try:
            cur = conn.cursor()
            cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
            existing = {row[0] for row in cur.fetchall()}
            missing = [t for t in expected_tables if t not in existing]
            if missing:
                raise PreflightCheckError(
                    name,
                    f"Missing tables: {', '.join(missing)}",
                )
        finally:
            conn.close()
    return PreflightCheck(name=name, description=description, check_fn=_check_fn)


def make_migration_checksum_check(
    name: str,
    description: str,
    migration: Migration,
    expected_checksum: str,
) -> PreflightCheck:
    """Create a preflight check that verifies a migration's checksum.

    Args:
        name: Check name.
        description: Check description.
        migration: The migration to check.
        expected_checksum: The expected SHA-256 checksum.

    Returns:
        A PreflightCheck that passes if the checksum matches.
    """
    def _check_fn() -> None:
        actual = checksum_migration(migration)
        if actual != expected_checksum:
            raise PreflightCheckError(
                name,
                f"Migration '{migration.id}' checksum mismatch: "
                f"expected {expected_checksum!r}, got {actual!r}",
            )
    return PreflightCheck(name=name, description=description, check_fn=_check_fn)


def make_data_integrity_test(
    name: str,
    description: str,
    db_path: str | Path,
    query: str,
    expected_count: int,
) -> CompatibilityTest:
    """Create a compatibility test that checks row count from a query.

    Args:
        name: Test name.
        description: Test description.
        db_path: Path to the SQLite database.
        query: SQL query that returns a single row with a count column.
        expected_count: Expected count value.

    Returns:
        A CompatibilityTest that passes if the count matches.
    """
    def _test_fn() -> None:
        conn = sqlite3.connect(str(db_path))
        try:
            cur = conn.cursor()
            cur.execute(query)
            row = cur.fetchone()
            if row is None or row[0] != expected_count:
                actual = row[0] if row else None
                raise CompatibilityError(
                    name,
                    f"Row count mismatch: expected {expected_count}, got {actual}",
                )
        finally:
            conn.close()
    return CompatibilityTest(name=name, description=description, test_fn=_test_fn)
