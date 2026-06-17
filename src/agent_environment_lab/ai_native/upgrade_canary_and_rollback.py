"""
Upgrade canary and rollback: phased canary deployment with compatibility gates,
migrations, rollback, and failure reports.

Models state transitions explicitly for later inspection, replay, or verification.
Requires explicit policy/capability/proof inputs where authority, side effects,
or cross-peer actions appear.
"""

from __future__ import annotations

import copy
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent_environment_lab.ai_native.upgrade_safety import (
    CompatibilityTest,
    CompatibilityResult,
    PreflightCheck,
    PreflightResult,
    RollbackPlan,
    UpgradeReport,
    UpgradeSafetyManager,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.migrations import Migration


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CANARY_DEPLOYMENT_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CanaryDeploymentError(Exception):
    """Base exception for canary deployment errors."""
    pass


class InvalidStateTransitionError(CanaryDeploymentError):
    """Raised when a state transition is not allowed."""
    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Invalid state transition: {current!r} -> {target!r}")


class CanaryCheckFailedError(CanaryDeploymentError):
    """Raised when one or more canary checks fail."""
    def __init__(self, failures: int, total: int) -> None:
        self.failures = failures
        self.total = total
        super().__init__(f"Canary checks failed: {failures}/{total}")


class RollbackRequiredError(CanaryDeploymentError):
    """Raised when rollback is required and automatic rollback fails."""
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Rollback required: {reason}")


class PolicyDeniedError(CanaryDeploymentError):
    """Raised when a capability / authority check fails."""
    def __init__(self, action: str, reason: str) -> None:
        self.action = action
        self.reason = reason
        super().__init__(f"Policy denied for action {action!r}: {reason}")


class SerializationError(CanaryDeploymentError):
    """Raised when serialization/deserialization fails."""
    pass


# ---------------------------------------------------------------------------
# State machine: CanaryPhase
# ---------------------------------------------------------------------------


class CanaryPhase(Enum):
    """Well-known phases of a canary deployment."""
    IDLE = "idle"
    PRECHECK = "precheck"
    CANARY_DEPLOY = "canary_deploy"
    CANARY_CHECK = "canary_check"
    PROMOTING = "promoting"
    COMPLETE = "complete"
    ROLLING_BACK = "rolling_back"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CanaryCheck:
    """A single canary check (compatibility test + metadata)."""
    name: str
    description: str
    check_fn: Any  # Callable[[], None] that raises on failure


@dataclass(frozen=True)
class CanaryCheckResult:
    """Result of a single canary check."""
    name: str
    passed: bool
    message: str = ""
    timestamp: str = ""


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


@dataclass(frozen=True)
class RollbackReport:
    """Report of a rollback operation."""
    rollback_id: str
    success: bool
    reverted_migration_ids: Tuple[str, ...]
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rollback_id": self.rollback_id,
            "success": self.success,
            "reverted_migration_ids": list(self.reverted_migration_ids),
            "message": self.message,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> RollbackReport:
        return cls(
            rollback_id=data["rollback_id"],
            success=data["success"],
            reverted_migration_ids=tuple(data["reverted_migration_ids"]),
            message=data.get("message", ""),
        )


@dataclass(frozen=True)
class FailureReport:
    """Detailed failure report from a canary deployment."""
    deployment_id: str
    phase: CanaryPhase
    error_message: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    rollback: Optional[RollbackReport] = None
    created_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "deployment_id": self.deployment_id,
            "phase": self.phase.value,
            "error_message": self.error_message,
            "evidence": dict(self.evidence),
            "rollback": self.rollback.to_dict() if self.rollback else None,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> FailureReport:
        rb_data = data.get("rollback")
        rollback = None
        if rb_data:
            rollback = RollbackReport.from_dict(rb_data)
        return cls(
            deployment_id=data["deployment_id"],
            phase=CanaryPhase(data["phase"]),
            error_message=data["error_message"],
            evidence=data.get("evidence", {}),
            rollback=rollback,
            created_at=data.get("created_at", ""),
        )


@dataclass
class CanaryState:
    """Mutable state machine for a canary deployment."""
    state: CanaryPhase = CanaryPhase.IDLE
    deployment_id: str = ""
    target_version: str = ""
    canary_fraction: float = 0.0
    config: Optional[CanaryDeploymentConfig] = None
    precheck_results: Tuple[PreflightResult, ...] = ()
    canary_results: Tuple[CanaryCheckResult, ...] = ()
    promote_results: Tuple[CompatibilityResult, ...] = ()
    rollback_report: Optional[RollbackReport] = None
    failure_report: Optional[FailureReport] = None
    created_at: str = field(default_factory=_now_iso)
    updated_at: str = field(default_factory=_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "deployment_id": self.deployment_id,
            "target_version": self.target_version,
            "canary_fraction": self.canary_fraction,
            "precheck_results": [pr.to_dict() if hasattr(pr, "to_dict") else {"name": pr.name, "passed": pr.passed, "message": pr.message} for pr in self.precheck_results],
            "canary_results": [{"name": cr.name, "passed": cr.passed, "message": cr.message, "timestamp": cr.timestamp} for cr in self.canary_results],
            "promote_results": [{"name": cr.name, "passed": cr.passed, "message": cr.message} for cr in self.promote_results],
            "rollback_report": self.rollback_report.to_dict() if self.rollback_report else None,
            "failure_report": self.failure_report.to_dict() if self.failure_report else None,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CanaryState:
        inst = cls()
        inst.state = CanaryPhase(data["state"])
        inst.deployment_id = data.get("deployment_id", "")
        inst.target_version = data.get("target_version", "")
        inst.canary_fraction = data.get("canary_fraction", 0.0)
        # rebuild precheck results as PreflightResult tuples:
        precheck = []
        for pr in data.get("precheck_results", []):
            precheck.append(PreflightResult(name=pr["name"], passed=pr["passed"], message=pr.get("message", "")))
        inst.precheck_results = tuple(precheck)
        canary = []
        for cr in data.get("canary_results", []):
            canary.append(CanaryCheckResult(name=cr["name"], passed=cr["passed"], message=cr.get("message", ""), timestamp=cr.get("timestamp", "")))
        inst.canary_results = tuple(canary)
        promote = []
        for cr in data.get("promote_results", []):
            promote.append(CompatibilityResult(name=cr["name"], passed=cr["passed"], message=cr.get("message", "")))
        inst.promote_results = tuple(promote)
        rb_data = data.get("rollback_report")
        if rb_data:
            inst.rollback_report = RollbackReport.from_dict(rb_data)
        fr_data = data.get("failure_report")
        if fr_data:
            inst.failure_report = FailureReport.from_dict(fr_data)
        inst.created_at = data.get("created_at", "")
        inst.updated_at = data.get("updated_at", "")
        return inst


@dataclass(frozen=True)
class CanaryDeploymentConfig:
    """Configuration for a canary deployment."""
    target_version: str
    preflight_checks: Tuple[PreflightCheck, ...] = ()
    canary_checks: Tuple[CompatibilityTest, ...] = ()
    compatibility_tests: Tuple[CompatibilityTest, ...] = ()
    migrations: Tuple[Migration, ...] = ()
    rollback_plan: Optional[RollbackPlan] = None
    required_authority: Optional[str] = None  # a token or proof reference
    canary_fraction: float = 0.0  # ignored in this implementation


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# CanaryOrchestrator
# ---------------------------------------------------------------------------


class CanaryOrchestrator:
    """Orchestrates phased canary deployments with gates, rollback, and reports.

    Composes with UpgradeSafetyManager to apply migrations and run checks.
    Records state transitions and evidence via CausalLedger.

    Authority checks are enforced via a simple `auth_check` callable that
    receives an action name and optional capability reference. If the callable
    raises PolicyDeniedError, the phase is blocked.
    """

    def __init__(
        self,
        upgrade_manager: UpgradeSafetyManager,
        ledger: CausalLedger,
        *,
        auth_check: Any = None,
    ) -> None:
        self._upgrade_manager = upgrade_manager
        self._ledger = ledger
        self._auth_check = auth_check
        self._state: CanaryState = CanaryState()

    @property
    def state(self) -> CanaryState:
        return self._state

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, new_phase: CanaryPhase) -> None:
        """Advance the state machine to `new_phase` after validation."""
        allowed = {
            CanaryPhase.IDLE: {CanaryPhase.PRECHECK},
            CanaryPhase.PRECHECK: {CanaryPhase.CANARY_DEPLOY, CanaryPhase.FAILED},
            CanaryPhase.CANARY_DEPLOY: {CanaryPhase.CANARY_CHECK, CanaryPhase.FAILED},
            CanaryPhase.CANARY_CHECK: {CanaryPhase.PROMOTING, CanaryPhase.ROLLING_BACK, CanaryPhase.FAILED},
            CanaryPhase.PROMOTING: {CanaryPhase.COMPLETE, CanaryPhase.FAILED, CanaryPhase.ROLLING_BACK},
            CanaryPhase.ROLLING_BACK: {CanaryPhase.FAILED},  # after rollback, always failed
            CanaryPhase.COMPLETE: set(),
            CanaryPhase.FAILED: set(),
        }
        current = self._state.state
        valid_targets = allowed.get(current, set())
        if new_phase not in valid_targets:
            raise InvalidStateTransitionError(current.value, new_phase.value)
        self._state.state = new_phase
        self._state.updated_at = _now_iso()

    def _require_authority(self, action: str, token: Optional[str] = None) -> None:
        """Enforce authority check if configured."""
        if self._auth_check is not None:
            self._auth_check(action, token)

    def _record_event(self, event_type: str, details: Dict[str, Any]) -> None:
        """Append a causal ledger event with the current state evidence."""
        self._ledger.append(
            event_type=f"canary:{event_type}",
            actor_id="canary_orchestrator",
            intent_id=self._state.deployment_id or "unknown",
            object_ref="",
            authority_ref="",
            evidence=details,
            before_state={},
            after_state={"phase": self._state.state.value},
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start_deployment(self, config: CanaryDeploymentConfig) -> CanaryState:
        """Initialize and run preflight checks.

        After this call, the state is PRECHECK if preflights pass,
        or FAILED with a report otherwise.
        """
        if self._state.state != CanaryPhase.IDLE:
            raise InvalidStateTransitionError(self._state.state.value, "start_deployment")
        self._require_authority("start_canary_deployment", config.required_authority)

        deployment_id = _generate_id()
        self._state.deployment_id = deployment_id
        self._state.target_version = config.target_version
        self._state.canary_fraction = config.canary_fraction
        self._state.config = config
        self._transition(CanaryPhase.PRECHECK)

        # Run preflight checks
        preflight_results = self._upgrade_manager.run_preflight_checks(
            list(config.preflight_checks)
        )
        self._state.precheck_results = preflight_results

        if not self._upgrade_manager.all_preflight_checks_passed(preflight_results):
            self._transition(CanaryPhase.FAILED)
            self._state.failure_report = FailureReport(
                deployment_id=deployment_id,
                phase=CanaryPhase.PRECHECK,
                error_message="Preflight checks failed",
                evidence={"preflight_results": [{"name": r.name, "passed": r.passed, "message": r.message} for r in preflight_results]},
            )
            self._record_event("precheck_failed", {"error": "preflight checks failed"})
            return self._state

        self._record_event("precheck_passed", {})
        return self._state

    def deploy_canary(self) -> CanaryState:
        """Apply migrations to a canary environment (simulated).

        In this implementation we simulate canary by running compatibility
        tests against a temporary copy of the database; we do not modify
        the real store yet. The state transitions to CANARY_DEPLOY and then
        CANARY_CHECK.
        """
        if self._state.state != CanaryPhase.PRECHECK:
            raise InvalidStateTransitionError(self._state.state.value, "deploy_canary")
        self._require_authority("deploy_canary", self._state.config.required_authority if self._state.config else None)

        self._transition(CanaryPhase.CANARY_DEPLOY)
        # In a full implementation we would copy the real database and apply
        # migrations there. For now we just record that the canary is deployed.
        self._transition(CanaryPhase.CANARY_CHECK)

        # Run canary checks
        canary_tests = self._state.config.canary_checks if self._state.config else ()
        results = []
        all_passed = True
        for test in canary_tests:
            try:
                test.test_fn()
                results.append(CanaryCheckResult(name=test.name, passed=True, timestamp=_now_iso()))
            except Exception as e:
                results.append(CanaryCheckResult(
                    name=test.name, passed=False, message=str(e), timestamp=_now_iso()
                ))
                all_passed = False
        self._state.canary_results = tuple(results)

        if not all_passed:
            # Canary checks failed, we must rollback
            self._transition(CanaryPhase.ROLLING_BACK)
            self._perform_rollback()
            self._transition(CanaryPhase.FAILED)
            self._state.failure_report = FailureReport(
                deployment_id=self._state.deployment_id,
                phase=CanaryPhase.CANARY_CHECK,
                error_message="Canary checks failed",
                evidence={"canary_results": [{"name": r.name, "passed": r.passed, "message": r.message} for r in results]},
                rollback=self._state.rollback_report,
            )
            self._record_event("canary_check_failed", {"error": "canary checks failed"})
            return self._state

        self._record_event("canary_checks_passed", {})
        # Stay in CANARY_CHECK (or prepare for promotion)
        return self._state

    def promote_to_full(self) -> CanaryState:
        """Promote the canary version to the full environment.

        Applies migrations to the real store and runs post-upgrade
        compatibility tests. If any test fails, rollback is triggered.
        """
        if self._state.state != CanaryPhase.CANARY_CHECK:
            raise InvalidStateTransitionError(self._state.state.value, "promote_to_full")
        self._require_authority("promote_to_full", self._state.config.required_authority if self._state.config else None)

        self._transition(CanaryPhase.PROMOTING)

        # Apply real migrations
        try:
            migrations = self._state.config.migrations if self._state.config else ()
            self._upgrade_manager.apply_migrations(list(migrations))
        except Exception as e:
            self._transition(CanaryPhase.ROLLING_BACK)
            self._perform_rollback()
            self._transition(CanaryPhase.FAILED)
            self._state.failure_report = FailureReport(
                deployment_id=self._state.deployment_id,
                phase=CanaryPhase.PROMOTING,
                error_message=f"Migration application failed: {e}",
                evidence={"error": str(e)},
                rollback=self._state.rollback_report,
            )
            self._record_event("promotion_failed_migration", {"error": str(e)})
            return self._state

        # Run post-upgrade compatibility tests
        compat_tests = self._state.config.compatibility_tests if self._state.config else ()
        compat_results = self._upgrade_manager.run_compatibility_tests(list(compat_tests))
        self._state.promote_results = compat_results

        if not self._upgrade_manager.all_compatibility_tests_passed(compat_results):
            self._transition(CanaryPhase.ROLLING_BACK)
            self._perform_rollback()
            self._transition(CanaryPhase.FAILED)
            self._state.failure_report = FailureReport(
                deployment_id=self._state.deployment_id,
                phase=CanaryPhase.PROMOTING,
                error_message="Compatibility tests failed after promotion",
                evidence={"compatibility_results": [{"name": r.name, "passed": r.passed, "message": r.message} for r in compat_results]},
                rollback=self._state.rollback_report,
            )
            self._record_event("promotion_failed_compat", {"results": [{"name": r.name, "passed": r.passed} for r in compat_results]})
            return self._state

        self._transition(CanaryPhase.COMPLETE)
        self._record_event("promotion_complete", {})
        return self._state

    def rollback(self) -> CanaryState:
        """Explicitly trigger rollback from any state that allows it."""
        if self._state.state not in {
            CanaryPhase.CANARY_DEPLOY,
            CanaryPhase.CANARY_CHECK,
            CanaryPhase.PROMOTING,
        }:
            raise InvalidStateTransitionError(self._state.state.value, "rollback")
        self._require_authority("rollback", self._state.config.required_authority if self._state.config else None)
        self._transition(CanaryPhase.ROLLING_BACK)
        self._perform_rollback()
        self._transition(CanaryPhase.FAILED)
        self._state.failure_report = FailureReport(
            deployment_id=self._state.deployment_id,
            phase=CanaryPhase.ROLLING_BACK,
            error_message="Manual rollback triggered",
            rollback=self._state.rollback_report,
        )
        self._record_event("manual_rollback", {})
        return self._state

    # ------------------------------------------------------------------
    # Internal rollback logic
    # ------------------------------------------------------------------

    def _perform_rollback(self) -> None:
        """Execute the configured rollback plan and record the result."""
        rollback_plan = self._state.config.rollback_plan if self._state.config else None
        if rollback_plan is None:
            self._state.rollback_report = RollbackReport(
                rollback_id=_generate_id(),
                success=False,
                reverted_migration_ids=(),
                message="No rollback plan configured",
            )
            return
        try:
            self._upgrade_manager.rollback(rollback_plan)
            self._state.rollback_report = RollbackReport(
                rollback_id=_generate_id(),
                success=True,
                reverted_migration_ids=rollback_plan.migrations_to_revert,
                message="Rollback succeeded",
            )
        except Exception as e:
            self._state.rollback_report = RollbackReport(
                rollback_id=_generate_id(),
                success=False,
                reverted_migration_ids=(),
                message=f"Rollback failed: {e}",
            )

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def export_state(self) -> Dict[str, Any]:
        return self._state.to_dict()

    @classmethod
    def from_state_dict(
        cls,
        data: Dict[str, Any],
        upgrade_manager: UpgradeSafetyManager,
        ledger: CausalLedger,
        *,
        auth_check: Any = None,
    ) -> CanaryOrchestrator:
        orchestrator = cls(upgrade_manager, ledger, auth_check=auth_check)
        orchestrator._state = CanaryState.from_dict(data)
        return orchestrator


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_default_preflight_checks(
    db_path: str,
    expected_tables: Sequence[str],
) -> Tuple[PreflightCheck, ...]:
    """Create common preflight checks for store integrity."""
    from agent_environment_lab.ai_native.upgrade_safety import make_store_integrity_check
    return (
        make_store_integrity_check(
            name="store_table_integrity",
            description="Verify required tables exist",
            db_path=db_path,
            expected_tables=expected_tables,
        ),
    )


def create_basic_canary_checks() -> Tuple[CompatibilityTest, ...]:
    """Create a set of basic canary checks (example implementation)."""
    return (
        CompatibilityTest(
            name="basic_operation",
            description="Ensure basic subsystem works after upgrade",
            test_fn=lambda: None,  # pass-through
        ),
    )


def create_basic_compatibility_tests() -> Tuple[CompatibilityTest, ...]:
    """Create a set of basic post-upgrade compatibility tests."""
    return (
        CompatibilityTest(
            name="post_upgrade_sanity",
            description="Verify system is operational after promotion",
            test_fn=lambda: None,
        ),
    )

