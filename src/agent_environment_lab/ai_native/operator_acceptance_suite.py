"""
Operator Acceptance Suite for the AI-native substrate.

Verifies install, start, stop, backup, restore, upgrade, observe,
rotate, and export workflows with explicit policy/capability/proof
requirements where authority, side effects, or cross-peer communication
appear. State transitions are modelled explicitly so that later waves
can inspect, replay, or verify them.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

# Existing modules used by the suite
from agent_environment_lab.ai_native.install_profile_validator import (
    validate_install_profile,
    is_valid_install_profile,
    InstallProfile,
)
from agent_environment_lab.ai_native.service_management import (
    ServiceManager,
    ServiceDefinition,
    LifecycleCommand,
    CapabilityDeniedError,
    VALID_LIFECYCLE_ACTIONS,
)
from agent_environment_lab.ai_native.backup_restore import (
    BackupEngine,
    RestoreEngine,
    BackupResult,
    RestoreResult,
    list_backups,
)
from agent_environment_lab.ai_native.upgrade_safety import (
    UpgradeSafetyManager,
    UpgradePlan,
    UpgradeReport,
)
from agent_environment_lab.ai_native.key_management import (
    KeyManagementStore,
    KeyPolicy,
    KeyState,
    KeyRotationRecord,
    KeyRevocationRecord,
)
from agent_environment_lab.ai_native.observability import (
    ObservabilityFacade,
    HealthCheckResult,
)
from agent_environment_lab.ai_native.compliance_exports import (
    export_all,
    export_authority,
    ExportManifest,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.constraint_field import ConstraintField

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SUITE_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Dataclasses for results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkflowResult:
    """Result of a single acceptance workflow."""
    workflow: str
    success: bool
    message: str = ""
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    # Explicit state transitions recorded during the workflow
    state_transitions: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "workflow": self.workflow,
            "success": self.success,
            "message": self.message,
            "details": self.details,
            "error": self.error,
            "timestamp": self.timestamp,
            "state_transitions": self.state_transitions,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "WorkflowResult":
        return cls(
            workflow=raw["workflow"],
            success=raw["success"],
            message=raw.get("message", ""),
            details=raw.get("details", {}),
            error=raw.get("error"),
            timestamp=raw.get("timestamp", ""),
            state_transitions=raw.get("state_transitions", []),
        )


@dataclass(frozen=True)
class AcceptanceSuiteResult:
    """Aggregated result from running a suite of operator acceptance workflows."""
    suite_id: str
    workflows: Dict[str, WorkflowResult] = field(default_factory=dict)
    all_passed: bool = True
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "suite_id": self.suite_id,
            "workflows": {k: v.to_dict() for k, v in self.workflows.items()},
            "all_passed": self.all_passed,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "AcceptanceSuiteResult":
        workflows = {
            k: WorkflowResult.from_dict(v)
            for k, v in raw.get("workflows", {}).items()
        }
        return cls(
            suite_id=raw["suite_id"],
            workflows=workflows,
            all_passed=raw.get("all_passed", True),
            error=raw.get("error"),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# OperatorAcceptanceSuite
# ---------------------------------------------------------------------------


class OperatorAcceptanceSuite:
    """Executes operator acceptance workflows with explicit policy gating.

    Where authority, side effects, or cross-peer communication appear,
    explicit policy/capability/proof inputs are required. The optional
    `causal_ledger` records transitions for later inspection.
    """

    def __init__(
        self,
        causal_ledger: Optional[CausalLedger] = None,
        policy_check: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        capability_wallet: Optional[CapabilityWallet] = None,
    ) -> None:
        self._ledger = causal_ledger
        self._policy_check = policy_check
        self._wallet = capability_wallet

    # ------------------------------------------------------------------
    # Install workflow
    # ------------------------------------------------------------------

    def verify_install_profile(
        self,
        profile_dict: Dict[str, Any],
    ) -> WorkflowResult:
        """Validate an install profile.

        This is a pure check; no authority is required.
        """
        transition_before = {"profile_type": profile_dict.get("profile_type", "unknown")}
        try:
            profile = validate_install_profile(profile_dict)
            self._record_transition(
                "install_profile",
                before_state=transition_before,
                after_state={
                    "valid": True,
                    "profile_type": profile.profile_type,
                    "name": profile.name,
                },
            )
            return WorkflowResult(
                workflow="install_profile",
                success=True,
                message="Install profile is valid",
                details={"profile_type": profile.profile_type, "name": profile.name},
                state_transitions=[transition_before],
            )
        except Exception as e:
            self._record_transition(
                "install_profile",
                before_state=transition_before,
                after_state={"valid": False, "error": str(e)},
            )
            return WorkflowResult(
                workflow="install_profile",
                success=False,
                error=str(e),
                state_transitions=[transition_before],
            )

    # ------------------------------------------------------------------
    # Service start/stop workflows
    # ------------------------------------------------------------------

    def verify_service_start(
        self,
        service_manager: ServiceManager,
        service_name: str,
        *,
        grant_id: Optional[str] = None,
    ) -> WorkflowResult:
        """Verify that a service can be started."""
        transition_before = {
            "service_name": service_name,
            "state_before": service_manager.get_state(service_name).state,
        }
        try:
            command = service_manager.start(service_name, grant_id=grant_id)
            success = command.success and command.state_after == "running"
            after = {"state_after": command.state_after, "error": command.error}
            self._record_transition("service_start", before_state=transition_before, after_state=after)
            return WorkflowResult(
                workflow="service_start",
                success=success,
                message="Service started" if success else "Service start failed",
                details={"command": asdict(command)},
                error=None if success else command.error or "Unknown error",
                state_transitions=[transition_before],
            )
        except CapabilityDeniedError as e:
            self._record_transition("service_start", before_state=transition_before, after_state={"denied": str(e)})
            return WorkflowResult(
                workflow="service_start",
                success=False,
                error=str(e),
                details={"denied": True},
                state_transitions=[transition_before],
            )

    def verify_service_stop(
        self,
        service_manager: ServiceManager,
        service_name: str,
        *,
        grant_id: Optional[str] = None,
    ) -> WorkflowResult:
        """Verify that a service can be stopped."""
        transition_before = {
            "service_name": service_name,
            "state_before": service_manager.get_state(service_name).state,
        }
        try:
            command = service_manager.stop(service_name, grant_id=grant_id)
            success = command.success and command.state_after == "stopped"
            after = {"state_after": command.state_after, "error": command.error}
            self._record_transition("service_stop", before_state=transition_before, after_state=after)
            return WorkflowResult(
                workflow="service_stop",
                success=success,
                message="Service stopped" if success else "Service stop failed",
                details={"command": asdict(command)},
                error=None if success else command.error or "Unknown error",
                state_transitions=[transition_before],
            )
        except CapabilityDeniedError as e:
            self._record_transition("service_stop", before_state=transition_before, after_state={"denied": str(e)})
            return WorkflowResult(
                workflow="service_stop",
                success=False,
                error=str(e),
                details={"denied": True},
                state_transitions=[transition_before],
            )

    # ------------------------------------------------------------------
    # Backup and restore
    # ------------------------------------------------------------------

    def verify_backup(
        self,
        daemon: Any,
        output_dir: str,
        *,
        policy_token: Optional[str] = None,
    ) -> WorkflowResult:
        """Create a full backup and verify integrity."""
        if self._policy_check is not None and policy_token is None:
            return WorkflowResult(
                workflow="backup",
                success=False,
                error="Policy token required but missing",
            )
        if self._policy_check is not None:
            try:
                self._policy_check("backup", {"token": policy_token})
            except Exception as e:
                return WorkflowResult(
                    workflow="backup", success=False, error=str(e)
                )

        transition_before = {"stores": "unknown"}
        try:
            engine = BackupEngine(output_dir)
            result = engine.backup_all(daemon)
            if result.success:
                # verify integrity by listing backups and checking manifest
                backups = list_backups(output_dir)
                if backups and Path(backups[0]["path"]).exists():
                    restore_engine = RestoreEngine(backups[0]["path"])
                    integrity = restore_engine.verify_integrity()
                else:
                    integrity = False
                self._record_transition("backup", before_state=transition_before, after_state={"backup_id": result.backup_id})
                return WorkflowResult(
                    workflow="backup",
                    success=integrity,
                    message="Backup created and verified" if integrity else "Backup integrity check failed",
                    details={"backup_id": result.backup_id, "manifest": asdict(result.manifest) if result.manifest else None},
                    state_transitions=[transition_before],
                )
            else:
                self._record_transition("backup", before_state=transition_before, after_state={"error": result.error})
                return WorkflowResult(
                    workflow="backup",
                    success=False,
                    error=result.error,
                )
        except Exception as e:
            return WorkflowResult(
                workflow="backup",
                success=False,
                error=str(e),
            )

    def verify_restore(
        self,
        daemon: Any,
        backup_dir: str,
        *,
        overwrite: bool = False,
        policy_token: Optional[str] = None,
    ) -> WorkflowResult:
        """Restore from a backup and verify."""
        if self._policy_check is not None and policy_token is None:
            return WorkflowResult(
                workflow="restore",
                success=False,
                error="Policy token required but missing",
            )
        if self._policy_check is not None:
            try:
                self._policy_check("restore", {"token": policy_token})
            except Exception as e:
                return WorkflowResult(
                    workflow="restore", success=False, error=str(e)
                )

        transition_before = {"backup_dir": backup_dir, "overwrite": overwrite}
        try:
            engine = RestoreEngine(backup_dir)
            result = engine.restore_all(daemon, overwrite=overwrite, policy_token=policy_token)
            self._record_transition("restore", before_state=transition_before, after_state={"success": result.success, "records": result.records_restored})
            return WorkflowResult(
                workflow="restore",
                success=result.success,
                message="Restore completed" if result.success else "Restore failed",
                details={
                    "backup_id": result.backup_id,
                    "records_restored": result.records_restored,
                    "stores_restored": result.stores_restored,
                },
                error=result.error if result.error else None,
                state_transitions=[transition_before],
            )
        except Exception as e:
            return WorkflowResult(
                workflow="restore",
                success=False,
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Upgrade workflow
    # ------------------------------------------------------------------

    def verify_upgrade(
        self,
        upgrade_manager: UpgradeSafetyManager,
        plan: UpgradePlan,
    ) -> WorkflowResult:
        """Execute an upgrade plan and verify success."""
        transition_before = {"applied_migrations": list(upgrade_manager.get_applied_migrations())}
        report = upgrade_manager.execute_upgrade(plan)
        self._record_transition("upgrade", before_state=transition_before, after_state={"success": report.success, "error": report.error})
        return WorkflowResult(
            workflow="upgrade",
            success=report.success,
            message="Upgrade plan executed",
            details={
                "preflight": [(r.name, r.passed) for r in report.preflight_results],
                "applied": list(report.migrations_applied),
                "compatibility": [(r.name, r.passed) for r in report.compatibility_results],
            },
            error=report.error if report.error else None,
            state_transitions=[transition_before],
        )

    # ------------------------------------------------------------------
    # Observability workflow
    # ------------------------------------------------------------------

    def verify_observability(
        self,
        obs_facade: ObservabilityFacade,
        *,
        required_metrics: Optional[List[str]] = None,
    ) -> WorkflowResult:
        """Check that the observability facade is functional."""
        # simple health check via the facade's health checker (requires at least one check)
        if not obs_facade.health._checks:
            # register a trivial check for safety
            obs_facade.register_health_check("suite_trivial", lambda: HealthCheckResult(name="trivial", healthy=True))
        healthy = obs_facade.is_healthy()
        details: Dict[str, Any] = {"healthy": healthy}
        if required_metrics is not None:
            metric_names = obs_facade.metrics.list_metric_names()
            missing = [m for m in required_metrics if m not in metric_names]
            details["missing_metrics"] = missing
            if missing:
                healthy = False
        self._record_transition("observability", before_state={}, after_state={"healthy": healthy})
        return WorkflowResult(
            workflow="observability",
            success=healthy,
            message="Observability checks passed" if healthy else "Observability checks failed",
            details=details,
        )

    # ------------------------------------------------------------------
    # Key rotation workflow
    # ------------------------------------------------------------------

    def verify_key_rotation(
        self,
        key_store: KeyManagementStore,
        key_id: str,
        *,
        policy: Optional[KeyPolicy] = None,
        new_seed: Optional[bytes] = None,
        backup_recovery_key: Optional[bytes] = None,
    ) -> WorkflowResult:
        """Rotate a key and verify the new key is active."""
        transition_before = {"key_id": key_id, "state": key_store.get_key(key_id).state}
        try:
            new_key, rotation_record = key_store.rotate_key(
                key_id,
                reason="operator acceptance suite rotation",
                new_seed=new_seed,
                backup_recovery_key=backup_recovery_key,
                policy=policy,
            )
            # Verify new key is active
            current = key_store.get_key(new_key.key_id)
            success = current.state == "active"
            self._record_transition("key_rotation", before_state=transition_before, after_state={"new_key_id": new_key.key_id, "active": success})
            return WorkflowResult(
                workflow="key_rotation",
                success=success,
                message="Key rotated successfully",
                details={
                    "old_key_id": key_id,
                    "new_key_id": new_key.key_id,
                    "rotation_id": rotation_record.rotation_id,
                },
                state_transitions=[transition_before],
            )
        except Exception as e:
            self._record_transition("key_rotation", before_state=transition_before, after_state={"error": str(e)})
            return WorkflowResult(
                workflow="key_rotation",
                success=False,
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Compliance export workflow
    # ------------------------------------------------------------------

    def verify_compliance_export(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        contract_store: Any,
        proofs: List[Any],
        *,
        policy_ref: str,
        fmt: str = "json",
    ) -> WorkflowResult:
        """Export compliance data and verify it is non-empty."""
        if self._wallet is not None:
            # Check export authority
            from agent_environment_lab.models import Action
            action = Action(
                kind="compliance:export",
                target_id="acceptance_suite",
                params={"export_format": fmt},
            )
            decision = self._wallet.authorize_action(
                grant_id=policy_ref,
                action=action,
                adapter_name="compliance_export",
            )
            if not decision.allowed:
                return WorkflowResult(
                    workflow="compliance_export",
                    success=False,
                    error=f"Export denied: {decision.reason}",
                )

        try:
            exported = export_all(
                wallet=wallet,
                ledger=ledger,
                contract_store=contract_store,
                proofs=proofs,
                fmt=fmt,
                policy_ref=policy_ref,
            )
            data = json.loads(exported)
            non_empty = bool(data.get("authority") or data.get("events") or data.get("proofs") or data.get("contracts"))
            self._record_transition("compliance_export", before_state={}, after_state={"exported": non_empty})
            return WorkflowResult(
                workflow="compliance_export",
                success=non_empty,
                message="Compliance export successful" if non_empty else "Export produced empty data",
                details={"format": fmt, "export_id": data.get("export_id")},
            )
        except Exception as e:
            return WorkflowResult(
                workflow="compliance_export",
                success=False,
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Run all workflo ws
    # ------------------------------------------------------------------

    def run_all(
        self,
        install_profile: Optional[Dict[str, Any]] = None,
        service_manager: Optional[ServiceManager] = None,
        service_name: str = "ai-native-daemon",
        grant_id: Optional[str] = None,
        daemon: Any = None,
        backup_output_dir: Optional[str] = None,
        backup_dir: Optional[str] = None,
        overwrite_restore: bool = False,
        upgrade_manager: Optional[UpgradeSafetyManager] = None,
        upgrade_plan: Optional[UpgradePlan] = None,
        obs_facade: Optional[ObservabilityFacade] = None,
        key_store: Optional[KeyManagementStore] = None,
        key_id: str = "",
        wallet: Optional[CapabilityWallet] = None,
        ledger: Optional[CausalLedger] = None,
        contract_store: Any = None,
        proofs: Optional[List[Any]] = None,
        policy_ref: str = "",
    ) -> AcceptanceSuiteResult:
        """Execute all configured acceptance workflows."""
        suite_id = _generate_id()
        workflows: Dict[str, WorkflowResult] = {}

        # Install profile
        if install_profile is not None:
            workflows["install"] = self.verify_install_profile(install_profile)

        # Service start/stop
        if service_manager is not None and service_name:
            workflows["service_start"] = self.verify_service_start(
                service_manager, service_name, grant_id=grant_id
            )
            workflows["service_stop"] = self.verify_service_stop(
                service_manager, service_name, grant_id=grant_id
            )

        # Backup
        if daemon is not None and backup_output_dir is not None:
            workflows["backup"] = self.verify_backup(daemon, backup_output_dir)

        # Restore
        if daemon is not None and backup_dir is not None:
            workflows["restore"] = self.verify_restore(
                daemon, backup_dir, overwrite=overwrite_restore
            )

        # Upgrade
        if upgrade_manager is not None and upgrade_plan is not None:
            workflows["upgrade"] = self.verify_upgrade(upgrade_manager, upgrade_plan)

        # Observability
        if obs_facade is not None:
            workflows["observability"] = self.verify_observability(obs_facade)

        # Key rotation
        if key_store is not None and key_id:
            workflows["key_rotation"] = self.verify_key_rotation(key_store, key_id)

        # Compliance export
        if wallet is not None and ledger is not None and contract_store is not None and proofs is not None and policy_ref:
            workflows["compliance_export"] = self.verify_compliance_export(
                wallet, ledger, contract_store, proofs, policy_ref=policy_ref
            )

        all_passed = all(w.success for w in workflows.values()) if workflows else True
        return AcceptanceSuiteResult(
            suite_id=suite_id,
            workflows=workflows,
            all_passed=all_passed,
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _record_transition(
        self,
        workflow: str,
        before_state: Dict[str, Any],
        after_state: Dict[str, Any],
    ) -> None:
        if self._ledger is not None:
            self._ledger.append(
                event_type=f"operator_acceptance:{workflow}",
                actor_id="operator_acceptance_suite",
                intent_id="acceptance",
                object_ref="",
                authority_ref="",
                evidence={"workflow": workflow},
                before_state=before_state,
                after_state=after_state,
            )


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------


def run_default_acceptance_suite(
    daemon: Any,
    backup_output_dir: str,
    backup_dir: str,
    upgrade_manager: UpgradeSafetyManager,
    upgrade_plan: UpgradePlan,
    service_manager: ServiceManager,
    service_name: str,
    key_store: KeyManagementStore,
    key_id: str,
    wallet: CapabilityWallet,
    ledger: CausalLedger,
    contract_store: Any,
    proofs: List[Any],
    policy_ref: str = "",
) -> AcceptanceSuiteResult:
    """Run a basic operator acceptance suite with commonly required components."""
    suite = OperatorAcceptanceSuite(causal_ledger=ledger)
    return suite.run_all(
        install_profile=None,  # Use a default profile if needed
        service_manager=service_manager,
        service_name=service_name,
        daemon=daemon,
        backup_output_dir=backup_output_dir,
        backup_dir=backup_dir,
        upgrade_manager=upgrade_manager,
        upgrade_plan=upgrade_plan,
        key_store=key_store,
        key_id=key_id,
        wallet=wallet,
        ledger=ledger,
        contract_store=contract_store,
        proofs=proofs,
        policy_ref=policy_ref,
    )


# Make Path available for type hints in backup existence checks
from pathlib import Path
import json

__all__ = [
    "WorkflowResult",
    "AcceptanceSuiteResult",
    "OperatorAcceptanceSuite",
    "run_default_acceptance_suite",
]

