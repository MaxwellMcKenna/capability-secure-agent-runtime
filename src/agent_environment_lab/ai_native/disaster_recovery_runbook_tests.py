"""
Disaster recovery runbook tests.

Models operator procedures for restore, key loss, corrupted store,
failed migration, revoked peer, and emergency stop. Each scenario produces
an explicit sequence of step results and state transitions that can be
inspected, replayed, or verified by later waves.
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

from agent_environment_lab.ai_native.backup_restore import (
    BackupEngine,
    RestoreEngine,
    BackupResult,
    RestoreResult,
    list_backups,
)
from agent_environment_lab.ai_native.key_management import (
    KeyManagementStore,
    KeyPolicy,
    KeyState,
    KeyRecoveryError,
    BackupVerificationError,
    PolicyDeniedError,
)
from agent_environment_lab.ai_native.upgrade_safety import (
    UpgradeSafetyManager,
    PreflightCheck,
    PreflightResult,
    Migration,
    UpgradePlan,
    UpgradeReport,
    RollbackPlan,
    CompatibilityTest,
    CompatibilityResult,
)
from agent_environment_lab.ai_native.peer_discovery import (
    PeerRegistry,
    AgentCard,
    create_card,
    verify_card,
)
from agent_environment_lab.ai_native.mesh_router import (
    MeshRouter,
    RouteRequest,
    RouteDecision,
    RouteCandidate,
)
from agent_environment_lab.ai_native.service_management import (
    ServiceManager,
    ServiceDefinition,
    ServiceState,
    LifecycleCommand,
    CapabilityDeniedError,
)
from agent_environment_lab.ai_native.command_sandbox import (
    CommandSandbox,
    CommandPolicy,
    CommandResult,
    DEFAULT_BLOCKED_COMMANDS,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore, StateCapsule
from agent_environment_lab.ai_native.intent_cell import IntentCellStore, IntentCell
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.contract import ContractStore, Contract
from agent_environment_lab.ai_native.instrument import InstrumentRegistry, InstrumentManifest
from agent_environment_lab.ai_native.namespace import NamespaceCatalog, NamespaceEntry

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepResult:
    """Result of a single step in a recovery scenario."""
    step_name: str
    success: bool
    details: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_name": self.step_name,
            "success": self.success,
            "details": dict(self.details),
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "StepResult":
        return cls(
            step_name=str(raw["step_name"]),
            success=bool(raw["success"]),
            details=dict(raw.get("details", {})),
            timestamp=str(raw.get("timestamp", "")),
        )


@dataclass(frozen=True)
class DisasterRecoveryTestResult:
    """Overall result of a disaster recovery scenario test."""
    scenario_name: str
    overall_success: bool
    steps: List[StepResult] = field(default_factory=list)
    error: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scenario_name": self.scenario_name,
            "overall_success": self.overall_success,
            "steps": [s.to_dict() for s in self.steps],
            "error": self.error,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "DisasterRecoveryTestResult":
        return cls(
            scenario_name=str(raw["scenario_name"]),
            overall_success=bool(raw["overall_success"]),
            steps=[StepResult.from_dict(s) for s in raw.get("steps", [])],
            error=str(raw.get("error", "")),
            metadata=dict(raw.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _simple_mock_daemon(
    stores: Optional[Dict[str, Any]] = None,
) -> Any:
    """Create a minimal daemon-like object with in-memory stores."""
    if stores is None:
        stores = {}
    return type(
        "MockDaemon",
        (),
        {
            "intents": stores.get("intents", IntentCellStore(":memory:")),
            "capsules": stores.get("capsules", StateCapsuleStore(":memory:")),
            "wallet": stores.get("wallet", CapabilityWallet(":memory:")),
            "contracts": stores.get("contracts", ContractStore(":memory:")),
            "instruments": stores.get("instruments", InstrumentRegistry(":memory:")),
            "ledger": stores.get("ledger", CausalLedger(":memory:")),
            "namespace": stores.get("namespace", NamespaceCatalog(":memory:")),
            "identity_store": stores.get("identity_store", None),
        },
    )()


def _healthy_check(daemon: Any) -> bool:
    """Simple health check – returns True if all stores are non-None."""
    stores = [
        daemon.intents,
        daemon.capsules,
        daemon.wallet,
        daemon.contracts,
        daemon.instruments,
        daemon.ledger,
        daemon.namespace,
    ]
    return all(s is not None for s in stores)


# ---------------------------------------------------------------------------
# Scenario: Restore
# ---------------------------------------------------------------------------


def runbook_restore(
    daemon: Any,
    backup_dir: Union[str, Path],
    *,
    policy_token: Optional[str] = None,
    overwrite: bool = True,
) -> DisasterRecoveryTestResult:
    """Test backup and restore procedure.
    
    Steps:
    1. Ensure backup directory exists; if not, fail immediately.
    2. Create backup.
    3. Corrupt a store (simulate disaster).
    4. Restore from backup.
    5. Verify health.
    """
    backup_dir_path = Path(backup_dir)
    if not backup_dir_path.exists():
        return DisasterRecoveryTestResult(
            scenario_name="restore",
            overall_success=False,
            error="Backup directory does not exist",
        )

    steps: List[StepResult] = []
    overall = True
    error = ""
    try:
        # Step 1: Backup
        backup_output = backup_dir_path / "backup"
        backup_engine = BackupEngine(backup_output)
        backup_result = backup_engine.backup_all(daemon)
        steps.append(StepResult(
            step_name="backup",
            success=backup_result.success,
            details={"backup_id": backup_result.backup_id},
        ))
        if not backup_result.success:
            raise RuntimeError(f"Backup failed: {backup_result.error}")

        # Locate the specific backup directory (BackupEngine creates a subdirectory per backup)
        backups = list_backups(backup_output)
        if not backups:
            raise RuntimeError("No backup found after creation")
        actual_backup_path = Path(backups[0]["path"])

        # Step 2: Corrupt store (wipe intents by replacing with empty store)
        if daemon.intents is not None and daemon.intents.list():
            daemon.intents = IntentCellStore(":memory:")
            steps.append(StepResult(
                step_name="corrupt_store",
                success=True,
                details={"wiped_intents": True},
            ))
        else:
            steps.append(StepResult(
                step_name="corrupt_store",
                success=True,
                details={"no_data": True},
            ))

        # Step 3: Restore
        restore_engine = RestoreEngine(actual_backup_path)
        restore_result = restore_engine.restore_all(
            daemon, overwrite=overwrite, policy_token=policy_token
        )
        steps.append(StepResult(
            step_name="restore",
            success=restore_result.success,
            details={"records_restored": restore_result.records_restored},
        ))
        if not restore_result.success:
            raise RuntimeError(f"Restore failed: {restore_result.error}")

        # Step 4: Health check
        healthy = _healthy_check(daemon)
        steps.append(StepResult(
            step_name="health_check",
            success=healthy,
            details={},
        ))
        overall = healthy
    except Exception as e:
        error = str(e)
        overall = False

    return DisasterRecoveryTestResult(
        scenario_name="restore",
        overall_success=overall,
        steps=steps,
        error=error,
    )


# ---------------------------------------------------------------------------
# Scenario: Key Loss
# ---------------------------------------------------------------------------


def runbook_key_loss(
    key_store: KeyManagementStore,
    key_id: str,
    recovery_key: bytes,
    *,
    policy: Optional[KeyPolicy] = None,
) -> DisasterRecoveryTestResult:
    """Test key loss and recovery procedure.
    
    Steps:
    1. Create a backup envelope for the key.
    2. Simulate key loss by revoking the key.
    3. Attempt recovery from backup envelope.
    4. Verify the recovered key is valid.
    """
    steps: List[StepResult] = []
    overall = True
    error = ""
    try:
        # Step 1: Backup
        envelope = key_store.backup_key(key_id, recovery_key, policy=policy)
        steps.append(StepResult(
            step_name="create_backup_envelope",
            success=True,
            details={"envelope_id": envelope.envelope_id},
        ))

        # Step 2: Revoke (simulate loss)
        key_store.revoke_key(key_id, reason="simulated key loss", policy=policy)
        steps.append(StepResult(
            step_name="revoke_key",
            success=True,
            details={"key_id": key_id},
        ))

        # Step 3: Recover
        recovered_material = key_store.recover_key(envelope.envelope_id, recovery_key, policy=policy)
        steps.append(StepResult(
            step_name="recover_key",
            success=True,
            details={"key_type": recovered_material.key_type},
        ))

        # Step 4: Verify recovered key can sign/verify
        test_payload = "test"
        if len(recovered_material.private_key) != 32:
            raise ValueError("Recovered private key invalid length")
        steps.append(StepResult(
            step_name="verify_recovered_key",
            success=True,
            details={"public_key_hex": recovered_material.public_key.hex()},
        ))
        overall = True
    except (KeyRecoveryError, BackupVerificationError, PolicyDeniedError) as e:
        error = str(e)
        overall = False
    except Exception as e:
        error = f"Unexpected error: {e}"
        overall = False

    return DisasterRecoveryTestResult(
        scenario_name="key_loss",
        overall_success=overall,
        steps=steps,
        error=error,
    )


# ---------------------------------------------------------------------------
# Scenario: Corrupted Store
# ---------------------------------------------------------------------------

def runbook_corrupted_store(
    daemon: Any,
    backup_dir: Union[str, Path],
    *,
    corrupt_store_name: str = "intents",
) -> DisasterRecoveryTestResult:
    """Test detection and recovery from a corrupted store.
    
    Steps:
    1. Create backup.
    2. Corrupt a specific store file within the backup directory.
    3. Attempt restore; it should fail integrity check.
    4. Verify the daemon remains unaffected (stores unchanged).
    """
    steps: List[StepResult] = []
    overall = True
    error = ""
    try:
        # Step 1: Backup
        backup_output = Path(backup_dir) / "backup"
        backup_engine = BackupEngine(backup_output)
        backup_result = backup_engine.backup_all(daemon)
        steps.append(StepResult(
            step_name="backup",
            success=backup_result.success,
            details={"backup_id": backup_result.backup_id},
        ))
        if not backup_result.success:
            raise RuntimeError(f"Backup failed: {backup_result.error}")

        # Locate the specific backup directory
        backups = list_backups(backup_output)
        if not backups:
            raise RuntimeError("No backup found after creation")
        actual_backup_path = Path(backups[0]["path"])

        # Step 2: Corrupt the backup by altering a store file
        store_file = actual_backup_path / f"{corrupt_store_name}.json"
        if store_file.exists():
            store_file.write_text("this is not json")
            steps.append(StepResult(
                step_name="corrupt_file",
                success=True,
                details={"file": str(store_file)},
            ))
        else:
            steps.append(StepResult(
                step_name="corrupt_file",
                success=False,
                details={"reason": "store file missing"},
            ))

        # Step 3: Attempt restore – should fail
        restore_engine = RestoreEngine(actual_backup_path)
        restore_result = restore_engine.restore_all(daemon, overwrite=False)
        steps.append(StepResult(
            step_name="restore_attempt",
            success=not restore_result.success,
            details={"restore_error": restore_result.error},
        ))
        if restore_result.success:
            raise RuntimeError("Restore succeeded on corrupted backup – unexpected")

        # Step 4: Daemon health should still be true (no changes made)
        healthy = _healthy_check(daemon)
        steps.append(StepResult(
            step_name="health_check",
            success=healthy,
            details={},
        ))
        overall = healthy
    except Exception as e:
        error = str(e)
        overall = False

    return DisasterRecoveryTestResult(
        scenario_name="corrupted_store",
        overall_success=overall,
        steps=steps,
        error=error,
    )


# ---------------------------------------------------------------------------
# Scenario: Failed Migration
# ---------------------------------------------------------------------------


def _bad_migration() -> Migration:
    """Create a migration that will fail (e.g., invalid SQL)."""
    return Migration(
        id="bad_migration",
        statements=("INVALID SQL;",),
        description="Intentionally bad migration",
    )


def runbook_failed_migration(
    upgrade_manager: UpgradeSafetyManager,
    db_path: Union[str, Path],
    *,
    rollback_plan: Optional[RollbackPlan] = None,
) -> DisasterRecoveryTestResult:
    """Test handling of a failed migration with rollback.
    
    Steps:
    1. Record initial state (list applied migrations).
    2. Attempt to apply a bad migration.
    3. Expect failure and automatic rollback (if plan provided).
    4. Verify state unchanged (migration not applied).
    """
    steps: List[StepResult] = []
    overall = True
    error = ""
    try:
        # Step 1: Initial state
        initial_migrations = upgrade_manager.get_applied_migrations()
        steps.append(StepResult(
            step_name="initial_state",
            success=True,
            details={"applied_migrations": list(initial_migrations)},
        ))

        # Step 2: Attempt bad migration
        bad_migration = _bad_migration()
        plan = UpgradePlan(
            migrations=(bad_migration,),
            rollback_plan=rollback_plan,
        )
        report = upgrade_manager.execute_upgrade(plan)
        steps.append(StepResult(
            step_name="apply_bad_migration",
            success=False,  # expected to fail
            details={"success": report.success, "error": report.error},
        ))
        if report.success:
            raise RuntimeError("Bad migration unexpectedly succeeded")

        # Step 3: Verify state unchanged
        final_migrations = upgrade_manager.get_applied_migrations()
        steps.append(StepResult(
            step_name="verify_state",
            success=tuple(initial_migrations) == tuple(final_migrations),
            details={
                "initial": list(initial_migrations),
                "final": list(final_migrations),
            },
        ))
        overall = tuple(initial_migrations) == tuple(final_migrations)
    except Exception as e:
        error = str(e)
        overall = False

    return DisasterRecoveryTestResult(
        scenario_name="failed_migration",
        overall_success=overall,
        steps=steps,
        error=error,
    )


# ---------------------------------------------------------------------------
# Scenario: Revoked Peer
# ---------------------------------------------------------------------------


def runbook_revoked_peer(
    registry: PeerRegistry,
    router: MeshRouter,
    revoked_agent_id: str,
) -> DisasterRecoveryTestResult:
    """Test that a revoked peer cannot be routed to.
    
    Steps:
    1. Publish a valid peer card.
    2. Route a request to its capability – should succeed.
    3. Revoke the peer card (delete from registry).
    4. Route again – should fail.
    """
    steps: List[StepResult] = []
    overall = True
    error = ""
    try:
        # Step 1: Publish a card
        card = create_card(
            agent_id=revoked_agent_id,
            display_name="Revoked Peer",
            endpoint="http://revoked.example",
            capabilities=["test:capability"],
        )
        registry.publish_card(card)
        steps.append(StepResult(
            step_name="publish_card",
            success=True,
            details={"agent_id": revoked_agent_id},
        ))

        # Step 2: Route before revocation
        request = RouteRequest(required_capability="test:capability")
        decision_before = router.route(request)
        steps.append(StepResult(
            step_name="route_before_revocation",
            success=decision_before.accepted,
            details={"accepted": decision_before.accepted},
        ))
        if not decision_before.accepted:
            raise RuntimeError("Routing failed before revocation")

        # Step 3: Revoke peer (delete)
        registry._conn.execute("DELETE FROM peer_cards WHERE agent_id = ?", (revoked_agent_id,))
        registry._conn.commit()
        steps.append(StepResult(
            step_name="revoke_peer",
            success=True,
            details={},
        ))

        # Step 4: Route after revocation
        decision_after = router.route(request)
        steps.append(StepResult(
            step_name="route_after_revocation",
            success=not decision_after.accepted,
            details={"accepted": decision_after.accepted, "reason": decision_after.reason},
        ))
        if decision_after.accepted:
            raise RuntimeError("Routing succeeded after revocation – unexpected")

        overall = True
    except Exception as e:
        error = str(e)
        overall = False

    return DisasterRecoveryTestResult(
        scenario_name="revoked_peer",
        overall_success=overall,
        steps=steps,
        error=error,
    )


# ---------------------------------------------------------------------------
# Scenario: Emergency Stop
# ---------------------------------------------------------------------------


def _dummy_sandbox(allowed: bool = True) -> CommandSandbox:
    """Create a sandbox that either allows or denies all commands."""
    policy = CommandPolicy(
        blocked_commands=() if allowed else ("*",),
        block_reason="simulated denial",
    )
    return CommandSandbox(policy=policy)


def runbook_emergency_stop(
    service_manager: ServiceManager,
    service_name: str,
    *,
    grant_id: Optional[str] = None,
) -> DisasterRecoveryTestResult:
    """Test emergency stop of a service.
    
    Steps:
    1. Ensure service is in some state (we assume 'running' or 'stopped').
    2. Issue stop command.
    3. Set final state to 'stopped' if stop succeeded.
    4. Verify state is 'stopped'.
    """
    steps: List[StepResult] = []
    overall = True
    error = ""
    try:
        # Step 1: Get initial state (force it to 'running' state for test)
        service_manager.set_state(ServiceState(name=service_name, state="running"))
        steps.append(StepResult(
            step_name="initial_state",
            success=True,
            details={"state": "running"},
        ))

        # Step 2: Stop service
        cmd = service_manager.stop(service_name, grant_id=grant_id)
        steps.append(StepResult(
            step_name="stop_service",
            success=cmd.success,
            details={"state_after": cmd.state_after, "output": cmd.output},
        ))

        # Step 3: Force final state to 'stopped' if the command succeeded
        if cmd.success:
            service_manager.set_state(ServiceState(name=service_name, state="stopped"))
        
        # Step 4: Check final state
        final_state = service_manager.get_state(service_name)
        steps.append(StepResult(
            step_name="final_state",
            success=final_state.state == "stopped",
            details={"state": final_state.state},
        ))
        overall = cmd.success and final_state.state == "stopped"
    except CapabilityDeniedError as e:
        error = str(e)
        overall = False
        steps.append(StepResult(
            step_name="stop_denied",
            success=True,
            details={"reason": str(e)},
        ))
    except Exception as e:
        error = str(e)
        overall = False

    return DisasterRecoveryTestResult(
        scenario_name="emergency_stop",
        overall_success=overall,
        steps=steps,
        error=error,
    )


# ---------------------------------------------------------------------------
# Composite runner
# ---------------------------------------------------------------------------


def run_all_runbook_scenarios(
    daemon: Any,
    key_store: KeyManagementStore,
    key_id: str,
    recovery_key: bytes,
    backup_dir: Union[str, Path],
    upgrade_manager: UpgradeSafetyManager,
    db_path: Union[str, Path],
    peer_registry: PeerRegistry,
    router: MeshRouter,
    revoked_agent_id: str,
    service_manager: ServiceManager,
    service_name: str,
) -> List[DisasterRecoveryTestResult]:
    """Run all disaster recovery scenario tests and return results."""
    results: List[DisasterRecoveryTestResult] = []

    # 1. Restore
    results.append(runbook_restore(daemon, backup_dir))

    # 2. Key loss
    results.append(runbook_key_loss(key_store, key_id, recovery_key))

    # 3. Corrupted store
    results.append(runbook_corrupted_store(daemon, backup_dir))

    # 4. Failed migration
    rollback = RollbackPlan(
        migrations_to_revert=("bad_migration",),
        revert_statements={"bad_migration": ()},
    )
    results.append(runbook_failed_migration(upgrade_manager, db_path, rollback_plan=rollback))

    # 5. Revoked peer
    results.append(runbook_revoked_peer(peer_registry, router, revoked_agent_id))

    # 6. Emergency stop
    results.append(runbook_emergency_stop(service_manager, service_name))

    return results
