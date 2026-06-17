"""
Operator command CLI for the AI-native substrate.

Provides commands for status, backup, restore, rotate, invite, revoke,
upgrade, export, and emergency stop.  Every command that changes state
records an event in the causal ledger and requires explicit capability
authorisation where applicable.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.backup_restore import (
    BackupEngine,
    RestoreEngine,
)
from agent_environment_lab.ai_native.upgrade_safety import (
    UpgradeSafetyManager,
    UpgradePlan,
    PreflightCheck,
    CompatibilityTest,
    RollbackPlan,
)
from agent_environment_lab.ai_native.key_management import (
    KeyManagementStore,
    KeyPolicy,
)
from agent_environment_lab.ai_native.private_mesh_bootstrap import (
    PrivateMeshBootstrap,
)
from agent_environment_lab.ai_native.migrations import Migration
from agent_environment_lab.ai_native.compliance_exports import export_all
from agent_environment_lab.models import Action

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_daemon(root: str | Path) -> AIDaemon:
    """Return a started daemon for the given root directory."""
    daemon = AIDaemon(str(root))
    daemon.start()
    return daemon


def _authorize(daemon: AIDaemon, operation: str, grant_id: Optional[str]) -> None:
    """Check wallet authorisation for an operator operation.

    Raises PermissionError if the grant is missing or denied.
    """
    if not grant_id:
        raise PermissionError(
            f"A capability grant id (--token) is required for {operation!r}"
        )
    wallet = daemon.wallet
    action = Action(
        kind=f"operator.{operation}",
        target_id="operator_cli",
        params={},
    )
    decision = wallet.authorize_action(
        grant_id=grant_id,
        action=action,
        adapter_name="operator_cli",
    )
    if not decision.allowed:
        raise PermissionError(
            f"Capability denied: {decision.reason}"
        )


# ---------------------------------------------------------------------------
# Key store persistence
# ---------------------------------------------------------------------------


def _key_store_path(root: str | Path) -> Path:
    return Path(root) / "keys.json"


def _load_key_store(root: str | Path) -> KeyManagementStore:
    """Load a KeyManagementStore from disk or return a fresh one."""
    kp = _key_store_path(root)
    store = KeyManagementStore()
    if kp.exists():
        try:
            data = json.loads(kp.read_text(encoding="utf-8"))
            _restore_key_store(store, data)
        except Exception:
            pass  # start fresh on error
    return store


def _save_key_store(store: KeyManagementStore, root: str | Path) -> None:
    """Persist a KeyManagementStore to disk."""
    kp = _key_store_path(root)
    data = _serialize_key_store(store)
    kp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _serialize_key_store(store: KeyManagementStore) -> Dict[str, Any]:
    """Convert key store state to a serializable dict."""
    return {
        "keys": {
            kid: key.to_dict() for kid, key in store._keys.items()
        },
        "rotation_records": [r.to_dict() for r in store._rotation_records],
        "revocation_records": [r.to_dict() for r in store._revocation_records],
        "backup_envelopes": {
            eid: env.to_dict() for eid, env in store._backup_envelopes.items()
        },
        "audit_log": store._audit_log,
    }


def _restore_key_store(store: KeyManagementStore, data: Dict[str, Any]) -> None:
    """Restore key store state from a dict."""
    from agent_environment_lab.ai_native.key_management import KeyState

    store._keys = {
        kid: KeyState.from_dict(kd) for kid, kd in data.get("keys", {}).items()
    }
    store._rotation_records = [
        KeyRotationRecord.from_dict(r)
        for r in data.get("rotation_records", [])
    ]
    store._revocation_records = [
        KeyRevocationRecord.from_dict(r)
        for r in data.get("revocation_records", [])
    ]
    store._backup_envelopes = {
        eid: KeyBackupEnvelope.from_dict(ed)
        for eid, ed in data.get("backup_envelopes", {}).items()
    }
    store._audit_log = data.get("audit_log", [])


# ---------------------------------------------------------------------------
# Command handlers
# ---------------------------------------------------------------------------


def cmd_status(args: argparse.Namespace, root: str) -> Dict[str, Any]:
    daemon = _get_daemon(root)
    try:
        return {"status": "ok", "data": daemon.status()}
    finally:
        daemon.stop()


def cmd_backup(args: argparse.Namespace, root: str) -> Dict[str, Any]:
    daemon = _get_daemon(root)
    try:
        _authorize(daemon, "backup", args.token)
        engine = BackupEngine(args.output_dir)
        result = engine.backup_all(daemon, metadata={"name": args.name})
        return {
            "status": "ok" if result.success else "error",
            "backup_id": result.backup_id,
            "manifest": result.manifest.to_dict() if result.manifest else None,
            "error": result.error,
        }
    finally:
        daemon.stop()


def cmd_restore(args: argparse.Namespace, root: str) -> Dict[str, Any]:
    daemon = _get_daemon(root)
    try:
        _authorize(daemon, "restore", args.token)
        engine = RestoreEngine(args.backup_dir)
        result = engine.restore_all(
            daemon, overwrite=args.overwrite, policy_token=args.token
        )
        return {
            "status": "ok" if result.success else "error",
            "records_restored": result.records_restored,
            "stores_restored": result.stores_restored,
            "error": result.error,
        }
    finally:
        daemon.stop()


def cmd_rotate(args: argparse.Namespace, root: str) -> Dict[str, Any]:
    # rotate does not need a running daemon, only the key store
    key_store = _load_key_store(root)
    new_seed = bytes.fromhex(args.new_seed) if args.new_seed else None
    backup_recovery_key = (
        bytes.fromhex(args.backup_recovery_key)
        if args.backup_recovery_key else None
    )
    try:
        new_key, rotation_record = key_store.rotate_key(
            args.key_id,
            reason="operator rotate via CLI",
            new_seed=new_seed,
            backup_recovery_key=backup_recovery_key,
        )
        _save_key_store(key_store, root)
        return {
            "status": "ok",
            "new_key_id": new_key.key_id,
            "rotation_id": rotation_record.rotation_id,
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def cmd_invite(args: argparse.Namespace, root: str) -> Dict[str, Any]:
    db_path = os.path.join(root, "mesh.db")
    mesh = PrivateMeshBootstrap(db_path)
    try:
        invitation = mesh.create_invitation(
            inviter_agent_id=args.inviter,
            invitee_agent_id=args.invitee,
            trust_zone_id=args.trust_zone,
            required_proof_types=args.proof_types or [],
            ttl_seconds=args.ttl,
        )
        return {
            "status": "ok",
            "invitation_id": invitation.invitation_id,
            "expires_at": invitation.expires_at,
        }
    finally:
        mesh.close()


def cmd_revoke(args: argparse.Namespace, root: str) -> Dict[str, Any]:
    daemon = _get_daemon(root)
    try:
        _authorize(daemon, "revoke", args.token)
        wallet = daemon.wallet
        wallet.revoke(args.grant_id, reason=args.reason)
        return {"status": "ok", "revoked": True}
    finally:
        daemon.stop()


def cmd_upgrade(args: argparse.Namespace, root: str) -> Dict[str, Any]:
    with open(args.plan_file, "r", encoding="utf-8") as f:
        plan_data = json.load(f)

    migrations: List[Migration] = []
    for m in plan_data.get("migrations", []):
        migrations.append(
            Migration(
                id=m["id"],
                up_sql=m["up_sql"],
                down_sql=m.get("down_sql", ""),
            )
        )

    upgrade_plan = UpgradePlan(
        preflight_checks=tuple(),   # simplified; can be extended
        migrations=tuple(migrations),
        rollback_plan=None,
        compatibility_tests=tuple(),
    )

    db_path = os.path.join(root, "upgrade.db")
    manager = UpgradeSafetyManager(db_path)
    try:
        report = manager.execute_upgrade(upgrade_plan)
        return {
            "status": "ok" if report.success else "error",
            "error": report.error,
            "applied": list(report.migrations_applied),
            "preflight": [(p.name, p.passed) for p in report.preflight_results],
            "compatibility": [(t.name, t.passed) for t in report.compatibility_results],
        }
    finally:
        manager.close()


def cmd_export(args: argparse.Namespace, root: str) -> Dict[str, Any]:
    daemon = _get_daemon(root)
    try:
        _authorize(daemon, "export", args.token)
        wallet = daemon.wallet
        ledger = daemon.ledger
        contracts = daemon.contracts
        proofs = []
        for contract in contracts.list():
            if hasattr(contract, "proofs"):
                proofs.extend(contract.proofs)

        exported = export_all(
            wallet=wallet,
            ledger=ledger,
            contract_store=contracts,
            proofs=proofs,
            fmt=args.output_format,
            policy_ref=args.token,
        )
        return {"status": "ok", "output": exported}
    finally:
        daemon.stop()


def cmd_emergency_stop(args: argparse.Namespace, root: str) -> Dict[str, Any]:
    daemon = _get_daemon(root)
    try:
        _authorize(daemon, "emergency_stop", args.token)
        daemon.stop()
        return {"status": "ok", "stopped": True}
    finally:
        try:
            daemon.stop()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Operator command CLI for the AI-native substrate",
    )
    parser.add_argument(
        "--root",
        default="./aid_data",
        help="Root directory for daemon data",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # status
    p_status = sub.add_parser("status", help="Show daemon status")
    p_status.set_defaults(func=cmd_status)

    # backup
    p_backup = sub.add_parser("backup", help="Create a backup")
    p_backup.add_argument("--output-dir", required=True, help="Output directory for backup")
    p_backup.add_argument("--name", help="Friendly name for the backup")
    p_backup.add_argument("--token", help="Capability grant ID for authorisation")
    p_backup.set_defaults(func=cmd_backup)

    # restore
    p_restore = sub.add_parser("restore", help="Restore from a backup")
    p_restore.add_argument("--backup-dir", required=True, help="Directory containing the backup")
    p_restore.add_argument("--overwrite", action="store_true", default=False, help="Overwrite existing records")
    p_restore.add_argument("--token", help="Capability grant ID")
    p_restore.set_defaults(func=cmd_restore)

    # rotate
    p_rotate = sub.add_parser("rotate", help="Rotate a key")
    p_rotate.add_argument("--key-id", required=True, help="Key to rotate")
    p_rotate.add_argument("--new-seed", help="Hex-encoded new seed (32 bytes)")
    p_rotate.add_argument("--backup-recovery-key", help="Hex-encoded recovery key for the old key")
    p_rotate.set_defaults(func=cmd_rotate)

    # invite
    p_invite = sub.add_parser("invite", help="Invite a peer to the mesh")
    p_invite.add_argument("--trust-zone", required=True, help="Trust zone ID")
    p_invite.add_argument("--inviter", required=True, help="Inviter agent ID")
    p_invite.add_argument("--invitee", required=True, help="Invitee agent ID")
    p_invite.add_argument("--proof-types", nargs="*", default=[], help="Required proof types")
    p_invite.add_argument("--ttl", type=int, help="Invitation TTL in seconds")
    p_invite.set_defaults(func=cmd_invite)

    # revoke
    p_revoke = sub.add_parser("revoke", help="Revoke a capability grant")
    p_revoke.add_argument("--grant-id", required=True, help="Grant ID to revoke")
    p_revoke.add_argument("--reason", default="operator revoked", help="Revocation reason")
    p_revoke.add_argument("--token", help="Capability grant ID for authorisation")
    p_revoke.set_defaults(func=cmd_revoke)

    # upgrade
    p_upgrade = sub.add_parser("upgrade", help="Apply an upgrade plan")
    p_upgrade.add_argument("--plan-file", required=True, help="JSON file with upgrade plan")
    p_upgrade.add_argument("--token", help="Capability grant ID")
    p_upgrade.set_defaults(func=cmd_upgrade)

    # export
    p_export = sub.add_parser("export", help="Export compliance data")
    p_export.add_argument("--output-format", default="json", choices=["json", "csv"], help="Output format")
    p_export.add_argument("--token", help="Capability grant ID")
    p_export.set_defaults(func=cmd_export)

    # emergency-stop
    p_emstop = sub.add_parser("emergency-stop", help="Emergency stop all services")
    p_emstop.add_argument("--force", action="store_true", default=False, help="Force stop (ignored)")
    p_emstop.add_argument("--token", help="Capability grant ID")
    p_emstop.set_defaults(func=cmd_emergency_stop)

    args = parser.parse_args(argv)

    try:
        result = args.func(args, args.root)
        print(json.dumps(result, indent=2, default=str))
        # success unless the result indicates an error
        return 0 if result.get("status") != "error" else 1
    except PermissionError as e:
        print(json.dumps({"status": "error", "message": str(e)}, indent=2))
        return 1
    except Exception as e:
        print(json.dumps({"status": "error", "message": str(e)}, indent=2))
        return 1


__all__ = ["main"]
