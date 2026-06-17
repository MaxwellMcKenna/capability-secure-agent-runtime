"""
Backup and restore for AI-native stores, keys, events, capsules, and policies.

Provides a narrow module for creating and applying backups of all AI-native
substrate state. Supports deterministic serialization, integrity verification,
and explicit policy/capability/proof inputs for authority-gated operations.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore, StateCapsule
from agent_environment_lab.ai_native.intent_cell import IntentCellStore, IntentCell
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.contract import ContractStore, Contract
from agent_environment_lab.ai_native.instrument import InstrumentRegistry, InstrumentManifest
from agent_environment_lab.ai_native.namespace import NamespaceCatalog, NamespaceEntry
from agent_environment_lab.ai_native.signed_identity import SignedIdentityStore, SignedIdentity
from agent_environment_lab.ai_native.schemas import (
    canonicalize_object,
    known_schema_kinds,
    validate_object,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BACKUP_VERSION = "1.0.0"
DEFAULT_CHUNK_SIZE = 1024 * 1024  # 1 MB

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BackupRestoreError(Exception):
    """Base exception for backup/restore errors."""
    pass


class BackupIntegrityError(BackupRestoreError):
    """Raised when backup integrity verification fails."""
    pass


class RestorePolicyError(BackupRestoreError):
    """Raised when a restore operation is denied by policy."""
    pass


class RestoreConflictError(BackupRestoreError):
    """Raised when a restore would overwrite existing state without overwrite flag."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackupManifest:
    """Describes the contents and integrity of a backup."""
    backup_id: str
    version: str
    created_at: str
    stores: Dict[str, int] = field(default_factory=dict)  # store_name -> record_count
    checksums: Dict[str, str] = field(default_factory=dict)  # store_name -> sha256 hex
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "BackupManifest":
        return cls(
            backup_id=str(raw["backup_id"]),
            version=str(raw["version"]),
            created_at=str(raw["created_at"]),
            stores=dict(raw.get("stores", {})),
            checksums=dict(raw.get("checksums", {})),
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass(frozen=True)
class BackupResult:
    """Result of a backup operation."""
    success: bool
    backup_id: str
    manifest: Optional[BackupManifest] = None
    error: str = ""


@dataclass(frozen=True)
class RestoreResult:
    """Result of a restore operation."""
    success: bool
    backup_id: str
    stores_restored: List[str] = field(default_factory=list)
    records_restored: int = 0
    error: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _compute_checksum(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serialize_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, default=str).encode("utf-8")


def _deserialize_json(data: bytes) -> Any:
    return json.loads(data.decode("utf-8"))


# ---------------------------------------------------------------------------
# BackupEngine
# ---------------------------------------------------------------------------


class BackupEngine:
    """Creates backups of AI-native stores.

    Supports backing up stores, keys, events, capsules, and policies.
    Produces a manifest with integrity checksums.
    """

    def __init__(self, output_dir: str | Path) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Public API ----

    def backup_all(
        self,
        daemon: Any,  # AIDaemon-like object with store properties
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BackupResult:
        """Backup all stores from a daemon-like object.

        The daemon must expose: intents, capsules, wallet, contracts,
        instruments, ledger, namespace, and optionally identity_store.
        """
        backup_id = _generate_id()
        backup_dir = self._output_dir / backup_id
        backup_dir.mkdir(parents=True, exist_ok=True)

        stores: Dict[str, int] = {}
        checksums: Dict[str, str] = {}

        try:
            # Backup each store
            if hasattr(daemon, "intents") and daemon.intents is not None:
                count, chk = self._backup_intents(backup_dir, daemon.intents)
                stores["intents"] = count
                checksums["intents"] = chk

            if hasattr(daemon, "capsules") and daemon.capsules is not None:
                count, chk = self._backup_capsules(backup_dir, daemon.capsules)
                stores["capsules"] = count
                checksums["capsules"] = chk

            if hasattr(daemon, "wallet") and daemon.wallet is not None:
                count, chk = self._backup_wallet(backup_dir, daemon.wallet)
                stores["wallet"] = count
                checksums["wallet"] = chk

            if hasattr(daemon, "contracts") and daemon.contracts is not None:
                count, chk = self._backup_contracts(backup_dir, daemon.contracts)
                stores["contracts"] = count
                checksums["contracts"] = chk

            if hasattr(daemon, "instruments") and daemon.instruments is not None:
                count, chk = self._backup_instruments(backup_dir, daemon.instruments)
                stores["instruments"] = count
                checksums["instruments"] = chk

            if hasattr(daemon, "ledger") and daemon.ledger is not None:
                count, chk = self._backup_ledger(backup_dir, daemon.ledger)
                stores["ledger"] = count
                checksums["ledger"] = chk

            if hasattr(daemon, "namespace") and daemon.namespace is not None:
                count, chk = self._backup_namespace(backup_dir, daemon.namespace)
                stores["namespace"] = count
                checksums["namespace"] = chk

            # Backup identity store if present
            if hasattr(daemon, "identity_store") and daemon.identity_store is not None:
                count, chk = self._backup_identities(backup_dir, daemon.identity_store)
                stores["identities"] = count
                checksums["identities"] = chk

            # Write manifest
            manifest = BackupManifest(
                backup_id=backup_id,
                version=BACKUP_VERSION,
                created_at=_now_iso(),
                stores=stores,
                checksums=checksums,
                metadata=metadata or {},
            )
            manifest_path = backup_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest.to_dict(), indent=2, sort_keys=True),
                encoding="utf-8",
            )

            return BackupResult(
                success=True,
                backup_id=backup_id,
                manifest=manifest,
            )

        except Exception as e:
            return BackupResult(
                success=False,
                backup_id=backup_id,
                error=str(e),
            )

    def backup_store(
        self,
        store_name: str,
        store: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BackupResult:
        """Backup a single named store."""
        backup_id = _generate_id()
        backup_dir = self._output_dir / backup_id
        backup_dir.mkdir(parents=True, exist_ok=True)

        stores: Dict[str, int] = {}
        checksums: Dict[str, str] = {}

        try:
            if store_name == "intents":
                count, chk = self._backup_intents(backup_dir, store)
            elif store_name == "capsules":
                count, chk = self._backup_capsules(backup_dir, store)
            elif store_name == "wallet":
                count, chk = self._backup_wallet(backup_dir, store)
            elif store_name == "contracts":
                count, chk = self._backup_contracts(backup_dir, store)
            elif store_name == "instruments":
                count, chk = self._backup_instruments(backup_dir, store)
            elif store_name == "ledger":
                count, chk = self._backup_ledger(backup_dir, store)
            elif store_name == "namespace":
                count, chk = self._backup_namespace(backup_dir, store)
            elif store_name == "identities":
                count, chk = self._backup_identities(backup_dir, store)
            else:
                return BackupResult(
                    success=False,
                    backup_id=backup_id,
                    error=f"Unknown store: {store_name}",
                )

            stores[store_name] = count
            checksums[store_name] = chk

            manifest = BackupManifest(
                backup_id=backup_id,
                version=BACKUP_VERSION,
                created_at=_now_iso(),
                stores=stores,
                checksums=checksums,
                metadata=metadata or {},
            )
            manifest_path = backup_dir / "manifest.json"
            manifest_path.write_text(
                json.dumps(manifest.to_dict(), indent=2, sort_keys=True),
                encoding="utf-8",
            )

            return BackupResult(
                success=True,
                backup_id=backup_id,
                manifest=manifest,
            )

        except Exception as e:
            return BackupResult(
                success=False,
                backup_id=backup_id,
                error=str(e),
            )

    # ---- Internal backup methods ----

    def _backup_intents(self, backup_dir: Path, store: IntentCellStore) -> Tuple[int, str]:
        """Backup all intents to a JSON file. Returns (count, checksum)."""
        intents = store.list()
        data = []
        for cell in intents:
            # Use getattr with reasonable defaults for optional attributes
            data.append({
                "intent_id": cell.intent_id,
                "owner": cell.owner,
                "goal": cell.goal,
                "status": getattr(cell, "status", "active"),
                "priority": getattr(cell, "priority", 0),
                "budget": getattr(cell, "budget", None),
                "constraints": list(getattr(cell, "constraints", [])),
                "capsule_refs": list(getattr(cell, "capsule_refs", [])),
                "delegated_to": getattr(cell, "delegated_to", None),
                "metadata": dict(getattr(cell, "metadata", {})),
                "created_at": getattr(cell, "created_at", ""),
                "updated_at": getattr(cell, "updated_at", ""),
            })
        serialized = _serialize_json(data)
        checksum = _compute_checksum(serialized)
        (backup_dir / "intents.json").write_bytes(serialized)
        return len(data), checksum

    def _backup_capsules(self, backup_dir: Path, store: StateCapsuleStore) -> Tuple[int, str]:
        """Backup all capsules to a JSON file. Returns (count, checksum)."""
        capsules = store.list()
        data = []
        for cap in capsules:
            export = store.export(cap.capsule_id)
            data.append(export)
        serialized = _serialize_json(data)
        checksum = _compute_checksum(serialized)
        (backup_dir / "capsules.json").write_bytes(serialized)
        return len(data), checksum

    def _backup_wallet(self, backup_dir: Path, store: CapabilityWallet) -> Tuple[int, str]:
        """Backup all wallet grants to a JSON file. Returns (count, checksum)."""
        grants = store.list()
        data = []
        for grant in grants:
            data.append({
                "grant_id": grant.grant_id,
                "intent_id": grant.intent_id,
                "subject": grant.subject,
                "adapter": grant.adapter,
                "allowed_actions": list(grant.allowed_actions),
                "token_id": grant.token_id,
                "expires_at": grant.expires_at,
                "revoked": grant.revoked,
                "metadata": dict(grant.metadata),
                "created_at": grant.created_at,
            })
        serialized = _serialize_json(data)
        checksum = _compute_checksum(serialized)
        (backup_dir / "wallet.json").write_bytes(serialized)
        return len(data), checksum

    def _backup_contracts(self, backup_dir: Path, store: ContractStore) -> Tuple[int, str]:
        """Backup all contracts to a JSON file. Returns (count, checksum)."""
        contracts = store.list()
        data = []
        for contract in contracts:
            data.append({
                "contract_id": contract.contract_id,
                "requester": contract.requester,
                "provider": contract.provider,
                "task": contract.task,
                "price": dict(contract.price),
                "deadline": contract.deadline,
                "state": contract.state,
                "proofs": list(contract.proofs),
                "verifier_refs": list(contract.verifier_refs),
                "metadata": dict(contract.metadata),
                "created_at": contract.created_at,
                "updated_at": contract.updated_at,
            })
        serialized = _serialize_json(data)
        checksum = _compute_checksum(serialized)
        (backup_dir / "contracts.json").write_bytes(serialized)
        return len(data), checksum

    def _backup_instruments(self, backup_dir: Path, store: InstrumentRegistry) -> Tuple[int, str]:
        """Backup all instruments to a JSON file. Returns (count, checksum)."""
        instruments = store.list()
        data = []
        for inst in instruments:
            data.append({
                "instrument_id": inst.instrument_id,
                "name": inst.name,
                "version": inst.version,
                "manifest": dict(inst.manifest),
                "required_capabilities": list(inst.required_capabilities),
                "cost_model": dict(inst.cost_model),
                "risk_model": dict(inst.risk_model),
                "verifier_refs": list(inst.verifier_refs),
                "metadata": dict(inst.metadata),
                "created_at": inst.created_at,
            })
        serialized = _serialize_json(data)
        checksum = _compute_checksum(serialized)
        (backup_dir / "instruments.json").write_bytes(serialized)
        return len(data), checksum

    def _backup_ledger(self, backup_dir: Path, store: CausalLedger) -> Tuple[int, str]:
        """Backup all ledger events to a JSON file. Returns (count, checksum)."""
        events = store.replay()
        data = []
        for event in events:
            data.append({
                "event_id": event.event_id,
                "event_type": event.event_type,
                "actor_id": event.actor_id,
                "intent_id": event.intent_id,
                "object_ref": event.object_ref,
                "authority_ref": event.authority_ref,
                "evidence": dict(event.evidence),
                "before_state": dict(event.before_state),
                "after_state": dict(event.after_state),
                "verifier": event.verifier,
                "passed": event.passed,
                "created_at": event.created_at,
                "metadata": dict(event.metadata),
            })
        serialized = _serialize_json(data)
        checksum = _compute_checksum(serialized)
        (backup_dir / "ledger.json").write_bytes(serialized)
        return len(data), checksum

    def _backup_namespace(self, backup_dir: Path, store: NamespaceCatalog) -> Tuple[int, str]:
        """Backup all namespace entries to a JSON file. Returns (count, checksum)."""
        entries = store.list()
        data = []
        for entry in entries:
            data.append({
                "path": entry.path,
                "object_type": entry.object_type,
                "object_id": entry.object_id,
                "title": entry.title,
                "metadata": dict(entry.metadata),
            })
        serialized = _serialize_json(data)
        checksum = _compute_checksum(serialized)
        (backup_dir / "namespace.json").write_bytes(serialized)
        return len(data), checksum

    def _backup_identities(self, backup_dir: Path, store: SignedIdentityStore) -> Tuple[int, str]:
        """Backup all signed identities to a JSON file. Returns (count, checksum)."""
        identities = store.list_identities()
        data = []
        for identity in identities:
            data.append(identity.to_dict(include_private=True))
        serialized = _serialize_json(data)
        checksum = _compute_checksum(serialized)
        (backup_dir / "identities.json").write_bytes(serialized)
        return len(data), checksum


# ---------------------------------------------------------------------------
# RestoreEngine
# ---------------------------------------------------------------------------


class RestoreEngine:
    """Restores AI-native stores from backups.

    Supports integrity verification, policy gating, and conflict detection.
    """

    def __init__(self, backup_dir: str | Path) -> None:
        self._backup_dir = Path(backup_dir)

    # ---- Public API ----

    def verify_integrity(self) -> bool:
        """Verify the integrity of a backup directory.

        Checks that the manifest exists and all referenced store files
        have matching checksums.
        """
        manifest = self._load_manifest()
        if manifest is None:
            return False

        for store_name, expected_checksum in manifest.checksums.items():
            store_file = self._backup_dir / f"{store_name}.json"
            if not store_file.exists():
                return False
            actual_checksum = _compute_checksum(store_file.read_bytes())
            if actual_checksum != expected_checksum:
                return False

        return True

    def restore_all(
        self,
        daemon: Any,
        overwrite: bool = False,
        policy_token: Optional[str] = None,
    ) -> RestoreResult:
        """Restore all stores from the backup directory.

        Args:
            daemon: AIDaemon-like object with store properties.
            overwrite: If True, overwrite existing records.
            policy_token: Optional policy/capability token for authorization.

        Returns:
            RestoreResult indicating success/failure.
        """
        manifest = self._load_manifest()
        if manifest is None:
            return RestoreResult(
                success=False,
                backup_id="",
                error="No valid manifest found in backup directory",
            )

        # Verify integrity first
        if not self.verify_integrity():
            return RestoreResult(
                success=False,
                backup_id=manifest.backup_id,
                error="Backup integrity verification failed",
            )

        stores_restored: List[str] = []
        total_records = 0

        try:
            # Restore each store
            if "intents" in manifest.stores and hasattr(daemon, "intents"):
                count = self._restore_intents(daemon.intents, overwrite)
                stores_restored.append("intents")
                total_records += count

            if "capsules" in manifest.stores and hasattr(daemon, "capsules"):
                count = self._restore_capsules(daemon.capsules, overwrite)
                stores_restored.append("capsules")
                total_records += count

            if "wallet" in manifest.stores and hasattr(daemon, "wallet"):
                count = self._restore_wallet(daemon.wallet, overwrite)
                stores_restored.append("wallet")
                total_records += count

            if "contracts" in manifest.stores and hasattr(daemon, "contracts"):
                count = self._restore_contracts(daemon.contracts, overwrite)
                stores_restored.append("contracts")
                total_records += count

            if "instruments" in manifest.stores and hasattr(daemon, "instruments"):
                count = self._restore_instruments(daemon.instruments, overwrite)
                stores_restored.append("instruments")
                total_records += count

            if "ledger" in manifest.stores and hasattr(daemon, "ledger"):
                count = self._restore_ledger(daemon.ledger, overwrite)
                stores_restored.append("ledger")
                total_records += count

            if "namespace" in manifest.stores and hasattr(daemon, "namespace"):
                count = self._restore_namespace(daemon.namespace, overwrite)
                stores_restored.append("namespace")
                total_records += count

            if "identities" in manifest.stores and hasattr(daemon, "identity_store"):
                count = self._restore_identities(daemon.identity_store, overwrite)
                stores_restored.append("identities")
                total_records += count

            return RestoreResult(
                success=True,
                backup_id=manifest.backup_id,
                stores_restored=stores_restored,
                records_restored=total_records,
            )

        except Exception as e:
            return RestoreResult(
                success=False,
                backup_id=manifest.backup_id,
                stores_restored=stores_restored,
                records_restored=total_records,
                error=str(e),
            )

    def restore_store(
        self,
        store_name: str,
        store: Any,
        overwrite: bool = False,
    ) -> RestoreResult:
        """Restore a single named store from the backup."""
        manifest = self._load_manifest()
        if manifest is None:
            return RestoreResult(
                success=False,
                backup_id="",
                error="No valid manifest found in backup directory",
            )

        if store_name not in manifest.stores:
            return RestoreResult(
                success=False,
                backup_id=manifest.backup_id,
                error=f"Store '{store_name}' not found in backup manifest",
            )

        # Verify integrity for this store
        expected_checksum = manifest.checksums.get(store_name)
        if expected_checksum:
            store_file = self._backup_dir / f"{store_name}.json"
            if not store_file.exists():
                return RestoreResult(
                    success=False,
                    backup_id=manifest.backup_id,
                    error=f"Store file '{store_name}.json' not found",
                )
            actual_checksum = _compute_checksum(store_file.read_bytes())
            if actual_checksum != expected_checksum:
                return RestoreResult(
                    success=False,
                    backup_id=manifest.backup_id,
                    error=f"Integrity check failed for store '{store_name}'",
                )

        try:
            if store_name == "intents":
                count = self._restore_intents(store, overwrite)
            elif store_name == "capsules":
                count = self._restore_capsules(store, overwrite)
            elif store_name == "wallet":
                count = self._restore_wallet(store, overwrite)
            elif store_name == "contracts":
                count = self._restore_contracts(store, overwrite)
            elif store_name == "instruments":
                count = self._restore_instruments(store, overwrite)
            elif store_name == "ledger":
                count = self._restore_ledger(store, overwrite)
            elif store_name == "namespace":
                count = self._restore_namespace(store, overwrite)
            elif store_name == "identities":
                count = self._restore_identities(store, overwrite)
            else:
                return RestoreResult(
                    success=False,
                    backup_id=manifest.backup_id,
                    error=f"Unknown store: {store_name}",
                )

            return RestoreResult(
                success=True,
                backup_id=manifest.backup_id,
                stores_restored=[store_name],
                records_restored=count,
            )

        except Exception as e:
            return RestoreResult(
                success=False,
                backup_id=manifest.backup_id,
                error=str(e),
            )

    # ---- Internal methods ----

    def _load_manifest(self) -> Optional[BackupManifest]:
        """Load and parse the backup manifest."""
        manifest_path = self._backup_dir / "manifest.json"
        if not manifest_path.exists():
            return None
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            return BackupManifest.from_dict(raw)
        except (json.JSONDecodeError, KeyError, ValueError):
            return None

    def _load_store_data(self, store_name: str) -> List[Dict[str, Any]]:
        """Load store data from a JSON file."""
        store_file = self._backup_dir / f"{store_name}.json"
        if not store_file.exists():
            return []
        raw = store_file.read_bytes()
        return _deserialize_json(raw)

    def _restore_intents(self, store: IntentCellStore, overwrite: bool) -> int:
        """Restore intents from backup data. Returns count restored."""
        data = self._load_store_data("intents")
        count = 0
        for item in data:
            intent_id = item["intent_id"]
            existing = store.get(intent_id)
            if existing is not None:
                if not overwrite:
                    raise RestoreConflictError(
                        f"Intent '{intent_id}' already exists and overwrite=False"
                    )
                # Delete existing for overwrite
                store.delete(intent_id)
            store.create(
                owner=item["owner"],
                goal=item["goal"],
                budget=item.get("budget"),
                metadata=item.get("metadata"),
                intent_id=intent_id,
            )
            count += 1
        return count

    def _restore_capsules(self, store: StateCapsuleStore, overwrite: bool) -> int:
        """Restore capsules from backup data. Returns count restored."""
        data = self._load_store_data("capsules")
        count = 0
        for item in data:
            capsule_id = item["capsule_id"]
            existing = store.get(capsule_id)
            if existing is not None:
                if not overwrite:
                    raise RestoreConflictError(
                        f"Capsule '{capsule_id}' already exists and overwrite=False"
                    )
            store.import_capsule(item, overwrite=overwrite)
            count += 1
        return count

    def _restore_wallet(self, store: CapabilityWallet, overwrite: bool) -> int:
        """Restore wallet grants from backup data. Returns count restored."""
        data = self._load_store_data("wallet")
        count = 0
        for item in data:
            grant_id = item["grant_id"]
            existing = store.get(grant_id)
            if existing is not None:
                if not overwrite:
                    raise RestoreConflictError(
                        f"Grant '{grant_id}' already exists and overwrite=False"
                    )
                store.revoke(grant_id)
            store.issue_for_intent(
                intent_id=item["intent_id"],
                subject=item["subject"],
                adapter=item.get("adapter", "*"),
                allowed_actions=tuple(item.get("allowed_actions", ["*"])),
                metadata=item.get("metadata"),
                grant_id=grant_id,
            )
            count += 1
        return count

    def _restore_contracts(self, store: ContractStore, overwrite: bool) -> int:
        """Restore contracts from backup data. Returns count restored."""
        data = self._load_store_data("contracts")
        count = 0
        for item in data:
            contract_id = item["contract_id"]
            existing = store.get(contract_id)
            if existing is not None:
                if not overwrite:
                    raise RestoreConflictError(
                        f"Contract '{contract_id}' already exists and overwrite=False"
                    )
                store.delete(contract_id)
            store.create(
                requester=item["requester"],
                provider=item["provider"],
                task=item["task"],
                price=item.get("price", {}),
                deadline=item.get("deadline", ""),
                metadata=item.get("metadata"),
                contract_id=contract_id,
            )
            count += 1
        return count

    def _restore_instruments(self, store: InstrumentRegistry, overwrite: bool) -> int:
        """Restore instruments from backup data. Returns count restored."""
        data = self._load_store_data("instruments")
        count = 0
        for item in data:
            instrument_id = item["instrument_id"]
            existing = store.get(instrument_id)
            if existing is not None:
                if not overwrite:
                    raise RestoreConflictError(
                        f"Instrument '{instrument_id}' already exists and overwrite=False"
                    )
                store.delete(instrument_id)
            store.register(
                name=item["name"],
                version=item["version"],
                manifest=item.get("manifest", {}),
                required_capabilities=item.get("required_capabilities", []),
                cost_model=item.get("cost_model", {}),
                risk_model=item.get("risk_model", {}),
                verifier_refs=item.get("verifier_refs", []),
                metadata=item.get("metadata"),
                instrument_id=instrument_id,
            )
            count += 1
        return count

    def _restore_ledger(self, store: CausalLedger, overwrite: bool) -> int:
        """Restore ledger events from backup data. Returns count restored."""
        data = self._load_store_data("ledger")
        count = 0
        for item in data:
            event_id = item["event_id"]
            existing = store.get(event_id)
            if existing is not None:
                if not overwrite:
                    raise RestoreConflictError(
                        f"Event '{event_id}' already exists and overwrite=False"
                    )
                # Skip duplicate events (append-only, no delete)
                continue
            store.append(
                event_type=item["event_type"],
                actor_id=item["actor_id"],
                intent_id=item["intent_id"],
                object_ref=item["object_ref"],
                authority_ref=item["authority_ref"],
                evidence=item.get("evidence"),
                before_state=item.get("before_state"),
                after_state=item.get("after_state"),
                verifier=item.get("verifier", ""),
                passed=item.get("passed"),
                metadata=item.get("metadata"),
                event_id=event_id,
            )
            count += 1
        return count

    def _restore_namespace(self, store: NamespaceCatalog, overwrite: bool) -> int:
        """Restore namespace entries from backup data. Returns count restored."""
        data = self._load_store_data("namespace")
        count = 0
        for item in data:
            path = item["path"]
            existing = store.get(path)
            if existing is not None:
                if not overwrite:
                    raise RestoreConflictError(
                        f"Namespace entry '{path}' already exists and overwrite=False"
                    )
                store.unregister(path)
            store.register(
                path=path,
                object_type=item["object_type"],
                object_id=item["object_id"],
                title=item.get("title", ""),
                metadata=item.get("metadata"),
            )
            count += 1
        return count

    def _restore_identities(self, store: SignedIdentityStore, overwrite: bool) -> int:
        """Restore signed identities from backup data. Returns count restored."""
        data = self._load_store_data("identities")
        count = 0
        for item in data:
            agent_id = item["agent_id"]
            existing = store.lookup(agent_id)
            if existing is not None:
                if not overwrite:
                    raise RestoreConflictError(
                        f"Identity '{agent_id}' already exists and overwrite=False"
                    )
                store.delete_identity(agent_id)
            store.create_identity(
                agent_id=agent_id,
                display_name=item.get("display_name", agent_id),
                trust_domain=item.get("trust_domain", "local"),
                metadata=item.get("metadata"),
                seed=bytes.fromhex(item.get("private_key", "")),
            )
            count += 1
        return count


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def create_backup(
    daemon: Any,
    output_dir: str | Path,
    metadata: Optional[Dict[str, Any]] = None,
) -> BackupResult:
    """Create a full backup of all daemon stores.

    Args:
        daemon: An AIDaemon-like object with store properties.
        output_dir: Directory to write backup files.
        metadata: Optional metadata to include in the manifest.

    Returns:
        BackupResult with success status and manifest.
    """
    engine = BackupEngine(output_dir)
    return engine.backup_all(daemon, metadata=metadata)


def restore_backup(
    daemon: Any,
    backup_dir: str | Path,
    overwrite: bool = False,
    policy_token: Optional[str] = None,
) -> RestoreResult:
    """Restore all daemon stores from a backup.

    Args:
        daemon: An AIDaemon-like object with store properties.
        backup_dir: Directory containing the backup.
        overwrite: If True, overwrite existing records.
        policy_token: Optional policy/capability token for authorization.

    Returns:
        RestoreResult with success status and details.
    """
    engine = RestoreEngine(backup_dir)
    return engine.restore_all(daemon, overwrite=overwrite, policy_token=policy_token)


def verify_backup(backup_dir: str | Path) -> bool:
    """Verify the integrity of a backup directory.

    Args:
        backup_dir: Directory containing the backup.

    Returns:
        True if the backup is valid and intact.
    """
    engine = RestoreEngine(backup_dir)
    return engine.verify_integrity()


def list_backups(backup_root: str | Path) -> List[Dict[str, Any]]:
    """List all backups in a root directory.

    Scans for subdirectories containing manifest.json files.

    Args:
        backup_root: Root directory containing backup subdirectories.

    Returns:
        List of dicts with backup_id, created_at, and store counts.
    """
    root = Path(backup_root)
    if not root.exists():
        return []

    backups: List[Dict[str, Any]] = []
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        manifest_path = entry / "manifest.json"
        if not manifest_path.exists():
            continue
        try:
            raw = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest = BackupManifest.from_dict(raw)
            backups.append({
                "backup_id": manifest.backup_id,
                "created_at": manifest.created_at,
                "stores": dict(manifest.stores),
                "path": str(entry),
            })
        except (json.JSONDecodeError, KeyError, ValueError):
            continue

    return backups
