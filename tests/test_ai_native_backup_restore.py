"""
Tests for backup and restore functionality.

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from agent_environment_lab.ai_native.backup_restore import (
    BackupEngine,
    BackupManifest,
    BackupResult,
    RestoreEngine,
    RestoreResult,
    create_backup,
    restore_backup,
    verify_backup,
    list_backups,
    BackupIntegrityError,
    RestoreConflictError,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.contract import ContractStore
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.namespace import NamespaceCatalog
from agent_environment_lab.ai_native.signed_identity import SignedIdentityStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_dir() -> Path:
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def backup_dir(temp_dir: Path) -> Path:
    d = temp_dir / "backups"
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.fixture
def daemon_stores(temp_dir: Path) -> Dict[str, Any]:
    """Create a dict of stores mimicking AIDaemon properties."""
    data_dir = temp_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    stores: Dict[str, Any] = {}

    # IntentCellStore
    stores["intents"] = IntentCellStore(str(data_dir / "intents.sqlite"))

    # StateCapsuleStore
    stores["capsules"] = StateCapsuleStore(str(data_dir / "capsules.sqlite"))

    # CapabilityWallet
    stores["wallet"] = CapabilityWallet(str(data_dir / "wallet.sqlite"))

    # ContractStore
    stores["contracts"] = ContractStore(str(data_dir / "contracts.sqlite"))

    # InstrumentRegistry
    stores["instruments"] = InstrumentRegistry(str(data_dir / "instruments.sqlite"))

    # CausalLedger
    stores["ledger"] = CausalLedger(str(data_dir / "ledger.sqlite"))

    # NamespaceCatalog
    stores["namespace"] = NamespaceCatalog(str(data_dir / "namespace.sqlite"))

    # SignedIdentityStore
    stores["identities"] = SignedIdentityStore(str(data_dir / "identities.jsonl"))

    return stores


@pytest.fixture
def populated_stores(daemon_stores: Dict[str, Any]) -> Dict[str, Any]:
    """Populate stores with sample data."""
    stores = daemon_stores

    # Add intents
    stores["intents"].create(owner="alice", goal="test goal 1", budget=100.0)
    stores["intents"].create(owner="bob", goal="test goal 2", budget=200.0)

    # Add capsules
    cap1 = stores["capsules"].create(owner="alice", title="capsule 1")
    stores["capsules"].attach_artifact(cap1.capsule_id, "data", {"key": "value"})
    stores["capsules"].create(owner="bob", title="capsule 2")

    # Add wallet grants
    stores["wallet"].issue_for_intent(
        intent_id="intent-1",
        subject="alice",
        adapter="filesystem",
        allowed_actions=("read", "write"),
    )

    # Add contracts
    stores["contracts"].create(
        requester="alice",
        provider="bob",
        task="do work",
        price={"amount": 50, "currency": "credits"},
        deadline="2025-12-31T23:59:59Z",
    )

    # Add instruments
    stores["instruments"].register(
        name="test_instrument",
        version="1.0.0",
        manifest={"entry": "main.py"},
        required_capabilities=["filesystem:read"],
    )

    # Add ledger events
    stores["ledger"].append(
        event_type="test.event",
        actor_id="alice",
        intent_id="intent-1",
        object_ref="/test",
        authority_ref="self",
        evidence={"msg": "hello"},
    )

    # Add namespace entries
    stores["namespace"].register(
        path="/test/entry",
        object_type="intent",
        object_id="intent-1",
        title="Test Entry",
    )

    # Add identities
    stores["identities"].create_identity(
        agent_id="alice",
        display_name="Alice",
        trust_domain="local",
    )
    stores["identities"].create_identity(
        agent_id="bob",
        display_name="Bob",
        trust_domain="local",
    )

    return stores


# ---------------------------------------------------------------------------
# Tests: BackupEngine
# ---------------------------------------------------------------------------


class TestBackupEngine:
    def test_backup_all_success(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test successful full backup."""
        engine = BackupEngine(backup_dir)
        result = engine.backup_all(populated_stores)

        assert result.success
        assert result.manifest is not None
        assert result.manifest.backup_id
        assert result.manifest.version == "1.0.0"
        assert len(result.manifest.stores) > 0

        # Verify backup files exist
        backup_path = backup_dir / result.manifest.backup_id
        assert backup_path.exists()
        assert (backup_path / "manifest.json").exists()
        assert (backup_path / "intents.json").exists()
        assert (backup_path / "capsules.json").exists()
        assert (backup_path / "wallet.json").exists()
        assert (backup_path / "contracts.json").exists()
        assert (backup_path / "instruments.json").exists()
        assert (backup_path / "ledger.json").exists()
        assert (backup_path / "namespace.json").exists()
        assert (backup_path / "identities.json").exists()

    def test_backup_all_empty_stores(self, daemon_stores: Dict[str, Any], backup_dir: Path):
        """Test backup with empty stores."""
        engine = BackupEngine(backup_dir)
        result = engine.backup_all(daemon_stores)

        assert result.success
        assert result.manifest is not None
        for store_name, count in result.manifest.stores.items():
            assert count == 0, f"Store {store_name} should be empty"

    def test_backup_single_store(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test backing up a single store."""
        engine = BackupEngine(backup_dir)
        result = engine.backup_store("intents", populated_stores["intents"])

        assert result.success
        assert result.manifest is not None
        assert result.manifest.stores == {"intents": 2}

        backup_path = backup_dir / result.manifest.backup_id
        assert (backup_path / "intents.json").exists()
        assert not (backup_path / "capsules.json").exists()

    def test_backup_unknown_store(self, backup_dir: Path):
        """Test backup with unknown store name."""
        engine = BackupEngine(backup_dir)
        result = engine.backup_store("unknown_store", None)

        assert not result.success
        assert "Unknown store" in result.error

    def test_backup_manifest_metadata(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test that manifest includes metadata."""
        engine = BackupEngine(backup_dir)
        metadata = {"source": "test", "version": "1.0"}
        result = engine.backup_all(populated_stores, metadata=metadata)

        assert result.success
        assert result.manifest is not None
        assert result.manifest.metadata == metadata


# ---------------------------------------------------------------------------
# Tests: RestoreEngine
# ---------------------------------------------------------------------------


class TestRestoreEngine:
    def test_verify_integrity_valid(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test integrity verification on a valid backup."""
        engine = BackupEngine(backup_dir)
        result = engine.backup_all(populated_stores)
        assert result.success

        restore_engine = RestoreEngine(backup_dir / result.manifest.backup_id)
        assert restore_engine.verify_integrity()

    def test_verify_integrity_missing_manifest(self, temp_dir: Path):
        """Test integrity verification with missing manifest."""
        empty_dir = temp_dir / "empty"
        empty_dir.mkdir()
        restore_engine = RestoreEngine(empty_dir)
        assert not restore_engine.verify_integrity()

    def test_verify_integrity_corrupted(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test integrity verification with corrupted data."""
        engine = BackupEngine(backup_dir)
        result = engine.backup_all(populated_stores)
        assert result.success

        backup_path = backup_dir / result.manifest.backup_id
        # Corrupt a store file
        intents_file = backup_path / "intents.json"
        intents_file.write_text("corrupted data")

        restore_engine = RestoreEngine(backup_path)
        assert not restore_engine.verify_integrity()

    def test_restore_all_success(self, populated_stores: Dict[str, Any], daemon_stores: Dict[str, Any], backup_dir: Path):
        """Test successful full restore."""
        # Create backup
        engine = BackupEngine(backup_dir)
        backup_result = engine.backup_all(populated_stores)
        assert backup_result.success

        # Restore to fresh stores
        restore_engine = RestoreEngine(backup_dir / backup_result.manifest.backup_id)
        restore_result = restore_engine.restore_all(daemon_stores, overwrite=True)

        assert restore_result.success
        assert restore_result.backup_id == backup_result.manifest.backup_id
        assert len(restore_result.stores_restored) > 0
        assert restore_result.records_restored > 0

        # Verify data was restored
        assert len(daemon_stores["intents"].list()) == 2
        assert len(daemon_stores["capsules"].list()) == 2
        assert len(daemon_stores["wallet"].list()) == 1
        assert len(daemon_stores["contracts"].list()) == 1
        assert len(daemon_stores["instruments"].list()) == 1
        assert len(daemon_stores["ledger"].replay()) == 1
        assert len(daemon_stores["namespace"].list()) == 1
        assert len(daemon_stores["identities"].list_identities()) == 2

    def test_restore_all_without_overwrite_conflict(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test restore without overwrite raises conflict."""
        engine = BackupEngine(backup_dir)
        backup_result = engine.backup_all(populated_stores)
        assert backup_result.success

        restore_engine = RestoreEngine(backup_dir / backup_result.manifest.backup_id)
        with pytest.raises(RestoreConflictError):
            restore_engine.restore_all(populated_stores, overwrite=False)

    def test_restore_single_store(self, populated_stores: Dict[str, Any], daemon_stores: Dict[str, Any], backup_dir: Path):
        """Test restoring a single store."""
        engine = BackupEngine(backup_dir)
        backup_result = engine.backup_all(populated_stores)
        assert backup_result.success

        restore_engine = RestoreEngine(backup_dir / backup_result.manifest.backup_id)
        restore_result = restore_engine.restore_store("intents", daemon_stores["intents"], overwrite=True)

        assert restore_result.success
        assert restore_result.stores_restored == ["intents"]
        assert restore_result.records_restored == 2
        assert len(daemon_stores["intents"].list()) == 2

    def test_restore_unknown_store(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test restore with unknown store name."""
        engine = BackupEngine(backup_dir)
        backup_result = engine.backup_all(populated_stores)
        assert backup_result.success

        restore_engine = RestoreEngine(backup_dir / backup_result.manifest.backup_id)
        restore_result = restore_engine.restore_store("unknown_store", None)

        assert not restore_result.success
        assert "not found in backup manifest" in restore_result.error

    def test_restore_from_corrupted_backup(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test restore from corrupted backup fails."""
        engine = BackupEngine(backup_dir)
        backup_result = engine.backup_all(populated_stores)
        assert backup_result.success

        backup_path = backup_dir / backup_result.manifest.backup_id
        # Corrupt a store file
        (backup_path / "intents.json").write_text("corrupted")

        restore_engine = RestoreEngine(backup_path)
        restore_result = restore_engine.restore_all(populated_stores, overwrite=True)

        assert not restore_result.success
        assert "Integrity" in restore_result.error or "integrity" in restore_result.error.lower()


# ---------------------------------------------------------------------------
# Tests: Convenience functions
# ---------------------------------------------------------------------------


class TestConvenienceFunctions:
    def test_create_backup(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test create_backup convenience function."""
        result = create_backup(populated_stores, backup_dir)
        assert result.success
        assert result.manifest is not None

    def test_restore_backup(self, populated_stores: Dict[str, Any], daemon_stores: Dict[str, Any], backup_dir: Path):
        """Test restore_backup convenience function."""
        result = create_backup(populated_stores, backup_dir)
        assert result.success

        backup_path = backup_dir / result.manifest.backup_id
        restore_result = restore_backup(daemon_stores, backup_path, overwrite=True)
        assert restore_result.success

    def test_verify_backup_valid(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test verify_backup on valid backup."""
        result = create_backup(populated_stores, backup_dir)
        assert result.success

        backup_path = backup_dir / result.manifest.backup_id
        assert verify_backup(backup_path)

    def test_verify_backup_invalid(self, temp_dir: Path):
        """Test verify_backup on invalid directory."""
        assert not verify_backup(temp_dir / "nonexistent")

    def test_list_backups(self, populated_stores: Dict[str, Any], backup_dir: Path):
        """Test list_backups."""
        # Create two backups
        create_backup(populated_stores, backup_dir)
        create_backup(populated_stores, backup_dir)

        backups = list_backups(backup_dir)
        assert len(backups) == 2
        for b in backups:
            assert "backup_id" in b
            assert "created_at" in b
            assert "stores" in b
            assert "path" in b

    def test_list_backups_empty(self, temp_dir: Path):
        """Test list_backups with empty directory."""
        empty_dir = temp_dir / "empty"
        empty_dir.mkdir()
        backups = list_backups(empty_dir)
        assert backups == []

    def test_list_backups_nonexistent(self, temp_dir: Path):
        """Test list_backups with nonexistent directory."""
        backups = list_backups(temp_dir / "nonexistent")
        assert backups == []


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_backup_manifest_roundtrip(self):
        """Test BackupManifest serialization roundtrip."""
        manifest = BackupManifest(
            backup_id="test-id",
            version="1.0.0",
            created_at="2025-01-01T00:00:00.000000Z",
            stores={"intents": 5, "capsules": 3},
            checksums={"intents": "abc123", "capsules": "def456"},
            metadata={"source": "test"},
        )
        raw = manifest.to_dict()
        restored = BackupManifest.from_dict(raw)
        assert restored == manifest

    def test_backup_result_dataclass(self):
        """Test BackupResult dataclass."""
        manifest = BackupManifest(
            backup_id="test-id",
            version="1.0.0",
            created_at="2025-01-01T00:00:00.000000Z",
        )
        result = BackupResult(success=True, backup_id="test-id", manifest=manifest)
        assert result.success
        assert result.backup_id == "test-id"
        assert result.manifest is not None

    def test_restore_result_dataclass(self):
        """Test RestoreResult dataclass."""
        result = RestoreResult(
            success=True,
            backup_id="test-id",
            stores_restored=["intents", "capsules"],
            records_restored=8,
        )
        assert result.success
        assert result.backup_id == "test-id"
        assert result.stores_restored == ["intents", "capsules"]
        assert result.records_restored == 8


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_backup_with_metadata_only(self, backup_dir: Path):
        """Test backup with metadata but no stores."""
        engine = BackupEngine(backup_dir)
        empty_stores: Dict[str, Any] = {}
        result = engine.backup_all(empty_stores, metadata={"reason": "test"})

        assert result.success
        assert result.manifest is not None
        assert result.manifest.stores == {}
        assert result.manifest.metadata == {"reason": "test"}

    def test_restore_to_empty_stores(self, populated_stores: Dict[str, Any], daemon_stores: Dict[str, Any], backup_dir: Path):
        """Test restore to empty stores with overwrite."""
        engine = BackupEngine(backup_dir)
        backup_result = engine.backup_all(populated_stores)
        assert backup_result.success

        restore_engine = RestoreEngine(backup_dir / backup_result.manifest.backup_id)
        restore_result = restore_engine.restore_all(daemon_stores, overwrite=True)

        assert restore_result.success
        # Verify all stores have data
        assert len(daemon_stores["intents"].list()) == 2
        assert len(daemon_stores["capsules"].list()) == 2

    def test_restore_idempotent(self, populated_stores: Dict[str, Any], daemon_stores: Dict[str, Any], backup_dir: Path):
        """Test that restoring twice with overwrite is idempotent."""
        engine = BackupEngine(backup_dir)
        backup_result = engine.backup_all(populated_stores)
        assert backup_result.success

        restore_engine = RestoreEngine(backup_dir / backup_result.manifest.backup_id)

        # First restore
        result1 = restore_engine.restore_all(daemon_stores, overwrite=True)
        assert result1.success
        count1 = result1.records_restored

        # Second restore (idempotent)
        result2 = restore_engine.restore_all(daemon_stores, overwrite=True)
        assert result2.success
        # Records should be the same count (overwrite replaces)
        assert result2.records_restored == count1

    def test_backup_and_restore_preserves_data_integrity(self, populated_stores: Dict[str, Any], daemon_stores: Dict[str, Any], backup_dir: Path):
        """Test that backup and restore preserves data integrity."""
        # Record original data
        original_intents = len(populated_stores["intents"].list())
        original_capsules = len(populated_stores["capsules"].list())
        original_events = len(populated_stores["ledger"].replay())

        # Backup
        engine = BackupEngine(backup_dir)
        backup_result = engine.backup_all(populated_stores)
        assert backup_result.success

        # Restore to fresh stores
        restore_engine = RestoreEngine(backup_dir / backup_result.manifest.backup_id)
        restore_result = restore_engine.restore_all(daemon_stores, overwrite=True)
        assert restore_result.success

        # Verify counts match
        assert len(daemon_stores["intents"].list()) == original_intents
        assert len(daemon_stores["capsules"].list()) == original_capsules
        assert len(daemon_stores["ledger"].replay()) == original_events

        # Verify specific data
        restored_intents = daemon_stores["intents"].list()
        assert restored_intents[0].owner == "alice"
        assert restored_intents[0].goal == "test goal 1"

        restored_capsules = daemon_stores["capsules"].list()
        assert restored_capsules[0].owner == "alice"

        restored_events = daemon_stores["ledger"].replay()
        assert restored_events[0].event_type == "test.event"
        assert restored_events[0].actor_id == "alice"
