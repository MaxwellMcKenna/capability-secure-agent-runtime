"""
Tests for encrypted capsule sync: encryption, decryption, peer-scoped views.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid

import pytest

from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.encrypted_capsule_sync import (
    EncryptedCapsuleSyncService,
    EncryptedCapsuleExport,
    PeerView,
    EncryptionKeyError,
    DecryptionError,
    encrypt_and_export,
    decrypt_and_import,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def capsule_store(db_path: str) -> StateCapsuleStore:
    """Create a StateCapsuleStore with a temporary database."""
    store = StateCapsuleStore(db_path)
    yield store
    store.close()


@pytest.fixture
def sync_journal(db_path: str) -> CapsuleSyncJournal:
    """Create a CapsuleSyncJournal with a temporary database."""
    journal = CapsuleSyncJournal(db_path)
    yield journal
    journal.close()


@pytest.fixture
def service(capsule_store: StateCapsuleStore, sync_journal: CapsuleSyncJournal) -> EncryptedCapsuleSyncService:
    """Create an EncryptedCapsuleSyncService."""
    svc = EncryptedCapsuleSyncService(capsule_store, sync_journal)
    # Register two peers with shared secrets
    svc.register_peer_secret("peer-alpha", b"alpha-secret-key-32bytes!")
    svc.register_peer_secret("peer-beta", b"beta-secret-key-32bytes!!")
    return svc


@pytest.fixture
def sample_capsule(capsule_store: StateCapsuleStore) -> str:
    """Create a sample capsule and return its ID."""
    capsule = capsule_store.create(
        owner="agent-1",
        title="Test Capsule",
        metadata={"source": "test"},
    )
    capsule = capsule_store.attach_artifact(
        capsule.capsule_id,
        "report",
        {"content": "hello world", "score": 42},
        media_type="application/json",
    )
    capsule = capsule_store.attach_entity(
        capsule.capsule_id,
        "entity-1",
        {"type": "user", "name": "Alice"},
    )
    capsule = capsule_store.attach_belief(
        capsule.capsule_id,
        "belief-1",
        {"statement": "the sky is blue", "confidence": 0.95},
    )
    capsule = capsule_store.add_provenance(
        capsule.capsule_id,
        "created_by",
        "test-suite",
    )
    return capsule.capsule_id


# ---------------------------------------------------------------------------
# Tests: encryption and decryption
# ---------------------------------------------------------------------------


class TestEncryptDecrypt:
    """Test the core encryption/decryption functionality."""

    def test_export_encrypted_returns_encrypted_export(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that export_encrypted returns an EncryptedCapsuleExport with encrypted data."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        assert isinstance(export, EncryptedCapsuleExport)
        assert export.capsule_id == sample_capsule
        assert export.encrypted_data != ""
        assert export.salt != ""
        assert export.peer_scope == {"peer_id": "peer-alpha"}
        assert export.created_at != ""

    def test_export_encrypted_data_is_not_plaintext(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that encrypted data does not contain plaintext capsule fields."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        # The encrypted data should not contain the title or owner in plaintext
        assert "Test Capsule" not in export.encrypted_data
        assert "agent-1" not in export.encrypted_data

    def test_import_encrypted_restores_capsule(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that import_encrypted restores the capsule correctly."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        imported = service.import_encrypted(export, "peer-alpha")
        assert imported.capsule_id == sample_capsule
        assert imported.owner == "agent-1"
        assert imported.title == "Test Capsule"
        assert imported.artifacts["report"]["value"]["content"] == "hello world"
        assert imported.entities["entity-1"]["name"] == "Alice"
        assert imported.beliefs["belief-1"]["confidence"] == 0.95
        assert imported.provenance["created_by"] == "test-suite"

    def test_import_encrypted_with_overwrite(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that import_encrypted with overwrite=True replaces existing capsule."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        # Import once
        service.import_encrypted(export, "peer-alpha")
        # Modify the original capsule
        capsule = service._capsule_store.require(sample_capsule)
        service._capsule_store.attach_artifact(sample_capsule, "new_artifact", {"data": "new"})
        # Re-export and import with overwrite
        export2 = service.export_encrypted(sample_capsule, "peer-alpha")
        imported2 = service.import_encrypted(export2, "peer-alpha", overwrite=True)
        assert imported2.capsule_id == sample_capsule
        # The new artifact should be present
        assert "new_artifact" in imported2.artifacts

    def test_import_encrypted_without_overwrite_raises(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that import_encrypted without overwrite raises ValueError if capsule exists."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        service.import_encrypted(export, "peer-alpha")
        with pytest.raises(ValueError, match="already exists"):
            service.import_encrypted(export, "peer-alpha", overwrite=False)

    def test_decrypt_export_returns_dict(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that decrypt_export returns the decrypted capsule export dict."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        decrypted = service.decrypt_export(export, "peer-alpha")
        assert isinstance(decrypted, dict)
        assert decrypted["capsule_id"] == sample_capsule
        assert decrypted["title"] == "Test Capsule"
        assert decrypted["owner"] == "agent-1"

    def test_decrypt_export_with_wrong_peer_fails(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that decrypt_export with wrong peer raises DecryptionError."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        with pytest.raises(DecryptionError, match="Decryption failed"):
            service.decrypt_export(export, "peer-beta")

    def test_import_encrypted_with_wrong_peer_fails(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that import_encrypted with wrong peer raises DecryptionError."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        with pytest.raises(DecryptionError, match="Decryption failed"):
            service.import_encrypted(export, "peer-beta")

    def test_export_encrypted_with_unregistered_peer_fails(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that export_encrypted with unregistered peer raises EncryptionKeyError."""
        with pytest.raises(EncryptionKeyError, match="No secret registered"):
            service.export_encrypted(sample_capsule, "unknown-peer")

    def test_import_encrypted_with_unregistered_peer_fails(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that import_encrypted with unregistered peer raises EncryptionKeyError."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        with pytest.raises(EncryptionKeyError, match="No secret registered"):
            service.import_encrypted(export, "unknown-peer")

    def test_register_peer_secret_empty_raises(self, service: EncryptedCapsuleSyncService):
        """Test that registering an empty secret raises EncryptionKeyError."""
        with pytest.raises(EncryptionKeyError, match="Secret must be non-empty"):
            service.register_peer_secret("peer-gamma", b"")

    def test_export_encrypted_with_peer_scope(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that export_encrypted stores the provided peer_scope."""
        scope = {"peer_id": "peer-alpha", "capabilities": ["read", "write"]}
        export = service.export_encrypted(sample_capsule, "peer-alpha", peer_scope=scope)
        assert export.peer_scope == scope

    def test_export_encrypted_with_metadata(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that export_encrypted stores the provided metadata."""
        meta = {"reason": "test", "version": 1}
        export = service.export_encrypted(sample_capsule, "peer-alpha", metadata=meta)
        assert export.metadata == meta


# ---------------------------------------------------------------------------
# Tests: peer-scoped views
# ---------------------------------------------------------------------------


class TestPeerView:
    """Test peer-scoped view creation."""

    def test_create_peer_view_returns_peerview(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that create_peer_view returns a PeerView with correct fields."""
        view = service.create_peer_view(sample_capsule, "peer-alpha")
        assert isinstance(view, PeerView)
        assert view.capsule_id == sample_capsule
        assert view.owner == "agent-1"
        assert view.title == "Test Capsule"
        assert view.peer_id == "peer-alpha"
        assert view.view_created_at != ""

    def test_create_peer_view_includes_artifacts(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that peer view includes artifacts."""
        view = service.create_peer_view(sample_capsule, "peer-alpha")
        assert "report" in view.artifacts
        assert view.artifacts["report"]["value"]["content"] == "hello world"

    def test_create_peer_view_includes_entities(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that peer view includes entities."""
        view = service.create_peer_view(sample_capsule, "peer-alpha")
        assert "entity-1" in view.entities
        assert view.entities["entity-1"]["name"] == "Alice"

    def test_create_peer_view_includes_beliefs(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that peer view includes beliefs."""
        view = service.create_peer_view(sample_capsule, "peer-alpha")
        assert "belief-1" in view.beliefs
        assert view.beliefs["belief-1"]["confidence"] == 0.95

    def test_create_peer_view_includes_provenance(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that peer view includes provenance."""
        view = service.create_peer_view(sample_capsule, "peer-alpha")
        assert view.provenance["created_by"] == "test-suite"

    def test_create_peer_view_with_scope(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that create_peer_view accepts a peer_scope parameter."""
        scope = {"peer_id": "peer-alpha", "capabilities": ["read"]}
        view = service.create_peer_view(sample_capsule, "peer-alpha", peer_scope=scope)
        assert view.peer_id == "peer-alpha"

    def test_create_peer_view_nonexistent_capsule_raises(self, service: EncryptedCapsuleSyncService):
        """Test that create_peer_view on nonexistent capsule raises KeyError."""
        with pytest.raises(KeyError, match="not found"):
            service.create_peer_view("nonexistent-capsule", "peer-alpha")


# ---------------------------------------------------------------------------
# Tests: convenience functions
# ---------------------------------------------------------------------------


class TestConvenienceFunctions:
    """Test the encrypt_and_export and decrypt_and_import convenience functions."""

    def test_encrypt_and_export(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that encrypt_and_export returns an EncryptedCapsuleExport."""
        export = encrypt_and_export(service, sample_capsule, "peer-alpha")
        assert isinstance(export, EncryptedCapsuleExport)
        assert export.capsule_id == sample_capsule

    def test_decrypt_and_import(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that decrypt_and_import restores the capsule."""
        export = encrypt_and_export(service, sample_capsule, "peer-alpha")
        imported = decrypt_and_import(service, export, "peer-alpha")
        assert imported.capsule_id == sample_capsule
        assert imported.title == "Test Capsule"


# ---------------------------------------------------------------------------
# Tests: serialization of EncryptedCapsuleExport
# ---------------------------------------------------------------------------


class TestSerialization:
    """Test that EncryptedCapsuleExport can be serialized and deserialized."""

    def test_export_to_dict_and_back(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that EncryptedCapsuleExport can be converted to dict and back."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        data = {
            "export_id": export.export_id,
            "capsule_id": export.capsule_id,
            "encrypted_data": export.encrypted_data,
            "salt": export.salt,
            "peer_scope": export.peer_scope,
            "created_at": export.created_at,
            "metadata": export.metadata,
        }
        # Round-trip through JSON
        json_str = json.dumps(data, sort_keys=True)
        restored_data = json.loads(json_str)
        restored = EncryptedCapsuleExport(**restored_data)
        assert restored.export_id == export.export_id
        assert restored.capsule_id == export.capsule_id
        assert restored.encrypted_data == export.encrypted_data
        assert restored.salt == export.salt
        assert restored.peer_scope == export.peer_scope
        assert restored.created_at == export.created_at
        assert restored.metadata == export.metadata

    def test_export_after_serialization_can_be_imported(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that an export serialized to JSON and back can still be imported."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        data = {
            "export_id": export.export_id,
            "capsule_id": export.capsule_id,
            "encrypted_data": export.encrypted_data,
            "salt": export.salt,
            "peer_scope": export.peer_scope,
            "created_at": export.created_at,
            "metadata": export.metadata,
        }
        json_str = json.dumps(data, sort_keys=True)
        restored_data = json.loads(json_str)
        restored = EncryptedCapsuleExport(**restored_data)
        imported = service.import_encrypted(restored, "peer-alpha")
        assert imported.capsule_id == sample_capsule
        assert imported.title == "Test Capsule"


# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases for encrypted capsule sync."""

    def test_export_empty_capsule(self, service: EncryptedCapsuleSyncService, capsule_store: StateCapsuleStore):
        """Test exporting a capsule with no artifacts/entities/beliefs."""
        capsule = capsule_store.create(owner="agent-1", title="Empty Capsule")
        export = service.export_encrypted(capsule.capsule_id, "peer-alpha")
        imported = service.import_encrypted(export, "peer-alpha")
        assert imported.capsule_id == capsule.capsule_id
        assert imported.artifacts == {}
        assert imported.entities == {}
        assert imported.beliefs == {}

    def test_export_capsule_with_large_artifact(self, service: EncryptedCapsuleSyncService, capsule_store: StateCapsuleStore):
        """Test exporting a capsule with a large artifact."""
        capsule = capsule_store.create(owner="agent-1", title="Large Capsule")
        large_data = {"data": "x" * 10000}
        capsule_store.attach_artifact(capsule.capsule_id, "large", large_data)
        export = service.export_encrypted(capsule.capsule_id, "peer-alpha")
        imported = service.import_encrypted(export, "peer-alpha")
        assert imported.artifacts["large"]["value"]["data"] == "x" * 10000

    def test_export_with_special_characters(self, service: EncryptedCapsuleSyncService, capsule_store: StateCapsuleStore):
        """Test exporting a capsule with special characters in fields."""
        capsule = capsule_store.create(
            owner="agent-1",
            title="Capsule with spéciäl chärs & symbols!",
            metadata={"note": "emoji test: 🎉"},
        )
        export = service.export_encrypted(capsule.capsule_id, "peer-alpha")
        imported = service.import_encrypted(export, "peer-alpha")
        assert imported.title == "Capsule with spéciäl chärs & symbols!"
        assert imported.metadata["note"] == "emoji test: 🎉"

    def test_import_corrupted_encrypted_data_fails(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that importing corrupted encrypted data raises DecryptionError."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        # Corrupt the encrypted data
        corrupted = export.encrypted_data[:-10] + "ff" + export.encrypted_data[-8:]
        corrupted_export = EncryptedCapsuleExport(
            export_id=export.export_id,
            capsule_id=export.capsule_id,
            encrypted_data=corrupted,
            salt=export.salt,
            peer_scope=export.peer_scope,
            created_at=export.created_at,
            metadata=export.metadata,
        )
        with pytest.raises(DecryptionError, match="Decryption failed"):
            service.import_encrypted(corrupted_export, "peer-alpha")

    def test_import_with_invalid_salt_fails(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that importing with invalid salt raises DecryptionError."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        invalid_salt_export = EncryptedCapsuleExport(
            export_id=export.export_id,
            capsule_id=export.capsule_id,
            encrypted_data=export.encrypted_data,
            salt="not-hex-string",
            peer_scope=export.peer_scope,
            created_at=export.created_at,
            metadata=export.metadata,
        )
        with pytest.raises(DecryptionError, match="Invalid salt hex"):
            service.import_encrypted(invalid_salt_export, "peer-alpha")

    def test_export_with_capsule_id_mismatch_fails(self, service: EncryptedCapsuleSyncService, sample_capsule: str):
        """Test that importing with mismatched capsule_id raises DecryptionError."""
        export = service.export_encrypted(sample_capsule, "peer-alpha")
        mismatched_export = EncryptedCapsuleExport(
            export_id=export.export_id,
            capsule_id="different-capsule-id",
            encrypted_data=export.encrypted_data,
            salt=export.salt,
            peer_scope=export.peer_scope,
            created_at=export.created_at,
            metadata=export.metadata,
        )
        with pytest.raises(DecryptionError, match="Capsule ID mismatch"):
            service.import_encrypted(mismatched_export, "peer-alpha")
