"""
Tests for key management: storage, rotation, revocation, and recovery.
"""

from __future__ import annotations

import json
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

import pytest

from agent_environment_lab.ai_native.key_management import (
    KeyManagementStore,
    KeyState,
    KeyMaterial,
    KeyRotationRecord,
    KeyRevocationRecord,
    KeyBackupEnvelope,
    KeyPolicy,
    KeyNotFoundError,
    KeyAlreadyExistsError,
    KeyRevokedError,
    KeyExpiredError,
    KeyRotationError,
    KeyRecoveryError,
    BackupVerificationError,
    PolicyDeniedError,
    create_backup_envelope,
    recover_from_backup,
    default_key_policy,
    strict_key_policy,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def store() -> KeyManagementStore:
    return KeyManagementStore()


@pytest.fixture
def active_key(store: KeyManagementStore) -> KeyState:
    return store.create_key(owner="test_agent", purpose="signing")


@pytest.fixture
def recovery_key() -> bytes:
    return secrets.token_bytes(32)


# ---------------------------------------------------------------------------
# Key creation tests
# ---------------------------------------------------------------------------


class TestCreateKey:
    def test_create_key_success(self, store: KeyManagementStore) -> None:
        key = store.create_key(owner="alice", purpose="identity")
        assert key.key_id is not None
        assert key.owner == "alice"
        assert key.purpose == "identity"
        assert key.state == "active"
        assert key.key_material.key_type == "Ed25519"
        assert len(key.key_material.public_key) == 32
        assert len(key.key_material.private_key) == 32

    def test_create_key_with_ttl(self, store: KeyManagementStore) -> None:
        key = store.create_key(owner="bob", purpose="ephemeral", ttl_seconds=3600)
        assert key.expires_at is not None
        expires = datetime.fromisoformat(key.expires_at.replace("Z", "+00:00"))
        assert expires > datetime.now(timezone.utc)

    def test_create_key_with_seed(self, store: KeyManagementStore) -> None:
        seed = secrets.token_bytes(32)
        key = store.create_key(owner="carol", purpose="deterministic", seed=seed)
        # Same seed should produce same public key
        key2 = store.create_key(owner="carol", purpose="deterministic2", seed=seed)
        assert key.key_material.public_key == key2.key_material.public_key

    def test_create_key_duplicate_id(self, store: KeyManagementStore) -> None:
        key = store.create_key(owner="alice", purpose="test", key_id="dup_key")
        with pytest.raises(KeyAlreadyExistsError):
            store.create_key(owner="bob", purpose="test", key_id="dup_key")

    def test_create_key_empty_owner(self, store: KeyManagementStore) -> None:
        with pytest.raises(ValueError, match="owner must be non-empty"):
            store.create_key(owner="", purpose="test")

    def test_create_key_empty_purpose(self, store: KeyManagementStore) -> None:
        with pytest.raises(ValueError, match="purpose must be non-empty"):
            store.create_key(owner="alice", purpose="")

    def test_create_key_policy_denied_type(self, store: KeyManagementStore) -> None:
        policy = KeyPolicy(allowed_key_types=frozenset({"RSA"}))
        with pytest.raises(PolicyDeniedError):
            store.create_key(owner="alice", purpose="test", policy=policy)

    def test_create_key_with_metadata(self, store: KeyManagementStore) -> None:
        key = store.create_key(owner="alice", purpose="test", metadata={"env": "prod", "version": "1"})
        assert key.metadata["env"] == "prod"
        assert key.metadata["version"] == "1"


# ---------------------------------------------------------------------------
# Key lookup tests
# ---------------------------------------------------------------------------


class TestGetKey:
    def test_get_key_success(self, store: KeyManagementStore, active_key: KeyState) -> None:
        retrieved = store.get_key(active_key.key_id)
        assert retrieved.key_id == active_key.key_id
        assert retrieved.owner == active_key.owner

    def test_get_key_not_found(self, store: KeyManagementStore) -> None:
        with pytest.raises(KeyNotFoundError):
            store.get_key("nonexistent_key")

    def test_list_keys(self, store: KeyManagementStore) -> None:
        store.create_key(owner="alice", purpose="signing")
        store.create_key(owner="bob", purpose="encryption")
        store.create_key(owner="alice", purpose="identity")
        keys = store.list_keys()
        assert len(keys) == 3

    def test_list_keys_filter_owner(self, store: KeyManagementStore) -> None:
        store.create_key(owner="alice", purpose="signing")
        store.create_key(owner="bob", purpose="encryption")
        alice_keys = store.list_keys(owner="alice")
        assert len(alice_keys) == 1
        assert alice_keys[0].owner == "alice"

    def test_list_keys_filter_state(self, store: KeyManagementStore) -> None:
        key = store.create_key(owner="alice", purpose="signing")
        store.revoke_key(key.key_id, reason="compromised")
        active_keys = store.list_keys(state="active")
        revoked_keys = store.list_keys(state="revoked")
        assert len(active_keys) == 0
        assert len(revoked_keys) == 1

    def test_list_active_keys(self, store: KeyManagementStore) -> None:
        k1 = store.create_key(owner="alice", purpose="signing")
        k2 = store.create_key(owner="bob", purpose="encryption")
        store.revoke_key(k2.key_id, reason="compromised")
        active = store.list_active_keys()
        assert len(active) == 1
        assert active[0].key_id == k1.key_id


# ---------------------------------------------------------------------------
# Key rotation tests
# ---------------------------------------------------------------------------


class TestRotateKey:
    def test_rotate_key_success(self, store: KeyManagementStore, active_key: KeyState) -> None:
        new_key, record = store.rotate_key(active_key.key_id, reason="scheduled")
        assert new_key.state == "active"
        assert new_key.parent_key_id == active_key.key_id
        assert new_key.key_material.public_key != active_key.key_material.public_key

        # Old key should be marked as rotated
        old_key = store.get_key(active_key.key_id)
        assert old_key.state == "rotated"
        assert old_key.rotated_at is not None

        # Rotation record should exist
        assert record.old_key_id == active_key.key_id
        assert record.new_key_id == new_key.key_id
        assert record.reason == "scheduled"

    def test_rotate_key_not_found(self, store: KeyManagementStore) -> None:
        with pytest.raises(KeyNotFoundError):
            store.rotate_key("nonexistent")

    def test_rotate_key_revoked(self, store: KeyManagementStore, active_key: KeyState) -> None:
        store.revoke_key(active_key.key_id, reason="compromised")
        with pytest.raises(KeyRevokedError):
            store.rotate_key(active_key.key_id)

    def test_rotate_key_policy_denied(self, store: KeyManagementStore, active_key: KeyState) -> None:
        policy = KeyPolicy(allow_rotation=False)
        with pytest.raises(PolicyDeniedError):
            store.rotate_key(active_key.key_id, policy=policy)

    def test_rotate_key_requires_backup(self, store: KeyManagementStore, active_key: KeyState) -> None:
        policy = KeyPolicy(allow_rotation=True, require_backup=True)
        with pytest.raises(PolicyDeniedError):
            store.rotate_key(active_key.key_id, policy=policy)

    def test_rotate_key_with_backup(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        policy = KeyPolicy(allow_rotation=True, require_backup=True)
        new_key, record = store.rotate_key(
            active_key.key_id,
            reason="scheduled",
            policy=policy,
            backup_recovery_key=recovery_key,
        )
        assert new_key.state == "active"
        # Backup envelope should exist
        envelopes = store.list_backup_envelopes(key_id=active_key.key_id)
        assert len(envelopes) == 1

    def test_rotate_key_with_seed(self, store: KeyManagementStore, active_key: KeyState) -> None:
        seed = secrets.token_bytes(32)
        new_key, record = store.rotate_key(active_key.key_id, new_seed=seed)
        # Same seed should produce same public key
        new_key2, _ = store.rotate_key(new_key.key_id, new_seed=seed)
        assert new_key2.key_material.public_key == new_key.key_material.public_key

    def test_rotation_history(self, store: KeyManagementStore, active_key: KeyState) -> None:
        new_key, record1 = store.rotate_key(active_key.key_id, reason="first")
        _, record2 = store.rotate_key(new_key.key_id, reason="second")

        history = store.rotation_history()
        assert len(history) == 2

        # Filter by old key
        hist_old = store.rotation_history(key_id=active_key.key_id)
        assert len(hist_old) == 1
        assert hist_old[0].old_key_id == active_key.key_id

        # Filter by new key
        hist_new = store.rotation_history(key_id=new_key.key_id)
        assert len(hist_new) == 2  # appears as new in record1, old in record2


# ---------------------------------------------------------------------------
# Key revocation tests
# ---------------------------------------------------------------------------


class TestRevokeKey:
    def test_revoke_key_success(self, store: KeyManagementStore, active_key: KeyState) -> None:
        record = store.revoke_key(active_key.key_id, reason="compromised")
        assert record.key_id == active_key.key_id
        assert record.reason == "compromised"
        assert record.revoked_at is not None

        # Key should be revoked
        key = store.get_key(active_key.key_id)
        assert key.state == "revoked"
        assert key.revoked_at is not None
        assert key.revocation_reason == "compromised"

    def test_revoke_key_not_found(self, store: KeyManagementStore) -> None:
        with pytest.raises(KeyNotFoundError):
            store.revoke_key("nonexistent", reason="test")

    def test_revoke_key_already_revoked(self, store: KeyManagementStore, active_key: KeyState) -> None:
        store.revoke_key(active_key.key_id, reason="first")
        with pytest.raises(KeyRevokedError):
            store.revoke_key(active_key.key_id, reason="second")

    def test_revoke_key_empty_reason(self, store: KeyManagementStore, active_key: KeyState) -> None:
        with pytest.raises(ValueError, match="revocation reason must be non-empty"):
            store.revoke_key(active_key.key_id, reason="")

    def test_revoke_key_policy_denied(self, store: KeyManagementStore, active_key: KeyState) -> None:
        policy = KeyPolicy(allow_revocation=False)
        with pytest.raises(PolicyDeniedError):
            store.revoke_key(active_key.key_id, reason="test", policy=policy)

    def test_revoke_key_with_proof_and_authority(self, store: KeyManagementStore, active_key: KeyState) -> None:
        record = store.revoke_key(
            active_key.key_id,
            reason="key_compromised",
            proof_ref="proof://audit/123",
            authority_ref="ai://principal/admin",
        )
        assert record.proof_ref == "proof://audit/123"
        assert record.authority_ref == "ai://principal/admin"

    def test_revocation_history(self, store: KeyManagementStore, active_key: KeyState) -> None:
        store.revoke_key(active_key.key_id, reason="compromised")
        history = store.revocation_history()
        assert len(history) == 1
        assert history[0].key_id == active_key.key_id

        history_filtered = store.revocation_history(key_id=active_key.key_id)
        assert len(history_filtered) == 1


# ---------------------------------------------------------------------------
# Key backup and recovery tests
# ---------------------------------------------------------------------------


class TestBackupAndRecovery:
    def test_backup_key_success(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = store.backup_key(active_key.key_id, recovery_key)
        assert envelope.key_id == active_key.key_id
        assert envelope.algorithm == "HMAC-SHA256"
        assert envelope.created_at is not None
        assert envelope.integrity_hash is not None

    def test_backup_key_not_found(self, store: KeyManagementStore, recovery_key: bytes) -> None:
        with pytest.raises(KeyNotFoundError):
            store.backup_key("nonexistent", recovery_key)

    def test_recover_key_success(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = store.backup_key(active_key.key_id, recovery_key)
        recovered = store.recover_key(envelope.envelope_id, recovery_key)
        assert recovered.key_type == active_key.key_material.key_type
        assert recovered.public_key == active_key.key_material.public_key
        assert recovered.private_key == active_key.key_material.private_key

    def test_recover_key_wrong_key(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = store.backup_key(active_key.key_id, recovery_key)
        wrong_key = secrets.token_bytes(32)
        with pytest.raises(BackupVerificationError):
            store.recover_key(envelope.envelope_id, wrong_key)

    def test_recover_key_not_found(self, store: KeyManagementStore, recovery_key: bytes) -> None:
        with pytest.raises(KeyRecoveryError):
            store.recover_key("nonexistent_envelope", recovery_key)

    def test_recover_key_policy_denied(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = store.backup_key(active_key.key_id, recovery_key)
        policy = KeyPolicy(allow_recovery=False)
        with pytest.raises(PolicyDeniedError):
            store.recover_key(envelope.envelope_id, recovery_key, policy=policy)

    def test_backup_envelope_expiry(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = store.backup_key(active_key.key_id, recovery_key, ttl_seconds=1)
        assert envelope.expires_at is not None

    def test_list_backup_envelopes(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        store.backup_key(active_key.key_id, recovery_key)
        store.backup_key(active_key.key_id, recovery_key)
        envelopes = store.list_backup_envelopes(key_id=active_key.key_id)
        assert len(envelopes) == 2

    def test_create_backup_envelope_direct(self, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = create_backup_envelope(
            active_key.key_material,
            active_key.key_id,
            recovery_key,
            metadata={"env": "test"},
        )
        assert envelope.key_id == active_key.key_id
        assert envelope.metadata["env"] == "test"

    def test_recover_from_backup_direct(self, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = create_backup_envelope(
            active_key.key_material,
            active_key.key_id,
            recovery_key,
        )
        recovered = recover_from_backup(envelope, recovery_key)
        assert recovered.public_key == active_key.key_material.public_key
        assert recovered.private_key == active_key.key_material.private_key

    def test_recover_from_backup_tampered(self, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = create_backup_envelope(
            active_key.key_material,
            active_key.key_id,
            recovery_key,
        )
        # Tamper with the integrity hash
        tampered = KeyBackupEnvelope(
            envelope_id=envelope.envelope_id,
            key_id=envelope.key_id,
            encrypted_key_material=envelope.encrypted_key_material,
            integrity_hash="0000000000000000000000000000000000000000000000000000000000000000",
            algorithm=envelope.algorithm,
            created_at=envelope.created_at,
            expires_at=envelope.expires_at,
            metadata=envelope.metadata,
        )
        with pytest.raises(BackupVerificationError):
            recover_from_backup(tampered, recovery_key)


# ---------------------------------------------------------------------------
# Signing and verification tests
# ---------------------------------------------------------------------------


class TestSignAndVerify:
    def test_sign_and_verify_success(self, store: KeyManagementStore, active_key: KeyState) -> None:
        payload = {"message": "hello", "nonce": 42}
        signature = store.sign(active_key.key_id, payload)
        assert store.verify(active_key.key_id, payload, signature)

    def test_sign_revoked_key(self, store: KeyManagementStore, active_key: KeyState) -> None:
        store.revoke_key(active_key.key_id, reason="compromised")
        with pytest.raises(KeyRevokedError):
            store.sign(active_key.key_id, {"test": "data"})

    def test_verify_revoked_key(self, store: KeyManagementStore, active_key: KeyState) -> None:
        payload = {"message": "hello"}
        signature = store.sign(active_key.key_id, payload)
        store.revoke_key(active_key.key_id, reason="compromised")
        # Verification should fail for revoked keys
        assert not store.verify(active_key.key_id, payload, signature)

    def test_verify_wrong_payload(self, store: KeyManagementStore, active_key: KeyState) -> None:
        payload = {"message": "hello"}
        signature = store.sign(active_key.key_id, payload)
        assert not store.verify(active_key.key_id, {"message": "world"}, signature)

    def test_verify_unknown_key(self, store: KeyManagementStore) -> None:
        assert not store.verify("nonexistent", {"test": "data"}, "deadbeef")

    def test_sign_and_verify_after_rotation(self, store: KeyManagementStore, active_key: KeyState) -> None:
        payload = {"message": "before_rotation"}
        signature = store.sign(active_key.key_id, payload)
        # Rotate the key
        new_key, _ = store.rotate_key(active_key.key_id, reason="scheduled")
        # Old signature should still verify against old key (within grace period)
        assert store.verify(active_key.key_id, payload, signature, allow_rotated_keys=True)
        # New key should sign and verify
        new_payload = {"message": "after_rotation"}
        new_signature = store.sign(new_key.key_id, new_payload)
        assert store.verify(new_key.key_id, new_payload, new_signature)


# ---------------------------------------------------------------------------
# Policy tests
# ---------------------------------------------------------------------------


class TestPolicy:
    def test_default_policy(self) -> None:
        policy = default_key_policy()
        assert policy.allow_rotation
        assert policy.allow_revocation
        assert policy.allow_recovery
        assert not policy.require_backup
        assert "Ed25519" in policy.allowed_key_types

    def test_strict_policy(self) -> None:
        policy = strict_key_policy()
        assert policy.require_backup
        assert policy.max_rotation_interval_days == 90
        assert policy.required_approval == "approval:key_management"

    def test_policy_check_callback(self, store: KeyManagementStore) -> None:
        calls: list[tuple[str, Dict[str, Any]]] = []

        def policy_check(action: str, params: Dict[str, Any]) -> None:
            calls.append((action, params))

        store.create_key(owner="alice", purpose="test", policy_check=policy_check)
        assert len(calls) == 1
        assert calls[0][0] == "create_key"
        assert calls[0][1]["owner"] == "alice"

    def test_policy_check_denies(self, store: KeyManagementStore) -> None:
        def policy_check(action: str, params: Dict[str, Any]) -> None:
            raise PolicyDeniedError(f"Denied: {action}")

        with pytest.raises(PolicyDeniedError):
            store.create_key(owner="alice", purpose="test", policy_check=policy_check)


# ---------------------------------------------------------------------------
# Audit log tests
# ---------------------------------------------------------------------------


class TestAuditLog:
    def test_audit_log_creation(self, store: KeyManagementStore) -> None:
        store.create_key(owner="alice", purpose="signing")
        log = store.audit_log()
        assert len(log) == 1
        assert log[0]["action"] == "create_key"

    def test_audit_log_rotation(self, store: KeyManagementStore, active_key: KeyState) -> None:
        store.rotate_key(active_key.key_id, reason="scheduled")
        log = store.audit_log()
        actions = [entry["action"] for entry in log]
        assert "rotate_key" in actions

    def test_audit_log_revocation(self, store: KeyManagementStore, active_key: KeyState) -> None:
        store.revoke_key(active_key.key_id, reason="compromised")
        log = store.audit_log()
        actions = [entry["action"] for entry in log]
        assert "revoke_key" in actions

    def test_audit_log_backup(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        store.backup_key(active_key.key_id, recovery_key)
        log = store.audit_log()
        actions = [entry["action"] for entry in log]
        assert "backup_key" in actions

    def test_audit_log_recovery(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = store.backup_key(active_key.key_id, recovery_key)
        store.recover_key(envelope.envelope_id, recovery_key)
        log = store.audit_log()
        actions = [entry["action"] for entry in log]
        assert "recover_key" in actions


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_key_state_roundtrip(self, store: KeyManagementStore, active_key: KeyState) -> None:
        raw = active_key.to_dict()
        restored = KeyState.from_dict(raw)
        assert restored.key_id == active_key.key_id
        assert restored.owner == active_key.owner
        assert restored.state == active_key.state
        assert restored.key_material.public_key == active_key.key_material.public_key

    def test_key_material_roundtrip(self, active_key: KeyState) -> None:
        raw = active_key.key_material.to_dict()
        restored = KeyMaterial.from_dict(raw)
        assert restored.public_key == active_key.key_material.public_key
        assert restored.private_key == active_key.key_material.private_key
        assert restored.key_type == active_key.key_material.key_type

    def test_rotation_record_roundtrip(self) -> None:
        record = KeyRotationRecord(
            rotation_id="rot_001",
            old_key_id="key_old",
            new_key_id="key_new",
            rotated_at="2024-01-01T00:00:00Z",
            old_key_valid_until="2024-01-02T00:00:00Z",
            reason="scheduled",
            proof_ref="proof://audit/123",
        )
        raw = record.to_dict()
        restored = KeyRotationRecord.from_dict(raw)
        assert restored.rotation_id == record.rotation_id
        assert restored.old_key_id == record.old_key_id
        assert restored.new_key_id == record.new_key_id
        assert restored.reason == record.reason

    def test_revocation_record_roundtrip(self) -> None:
        record = KeyRevocationRecord(
            revocation_id="rev_001",
            key_id="key_001",
            revoked_at="2024-01-01T00:00:00Z",
            reason="compromised",
            proof_ref="proof://audit/456",
            authority_ref="ai://principal/admin",
        )
        raw = record.to_dict()
        restored = KeyRevocationRecord.from_dict(raw)
        assert restored.revocation_id == record.revocation_id
        assert restored.key_id == record.key_id
        assert restored.reason == record.reason
        assert restored.authority_ref == record.authority_ref

    def test_backup_envelope_roundtrip(self, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = create_backup_envelope(
            active_key.key_material,
            active_key.key_id,
            recovery_key,
            metadata={"env": "test"},
        )
        raw = envelope.to_dict()
        restored = KeyBackupEnvelope.from_dict(raw)
        assert restored.envelope_id == envelope.envelope_id
        assert restored.key_id == envelope.key_id
        assert restored.algorithm == envelope.algorithm
        assert restored.integrity_hash == envelope.integrity_hash
        assert restored.metadata["env"] == "test"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_key_expiry(self, store: KeyManagementStore) -> None:
        # Create a key that expires immediately
        key = store.create_key(owner="alice", purpose="ephemeral", ttl_seconds=0)
        # The key should still be active at creation time
        assert key.is_active()
        # But after a brief delay, it should not be active
        # (We can't easily test time-based expiry in unit tests without mocking)

    def test_multiple_rotations(self, store: KeyManagementStore, active_key: KeyState) -> None:
        current = active_key
        for i in range(5):
            current, _ = store.rotate_key(current.key_id, reason=f"rotation_{i}")
        assert current.state == "active"
        history = store.rotation_history()
        assert len(history) == 5

    def test_rotate_then_revoke(self, store: KeyManagementStore, active_key: KeyState) -> None:
        new_key, _ = store.rotate_key(active_key.key_id, reason="scheduled")
        store.revoke_key(new_key.key_id, reason="compromised")
        assert store.get_key(new_key.key_id).is_revoked()
        assert store.get_key(active_key.key_id).is_rotated()

    def test_recover_after_revocation(self, store: KeyManagementStore, active_key: KeyState, recovery_key: bytes) -> None:
        envelope = store.backup_key(active_key.key_id, recovery_key)
        store.revoke_key(active_key.key_id, reason="compromised")
        # Recovery should still work (backup is independent of key state)
        recovered = store.recover_key(envelope.envelope_id, recovery_key)
        assert recovered.public_key == active_key.key_material.public_key

    def test_large_payload_signing(self, store: KeyManagementStore, active_key: KeyState) -> None:
        payload = {"data": "x" * 10000}
        signature = store.sign(active_key.key_id, payload)
        assert store.verify(active_key.key_id, payload, signature)

    def test_empty_payload_signing(self, store: KeyManagementStore, active_key: KeyState) -> None:
        payload: Dict[str, Any] = {}
        signature = store.sign(active_key.key_id, payload)
        assert store.verify(active_key.key_id, payload, signature)

    def test_nested_payload_signing(self, store: KeyManagementStore, active_key: KeyState) -> None:
        payload = {"level1": {"level2": [1, 2, 3], "key": "value"}, "list": [{"a": 1}]}
        signature = store.sign(active_key.key_id, payload)
        assert store.verify(active_key.key_id, payload, signature)
        # Different ordering should still verify (canonical JSON)
        payload2 = {"list": [{"a": 1}], "level1": {"key": "value", "level2": [1, 2, 3]}}
        assert store.verify(active_key.key_id, payload2, signature)
