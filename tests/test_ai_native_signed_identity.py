"""
Tests for signed agent identity module.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.signed_identity import (
    DEFAULT_TRUST_DOMAIN,
    KEY_ROTATION_GRACE_SECONDS,
    DuplicateAgentError,
    KeyMaterial,
    KeyRotationEvent,
    SignedIdentity,
    SignedIdentityStore,
    UnknownAgentError,
)


class TestKeyMaterial:
    def test_generate(self) -> None:
        km = KeyMaterial.generate()
        assert len(km.public_key) == 32
        assert len(km.private_key) == 32
        assert km.public_key != km.private_key

    def test_roundtrip_dict(self) -> None:
        km = KeyMaterial.generate()
        d = km.to_dict()
        km2 = KeyMaterial.from_dict(d)
        assert km.public_key == km2.public_key
        assert km.private_key == km2.private_key

    def test_from_dict_with_seed(self) -> None:
        seed = bytes(range(32))
        public_key = __import__("agent_environment_lab._vendored_ed25519", fromlist=["public_key_from_seed"]).public_key_from_seed(seed)
        km = KeyMaterial(public_key=public_key, private_key=seed)
        d = km.to_dict()
        km2 = KeyMaterial.from_dict(d)
        assert km.public_key == km2.public_key
        assert km.private_key == km2.private_key


class TestKeyRotationEvent:
    def test_roundtrip_dict(self) -> None:
        event = KeyRotationEvent(
            old_public_key=bytes(range(32)),
            new_public_key=bytes(range(32, 64)),
            rotated_at="2025-01-01T00:00:00Z",
            valid_until="2025-01-02T00:00:00Z",
        )
        d = event.to_dict()
        event2 = KeyRotationEvent.from_dict(d)
        assert event.old_public_key == event2.old_public_key
        assert event.new_public_key == event2.new_public_key
        assert event.rotated_at == event2.rotated_at
        assert event.valid_until == event2.valid_until


class TestSignedIdentity:
    def test_create_and_sign_verify(self) -> None:
        identity = SignedIdentity(
            agent_id="agent-1",
            display_name="Test Agent",
            trust_domain="test",
            key_material=KeyMaterial.generate(),
        )
        payload = {"action": "test", "value": 42}
        sig = identity.sign(payload)
        assert identity.verify(payload, sig)

    def test_verify_wrong_payload(self) -> None:
        identity = SignedIdentity(
            agent_id="agent-1",
            display_name="Test Agent",
            trust_domain="test",
            key_material=KeyMaterial.generate(),
        )
        payload = {"action": "test", "value": 42}
        sig = identity.sign(payload)
        assert not identity.verify({"action": "wrong"}, sig)

    def test_verify_wrong_signature(self) -> None:
        identity = SignedIdentity(
            agent_id="agent-1",
            display_name="Test Agent",
            trust_domain="test",
            key_material=KeyMaterial.generate(),
        )
        payload = {"action": "test", "value": 42}
        assert not identity.verify(payload, "deadbeef" * 16)

    def test_verify_with_historical_key(self) -> None:
        # Create identity with a known seed
        seed = bytes(range(32))
        public_key = __import__("agent_environment_lab._vendored_ed25519", fromlist=["public_key_from_seed"]).public_key_from_seed(seed)
        km = KeyMaterial(public_key=public_key, private_key=seed)
        identity = SignedIdentity(
            agent_id="agent-1",
            display_name="Test Agent",
            trust_domain="test",
            key_material=km,
        )
        payload = {"action": "test"}
        sig = identity.sign(payload)

        # Rotate key
        new_seed = bytes(range(32, 64))
        new_public = __import__("agent_environment_lab._vendored_ed25519", fromlist=["public_key_from_seed"]).public_key_from_seed(new_seed)
        new_km = KeyMaterial(public_key=new_public, private_key=new_seed)
        rotation = KeyRotationEvent(
            old_public_key=km.public_key,
            new_public_key=new_km.public_key,
            rotated_at="2025-01-01T00:00:00Z",
            valid_until="2025-01-02T00:00:00Z",
        )
        updated = identity.__class__(
            agent_id=identity.agent_id,
            display_name=identity.display_name,
            trust_domain=identity.trust_domain,
            key_material=new_km,
            key_history=[rotation],
            created_at=identity.created_at,
            metadata=identity.metadata,
        )
        # Old signature should still verify (within grace period)
        assert updated.verify(payload, sig)

    def test_to_dict_public(self) -> None:
        identity = SignedIdentity(
            agent_id="agent-1",
            display_name="Test Agent",
            trust_domain="test",
            key_material=KeyMaterial.generate(),
        )
        d = identity.public_dict()
        assert d["agent_id"] == "agent-1"
        assert "private_key" not in d
        assert "public_key" in d

    def test_to_dict_private(self) -> None:
        identity = SignedIdentity(
            agent_id="agent-1",
            display_name="Test Agent",
            trust_domain="test",
            key_material=KeyMaterial.generate(),
        )
        d = identity.to_dict(include_private=True)
        assert "private_key" in d

    def test_roundtrip_dict(self) -> None:
        identity = SignedIdentity(
            agent_id="agent-1",
            display_name="Test Agent",
            trust_domain="test",
            key_material=KeyMaterial.generate(),
            metadata={"env": "test"},
        )
        d = identity.to_dict(include_private=True)
        identity2 = SignedIdentity.from_dict(d)
        assert identity.agent_id == identity2.agent_id
        assert identity.display_name == identity2.display_name
        assert identity.trust_domain == identity2.trust_domain
        assert identity.key_material.public_key == identity2.key_material.public_key
        assert identity.key_material.private_key == identity2.key_material.private_key
        assert identity.metadata == identity2.metadata


class TestSignedIdentityStore:
    def test_create_and_lookup(self) -> None:
        store = SignedIdentityStore()
        identity = store.create_identity("agent-1", "Test Agent")
        assert identity.agent_id == "agent-1"
        assert identity.display_name == "Test Agent"
        assert identity.trust_domain == DEFAULT_TRUST_DOMAIN

        looked_up = store.lookup("agent-1")
        assert looked_up is not None
        assert looked_up.agent_id == "agent-1"

    def test_create_duplicate(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "Test Agent")
        with pytest.raises(DuplicateAgentError):
            store.create_identity("agent-1", "Another")

    def test_get_unknown(self) -> None:
        store = SignedIdentityStore()
        with pytest.raises(UnknownAgentError):
            store.get("nonexistent")

    def test_list_identities(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("b-agent", "B")
        store.create_identity("a-agent", "A")
        ids = store.list_identities()
        assert [i.agent_id for i in ids] == ["a-agent", "b-agent"]

    def test_delete_identity(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "Test")
        store.delete_identity("agent-1")
        assert store.lookup("agent-1") is None

    def test_delete_unknown(self) -> None:
        store = SignedIdentityStore()
        with pytest.raises(UnknownAgentError):
            store.delete_identity("nonexistent")

    def test_sign_and_verify(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "Test")
        payload = {"msg": "hello"}
        sig = store.sign("agent-1", payload)
        assert store.verify("agent-1", payload, sig)

    def test_verify_unknown_agent(self) -> None:
        store = SignedIdentityStore()
        assert not store.verify("unknown", {"msg": "hello"}, "deadbeef" * 16)

    def test_verify_wrong_signature(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "Test")
        payload = {"msg": "hello"}
        sig = store.sign("agent-1", payload)
        assert not store.verify("agent-1", {"msg": "world"}, sig)

    def test_key_rotation(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "Test")
        payload = {"msg": "hello"}
        sig_before = store.sign("agent-1", payload)

        # Rotate key
        store.rotate_key("agent-1")
        sig_after = store.sign("agent-1", payload)

        # Both signatures should verify (old key within grace period)
        assert store.verify("agent-1", payload, sig_before)
        assert store.verify("agent-1", payload, sig_after)

    def test_key_rotation_unknown_agent(self) -> None:
        store = SignedIdentityStore()
        with pytest.raises(UnknownAgentError):
            store.rotate_key("nonexistent")

    def test_list_by_trust_domain(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "A", trust_domain="domain1")
        store.create_identity("agent-2", "B", trust_domain="domain2")
        store.create_identity("agent-3", "C", trust_domain="domain1")
        domain1_ids = store.list_by_trust_domain("domain1")
        assert len(domain1_ids) == 2
        assert {i.agent_id for i in domain1_ids} == {"agent-1", "agent-3"}

    def test_verify_trust_domain(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "A", trust_domain="domain1")
        assert store.verify_trust_domain("agent-1", "domain1")
        assert not store.verify_trust_domain("agent-1", "domain2")
        assert not store.verify_trust_domain("unknown", "domain1")

    def test_audit_log(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "Test")
        store.rotate_key("agent-1")
        store.delete_identity("agent-1")
        log = store.audit_log()
        assert len(log) == 3
        assert log[0]["action"] == "create"
        assert log[1]["action"] == "rotate_key"
        assert log[2]["action"] == "delete"

    def test_persistence(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            db_path = f.name

        try:
            # Create store and add identities
            store = SignedIdentityStore(db_path=db_path)
            store.create_identity("agent-1", "Test Agent", trust_domain="domain1")
            store.create_identity("agent-2", "Another", trust_domain="domain2")
            store.rotate_key("agent-1")

            # Create new store from same path
            store2 = SignedIdentityStore(db_path=db_path)
            assert store2.lookup("agent-1") is not None
            assert store2.lookup("agent-2") is not None
            assert store2.lookup("agent-1").trust_domain == "domain1"
            assert len(store2.lookup("agent-1").key_history) == 1

            # Verify signatures still work after reload
            payload = {"msg": "persistence test"}
            sig = store2.sign("agent-1", payload)
            assert store2.verify("agent-1", payload, sig)
        finally:
            Path(db_path).unlink(missing_ok=True)

    def test_create_with_seed(self) -> None:
        store = SignedIdentityStore()
        seed = bytes(range(32))
        identity = store.create_identity("agent-1", "Test", seed=seed)
        assert identity.key_material.private_key == seed
        # Verify the public key matches
        expected_pub = __import__("agent_environment_lab._vendored_ed25519", fromlist=["public_key_from_seed"]).public_key_from_seed(seed)
        assert identity.key_material.public_key == expected_pub

    def test_create_with_empty_agent_id(self) -> None:
        store = SignedIdentityStore()
        with pytest.raises(ValueError, match="agent_id must be non-empty"):
            store.create_identity("", "Test")

    def test_create_with_empty_display_name(self) -> None:
        store = SignedIdentityStore()
        with pytest.raises(ValueError, match="display_name must be non-empty"):
            store.create_identity("agent-1", "")

    def test_create_with_empty_trust_domain(self) -> None:
        store = SignedIdentityStore()
        with pytest.raises(ValueError, match="trust_domain must be non-empty"):
            store.create_identity("agent-1", "Test", trust_domain="")

    def test_rotate_key_with_new_seed(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "Test")
        new_seed = bytes(range(32, 64))
        store.rotate_key("agent-1", new_seed=new_seed)
        identity = store.get("agent-1")
        assert identity.key_material.private_key == new_seed

    def test_rotate_key_invalid_seed_length(self) -> None:
        store = SignedIdentityStore()
        store.create_identity("agent-1", "Test")
        with pytest.raises(Exception):  # KeyRotationError or ValueError
            store.rotate_key("agent-1", new_seed=bytes(16))

    def test_serialization_roundtrip(self) -> None:
        """Test that identity can be serialized to JSON and back."""
        store = SignedIdentityStore()
        identity = store.create_identity("agent-1", "Test Agent", trust_domain="domain1", metadata={"key": "value"})
        d = identity.to_dict(include_private=True)
        json_str = json.dumps(d, sort_keys=True)
        d2 = json.loads(json_str)
        identity2 = SignedIdentity.from_dict(d2)
        assert identity.agent_id == identity2.agent_id
        assert identity.display_name == identity2.display_name
        assert identity.trust_domain == identity2.trust_domain
        assert identity.key_material.public_key == identity2.key_material.public_key
        assert identity.key_material.private_key == identity2.key_material.private_key
        assert identity.metadata == identity2.metadata
        # Verify signing still works
        payload = {"test": True}
        sig = identity2.sign(payload)
        assert identity2.verify(payload, sig)
