"""
Tests for replay protection: nonce store and replay denial for agent messages and capabilities.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.replay_protection import (
    NonceAlreadyUsedError,
    NonceExpiredError,
    NonceRecord,
    NonceStore,
    ReplayProtectionError,
    ReplayProtector,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
)
from agent_environment_lab.ai_native.capability_wallet import (
    CapabilityWallet,
    WalletGrant,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def nonce_store() -> NonceStore:
    store = NonceStore(db_path=":memory:", nonce_ttl_seconds=3600)
    yield store
    store.close()


@pytest.fixture
def replay_protector(nonce_store: NonceStore) -> ReplayProtector:
    return ReplayProtector(nonce_store=nonce_store)


@pytest.fixture
def sample_envelope() -> ProtocolEnvelope:
    return create_envelope(
        protocol="agent_port",
        message_type="test.message",
        sender_ref="ai://agent/sender-001",
        recipient_ref="ai://agent/recipient-001",
        body={"hello": "world"},
        nonce=str(uuid.uuid4()),
    )


@pytest.fixture
def capability_wallet(tmp_path: Path) -> CapabilityWallet:
    db_path = tmp_path / "test_wallet.db"
    wallet = CapabilityWallet(db_path=str(db_path))
    yield wallet
    wallet.close()


@pytest.fixture
def sample_grant(capability_wallet: CapabilityWallet) -> WalletGrant:
    return capability_wallet.issue_for_intent(
        intent_id="intent-001",
        subject="agent-001",
        adapter="test",
        allowed_actions=["read", "write"],
        granted_capabilities=["test:read"],
        ttl_seconds=3600,
    )


# ---------------------------------------------------------------------------
# NonceStore tests
# ---------------------------------------------------------------------------


class TestNonceStore:
    """Tests for the NonceStore class."""

    def test_check_and_register_success(self, nonce_store: NonceStore) -> None:
        """Test successful nonce registration."""
        record = nonce_store.check_and_register(
            nonce="test-nonce-1",
            source="envelope",
            source_id="env-001",
        )
        assert record.nonce == "test-nonce-1"
        assert record.source == "envelope"
        assert record.source_id == "env-001"
        assert record.created_at > 0
        assert record.expires_at > record.created_at

    def test_check_and_register_duplicate_raises(self, nonce_store: NonceStore) -> None:
        """Test that duplicate nonce registration raises NonceAlreadyUsedError."""
        nonce_store.check_and_register(nonce="dup-nonce", source="envelope", source_id="env-001")
        with pytest.raises(NonceAlreadyUsedError) as exc_info:
            nonce_store.check_and_register(nonce="dup-nonce", source="envelope", source_id="env-002")
        assert "dup-nonce" in str(exc_info.value)
        assert exc_info.value.nonce == "dup-nonce"
        assert exc_info.value.source == "envelope"

    def test_check_and_register_same_nonce_different_source(self, nonce_store: NonceStore) -> None:
        """Test that the same nonce can be used for different sources."""
        nonce_store.check_and_register(nonce="shared-nonce", source="envelope", source_id="env-001")
        # Same nonce, different source should succeed
        record = nonce_store.check_and_register(nonce="shared-nonce", source="capability", source_id="cap-001")
        assert record.nonce == "shared-nonce"
        assert record.source == "capability"

    def test_check_returns_true_for_used_nonce(self, nonce_store: NonceStore) -> None:
        """Test that check returns True for a used nonce."""
        nonce_store.check_and_register(nonce="used-nonce", source="envelope", source_id="env-001")
        assert nonce_store.check(nonce="used-nonce", source="envelope") is True

    def test_check_returns_false_for_unused_nonce(self, nonce_store: NonceStore) -> None:
        """Test that check returns False for an unused nonce."""
        assert nonce_store.check(nonce="unused-nonce", source="envelope") is False

    def test_get_record_returns_record(self, nonce_store: NonceStore) -> None:
        """Test that get_record returns the correct record."""
        nonce_store.check_and_register(
            nonce="record-nonce",
            source="envelope",
            source_id="env-001",
            metadata={"key": "value"},
        )
        record = nonce_store.get_record(nonce="record-nonce", source="envelope")
        assert record is not None
        assert record.nonce == "record-nonce"
        assert record.source == "envelope"
        assert record.source_id == "env-001"
        assert record.metadata == {"key": "value"}

    def test_get_record_returns_none_for_missing(self, nonce_store: NonceStore) -> None:
        """Test that get_record returns None for a missing nonce."""
        assert nonce_store.get_record(nonce="missing-nonce", source="envelope") is None

    def test_remove_removes_record(self, nonce_store: NonceStore) -> None:
        """Test that remove removes a nonce record."""
        nonce_store.check_and_register(nonce="remove-nonce", source="envelope", source_id="env-001")
        assert nonce_store.remove(nonce="remove-nonce", source="envelope") is True
        assert nonce_store.check(nonce="remove-nonce", source="envelope") is False

    def test_remove_returns_false_for_missing(self, nonce_store: NonceStore) -> None:
        """Test that remove returns False for a missing nonce."""
        assert nonce_store.remove(nonce="missing-nonce", source="envelope") is False

    def test_cleanup_removes_expired_nonces(self, nonce_store: NonceStore) -> None:
        """Test that cleanup removes expired nonces."""
        # Register a nonce with a very short TTL
        nonce_store.check_and_register(
            nonce="expired-nonce",
            source="envelope",
            source_id="env-001",
            ttl_seconds=0,  # expires immediately
        )
        # Wait a tiny bit to ensure expiry
        time.sleep(0.01)
        removed = nonce_store.cleanup()
        assert removed >= 1
        assert nonce_store.check(nonce="expired-nonce", source="envelope") is False

    def test_cleanup_does_not_remove_active_nonces(self, nonce_store: NonceStore) -> None:
        """Test that cleanup does not remove active nonces."""
        nonce_store.check_and_register(
            nonce="active-nonce",
            source="envelope",
            source_id="env-001",
            ttl_seconds=3600,
        )
        removed = nonce_store.cleanup()
        assert removed == 0
        assert nonce_store.check(nonce="active-nonce", source="envelope") is True

    def test_count_returns_correct_number(self, nonce_store: NonceStore) -> None:
        """Test that count returns the correct number of records."""
        assert nonce_store.count() == 0
        nonce_store.check_and_register(nonce="n1", source="envelope", source_id="e1")
        nonce_store.check_and_register(nonce="n2", source="envelope", source_id="e2")
        nonce_store.check_and_register(nonce="n3", source="capability", source_id="c1")
        assert nonce_store.count() == 3

    def test_metadata_is_stored_and_retrieved(self, nonce_store: NonceStore) -> None:
        """Test that metadata is correctly stored and retrieved."""
        metadata = {"key1": "value1", "key2": 42, "key3": [1, 2, 3]}
        nonce_store.check_and_register(
            nonce="meta-nonce",
            source="envelope",
            source_id="env-001",
            metadata=metadata,
        )
        record = nonce_store.get_record(nonce="meta-nonce", source="envelope")
        assert record is not None
        assert record.metadata == metadata

    def test_thread_safety(self, nonce_store: NonceStore) -> None:
        """Test that the store is thread-safe for concurrent access."""
        import threading

        errors: list[Exception] = []

        def register_nonce(nonce: str) -> None:
            try:
                nonce_store.check_and_register(
                    nonce=nonce,
                    source="envelope",
                    source_id=f"env-{nonce}",
                )
            except Exception as e:
                errors.append(e)

        threads = []
        for i in range(50):
            t = threading.Thread(target=register_nonce, args=(f"thread-nonce-{i}",))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        assert len(errors) == 0
        assert nonce_store.count() == 50


# ---------------------------------------------------------------------------
# ReplayProtector tests
# ---------------------------------------------------------------------------


class TestReplayProtector:
    """Tests for the ReplayProtector class."""

    def test_check_envelope_success(self, replay_protector: ReplayProtector, sample_envelope: ProtocolEnvelope) -> None:
        """Test successful envelope nonce check."""
        record = replay_protector.check_envelope(sample_envelope)
        assert record.nonce == sample_envelope.nonce
        assert record.source == "envelope"
        assert record.source_id == sample_envelope.envelope_id

    def test_check_envelope_duplicate_raises(self, replay_protector: ReplayProtector, sample_envelope: ProtocolEnvelope) -> None:
        """Test that duplicate envelope nonce raises NonceAlreadyUsedError."""
        replay_protector.check_envelope(sample_envelope)
        with pytest.raises(NonceAlreadyUsedError):
            replay_protector.check_envelope(sample_envelope)

    def test_check_envelope_different_nonces_succeed(self, replay_protector: ReplayProtector) -> None:
        """Test that different envelope nonces are accepted."""
        env1 = create_envelope(
            protocol="agent_port",
            message_type="test.1",
            sender_ref="ai://agent/a1",
            recipient_ref="ai://agent/a2",
            body={"msg": 1},
            nonce=str(uuid.uuid4()),
        )
        env2 = create_envelope(
            protocol="agent_port",
            message_type="test.2",
            sender_ref="ai://agent/a1",
            recipient_ref="ai://agent/a2",
            body={"msg": 2},
            nonce=str(uuid.uuid4()),
        )
        record1 = replay_protector.check_envelope(env1)
        record2 = replay_protector.check_envelope(env2)
        assert record1.nonce != record2.nonce

    def test_check_envelope_optional_with_nonce(self, replay_protector: ReplayProtector, sample_envelope: ProtocolEnvelope) -> None:
        """Test check_envelope_optional with a nonce present."""
        record = replay_protector.check_envelope_optional(sample_envelope)
        assert record is not None
        assert record.nonce == sample_envelope.nonce

    def test_check_envelope_optional_without_nonce(self, replay_protector: ReplayProtector) -> None:
        """Test check_envelope_optional without a nonce returns None."""
        env = create_envelope(
            protocol="agent_port",
            message_type="test.no_nonce",
            sender_ref="ai://agent/a1",
            recipient_ref="ai://agent/a2",
            body={},
            nonce="",  # empty nonce
        )
        record = replay_protector.check_envelope_optional(env)
        assert record is None

    def test_check_envelope_missing_nonce_raises(self, replay_protector: ReplayProtector) -> None:
        """Test that an envelope without a nonce raises ReplayProtectionError."""
        env = create_envelope(
            protocol="agent_port",
            message_type="test.no_nonce",
            sender_ref="ai://agent/a1",
            recipient_ref="ai://agent/a2",
            body={},
            nonce="",
        )
        with pytest.raises(ReplayProtectionError, match="no nonce"):
            replay_protector.check_envelope(env)

    def test_check_grant_success(self, replay_protector: ReplayProtector, sample_grant: WalletGrant) -> None:
        """Test successful grant nonce check."""
        record = replay_protector.check_grant(sample_grant)
        assert record.nonce == sample_grant.grant_id
        assert record.source == "capability"
        assert record.source_id == sample_grant.token_id

    def test_check_grant_duplicate_raises(self, replay_protector: ReplayProtector, sample_grant: WalletGrant) -> None:
        """Test that duplicate grant nonce raises NonceAlreadyUsedError."""
        replay_protector.check_grant(sample_grant)
        with pytest.raises(NonceAlreadyUsedError):
            replay_protector.check_grant(sample_grant)

    def test_check_grant_by_token_id(self, replay_protector: ReplayProtector, sample_grant: WalletGrant) -> None:
        """Test check_grant_by_token_id."""
        # Before registration, should return False
        assert replay_protector.check_grant_by_token_id(sample_grant.token_id) is False
        # After registration, should return True
        replay_protector.check_grant(sample_grant)
        assert replay_protector.check_grant_by_token_id(sample_grant.token_id) is True

    def test_check_nonce_generic(self, replay_protector: ReplayProtector) -> None:
        """Test generic nonce check."""
        record = replay_protector.check_nonce(
            nonce="generic-nonce",
            source="custom",
            source_id="custom-001",
            metadata={"custom": "data"},
        )
        assert record.nonce == "generic-nonce"
        assert record.source == "custom"
        assert record.source_id == "custom-001"
        assert record.metadata == {"custom": "data"}

    def test_check_nonce_duplicate_raises(self, replay_protector: ReplayProtector) -> None:
        """Test that duplicate generic nonce raises NonceAlreadyUsedError."""
        replay_protector.check_nonce(nonce="dup", source="custom", source_id="c1")
        with pytest.raises(NonceAlreadyUsedError):
            replay_protector.check_nonce(nonce="dup", source="custom", source_id="c2")

    def test_nonce_store_property(self, replay_protector: ReplayProtector, nonce_store: NonceStore) -> None:
        """Test that the nonce_store property returns the correct store."""
        assert replay_protector.nonce_store is nonce_store


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


class TestReplayProtectionIntegration:
    """Integration tests combining replay protection with envelopes and capabilities."""

    def test_envelope_replay_denial(self, replay_protector: ReplayProtector) -> None:
        """Test that replaying an envelope is denied."""
        secret = b"test-secret-key-32-bytes-long!!"

        # Create and sign an envelope
        env = create_envelope(
            protocol="agent_port",
            message_type="test.replay",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"action": "transfer", "amount": 100},
            nonce=str(uuid.uuid4()),
        )
        sign_envelope(env, secret)

        # First use should succeed
        record = replay_protector.check_envelope(env)
        assert record is not None

        # Second use (replay) should be denied
        with pytest.raises(NonceAlreadyUsedError):
            replay_protector.check_envelope(env)

    def test_capability_replay_denial(self, replay_protector: ReplayProtector, capability_wallet: CapabilityWallet) -> None:
        """Test that replaying a capability grant is denied."""
        grant = capability_wallet.issue_for_intent(
            intent_id="intent-replay-test",
            subject="agent-replay-test",
            adapter="test",
            allowed_actions=["read"],
            ttl_seconds=3600,
        )

        # First use should succeed
        record = replay_protector.check_grant(grant)
        assert record is not None

        # Second use (replay) should be denied
        with pytest.raises(NonceAlreadyUsedError):
            replay_protector.check_grant(grant)

    def test_multiple_envelopes_different_nonces(self, replay_protector: ReplayProtector) -> None:
        """Test that multiple envelopes with different nonces are all accepted."""
        for i in range(10):
            env = create_envelope(
                protocol="agent_port",
                message_type=f"test.batch.{i}",
                sender_ref="ai://agent/alice",
                recipient_ref="ai://agent/bob",
                body={"seq": i},
                nonce=str(uuid.uuid4()),
            )
            record = replay_protector.check_envelope(env)
            assert record is not None

    def test_envelope_and_capability_independent_nonces(self, replay_protector: ReplayProtector, sample_envelope: ProtocolEnvelope, sample_grant: WalletGrant) -> None:
        """Test that envelope and capability nonces are independent."""
        # Both should succeed
        env_record = replay_protector.check_envelope(sample_envelope)
        grant_record = replay_protector.check_grant(sample_grant)
        assert env_record is not None
        assert grant_record is not None

    def test_expired_nonce_cleanup(self) -> None:
        """Test that expired nonces are cleaned up and re-usable after expiry."""
        store = NonceStore(db_path=":memory:", nonce_ttl_seconds=0, cleanup_interval_seconds=0)
        protector = ReplayProtector(nonce_store=store)

        env = create_envelope(
            protocol="agent_port",
            message_type="test.expiry",
            sender_ref="ai://agent/a1",
            recipient_ref="ai://agent/a2",
            body={},
            nonce=str(uuid.uuid4()),
        )

        # Register the nonce (expires immediately)
        protector.check_envelope(env)

        # Wait a tiny bit and clean up
        time.sleep(0.01)
        removed = store.cleanup()
        assert removed >= 1

        # Now the same nonce should be re-usable (since it was cleaned up)
        # Note: In practice, we'd use a new nonce, but this tests the cleanup path
        assert store.check(nonce=env.nonce, source="envelope") is False

        store.close()

    def test_replay_protector_with_signed_envelope(self, replay_protector: ReplayProtector) -> None:
        """Test replay protection with a fully signed envelope."""
        secret = b"my-secret-key-1234567890abcdef"

        env = create_envelope(
            protocol="agent_port",
            message_type="test.signed",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"data": "important"},
            nonce=str(uuid.uuid4()),
        )
        sign_envelope(env, secret)

        # Verify signature first, then check nonce
        from agent_environment_lab.ai_native.protocol_envelope import verify_envelope
        assert verify_envelope(env, secret) is True

        # Nonce check should succeed
        record = replay_protector.check_envelope(env)
        assert record is not None

        # Replay should be denied even with valid signature
        with pytest.raises(NonceAlreadyUsedError):
            replay_protector.check_envelope(env)
