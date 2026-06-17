"""
Tests for the distributed revocation model.

Covers:
- RevocationEvent creation and verification
- RevocationProof creation and verification
- RevocationCache behavior (get, set, invalidate, TTL, LRU eviction)
- DistributedRevocationStore (event/proof recording, querying, revocation checking)
- Serialization round-trips
- Edge cases: invalid signatures, unknown reasons, cache expiry, empty store
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Generator

import pytest

from agent_environment_lab.ai_native.distributed_revocation_model import (
    DEFAULT_CACHE_MAX_SIZE,
    DEFAULT_CACHE_TTL_SECONDS,
    RevocationCache,
    RevocationCacheEntry,
    RevocationEvent,
    RevocationProof,
    RevocationProofError,
    DistributedRevocationStore,
    UnknownRevocationReasonError,
    VALID_REVOCATION_REASONS,
    create_revocation_event,
    create_revocation_proof,
    verify_revocation_event,
    verify_revocation_proof,
    revocation_event_to_dict,
    revocation_event_from_dict,
    revocation_proof_to_dict,
    revocation_proof_from_dict,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def secret() -> bytes:
    return b"test-secret-key-32-bytes-long!!"


@pytest.fixture
def db_path() -> Generator[str, None, None]:
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def store(secret: bytes, db_path: str) -> Generator[DistributedRevocationStore, None, None]:
    s = DistributedRevocationStore(db_path=db_path, secret=secret)
    yield s
    s.close()


@pytest.fixture
def sample_event(secret: bytes) -> RevocationEvent:
    return create_revocation_event(
        target_id="grant-123",
        target_type="grant",
        issuer="issuer-1",
        reason="compromised_agent",
        secret=secret,
        metadata={"note": "test revocation"},
    )


@pytest.fixture
def sample_proof(sample_event: RevocationEvent) -> RevocationProof:
    return create_revocation_proof(
        event=sample_event,
        verifier="verifier-1",
        secret=b"proof-secret",
        confidence=0.95,
        metadata={"verified_by": "test"},
    )


# ---------------------------------------------------------------------------
# RevocationEvent tests
# ---------------------------------------------------------------------------


class TestRevocationEvent:
    def test_create_event(self, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="token-abc",
            target_type="token",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        assert event.target_id == "token-abc"
        assert event.target_type == "token"
        assert event.issuer == "issuer-1"
        assert event.reason == "compromised_agent"
        assert event.status == "confirmed"
        assert event.signature != ""
        assert event.event_id != ""

    def test_create_event_with_all_reasons(self, secret: bytes) -> None:
        for reason in VALID_REVOCATION_REASONS:
            event = create_revocation_event(
                target_id="target-1",
                target_type="grant",
                issuer="issuer-1",
                reason=reason,
                secret=secret,
            )
            assert event.reason == reason

    def test_create_event_invalid_reason(self, secret: bytes) -> None:
        with pytest.raises(UnknownRevocationReasonError):
            create_revocation_event(
                target_id="target-1",
                target_type="grant",
                issuer="issuer-1",
                reason="invalid_reason",
                secret=secret,
            )

    def test_create_event_invalid_target_type(self, secret: bytes) -> None:
        with pytest.raises(ValueError):
            create_revocation_event(
                target_id="target-1",
                target_type="invalid_type",
                issuer="issuer-1",
                reason="compromised_agent",
                secret=secret,
            )

    def test_verify_event_valid(self, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        assert verify_revocation_event(event, secret) is True

    def test_verify_event_wrong_secret(self, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        assert verify_revocation_event(event, b"wrong-secret") is False

    def test_verify_event_tampered(self, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        # Tamper with the target_id
        tampered = RevocationEvent(
            event_id=event.event_id,
            target_id="tampered-id",
            target_type=event.target_type,
            issuer=event.issuer,
            reason=event.reason,
            timestamp=event.timestamp,
            signature=event.signature,
            metadata=event.metadata,
            status=event.status,
        )
        assert verify_revocation_event(tampered, secret) is False

    def test_verify_event_empty_signature(self, secret: bytes) -> None:
        event = RevocationEvent(
            event_id="e1",
            target_id="target-1",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            timestamp="2024-01-01T00:00:00Z",
            signature="",
            metadata={},
            status="confirmed",
        )
        assert verify_revocation_event(event, secret) is False

    def test_event_serialization_roundtrip(self, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
            metadata={"key": "value"},
        )
        data = revocation_event_to_dict(event)
        restored = revocation_event_from_dict(data)
        assert restored.event_id == event.event_id
        assert restored.target_id == event.target_id
        assert restored.target_type == event.target_type
        assert restored.issuer == event.issuer
        assert restored.reason == event.reason
        assert restored.timestamp == event.timestamp
        assert restored.signature == event.signature
        assert restored.metadata == event.metadata
        assert restored.status == event.status


# ---------------------------------------------------------------------------
# RevocationProof tests
# ---------------------------------------------------------------------------


class TestRevocationProof:
    def test_create_proof(self, sample_event: RevocationEvent) -> None:
        proof = create_revocation_proof(
            event=sample_event,
            verifier="verifier-1",
            secret=b"proof-secret",
            confidence=0.95,
        )
        assert proof.event_id == sample_event.event_id
        assert proof.target_id == sample_event.target_id
        assert proof.target_type == sample_event.target_type
        assert proof.issuer == sample_event.issuer
        assert proof.reason == sample_event.reason
        assert proof.verifier == "verifier-1"
        assert proof.confidence == 0.95
        assert proof.proof_id != ""

    def test_create_proof_clamps_confidence(self, sample_event: RevocationEvent) -> None:
        proof_high = create_revocation_proof(
            event=sample_event,
            verifier="v1",
            secret=b"s",
            confidence=2.0,
        )
        assert proof_high.confidence == 1.0

        proof_low = create_revocation_proof(
            event=sample_event,
            verifier="v1",
            secret=b"s",
            confidence=-0.5,
        )
        assert proof_low.confidence == 0.0

    def test_verify_proof_valid(self, sample_event: RevocationEvent, secret: bytes) -> None:
        proof = create_revocation_proof(
            event=sample_event,
            verifier="verifier-1",
            secret=b"proof-secret",
        )
        assert verify_revocation_proof(proof, secret) is True

    def test_verify_proof_wrong_secret(self, sample_event: RevocationEvent) -> None:
        proof = create_revocation_proof(
            event=sample_event,
            verifier="verifier-1",
            secret=b"proof-secret",
        )
        assert verify_revocation_proof(proof, b"wrong-secret") is False

    def test_proof_serialization_roundtrip(self, sample_event: RevocationEvent) -> None:
        proof = create_revocation_proof(
            event=sample_event,
            verifier="verifier-1",
            secret=b"proof-secret",
            confidence=0.9,
            metadata={"source": "test"},
        )
        data = revocation_proof_to_dict(proof)
        restored = revocation_proof_from_dict(data)
        assert restored.proof_id == proof.proof_id
        assert restored.event_id == proof.event_id
        assert restored.target_id == proof.target_id
        assert restored.target_type == proof.target_type
        assert restored.issuer == proof.issuer
        assert restored.reason == proof.reason
        assert restored.timestamp == proof.timestamp
        assert restored.signature == proof.signature
        assert restored.verifier == proof.verifier
        assert restored.verified_at == proof.verified_at
        assert restored.confidence == proof.confidence
        assert restored.metadata == proof.metadata


# ---------------------------------------------------------------------------
# RevocationCache tests
# ---------------------------------------------------------------------------


class TestRevocationCache:
    def test_get_set(self) -> None:
        cache = RevocationCache(ttl_seconds=300, max_size=100)
        cache.set("target-1", "grant", is_revoked=True)
        entry = cache.get("target-1", "grant")
        assert entry is not None
        assert entry.is_revoked is True
        assert entry.target_id == "target-1"
        assert entry.target_type == "grant"

    def test_get_not_cached(self) -> None:
        cache = RevocationCache()
        assert cache.get("nonexistent", "grant") is None

    def test_get_expired(self) -> None:
        cache = RevocationCache(ttl_seconds=0.01, max_size=100)
        cache.set("target-1", "grant", is_revoked=True)
        time.sleep(0.02)
        assert cache.get("target-1", "grant") is None

    def test_invalidate(self) -> None:
        cache = RevocationCache()
        cache.set("target-1", "grant", is_revoked=True)
        assert cache.get("target-1", "grant") is not None
        cache.invalidate("target-1", "grant")
        assert cache.get("target-1", "grant") is None

    def test_clear(self) -> None:
        cache = RevocationCache()
        cache.set("target-1", "grant", is_revoked=True)
        cache.set("target-2", "token", is_revoked=False)
        assert cache.size == 2
        cache.clear()
        assert cache.size == 0

    def test_lru_eviction(self) -> None:
        cache = RevocationCache(ttl_seconds=300, max_size=3)
        cache.set("a", "grant", is_revoked=True)
        cache.set("b", "grant", is_revoked=False)
        cache.set("c", "grant", is_revoked=True)
        # Access 'a' to make it recently used
        cache.get("a", "grant")
        # Add 'd' which should evict 'b' (LRU)
        cache.set("d", "grant", is_revoked=False)
        assert cache.get("a", "grant") is not None  # recently accessed
        assert cache.get("b", "grant") is None  # evicted
        assert cache.get("c", "grant") is not None
        assert cache.get("d", "grant") is not None

    def test_custom_ttl(self) -> None:
        cache = RevocationCache(ttl_seconds=300)
        cache.set("target-1", "grant", is_revoked=True, ttl_seconds=0.01)
        time.sleep(0.02)
        assert cache.get("target-1", "grant") is None

    def test_proof_in_entry(self, sample_event: RevocationEvent) -> None:
        proof = create_revocation_proof(
            event=sample_event,
            verifier="v1",
            secret=b"s",
        )
        cache = RevocationCache()
        cache.set("grant-123", "grant", is_revoked=True, proof=proof)
        entry = cache.get("grant-123", "grant")
        assert entry is not None
        assert entry.proof is not None
        assert entry.proof.proof_id == proof.proof_id

    def test_ttl_property(self) -> None:
        cache = RevocationCache(ttl_seconds=60)
        assert cache.ttl_seconds == 60
        cache.ttl_seconds = 120
        assert cache.ttl_seconds == 120


# ---------------------------------------------------------------------------
# DistributedRevocationStore tests
# ---------------------------------------------------------------------------


class TestDistributedRevocationStore:
    def test_record_event(self, store: DistributedRevocationStore, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        recorded = store.record_event(event)
        assert recorded.event_id == event.event_id
        assert recorded.status == "confirmed"

    def test_record_event_invalid_signature(self, store: DistributedRevocationStore) -> None:
        event = RevocationEvent(
            event_id="e1",
            target_id="target-1",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            timestamp="2024-01-01T00:00:00Z",
            signature="invalid",
            metadata={},
            status="confirmed",
        )
        with pytest.raises(RevocationProofError):
            store.record_event(event)

    def test_get_event(self, store: DistributedRevocationStore, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        store.record_event(event)
        retrieved = store.get_event(event.event_id)
        assert retrieved is not None
        assert retrieved.event_id == event.event_id

    def test_get_event_not_found(self, store: DistributedRevocationStore) -> None:
        assert store.get_event("nonexistent") is None

    def test_get_events_for_target(self, store: DistributedRevocationStore, secret: bytes) -> None:
        event1 = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        event2 = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-2",
            reason="stale_grant",
            secret=secret,
        )
        store.record_event(event1)
        store.record_event(event2)
        events = store.get_events_for_target("grant-123", "grant")
        assert len(events) == 2
        assert events[0].event_id == event2.event_id  # newest first

    def test_list_events(self, store: DistributedRevocationStore, secret: bytes) -> None:
        e1 = create_revocation_event(
            target_id="grant-1", target_type="grant", issuer="issuer-1",
            reason="compromised_agent", secret=secret,
        )
        e2 = create_revocation_event(
            target_id="grant-2", target_type="grant", issuer="issuer-1",
            reason="stale_grant", secret=secret,
        )
        e3 = create_revocation_event(
            target_id="token-1", target_type="token", issuer="issuer-2",
            reason="expired", secret=secret,
        )
        store.record_event(e1)
        store.record_event(e2)
        store.record_event(e3)

        # Filter by issuer
        events = store.list_events(issuer="issuer-1")
        assert len(events) == 2

        # Filter by reason
        events = store.list_events(reason="expired")
        assert len(events) == 1
        assert events[0].event_id == e3.event_id

        # Filter by status
        events = store.list_events(status="confirmed")
        assert len(events) == 3

    def test_record_proof(self, store: DistributedRevocationStore, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        store.record_event(event)
        proof = create_revocation_proof(
            event=event,
            verifier="verifier-1",
            secret=b"proof-secret",
        )
        recorded = store.record_proof(proof)
        assert recorded.proof_id == proof.proof_id

    def test_record_proof_event_not_found(self, store: DistributedRevocationStore, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        proof = create_revocation_proof(
            event=event,
            verifier="verifier-1",
            secret=b"proof-secret",
        )
        # Event not recorded yet
        with pytest.raises(RevocationProofError):
            store.record_proof(proof)

    def test_is_revoked(self, store: DistributedRevocationStore, secret: bytes) -> None:
        assert store.is_revoked("grant-123", "grant") is False

        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        store.record_event(event)
        assert store.is_revoked("grant-123", "grant") is True

    def test_is_revoked_different_target_type(self, store: DistributedRevocationStore, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        store.record_event(event)
        # Same ID but different type should not be revoked
        assert store.is_revoked("grant-123", "token") is False

    def test_check_and_cache(self, store: DistributedRevocationStore, secret: bytes) -> None:
        # No events yet
        is_revoked, proof = store.check_and_cache("grant-123", "grant")
        assert is_revoked is False
        assert proof is None

        # Add event and proof
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        store.record_event(event)
        proof = create_revocation_proof(
            event=event,
            verifier="verifier-1",
            secret=b"proof-secret",
            confidence=0.99,
        )
        store.record_proof(proof)

        is_revoked, best_proof = store.check_and_cache("grant-123", "grant")
        assert is_revoked is True
        assert best_proof is not None
        assert best_proof.proof_id == proof.proof_id

    def test_replay_events(self, store: DistributedRevocationStore, secret: bytes) -> None:
        e1 = create_revocation_event(
            target_id="grant-1", target_type="grant", issuer="issuer-1",
            reason="compromised_agent", secret=secret,
        )
        e2 = create_revocation_event(
            target_id="grant-2", target_type="grant", issuer="issuer-2",
            reason="stale_grant", secret=secret,
        )
        store.record_event(e1)
        store.record_event(e2)
        events = store.replay_events()
        assert len(events) == 2
        assert events[0].event_id == e1.event_id
        assert events[1].event_id == e2.event_id

    def test_replay_proofs(self, store: DistributedRevocationStore, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-1", target_type="grant", issuer="issuer-1",
            reason="compromised_agent", secret=secret,
        )
        store.record_event(event)
        p1 = create_revocation_proof(event=event, verifier="v1", secret=b"s")
        p2 = create_revocation_proof(event=event, verifier="v2", secret=b"s")
        store.record_proof(p1)
        store.record_proof(p2)
        proofs = store.replay_proofs()
        assert len(proofs) == 2
        assert proofs[0].proof_id == p1.proof_id
        assert proofs[1].proof_id == p2.proof_id

    def test_empty_store(self, store: DistributedRevocationStore) -> None:
        assert store.replay_events() == []
        assert store.replay_proofs() == []
        assert store.is_revoked("any", "grant") is False
        assert store.get_event("nonexistent") is None

    def test_cache_invalidation_on_record(self, store: DistributedRevocationStore, secret: bytes) -> None:
        # Cache a negative result
        assert store.is_revoked("grant-123", "grant") is False

        # Record a revocation event (should invalidate cache)
        event = create_revocation_event(
            target_id="grant-123",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            secret=secret,
        )
        store.record_event(event)

        # Should now return True (cache was invalidated)
        assert store.is_revoked("grant-123", "grant") is True

    def test_different_secret_store_fails(self, secret: bytes) -> None:
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            path = f.name
        try:
            store1 = DistributedRevocationStore(db_path=path, secret=secret)
            event = create_revocation_event(
                target_id="grant-123",
                target_type="grant",
                issuer="issuer-1",
                reason="compromised_agent",
                secret=secret,
            )
            store1.record_event(event)
            store1.close()

            # Open with different secret
            store2 = DistributedRevocationStore(db_path=path, secret=b"different-secret")
            # The event signature won't verify with the new secret, but it's already stored
            # is_revoked should still work because we query the stored data
            assert store2.is_revoked("grant-123", "grant") is True
            store2.close()
        finally:
            if os.path.exists(path):
                os.unlink(path)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_cache_max_size_zero(self) -> None:
        cache = RevocationCache(max_size=0)
        cache.set("a", "grant", is_revoked=True)
        # Should not crash, but may not store
        assert cache.size <= 1

    def test_cache_negative_ttl(self) -> None:
        cache = RevocationCache(ttl_seconds=-1)
        cache.set("a", "grant", is_revoked=True)
        entry = cache.get("a", "grant")
        # Negative TTL means immediately expired
        assert entry is None

    def test_store_with_memory_db(self, secret: bytes) -> None:
        store = DistributedRevocationStore(db_path=":memory:", secret=secret)
        event = create_revocation_event(
            target_id="grant-1", target_type="grant", issuer="issuer-1",
            reason="compromised_agent", secret=secret,
        )
        store.record_event(event)
        assert store.is_revoked("grant-1", "grant") is True
        store.close()

    def test_multiple_revocations_same_target(self, store: DistributedRevocationStore, secret: bytes) -> None:
        # Revoke twice with different reasons
        e1 = create_revocation_event(
            target_id="grant-1", target_type="grant", issuer="issuer-1",
            reason="compromised_agent", secret=secret,
        )
        e2 = create_revocation_event(
            target_id="grant-1", target_type="grant", issuer="issuer-2",
            reason="stale_grant", secret=secret,
        )
        store.record_event(e1)
        store.record_event(e2)
        assert store.is_revoked("grant-1", "grant") is True
        events = store.get_events_for_target("grant-1", "grant")
        assert len(events) == 2

    def test_revoke_then_restore_not_supported(self, store: DistributedRevocationStore, secret: bytes) -> None:
        # Once revoked, there is no "unrevoke" in this model
        event = create_revocation_event(
            target_id="grant-1", target_type="grant", issuer="issuer-1",
            reason="compromised_agent", secret=secret,
        )
        store.record_event(event)
        assert store.is_revoked("grant-1", "grant") is True

        # Recording a "restore" event with a different reason doesn't undo
        # This is by design: revocation is append-only
        event2 = create_revocation_event(
            target_id="grant-1", target_type="grant", issuer="issuer-1",
            reason="other", secret=secret,
        )
        store.record_event(event2)
        # Still revoked because at least one confirmed event exists
        assert store.is_revoked("grant-1", "grant") is True

    def test_proof_without_event_fails(self, store: DistributedRevocationStore, secret: bytes) -> None:
        event = create_revocation_event(
            target_id="grant-1", target_type="grant", issuer="issuer-1",
            reason="compromised_agent", secret=secret,
        )
        proof = create_revocation_proof(event=event, verifier="v1", secret=b"s")
        # Event not recorded yet
        with pytest.raises(RevocationProofError):
            store.record_proof(proof)

    def test_verify_event_with_none_secret(self) -> None:
        event = RevocationEvent(
            event_id="e1",
            target_id="t1",
            target_type="grant",
            issuer="issuer-1",
            reason="compromised_agent",
            timestamp="2024-01-01T00:00:00Z",
            signature="",
            metadata={},
            status="confirmed",
        )
        # Should not crash, just return False
        assert verify_revocation_event(event, b"") is False
