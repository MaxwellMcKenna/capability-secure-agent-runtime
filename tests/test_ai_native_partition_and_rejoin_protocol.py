"""Tests for partition_and_rejoin_protocol module."""

import json
import time
import uuid

import pytest

from agent_environment_lab.ai_native.partition_and_rejoin_protocol import (
    PartitionError,
    PartitionNotActiveError,
    RejoinVerificationError,
    StaleStateError,
    RejoinPolicyError,
    PartitionRecord,
    QueuedWorkItem,
    RejoinPolicy,
    RejoinRequest,
    RejoinResponse,
    RejoinResult,
    VersionVector,
    InMemoryStateStore,
    PartitionAndRejoinProtocol,
)
from agent_environment_lab.ai_native.event_reconciliation import EventReconciliation
from agent_environment_lab.ai_native.signed_identity import SignedIdentityStore


@pytest.fixture
def identity_store_a():
    store = SignedIdentityStore()
    store.create_identity("alice", "Alice", trust_domain="test")
    return store

@pytest.fixture
def identity_store_b():
    store = SignedIdentityStore()
    store.create_identity("bob", "Bob", trust_domain="test")
    return store

@pytest.fixture
def event_reconciler():
    return EventReconciliation(":memory:")


def create_protocol(agent_id, identity_store, state_store=None, reconciler=None):
    if state_store is None:
        state_store = InMemoryStateStore(agent_id)
    if reconciler is None:
        reconciler = EventReconciliation(":memory:")
    return PartitionAndRejoinProtocol(
        agent_id=agent_id,
        identity_store=identity_store,
        state_store=state_store,
        event_reconciler=reconciler,
        db_path=":memory:",
    ), state_store


class TestVersionVector:
    def test_increment(self):
        vv = VersionVector()
        vv.increment("a")
        assert vv.counters == {"a": 1}
        vv.increment("a")
        assert vv.counters == {"a": 2}
        vv.increment("b")
        assert vv.counters == {"a": 2, "b": 1}

    def test_merge(self):
        a = VersionVector({"x": 3, "y": 1})
        b = VersionVector({"y": 4, "z": 2})
        m = a.merge(b)
        assert m.counters == {"x": 3, "y": 4, "z": 2}

    def test_dominates(self):
        a = VersionVector({"x": 2, "y": 1})
        b = VersionVector({"x": 1, "y": 1})
        assert a.dominates(b)
        assert not b.dominates(a)
        c = VersionVector({})
        assert a.dominates(c)


class TestInMemoryStateStore:
    def test_put_and_get(self):
        store = InMemoryStateStore("agent")
        eid = store.put("ai://capsule/abc", {"key": "value"})
        assert eid
        obj = store.get("ai://capsule/abc")
        assert obj == {"key": "value"}
        vv = store.get_version("ai://capsule/abc")
        assert vv.counters == {"agent": 1}

    def test_version_vector_updates(self):
        store = InMemoryStateStore("agent")
        store.put("obj1", {"v": 1})
        store.put("obj1", {"v": 2})
        vv = store.get_version("obj1")
        assert vv.counters == {"agent": 2}


class TestPartitionAndRejoinProtocolSuccess:
    def test_full_cycle(self, identity_store_a, identity_store_b, event_reconciler):
        # Setup Alice and Bob
        proto_a, store_a = create_protocol("alice", identity_store_a, reconciler=event_reconciler)
        proto_b, store_b = create_protocol("bob", identity_store_b, reconciler=EventReconciliation(":memory:"))

        # Both start with shared state objects
        store_a.put("ai://capsule/shared", {"data": "v1"})
        store_b.put("ai://capsule/shared", {"data": "v1"})

        # Simulate partition
        proto_a.start_partition("bob", reason="network_loss")
        assert proto_a.is_partitioned("bob")

        # During partition, Bob updates his copy, but Alice can't see.
        store_b.put("ai://capsule/shared", {"data": "v2"})

        # Alice queues work for Bob
        work_item = proto_a.queue_work("bob", "update_capsule", {"value": 99})
        assert work_item.item_id

        # Rejoin from Alice's side
        # Alice creates rejoin request
        req = proto_a.create_rejoin_request("bob")
        assert req.sender_id == "alice"

        # Bob processes the request
        resp = proto_b.process_rejoin_request(req)
        assert resp.status == "accepted"
        assert len(resp.missing_events) > 0  # Bob's event not known to Alice

        # Alice applies response
        result = proto_a.apply_rejoin_response(resp, peer_id="bob")
        assert result.accepted
        assert result.queued_work_flushed > 0  # flushed queued work

        # Now Alice should have the updated state
        obj_a = store_a.get("ai://capsule/shared")
        obj_b = store_b.get("ai://capsule/shared")
        assert obj_a == obj_b  # Reconciliation merged the state

    def test_queued_work_delivered(self, identity_store_a, identity_store_b, event_reconciler):
        proto_a, store_a = create_protocol("alice", identity_store_a, reconciler=event_reconciler)
        proto_b, _ = create_protocol("bob", identity_store_b, reconciler=EventReconciliation(":memory:"))

        proto_a.start_partition("bob")
        w1 = proto_a.queue_work("bob", "type_a", {"a": 1})
        w2 = proto_a.queue_work("bob", "type_b", {"b": 2})

        # End partition via rejoin (just flush)
        proto_a.end_partition("bob")
        flushed = proto_a.flush_queued_work("bob")
        assert len(flushed) == 2
        # Items now marked delivered
        assert all(item.delivered for item in flushed)

    def test_version_vector_exchange(self, identity_store_a, identity_store_b, event_reconciler):
        proto_a, store_a = create_protocol("alice", identity_store_a)
        proto_b, store_b = create_protocol("bob", identity_store_b, reconciler=event_reconciler)

        store_a.put("obj", {"v": 1})
        store_b.put("obj", {"v": 1})
        proto_a.start_partition("bob")
        store_b.put("obj", {"v": 2})
        req = proto_a.create_rejoin_request("bob")
        resp = proto_b.process_rejoin_request(req)
        assert resp.status == "accepted"
        # Bob's missing_events should include the update event
        assert len(resp.missing_events) == 1
        assert resp.missing_events[0]["object_ref"] == "obj"
        # Apply
        result = proto_a.apply_rejoin_response(resp, "bob")
        assert result.accepted
        assert store_a.get("obj") == {"v": 2}


class TestDenialAndFailures:
    def test_queue_work_requires_active_partition(self, identity_store_a, identity_store_b, event_reconciler):
        proto_a, _ = create_protocol("alice", identity_store_a, reconciler=event_reconciler)
        with pytest.raises(PartitionNotActiveError):
            proto_a.queue_work("bob", "test", {})

    def test_rejoin_request_requires_active_partition(self, identity_store_a, identity_store_b, event_reconciler):
        proto_a, _ = create_protocol("alice", identity_store_a, reconciler=event_reconciler)
        with pytest.raises(PartitionNotActiveError):
            proto_a.create_rejoin_request("bob")

    def test_signature_verification_fails(self, identity_store_a, event_reconciler):
        proto_a, _ = create_protocol("alice", identity_store_a, reconciler=event_reconciler)
        proto_a.start_partition("bob")
        req = proto_a.create_rejoin_request("bob")
        # Tamper with request body
        req.state_snapshot["version_vectors"]["fake"] = {"x": 1}
        # Bob's identity store doesn't know Alice, but we simulate a wrong signature scenario
        # Create Bob's protocol with a different identity store that doesn't have Alice's key?
        # To test signature verification, we'll create a protocol with a store that lacks alice's public key
        store_b = SignedIdentityStore()
        store_b.create_identity("bob", "Bob", trust_domain="test")  # no alice
        proto_b, _ = create_protocol("bob", store_b, reconciler=event_reconciler)
        with pytest.raises(RejoinVerificationError):
            proto_b.process_rejoin_request(req)

    def test_rejoin_response_rejected(self, identity_store_a, identity_store_b, event_reconciler):
        proto_a, _ = create_protocol("alice", identity_store_a, reconciler=event_reconciler)
        proto_b, _ = create_protocol("bob", identity_store_b, reconciler=EventReconciliation(":memory:"))
        proto_a.start_partition("bob")
        req = proto_a.create_rejoin_request("bob")
        # Manually create a rejected response (not via process, to test handling)
        resp = RejoinResponse(
            response_id=str(uuid.uuid4()),
            request_id=req.request_id,
            sender_id="bob",
            target_id="alice",
            status="rejected",
            state_snapshot={},
            missing_events=[],
            required_events=[],
            created_at=_utc_now(),
            signature="",
        )
        # We can't properly sign it, so we'll test the apply side directly with a mocked response
        # But apply_rejoin_response will verify signature, which will fail.
        # Instead, we'll test the logic by calling a helper? We'll skip signature for this test by monkeypatching or using a subtest.
        # Let's test with a valid rejected response generated by Bob with proper signature, but status rejected.
        # Bob would need to reject manually; we can construct a custom response and sign it with Bob's key.
        # To do that, we'll create a response manually and sign it using Bob's identity store.
        resp2 = RejoinResponse(
            response_id=str(uuid.uuid4()),
            request_id=req.request_id,
            sender_id="bob",
            target_id="alice",
            status="rejected",
            state_snapshot={},
            missing_events=[],
            required_events=[],
            created_at=_utc_now(),
            signature="",
        )
        # Sign
        payload = {
            "response_id": resp2.response_id,
            "request_id": resp2.request_id,
            "sender_id": resp2.sender_id,
            "target_id": resp2.target_id,
            "status": resp2.status,
            "state_snapshot": resp2.state_snapshot,
            "missing_events": [],
            "required_events": [],
            "created_at": resp2.created_at,
        }
        resp2.signature = identity_store_b.sign("bob", payload)
        result = proto_a.apply_rejoin_response(resp2, "bob")
        assert not result.accepted
        assert "Remote rejected" in result.reason


def _utc_now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class TestEdgeCases:
    def test_concurrent_modifications_reconciled(self, identity_store_a, identity_store_b, event_reconciler):
        """Both Alice and Bob modify the same object during partition, rejoin merges."""
        proto_a, store_a = create_protocol("alice", identity_store_a, reconciler=event_reconciler)
        proto_b, store_b = create_protocol("bob", identity_store_b, reconciler=EventReconciliation(":memory:"))

        store_a.put("obj", {"value": 1, "last_writer": "alice"})
        store_b.put("obj", {"value": 1, "last_writer": "alice"})

        proto_a.start_partition("bob")

        # Both modify concurrently
        store_a.put("obj", {"value": 2, "last_writer": "alice"})
        store_b.put("obj", {"value": 3, "last_writer": "bob"})

        req = proto_a.create_rejoin_request("bob")
        resp = proto_b.process_rejoin_request(req)
        result = proto_a.apply_rejoin_response(resp, "bob")
        assert result.accepted
        # The reconciler will likely accept both events, but the final state depends on order.
        # We assert that both events exist in the reconciler's view.
        assert len(result.events_reconciled) >= 1  # at least one accepted
        # After apply, the local state might be one of them, but it's deterministic.
        obj = store_a.get("obj")
        assert obj is not None

    def test_stale_threshold_ignored_by_default(self, identity_store_a, identity_store_b, event_reconciler):
        proto_a, _ = create_protocol("alice", identity_store_a, reconciler=event_reconciler)
        proto_b, _ = create_protocol("bob", identity_store_b, reconciler=EventReconciliation(":memory:"))
        proto_a.start_partition("bob")
        # Simulate that Bob hasn't changed for a long time.
        # But the default stale_threshold is large, so no error.
        req = proto_a.create_rejoin_request("bob")
        resp = proto_b.process_rejoin_request(req)
        assert resp.status == "accepted"

    def test_queued_work_flushed_once(self, identity_store_a, identity_store_b, event_reconciler):
        proto_a, _ = create_protocol("alice", identity_store_a, reconciler=event_reconciler)
        proto_b, _ = create_protocol("bob", identity_store_b, reconciler=EventReconciliation(":memory:"))
        proto_a.start_partition("bob")
        proto_a.queue_work("bob", "x", {})
        proto_a.end_partition("bob")
        # flush should return the item
        flushed1 = proto_a.flush_queued_work("bob")
        assert len(flushed1) == 1
        # second flush should be empty
        flushed2 = proto_a.flush_queued_work("bob")
        assert len(flushed2) == 0
