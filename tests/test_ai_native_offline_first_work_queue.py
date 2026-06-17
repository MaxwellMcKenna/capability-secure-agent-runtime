"""
Tests for offline_first_work_queue: state transitions, authority checks,
enqueue/reconcile flow, serialization.
"""

import json
import time
import uuid

import pytest

from agent_environment_lab.ai_native.offline_first_work_queue import (
    WorkItemType,
    WorkItemState,
    OfflineWorkItem,
    OfflineWorkQueue,
    InvalidStateTransitionError,
    ItemNotFoundError,
    QueueFullError,
    AuthorizationError,
    enqueue_during_outage,
    _now_iso,
    _generate_id,
)


# ---------------------------------------------------------------------------
# Helper fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def queue():
    """Create an in‑memory queue and clean up after."""
    q = OfflineWorkQueue(db_path=":memory:")
    yield q
    q.close()


@pytest.fixture
def basic_payload():
    return {"data": "test_payload", "value": 42}


# ---------------------------------------------------------------------------
# Construction & serialization
# ---------------------------------------------------------------------------

def test_offline_work_item_defaults():
    item = OfflineWorkItem()
    assert item.item_id.startswith("owi_")
    assert item.item_type == WorkItemType.WORK
    assert item.state == WorkItemState.PENDING
    assert item.retry_count == 0
    assert item.max_retries == 3


def test_offline_work_item_serialization_roundtrip():
    item = OfflineWorkItem(
        item_type=WorkItemType.PROOF,
        sender_id="agent_a",
        recipient_id="agent_b",
        payload={"proof": "data"},
        policy_ref="policy/ref",
        capability_ref="cap/ref",
        proof_refs=["proof/1", "proof/2"],
        metadata={"key": "value"},
    )
    d = item.to_dict()
    restored = OfflineWorkItem.from_dict(d)
    assert restored.item_id == item.item_id
    assert restored.item_type == item.item_type
    assert restored.sender_id == item.sender_id
    assert restored.state == item.state
    assert restored.policy_ref == item.policy_ref
    assert restored.proof_refs == item.proof_refs


# ---------------------------------------------------------------------------
# Queue – basic CRUD
# ---------------------------------------------------------------------------

def test_enqueue_enters_queued_state(queue, basic_payload):
    item = queue.enqueue(
        WorkItemType.WORK,
        sender_id="a", recipient_id="b",
        payload=basic_payload,
    )
    assert item.state == WorkItemState.QUEUED
    fetched = queue.get(item.item_id)
    assert fetched is not None
    assert fetched.state == WorkItemState.QUEUED


def test_enqueue_authorization_fails_for_revocation_without_policy(queue):
    with pytest.raises(AuthorizationError):
        queue.enqueue(WorkItemType.REVOCATION, sender_id="a", recipient_id="b",
                       payload={})


def test_enqueue_authorization_passes_with_capability(queue):
    item = queue.enqueue(
        WorkItemType.SETTLEMENT,
        sender_id="a", recipient_id="b",
        payload={},
        capability_ref="cap/123",
    )
    assert item.state == WorkItemState.QUEUED


def test_enqueue_proof_requires_proof_refs(queue):
    with pytest.raises(AuthorizationError):
        queue.enqueue(WorkItemType.PROOF, sender_id="a", recipient_id="b",
                       payload={})


def test_enqueue_capsule_sync_requires_proof_refs(queue):
    with pytest.raises(AuthorizationError):
        queue.enqueue(WorkItemType.CAPSULE_SYNC, sender_id="a", recipient_id="b",
                       payload={})


def test_queue_size_and_clear(queue):
    queue.enqueue(WorkItemType.WORK, "a", "b", {})
    queue.enqueue(WorkItemType.WORK, "a", "c", {})
    assert queue.queue_size() == 2
    queue.clear()
    assert queue.queue_size() == 0


def test_remove_item(queue):
    item = queue.enqueue(WorkItemType.WORK, "a", "b", {})
    assert queue.remove(item.item_id)
    assert queue.get(item.item_id) is None


def test_list_by_state(queue, basic_payload):
    queue.enqueue(WorkItemType.WORK, "a", "b", basic_payload)
    queue.enqueue(WorkItemType.PROOF, "a", "c", basic_payload,
                  proof_refs=["proof/1"])
    queued = queue.list_items(state=WorkItemState.QUEUED)
    assert len(queued) == 2
    proofs = queue.list_items(item_type=WorkItemType.PROOF)
    assert len(proofs) == 1


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------

def test_valid_transitions(queue, basic_payload):
    item = queue.enqueue(WorkItemType.WORK, "a", "b", basic_payload)
    # QUEUED -> SENT
    item = queue.mark_sent(item.item_id)
    assert item.state == WorkItemState.SENT
    # SENT -> ACKNOWLEDGED
    item = queue.acknowledge(item.item_id)
    assert item.state == WorkItemState.ACKNOWLEDGED


def test_invalid_transition_from_acknowledged(queue, basic_payload):
    item = queue.enqueue(WorkItemType.WORK, "a", "b", basic_payload)
    queue.mark_sent(item.item_id)
    queue.acknowledge(item.item_id)
    with pytest.raises(InvalidStateTransitionError):
        queue.mark_sent(item.item_id)


def test_expire_item(queue, basic_payload):
    item = queue.enqueue(WorkItemType.WORK, "a", "b", basic_payload)
    queue.expire_item(item.item_id)
    expired = queue.get(item.item_id)
    assert expired.state == WorkItemState.EXPIRED


def test_fail_item(queue, basic_payload):
    item = queue.enqueue(WorkItemType.WORK, "a", "b", basic_payload)
    queue.fail_item(item.item_id)
    failed = queue.get(item.item_id)
    assert failed.state == WorkItemState.FAILED


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------

def test_reconcile_online_sends_items(queue, basic_payload):
    sent_list = []
    def send_fn(item):
        sent_list.append(item.item_id)
        return True

    item = queue.enqueue(WorkItemType.WORK, "a", "b", basic_payload)
    changed = queue.reconcile(send_fn=send_fn, online=True)
    # Item should be SENT (and maybe ACKNOWLEDGED if no ack_fn)
    refreshed = queue.get(item.item_id)
    assert refreshed.state == WorkItemState.SENT
    assert item.item_id in sent_list


def test_reconcile_with_ack(queue, basic_payload):
    def send_fn(item):
        return True
    def ack_fn(item):
        return True

    item = queue.enqueue(WorkItemType.WORK, "a", "b", basic_payload)
    queue.reconcile(send_fn=send_fn, ack_fn=ack_fn, online=True)
    refreshed = queue.get(item.item_id)
    assert refreshed.state == WorkItemState.ACKNOWLEDGED


def test_reconcile_offline_does_nothing(queue, basic_payload):
    item = queue.enqueue(WorkItemType.WORK, "a", "b", basic_payload)
    changed = queue.reconcile(send_fn=lambda x: True, online=False)
    assert len(changed) == 0
    assert queue.get(item.item_id).state == WorkItemState.QUEUED


def test_reconcile_handles_expired_deadline(queue):
    from datetime import datetime, timezone, timedelta
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
    item = queue.enqueue(
        WorkItemType.WORK, "a", "b", {},
        deadline=past,
    )
    changed = queue.reconcile(online=True)
    assert any(c.item_id == item.item_id and c.state == WorkItemState.EXPIRED for c in changed)


def test_reconcile_fails_after_max_retries(queue, basic_payload):
    def send_fn(item):
        return False  # always fails

    item = queue.enqueue(WorkItemType.WORK, "a", "b", basic_payload,
                          max_retries=1)
    # First reconcile: send fails, retry count increments to 1
    queue.reconcile(send_fn=send_fn, online=True)
    # After first fail, retry_count should be 1
    refreshed = queue.get(item.item_id)
    assert refreshed.retry_count == 1
    # State is still SENT (since we mark SENT before calling send_fn)
    # Actually we mark SENT first, then call send_fn. So after 1 fail, state=SENT, retry=1.
    # Next reconcile: send fails again -> fail_item because max_retries exceeded
    queue.reconcile(send_fn=send_fn, online=True)
    refreshed2 = queue.get(item.item_id)
    assert refreshed2.state == WorkItemState.FAILED


# ---------------------------------------------------------------------------
# enqueue_during_outage convenience function
# ---------------------------------------------------------------------------

def test_enqueue_during_outage_online_sends(queue, basic_payload):
    sent_items = []
    def send_fn(item):
        sent_items.append(item)
        return True

    result = enqueue_during_outage(
        queue,
        WorkItemType.WORK,
        "a", "b",
        basic_payload,
        is_online=True,
        send_fn=send_fn,
    )
    assert result is None  # not enqueued
    assert len(sent_items) == 1
    assert sent_items[0].state == WorkItemState.SENT


def test_enqueue_during_outage_offline_enqueues(queue, basic_payload):
    result = enqueue_during_outage(
        queue,
        WorkItemType.WORK,
        "a", "b",
        basic_payload,
        is_online=False,
        send_fn=None,
    )
    assert result is not None
    assert result.state == WorkItemState.QUEUED
    assert queue.get(result.item_id) is not None


# ---------------------------------------------------------------------------
# Queue full
# ---------------------------------------------------------------------------

def test_queue_full_raises():
    q = OfflineWorkQueue(":memory:", max_items=2)
    try:
        q.enqueue(WorkItemType.WORK, "a", "b", {})
        q.enqueue(WorkItemType.WORK, "a", "c", {})
        with pytest.raises(QueueFullError):
            q.enqueue(WorkItemType.WORK, "a", "d", {})
    finally:
        q.close()


# ---------------------------------------------------------------------------
# Edge: duplicate item_id
# ---------------------------------------------------------------------------

def test_duplicate_item_id_rejected(queue):
    custom_id = f"owi_{uuid.uuid4().hex[:12]}"
    queue.enqueue(WorkItemType.WORK, "a", "b", {}, item_id=custom_id)
    with pytest.raises(Exception):  # sqlite3.IntegrityError
        queue.enqueue(WorkItemType.WORK, "a", "b", {}, item_id=custom_id)
