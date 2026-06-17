"""
Tests for the async agent mailbox.
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native.async_agent_mailbox import (
    AsyncAgentMailbox,
    MailboxMessage,
    MailboxEvent,
    MailboxError,
    InvalidMessageTypeError,
    InvalidStatusTransitionError,
    MessageNotFoundError,
    AuthorityDeniedError,
    DuplicateMessageError,
    create_intent_offer,
    create_proof_delivery,
    create_receipt,
)


class TestAsyncAgentMailbox(unittest.TestCase):
    def setUp(self):
        self.mailbox = AsyncAgentMailbox(":memory:")

    def tearDown(self):
        self.mailbox.close()

    # ------------------------------------------------------------------
    # Enqueue
    # ------------------------------------------------------------------

    def test_enqueue_success(self):
        msg = self.mailbox.enqueue(
            msg_type="intent_offer",
            sender_id="agent1",
            recipient_id="agent2",
            payload={"intent_id": "ai://intent/123"},
        )
        self.assertEqual(msg.status, "pending")
        self.assertEqual(msg.msg_type, "intent_offer")
        self.assertEqual(msg.sender_id, "agent1")
        self.assertIsNotNone(msg.message_id)
        events = self.mailbox.events(msg.message_id)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].to_status, "pending")

    def test_enqueue_invalid_type(self):
        with self.assertRaises(InvalidMessageTypeError):
            self.mailbox.enqueue(
                msg_type="invalid_type",
                sender_id="agent1",
                recipient_id="agent2",
                payload={},
            )

    def test_enqueue_duplicate_id(self):
        mid = "msg-001"
        self.mailbox.enqueue(
            msg_type="proof",
            sender_id="agent1",
            recipient_id="agent2",
            payload={},
            message_id=mid,
        )
        with self.assertRaises(DuplicateMessageError):
            self.mailbox.enqueue(
                msg_type="proof",
                sender_id="agent1",
                recipient_id="agent2",
                payload={},
                message_id=mid,
            )

    def test_enqueue_with_authority(self):
        msg = self.mailbox.enqueue(
            msg_type="revocation",
            sender_id="agent1",
            recipient_id="agent2",
            payload={"revoked": "ai://intent/99"},
            required_authority="cap_token_42",
        )
        self.assertEqual(msg.required_authority, "cap_token_42")

    # ------------------------------------------------------------------
    # Dequeue
    # ------------------------------------------------------------------

    def test_dequeue_success(self):
        msg = self.mailbox.enqueue(
            msg_type="receipt",
            sender_id="agent1",
            recipient_id="agent2",
            payload={"amount": 10},
        )
        dmsg = self.mailbox.dequeue(msg.message_id)
        self.assertEqual(dmsg.status, "delivered")
        events = self.mailbox.events(msg.message_id)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[1].to_status, "delivered")

    def test_dequeue_requires_authority(self):
        msg = self.mailbox.enqueue(
            msg_type="proof",
            sender_id="agent1",
            recipient_id="agent2",
            payload={},
            required_authority="token-123",
        )
        # Without token
        with self.assertRaises(AuthorityDeniedError):
            self.mailbox.dequeue(msg.message_id)
        # With correct token
        dmsg = self.mailbox.dequeue(msg.message_id, authority_token="token-123")
        self.assertEqual(dmsg.status, "delivered")

    def test_dequeue_wrong_status(self):
        msg = self.mailbox.enqueue(
            msg_type="intent_offer",
            sender_id="agent1",
            recipient_id="agent2",
            payload={},
        )
        self.mailbox.dequeue(msg.message_id)
        # Already delivered, can't dequeue again
        with self.assertRaises(InvalidStatusTransitionError):
            self.mailbox.dequeue(msg.message_id)

    # ------------------------------------------------------------------
    # Acknowledge, reject, process, expire
    # ------------------------------------------------------------------

    def test_acknowledge(self):
        msg = self.mailbox.enqueue(
            msg_type="dispute",
            sender_id="agent1",
            recipient_id="agent2",
            payload={"claim": "unpaid"},
        )
        self.mailbox.dequeue(msg.message_id)
        ack = self.mailbox.acknowledge(msg.message_id)
        self.assertEqual(ack.status, "acknowledged")

    def test_reject_from_pending(self):
        msg = self.mailbox.enqueue(
            msg_type="intent_offer",
            sender_id="agent1",
            recipient_id="agent2",
            payload={},
        )
        rej = self.mailbox.reject(msg.message_id, reason="spam")
        self.assertEqual(rej.status, "rejected")

    def test_process(self):
        msg = self.mailbox.enqueue(
            msg_type="callback",
            sender_id="agent1",
            recipient_id="agent2",
            payload={},
        )
        self.mailbox.dequeue(msg.message_id)
        proc = self.mailbox.process(msg.message_id)
        self.assertEqual(proc.status, "processed")

    def test_expire(self):
        msg = self.mailbox.enqueue(
            msg_type="intent_offer",
            sender_id="agent1",
            recipient_id="agent2",
            payload={},
        )
        exp = self.mailbox.expire(msg.message_id)
        self.assertEqual(exp.status, "expired")

    def test_invalid_transition_raises(self):
        msg = self.mailbox.enqueue(
            msg_type="receipt",
            sender_id="agent1",
            recipient_id="agent2",
            payload={},
        )
        # directly deliver a non-pending message
        msg = self.mailbox.dequeue(msg.message_id)  # now delivered
        with self.assertRaises(InvalidStatusTransitionError):
            self.mailbox.dequeue(msg.message_id)
        # try to go from rejected to delivered
        r = self.mailbox.reject(msg.message_id, "nope")
        with self.assertRaises(InvalidStatusTransitionError):
            self.mailbox.dequeue(r.message_id)

    # ------------------------------------------------------------------
    # Message not found
    # ------------------------------------------------------------------

    def test_message_not_found(self):
        with self.assertRaises(MessageNotFoundError):
            self.mailbox.require("nonexistent")

    # ------------------------------------------------------------------
    # Listing
    # ------------------------------------------------------------------

    def test_list_filters(self):
        m1 = self.mailbox.enqueue("intent_offer", "a", "r1", {})
        m2 = self.mailbox.enqueue("proof", "a", "r1", {})
        self.mailbox.enqueue("receipt", "a", "r2", {})
        self.mailbox.dequeue(m1.message_id)

        r1_pending = self.mailbox.list(recipient_id="r1", status="pending")
        self.assertEqual(len(r1_pending), 1)
        self.assertEqual(r1_pending[0].msg_type, "proof")

        r1_all = self.mailbox.list(recipient_id="r1")
        self.assertEqual(len(r1_all), 2)

        proofs = self.mailbox.list(msg_type="proof")
        self.assertEqual(len(proofs), 1)

    # ------------------------------------------------------------------
    # Factory helpers
    # ------------------------------------------------------------------

    def test_factory_intent_offer(self):
        msg = create_intent_offer(
            self.mailbox,
            sender_id="s",
            recipient_id="r",
            intent_data={"goal": "test"},
            required_authority="cap_1",
        )
        self.assertEqual(msg.msg_type, "intent_offer")
        self.assertEqual(msg.required_authority, "cap_1")

    def test_factory_proof_delivery(self):
        msg = create_proof_delivery(
            self.mailbox, "s", "r", {"hash": "abc"}, metadata={"key": "value"}
        )
        self.assertEqual(msg.msg_type, "proof")
        self.assertEqual(msg.metadata["key"], "value")

    def test_factory_receipt(self):
        msg = create_receipt(self.mailbox, "s", "r", {"amount": 5})
        self.assertEqual(msg.msg_type, "receipt")

    # ------------------------------------------------------------------
    # Serialization / export
    # ------------------------------------------------------------------

    def test_export_message(self):
        msg = self.mailbox.enqueue(
            msg_type="proof",
            sender_id="s",
            recipient_id="r",
            payload={"claim": "done"},
        )
        self.mailbox.dequeue(msg.message_id)
        self.mailbox.acknowledge(msg.message_id)
        data = self.mailbox.export_message(msg.message_id)
        self.assertEqual(data["schema_version"], "1.0.0")
        self.assertEqual(data["message"]["msg_type"], "proof")
        self.assertEqual(data["message"]["status"], "acknowledged")
        self.assertEqual(len(data["events"]), 3)  # pending, delivered, acknowledged

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_enqueue_empty_authority(self):
        """Empty authority string is allowed (no restriction)."""
        msg = self.mailbox.enqueue(
            msg_type="callback",
            sender_id="a",
            recipient_id="b",
            payload={},
            required_authority="",
        )
        self.assertEqual(msg.required_authority, "")
        # Dequeue without token should succeed
        d = self.mailbox.dequeue(msg.message_id)
        self.assertEqual(d.status, "delivered")

    def test_metadata_roundtrip(self):
        meta = {"seq": 7, "tags": ["urgent"]}
        msg = self.mailbox.enqueue(
            msg_type="dispute", sender_id="a", recipient_id="b",
            payload={"issue": 1}, metadata=meta,
        )
        got = self.mailbox.get(msg.message_id)
        self.assertEqual(got.metadata, meta)


if __name__ == "__main__":
    unittest.main()
