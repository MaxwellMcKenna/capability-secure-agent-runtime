"""
Tests for Agent Port v0.
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native.agent_port import (
    AgentPort,
    AgentPortMessage,
    InProcessAgentTransport,
    SignedEnvelope,
)


class TestSignedEnvelope(unittest.TestCase):
    def test_to_dict_from_dict_roundtrip(self) -> None:
        env = SignedEnvelope(
            envelope_id="e1",
            sender_id="alice",
            recipient_id="bob",
            message_type="test",
            payload={"key": "value"},
            ts="2025-01-01T00:00:00.000000Z",
            signature="sig123",
        )
        d = env.to_dict()
        env2 = SignedEnvelope.from_dict(d)
        self.assertEqual(env, env2)


class TestInProcessAgentTransport(unittest.TestCase):
    def setUp(self) -> None:
        self.transport = InProcessAgentTransport()

    def test_send_and_receive(self) -> None:
        env = SignedEnvelope(
            envelope_id="e1",
            sender_id="alice",
            recipient_id="bob",
            message_type="test",
            payload={},
            ts="2025-01-01T00:00:00.000000Z",
        )
        self.transport.send(env)
        received = self.transport.receive("bob")
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0].envelope_id, "e1")

    def test_receive_empty(self) -> None:
        self.assertEqual(self.transport.receive("unknown"), [])

    def test_clear(self) -> None:
        env = SignedEnvelope(
            envelope_id="e1",
            sender_id="alice",
            recipient_id="bob",
            message_type="test",
            payload={},
            ts="2025-01-01T00:00:00.000000Z",
        )
        self.transport.send(env)
        self.transport.clear("bob")
        self.assertEqual(self.transport.receive("bob"), [])


class TestAgentPort(unittest.TestCase):
    def setUp(self) -> None:
        self.port = AgentPort()
        self.port.register_agent("alice", b"alice-secret-32bytes!")
        self.port.register_agent("bob", b"bob-secret-32bytes!!!!!")

    def test_register_agent_requires_non_empty_secret(self) -> None:
        with self.assertRaises(ValueError):
            self.port.register_agent("eve", b"")

    def test_send_and_receive(self) -> None:
        env = self.port.send("alice", "bob", "test.message", {"hello": "world"})
        self.assertEqual(env.sender_id, "alice")
        self.assertEqual(env.recipient_id, "bob")
        self.assertEqual(env.message_type, "test.message")
        self.assertEqual(env.payload, {"hello": "world"})
        self.assertTrue(len(env.signature) > 0)

        received = self.port.receive("bob")
        self.assertEqual(len(received), 1)
        self.assertEqual(received[0].envelope_id, env.envelope_id)

    def test_verify_valid_signature(self) -> None:
        env = self.port.send("alice", "bob", "test", {"a": 1})
        self.assertTrue(self.port.verify(env))

    def test_verify_tampered_payload(self) -> None:
        env = self.port.send("alice", "bob", "test", {"a": 1})
        env.payload = {"a": 999}
        self.assertFalse(self.port.verify(env))

    def test_verify_tampered_sender(self) -> None:
        env = self.port.send("alice", "bob", "test", {"a": 1})
        env.sender_id = "eve"
        self.assertFalse(self.port.verify(env))

    def test_verify_tampered_recipient(self) -> None:
        env = self.port.send("alice", "bob", "test", {"a": 1})
        env.recipient_id = "eve"
        self.assertFalse(self.port.verify(env))

    def test_verify_tampered_signature(self) -> None:
        env = self.port.send("alice", "bob", "test", {"a": 1})
        env.signature = "deadbeef"
        self.assertFalse(self.port.verify(env))

    def test_verify_unregistered_sender(self) -> None:
        env = SignedEnvelope(
            envelope_id="e1",
            sender_id="unknown",
            recipient_id="bob",
            message_type="test",
            payload={},
            ts="2025-01-01T00:00:00.000000Z",
            signature="sig",
        )
        self.assertFalse(self.port.verify(env))

    def test_send_unregistered_sender_raises(self) -> None:
        with self.assertRaises(KeyError):
            self.port.send("unknown", "bob", "test", {})

    def test_receive_verified_only_valid(self) -> None:
        # Send a valid message
        env1 = self.port.send("alice", "bob", "test", {"valid": True})
        # Manually inject a tampered envelope into transport
        tampered = SignedEnvelope(
            envelope_id="tampered",
            sender_id="alice",
            recipient_id="bob",
            message_type="test",
            payload={"tampered": True},
            ts="2025-01-01T00:00:00.000000Z",
            signature="bad",
        )
        self.port._transport.send(tampered)

        # receive_verified should only return the valid one
        valid = self.port.receive_verified("bob")
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0].envelope_id, env1.envelope_id)

    def test_message_helpers(self) -> None:
        self.assertEqual(AgentPortMessage.CONTRACT_PROPOSED, "contract.proposed")
        self.assertEqual(AgentPortMessage.CONTRACT_ACCEPTED, "contract.accepted")
        self.assertEqual(AgentPortMessage.PROOF_SUBMITTED, "proof.submitted")
        self.assertEqual(AgentPortMessage.CAPSULE_TRANSFERRED, "capsule.transferred")

    def test_send_contract_proposed(self) -> None:
        env = self.port.send(
            "alice", "bob",
            AgentPortMessage.CONTRACT_PROPOSED,
            {"contract_id": "c1", "task": "compute"},
        )
        self.assertEqual(env.message_type, "contract.proposed")
        self.assertTrue(self.port.verify(env))

    def test_send_proof_submitted(self) -> None:
        env = self.port.send(
            "alice", "bob",
            AgentPortMessage.PROOF_SUBMITTED,
            {"contract_id": "c1", "result": "ok"},
        )
        self.assertEqual(env.message_type, "proof.submitted")
        self.assertTrue(self.port.verify(env))

    def test_send_capsule_transferred(self) -> None:
        env = self.port.send(
            "alice", "bob",
            AgentPortMessage.CAPSULE_TRANSFERRED,
            {"capsule_id": "sc1"},
        )
        self.assertEqual(env.message_type, "capsule.transferred")
        self.assertTrue(self.port.verify(env))

    def test_multiple_messages(self) -> None:
        env1 = self.port.send("alice", "bob", "msg1", {"seq": 1})
        env2 = self.port.send("alice", "bob", "msg2", {"seq": 2})
        env3 = self.port.send("bob", "alice", "msg3", {"seq": 3})

        bob_msgs = self.port.receive("bob")
        self.assertEqual(len(bob_msgs), 2)

        alice_msgs = self.port.receive("alice")
        self.assertEqual(len(alice_msgs), 1)

        self.assertTrue(self.port.verify(env1))
        self.assertTrue(self.port.verify(env2))
        self.assertTrue(self.port.verify(env3))


if __name__ == "__main__":
    unittest.main()
