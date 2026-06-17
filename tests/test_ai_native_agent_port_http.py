"""
Tests for HTTP Agent Port server and client.
"""

import json
import time
import unittest
from src.agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport, SignedEnvelope
from src.agent_environment_lab.ai_native.agent_port_http import AgentPortHTTPServer, AgentPortHTTPClient


class TestAgentPortHTTP(unittest.TestCase):
    """Test HTTP Agent Port server and client."""

    def setUp(self):
        self.server = AgentPortHTTPServer(host="127.0.0.1", port=0)
        self.server.start()
        self.client = AgentPortHTTPClient(self.server.server_url)

    def tearDown(self):
        self.server.stop()

    def test_health(self):
        result = self.client.health()
        self.assertTrue(result.get("ok"))

    def test_register_two_agents(self):
        result1 = self.client.register_agent("agent_a", "secret_a")
        self.assertTrue(result1.get("ok"))
        self.assertEqual(result1.get("agent_id"), "agent_a")

        result2 = self.client.register_agent("agent_b", "secret_b")
        self.assertTrue(result2.get("ok"))
        self.assertEqual(result2.get("agent_id"), "agent_b")

    def test_send_and_receive_contract_proposed(self):
        # Register agents
        self.client.register_agent("alice", "alice_secret")
        self.client.register_agent("bob", "bob_secret")

        # Send contract.proposed from alice to bob
        payload = {"contract_id": "ct-001", "terms": "deliver X by Y"}
        send_result = self.client.send(
            sender_id="alice",
            recipient_id="bob",
            message_type="contract.proposed",
            payload=payload,
        )
        self.assertTrue(send_result.get("ok"))
        envelope_data = send_result.get("envelope")
        self.assertIsNotNone(envelope_data)
        self.assertEqual(envelope_data["sender_id"], "alice")
        self.assertEqual(envelope_data["recipient_id"], "bob")
        self.assertEqual(envelope_data["message_type"], "contract.proposed")

        # Receive verified envelopes for bob
        receive_result = self.client.receive("bob")
        self.assertIn("envelopes", receive_result)
        envelopes = receive_result["envelopes"]
        self.assertEqual(len(envelopes), 1)
        env = envelopes[0]
        self.assertEqual(env["sender_id"], "alice")
        self.assertEqual(env["recipient_id"], "bob")
        self.assertEqual(env["message_type"], "contract.proposed")
        self.assertEqual(env["payload"], payload)

    def test_unknown_agent_fails_cleanly(self):
        # Try to send from unregistered agent
        result = self.client.send(
            sender_id="unknown",
            recipient_id="bob",
            message_type="contract.proposed",
            payload={},
        )
        self.assertIn("error", result)

    def test_receive_empty_for_unregistered_agent(self):
        # Receive for unregistered agent should return empty list
        result = self.client.receive("nonexistent")
        self.assertIn("envelopes", result)
        self.assertEqual(result["envelopes"], [])

    def test_signature_verification(self):
        """Test that only properly signed envelopes are returned."""
        # Register agents
        self.client.register_agent("alice", "alice_secret")
        self.client.register_agent("bob", "bob_secret")

        # Send a message via the client (properly signed)
        payload = {"msg": "hello"}
        self.client.send(
            sender_id="alice",
            recipient_id="bob",
            message_type="contract.proposed",
            payload=payload,
        )

        # Manually inject a tampered envelope into the transport
        tampered = SignedEnvelope(
            envelope_id="tampered-001",
            sender_id="alice",
            recipient_id="bob",
            message_type="contract.proposed",
            payload={"msg": "tampered"},
            ts="2024-01-01T00:00:00.000Z",
            signature="invalid_signature",
        )
        # Access the underlying transport directly
        transport = self.server.agent_port._transport
        transport._mailboxes.setdefault("bob", []).append(tampered)

        # Receive should only return the valid envelope
        receive_result = self.client.receive("bob")
        envelopes = receive_result["envelopes"]
        self.assertEqual(len(envelopes), 1)
        self.assertEqual(envelopes[0]["payload"], payload)


if __name__ == "__main__":
    unittest.main()
