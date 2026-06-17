"""Tests for peer discovery and agent cards."""

import json
import os
import tempfile
import unittest

from src.agent_environment_lab.ai_native.peer_discovery import (
    AgentCard,
    PeerRegistry,
    create_card,
    verify_card,
    card_to_dict,
    card_from_dict,
)


class TestAgentCardSigning(unittest.TestCase):
    """Test HMAC signing and verification of agent cards."""

    def test_sign_and_verify(self):
        card = create_card(
            agent_id="agent-001",
            display_name="Test Agent",
            endpoint="http://localhost:9000",
            capabilities=["compute", "storage"],
            public_metadata={"version": "1.0"},
        )
        self.assertTrue(verify_card(card))
        self.assertIsNotNone(card.signature)
        self.assertNotEqual(card.signature, "")

    def test_tampered_card_fails_verification(self):
        card = create_card(
            agent_id="agent-002",
            display_name="Tamper Test",
            endpoint="http://localhost:9001",
        )
        card.display_name = "Tampered"
        self.assertFalse(verify_card(card))

    def test_wrong_secret_fails_verification(self):
        card = create_card(
            agent_id="agent-003",
            display_name="Secret Test",
            endpoint="http://localhost:9002",
            secret=b"correct-secret",
        )
        self.assertFalse(verify_card(card, secret=b"wrong-secret"))

    def test_card_to_dict_roundtrip(self):
        card = create_card(
            agent_id="agent-004",
            display_name="Roundtrip",
            endpoint="http://localhost:9003",
            capabilities=["ai"],
        )
        d = card_to_dict(card)
        self.assertEqual(d["agent_id"], "agent-004")
        self.assertIn("signature", d)
        restored = card_from_dict(d)
        self.assertEqual(restored.agent_id, card.agent_id)
        self.assertEqual(restored.signature, card.signature)
        self.assertTrue(verify_card(restored))


class TestPeerRegistry(unittest.TestCase):
    """Test SQLite-backed PeerRegistry."""

    def setUp(self):
        self._tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
        self._db_path = self._tmp.name
        self._tmp.close()
        self.registry = PeerRegistry(self._db_path)

    def tearDown(self):
        self.registry.close()
        if os.path.exists(self._db_path):
            os.unlink(self._db_path)

    def test_publish_and_list(self):
        card = create_card(
            agent_id="agent-010",
            display_name="List Test",
            endpoint="http://localhost:9010",
        )
        self.registry.publish_card(card)
        cards = self.registry.list_cards()
        self.assertEqual(len(cards), 1)
        self.assertEqual(cards[0].agent_id, "agent-010")

    def test_import_card_valid(self):
        card = create_card(
            agent_id="agent-011",
            display_name="Import Test",
            endpoint="http://localhost:9011",
        )
        result = self.registry.import_card(card)
        self.assertTrue(result)
        self.assertIsNotNone(self.registry.get_card("agent-011"))

    def test_import_card_invalid_signature(self):
        card = create_card(
            agent_id="agent-012",
            display_name="Bad Import",
            endpoint="http://localhost:9012",
        )
        card.signature = "deadbeef"
        result = self.registry.import_card(card)
        self.assertFalse(result)
        self.assertIsNone(self.registry.get_card("agent-012"))

    def test_publish_invalid_signature_raises(self):
        card = create_card(
            agent_id="agent-013",
            display_name="Bad Publish",
            endpoint="http://localhost:9013",
        )
        card.signature = "invalid"
        with self.assertRaises(ValueError):
            self.registry.publish_card(card)

    def test_find_by_capability(self):
        card1 = create_card(
            agent_id="agent-020",
            display_name="Cap A",
            endpoint="http://localhost:9020",
            capabilities=["compute", "storage"],
        )
        card2 = create_card(
            agent_id="agent-021",
            display_name="Cap B",
            endpoint="http://localhost:9021",
            capabilities=["compute"],
        )
        card3 = create_card(
            agent_id="agent-022",
            display_name="Cap C",
            endpoint="http://localhost:9022",
            capabilities=["networking"],
        )
        self.registry.publish_card(card1)
        self.registry.publish_card(card2)
        self.registry.publish_card(card3)

        compute_agents = self.registry.find_by_capability("compute")
        self.assertEqual(len(compute_agents), 2)
        self.assertIn("agent-020", [c.agent_id for c in compute_agents])
        self.assertIn("agent-021", [c.agent_id for c in compute_agents])

        storage_agents = self.registry.find_by_capability("storage")
        self.assertEqual(len(storage_agents), 1)
        self.assertEqual(storage_agents[0].agent_id, "agent-020")

        missing = self.registry.find_by_capability("ai")
        self.assertEqual(len(missing), 0)

    def test_mark_unreachable(self):
        card = create_card(
            agent_id="agent-030",
            display_name="Unreachable",
            endpoint="http://localhost:9030",
        )
        self.registry.publish_card(card)
        self.registry.mark_unreachable("agent-030")
        # Should not appear in find_by_capability
        found = self.registry.find_by_capability("compute")
        self.assertEqual(len(found), 0)
        # But still in list
        cards = self.registry.list_cards()
        self.assertEqual(len(cards), 1)

    def test_persistence(self):
        card = create_card(
            agent_id="agent-040",
            display_name="Persist",
            endpoint="http://localhost:9040",
        )
        self.registry.publish_card(card)
        self.registry.close()

        # Re-open
        reg2 = PeerRegistry(self._db_path)
        loaded = reg2.get_card("agent-040")
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.display_name, "Persist")
        reg2.close()


if __name__ == "__main__":
    unittest.main()
