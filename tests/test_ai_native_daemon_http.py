"""
Tests for the AIDaemon HTTP governance API.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.ai_native.daemon import AIDaemon
from agent_environment_lab.ai_native.daemon_http import AIDaemonHTTPServer, AIDaemonHTTPClient


class TestAIDaemonHTTP(unittest.TestCase):
    """Test suite for AIDaemon HTTP server and client."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._daemon = AIDaemon(self._tmpdir)
        self._daemon.start()

        self._server = AIDaemonHTTPServer(self._daemon, host="127.0.0.1", port=0)
        self._server.start()
        self._client = AIDaemonHTTPClient(self._server.server_url)

    def tearDown(self) -> None:
        self._server.stop()
        self._daemon.stop()

    def test_health(self) -> None:
        """Test GET /health returns ok."""
        result = self._client.health()
        self.assertEqual(result, {"status": "ok"})

    def test_status(self) -> None:
        """Test GET /status returns daemon status."""
        result = self._client.status()
        self.assertIn("started", result)
        self.assertIn("stores", result)
        self.assertIn("data_dir", result)

    def test_create_intent_and_see_in_status(self) -> None:
        """Test creating an intent via HTTP and seeing it in status and namespace."""
        # Create intent
        intent = self._client.create_intent(
            owner="test_owner",
            goal="test goal",
            budget=100.0,
        )
        self.assertIn("intent_id", intent)
        self.assertEqual(intent["owner"], "test_owner")
        self.assertEqual(intent["goal"], "test goal")
        self.assertEqual(intent["budget"], 100.0)

        # Check status reflects the intent
        status = self._client.status()
        self.assertGreaterEqual(status["stores"]["intents"]["total"], 1)
        self.assertGreaterEqual(status["stores"]["intents"]["active"], 1)

        # Check namespace has the intent entry
        ns = self._client.list_namespace(prefix="/intent/")
        self.assertGreaterEqual(ns["count"], 1)
        paths = [e["path"] for e in ns["entries"]]
        self.assertTrue(any(intent["intent_id"] in p for p in paths))

    def test_create_capsule(self) -> None:
        """Test creating a capsule via HTTP."""
        capsule = self._client.create_capsule(
            owner="capsule_owner",
            title="test capsule",
            intent_id=None,
        )
        self.assertIn("capsule_id", capsule)
        self.assertEqual(capsule["owner"], "capsule_owner")
        self.assertEqual(capsule["title"], "test capsule")

    def test_issue_grant(self) -> None:
        """Test issuing a grant via HTTP."""
        # First create an intent
        intent = self._client.create_intent(owner="grant_owner", goal="grant test")
        intent_id = intent["intent_id"]

        # Issue grant
        grant = self._client.issue_grant(
            intent_id=intent_id,
            subject="grant_subject",
            adapter="test_adapter",
            allowed_actions=["read", "write"],
        )
        self.assertIn("grant_id", grant)
        self.assertEqual(grant["intent_id"], intent_id)
        self.assertEqual(grant["subject"], "grant_subject")
        self.assertEqual(grant["adapter"], "test_adapter")
        self.assertEqual(grant["allowed_actions"], ["read", "write"])

    def test_tick(self) -> None:
        """Test tick via HTTP."""
        # Create an intent first
        self._client.create_intent(owner="tick_owner", goal="tick test")

        # Tick without intent_id
        result = self._client.tick()
        self.assertIn("active_intent_count", result)
        self.assertIn("event_count", result)
        self.assertIn("timestamp", result)
        self.assertGreaterEqual(result["active_intent_count"], 1)

        # Tick with intent_id
        intent = self._client.create_intent(owner="tick_owner2", goal="tick test 2")
        result2 = self._client.tick(intent_id=intent["intent_id"])
        self.assertIn("intent", result2)
        self.assertEqual(result2["intent"]["intent_id"], intent["intent_id"])

    def test_ledger_replay(self) -> None:
        """Test ledger replay returns events."""
        # Create some activity to generate events
        self._client.create_intent(owner="ledger_owner", goal="ledger test")
        self._client.create_capsule(owner="ledger_owner", title="ledger capsule")
        self._client.tick()

        # Replay ledger
        result = self._client.replay_ledger()
        self.assertIn("events", result)
        self.assertIn("count", result)
        self.assertGreaterEqual(result["count"], 3)  # at least 3 events from above

        # Verify event structure
        for event in result["events"]:
            self.assertIn("event_id", event)
            self.assertIn("event_type", event)
            self.assertIn("actor_id", event)
            self.assertIn("timestamp", event)


if __name__ == "__main__":
    unittest.main()
