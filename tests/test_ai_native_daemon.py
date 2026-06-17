"""
Tests for the AIDaemon class.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.ai_native.daemon import AIDaemon


class TestAIDaemon(unittest.TestCase):
    def test_creates_data_files_and_status_works(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon = AIDaemon(tmpdir)
            daemon.start()

            # Check that data directory and SQLite files exist
            data_dir = Path(tmpdir) / "data"
            assert data_dir.is_dir()
            expected_files = [
                "intents.sqlite",
                "capsules.sqlite",
                "wallet.sqlite",
                "contracts.sqlite",
                "instruments.sqlite",
                "ledger.sqlite",
                "namespace.sqlite",
            ]
            for fname in expected_files:
                assert (data_dir / fname).exists(), f"Missing {fname}"

            # Status should return a dict with store counts
            status = daemon.status()
            assert status["started"] is True
            assert "stores" in status
            assert status["stores"]["intents"]["total"] == 0
            assert status["stores"]["ledger"]["total_events"] == 0

            daemon.stop()

    def test_create_intent_creates_namespace_entry_and_ledger_event(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon = AIDaemon(tmpdir)
            daemon.start()

            result = daemon.create_intent(
                owner="test_owner",
                goal="test goal",
                budget=100.0,
                metadata={"key": "value"},
            )
            intent_id = result["intent_id"]

            # Check namespace entry
            path = f"/intent/{intent_id}"
            entry = daemon.namespace.get(path)
            assert entry is not None
            assert entry.object_type == "intent"
            assert entry.object_id == intent_id

            # Check ledger event
            events = daemon.ledger.events_for_intent(intent_id)
            assert len(events) == 1
            assert events[0].event_type == "intent.created"
            assert events[0].actor_id == "test_owner"

            daemon.stop()

    def test_create_capsule_attaches_to_intent_and_namespace(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon = AIDaemon(tmpdir)
            daemon.start()

            # Create an intent first
            intent_result = daemon.create_intent(
                owner="owner1",
                goal="goal1",
            )
            intent_id = intent_result["intent_id"]

            # Create a capsule attached to the intent
            capsule_result = daemon.create_capsule(
                owner="owner1",
                title="test capsule",
                intent_id=intent_id,
                metadata={"key": "value"},
            )
            capsule_id = capsule_result["capsule_id"]

            # Check namespace entry
            path = f"/state/{capsule_id}"
            entry = daemon.namespace.get(path)
            assert entry is not None
            assert entry.object_type == "capsule"
            assert entry.object_id == capsule_id

            # Check that capsule is linked to intent
            capsule = daemon.capsules.get(capsule_id)
            assert capsule is not None
            assert capsule.intent_id == intent_id

            # Check ledger event
            events = daemon.ledger.list(event_type="capsule.created")
            assert len(events) == 1
            assert events[0].object_ref == path

            daemon.stop()

    def test_grant_creates_wallet_grant_and_namespace_entry(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon = AIDaemon(tmpdir)
            daemon.start()

            # Create an intent first
            intent_result = daemon.create_intent(
                owner="owner1",
                goal="goal1",
            )
            intent_id = intent_result["intent_id"]

            # Issue a grant
            grant_result = daemon.grant(
                intent_id=intent_id,
                subject="subject1",
                adapter="test_adapter",
                allowed_actions=("read", "write"),
            )
            grant_id = grant_result["grant_id"]

            # Check namespace entry
            path = f"/cap/{grant_id}"
            entry = daemon.namespace.get(path)
            assert entry is not None
            assert entry.object_type == "grant"
            assert entry.object_id == grant_id

            # Check wallet grant
            grant = daemon.wallet.get(grant_id)
            assert grant is not None
            assert grant.intent_id == intent_id
            assert grant.subject == "subject1"

            # Check ledger event
            events = daemon.ledger.list(event_type="grant.issued")
            assert len(events) == 1
            assert events[0].object_ref == path

            daemon.stop()

    def test_discover_affordances_records_ledger_event(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon = AIDaemon(tmpdir)
            daemon.start()

            affordances = daemon.discover_affordances()
            assert isinstance(affordances, list)

            # Check ledger event
            events = daemon.ledger.list(event_type="affordances.discovered")
            assert len(events) == 1
            assert events[0].evidence["count"] == len(affordances)

            daemon.stop()

    def test_tick_returns_active_intent_count_and_event_count(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            daemon = AIDaemon(tmpdir)
            daemon.start()

            # No intents yet
            result = daemon.tick()
            assert result["active_intent_count"] == 0
            assert result["event_count"] == 0

            # Create an intent
            daemon.create_intent(owner="owner1", goal="goal1")
            result = daemon.tick()
            assert result["active_intent_count"] == 1
            # event_count is measured before the tick event is appended.
            assert result["event_count"] == 2

            # Tick with specific intent_id
            intent_id = daemon.intents.list()[0].intent_id
            result = daemon.tick(intent_id=intent_id)
            assert result["active_intent_count"] == 1
            assert result["intent"] is not None
            assert result["intent"]["intent_id"] == intent_id

            daemon.stop()
