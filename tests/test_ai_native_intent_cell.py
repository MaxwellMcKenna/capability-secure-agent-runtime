"""
Tests for IntentCell and IntentCellStore.
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native import IntentCell, IntentEvent, IntentCellStore


class TestIntentCellStore(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_intents.db")
        self.store = IntentCellStore(self.db_path)

    def tearDown(self):
        self.store.close()
        self.tmpdir.cleanup()

    def test_create_and_get(self):
        cell = self.store.create(owner="agent1", goal="test goal")
        self.assertEqual(cell.owner, "agent1")
        self.assertEqual(cell.goal, "test goal")
        self.assertEqual(cell.status, "active")
        self.assertIsNotNone(cell.intent_id)
        self.assertIsNone(cell.budget)

        fetched = self.store.get(cell.intent_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.intent_id, cell.intent_id)
        self.assertEqual(fetched.owner, "agent1")
        self.assertEqual(fetched.goal, "test goal")

    def test_create_with_id(self):
        cell = self.store.create(owner="agent1", goal="goal", intent_id="my-id")
        self.assertEqual(cell.intent_id, "my-id")

    def test_create_duplicate_id_raises(self):
        self.store.create(owner="a", goal="g", intent_id="dup")
        with self.assertRaises(ValueError):
            self.store.create(owner="b", goal="h", intent_id="dup")

    def test_get_nonexistent(self):
        self.assertIsNone(self.store.get("nonexistent"))

    def test_require_existing(self):
        cell = self.store.create(owner="a", goal="g")
        fetched = self.store.require(cell.intent_id)
        self.assertEqual(fetched.intent_id, cell.intent_id)

    def test_require_missing_raises(self):
        with self.assertRaises(KeyError):
            self.store.require("missing")

    def test_list_all(self):
        c1 = self.store.create(owner="a", goal="g1")
        c2 = self.store.create(owner="b", goal="g2")
        all_cells = self.store.list()
        self.assertEqual(len(all_cells), 2)
        ids = {c.intent_id for c in all_cells}
        self.assertIn(c1.intent_id, ids)
        self.assertIn(c2.intent_id, ids)

    def test_list_by_status(self):
        c1 = self.store.create(owner="a", goal="g1")
        self.store.transition(c1.intent_id, "completed")
        c2 = self.store.create(owner="b", goal="g2")
        active = self.store.list(status="active")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].intent_id, c2.intent_id)
        completed = self.store.list(status="completed")
        self.assertEqual(len(completed), 1)
        self.assertEqual(completed[0].intent_id, c1.intent_id)

    def test_list_active(self):
        c1 = self.store.create(owner="a", goal="g1")
        c2 = self.store.create(owner="b", goal="g2")
        self.store.transition(c1.intent_id, "paused")
        active = self.store.list_active()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].intent_id, c2.intent_id)

    def test_transition_valid(self):
        cell = self.store.create(owner="a", goal="g")
        cell = self.store.transition(cell.intent_id, "paused", reason="testing")
        self.assertEqual(cell.status, "paused")
        fetched = self.store.get(cell.intent_id)
        self.assertEqual(fetched.status, "paused")

    def test_transition_invalid_status(self):
        cell = self.store.create(owner="a", goal="g")
        with self.assertRaises(ValueError):
            self.store.transition(cell.intent_id, "invalid")

    def test_transition_nonexistent(self):
        with self.assertRaises(KeyError):
            self.store.transition("missing", "completed")

    def test_events_created_on_create(self):
        cell = self.store.create(owner="a", goal="g")
        evts = self.store.events(cell.intent_id)
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].kind, "intent.created")
        self.assertEqual(evts[0].data["goal"], "g")

    def test_events_on_transition(self):
        cell = self.store.create(owner="a", goal="g")
        self.store.transition(cell.intent_id, "completed", reason="done")
        evts = self.store.events(cell.intent_id)
        self.assertEqual(len(evts), 2)
        self.assertEqual(evts[1].kind, "intent.transitioned")
        self.assertEqual(evts[1].data["from"], "active")
        self.assertEqual(evts[1].data["to"], "completed")
        self.assertEqual(evts[1].data["reason"], "done")

    def test_events_ordered(self):
        cell = self.store.create(owner="a", goal="g")
        self.store.transition(cell.intent_id, "paused")
        self.store.transition(cell.intent_id, "active")
        evts = self.store.events(cell.intent_id)
        self.assertEqual(len(evts), 3)
        self.assertEqual(evts[0].kind, "intent.created")
        self.assertEqual(evts[1].kind, "intent.transitioned")
        self.assertEqual(evts[2].kind, "intent.transitioned")

    def test_append_event(self):
        cell = self.store.create(owner="a", goal="g")
        evt = self.store.append_event(cell.intent_id, "custom.event", {"key": "val"})
        self.assertEqual(evt.kind, "custom.event")
        self.assertEqual(evt.data["key"], "val")
        evts = self.store.events(cell.intent_id)
        self.assertEqual(len(evts), 2)
        self.assertEqual(evts[1].kind, "custom.event")

    def test_persistence_across_restart(self):
        cell = self.store.create(owner="a", goal="g", budget=10.5)
        self.store.transition(cell.intent_id, "completed")
        intent_id = cell.intent_id

        # Close and reopen store
        self.store.close()
        self.store = IntentCellStore(self.db_path)

        fetched = self.store.get(intent_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.owner, "a")
        self.assertEqual(fetched.goal, "g")
        self.assertEqual(fetched.budget, 10.5)
        self.assertEqual(fetched.status, "completed")

        evts = self.store.events(intent_id)
        self.assertEqual(len(evts), 2)

    def test_create_with_budget_and_metadata(self):
        cell = self.store.create(
            owner="a",
            goal="g",
            budget=42.0,
            metadata={"priority": "high"},
        )
        self.assertEqual(cell.budget, 42.0)
        self.assertEqual(cell.metadata, {"priority": "high"})
        fetched = self.store.get(cell.intent_id)
        self.assertEqual(fetched.budget, 42.0)
        self.assertEqual(fetched.metadata, {"priority": "high"})


if __name__ == "__main__":
    unittest.main()
