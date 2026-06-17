"""
Tests for StateCapsule and StateCapsuleStore.
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native import StateCapsule, CapsuleEvent, StateCapsuleStore


class TestStateCapsuleStore(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_capsules.db")
        self.store = StateCapsuleStore(self.db_path)

    def tearDown(self):
        self.store.close()
        self.tmpdir.cleanup()

    def test_create_and_get(self):
        cap = self.store.create(owner="agent1", title="test capsule")
        self.assertEqual(cap.owner, "agent1")
        self.assertEqual(cap.title, "test capsule")
        self.assertIsNotNone(cap.capsule_id)
        self.assertIsNone(cap.intent_id)

        fetched = self.store.get(cap.capsule_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.capsule_id, cap.capsule_id)
        self.assertEqual(fetched.owner, "agent1")
        self.assertEqual(fetched.title, "test capsule")

    def test_create_with_id(self):
        cap = self.store.create(owner="a", title="t", capsule_id="my-cap")
        self.assertEqual(cap.capsule_id, "my-cap")

    def test_create_duplicate_id_raises(self):
        self.store.create(owner="a", title="t", capsule_id="dup")
        with self.assertRaises(ValueError):
            self.store.create(owner="b", title="u", capsule_id="dup")

    def test_get_nonexistent(self):
        self.assertIsNone(self.store.get("nonexistent"))

    def test_require_existing(self):
        cap = self.store.create(owner="a", title="t")
        fetched = self.store.require(cap.capsule_id)
        self.assertEqual(fetched.capsule_id, cap.capsule_id)

    def test_require_missing_raises(self):
        with self.assertRaises(KeyError):
            self.store.require("missing")

    def test_list_all(self):
        c1 = self.store.create(owner="a", title="t1")
        c2 = self.store.create(owner="b", title="t2")
        all_caps = self.store.list()
        self.assertEqual(len(all_caps), 2)
        ids = {c.capsule_id for c in all_caps}
        self.assertIn(c1.capsule_id, ids)
        self.assertIn(c2.capsule_id, ids)

    def test_list_by_owner(self):
        self.store.create(owner="a", title="t1")
        c2 = self.store.create(owner="b", title="t2")
        results = self.store.list(owner="b")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].capsule_id, c2.capsule_id)

    def test_list_by_intent_id(self):
        c1 = self.store.create(owner="a", title="t1", intent_id="int-1")
        self.store.create(owner="b", title="t2", intent_id="int-2")
        results = self.store.list(intent_id="int-1")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].capsule_id, c1.capsule_id)

    def test_attach_artifact(self):
        cap = self.store.create(owner="a", title="t")
        cap = self.store.attach_artifact(cap.capsule_id, "data.json", {"key": "val"}, "application/json")
        self.assertIn("data.json", cap.artifacts)
        self.assertEqual(cap.artifacts["data.json"]["value"], {"key": "val"})
        self.assertEqual(cap.artifacts["data.json"]["media_type"], "application/json")

    def test_attach_entity(self):
        cap = self.store.create(owner="a", title="t")
        cap = self.store.attach_entity(cap.capsule_id, "entity-1", {"type": "user"})
        self.assertIn("entity-1", cap.entities)
        self.assertEqual(cap.entities["entity-1"], {"type": "user"})

    def test_attach_belief(self):
        cap = self.store.create(owner="a", title="t")
        cap = self.store.attach_belief(cap.capsule_id, "belief-1", {"value": True})
        self.assertIn("belief-1", cap.beliefs)
        self.assertEqual(cap.beliefs["belief-1"], {"value": True})

    def test_add_provenance(self):
        cap = self.store.create(owner="a", title="t")
        cap = self.store.add_provenance(cap.capsule_id, "source", {"ref": "doc-1"})
        self.assertIn("source", cap.provenance)
        self.assertEqual(cap.provenance["source"], {"ref": "doc-1"})

    def test_events_created_on_create(self):
        cap = self.store.create(owner="a", title="t")
        evts = self.store.events(cap.capsule_id)
        self.assertEqual(len(evts), 1)
        self.assertEqual(evts[0].kind, "capsule.created")
        self.assertEqual(evts[0].data["title"], "t")

    def test_events_on_attach(self):
        cap = self.store.create(owner="a", title="t")
        self.store.attach_artifact(cap.capsule_id, "file.txt", "content", "text/plain")
        evts = self.store.events(cap.capsule_id)
        self.assertEqual(len(evts), 2)
        self.assertEqual(evts[1].kind, "capsule.artifact_attached")
        self.assertEqual(evts[1].data["name"], "file.txt")

    def test_events_ordered(self):
        cap = self.store.create(owner="a", title="t")
        self.store.attach_entity(cap.capsule_id, "e1", {"type": "test"})
        self.store.attach_belief(cap.capsule_id, "b1", {"value": 42})
        evts = self.store.events(cap.capsule_id)
        self.assertEqual(len(evts), 3)
        self.assertEqual(evts[0].kind, "capsule.created")
        self.assertEqual(evts[1].kind, "capsule.entity_attached")
        self.assertEqual(evts[2].kind, "capsule.belief_attached")

    def test_export(self):
        cap = self.store.create(owner="a", title="t", metadata={"env": "test"})
        self.store.attach_artifact(cap.capsule_id, "note.txt", "hello", "text/plain")
        exported = self.store.export(cap.capsule_id)
        self.assertEqual(exported["capsule_id"], cap.capsule_id)
        self.assertEqual(exported["owner"], "a")
        self.assertEqual(exported["title"], "t")
        self.assertEqual(exported["metadata"], {"env": "test"})
        self.assertIn("note.txt", exported["artifacts"])
        self.assertEqual(len(exported["events"]), 2)

    def test_import_roundtrip(self):
        cap = self.store.create(owner="a", title="original", metadata={"key": "val"})
        self.store.attach_artifact(cap.capsule_id, "data.json", [1, 2, 3], "application/json")
        self.store.attach_entity(cap.capsule_id, "e1", {"type": "widget"})
        self.store.attach_belief(cap.capsule_id, "b1", {"score": 0.95})
        self.store.add_provenance(cap.capsule_id, "source", {"id": "src-1"})

        exported = self.store.export(cap.capsule_id)

        # Import into a new store
        store2 = StateCapsuleStore(os.path.join(self.tmpdir.name, "test_capsules2.db"))
        imported = store2.import_capsule(exported)
        self.assertEqual(imported.capsule_id, cap.capsule_id)
        self.assertEqual(imported.owner, "a")
        self.assertEqual(imported.title, "original")
        self.assertEqual(imported.metadata, {"key": "val"})
        self.assertIn("data.json", imported.artifacts)
        self.assertIn("e1", imported.entities)
        self.assertIn("b1", imported.beliefs)
        self.assertIn("source", imported.provenance)

        imported_events = store2.events(imported.capsule_id)
        self.assertEqual(len(imported_events), 5)
        self.assertEqual(imported_events[0].kind, "capsule.created")
        store2.close()

    def test_import_duplicate_raises(self):
        cap = self.store.create(owner="a", title="t")
        exported = self.store.export(cap.capsule_id)
        with self.assertRaises(ValueError):
            self.store.import_capsule(exported, overwrite=False)

    def test_import_overwrite(self):
        cap = self.store.create(owner="a", title="original")
        exported = self.store.export(cap.capsule_id)
        exported["title"] = "modified"
        imported = self.store.import_capsule(exported, overwrite=True)
        self.assertEqual(imported.title, "modified")
        self.assertEqual(imported.capsule_id, cap.capsule_id)

    def test_persistence_across_restart(self):
        cap = self.store.create(owner="a", title="t", metadata={"ver": 1})
        self.store.attach_artifact(cap.capsule_id, "file.txt", "data", "text/plain")
        capsule_id = cap.capsule_id

        self.store.close()
        self.store = StateCapsuleStore(self.db_path)

        fetched = self.store.get(capsule_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.owner, "a")
        self.assertEqual(fetched.title, "t")
        self.assertEqual(fetched.metadata, {"ver": 1})
        self.assertIn("file.txt", fetched.artifacts)

        evts = self.store.events(capsule_id)
        self.assertEqual(len(evts), 2)

    def test_create_with_intent_id(self):
        cap = self.store.create(owner="a", title="t", intent_id="int-123")
        self.assertEqual(cap.intent_id, "int-123")
        fetched = self.store.get(cap.capsule_id)
        self.assertEqual(fetched.intent_id, "int-123")


if __name__ == "__main__":
    unittest.main()
