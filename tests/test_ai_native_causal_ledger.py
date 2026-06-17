"""
Tests for the CausalLedger module.
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger


class TestCausalLedger(unittest.TestCase):
    def setUp(self):
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test_causal_ledger.db")
        self.ledger = CausalLedger(self._db_path)

    def tearDown(self):
        self.ledger.close()
        if os.path.exists(self._db_path):
            os.remove(self._db_path)
        os.rmdir(self._tmpdir)

    def test_append_and_get(self):
        event = self.ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            evidence={"key": "value"},
            before_state={"count": 0},
            after_state={"count": 1},
            verifier="verifier-1",
            passed=True,
            metadata={"source": "test"},
        )
        self.assertIsNotNone(event.event_id)
        self.assertEqual(event.event_type, "test.event")
        self.assertEqual(event.actor_id, "actor-1")
        self.assertEqual(event.intent_id, "intent-1")
        self.assertEqual(event.object_ref, "obj-1")
        self.assertEqual(event.authority_ref, "auth-1")
        self.assertEqual(event.evidence, {"key": "value"})
        self.assertEqual(event.before_state, {"count": 0})
        self.assertEqual(event.after_state, {"count": 1})
        self.assertEqual(event.verifier, "verifier-1")
        self.assertTrue(event.passed)
        self.assertEqual(event.metadata["source"], "test")

        fetched = self.ledger.get(event.event_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.event_id, event.event_id)
        self.assertEqual(fetched.event_type, "test.event")

    def test_require_existing(self):
        event = self.ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
        )
        fetched = self.ledger.require(event.event_id)
        self.assertEqual(fetched.event_id, event.event_id)

    def test_require_missing_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.ledger.require("nonexistent-id")

    def test_list_no_filters(self):
        e1 = self.ledger.append(
            event_type="type-a", actor_id="actor-1", intent_id="intent-1",
            object_ref="obj-1", authority_ref="auth-1",
        )
        e2 = self.ledger.append(
            event_type="type-b", actor_id="actor-2", intent_id="intent-2",
            object_ref="obj-2", authority_ref="auth-2",
        )
        events = self.ledger.list()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].event_id, e1.event_id)
        self.assertEqual(events[1].event_id, e2.event_id)

    def test_list_filter_by_event_type(self):
        self.ledger.append(
            event_type="type-a", actor_id="actor-1", intent_id="intent-1",
            object_ref="obj-1", authority_ref="auth-1",
        )
        e2 = self.ledger.append(
            event_type="type-b", actor_id="actor-2", intent_id="intent-2",
            object_ref="obj-2", authority_ref="auth-2",
        )
        events = self.ledger.list(event_type="type-b")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, e2.event_id)

    def test_list_filter_by_actor_id(self):
        self.ledger.append(
            event_type="type-a", actor_id="actor-1", intent_id="intent-1",
            object_ref="obj-1", authority_ref="auth-1",
        )
        e2 = self.ledger.append(
            event_type="type-b", actor_id="actor-2", intent_id="intent-2",
            object_ref="obj-2", authority_ref="auth-2",
        )
        events = self.ledger.list(actor_id="actor-2")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, e2.event_id)

    def test_list_filter_by_intent_id(self):
        self.ledger.append(
            event_type="type-a", actor_id="actor-1", intent_id="intent-1",
            object_ref="obj-1", authority_ref="auth-1",
        )
        e2 = self.ledger.append(
            event_type="type-b", actor_id="actor-2", intent_id="intent-2",
            object_ref="obj-2", authority_ref="auth-2",
        )
        events = self.ledger.list(intent_id="intent-2")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, e2.event_id)

    def test_list_filter_by_object_ref(self):
        self.ledger.append(
            event_type="type-a", actor_id="actor-1", intent_id="intent-1",
            object_ref="obj-1", authority_ref="auth-1",
        )
        e2 = self.ledger.append(
            event_type="type-b", actor_id="actor-2", intent_id="intent-2",
            object_ref="obj-2", authority_ref="auth-2",
        )
        events = self.ledger.list(object_ref="obj-2")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, e2.event_id)

    def test_events_for_intent(self):
        self.ledger.append(
            event_type="type-a", actor_id="actor-1", intent_id="intent-1",
            object_ref="obj-1", authority_ref="auth-1",
        )
        e2 = self.ledger.append(
            event_type="type-b", actor_id="actor-2", intent_id="intent-2",
            object_ref="obj-2", authority_ref="auth-2",
        )
        events = self.ledger.events_for_intent("intent-2")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, e2.event_id)

    def test_events_for_object(self):
        self.ledger.append(
            event_type="type-a", actor_id="actor-1", intent_id="intent-1",
            object_ref="obj-1", authority_ref="auth-1",
        )
        e2 = self.ledger.append(
            event_type="type-b", actor_id="actor-2", intent_id="intent-2",
            object_ref="obj-2", authority_ref="auth-2",
        )
        events = self.ledger.events_for_object("obj-2")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_id, e2.event_id)

    def test_replay_returns_ordered_events(self):
        e1 = self.ledger.append(
            event_type="type-a", actor_id="actor-1", intent_id="intent-1",
            object_ref="obj-1", authority_ref="auth-1",
        )
        e2 = self.ledger.append(
            event_type="type-b", actor_id="actor-2", intent_id="intent-2",
            object_ref="obj-2", authority_ref="auth-2",
        )
        events = self.ledger.replay()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].event_id, e1.event_id)
        self.assertEqual(events[1].event_id, e2.event_id)

    def test_passed_none(self):
        event = self.ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            passed=None,
        )
        self.assertIsNone(event.passed)
        fetched = self.ledger.get(event.event_id)
        self.assertIsNone(fetched.passed)

    def test_passed_false(self):
        event = self.ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            passed=False,
        )
        self.assertFalse(event.passed)
        fetched = self.ledger.get(event.event_id)
        self.assertFalse(fetched.passed)

    def test_persistence(self):
        event = self.ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
        )
        self.ledger.close()

        # Re-open ledger with same db path
        ledger2 = CausalLedger(self._db_path)
        fetched = ledger2.get(event.event_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.event_type, "test.event")
        ledger2.close()

    def test_evidence_before_after_metadata_as_dicts(self):
        event = self.ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            evidence={"a": 1},
            before_state={"b": 2},
            after_state={"c": 3},
            metadata={"d": 4},
        )
        self.assertEqual(event.evidence, {"a": 1})
        self.assertEqual(event.before_state, {"b": 2})
        self.assertEqual(event.after_state, {"c": 3})
        self.assertEqual(event.metadata["d"], 4)

        fetched = self.ledger.get(event.event_id)
        self.assertEqual(fetched.evidence, {"a": 1})
        self.assertEqual(fetched.before_state, {"b": 2})
        self.assertEqual(fetched.after_state, {"c": 3})
        self.assertEqual(fetched.metadata["d"], 4)

    # --- New tests for correlation_id ---

    def test_append_auto_correlation_id(self):
        """When no correlation_id is provided, one should be auto-generated and stored in metadata."""
        event = self.ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
        )
        self.assertIn("correlation_id", event.metadata)
        cid = event.metadata["correlation_id"]
        self.assertIsInstance(cid, str)
        self.assertGreater(len(cid), 0)

        # Verify persistence
        fetched = self.ledger.get(event.event_id)
        self.assertIn("correlation_id", fetched.metadata)
        self.assertEqual(fetched.metadata["correlation_id"], cid)

    def test_append_explicit_correlation_id(self):
        """When an explicit correlation_id is provided, it should be used and stored in metadata."""
        cid = "my-explicit-cid"
        event = self.ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            correlation_id=cid,
        )
        self.assertIn("correlation_id", event.metadata)
        self.assertEqual(event.metadata["correlation_id"], cid)

        # Verify persistence
        fetched = self.ledger.get(event.event_id)
        self.assertEqual(fetched.metadata["correlation_id"], cid)

    def test_append_correlation_id_backward_compatible(self):
        """Existing positional and keyword callers should still work without correlation_id."""
        event = self.ledger.append(
            "test.event",
            "actor-1",
            "intent-1",
            "obj-1",
            "auth-1",
            {"key": "value"},
            {"before": 0},
            {"after": 1},
            "verifier-1",
            True,
            {"source": "test"},
            "my-event-id",
        )
        self.assertEqual(event.event_type, "test.event")
        self.assertEqual(event.actor_id, "actor-1")
        self.assertEqual(event.intent_id, "intent-1")
        self.assertEqual(event.object_ref, "obj-1")
        self.assertEqual(event.authority_ref, "auth-1")
        self.assertEqual(event.evidence, {"key": "value"})
        self.assertEqual(event.before_state, {"before": 0})
        self.assertEqual(event.after_state, {"after": 1})
        self.assertEqual(event.verifier, "verifier-1")
        self.assertTrue(event.passed)
        self.assertEqual(event.metadata["source"], "test")
        self.assertEqual(event.event_id, "my-event-id")
        # Should have auto-generated correlation_id
        self.assertIn("correlation_id", event.metadata)

    def test_replay_preserves_correlation_id(self):
        """Replayed events should preserve the correlation_id in metadata."""
        cid = "replay-cid"
        self.ledger.append(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            correlation_id=cid,
        )
        events = self.ledger.replay()
        self.assertEqual(len(events), 1)
        self.assertIn("correlation_id", events[0].metadata)
        self.assertEqual(events[0].metadata["correlation_id"], cid)

    def test_multiple_events_same_correlation_id(self):
        """Multiple events can share the same correlation_id."""
        cid = "shared-cid"
        e1 = self.ledger.append(
            event_type="event.a",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            correlation_id=cid,
        )
        e2 = self.ledger.append(
            event_type="event.b",
            actor_id="actor-2",
            intent_id="intent-2",
            object_ref="obj-2",
            authority_ref="auth-2",
            correlation_id=cid,
        )
        self.assertEqual(e1.metadata["correlation_id"], cid)
        self.assertEqual(e2.metadata["correlation_id"], cid)
        self.assertNotEqual(e1.event_id, e2.event_id)


if __name__ == "__main__":
    unittest.main()
