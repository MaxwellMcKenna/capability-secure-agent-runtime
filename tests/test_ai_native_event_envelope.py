"""
Tests for the NormalizedEventEnvelope module.
"""

import unittest

from agent_environment_lab.ai_native.event_envelope import (
    NormalizedEventEnvelope,
    generate_correlation_id,
    normalize_event,
)


class TestNormalizedEventEnvelope(unittest.TestCase):
    def test_generate_correlation_id(self):
        cid1 = generate_correlation_id()
        cid2 = generate_correlation_id()
        self.assertIsInstance(cid1, str)
        self.assertIsInstance(cid2, str)
        self.assertNotEqual(cid1, cid2)
        self.assertGreater(len(cid1), 0)

    def test_normalize_event_auto_correlation_id(self):
        envelope = normalize_event(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
        )
        self.assertIsInstance(envelope, NormalizedEventEnvelope)
        self.assertIsNotNone(envelope.event_id)
        self.assertIsNotNone(envelope.correlation_id)
        self.assertGreater(len(envelope.correlation_id), 0)
        self.assertIn("correlation_id", envelope.metadata)
        self.assertEqual(envelope.metadata["correlation_id"], envelope.correlation_id)

    def test_normalize_event_explicit_correlation_id(self):
        cid = "my-explicit-correlation-id"
        envelope = normalize_event(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            correlation_id=cid,
        )
        self.assertEqual(envelope.correlation_id, cid)
        self.assertEqual(envelope.metadata["correlation_id"], cid)

    def test_normalize_event_explicit_event_id(self):
        eid = "my-explicit-event-id"
        envelope = normalize_event(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            event_id=eid,
        )
        self.assertEqual(envelope.event_id, eid)

    def test_normalize_event_auto_event_id(self):
        envelope = normalize_event(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
        )
        self.assertIsNotNone(envelope.event_id)
        self.assertGreater(len(envelope.event_id), 0)

    def test_normalize_event_all_fields(self):
        envelope = normalize_event(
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
            correlation_id="cid-123",
        )
        self.assertEqual(envelope.event_type, "test.event")
        self.assertEqual(envelope.actor_id, "actor-1")
        self.assertEqual(envelope.intent_id, "intent-1")
        self.assertEqual(envelope.object_ref, "obj-1")
        self.assertEqual(envelope.authority_ref, "auth-1")
        self.assertEqual(envelope.evidence, {"key": "value"})
        self.assertEqual(envelope.before_state, {"count": 0})
        self.assertEqual(envelope.after_state, {"count": 1})
        self.assertEqual(envelope.verifier, "verifier-1")
        self.assertTrue(envelope.passed)
        self.assertEqual(envelope.metadata["source"], "test")
        self.assertEqual(envelope.metadata["correlation_id"], "cid-123")
        self.assertEqual(envelope.correlation_id, "cid-123")
        self.assertIsNotNone(envelope.created_at)

    def test_normalize_event_defaults(self):
        envelope = normalize_event(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
        )
        self.assertEqual(envelope.evidence, {})
        self.assertEqual(envelope.before_state, {})
        self.assertEqual(envelope.after_state, {})
        self.assertEqual(envelope.verifier, "")
        self.assertIsNone(envelope.passed)
        self.assertIsNotNone(envelope.created_at)

    def test_normalize_event_metadata_preserved(self):
        envelope = normalize_event(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            metadata={"custom": "value"},
        )
        self.assertEqual(envelope.metadata["custom"], "value")
        self.assertIn("correlation_id", envelope.metadata)

    def test_normalize_event_metadata_correlation_id_overwritten(self):
        # If metadata already has a correlation_id, it should be overwritten
        envelope = normalize_event(
            event_type="test.event",
            actor_id="actor-1",
            intent_id="intent-1",
            object_ref="obj-1",
            authority_ref="auth-1",
            metadata={"correlation_id": "old-cid"},
            correlation_id="new-cid",
        )
        self.assertEqual(envelope.metadata["correlation_id"], "new-cid")
        self.assertEqual(envelope.correlation_id, "new-cid")


if __name__ == "__main__":
    unittest.main()
