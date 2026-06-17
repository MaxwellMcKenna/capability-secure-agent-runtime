"""
Tests for command_timeline_and_replay module (DS-214).
"""

import unittest
from agent_environment_lab.ai_native.command_timeline_and_replay import (
    CommandTimeline,
    TimelineEntry,
    verify_timeline,
    _now_iso,
)


class TestTimelineEntry(unittest.TestCase):
    def test_to_from_dict_roundtrip(self):
        entry = TimelineEntry(
            entry_id="1",
            timestamp="2025-01-01T00:00:00Z",
            actor="alice",
            action_type="intent.created",
            object_ref="ai://intent/intent-1",
            before_state={},
            after_state={"goal": "test"},
            authority_ref="ai://capability/grant-1",
            verifier_ref="",
            proof_ref="",
            policy_decision={"allowed": True},
            metadata={"extra": 1},
        )
        d = entry.to_dict()
        entry2 = TimelineEntry.from_dict(d)
        self.assertEqual(entry.entry_id, entry2.entry_id)
        self.assertEqual(entry.timestamp, entry2.timestamp)
        self.assertEqual(entry.actor, entry2.actor)
        self.assertEqual(entry.action_type, entry2.action_type)
        self.assertEqual(entry.object_ref, entry2.object_ref)
        self.assertEqual(entry.authority_ref, entry2.authority_ref)
        self.assertEqual(entry.policy_decision, entry2.policy_decision)
        self.assertEqual(entry.before_state, entry2.before_state)
        self.assertEqual(entry.after_state, entry2.after_state)


class TestCommandTimeline(unittest.TestCase):
    def setUp(self):
        self.timeline = CommandTimeline()

    def test_add_and_replay(self):
        e1 = self.timeline.add_entry(
            actor="u1",
            action_type="mission.created",
            object_ref="ai://intent/mission-1",
            timestamp="2025-01-02T10:00:00Z",
        )
        e2 = self.timeline.add_entry(
            actor="u1",
            action_type="intent.created",
            object_ref="ai://intent/intent-1",
            timestamp="2025-01-02T10:01:00Z",
        )
        e3 = self.timeline.add_entry(
            actor="u1",
            action_type="intent.transitioned",
            object_ref="ai://intent/intent-1",
            timestamp="2025-01-02T10:02:00Z",
            authority_ref="ai://capability/grant-1",
        )
        replay = self.timeline.replay()
        self.assertEqual(len(replay), 3)
        self.assertEqual(replay[0].object_ref, "ai://intent/mission-1")
        self.assertEqual(replay[1].object_ref, "ai://intent/intent-1")
        self.assertEqual(replay[2].object_ref, "ai://intent/intent-1")

    def test_from_causal_events(self):
        # Use a mock causal event (just attributes needed)
        class MockCausalEvent:
            pass

        ev = MockCausalEvent()
        ev.event_id = "ev1"
        ev.created_at = "2025-01-01T00:00:00Z"
        ev.actor_id = "actor1"
        ev.event_type = "intent.created"
        ev.object_ref = "ai://intent/intent-1"
        ev.before_state = {}
        ev.after_state = {"goal": "test"}
        ev.evidence = {"key": "val"}
        ev.authority_ref = ""
        ev.verifier = ""
        ev.metadata = {}

        entries = CommandTimeline.from_causal_events([ev])
        self.assertEqual(len(entries), 1)
        self.assertEqual(entries[0].action_type, "intent.created")
        self.assertEqual(entries[0].object_ref, "ai://intent/intent-1")

    def test_serialization_batch(self):
        entries = [
            TimelineEntry(
                entry_id="1", timestamp="t1", actor="a", action_type="act1",
                object_ref="obj1", authority_ref="auth1"
            )
        ]
        # to/from json via list comprehension
        data = [e.to_dict() for e in entries]
        restored = [TimelineEntry.from_dict(d) for d in data]
        self.assertEqual(restored[0].authority_ref, "auth1")


class TestVerifyTimeline(unittest.TestCase):
    def make_entry(self, **kwargs):
        defaults = {
            "entry_id": "e1",
            "timestamp": "2025-01-01T00:00:00Z",
            "actor": "a",
            "action_type": "intent.created",
            "object_ref": "ai://intent/intent-1",
            "authority_ref": "",
            "proof_ref": "",
            "policy_decision": None,
        }
        defaults.update(kwargs)
        return TimelineEntry(**defaults)

    def test_success_valid_timeline(self):
        entries = [
            self.make_entry(object_ref="ai://intent/intent-1",
                            action_type="intent.created", timestamp="T0"),
            self.make_entry(object_ref="ai://intent/intent-1",
                            action_type="intent.transitioned", timestamp="T1",
                            authority_ref="ai://capability/g-1"),
            self.make_entry(object_ref="ai://proof/proof-1",
                            action_type="proof.created", timestamp="T0.5"),
            self.make_entry(object_ref="ai://proof/proof-1",
                            action_type="proof.passed", timestamp="T1.5"),
            self.make_entry(object_ref="ai://intent/intent-1",
                            action_type="commit.committed", timestamp="T2",
                            authority_ref="ai://capability/g-2",
                            proof_ref="ai://proof/proof-1",
                            policy_decision={"allowed": True}),
        ]
        errors = verify_timeline(entries)
        self.assertEqual(errors, [])

    def test_missing_authority_flagged(self):
        entries = [
            self.make_entry(action_type="intent.transitioned",
                            authority_ref="")  # missing
        ]
        errors = verify_timeline(entries)
        self.assertTrue(any("requires authority_ref" in e for e in errors))

    def test_missing_proof_flagged(self):
        entries = [
            self.make_entry(action_type="commit.committed",
                            authority_ref="ai://capability/g",
                            policy_decision={"allowed": True},
                            proof_ref="")  # missing
        ]
        errors = verify_timeline(entries)
        self.assertTrue(any("requires proof_ref" in e for e in errors))

    def test_intent_transition_without_creation(self):
        entries = [
            self.make_entry(object_ref="ai://intent/intent-x",
                            action_type="intent.transitioned",
                            authority_ref="ai://capability/g",
                            timestamp="T1"),
        ]
        errors = verify_timeline(entries)
        self.assertTrue(any("without creation entry" in e for e in errors))

    def test_commit_without_passing_proof(self):
        entries = [
            self.make_entry(object_ref="ai://intent/intent-1",
                            action_type="intent.created", timestamp="T0"),
            self.make_entry(object_ref="ai://intent/intent-1",
                            action_type="intent.transitioned", timestamp="T1",
                            authority_ref="ai://capability/g"),
            self.make_entry(object_ref="ai://proof/proof-1",
                            action_type="proof.created", timestamp="T0.5"),
            # proof is created but not passed
            self.make_entry(object_ref="ai://intent/intent-1",
                            action_type="commit.committed", timestamp="T2",
                            authority_ref="ai://capability/g2",
                            proof_ref="ai://proof/proof-1",
                            policy_decision={"allowed": True}),
        ]
        errors = verify_timeline(entries)
        self.assertTrue(any("proof has not passed" in e for e in errors))

    def test_duplicate_entry_no_error(self):
        # duplicate entry_ids are allowed; verification should not fail on that
        entries = [
            self.make_entry(entry_id="dup", action_type="intent.created",
                            object_ref="ai://intent/i1"),
            self.make_entry(entry_id="dup", action_type="intent.created",
                            object_ref="ai://intent/i1"),
        ]
        errors = verify_timeline(entries)
        # Only lifecycle errors may appear; no crash
        # intent.created without transition is fine
        self.assertEqual(errors, [])

    def test_missing_policy_decision_flagged(self):
        entries = [
            self.make_entry(action_type="approval.approved",
                            authority_ref="ai://capability/g",
                            policy_decision=None)
        ]
        errors = verify_timeline(entries)
        self.assertTrue(any("requires policy_decision" in e for e in errors))


if __name__ == "__main__":
    unittest.main()
