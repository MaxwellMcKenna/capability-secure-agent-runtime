"""
Tests for ledger_and_event_compaction module.
"""

import unittest

from agent_environment_lab.ai_native.capability_wallet import WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.ledger_and_event_compaction import (
    AuthorizationError,
    CompactedSnapshot,
    EmptyIntentError,
    EventCompactor,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref


class TestEventCompactor(unittest.TestCase):
    def setUp(self):
        self.ledger = CausalLedger(db_path=":memory:")
        self.compactor = EventCompactor(db_path=":memory:")

        self.intent_id = "intent-1"
        self.actor_id = "test-actor"

        # Construct grants directly (CapabilityWallet is not required for these tests)
        self.grant = WalletGrant(
            grant_id="grant-compact",
            token_id="tok1",
            intent_id=self.intent_id,
            subject=self.actor_id,
            adapter="ledger",
            allowed_actions=("compact", "read"),
            granted_capabilities=(),
            target_ids=None,
            caveats=(),
            expires_at="9999-12-31T23:59:59Z",
            status="active",
            parent_grant_id=None,
            created_at="2025-01-01T00:00:00Z",
            metadata={},
        )

        self.wrong_grant = WalletGrant(
            grant_id="grant-wrong-intent",
            token_id="tok2",
            intent_id="intent-2",
            subject=self.actor_id,
            adapter="ledger",
            allowed_actions=("read",),
            granted_capabilities=(),
            target_ids=None,
            caveats=(),
            expires_at="9999-12-31T23:59:59Z",
            status="active",
            parent_grant_id=None,
            created_at="2025-01-01T00:00:00Z",
            metadata={},
        )

        self.empty_grant = WalletGrant(
            grant_id="grant-empty",
            token_id="tok3",
            intent_id="empty-intent",
            subject=self.actor_id,
            adapter="ledger",
            allowed_actions=("compact", "read"),
            granted_capabilities=(),
            target_ids=None,
            caveats=(),
            expires_at="9999-12-31T23:59:59Z",
            status="active",
            parent_grant_id=None,
            created_at="2025-01-01T00:00:00Z",
            metadata={},
        )

    def tearDown(self):
        self.ledger.close()
        self.compactor.close()

    def _add_events(self, count=3):
        """Add some events with different object refs and after_states."""
        ev_ids = []
        for i in range(count):
            obj_ref = f"ai://capsule/test-obj-{i}"
            ev = self.ledger.append(
                event_type="test.event",
                actor_id=self.actor_id,
                intent_id=self.intent_id,
                object_ref=obj_ref,
                authority_ref="self",
                evidence={"iteration": i},
                after_state={"count": i, "last_update": f"state-{i}"},
                before_state={"count": i - 1} if i > 0 else {},
            )
            ev_ids.append(ev.event_id)
        return ev_ids

    def test_compact_success(self):
        event_ids = self._add_events(3)
        snapshot = self.compactor.compact_intent(
            ledger=self.ledger,
            intent_id=self.intent_id,
            grant=self.grant,
            actor_id=self.actor_id,
        )

        self.assertEqual(snapshot.intent_id, self.intent_id)
        self.assertEqual(snapshot.event_count, 3)
        self.assertListEqual(snapshot.original_event_ids, event_ids)
        self.assertIn("ai://capsule/test-obj-0", snapshot.snapshot_state)
        # Last after_state for each object should be captured
        for i in range(3):
            key = f"ai://capsule/test-obj-{i}"
            self.assertEqual(snapshot.snapshot_state[key]["count"], i)

        # Check compaction event was appended to ledger
        evs = self.ledger.events_for_intent(self.intent_id)
        self.assertEqual(len(evs), 4)  # 3 original + 1 compaction
        compaction_ev = evs[-1]
        self.assertEqual(compaction_ev.event_type, "compaction.snapshot")
        self.assertEqual(compaction_ev.after_state, snapshot.snapshot_state)

        # Verify snapshot storage
        stored = self.compactor.get_snapshot(snapshot.snapshot_id)
        self.assertIsNotNone(stored)
        self.assertEqual(stored.snapshot_id, snapshot.snapshot_id)

    def test_compact_fails_without_authorization(self):
        self._add_events(2)
        # Use wrong grant: different intent
        with self.assertRaises(AuthorizationError):
            self.compactor.compact_intent(
                ledger=self.ledger,
                intent_id=self.intent_id,
                grant=self.wrong_grant,
            )
        # Use grant missing 'compact' action
        no_compact_grant = WalletGrant(
            grant_id="no-compact",
            token_id="tok4",
            intent_id=self.intent_id,
            subject=self.actor_id,
            adapter="ledger",
            allowed_actions=("read",),
            granted_capabilities=(),
            target_ids=None,
            caveats=(),
            expires_at="9999-12-31T23:59:59Z",
            status="active",
            parent_grant_id=None,
            created_at="2025-01-01T00:00:00Z",
            metadata={},
        )
        with self.assertRaises(AuthorizationError):
            self.compactor.compact_intent(
                ledger=self.ledger,
                intent_id=self.intent_id,
                grant=no_compact_grant,
            )

    def test_compact_empty_intent(self):
        with self.assertRaises(EmptyIntentError):
            self.compactor.compact_intent(
                ledger=self.ledger,
                intent_id="empty-intent",
                grant=self.empty_grant,
            )

    def test_serialization_roundtrip(self):
        snapshot = CompactedSnapshot(
            snapshot_id="snap-1",
            intent_id="intent-1",
            original_event_ids=["ev1", "ev2"],
            snapshot_state={"obj": {"value": 5}},
            event_count=2,
            compacted_at="2025-01-01T00:00:00Z",
            hash_of_original="abcdef",
            metadata={"key": "val"},
        )
        d = snapshot.to_dict()
        restored = CompactedSnapshot.from_dict(d)
        self.assertEqual(restored, snapshot)

    def test_edge_case_up_to_event_id(self):
        event_ids = self._add_events(4)
        # Compact only first two events
        snapshot = self.compactor.compact_intent(
            ledger=self.ledger,
            intent_id=self.intent_id,
            grant=self.grant,
            up_to_event_id=event_ids[1],
        )
        self.assertEqual(snapshot.event_count, 2)
        self.assertListEqual(snapshot.original_event_ids, event_ids[:2])
        # Only objects 0 and 1 should be in snapshot_state
        self.assertIn("ai://capsule/test-obj-0", snapshot.snapshot_state)
        self.assertIn("ai://capsule/test-obj-1", snapshot.snapshot_state)
        self.assertEqual(len(snapshot.snapshot_state), 2)

    def test_snapshot_storage_and_listing(self):
        self._add_events(2)
        snap1 = self.compactor.compact_intent(
            ledger=self.ledger,
            intent_id=self.intent_id,
            grant=self.grant,
        )
        # Add more events and compact again
        self._add_events(2)
        snap2 = self.compactor.compact_intent(
            ledger=self.ledger,
            intent_id=self.intent_id,
            grant=self.grant,
        )
        snapshots = self.compactor.list_snapshots(self.intent_id)
        self.assertEqual(len(snapshots), 2)
        # newest first
        self.assertEqual(snapshots[0].snapshot_id, snap2.snapshot_id)
        self.assertEqual(snapshots[1].snapshot_id, snap1.snapshot_id)


if __name__ == "__main__":
    unittest.main()
