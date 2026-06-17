"""
Tests for event reconciliation: merge causal events from multiple peers with conflict detection.
"""

import json
import os
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

import pytest

from agent_environment_lab.ai_native.event_reconciliation import (
    ConflictRecord,
    EventReconciliation,
    ReconciledEvent,
    ReconciliationResult,
)


def _make_event(
    object_ref: str = "obj-1",
    event_id: str = "",
    event_type: str = "update",
    actor_id: str = "actor-1",
    causal_parents: List[str] = None,
    state_snapshot: Dict[str, Any] = None,
    peer_id: str = "peer-1",
    timestamp: str = "",
) -> Dict[str, Any]:
    if not event_id:
        event_id = str(uuid.uuid4())
    if causal_parents is None:
        causal_parents = []
    if state_snapshot is None:
        state_snapshot = {"value": 1}
    if not timestamp:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    return {
        "event_id": event_id,
        "event_type": event_type,
        "actor_id": actor_id,
        "object_ref": object_ref,
        "causal_parents": causal_parents,
        "state_snapshot": state_snapshot,
        "peer_id": peer_id,
        "timestamp": timestamp,
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def reconciler(db_path: str) -> EventReconciliation:
    """Create an EventReconciliation instance with a temporary database."""
    return EventReconciliation(db_path=db_path)


# ---------------------------------------------------------------------------
# Success cases
# ---------------------------------------------------------------------------


class TestReconcileSuccess:
    """Tests for successful event reconciliation without conflicts."""

    def test_accept_single_event(self, reconciler: EventReconciliation) -> None:
        """A single event from one peer should be accepted."""
        event = _make_event()
        result = reconciler.reconcile([event], peer_id="peer-1")
        assert len(result.accepted_events) == 1
        assert len(result.rejected_events) == 0
        assert len(result.conflicts) == 0
        assert result.accepted_events[0].event_id == event["event_id"]
        assert result.accepted_events[0].conflict_resolution == "accepted"

    def test_accept_multiple_events_different_objects(
        self, reconciler: EventReconciliation
    ) -> None:
        """Events for different object_refs should all be accepted."""
        events = [
            _make_event(object_ref="obj-1"),
            _make_event(object_ref="obj-2"),
            _make_event(object_ref="obj-3"),
        ]
        result = reconciler.reconcile(events, peer_id="peer-1")
        assert len(result.accepted_events) == 3
        assert len(result.rejected_events) == 0
        assert len(result.conflicts) == 0

    def test_accept_causal_chain_same_peer(
        self, reconciler: EventReconciliation
    ) -> None:
        """A causal chain from the same peer should be accepted."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=[])
        reconciler.reconcile([e1], peer_id="peer-1")

        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["e1"],
            state_snapshot={"value": 2},
        )
        result = reconciler.reconcile([e2], peer_id="peer-1")
        assert len(result.accepted_events) == 1
        assert result.accepted_events[0].event_id == "e2"
        assert len(result.conflicts) == 0

    def test_accept_causal_chain_different_peers(
        self, reconciler: EventReconciliation
    ) -> None:
        """A descendant event from a different peer should be accepted if causal chain is known."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=[])
        reconciler.reconcile([e1], peer_id="peer-1")

        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["e1"],
            state_snapshot={"value": 2},
            peer_id="peer-2",
        )
        result = reconciler.reconcile([e2], peer_id="peer-2")
        assert len(result.accepted_events) == 1
        assert result.accepted_events[0].event_id == "e2"
        assert len(result.conflicts) == 0

    def test_replay_returns_all_events(
        self, reconciler: EventReconciliation
    ) -> None:
        """Replay should return all reconciled events in insertion order."""
        e1 = _make_event(event_id="e1", object_ref="obj-1")
        e2 = _make_event(event_id="e2", object_ref="obj-2")
        reconciler.reconcile([e1], peer_id="peer-1")
        reconciler.reconcile([e2], peer_id="peer-1")

        replay = reconciler.replay()
        assert len(replay) == 2
        assert replay[0].event_id == "e1"
        assert replay[1].event_id == "e2"

    def test_get_reconciled_events_by_object(
        self, reconciler: EventReconciliation
    ) -> None:
        """Should be able to filter reconciled events by object_ref."""
        e1 = _make_event(event_id="e1", object_ref="obj-1")
        e2 = _make_event(event_id="e2", object_ref="obj-2")
        reconciler.reconcile([e1, e2], peer_id="peer-1")

        obj1_events = reconciler.get_reconciled_events(object_ref="obj-1")
        assert len(obj1_events) == 1
        assert obj1_events[0].event_id == "e1"

        obj2_events = reconciler.get_reconciled_events(object_ref="obj-2")
        assert len(obj2_events) == 1
        assert obj2_events[0].event_id == "e2"


# ---------------------------------------------------------------------------
# Conflict detection cases
# ---------------------------------------------------------------------------


class TestConflictDetection:
    """Tests for conflict detection during reconciliation."""

    def test_conflict_divergent_chains(
        self, reconciler: EventReconciliation
    ) -> None:
        """Two events for the same object with different non-ancestor causal chains should conflict."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=["root"])
        reconciler.reconcile([e1], peer_id="peer-1")

        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["root"],
            state_snapshot={"value": 2},
            peer_id="peer-2",
        )
        result = reconciler.reconcile([e2], peer_id="peer-2")
        # Both have same parent "root", so they are siblings -> conflict
        assert len(result.accepted_events) == 0
        assert len(result.conflicts) == 1
        conflict = result.conflicts[0]
        assert conflict.object_ref == "obj-1"
        assert conflict.event_a_id == "e1"
        assert conflict.event_b_id == "e2"
        assert conflict.resolution == "unresolved"

    def test_conflict_no_causal_relationship(
        self, reconciler: EventReconciliation
    ) -> None:
        """Two events with no causal relationship should conflict."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=["a"])
        reconciler.reconcile([e1], peer_id="peer-1")

        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["b"],
            peer_id="peer-2",
        )
        result = reconciler.reconcile([e2], peer_id="peer-2")
        assert len(result.conflicts) == 1

    def test_no_conflict_causal_ancestor(
        self, reconciler: EventReconciliation
    ) -> None:
        """If one event is a causal ancestor of another, no conflict (descendant accepted)."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=[])
        reconciler.reconcile([e1], peer_id="peer-1")

        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["e1"],
            peer_id="peer-2",
        )
        result = reconciler.reconcile([e2], peer_id="peer-2")
        assert len(result.accepted_events) == 1
        assert len(result.conflicts) == 0
        assert result.accepted_events[0].event_id == "e2"

    def test_reject_ancestor_when_descendant_exists(
        self, reconciler: EventReconciliation
    ) -> None:
        """If a descendant already exists, the ancestor should be rejected."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=[])
        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["e1"],
            peer_id="peer-2",
        )
        # Reconcile descendant first
        reconciler.reconcile([e2], peer_id="peer-2")
        # Now try to reconcile ancestor
        result = reconciler.reconcile([e1], peer_id="peer-1")
        assert len(result.accepted_events) == 0
        assert len(result.rejected_events) == 1
        assert result.rejected_events[0].event_id == "e1"
        assert result.rejected_events[0].conflict_resolution == "rejected"

    def test_skip_duplicate_event_id(
        self, reconciler: EventReconciliation
    ) -> None:
        """Events with an already-known event_id should be silently skipped."""
        e1 = _make_event(event_id="dup-id", object_ref="obj-1")
        reconciler.reconcile([e1], peer_id="peer-1")

        e2 = _make_event(
            event_id="dup-id",
            object_ref="obj-1",
            state_snapshot={"value": 99},
            peer_id="peer-2",
        )
        result = reconciler.reconcile([e2], peer_id="peer-2")
        assert len(result.accepted_events) == 0
        assert len(result.rejected_events) == 0
        assert len(result.conflicts) == 0


# ---------------------------------------------------------------------------
# Conflict resolution cases
# ---------------------------------------------------------------------------


class TestConflictResolution:
    """Tests for resolving previously detected conflicts."""

    def test_resolve_accept_a(self, reconciler: EventReconciliation) -> None:
        """Resolving a conflict by accepting event A should update resolutions."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=["root"])
        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["root"],
            peer_id="peer-2",
        )
        result = reconciler.reconcile([e1], peer_id="peer-1")
        result2 = reconciler.reconcile([e2], peer_id="peer-2")
        assert len(result2.conflicts) == 1
        conflict_id = result2.conflicts[0].conflict_id

        success = reconciler.resolve_conflict(conflict_id, "accepted_a")
        assert success is True

        # Check event resolutions
        e1_reconciled = reconciler.get_reconciled_events(object_ref="obj-1")
        resolutions = {e.event_id: e.conflict_resolution for e in e1_reconciled}
        assert resolutions.get("e1") == "accepted"
        assert resolutions.get("e2") == "rejected"

        # Check conflict record
        conflicts = reconciler.get_conflicts()
        assert len(conflicts) == 1
        assert conflicts[0].resolution == "accepted_a"

    def test_resolve_accept_b(self, reconciler: EventReconciliation) -> None:
        """Resolving a conflict by accepting event B should update resolutions."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=["root"])
        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["root"],
            peer_id="peer-2",
        )
        reconciler.reconcile([e1], peer_id="peer-1")
        result = reconciler.reconcile([e2], peer_id="peer-2")
        conflict_id = result.conflicts[0].conflict_id

        success = reconciler.resolve_conflict(conflict_id, "accepted_b")
        assert success is True

        e1_reconciled = reconciler.get_reconciled_events(object_ref="obj-1")
        resolutions = {e.event_id: e.conflict_resolution for e in e1_reconciled}
        assert resolutions.get("e1") == "rejected"
        assert resolutions.get("e2") == "accepted"

    def test_resolve_merge(self, reconciler: EventReconciliation) -> None:
        """Resolving a conflict by merging should mark both as merged."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=["root"])
        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["root"],
            peer_id="peer-2",
        )
        reconciler.reconcile([e1], peer_id="peer-1")
        result = reconciler.reconcile([e2], peer_id="peer-2")
        conflict_id = result.conflicts[0].conflict_id

        success = reconciler.resolve_conflict(conflict_id, "merged")
        assert success is True

        e1_reconciled = reconciler.get_reconciled_events(object_ref="obj-1")
        resolutions = {e.event_id: e.conflict_resolution for e in e1_reconciled}
        assert resolutions.get("e1") == "merged"
        assert resolutions.get("e2") == "merged"

    def test_resolve_nonexistent_conflict(
        self, reconciler: EventReconciliation
    ) -> None:
        """Resolving a nonexistent conflict should return False."""
        success = reconciler.resolve_conflict("nonexistent-id", "accepted_a")
        assert success is False

    def test_resolve_invalid_resolution(
        self, reconciler: EventReconciliation
    ) -> None:
        """Using an invalid resolution string should raise ValueError."""
        with pytest.raises(ValueError, match="Invalid resolution"):
            reconciler.resolve_conflict("some-id", "invalid_option")


# ---------------------------------------------------------------------------
# Denial / failure cases
# ---------------------------------------------------------------------------


class TestDenialFailure:
    """Tests for denial and failure scenarios."""

    def test_reconcile_empty_events(self, reconciler: EventReconciliation) -> None:
        """Reconciling an empty list should produce an empty result."""
        result = reconciler.reconcile([], peer_id="peer-1")
        assert len(result.accepted_events) == 0
        assert len(result.rejected_events) == 0
        assert len(result.conflicts) == 0

    def test_reconcile_missing_fields(self, reconciler: EventReconciliation) -> None:
        """Events with missing fields should still be processed with defaults."""
        event = {
            "event_id": "e1",
            # missing event_type, actor_id, etc.
        }
        result = reconciler.reconcile([event], peer_id="peer-1")
        # Should accept with empty defaults
        assert len(result.accepted_events) == 1
        assert result.accepted_events[0].event_id == "e1"
        assert result.accepted_events[0].event_type == ""
        assert result.accepted_events[0].actor_id == ""

    def test_get_conflicts_empty(self, reconciler: EventReconciliation) -> None:
        """Getting conflicts when none exist should return empty list."""
        conflicts = reconciler.get_conflicts()
        assert len(conflicts) == 0

    def test_get_conflicts_filtered(self, reconciler: EventReconciliation) -> None:
        """Filtering conflicts by object_ref should work."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=["root"])
        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["root"],
            peer_id="peer-2",
        )
        e3 = _make_event(event_id="e3", object_ref="obj-2", causal_parents=["root"])
        e4 = _make_event(
            event_id="e4",
            object_ref="obj-2",
            causal_parents=["root"],
            peer_id="peer-2",
        )
        reconciler.reconcile([e1], peer_id="peer-1")
        reconciler.reconcile([e2], peer_id="peer-2")
        reconciler.reconcile([e3], peer_id="peer-1")
        reconciler.reconcile([e4], peer_id="peer-2")

        obj1_conflicts = reconciler.get_conflicts(object_ref="obj-1")
        assert len(obj1_conflicts) == 1
        assert obj1_conflicts[0].object_ref == "obj-1"

        obj2_conflicts = reconciler.get_conflicts(object_ref="obj-2")
        assert len(obj2_conflicts) == 1
        assert obj2_conflicts[0].object_ref == "obj-2"

    def test_get_conflicts_by_resolution(
        self, reconciler: EventReconciliation
    ) -> None:
        """Filtering conflicts by resolution should work."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=["root"])
        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["root"],
            peer_id="peer-2",
        )
        reconciler.reconcile([e1], peer_id="peer-1")
        result = reconciler.reconcile([e2], peer_id="peer-2")
        conflict_id = result.conflicts[0].conflict_id
        reconciler.resolve_conflict(conflict_id, "accepted_a")

        unresolved = reconciler.get_conflicts(resolution="unresolved")
        assert len(unresolved) == 0

        resolved = reconciler.get_conflicts(resolution="accepted_a")
        assert len(resolved) == 1


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases in event reconciliation."""

    def test_same_event_from_two_peers(
        self, reconciler: EventReconciliation
    ) -> None:
        """The same event_id from two peers should only be accepted once."""
        e1 = _make_event(event_id="e1", object_ref="obj-1")
        reconciler.reconcile([e1], peer_id="peer-1")
        result = reconciler.reconcile([e1], peer_id="peer-2")
        assert len(result.accepted_events) == 0
        assert len(result.rejected_events) == 0
        assert len(result.conflicts) == 0

    def test_deep_causal_chain(
        self, reconciler: EventReconciliation
    ) -> None:
        """A deep causal chain should be correctly resolved."""
        events = []
        prev_id = ""
        for i in range(10):
            eid = f"e{i}"
            parents = [prev_id] if prev_id else []
            events.append(
                _make_event(
                    event_id=eid,
                    object_ref="obj-1",
                    causal_parents=parents,
                    state_snapshot={"value": i},
                )
            )
            prev_id = eid

        # Reconcile in reverse order to test ancestor detection
        for e in reversed(events):
            reconciler.reconcile([e], peer_id="peer-1")

        reconciled = reconciler.get_reconciled_events(object_ref="obj-1")
        # All should be accepted
        assert len(reconciled) == 10
        for r in reconciled:
            assert r.conflict_resolution == "accepted"

    def test_multiple_conflicts_same_object(
        self, reconciler: EventReconciliation
    ) -> None:
        """Multiple conflicting events for the same object should all be recorded."""
        e1 = _make_event(event_id="e1", object_ref="obj-1", causal_parents=["a"])
        e2 = _make_event(
            event_id="e2",
            object_ref="obj-1",
            causal_parents=["b"],
            peer_id="peer-2",
        )
        e3 = _make_event(
            event_id="e3",
            object_ref="obj-1",
            causal_parents=["c"],
            peer_id="peer-3",
        )
        reconciler.reconcile([e1], peer_id="peer-1")
        reconciler.reconcile([e2], peer_id="peer-2")
        result = reconciler.reconcile([e3], peer_id="peer-3")
        # e3 conflicts with both e1 and e2
        assert len(result.conflicts) == 2

    def test_close_and_reopen(self, db_path: str) -> None:
        """Events should persist after closing and reopening the reconciler."""
        reconciler1 = EventReconciliation(db_path=db_path)
        e1 = _make_event(event_id="e1", object_ref="obj-1")
        reconciler1.reconcile([e1], peer_id="peer-1")
        reconciler1.close()

        reconciler2 = EventReconciliation(db_path=db_path)
        events = reconciler2.get_reconciled_events()
        assert len(events) == 1
        assert events[0].event_id == "e1"
        reconciler2.close()

    def test_large_state_snapshot(
        self, reconciler: EventReconciliation
    ) -> None:
        """Large state snapshots should be handled correctly."""
        large_state = {"data": "x" * 10000}
        e1 = _make_event(
            event_id="e1",
            object_ref="obj-1",
            state_snapshot=large_state,
        )
        result = reconciler.reconcile([e1], peer_id="peer-1")
        assert len(result.accepted_events) == 1
        assert result.accepted_events[0].state_snapshot == large_state
