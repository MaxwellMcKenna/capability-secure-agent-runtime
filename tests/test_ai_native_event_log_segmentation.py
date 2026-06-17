"""
Tests for event log segmentation module.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import pytest

from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.event_log_segmentation import (
    AuthorizationError,
    InvalidSegmentationPolicyError,
    InvalidStateTransitionError,
    SegmentationCriterion,
    SegmentationPolicy,
    Segment,
    Segmenter,
    SegmentNotFoundError,
    SegmentStore,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_ledger() -> CausalLedger:
    ledger = CausalLedger(":memory:")
    # Add a few events with different object_refs and metadata.
    ledger.append(
        event_type="test.event",
        actor_id="actor-a",
        intent_id="int-1",
        object_ref="ai://capsule/cap1",
        authority_ref="ai://principal/admin",
        metadata={"mission_id": "mission-1", "trust_zone": "zone-a"},
        evidence={"data": "a"},
    )
    ledger.append(
        event_type="test.event",
        actor_id="actor-b",
        intent_id="int-2",
        object_ref="ai://capsule/cap2",
        authority_ref="ai://principal/admin",
        metadata={"mission_id": "mission-1", "trust_zone": "zone-b"},
        evidence={"data": "b"},
    )
    ledger.append(
        event_type="test.event",
        actor_id="actor-c",
        intent_id="int-3",
        object_ref="ai://capsule/cap1",
        authority_ref="ai://principal/admin",
        metadata={"mission_id": "mission-2", "trust_zone": "zone-a"},
        evidence={"data": "c"},
    )
    return ledger


def _create_segmenter() -> Segmenter:
    return Segmenter(_create_ledger())


def _valid_capability_proof() -> dict:
    return {"capabilities": ["segment.read"]}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSegmentationCriterion:
    def test_object_criterion(self):
        ledger = _create_ledger()
        events = ledger.replay()
        criterion = SegmentationCriterion("object", "ai://capsule/cap1")
        matched = [e for e in events if criterion.matches(e)]
        assert len(matched) == 2
        assert matched[0].object_ref == "ai://capsule/cap1"

    def test_mission_criterion(self):
        ledger = _create_ledger()
        events = ledger.replay()
        criterion = SegmentationCriterion("mission", "mission-1")
        matched = [e for e in events if criterion.matches(e)]
        assert len(matched) == 2

    def test_trust_zone_criterion(self):
        ledger = _create_ledger()
        events = ledger.replay()
        criterion = SegmentationCriterion("trust_zone", "zone-b")
        matched = [e for e in events if criterion.matches(e)]
        assert len(matched) == 1
        assert matched[0].metadata["trust_zone"] == "zone-b"

    def test_time_window_criterion(self):
        now = datetime.now(timezone.utc)
        ledger = CausalLedger(":memory:")
        # Create events at two different times
        ledger.append(
            event_type="t",
            actor_id="x",
            intent_id="i",
            object_ref="ai://capsule/c1",
            authority_ref="ai://principal/p1",
        )
        # Very short sleep to ensure different timestamps
        time.sleep(0.02)
        ledger.append(
            event_type="t",
            actor_id="x",
            intent_id="i",
            object_ref="ai://capsule/c2",
            authority_ref="ai://principal/p1",
        )
        events = ledger.replay()
        ts1 = events[0].created_at
        ts2 = events[1].created_at
        # Window covering both events
        criterion1 = SegmentationCriterion(
            "time_window", {"start": ts1, "end": ts2}
        )
        assert criterion1.matches(events[0])
        assert criterion1.matches(events[1])
        # Window before first event
        early_end = (datetime.fromisoformat(ts1.replace("Z", "+00:00")) -
                     time.resolution).isoformat()
        criterion2 = SegmentationCriterion(
            "time_window", {"start": "2000-01-01T00:00:00Z", "end": early_end}
        )
        assert not criterion2.matches(events[0])
        assert not criterion2.matches(events[1])

    def test_proof_criterion(self):
        ledger = CausalLedger(":memory:")
        ledger.append(
            event_type="proof",
            actor_id="p",
            intent_id="i",
            object_ref="ai://proof/proof1",
            authority_ref="ai://principal/p1",
            metadata={"proof_ref": "proof-abc"},
        )
        events = ledger.replay()
        criterion = SegmentationCriterion("proof", "proof-abc")
        assert criterion.matches(events[0])

    def test_invalid_criterion_type(self):
        with pytest.raises(InvalidSegmentationPolicyError):
            SegmentationCriterion("unknown", "value")

    def test_compaction_policy_does_not_match_events(self):
        criterion = SegmentationCriterion("compaction_policy", "policy-1")
        # Should not match any event directly.
        assert not criterion.matches(None)


class TestSegmentationPolicy:
    def test_valid_policy(self):
        policy = SegmentationPolicy(
            policy_id="p1",
            criteria=[SegmentationCriterion("object", "ai://capsule/cap1")],
        )
        assert policy.policy_id == "p1"

    def test_invalid_criterion_in_policy_raises(self):
        with pytest.raises(InvalidSegmentationPolicyError):
            SegmentationPolicy(
                policy_id="p1",
                criteria=[SegmentationCriterion("bad", "x")],
            )


class TestSegment:
    def test_state_transitions(self):
        seg = Segment(segment_id="s1", criterion_type="object", criterion_value="val")
        assert seg.state == "collecting"
        seg.mark_built()
        assert seg.state == "built"
        seg.mark_finalized()
        assert seg.state == "finalized"
        seg.mark_compacted()
        assert seg.state == "compacted"
        with pytest.raises(InvalidStateTransitionError):
            seg.mark_finalized()

    def test_serialization(self):
        seg = Segment(
            segment_id="s1",
            criterion_type="object",
            criterion_value="ai://capsule/cap1",
            event_ids=["e1", "e2"],
            state="finalized",
        )
        data = seg.to_dict()
        seg2 = Segment.from_dict(data)
        assert seg2.segment_id == seg.segment_id
        assert seg2.criterion_type == seg.criterion_type
        assert seg2.event_ids == seg.event_ids
        assert seg2.state == seg.state


class TestSegmentStore:
    def test_add_get(self):
        store = SegmentStore()
        seg = Segment(segment_id="s1", criterion_type="object", criterion_value="x")
        store.add(seg)
        assert store.get("s1") is seg
        assert store.require("s1") is seg
        with pytest.raises(SegmentNotFoundError):
            store.require("nonexistent")

    def test_list_filter(self):
        store = SegmentStore()
        seg1 = Segment(segment_id="s1", criterion_type="object", criterion_value="x")
        seg2 = Segment(segment_id="s2", criterion_type="mission", criterion_value="y")
        store.add(seg1)
        store.add(seg2)
        obj_segs = store.list(criterion_type="object")
        assert len(obj_segs) == 1
        assert obj_segs[0] is seg1

    def test_delete(self):
        store = SegmentStore()
        seg = Segment(segment_id="s1", criterion_type="object", criterion_value="x")
        store.add(seg)
        assert store.delete("s1")
        assert store.get("s1") is None
        assert not store.delete("s1")


class TestSegmenter:
    def test_segment_by_object(self):
        segmenter = _create_segmenter()
        policy = SegmentationPolicy(
            policy_id="p-obj",
            criteria=[SegmentationCriterion("object", "ai://capsule/cap1")],
        )
        segments = segmenter.segment(policy, _valid_capability_proof())
        assert len(segments) == 1
        seg = segments[0]
        assert seg.criterion_type == "object"
        assert seg.criterion_value == "ai://capsule/cap1"
        assert len(seg.event_ids) == 2

    def test_segment_by_mission(self):
        segmenter = _create_segmenter()
        policy = SegmentationPolicy(
            policy_id="p-mission",
            criteria=[SegmentationCriterion("mission", "mission-1")],
        )
        segments = segmenter.segment(policy, _valid_capability_proof())
        assert len(segments) == 1
        seg = segments[0]
        assert seg.criterion_type == "mission"
        assert len(seg.event_ids) == 2

    def test_segment_by_trust_zone(self):
        segmenter = _create_segmenter()
        policy = SegmentationPolicy(
            policy_id="p-zone",
            criteria=[SegmentationCriterion("trust_zone", "zone-a")],
        )
        segments = segmenter.segment(policy, _valid_capability_proof())
        assert len(segments) == 1
        seg = segments[0]
        assert seg.criterion_type == "trust_zone"
        # Two events with zone-a: event1 and event3
        assert len(seg.event_ids) == 2

    def test_segment_by_time_window(self):
        ledger = CausalLedger(":memory:")
        ledger.append(
            event_type="t",
            actor_id="a",
            intent_id="i",
            object_ref="ai://capsule/x",
            authority_ref="ai://principal/p",
        )
        events = ledger.replay()
        ts = events[0].created_at
        policy = SegmentationPolicy(
            policy_id="p-time",
            criteria=[
                SegmentationCriterion("time_window", {"start": ts, "end": ts})
            ],
        )
        segmenter = Segmenter(ledger)
        segments = segmenter.segment(policy, _valid_capability_proof())
        assert len(segments) == 1
        seg = segments[0]
        assert seg.criterion_type == "time_window"
        assert len(seg.event_ids) == 1

    def test_segment_by_proof(self):
        ledger = CausalLedger(":memory:")
        ledger.append(
            event_type="proof",
            actor_id="p",
            intent_id="i",
            object_ref="ai://proof/p1",
            authority_ref="ai://principal/p",
            metadata={"proof_ref": "proof-123"},
        )
        ledger.append(
            event_type="other",
            actor_id="p",
            intent_id="i",
            object_ref="ai://capsule/c",
            authority_ref="ai://principal/p",
            metadata={},
        )
        policy = SegmentationPolicy(
            policy_id="p-proof",
            criteria=[SegmentationCriterion("proof", "proof-123")],
        )
        segmenter = Segmenter(ledger)
        segments = segmenter.segment(policy, _valid_capability_proof())
        assert len(segments) == 1
        seg = segments[0]
        assert seg.criterion_type == "proof"
        assert len(seg.event_ids) == 1

    def test_segment_multiple_criteria(self):
        segmenter = _create_segmenter()
        policy = SegmentationPolicy(
            policy_id="p-multi",
            criteria=[
                SegmentationCriterion("object", "ai://capsule/cap1"),
                SegmentationCriterion("mission", "mission-2"),
            ],
        )
        segments = segmenter.segment(policy, _valid_capability_proof())
        # We expect two segments: one object, one mission
        types = {s.criterion_type for s in segments}
        assert "object" in types
        assert "mission" in types
        # object segment should have 2 events, mission "mission-2" should have 1
        obj_seg = [s for s in segments if s.criterion_type == "object"][0]
        assert len(obj_seg.event_ids) == 2

    def test_segment_with_compaction_policy(self):
        segmenter = _create_segmenter()
        policy = SegmentationPolicy(
            policy_id="p-comp",
            criteria=[
                SegmentationCriterion("compaction_policy", "compact-1"),
            ],
        )
        segments = segmenter.segment(policy, _valid_capability_proof())
        assert len(segments) == 1
        seg = segments[0]
        assert seg.criterion_type == "compaction_policy"
        assert seg.criterion_value == "compact-1"
        # Should contain all events
        assert len(seg.event_ids) == 3

    def test_empty_ledger_returns_empty(self):
        ledger = CausalLedger(":memory:")
        segmenter = Segmenter(ledger)
        policy = SegmentationPolicy(
            policy_id="p-empty",
            criteria=[SegmentationCriterion("object", "ai://capsule/x")],
        )
        segments = segmenter.segment(policy, _valid_capability_proof())
        assert segments == []

    # ------------------------------------------------------------------
    # Authority / denial tests
    # ------------------------------------------------------------------

    def test_authorization_denied_missing_capability(self):
        segmenter = _create_segmenter()
        policy = SegmentationPolicy(
            policy_id="p-auth",
            criteria=[SegmentationCriterion("object", "ai://capsule/cap1")],
        )
        with pytest.raises(AuthorizationError):
            segmenter.segment(policy)  # no proof
        with pytest.raises(AuthorizationError):
            segmenter.segment(policy, {"capabilities": []})

    def test_finalize_without_authority(self):
        segmenter = _create_segmenter()
        seg = Segment(segment_id="s1", criterion_type="object", criterion_value="v")
        seg.mark_built()
        segmenter._store.add(seg)
        with pytest.raises(AuthorizationError):
            segmenter.finalize_segment("s1")  # no proof

    def test_finalize_invalid_transition(self):
        segmenter = _create_segmenter()
        seg = Segment(segment_id="s1", criterion_type="object", criterion_value="v")
        seg.mark_finalized()  # already finalized
        segmenter._store.add(seg)
        with pytest.raises(InvalidStateTransitionError):
            segmenter.finalize_segment("s1", _valid_capability_proof())

    def test_compact_without_authority(self):
        segmenter = _create_segmenter()
        seg = Segment(segment_id="s1", criterion_type="object", criterion_value="v")
        seg.mark_built()
        segmenter._store.add(seg)
        # We don't have a real compactor; but we need to test authorization first.
        with pytest.raises(AuthorizationError):
            segmenter.compact_segment("s1", None, None, capability_proof=None)

    def test_compact_nonexistent_segment(self):
        segmenter = _create_segmenter()
        with pytest.raises(SegmentNotFoundError):
            segmenter.compact_segment("nonexistent", None, None,
                                      capability_proof=_valid_capability_proof())

    # Edge case: invalid policy
    def test_empty_policy_raises(self):
        segmenter = _create_segmenter()
        policy = SegmentationPolicy(policy_id="p-empty", criteria=[])
        with pytest.raises(InvalidSegmentationPolicyError):
            segmenter.segment(policy, _valid_capability_proof())

    def test_segment_serialization_roundtrip(self):
        segmenter = _create_segmenter()
        policy = SegmentationPolicy(
            policy_id="p-serial",
            criteria=[SegmentationCriterion("object", "ai://capsule/cap1")],
        )
        segmenter.segment(policy, _valid_capability_proof())
        dicts = segmenter.to_dicts()
        # Reconstruct new segmenter from dicts
        new_ledger = _create_ledger()
        segmenter2 = Segmenter.from_dicts(new_ledger, dicts)
        segments2 = segmenter2.list_segments()
        assert len(segments2) == 1
        seg = segments2[0]
        assert seg.criterion_type == "object"
        assert len(seg.event_ids) == 2


# ---------------------------------------------------------------------------
# Run tests
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    pytest.main([__file__])
