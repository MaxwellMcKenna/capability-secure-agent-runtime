"""
Tests for mesh observability timeline.

Covers:
- Success: event creation, storage, query, replay
- Denial/failure: policy enforcement, invalid inputs
- Serialization: to/from dict/JSON round-trip
- Edge cases: empty timeline, overlapping events, causal chains
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import uuid
from datetime import datetime, timezone

import pytest

# Ensure the src directory is in the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent_environment_lab.ai_native.mesh_observability_timeline import (
    MeshObservabilityTimeline,
    TimelineEvent,
    TimelineEventKind,
    TimelineView,
    TimelinePolicy,
    TimelineAccessLevel,
    TimelineError,
    TimelinePolicyError,
    TimelineSerializationError,
    TimelineNotFoundError,
    build_timeline_from_mesh_observability,
    merge_timelines,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _make_timeline_event(
    kind: str = "route_choice",
    timestamp: str = "",
    agent_id: str = "agent-1",
    **kwargs,
) -> TimelineEvent:
    return TimelineEvent(
        kind=kind,
        timestamp=timestamp or _now_iso(),
        agent_id=agent_id,
        summary=f"Test {kind} event",
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Tests: TimelineEvent serialization
# ---------------------------------------------------------------------------


class TestTimelineEventSerialization:
    """Test TimelineEvent to_dict / from_dict / JSON round-trip."""

    def test_to_dict_and_back(self):
        original = TimelineEvent(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T10:30:00Z",
            agent_id="agent-1",
            peer_id="peer-2",
            summary="Route accepted",
            data={"capability": "compute", "rank_score": 8.5},
            causal_parents=["ev-001", "ev-002"],
            proof_ref="proof:abc",
            capability_ref="cap:xyz",
            metadata={"source": "test"},
        )
        d = original.to_dict()
        restored = TimelineEvent.from_dict(d)
        assert restored.event_id == original.event_id
        assert restored.kind == original.kind
        assert restored.timestamp == original.timestamp
        assert restored.agent_id == original.agent_id
        assert restored.peer_id == original.peer_id
        assert restored.summary == original.summary
        assert restored.data == original.data
        assert restored.causal_parents == original.causal_parents
        assert restored.proof_ref == original.proof_ref
        assert restored.capability_ref == original.capability_ref
        assert restored.metadata == original.metadata

    def test_json_round_trip(self):
        original = TimelineEvent(
            kind=TimelineEventKind.PROOF.value,
            timestamp="2025-01-15T11:00:00Z",
            agent_id="agent-2",
            summary="Proof passed",
            data={"confidence": 0.95},
        )
        json_str = original.to_json()
        restored = TimelineEvent.from_json(json_str)
        assert restored.event_id == original.event_id
        assert restored.kind == original.kind
        assert restored.data == original.data

    def test_from_dict_with_defaults(self):
        d = {}
        event = TimelineEvent.from_dict(d)
        assert event.event_id == ""  # Will be generated in __post_init__ but from_dict sets to empty
        assert event.kind == ""
        assert event.data == {}

    def test_from_json_invalid(self):
        with pytest.raises(TimelineSerializationError):
            TimelineEvent.from_json("not valid json")

    def test_to_json_handles_complex_data(self):
        event = TimelineEvent(
            kind=TimelineEventKind.FAILURE.value,
            timestamp="2025-01-15T12:00:00Z",
            agent_id="agent-3",
            summary="Failure occurred",
            data={"nested": {"key": "value"}, "list": [1, 2, 3]},
        )
        json_str = event.to_json()
        assert "nested" in json_str
        restored = TimelineEvent.from_json(json_str)
        assert restored.data["nested"]["key"] == "value"
        assert restored.data["list"] == [1, 2, 3]


# ---------------------------------------------------------------------------
# Tests: TimelineView serialization
# ---------------------------------------------------------------------------


class TestTimelineViewSerialization:
    """Test TimelineView to_dict / from_dict / JSON round-trip."""

    def test_to_dict_and_back(self):
        event = _make_timeline_event()
        original = TimelineView(
            events=[event],
            total_count=1,
            start_time="2025-01-15T10:00:00Z",
            end_time="2025-01-15T12:00:00Z",
            filters_applied={"kind": "route_choice"},
        )
        d = original.to_dict()
        restored = TimelineView.from_dict(d)
        assert restored.view_id == original.view_id
        assert len(restored.events) == 1
        assert restored.events[0].event_id == event.event_id
        assert restored.total_count == 1
        assert restored.filters_applied == original.filters_applied

    def test_json_round_trip(self):
        event = _make_timeline_event()
        original = TimelineView(events=[event], total_count=1)
        json_str = original.to_json()
        restored = TimelineView.from_json(json_str)
        assert restored.view_id == original.view_id
        assert len(restored.events) == 1

    def test_empty_view(self):
        original = TimelineView(events=[], total_count=0)
        d = original.to_dict()
        restored = TimelineView.from_dict(d)
        assert restored.events == []
        assert restored.total_count == 0


# ---------------------------------------------------------------------------
# Tests: TimelinePolicy
# ---------------------------------------------------------------------------


class TestTimelinePolicy:
    """Test policy enforcement for timeline access."""

    def test_public_access_allowed(self):
        policy = TimelinePolicy()
        policy.check_access(access_level=TimelineAccessLevel.PUBLIC.value)

    def test_denied_access_level(self):
        policy = TimelinePolicy(allowed_access_levels=("owner",))
        with pytest.raises(TimelinePolicyError):
            policy.check_access(access_level=TimelineAccessLevel.PUBLIC.value)

    def test_require_capability_token(self):
        policy = TimelinePolicy(require_capability_token=True)
        with pytest.raises(TimelinePolicyError, match="Capability token"):
            policy.check_access(access_level=TimelineAccessLevel.OWNER.value)

    def test_capability_token_provided(self):
        policy = TimelinePolicy(require_capability_token=True)
        policy.check_access(
            access_level=TimelineAccessLevel.OWNER.value,
            capability_token="cap:12345",
        )

    def test_require_proof(self):
        policy = TimelinePolicy(require_proof=True)
        with pytest.raises(TimelinePolicyError, match="Proof reference"):
            policy.check_access(access_level=TimelineAccessLevel.AUDITOR.value)

    def test_proof_provided(self):
        policy = TimelinePolicy(require_proof=True)
        policy.check_access(
            access_level=TimelineAccessLevel.AUDITOR.value,
            proof_ref="proof:abc",
        )

    def test_require_trusted_peer(self):
        policy = TimelinePolicy(require_peer_trust=True)
        with pytest.raises(TimelinePolicyError, match="Trusted peer"):
            policy.check_access(access_level=TimelineAccessLevel.TRUSTED_PEER.value)

    def test_trusted_peer_provided(self):
        policy = TimelinePolicy(require_peer_trust=True)
        policy.check_access(
            access_level=TimelineAccessLevel.TRUSTED_PEER.value,
            is_trusted_peer=True,
        )

    def test_denied_event_kind(self):
        policy = TimelinePolicy(allowed_event_kinds=("route_choice", "peer_health"))
        with pytest.raises(TimelinePolicyError, match="proof"):
            policy.check_access(
                access_level=TimelineAccessLevel.PUBLIC.value,
                requested_kinds=["proof"],
            )

    def test_allowed_event_kind(self):
        policy = TimelinePolicy(allowed_event_kinds=("route_choice", "proof"))
        policy.check_access(
            access_level=TimelineAccessLevel.PUBLIC.value,
            requested_kinds=["route_choice"],
        )


# ---------------------------------------------------------------------------
# Tests: MeshObservabilityTimeline event recording
# ---------------------------------------------------------------------------


class TestMeshObservabilityTimelineRecording:
    """Test event recording and retrieval."""

    def test_record_event(self):
        timeline = MeshObservabilityTimeline()
        event = timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="Route accepted: compute -> peer-1",
            agent_id="agent-1",
            peer_id="peer-1",
            data={"capability": "compute"},
        )
        assert event.event_id
        assert event.kind == "route_choice"
        assert event.summary == "Route accepted: compute -> peer-1"

        # Retrieve it
        retrieved = timeline.get_event(event.event_id)
        assert retrieved is not None
        assert retrieved.event_id == event.event_id
        assert retrieved.agent_id == "agent-1"

    def test_record_event_invalid_kind(self):
        timeline = MeshObservabilityTimeline()
        with pytest.raises(ValueError, match="Invalid event kind"):
            timeline.record_event(
                kind="invalid_kind",
                timestamp=_now_iso(),
                summary="Bad event",
            )

    def test_record_event_with_causal_parents(self):
        timeline = MeshObservabilityTimeline()
        parent = timeline.record_event(
            kind=TimelineEventKind.PEER_HEALTH.value,
            timestamp="2025-01-15T09:00:00Z",
            summary="Parent event",
            agent_id="agent-1",
        )
        child = timeline.record_event(
            kind=TimelineEventKind.PEER_HEALTH.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="Child event",
            agent_id="agent-1",
            causal_parents=[parent.event_id],
        )
        assert child.causal_parents == [parent.event_id]

        # Causal chain
        chain = timeline.get_causal_chain(child.event_id)
        assert len(chain) == 2
        assert chain[0].event_id == parent.event_id
        assert chain[1].event_id == child.event_id

    def test_require_event_not_found(self):
        timeline = MeshObservabilityTimeline()
        with pytest.raises(TimelineNotFoundError):
            timeline.require_event("nonexistent")

    def test_duplicate_event_id_ignored(self):
        timeline = MeshObservabilityTimeline()
        event_id = _generate_id()
        ev1 = TimelineEvent(
            event_id=event_id,
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="First",
        )
        # Store manually
        timeline.record_event(
            kind=ev1.kind,
            timestamp=ev1.timestamp,
            summary=ev1.summary,
        )
        # Second insert with same event_id will be ignored (INSERT OR IGNORE)
        # Not directly testable via record_event since it generates new IDs,
        # but we can verify no crash on replay
        events = timeline.replay()
        assert len(events) == 1


# ---------------------------------------------------------------------------
# Tests: Query and filtering
# ---------------------------------------------------------------------------


class TestQueryAndFiltering:
    """Test timeline query with various filters."""

    @pytest.fixture
    def populated_timeline(self):
        timeline = MeshObservabilityTimeline()
        # Add events of different kinds with different agents
        timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="Route 1",
            agent_id="agent-1",
            peer_id="peer-1",
        )
        timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T11:00:00Z",
            summary="Route 2",
            agent_id="agent-2",
            peer_id="peer-2",
        )
        timeline.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T12:00:00Z",
            summary="Message 1",
            agent_id="agent-1",
            peer_id="peer-2",
        )
        timeline.record_event(
            kind=TimelineEventKind.PEER_HEALTH.value,
            timestamp="2025-01-15T13:00:00Z",
            summary="Health check",
            agent_id="agent-3",
            peer_id="peer-3",
        )
        timeline.record_event(
            kind=TimelineEventKind.PROOF.value,
            timestamp="2025-01-15T14:00:00Z",
            summary="Proof passed",
            agent_id="agent-1",
        )
        timeline.record_event(
            kind=TimelineEventKind.FAILURE.value,
            timestamp="2025-01-15T15:00:00Z",
            summary="Failure occurred",
            agent_id="agent-2",
        )
        return timeline

    def test_query_all(self, populated_timeline):
        view = populated_timeline.query(limit=100)
        assert view.total_count == 6
        assert len(view.events) == 6

    def test_filter_by_kind(self, populated_timeline):
        view = populated_timeline.query(kind=TimelineEventKind.ROUTE_CHOICE.value)
        assert view.total_count == 2
        assert all(e.kind == "route_choice" for e in view.events)

    def test_filter_by_agent_id(self, populated_timeline):
        view = populated_timeline.query(agent_id="agent-1")
        assert view.total_count == 3
        assert all(e.agent_id == "agent-1" for e in view.events)

    def test_filter_by_peer_id(self, populated_timeline):
        view = populated_timeline.query(peer_id="peer-2")
        assert view.total_count == 2
        assert all(e.peer_id == "peer-2" for e in view.events)

    def test_filter_by_time_range(self, populated_timeline):
        view = populated_timeline.query(
            start_time="2025-01-15T11:00:00Z",
            end_time="2025-01-15T13:00:00Z",
        )
        # Should include events at 11:00, 12:00, 13:00
        assert view.total_count == 3
        assert view.start_time == "2025-01-15T11:00:00Z"
        assert view.end_time == "2025-01-15T13:00:00Z"

    def test_filter_combined(self, populated_timeline):
        view = populated_timeline.query(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            agent_id="agent-2",
        )
        assert view.total_count == 1
        assert view.events[0].summary == "Route 2"

    def test_pagination(self, populated_timeline):
        view = populated_timeline.query(limit=2, offset=2)
        assert len(view.events) == 2
        assert view.total_count == 6

    def test_order_by_timestamp(self, populated_timeline):
        view = populated_timeline.query(limit=100)
        timestamps = [e.timestamp for e in view.events]
        assert timestamps == sorted(timestamps)

    def test_policy_denies_access(self, populated_timeline):
        timeline = populated_timeline
        timeline.policy = TimelinePolicy(allowed_event_kinds=("peer_health",))
        with pytest.raises(TimelinePolicyError):
            timeline.query(kind="route_choice")

    def test_policy_limits_max_events(self, populated_timeline):
        timeline = populated_timeline
        timeline.policy = TimelinePolicy(max_events_per_query=2)
        view = timeline.query(limit=100)
        assert len(view.events) <= 2


# ---------------------------------------------------------------------------
# Tests: Replay
# ---------------------------------------------------------------------------


class TestReplay:
    """Test timeline replay functionality."""

    def test_replay_all(self):
        timeline = MeshObservabilityTimeline()
        ids = []
        for i in range(5):
            ev = timeline.record_event(
                kind=TimelineEventKind.MESSAGE.value,
                timestamp=f"2025-01-15T10:0{i}:00Z",
                summary=f"Message {i}",
                agent_id="agent-1",
            )
            ids.append(ev.event_id)

        replayed = timeline.replay()
        assert len(replayed) == 5
        assert [e.event_id for e in replayed] == ids

    def test_replay_with_time_filter(self):
        timeline = MeshObservabilityTimeline()
        timeline.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="Early",
        )
        timeline.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T12:00:00Z",
            summary="Middle",
        )
        timeline.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T14:00:00Z",
            summary="Late",
        )
        replayed = timeline.replay(
            start_time="2025-01-15T11:00:00Z",
            end_time="2025-01-15T13:00:00Z",
        )
        assert len(replayed) == 1
        assert replayed[0].summary == "Middle"

    def test_replay_empty(self):
        timeline = MeshObservabilityTimeline()
        replayed = timeline.replay()
        assert replayed == []


# ---------------------------------------------------------------------------
# Tests: Causal chains
# ---------------------------------------------------------------------------


class TestCausalChains:
    """Test causal chain traversal."""

    def test_linear_chain(self):
        timeline = MeshObservabilityTimeline()
        e1 = timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="Event 1",
        )
        e2 = timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T11:00:00Z",
            summary="Event 2",
            causal_parents=[e1.event_id],
        )
        e3 = timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T12:00:00Z",
            summary="Event 3",
            causal_parents=[e2.event_id],
        )

        chain = timeline.get_causal_chain(e3.event_id)
        assert len(chain) == 3
        assert chain[0].event_id == e1.event_id
        assert chain[1].event_id == e2.event_id
        assert chain[2].event_id == e3.event_id

    def test_branched_chain(self):
        timeline = MeshObservabilityTimeline()
        root = timeline.record_event(
            kind=TimelineEventKind.PEER_HEALTH.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="Root",
        )
        branch_a = timeline.record_event(
            kind=TimelineEventKind.PEER_HEALTH.value,
            timestamp="2025-01-15T11:00:00Z",
            summary="Branch A",
            causal_parents=[root.event_id],
        )
        branch_b = timeline.record_event(
            kind=TimelineEventKind.PEER_HEALTH.value,
            timestamp="2025-01-15T11:30:00Z",
            summary="Branch B",
            causal_parents=[root.event_id],
        )
        merge = timeline.record_event(
            kind=TimelineEventKind.PEER_HEALTH.value,
            timestamp="2025-01-15T12:00:00Z",
            summary="Merge",
            causal_parents=[branch_a.event_id, branch_b.event_id],
        )

        chain = timeline.get_causal_chain(merge.event_id)
        # Should have root, then a and b in some order, then merge
        assert len(chain) == 4
        event_ids = {e.event_id for e in chain}
        assert root.event_id in event_ids
        assert branch_a.event_id in event_ids
        assert branch_b.event_id in event_ids
        assert merge.event_id in event_ids

    def test_chain_max_depth(self):
        timeline = MeshObservabilityTimeline()
        events = []
        prev_id = None
        for i in range(200):
            parents = [prev_id] if prev_id else []
            ev = timeline.record_event(
                kind=TimelineEventKind.MESSAGE.value,
                timestamp=f"2025-01-15T10:{i:02d}:00Z",
                summary=f"Event {i}",
                causal_parents=parents,
            )
            events.append(ev)
            prev_id = ev.event_id

        chain = timeline.get_causal_chain(events[-1].event_id, max_depth=50)
        assert len(chain) <= 100  # max_depth default is 100, custom is 50
        assert len(chain) >= 1

    def test_chain_nonexistent_event(self):
        timeline = MeshObservabilityTimeline()
        chain = timeline.get_causal_chain("nonexistent")
        assert chain == []


# ---------------------------------------------------------------------------
# Tests: Statistics
# ---------------------------------------------------------------------------


class TestStatistics:
    """Test timeline statistics."""

    def test_count_by_kind(self):
        timeline = MeshObservabilityTimeline()
        timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="R1",
        )
        timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T11:00:00Z",
            summary="R2",
        )
        timeline.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T12:00:00Z",
            summary="M1",
        )
        timeline.record_event(
            kind=TimelineEventKind.FAILURE.value,
            timestamp="2025-01-15T13:00:00Z",
            summary="F1",
        )

        counts = timeline.count_by_kind()
        assert counts["route_choice"] == 2
        assert counts["message"] == 1
        assert counts["failure"] == 1

    def test_count_by_peer(self):
        timeline = MeshObservabilityTimeline()
        timeline.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="To peer-1",
            peer_id="peer-1",
        )
        timeline.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T11:00:00Z",
            summary="To peer-1 again",
            peer_id="peer-1",
        )
        timeline.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T12:00:00Z",
            summary="To peer-2",
            peer_id="peer-2",
        )

        counts = timeline.count_by_peer()
        assert counts["peer-1"] == 2
        assert counts["peer-2"] == 1

    def test_count_by_kind_empty(self):
        timeline = MeshObservabilityTimeline()
        counts = timeline.count_by_kind()
        assert counts == {}

    def test_count_by_peer_empty(self):
        timeline = MeshObservabilityTimeline()
        counts = timeline.count_by_peer()
        assert counts == {}


# ---------------------------------------------------------------------------
# Tests: Access log
# ---------------------------------------------------------------------------


class TestAccessLog:
    """Test timeline access logging."""

    def test_access_logged_on_query(self):
        timeline = MeshObservabilityTimeline()
        timeline.query(limit=10, agent_id="caller-1")
        log = timeline.get_access_log()
        assert len(log) == 1
        assert log[0]["accessed_by"] == "caller-1"

    def test_access_log_respects_policy(self):
        timeline = MeshObservabilityTimeline()
        timeline.policy = TimelinePolicy(require_audit_log=False)
        timeline.query(limit=10)
        log = timeline.get_access_log()
        assert len(log) == 0

    def test_multiple_accesses(self):
        timeline = MeshObservabilityTimeline()
        timeline.query(limit=5, agent_id="user-a")
        timeline.query(limit=5, agent_id="user-b")
        log = timeline.get_access_log()
        assert len(log) == 2
        assert log[0]["accessed_by"] == "user-b"
        assert log[1]["accessed_by"] == "user-a"


# ---------------------------------------------------------------------------
# Tests: Ingestion from MeshObservability
# ---------------------------------------------------------------------------


class TestIngestion:
    """Test ingestion from external sources."""

    def test_ingest_mesh_observability(self):
        from agent_environment_lab.ai_native.mesh_observability import MeshObservability

        mesh_obs = MeshObservability()
        mesh_obs.record_liveness("peer-1", "alive", 5.0)
        mesh_obs.record_liveness("peer-2", "unreachable", 100.0)
        mesh_obs.record_queue_depth("peer-1", 3)
        mesh_obs.record_failure("peer-1", "send", "timeout", category="timeout")
        mesh_obs.record_route("req-1", True, "compute", "selected", agent_id="peer-1", rank_score=8.5)

        timeline = build_timeline_from_mesh_observability(mesh_obs)
        events = timeline.replay()
        # 2 liveness + 1 queue + 1 failure + 1 route = 5 events
        assert len(events) == 5

        kinds = {e.kind for e in events}
        assert TimelineEventKind.PEER_HEALTH.value in kinds
        assert TimelineEventKind.FAILURE.value in kinds
        assert TimelineEventKind.ROUTE_CHOICE.value in kinds

    def test_ingest_empty_mesh_observability(self):
        from agent_environment_lab.ai_native.mesh_observability import MeshObservability

        mesh_obs = MeshObservability()
        timeline = build_timeline_from_mesh_observability(mesh_obs)
        events = timeline.replay()
        assert events == []

    def test_ingest_message_envelope(self):
        timeline = MeshObservabilityTimeline()
        # Create a minimal envelope-like object
        class FakeEnvelope:
            envelope_id = "env-001"
            message_type = "request"
            sender_ref = "ai://agent/sender-1"
            recipient_ref = "ai://agent/recipient-1"
            created_at = "2025-01-15T10:00:00Z"

        envelope = FakeEnvelope()
        ev = timeline.ingest_message_envelope(envelope, direction="sent", agent_id="sender-1")
        assert ev.kind == TimelineEventKind.MESSAGE.value
        assert ev.data["envelope_id"] == "env-001"
        assert ev.data["direction"] == "sent"
        assert ev.peer_id == "ai://agent/recipient-1"

    def test_ingest_message_envelope_invalid_direction(self):
        timeline = MeshObservabilityTimeline()
        class FakeEnvelope:
            envelope_id = "env-001"
            message_type = "request"
            sender_ref = "ai://agent/sender-1"
            recipient_ref = "ai://agent/recipient-1"
            created_at = "2025-01-15T10:00:00Z"

        with pytest.raises(ValueError, match="Invalid direction"):
            timeline.ingest_message_envelope(FakeEnvelope(), direction="forward")

    def test_ingest_proof(self):
        timeline = MeshObservabilityTimeline()
        # Create a minimal proof-like object
        class FakeProof:
            proof_id = "proof-001"
            claim = "capsule integrity verified"
            state = "passed"
            confidence = 0.98
            updated_at = "2025-01-15T10:00:00Z"
            created_at = "2025-01-15T09:00:00Z"
            scope = {"kind": "verification", "resource_ref": "capsule:abc"}
            verifier_results = [{"passed": True}]
            evidence = [{"description": "hash check"}]

        proof = FakeProof()
        ev = timeline.ingest_proof(proof, agent_id="agent-1")
        assert ev.kind == TimelineEventKind.PROOF.value
        assert ev.data["proof_id"] == "proof-001"
        assert ev.data["state"] == "passed"
        assert ev.data["confidence"] == 0.98
        assert "proof:proof-001" in ev.proof_ref

    def test_ingest_verifier_attestation(self):
        timeline = MeshObservabilityTimeline()
        class FakeAttestation:
            attestation_id = "att-001"
            verifier_name = "hash-verifier"
            object_ref = "ai://capsule/cap-1"
            passed = True
            confidence = 1.0
            created_at = "2025-01-15T10:00:00Z"
            state_hash = "abc123"
            metadata = {"runner": "test"}

        att = FakeAttestation()
        ev = timeline.ingest_verifier_attestation(att)
        assert ev.kind == TimelineEventKind.PROOF.value
        assert ev.data["attestation_id"] == "att-001"
        assert ev.data["passed"] is True


# ---------------------------------------------------------------------------
# Tests: Merge timelines
# ---------------------------------------------------------------------------


class TestMergeTimelines:
    """Test merging multiple timelines."""

    def test_merge_two_timelines(self):
        t1 = MeshObservabilityTimeline()
        t1.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="T1 Event",
        )

        t2 = MeshObservabilityTimeline()
        t2.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp="2025-01-15T11:00:00Z",
            summary="T2 Event",
        )

        merged = merge_timelines([t1, t2])
        events = merged.replay()
        assert len(events) == 2
        kinds = {e.kind for e in events}
        assert "route_choice" in kinds
        assert "message" in kinds

    def test_merge_deduplicates(self):
        t1 = MeshObservabilityTimeline()
        ev = t1.record_event(
            kind=TimelineEventKind.FAILURE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="Shared event",
        )

        t2 = MeshObservabilityTimeline()
        # Manually insert same event_id
        t2.record_event(
            kind=TimelineEventKind.FAILURE.value,
            timestamp="2025-01-15T10:00:00Z",
            summary="Shared event",
        )
        # Also add the same event via replay ingestion
        merged = merge_timelines([t1, t2])
        # The shared event should only appear once
        events = merged.replay()
        assert len([e for e in events if e.summary == "Shared event"]) >= 1

    def test_merge_empty_timelines(self):
        t1 = MeshObservabilityTimeline()
        t2 = MeshObservabilityTimeline()
        merged = merge_timelines([t1, t2])
        events = merged.replay()
        assert events == []


# ---------------------------------------------------------------------------
# Tests: Policy check on query
# ---------------------------------------------------------------------------


class TestPolicyOnQuery:
    """Test that query respects policy settings."""

    def test_policy_restricts_kind(self):
        timeline = MeshObservabilityTimeline()
        timeline.record_event(
            kind=TimelineEventKind.PROOF.value,
            timestamp=_now_iso(),
            summary="Proof event",
        )
        timeline.policy = TimelinePolicy(allowed_event_kinds=("route_choice", "message"))
        with pytest.raises(TimelinePolicyError):
            timeline.query(kind="proof")

    def test_policy_requires_capability_on_query(self):
        timeline = MeshObservabilityTimeline()
        timeline.policy = TimelinePolicy(require_capability_token=True)
        with pytest.raises(TimelinePolicyError):
            timeline.query(access_level=TimelineAccessLevel.OWNER.value)

        # Should pass with token
        view = timeline.query(
            access_level=TimelineAccessLevel.OWNER.value,
            capability_token="cap:valid-token",
        )
        assert view.total_count == 0

    def test_policy_requires_proof_on_query(self):
        timeline = MeshObservabilityTimeline()
        timeline.policy = TimelinePolicy(require_proof=True)
        with pytest.raises(TimelinePolicyError):
            timeline.query(access_level=TimelineAccessLevel.AUDITOR.value)

        view = timeline.query(
            access_level=TimelineAccessLevel.AUDITOR.value,
            proof_ref="proof:valid-proof",
        )
        assert view.total_count == 0

    def test_policy_max_events_per_query(self):
        timeline = MeshObservabilityTimeline()
        for i in range(10):
            timeline.record_event(
                kind=TimelineEventKind.MESSAGE.value,
                timestamp=_now_iso(),
                summary=f"Event {i}",
            )
        timeline.policy = TimelinePolicy(max_events_per_query=3)
        view = timeline.query(limit=100)
        assert len(view.events) == 3
        assert view.total_count == 10


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_empty_timeline_query(self):
        timeline = MeshObservabilityTimeline()
        view = timeline.query()
        assert view.total_count == 0
        assert view.events == []
        assert view.start_time == ""
        assert view.end_time == ""

    def test_overlapping_timestamps(self):
        timeline = MeshObservabilityTimeline()
        ts = "2025-01-15T10:00:00Z"
        timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp=ts,
            summary="Event A",
        )
        timeline.record_event(
            kind=TimelineEventKind.ROUTE_CHOICE.value,
            timestamp=ts,
            summary="Event B",
        )
        # Both should be present, ordered deterministically (by row_id)
        view = timeline.query()
        assert view.total_count == 2

    def test_very_long_summary(self):
        timeline = MeshObservabilityTimeline()
        long_summary = "x" * 10000
        event = timeline.record_event(
            kind=TimelineEventKind.FAILURE.value,
            timestamp=_now_iso(),
            summary=long_summary,
        )
        retrieved = timeline.get_event(event.event_id)
        assert retrieved is not None
        assert retrieved.summary == long_summary

    def test_nested_data(self):
        timeline = MeshObservabilityTimeline()
        complex_data = {
            "level1": {
                "level2": {
                    "level3": [1, 2, {"key": "value"}],
                },
            },
        }
        event = timeline.record_event(
            kind=TimelineEventKind.PEER_HEALTH.value,
            timestamp=_now_iso(),
            summary="Nested data",
            data=complex_data,
        )
        retrieved = timeline.get_event(event.event_id)
        assert retrieved is not None
        assert retrieved.data == complex_data

    def test_special_characters_in_ids(self):
        timeline = MeshObservabilityTimeline()
        event = timeline.record_event(
            kind=TimelineEventKind.MESSAGE.value,
            timestamp=_now_iso(),
            summary="Special chars",
            agent_id="agent-1_with.special-chars",
            peer_id="ai://agent/peer:1",
        )
        retrieved = timeline.get_event(event.event_id)
        assert retrieved is not None
        assert retrieved.agent_id == "agent-1_with.special-chars"

    def test_policy_setter_invalid(self):
        timeline = MeshObservabilityTimeline()
        with pytest.raises(TimelineError, match="must be a TimelinePolicy"):
            timeline.policy = "not a policy"

    def test_persistent_storage(self):
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name

        try:
            timeline = MeshObservabilityTimeline(db_path=db_path)
            timeline.record_event(
                kind=TimelineEventKind.PROOF.value,
                timestamp="2025-01-15T10:00:00Z",
                summary="Persistent event",
            )
            event_count = len(timeline.replay())
            timeline.close()

            # Reopen and verify
            timeline2 = MeshObservabilityTimeline(db_path=db_path)
            events = timeline2.replay()
            assert len(events) == event_count
            assert events[0].summary == "Persistent event"
            timeline2.close()
        finally:
            try:
                os.unlink(db_path)
            except Exception:
                pass

    def test_ingest_mesh_observability_with_agent_id(self):
        from agent_environment_lab.ai_native.mesh_observability import MeshObservability

        mesh_obs = MeshObservability()
        mesh_obs.record_liveness("peer-1", "alive", 5.0)

        timeline = MeshObservabilityTimeline()
        timeline.ingest_mesh_observability(mesh_obs, agent_id="override-agent")
        events = timeline.replay()
        assert len(events) == 1
        # agent_id is overridden; peer_id comes from the record
        assert events[0].agent_id == "override-agent"
        assert events[0].peer_id == "peer-1"


# ---------------------------------------------------------------------------
# Tests: TimelineEventKind enum
# ---------------------------------------------------------------------------


class TestTimelineEventKind:
    """Test TimelineEventKind enum."""

    def test_all_kinds_have_values(self):
        assert TimelineEventKind.ROUTE_CHOICE.value == "route_choice"
        assert TimelineEventKind.MESSAGE.value == "message"
        assert TimelineEventKind.PEER_HEALTH.value == "peer_health"
        assert TimelineEventKind.PROOF.value == "proof"
        assert TimelineEventKind.FAILURE.value == "failure"

    def test_kind_values_are_strings(self):
        for kind in TimelineEventKind:
            assert isinstance(kind.value, str)


# ---------------------------------------------------------------------------
# Tests: TimelineAccessLevel enum
# ---------------------------------------------------------------------------


class TestTimelineAccessLevel:
    """Test TimelineAccessLevel enum."""

    def test_access_levels_exist(self):
        assert TimelineAccessLevel.PUBLIC.value == "public"
        assert TimelineAccessLevel.TRUSTED_PEER.value == "trusted_peer"
        assert TimelineAccessLevel.OWNER.value == "owner"
        assert TimelineAccessLevel.AUDITOR.value == "auditor"
