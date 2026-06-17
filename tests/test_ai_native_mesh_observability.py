"""
Tests for mesh observability: peer liveness, queue depth, failure reason, and route history.
"""

from __future__ import annotations

import json
import tempfile
import os
from datetime import datetime, timezone

import pytest

from agent_environment_lab.ai_native.mesh_observability import (
    MeshObservability,
    PeerLivenessRecord,
    QueueDepthRecord,
    FailureReasonRecord,
    RouteHistoryRecord,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def obs() -> MeshObservability:
    """Create an in-memory MeshObservability instance."""
    return MeshObservability(db_path=":memory:")


@pytest.fixture
def obs_file() -> MeshObservability:
    """Create a file-backed MeshObservability instance."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".db")
    tmp.close()
    yield MeshObservability(db_path=tmp.name)
    os.unlink(tmp.name)


# ---------------------------------------------------------------------------
# Peer liveness tests
# ---------------------------------------------------------------------------


class TestPeerLiveness:
    def test_record_and_retrieve(self, obs: MeshObservability) -> None:
        record = obs.record_liveness("agent-1", "alive", 12.5)
        assert record.agent_id == "agent-1"
        assert record.status == "alive"
        assert record.latency_ms == 12.5
        assert record.record_id != ""

        history = obs.get_liveness_history(agent_id="agent-1")
        assert len(history) == 1
        assert history[0].record_id == record.record_id

    def test_record_unreachable(self, obs: MeshObservability) -> None:
        record = obs.record_liveness("agent-2", "unreachable", 0.0)
        assert record.status == "unreachable"

    def test_record_timeout(self, obs: MeshObservability) -> None:
        record = obs.record_liveness("agent-3", "timeout", 5000.0)
        assert record.status == "timeout"

    def test_invalid_status_raises(self, obs: MeshObservability) -> None:
        with pytest.raises(ValueError, match="Invalid liveness status"):
            obs.record_liveness("agent-1", "unknown", 1.0)

    def test_get_latest_liveness(self, obs: MeshObservability) -> None:
        obs.record_liveness("agent-1", "alive", 10.0)
        obs.record_liveness("agent-1", "timeout", 5000.0)
        latest = obs.get_latest_liveness("agent-1")
        assert latest is not None
        assert latest.status == "timeout"
        assert latest.latency_ms == 5000.0

    def test_get_latest_liveness_none(self, obs: MeshObservability) -> None:
        assert obs.get_latest_liveness("nonexistent") is None

    def test_liveness_with_metadata(self, obs: MeshObservability) -> None:
        meta = {"source": "ping", "version": "1.0"}
        record = obs.record_liveness("agent-1", "alive", 5.0, metadata=meta)
        assert record.metadata == meta
        history = obs.get_liveness_history(agent_id="agent-1")
        assert history[0].metadata == meta

    def test_liveness_history_limit(self, obs: MeshObservability) -> None:
        for i in range(10):
            obs.record_liveness(f"agent-{i}", "alive", float(i))
        history = obs.get_liveness_history(limit=3)
        assert len(history) == 3

    def test_liveness_history_all_agents(self, obs: MeshObservability) -> None:
        obs.record_liveness("agent-1", "alive", 1.0)
        obs.record_liveness("agent-2", "alive", 2.0)
        history = obs.get_liveness_history()
        assert len(history) == 2


# ---------------------------------------------------------------------------
# Queue depth tests
# ---------------------------------------------------------------------------


class TestQueueDepth:
    def test_record_and_retrieve(self, obs: MeshObservability) -> None:
        record = obs.record_queue_depth("agent-1", 5)
        assert record.agent_id == "agent-1"
        assert record.queue_depth == 5
        assert record.record_id != ""

        history = obs.get_queue_depth_history(agent_id="agent-1")
        assert len(history) == 1
        assert history[0].record_id == record.record_id

    def test_record_zero_depth(self, obs: MeshObservability) -> None:
        record = obs.record_queue_depth("agent-1", 0)
        assert record.queue_depth == 0

    def test_negative_depth_raises(self, obs: MeshObservability) -> None:
        with pytest.raises(ValueError, match="Queue depth must be non-negative"):
            obs.record_queue_depth("agent-1", -1)

    def test_get_latest_queue_depth(self, obs: MeshObservability) -> None:
        obs.record_queue_depth("agent-1", 3)
        obs.record_queue_depth("agent-1", 7)
        latest = obs.get_latest_queue_depth("agent-1")
        assert latest is not None
        assert latest.queue_depth == 7

    def test_get_latest_queue_depth_none(self, obs: MeshObservability) -> None:
        assert obs.get_latest_queue_depth("nonexistent") is None

    def test_queue_depth_with_metadata(self, obs: MeshObservability) -> None:
        meta = {"source": "monitor", "threshold": 10}
        record = obs.record_queue_depth("agent-1", 4, metadata=meta)
        assert record.metadata == meta
        history = obs.get_queue_depth_history(agent_id="agent-1")
        assert history[0].metadata == meta

    def test_queue_depth_history_limit(self, obs: MeshObservability) -> None:
        for i in range(10):
            obs.record_queue_depth(f"agent-{i}", i)
        history = obs.get_queue_depth_history(limit=3)
        assert len(history) == 3

    def test_queue_depth_history_all_agents(self, obs: MeshObservability) -> None:
        obs.record_queue_depth("agent-1", 1)
        obs.record_queue_depth("agent-2", 2)
        history = obs.get_queue_depth_history()
        assert len(history) == 2


# ---------------------------------------------------------------------------
# Failure reason tests
# ---------------------------------------------------------------------------


class TestFailureReason:
    def test_record_and_retrieve(self, obs: MeshObservability) -> None:
        record = obs.record_failure(
            "agent-1",
            "route",
            "Peer unreachable",
            category="network",
        )
        assert record.agent_id == "agent-1"
        assert record.operation == "route"
        assert record.reason == "Peer unreachable"
        assert record.category == "network"
        assert record.record_id != ""

        history = obs.get_failure_history(agent_id="agent-1")
        assert len(history) == 1
        assert history[0].record_id == record.record_id

    def test_all_categories(self, obs: MeshObservability) -> None:
        categories = ["timeout", "auth", "capability", "internal", "network", "other"]
        for cat in categories:
            record = obs.record_failure("agent-1", "op", "reason", category=cat)
            assert record.category == cat

    def test_invalid_category_raises(self, obs: MeshObservability) -> None:
        with pytest.raises(ValueError, match="Invalid failure category"):
            obs.record_failure("agent-1", "op", "reason", category="invalid")

    def test_filter_by_category(self, obs: MeshObservability) -> None:
        obs.record_failure("agent-1", "op1", "timeout", category="timeout")
        obs.record_failure("agent-1", "op2", "auth denied", category="auth")
        timeout_failures = obs.get_failure_history(category="timeout")
        assert len(timeout_failures) == 1
        assert timeout_failures[0].category == "timeout"

    def test_filter_by_agent_and_category(self, obs: MeshObservability) -> None:
        obs.record_failure("agent-1", "op", "timeout", category="timeout")
        obs.record_failure("agent-2", "op", "auth denied", category="auth")
        results = obs.get_failure_history(agent_id="agent-1", category="timeout")
        assert len(results) == 1
        assert results[0].agent_id == "agent-1"

    def test_failure_with_metadata(self, obs: MeshObservability) -> None:
        meta = {"error_code": 503, "retryable": True}
        record = obs.record_failure(
            "agent-1", "route", "Service unavailable",
            category="network", metadata=meta,
        )
        assert record.metadata == meta
        history = obs.get_failure_history(agent_id="agent-1")
        assert history[0].metadata == meta

    def test_failure_history_limit(self, obs: MeshObservability) -> None:
        for i in range(10):
            obs.record_failure(f"agent-{i}", "op", "reason", category="other")
        history = obs.get_failure_history(limit=3)
        assert len(history) == 3


# ---------------------------------------------------------------------------
# Route history tests
# ---------------------------------------------------------------------------


class TestRouteHistory:
    def test_record_accepted_route(self, obs: MeshObservability) -> None:
        record = obs.record_route(
            request_id="req-1",
            accepted=True,
            capability="compute",
            reason="Best candidate",
            agent_id="agent-1",
            rank_score=95.5,
        )
        assert record.request_id == "req-1"
        assert record.accepted is True
        assert record.agent_id == "agent-1"
        assert record.capability == "compute"
        assert record.rank_score == 95.5
        assert record.reason == "Best candidate"
        assert record.record_id != ""

        history = obs.get_route_history(request_id="req-1")
        assert len(history) == 1
        assert history[0].record_id == record.record_id

    def test_record_denied_route(self, obs: MeshObservability) -> None:
        record = obs.record_route(
            request_id="req-2",
            accepted=False,
            capability="storage",
            reason="No matching peer",
        )
        assert record.accepted is False
        assert record.agent_id is None
        assert record.rank_score is None

    def test_get_route_history_all(self, obs: MeshObservability) -> None:
        obs.record_route("req-1", True, "compute", "ok", agent_id="a1")
        obs.record_route("req-2", False, "storage", "denied")
        history = obs.get_route_history()
        assert len(history) == 2

    def test_route_with_metadata(self, obs: MeshObservability) -> None:
        meta = {"source": "mesh_router", "version": "1.0"}
        record = obs.record_route(
            "req-1", True, "compute", "ok",
            agent_id="a1", rank_score=80.0, metadata=meta,
        )
        assert record.metadata == meta
        history = obs.get_route_history(request_id="req-1")
        assert history[0].metadata == meta

    def test_route_history_limit(self, obs: MeshObservability) -> None:
        for i in range(10):
            obs.record_route(f"req-{i}", True, "compute", "ok", agent_id="a1")
        history = obs.get_route_history(limit=3)
        assert len(history) == 3


# ---------------------------------------------------------------------------
# Peer health summary tests
# ---------------------------------------------------------------------------


class TestPeerHealthSummary:
    def test_summary_with_no_data(self, obs: MeshObservability) -> None:
        summary = obs.peer_health_summary("agent-1")
        assert summary["agent_id"] == "agent-1"
        assert summary["latest_liveness"] is None
        assert summary["latest_queue_depth"] is None
        assert summary["recent_failures_1h"] == 0
        assert summary["route_acceptance_rate_1h"] == 0.0
        assert summary["total_routes_1h"] == 0

    def test_summary_with_data(self, obs: MeshObservability) -> None:
        obs.record_liveness("agent-1", "alive", 10.0)
        obs.record_queue_depth("agent-1", 3)
        obs.record_failure("agent-1", "route", "timeout", category="timeout")
        obs.record_route("req-1", True, "compute", "ok", agent_id="agent-1")
        obs.record_route("req-2", False, "compute", "denied", agent_id="agent-1")

        summary = obs.peer_health_summary("agent-1")
        assert summary["latest_liveness"]["status"] == "alive"
        assert summary["latest_queue_depth"] == 3
        assert summary["recent_failures_1h"] == 1
        assert summary["total_routes_1h"] == 2
        assert summary["route_acceptance_rate_1h"] == 0.5


# ---------------------------------------------------------------------------
# File-backed persistence tests
# ---------------------------------------------------------------------------


class TestFileBacked:
    def test_persistence(self, obs_file: MeshObservability) -> None:
        obs_file.record_liveness("agent-1", "alive", 5.0)
        obs_file.record_queue_depth("agent-1", 2)
        obs_file.record_failure("agent-1", "op", "reason", category="other")
        obs_file.record_route("req-1", True, "compute", "ok", agent_id="agent-1")

        # Close and reopen
        obs_file.close()
        obs2 = MeshObservability(db_path=obs_file._db_path)
        assert len(obs2.get_liveness_history()) == 1
        assert len(obs2.get_queue_depth_history()) == 1
        assert len(obs2.get_failure_history()) == 1
        assert len(obs2.get_route_history()) == 1
        obs2.close()

    def test_empty_db_reopen(self, obs_file: MeshObservability) -> None:
        obs_file.close()
        obs2 = MeshObservability(db_path=obs_file._db_path)
        assert len(obs2.get_liveness_history()) == 0
        assert len(obs2.get_queue_depth_history()) == 0
        assert len(obs2.get_failure_history()) == 0
        assert len(obs2.get_route_history()) == 0
        obs2.close()


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_large_latency(self, obs: MeshObservability) -> None:
        record = obs.record_liveness("agent-1", "alive", 1e9)
        assert record.latency_ms == 1e9

    def test_large_queue_depth(self, obs: MeshObservability) -> None:
        record = obs.record_queue_depth("agent-1", 10**6)
        assert record.queue_depth == 10**6

    def test_empty_metadata_defaults(self, obs: MeshObservability) -> None:
        record = obs.record_liveness("agent-1", "alive", 1.0)
        assert record.metadata == {}
        record2 = obs.record_queue_depth("agent-1", 0)
        assert record2.metadata == {}
        record3 = obs.record_failure("agent-1", "op", "reason", category="other")
        assert record3.metadata == {}
        record4 = obs.record_route("req-1", True, "compute", "ok", agent_id="a1")
        assert record4.metadata == {}

    def test_multiple_agents_independence(self, obs: MeshObservability) -> None:
        obs.record_liveness("agent-1", "alive", 1.0)
        obs.record_liveness("agent-2", "unreachable", 0.0)
        assert len(obs.get_liveness_history(agent_id="agent-1")) == 1
        assert len(obs.get_liveness_history(agent_id="agent-2")) == 1
        assert len(obs.get_liveness_history()) == 2

    def test_close_then_operations_raise(self, obs: MeshObservability) -> None:
        obs.close()
        with pytest.raises(Exception):
            obs.record_liveness("agent-1", "alive", 1.0)
