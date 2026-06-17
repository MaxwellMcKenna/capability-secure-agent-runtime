"""
Tests for the emergency stop module.

Exercises success, denial/failure, serialization where relevant, and edge cases.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.emergency_stop import (
    EmergencyStop,
    EmergencyStopRecord,
    StopEvent,
    EmergencyStopError,
    InvalidScopeError,
    InvalidStatusTransitionError,
    StopNotFoundError,
    STOP_SCOPE_GLOBAL,
    STOP_SCOPE_AGENT,
    STOP_SCOPE_INTENT,
    STOP_SCOPE_CAPABILITY,
    VALID_STOP_SCOPES,
    VALID_STOP_STATUSES,
)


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
def stop(db_path: str) -> EmergencyStop:
    """Create an EmergencyStop instance with a temporary database."""
    return EmergencyStop(db_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ids() -> tuple[str, str, str]:
    return (
        f"agent_{uuid.uuid4().hex[:8]}",
        f"intent_{uuid.uuid4().hex[:8]}",
        f"cap_{uuid.uuid4().hex[:8]}",
    )


# ---------------------------------------------------------------------------
# Tests: activation
# ---------------------------------------------------------------------------


class TestActivate:
    def test_activate_global(self, stop: EmergencyStop) -> None:
        record = stop.activate(STOP_SCOPE_GLOBAL, reason="test global stop")
        assert record.scope == STOP_SCOPE_GLOBAL
        assert record.target_id == ""
        assert record.status == "active"
        assert record.reason == "test global stop"
        assert record.created_at > 0
        assert record.updated_at > 0
        assert record.released_at is None
        assert record.expires_at is None

    def test_activate_agent(self, stop: EmergencyStop) -> None:
        agent_id = f"agent_{uuid.uuid4().hex[:8]}"
        record = stop.activate(STOP_SCOPE_AGENT, target_id=agent_id, reason="agent stop")
        assert record.scope == STOP_SCOPE_AGENT
        assert record.target_id == agent_id
        assert record.status == "active"

    def test_activate_intent(self, stop: EmergencyStop) -> None:
        intent_id = f"intent_{uuid.uuid4().hex[:8]}"
        record = stop.activate(STOP_SCOPE_INTENT, target_id=intent_id, reason="intent stop")
        assert record.scope == STOP_SCOPE_INTENT
        assert record.target_id == intent_id
        assert record.status == "active"

    def test_activate_capability(self, stop: EmergencyStop) -> None:
        cap_id = f"cap_{uuid.uuid4().hex[:8]}"
        record = stop.activate(STOP_SCOPE_CAPABILITY, target_id=cap_id, reason="cap stop")
        assert record.scope == STOP_SCOPE_CAPABILITY
        assert record.target_id == cap_id
        assert record.status == "active"

    def test_activate_with_ttl(self, stop: EmergencyStop) -> None:
        record = stop.activate(STOP_SCOPE_GLOBAL, reason="ttl stop", ttl_seconds=60.0)
        assert record.expires_at is not None
        assert record.expires_at > record.created_at
        assert record.expires_at - record.created_at == pytest.approx(60.0, abs=0.1)

    def test_activate_with_metadata(self, stop: EmergencyStop) -> None:
        meta = {"key": "value", "count": 42}
        record = stop.activate(STOP_SCOPE_GLOBAL, reason="meta stop", metadata=meta)
        assert record.metadata == meta

    def test_activate_invalid_scope(self, stop: EmergencyStop) -> None:
        with pytest.raises(InvalidScopeError):
            stop.activate("invalid_scope", reason="bad")

    def test_activate_global_ignores_target_id(self, stop: EmergencyStop) -> None:
        record = stop.activate(STOP_SCOPE_GLOBAL, target_id="should_be_ignored", reason="test")
        assert record.target_id == ""


# ---------------------------------------------------------------------------
# Tests: CRUD
# ---------------------------------------------------------------------------


class TestCRUD:
    def test_get_existing(self, stop: EmergencyStop) -> None:
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test")
        retrieved = stop.get(created.stop_id)
        assert retrieved is not None
        assert retrieved.stop_id == created.stop_id
        assert retrieved.scope == created.scope
        assert retrieved.status == created.status

    def test_get_nonexistent(self, stop: EmergencyStop) -> None:
        retrieved = stop.get("nonexistent_id")
        assert retrieved is None

    def test_require_existing(self, stop: EmergencyStop) -> None:
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test")
        retrieved = stop.require(created.stop_id)
        assert retrieved.stop_id == created.stop_id

    def test_require_nonexistent(self, stop: EmergencyStop) -> None:
        with pytest.raises(StopNotFoundError):
            stop.require("nonexistent_id")

    def test_list_all(self, stop: EmergencyStop) -> None:
        stop.activate(STOP_SCOPE_GLOBAL, reason="global")
        stop.activate(STOP_SCOPE_AGENT, target_id="agent1", reason="agent")
        stop.activate(STOP_SCOPE_INTENT, target_id="intent1", reason="intent")
        records = stop.list()
        assert len(records) == 3

    def test_list_by_scope(self, stop: EmergencyStop) -> None:
        stop.activate(STOP_SCOPE_GLOBAL, reason="global")
        stop.activate(STOP_SCOPE_AGENT, target_id="agent1", reason="agent")
        stop.activate(STOP_SCOPE_AGENT, target_id="agent2", reason="agent2")
        records = stop.list(scope=STOP_SCOPE_AGENT)
        assert len(records) == 2

    def test_list_by_target(self, stop: EmergencyStop) -> None:
        stop.activate(STOP_SCOPE_AGENT, target_id="agent1", reason="a1")
        stop.activate(STOP_SCOPE_AGENT, target_id="agent2", reason="a2")
        records = stop.list(target_id="agent1")
        assert len(records) == 1
        assert records[0].target_id == "agent1"

    def test_list_by_status(self, stop: EmergencyStop) -> None:
        r1 = stop.activate(STOP_SCOPE_GLOBAL, reason="active")
        stop.release(r1.stop_id)
        stop.activate(STOP_SCOPE_GLOBAL, reason="still active")
        records = stop.list(status="active")
        assert len(records) == 1
        records_released = stop.list(status="released")
        assert len(records_released) == 1


# ---------------------------------------------------------------------------
# Tests: status transitions
# ---------------------------------------------------------------------------


class TestTransitions:
    def test_release_active(self, stop: EmergencyStop) -> None:
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test")
        released = stop.release(created.stop_id, reason="manual release")
        assert released.status == "released"
        assert released.released_at is not None
        assert released.updated_at >= released.created_at

    def test_release_already_released(self, stop: EmergencyStop) -> None:
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test")
        stop.release(created.stop_id)
        with pytest.raises(InvalidStatusTransitionError):
            stop.release(created.stop_id)

    def test_expire_active(self, stop: EmergencyStop) -> None:
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test")
        expired = stop.expire(created.stop_id, reason="TTL")
        assert expired.status == "expired"

    def test_expire_released(self, stop: EmergencyStop) -> None:
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test")
        stop.release(created.stop_id)
        with pytest.raises(InvalidStatusTransitionError):
            stop.expire(created.stop_id)

    def test_transition_nonexistent(self, stop: EmergencyStop) -> None:
        with pytest.raises(StopNotFoundError):
            stop.release("nonexistent")


# ---------------------------------------------------------------------------
# Tests: is_stopped / assert_not_stopped
# ---------------------------------------------------------------------------


class TestIsStopped:
    def test_no_stops(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert not stopped
        assert record is None

    def test_global_stop_blocks_all(self, stop: EmergencyStop) -> None:
        stop.activate(STOP_SCOPE_GLOBAL, reason="global halt")
        agent_id, intent_id, cap_id = _make_ids()
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert stopped
        assert record is not None
        assert record.scope == STOP_SCOPE_GLOBAL

    def test_agent_stop_blocks_that_agent(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        stop.activate(STOP_SCOPE_AGENT, target_id=agent_id, reason="agent halt")
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert stopped
        assert record is not None
        assert record.scope == STOP_SCOPE_AGENT
        assert record.target_id == agent_id

    def test_agent_stop_does_not_block_other_agent(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        other_agent = f"agent_{uuid.uuid4().hex[:8]}"
        stop.activate(STOP_SCOPE_AGENT, target_id=other_agent, reason="other agent halt")
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert not stopped

    def test_intent_stop_blocks_that_intent(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        stop.activate(STOP_SCOPE_INTENT, target_id=intent_id, reason="intent halt")
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert stopped
        assert record.scope == STOP_SCOPE_INTENT

    def test_capability_stop_blocks_that_capability(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        stop.activate(STOP_SCOPE_CAPABILITY, target_id=cap_id, reason="cap halt")
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert stopped
        assert record.scope == STOP_SCOPE_CAPABILITY

    def test_released_stop_does_not_block(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="global halt")
        stop.release(created.stop_id)
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert not stopped

    def test_expired_stop_does_not_block(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="global halt")
        stop.expire(created.stop_id)
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert not stopped

    def test_auto_expire_ttl(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        # Create a stop with a very short TTL (0.01 seconds)
        stop.activate(STOP_SCOPE_GLOBAL, reason="short ttl", ttl_seconds=0.01)
        time.sleep(0.05)
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert not stopped  # Should have auto-expired

    def test_assert_not_stopped_passes(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        # Should not raise
        stop.assert_not_stopped(agent_id, intent_id, cap_id)

    def test_assert_not_stopped_raises(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        stop.activate(STOP_SCOPE_GLOBAL, reason="global halt")
        with pytest.raises(EmergencyStopError):
            stop.assert_not_stopped(agent_id, intent_id, cap_id)

    def test_global_overrides_agent(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        stop.activate(STOP_SCOPE_GLOBAL, reason="global")
        stop.activate(STOP_SCOPE_AGENT, target_id=agent_id, reason="agent")
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert stopped
        # Global should be checked first
        assert record is not None
        assert record.scope == STOP_SCOPE_GLOBAL


# ---------------------------------------------------------------------------
# Tests: events
# ---------------------------------------------------------------------------


class TestEvents:
    def test_activation_creates_event(self, stop: EmergencyStop) -> None:
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test")
        events = stop.events(stop_id=created.stop_id)
        assert len(events) == 1
        assert events[0].from_status == ""
        assert events[0].to_status == "active"
        assert events[0].reason == "test"

    def test_release_creates_event(self, stop: EmergencyStop) -> None:
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test")
        stop.release(created.stop_id, reason="manual")
        events = stop.events(stop_id=created.stop_id)
        assert len(events) == 2
        assert events[1].from_status == "active"
        assert events[1].to_status == "released"
        assert events[1].reason == "manual"

    def test_expire_creates_event(self, stop: EmergencyStop) -> None:
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test")
        stop.expire(created.stop_id, reason="TTL")
        events = stop.events(stop_id=created.stop_id)
        assert len(events) == 2
        assert events[1].from_status == "active"
        assert events[1].to_status == "expired"

    def test_all_events(self, stop: EmergencyStop) -> None:
        r1 = stop.activate(STOP_SCOPE_GLOBAL, reason="g1")
        r2 = stop.activate(STOP_SCOPE_AGENT, target_id="a1", reason="a1")
        stop.release(r1.stop_id)
        events = stop.all_events()
        assert len(events) == 3  # 2 activations + 1 release

    def test_events_with_metadata(self, stop: EmergencyStop) -> None:
        meta = {"source": "test"}
        created = stop.activate(STOP_SCOPE_GLOBAL, reason="test", metadata=meta)
        events = stop.events(stop_id=created.stop_id)
        assert len(events) == 1
        assert events[0].metadata.get("source") == "test"


# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_multiple_stops_same_target(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        stop.activate(STOP_SCOPE_AGENT, target_id=agent_id, reason="first")
        stop.activate(STOP_SCOPE_AGENT, target_id=agent_id, reason="second")
        records = stop.list(scope=STOP_SCOPE_AGENT, target_id=agent_id)
        assert len(records) == 2

    def test_release_one_of_multiple(self, stop: EmergencyStop) -> None:
        agent_id, intent_id, cap_id = _make_ids()
        r1 = stop.activate(STOP_SCOPE_AGENT, target_id=agent_id, reason="first")
        stop.activate(STOP_SCOPE_AGENT, target_id=agent_id, reason="second")
        stop.release(r1.stop_id)
        # Still stopped because second is still active
        stopped, record = stop.is_stopped(agent_id, intent_id, cap_id)
        assert stopped
        assert record is not None
        assert record.reason == "second"

    def test_empty_target_id_for_non_global(self, stop: EmergencyStop) -> None:
        # Agent stop with empty target_id should still work
        record = stop.activate(STOP_SCOPE_AGENT, target_id="", reason="empty target")
        assert record.target_id == ""

    def test_very_long_reason(self, stop: EmergencyStop) -> None:
        long_reason = "x" * 10000
        record = stop.activate(STOP_SCOPE_GLOBAL, reason=long_reason)
        assert record.reason == long_reason

    def test_metadata_serialization(self, stop: EmergencyStop) -> None:
        complex_meta = {
            "nested": {"key": "value"},
            "list": [1, 2, 3],
            "bool": True,
            "null": None,
        }
        record = stop.activate(STOP_SCOPE_GLOBAL, reason="complex", metadata=complex_meta)
        assert record.metadata == complex_meta

    def test_close_and_reopen(self, db_path: str) -> None:
        stop1 = EmergencyStop(db_path)
        created = stop1.activate(STOP_SCOPE_GLOBAL, reason="persist test")
        stop1.close()

        stop2 = EmergencyStop(db_path)
        retrieved = stop2.get(created.stop_id)
        assert retrieved is not None
        assert retrieved.stop_id == created.stop_id
        assert retrieved.status == "active"
        stop2.close()

    def test_concurrent_safety(self, stop: EmergencyStop) -> None:
        import threading
        results: list[bool] = []
        errors: list[Exception] = []
        lock = threading.Lock()

        def worker() -> None:
            try:
                agent_id, intent_id, cap_id = _make_ids()
                r = stop.activate(STOP_SCOPE_GLOBAL, reason="concurrent")
                stop.release(r.stop_id)
                stopped, _ = stop.is_stopped(agent_id, intent_id, cap_id)
                with lock:
                    results.append(stopped)
            except Exception as e:
                with lock:
                    errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert all(not r for r in results)  # All released, so none stopped


# ---------------------------------------------------------------------------
# Tests: valid scopes and statuses
# ---------------------------------------------------------------------------


class TestConstants:
    def test_valid_stop_scopes(self) -> None:
        assert "global" in VALID_STOP_SCOPES
        assert "agent" in VALID_STOP_SCOPES
        assert "intent" in VALID_STOP_SCOPES
        assert "capability" in VALID_STOP_SCOPES
        assert len(VALID_STOP_SCOPES) == 4

    def test_valid_stop_statuses(self) -> None:
        assert "active" in VALID_STOP_STATUSES
        assert "released" in VALID_STOP_STATUSES
        assert "expired" in VALID_STOP_STATUSES
        assert len(VALID_STOP_STATUSES) == 3
