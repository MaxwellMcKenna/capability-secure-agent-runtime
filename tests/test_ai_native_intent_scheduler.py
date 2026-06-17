"""
Tests for the IntentScheduler module.

Covers:
- Registration and CRUD
- Priority validation
- Status transitions (start, complete, fail, pause, resume, cancel)
- Dependency checking
- Deadline enforcement
- Retry logic (fixed and exponential backoff)
- Event recording
- Edge cases (invalid transitions, missing intents, duplicate registration)
"""

import json
import os
import tempfile
import time
import pytest

from agent_environment_lab.ai_native.intent_scheduler import (
    IntentScheduler,
    IntentSchedulerError,
    InvalidPriorityError,
    InvalidStatusTransitionError,
    DependencyNotMetError,
    IntentNotFoundError,
    RetryStrategy,
    SchedulerEntry,
    SchedulerEvent,
    MIN_PRIORITY,
    MAX_PRIORITY,
    DEFAULT_PRIORITY,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def scheduler(db_path: str) -> IntentScheduler:
    """Create a fresh IntentScheduler for testing."""
    sched = IntentScheduler(db_path)
    yield sched
    sched.close()


# ---------------------------------------------------------------------------
# Registration tests
# ---------------------------------------------------------------------------


class TestRegistration:
    def test_register_defaults(self, scheduler: IntentScheduler) -> None:
        entry = scheduler.register("intent-1")
        assert entry.intent_id == "intent-1"
        assert entry.priority == DEFAULT_PRIORITY
        assert entry.deadline is None
        assert entry.dependencies == ()
        assert entry.status == "pending"
        assert entry.retry_strategy == RetryStrategy.NO_RETRY
        assert entry.max_retries == 0
        assert entry.retry_count == 0
        assert entry.retry_delay_seconds == 1.0
        assert entry.created_at > 0
        assert entry.updated_at > 0
        assert entry.metadata == {}

    def test_register_with_all_fields(self, scheduler: IntentScheduler) -> None:
        deadline = time.time() + 3600
        entry = scheduler.register(
            intent_id="intent-2",
            priority=50,
            deadline=deadline,
            dependencies=["intent-1"],
            retry_strategy=RetryStrategy.FIXED,
            max_retries=3,
            retry_delay_seconds=2.5,
            metadata={"key": "value"},
        )
        assert entry.intent_id == "intent-2"
        assert entry.priority == 50
        assert entry.deadline == deadline
        assert entry.dependencies == ("intent-1",)
        assert entry.retry_strategy == RetryStrategy.FIXED
        assert entry.max_retries == 3
        assert entry.retry_count == 0
        assert entry.retry_delay_seconds == 2.5
        assert entry.metadata == {"key": "value"}

    def test_register_duplicate_raises(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        with pytest.raises(ValueError, match="already registered"):
            scheduler.register("intent-1")

    def test_register_empty_id_raises(self, scheduler: IntentScheduler) -> None:
        with pytest.raises(ValueError, match="non-empty"):
            scheduler.register("")

    def test_register_invalid_priority_low(self, scheduler: IntentScheduler) -> None:
        with pytest.raises(InvalidPriorityError):
            scheduler.register("intent-1", priority=MIN_PRIORITY - 1)

    def test_register_invalid_priority_high(self, scheduler: IntentScheduler) -> None:
        with pytest.raises(InvalidPriorityError):
            scheduler.register("intent-1", priority=MAX_PRIORITY + 1)

    def test_register_boundary_priorities(self, scheduler: IntentScheduler) -> None:
        entry_low = scheduler.register("intent-low", priority=MIN_PRIORITY)
        assert entry_low.priority == MIN_PRIORITY
        entry_high = scheduler.register("intent-high", priority=MAX_PRIORITY)
        assert entry_high.priority == MAX_PRIORITY


# ---------------------------------------------------------------------------
# CRUD tests
# ---------------------------------------------------------------------------


class TestCRUD:
    def test_get_existing(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        entry = scheduler.get("intent-1")
        assert entry is not None
        assert entry.intent_id == "intent-1"

    def test_get_nonexistent(self, scheduler: IntentScheduler) -> None:
        assert scheduler.get("nonexistent") is None

    def test_require_existing(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        entry = scheduler.require("intent-1")
        assert entry.intent_id == "intent-1"

    def test_require_nonexistent_raises(self, scheduler: IntentScheduler) -> None:
        with pytest.raises(IntentNotFoundError):
            scheduler.require("nonexistent")

    def test_unregister_existing(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        assert scheduler.unregister("intent-1") is True
        assert scheduler.get("intent-1") is None

    def test_unregister_nonexistent(self, scheduler: IntentScheduler) -> None:
        assert scheduler.unregister("nonexistent") is False

    def test_list_all(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1", priority=10)
        scheduler.register("intent-2", priority=20)
        scheduler.register("intent-3", priority=5)
        entries = scheduler.list()
        assert len(entries) == 3
        # Should be ordered by priority descending
        assert [e.intent_id for e in entries] == ["intent-2", "intent-1", "intent-3"]

    def test_list_by_status(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.register("intent-2")
        scheduler.start("intent-1")
        entries = scheduler.list(status="running")
        assert len(entries) == 1
        assert entries[0].intent_id == "intent-1"

    def test_list_by_min_priority(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1", priority=10)
        scheduler.register("intent-2", priority=20)
        scheduler.register("intent-3", priority=5)
        entries = scheduler.list(min_priority=10)
        assert len(entries) == 2
        assert {e.intent_id for e in entries} == {"intent-1", "intent-2"}


# ---------------------------------------------------------------------------
# Status transition tests
# ---------------------------------------------------------------------------


class TestStatusTransitions:
    def test_start_pending_to_running(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        entry = scheduler.start("intent-1")
        assert entry.status == "running"

    def test_start_nonexistent_raises(self, scheduler: IntentScheduler) -> None:
        with pytest.raises(IntentNotFoundError):
            scheduler.start("nonexistent")

    def test_start_already_running_raises(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.start("intent-1")

    def test_complete_running_to_completed(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        entry = scheduler.complete("intent-1")
        assert entry.status == "completed"

    def test_complete_pending_raises(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.complete("intent-1")

    def test_fail_running_to_failed(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        entry = scheduler.fail("intent-1")
        assert entry.status == "failed"

    def test_pause_pending(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        entry = scheduler.pause("intent-1")
        assert entry.status == "paused"

    def test_pause_running(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        entry = scheduler.pause("intent-1")
        assert entry.status == "paused"

    def test_resume_paused(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.pause("intent-1")
        entry = scheduler.resume("intent-1")
        assert entry.status == "running"

    def test_resume_running_raises(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.resume("intent-1")

    def test_cancel_pending(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        entry = scheduler.cancel("intent-1")
        assert entry.status == "cancelled"

    def test_cancel_running(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        entry = scheduler.cancel("intent-1")
        assert entry.status == "cancelled"

    def test_cancel_paused(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.pause("intent-1")
        entry = scheduler.cancel("intent-1")
        assert entry.status == "cancelled"

    def test_cancel_completed_raises(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        scheduler.complete("intent-1")
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.cancel("intent-1")

    def test_cancel_failed(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        scheduler.fail("intent-1")
        entry = scheduler.cancel("intent-1")
        assert entry.status == "cancelled"

    def test_cancel_cancelled_raises(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.cancel("intent-1")
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.cancel("intent-1")


# ---------------------------------------------------------------------------
# Dependency tests
# ---------------------------------------------------------------------------


class TestDependencies:
    def test_dependency_met(self, scheduler: IntentScheduler) -> None:
        scheduler.register("dep-1")
        scheduler.register("intent-1", dependencies=["dep-1"])
        scheduler.start("dep-1")
        scheduler.complete("dep-1")
        entry = scheduler.start("intent-1")
        assert entry.status == "running"

    def test_dependency_not_met(self, scheduler: IntentScheduler) -> None:
        scheduler.register("dep-1")
        scheduler.register("intent-1", dependencies=["dep-1"])
        with pytest.raises(DependencyNotMetError):
            scheduler.start("intent-1")

    def test_dependency_not_registered(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1", dependencies=["nonexistent"])
        with pytest.raises(DependencyNotMetError):
            scheduler.start("intent-1")

    def test_multiple_dependencies_all_met(self, scheduler: IntentScheduler) -> None:
        scheduler.register("dep-1")
        scheduler.register("dep-2")
        scheduler.register("intent-1", dependencies=["dep-1", "dep-2"])
        scheduler.start("dep-1")
        scheduler.complete("dep-1")
        scheduler.start("dep-2")
        scheduler.complete("dep-2")
        entry = scheduler.start("intent-1")
        assert entry.status == "running"

    def test_multiple_dependencies_one_not_met(self, scheduler: IntentScheduler) -> None:
        scheduler.register("dep-1")
        scheduler.register("dep-2")
        scheduler.register("intent-1", dependencies=["dep-1", "dep-2"])
        scheduler.start("dep-1")
        scheduler.complete("dep-1")
        with pytest.raises(DependencyNotMetError):
            scheduler.start("intent-1")


# ---------------------------------------------------------------------------
# Deadline tests
# ---------------------------------------------------------------------------


class TestDeadline:
    def test_deadline_not_passed(self, scheduler: IntentScheduler) -> None:
        deadline = time.time() + 3600
        scheduler.register("intent-1", deadline=deadline)
        entry = scheduler.start("intent-1")
        assert entry.status == "running"

    def test_deadline_passed_fails(self, scheduler: IntentScheduler) -> None:
        deadline = time.time() - 1  # 1 second in the past
        scheduler.register("intent-1", deadline=deadline)
        entry = scheduler.start("intent-1")
        assert entry.status == "failed"

    def test_deadline_no_deadline(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        entry = scheduler.start("intent-1")
        assert entry.status == "running"


# ---------------------------------------------------------------------------
# Retry tests
# ---------------------------------------------------------------------------


class TestRetry:
    def test_no_retry_fails_directly(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        entry = scheduler.fail("intent-1")
        assert entry.status == "failed"
        assert entry.retry_count == 0

    def test_fixed_retry_transitions_to_retrying(self, scheduler: IntentScheduler) -> None:
        scheduler.register(
            "intent-1",
            retry_strategy=RetryStrategy.FIXED,
            max_retries=3,
            retry_delay_seconds=0.01,
        )
        scheduler.start("intent-1")
        entry = scheduler.fail("intent-1")
        assert entry.status == "retrying"
        assert entry.retry_count == 1

    def test_fixed_retry_then_retry_succeeds(self, scheduler: IntentScheduler) -> None:
        scheduler.register(
            "intent-1",
            retry_strategy=RetryStrategy.FIXED,
            max_retries=3,
            retry_delay_seconds=0.01,
        )
        scheduler.start("intent-1")
        scheduler.fail("intent-1")
        entry = scheduler.retry("intent-1")
        assert entry.status == "running"
        assert entry.retry_count == 1

    def test_exponential_backoff_retry(self, scheduler: IntentScheduler) -> None:
        scheduler.register(
            "intent-1",
            retry_strategy=RetryStrategy.EXPONENTIAL_BACKOFF,
            max_retries=3,
            retry_delay_seconds=0.01,
        )
        scheduler.start("intent-1")
        scheduler.fail("intent-1")
        entry = scheduler.retry("intent-1")
        assert entry.status == "running"
        assert entry.retry_count == 1

    def test_max_retries_exceeded_fails(self, scheduler: IntentScheduler) -> None:
        scheduler.register(
            "intent-1",
            retry_strategy=RetryStrategy.FIXED,
            max_retries=1,
            retry_delay_seconds=0.01,
        )
        scheduler.start("intent-1")
        # First failure -> retrying
        entry = scheduler.fail("intent-1")
        assert entry.status == "retrying"
        assert entry.retry_count == 1
        # Retry -> running
        scheduler.retry("intent-1")
        # Second failure -> should fail (max_retries=1)
        entry = scheduler.fail("intent-1")
        assert entry.status == "failed"
        assert entry.retry_count == 1  # not incremented on final failure

    def test_retry_from_failed_without_retry_strategy_raises(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        scheduler.fail("intent-1")
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.retry("intent-1")

    def test_retry_from_running_raises(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.retry("intent-1")


# ---------------------------------------------------------------------------
# Event recording tests
# ---------------------------------------------------------------------------


class TestEvents:
    def test_registration_creates_event(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        events = scheduler.events("intent-1")
        assert len(events) == 1
        assert events[0].from_status == ""
        assert events[0].to_status == "pending"
        assert events[0].reason == "registered"

    def test_transition_creates_event(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        events = scheduler.events("intent-1")
        assert len(events) == 2
        assert events[1].from_status == "pending"
        assert events[1].to_status == "running"

    def test_multiple_transitions(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        scheduler.pause("intent-1")
        scheduler.resume("intent-1")
        scheduler.complete("intent-1")
        events = scheduler.events("intent-1")
        assert len(events) == 5
        expected = [
            ("", "pending"),
            ("pending", "running"),
            ("running", "paused"),
            ("paused", "running"),
            ("running", "completed"),
        ]
        for event, (from_s, to_s) in zip(events, expected):
            assert event.from_status == from_s
            assert event.to_status == to_s

    def test_all_events(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.register("intent-2")
        scheduler.start("intent-1")
        events = scheduler.all_events()
        assert len(events) == 3  # 2 registrations + 1 start

    def test_event_metadata(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1", metadata={"key": "value"})
        events = scheduler.events("intent-1")
        assert len(events) == 1
        assert events[0].metadata == {}


# ---------------------------------------------------------------------------
# next_ready tests
# ---------------------------------------------------------------------------


class TestNextReady:
    def test_next_ready_returns_pending(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1", priority=10)
        scheduler.register("intent-2", priority=20)
        ready = scheduler.next_ready()
        assert len(ready) == 2
        assert ready[0].intent_id == "intent-2"  # higher priority first

    def test_next_ready_excludes_running(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        ready = scheduler.next_ready()
        assert len(ready) == 0

    def test_next_ready_excludes_completed(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        scheduler.complete("intent-1")
        ready = scheduler.next_ready()
        assert len(ready) == 0

    def test_next_ready_excludes_failed(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        scheduler.fail("intent-1")
        ready = scheduler.next_ready()
        assert len(ready) == 0

    def test_next_ready_excludes_cancelled(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.cancel("intent-1")
        ready = scheduler.next_ready()
        assert len(ready) == 0

    def test_next_ready_excludes_paused(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.pause("intent-1")
        ready = scheduler.next_ready()
        assert len(ready) == 0

    def test_next_ready_respects_dependencies(self, scheduler: IntentScheduler) -> None:
        scheduler.register("dep-1")
        scheduler.register("intent-1", dependencies=["dep-1"])
        ready = scheduler.next_ready()
        assert len(ready) == 1  # only dep-1 is ready
        assert ready[0].intent_id == "dep-1"

    def test_next_ready_respects_deadline(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1", deadline=time.time() - 1)  # past deadline
        ready = scheduler.next_ready()
        assert len(ready) == 0

    def test_next_ready_limit(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1")
        scheduler.register("intent-2")
        scheduler.register("intent-3")
        ready = scheduler.next_ready(limit=2)
        assert len(ready) == 2

    def test_next_ready_min_priority(self, scheduler: IntentScheduler) -> None:
        scheduler.register("intent-1", priority=10)
        scheduler.register("intent-2", priority=20)
        scheduler.register("intent-3", priority=5)
        ready = scheduler.next_ready(min_priority=10)
        assert len(ready) == 2
        assert {e.intent_id for e in ready} == {"intent-1", "intent-2"}


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_serialization_roundtrip(self, scheduler: IntentScheduler) -> None:
        """Test that entries can be serialized and deserialized via JSON."""
        scheduler.register(
            "intent-1",
            priority=42,
            deadline=1234567890.0,
            dependencies=["dep-1"],
            retry_strategy=RetryStrategy.EXPONENTIAL_BACKOFF,
            max_retries=5,
            retry_delay_seconds=2.0,
            metadata={"foo": "bar"},
        )
        entry = scheduler.require("intent-1")
        data = {
            "intent_id": entry.intent_id,
            "priority": entry.priority,
            "deadline": entry.deadline,
            "dependencies": list(entry.dependencies),
            "status": entry.status,
            "retry_strategy": entry.retry_strategy.value,
            "max_retries": entry.max_retries,
            "retry_count": entry.retry_count,
            "retry_delay_seconds": entry.retry_delay_seconds,
            "created_at": entry.created_at,
            "updated_at": entry.updated_at,
            "metadata": entry.metadata,
        }
        json_str = json.dumps(data, sort_keys=True)
        restored = json.loads(json_str)
        assert restored["intent_id"] == "intent-1"
        assert restored["priority"] == 42
        assert restored["deadline"] == 1234567890.0
        assert restored["dependencies"] == ["dep-1"]
        assert restored["status"] == "pending"
        assert restored["retry_strategy"] == "exponential_backoff"
        assert restored["max_retries"] == 5
        assert restored["retry_count"] == 0
        assert restored["retry_delay_seconds"] == 2.0
        assert restored["metadata"] == {"foo": "bar"}

    def test_events_serialization(self, scheduler: IntentScheduler) -> None:
        """Test that events can be serialized and deserialized via JSON."""
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        events = scheduler.events("intent-1")
        assert len(events) == 2
        for event in events:
            data = {
                "event_id": event.event_id,
                "intent_id": event.intent_id,
                "from_status": event.from_status,
                "to_status": event.to_status,
                "reason": event.reason,
                "timestamp": event.timestamp,
                "metadata": event.metadata,
            }
            json_str = json.dumps(data, sort_keys=True)
            restored = json.loads(json_str)
            assert restored["event_id"] == event.event_id
            assert restored["intent_id"] == event.intent_id
            assert restored["from_status"] == event.from_status
            assert restored["to_status"] == event.to_status

    def test_close_and_reopen(self, db_path: str) -> None:
        """Test that data persists across close/reopen."""
        sched1 = IntentScheduler(db_path)
        sched1.register("intent-1", priority=10)
        sched1.start("intent-1")
        sched1.complete("intent-1")
        sched1.close()

        sched2 = IntentScheduler(db_path)
        entry = sched2.require("intent-1")
        assert entry.status == "completed"
        assert entry.priority == 10
        events = sched2.events("intent-1")
        assert len(events) == 3
        sched2.close()

    def test_concurrent_access(self, db_path: str) -> None:
        """Test that the scheduler handles concurrent access safely."""
        import threading

        sched = IntentScheduler(db_path)
        errors: list[Exception] = []
        lock = threading.Lock()

        def worker(worker_id: int) -> None:
            try:
                intent_id = f"intent-{worker_id}"
                sched.register(intent_id, priority=worker_id)
                sched.start(intent_id)
                sched.complete(intent_id)
            except Exception as e:
                with lock:
                    errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        entries = sched.list()
        assert len(entries) == 10
        sched.close()

    def test_denial_failure_missing_intent(self, scheduler: IntentScheduler) -> None:
        """Test that operations on missing intents fail closed."""
        with pytest.raises(IntentNotFoundError):
            scheduler.start("nonexistent")
        with pytest.raises(IntentNotFoundError):
            scheduler.complete("nonexistent")
        with pytest.raises(IntentNotFoundError):
            scheduler.fail("nonexistent")
        with pytest.raises(IntentNotFoundError):
            scheduler.pause("nonexistent")
        with pytest.raises(IntentNotFoundError):
            scheduler.resume("nonexistent")
        with pytest.raises(IntentNotFoundError):
            scheduler.cancel("nonexistent")
        with pytest.raises(IntentNotFoundError):
            scheduler.retry("nonexistent")

    def test_denial_failure_invalid_transition(self, scheduler: IntentScheduler) -> None:
        """Test that invalid transitions fail closed."""
        scheduler.register("intent-1")
        scheduler.start("intent-1")
        scheduler.complete("intent-1")
        # Cannot start a completed intent
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.start("intent-1")
        # Cannot pause a completed intent
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.pause("intent-1")
        # Cannot fail a completed intent
        with pytest.raises(InvalidStatusTransitionError):
            scheduler.fail("intent-1")
