"""
Tests for ResumableCampaignQueue.

Exercises:
- Enqueue, get, list, count
- State transitions (success path)
- State transitions (failure/denial)
- Serialization roundtrip
- Edge cases: empty campaign_id, invalid priority, policy denial, retry
"""

import json
import os
import tempfile
import time
import unittest

from agent_environment_lab.ai_native.resumable_campaign_queue import (
    CampaignTask,
    CampaignEvent,
    CampaignPolicy,
    CampaignNotFoundError,
    InvalidStatusTransitionError,
    PolicyDeniedError,
    ResumableCampaignQueue,
)


class TestResumableCampaignQueue(unittest.TestCase):
    """Tests for ResumableCampaignQueue."""

    def setUp(self) -> None:
        self._tmpdir = tempfile.mkdtemp()
        self._db_path = os.path.join(self._tmpdir, "test_campaign_queue.db")
        self.queue = ResumableCampaignQueue(self._db_path)

    def tearDown(self) -> None:
        self.queue.close()
        if os.path.isdir(self._tmpdir):
            import shutil
            shutil.rmtree(self._tmpdir, ignore_errors=True)

    # ------------------------------------------------------------------
    # CRUD tests
    # ------------------------------------------------------------------

    def test_enqueue_and_get(self) -> None:
        """Test enqueueing a task and retrieving it."""
        task = self.queue.enqueue(
            campaign_id="campaign-1",
            task_type="build",
            payload={"target": "module_a"},
            priority=10,
            max_retries=2,
            metadata={"source": "test"},
        )
        self.assertEqual(task.campaign_id, "campaign-1")
        self.assertEqual(task.task_type, "build")
        self.assertEqual(task.payload, {"target": "module_a"})
        self.assertEqual(task.priority, 10)
        self.assertEqual(task.status, "pending")
        self.assertEqual(task.max_retries, 2)
        self.assertEqual(task.metadata, {"source": "test"})
        self.assertNotEqual(task.task_id, "")
        self.assertGreater(task.created_at, 0)

        # Retrieve by ID
        retrieved = self.queue.get_task(task.task_id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.task_id, task.task_id)
        self.assertEqual(retrieved.campaign_id, "campaign-1")
        self.assertEqual(retrieved.task_type, "build")

    def test_enqueue_empty_campaign_id_raises(self) -> None:
        """Test that empty campaign_id raises ValueError."""
        with self.assertRaises(ValueError):
            self.queue.enqueue(campaign_id="", task_type="build")

    def test_enqueue_empty_task_type_raises(self) -> None:
        """Test that empty task_type raises ValueError."""
        with self.assertRaises(ValueError):
            self.queue.enqueue(campaign_id="campaign-1", task_type="")

    def test_enqueue_invalid_priority_raises(self) -> None:
        """Test that out-of-range priority raises ValueError."""
        with self.assertRaises(ValueError):
            self.queue.enqueue(campaign_id="c", task_type="build", priority=200)

    def test_get_nonexistent_task_returns_none(self) -> None:
        """Test that get_task returns None for nonexistent task."""
        result = self.queue.get_task("nonexistent")
        self.assertIsNone(result)

    def test_require_nonexistent_task_raises(self) -> None:
        """Test that require_task raises CampaignNotFoundError."""
        with self.assertRaises(CampaignNotFoundError):
            self.queue.require_task("nonexistent")

    def test_list_tasks(self) -> None:
        """Test listing tasks with filters."""
        self.queue.enqueue(campaign_id="c1", task_type="build", priority=5)
        self.queue.enqueue(campaign_id="c1", task_type="test", priority=10)
        self.queue.enqueue(campaign_id="c2", task_type="deploy", priority=1)

        # List all
        all_tasks = self.queue.list_tasks()
        self.assertEqual(len(all_tasks), 3)

        # Filter by campaign_id
        c1_tasks = self.queue.list_tasks(campaign_id="c1")
        self.assertEqual(len(c1_tasks), 2)

        # Filter by status
        pending = self.queue.list_tasks(status="pending")
        self.assertEqual(len(pending), 3)

        # Filter by task_type
        build_tasks = self.queue.list_tasks(task_type="build")
        self.assertEqual(len(build_tasks), 1)

        # Filter by min_priority
        high_priority = self.queue.list_tasks(min_priority=5)
        self.assertEqual(len(high_priority), 2)

    def test_count_tasks(self) -> None:
        """Test counting tasks."""
        self.queue.enqueue(campaign_id="c1", task_type="build")
        self.queue.enqueue(campaign_id="c1", task_type="test")
        self.queue.enqueue(campaign_id="c2", task_type="deploy")

        self.assertEqual(self.queue.count_tasks(), 3)
        self.assertEqual(self.queue.count_tasks(campaign_id="c1"), 2)
        self.assertEqual(self.queue.count_tasks(campaign_id="c2"), 1)
        self.assertEqual(self.queue.count_tasks(status="pending"), 3)
        self.assertEqual(self.queue.count_tasks(status="completed"), 0)

    # ------------------------------------------------------------------
    # State transition tests
    # ------------------------------------------------------------------

    def test_success_path(self) -> None:
        """Test the full success path: pending -> running -> completed."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")

        # Start
        started = self.queue.start(task.task_id, worker_id="worker-1")
        self.assertEqual(started.status, "running")
        self.assertEqual(started.worker_id, "worker-1")

        # Complete
        completed = self.queue.complete(task.task_id, reason="build succeeded")
        self.assertEqual(completed.status, "completed")

        # Verify events
        events = self.queue.events(task_id=task.task_id)
        self.assertEqual(len(events), 3)
        self.assertEqual(events[0].to_status, "pending")
        self.assertEqual(events[1].to_status, "running")
        self.assertEqual(events[2].to_status, "completed")

    def test_failure_path(self) -> None:
        """Test the failure path: pending -> running -> failed."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")

        started = self.queue.start(task.task_id)
        self.assertEqual(started.status, "running")

        failed = self.queue.fail(task.task_id, error_message="build error")
        self.assertEqual(failed.status, "failed")
        self.assertEqual(failed.error_message, "build error")

    def test_pause_resume(self) -> None:
        """Test pause and resume."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")

        # Pause from pending
        paused = self.queue.pause(task.task_id, reason="waiting for resources")
        self.assertEqual(paused.status, "paused")

        # Resume
        resumed = self.queue.resume(task.task_id)
        self.assertEqual(resumed.status, "running")

        # Complete
        completed = self.queue.complete(task.task_id)
        self.assertEqual(completed.status, "completed")

    def test_cancel(self) -> None:
        """Test cancellation from various states."""
        # Cancel from pending
        task1 = self.queue.enqueue(campaign_id="c1", task_type="build")
        cancelled1 = self.queue.cancel(task1.task_id, reason="no longer needed")
        self.assertEqual(cancelled1.status, "cancelled")

        # Cancel from running
        task2 = self.queue.enqueue(campaign_id="c1", task_type="test")
        self.queue.start(task2.task_id)
        cancelled2 = self.queue.cancel(task2.task_id)
        self.assertEqual(cancelled2.status, "cancelled")

        # Cancel from paused
        task3 = self.queue.enqueue(campaign_id="c1", task_type="deploy")
        self.queue.pause(task3.task_id)
        cancelled3 = self.queue.cancel(task3.task_id)
        self.assertEqual(cancelled3.status, "cancelled")

    def test_invalid_transition_raises(self) -> None:
        """Test that invalid transitions raise InvalidStatusTransitionError."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")

        # Cannot complete from pending
        with self.assertRaises(InvalidStatusTransitionError):
            self.queue.complete(task.task_id)

        # Cannot start from completed
        self.queue.start(task.task_id)
        self.queue.complete(task.task_id)
        with self.assertRaises(InvalidStatusTransitionError):
            self.queue.start(task.task_id)

    def test_retry_on_failure(self) -> None:
        """Test automatic retry on failure when max_retries > 0."""
        task = self.queue.enqueue(
            campaign_id="c1",
            task_type="build",
            max_retries=2,
        )
        self.assertEqual(task.max_retries, 2)

        # Start and fail - should retry (transition back to running)
        self.queue.start(task.task_id)
        failed = self.queue.fail(task.task_id, error_message="transient error")
        self.assertEqual(failed.status, "running")
        self.assertEqual(failed.retry_count, 1)
        self.assertEqual(failed.error_message, "transient error")

        # Fail again - should retry again
        failed2 = self.queue.fail(task.task_id, error_message="transient error 2")
        self.assertEqual(failed2.status, "running")
        self.assertEqual(failed2.retry_count, 2)

        # Fail third time - should stay failed (exhausted retries)
        failed3 = self.queue.fail(task.task_id, error_message="final error")
        self.assertEqual(failed3.status, "failed")
        self.assertEqual(failed3.retry_count, 2)

    def test_next_ready(self) -> None:
        """Test next_ready returns pending tasks ordered by priority."""
        self.queue.enqueue(campaign_id="c1", task_type="build", priority=5)
        self.queue.enqueue(campaign_id="c1", task_type="test", priority=10)
        self.queue.enqueue(campaign_id="c1", task_type="deploy", priority=1)

        ready = self.queue.next_ready(campaign_id="c1", limit=2)
        self.assertEqual(len(ready), 2)
        # Should be ordered by priority descending
        self.assertEqual(ready[0].priority, 10)
        self.assertEqual(ready[1].priority, 5)

    # ------------------------------------------------------------------
    # Policy denial tests
    # ------------------------------------------------------------------

    def test_policy_denies_task_type(self) -> None:
        """Test that policy can deny a task type."""
        policy = CampaignPolicy(
            allowed_task_types=("build", "test"),
        )
        with self.assertRaises(PolicyDeniedError):
            self.queue.enqueue(
                campaign_id="c1",
                task_type="deploy",
                policy=policy,
            )

    def test_policy_allows_task_type(self) -> None:
        """Test that policy allows valid task types."""
        policy = CampaignPolicy(
            allowed_task_types=("build", "test", "deploy"),
        )
        task = self.queue.enqueue(
            campaign_id="c1",
            task_type="deploy",
            policy=policy,
        )
        self.assertEqual(task.task_type, "deploy")

    def test_policy_evaluator_denies_start(self) -> None:
        """Test that policy evaluator can deny starting a task."""
        def policy_evaluator(task_type: str, context: dict) -> bool:
            return task_type != "dangerous"

        queue = ResumableCampaignQueue(
            db_path=os.path.join(self._tmpdir, "test_policy_deny.db"),
            policy_evaluator=policy_evaluator,
        )
        try:
            policy = CampaignPolicy(require_policy_approval=True)
            task = queue.enqueue(campaign_id="c1", task_type="dangerous")

            # Start should fail due to policy denial
            started = queue.start(task.task_id, policy=policy)
            self.assertEqual(started.status, "failed")
        finally:
            queue.close()

    def test_capability_authorizer_denies_start(self) -> None:
        """Test that capability authorizer can deny starting a task."""
        def capability_authorizer(cap_ref: str, action: str, context: dict) -> bool:
            return cap_ref != "restricted"

        queue = ResumableCampaignQueue(
            db_path=os.path.join(self._tmpdir, "test_cap_deny.db"),
            capability_authorizer=capability_authorizer,
        )
        try:
            policy = CampaignPolicy(require_capability_token=True)
            task = queue.enqueue(campaign_id="c1", task_type="restricted")

            # Start should fail due to capability denial
            started = queue.start(task.task_id, policy=policy)
            self.assertEqual(started.status, "failed")
        finally:
            queue.close()

    # ------------------------------------------------------------------
    # Serialization tests
    # ------------------------------------------------------------------

    def test_task_serialization_roundtrip(self) -> None:
        """Test that task serialization roundtrips correctly."""
        task = self.queue.enqueue(
            campaign_id="c1",
            task_type="build",
            payload={"key": "value"},
            priority=5,
            max_retries=1,
            metadata={"source": "test"},
        )

        data = self.queue.task_to_dict(task)
        restored = self.queue.task_from_dict(data)

        self.assertEqual(restored.task_id, task.task_id)
        self.assertEqual(restored.campaign_id, task.campaign_id)
        self.assertEqual(restored.task_type, task.task_type)
        self.assertEqual(restored.payload, task.payload)
        self.assertEqual(restored.priority, task.priority)
        self.assertEqual(restored.status, task.status)
        self.assertEqual(restored.max_retries, task.max_retries)
        self.assertEqual(restored.metadata, task.metadata)

    def test_event_serialization_roundtrip(self) -> None:
        """Test that event serialization roundtrips correctly."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")
        self.queue.start(task.task_id)

        events = self.queue.events(task_id=task.task_id)
        self.assertGreater(len(events), 0)

        event = events[0]
        data = self.queue.event_to_dict(event)
        restored = self.queue.event_from_dict(data)

        self.assertEqual(restored.event_id, event.event_id)
        self.assertEqual(restored.task_id, event.task_id)
        self.assertEqual(restored.campaign_id, event.campaign_id)
        self.assertEqual(restored.from_status, event.from_status)
        self.assertEqual(restored.to_status, event.to_status)
        self.assertEqual(restored.reason, event.reason)

    # ------------------------------------------------------------------
    # Edge case tests
    # ------------------------------------------------------------------

    def test_multiple_campaigns_independent(self) -> None:
        """Test that multiple campaigns are independent."""
        t1 = self.queue.enqueue(campaign_id="c1", task_type="build")
        t2 = self.queue.enqueue(campaign_id="c2", task_type="test")

        self.queue.start(t1.task_id)
        self.queue.complete(t1.task_id)

        # t2 should still be pending
        t2_retrieved = self.queue.get_task(t2.task_id)
        self.assertEqual(t2_retrieved.status, "pending")

        # Events should be separate
        c1_events = self.queue.events(campaign_id="c1")
        c2_events = self.queue.events(campaign_id="c2")
        self.assertEqual(len(c1_events), 3)  # enqueue, start, complete
        self.assertEqual(len(c2_events), 1)  # enqueue only

    def test_all_events(self) -> None:
        """Test that all_events returns all events in order."""
        t1 = self.queue.enqueue(campaign_id="c1", task_type="build")
        t2 = self.queue.enqueue(campaign_id="c1", task_type="test")

        self.queue.start(t1.task_id)
        self.queue.complete(t1.task_id)

        all_events = self.queue.all_events()
        self.assertEqual(len(all_events), 4)  # 2 enqueue + 1 start + 1 complete

    def test_events_filtered_by_task_id(self) -> None:
        """Test that events can be filtered by task_id."""
        t1 = self.queue.enqueue(campaign_id="c1", task_type="build")
        t2 = self.queue.enqueue(campaign_id="c1", task_type="test")

        self.queue.start(t1.task_id)
        self.queue.start(t2.task_id)

        t1_events = self.queue.events(task_id=t1.task_id)
        t2_events = self.queue.events(task_id=t2.task_id)

        self.assertEqual(len(t1_events), 2)  # enqueue, start
        self.assertEqual(len(t2_events), 2)  # enqueue, start

    def test_worker_id_assignment(self) -> None:
        """Test that worker_id is assigned on start."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")
        self.assertEqual(task.worker_id, "")

        started = self.queue.start(task.task_id, worker_id="worker-42")
        self.assertEqual(started.worker_id, "worker-42")

    def test_error_message_persists(self) -> None:
        """Test that error_message persists after failure."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")
        self.queue.start(task.task_id)
        self.queue.fail(task.task_id, error_message="something went wrong")

        retrieved = self.queue.get_task(task.task_id)
        self.assertEqual(retrieved.error_message, "something went wrong")

    def test_retry_with_max_retries_zero(self) -> None:
        """Test that max_retries=0 means no retry."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build", max_retries=0)
        self.queue.start(task.task_id)
        failed = self.queue.fail(task.task_id, error_message="error")
        self.assertEqual(failed.status, "failed")
        self.assertEqual(failed.retry_count, 0)

    def test_retry_exhausted(self) -> None:
        """Test that retry is exhausted after max_retries attempts."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build", max_retries=1)
        self.queue.start(task.task_id)

        # First failure -> retry (back to running)
        failed1 = self.queue.fail(task.task_id, error_message="error 1")
        self.assertEqual(failed1.status, "running")
        self.assertEqual(failed1.retry_count, 1)

        # Second failure -> stay failed
        failed2 = self.queue.fail(task.task_id, error_message="error 2")
        self.assertEqual(failed2.status, "failed")
        self.assertEqual(failed2.retry_count, 1)

    def test_cancel_from_failed(self) -> None:
        """Test that a failed task can be cancelled."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")
        self.queue.start(task.task_id)
        self.queue.fail(task.task_id, error_message="error")
        cancelled = self.queue.cancel(task.task_id, reason="manual override")
        self.assertEqual(cancelled.status, "cancelled")

    def test_pause_from_pending(self) -> None:
        """Test that a pending task can be paused."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")
        paused = self.queue.pause(task.task_id)
        self.assertEqual(paused.status, "paused")

    def test_resume_from_paused(self) -> None:
        """Test that a paused task can be resumed."""
        task = self.queue.enqueue(campaign_id="c1", task_type="build")
        self.queue.pause(task.task_id)
        resumed = self.queue.resume(task.task_id)
        self.assertEqual(resumed.status, "running")

    def test_next_ready_empty(self) -> None:
        """Test that next_ready returns empty list when no tasks are pending."""
        ready = self.queue.next_ready()
        self.assertEqual(ready, [])

    def test_next_ready_excludes_non_pending(self) -> None:
        """Test that next_ready excludes non-pending tasks."""
        t1 = self.queue.enqueue(campaign_id="c1", task_type="build")
        self.queue.enqueue(campaign_id="c1", task_type="test")

        self.queue.start(t1.task_id)

        ready = self.queue.next_ready()
        self.assertEqual(len(ready), 1)  # only the pending test task

    def test_close_twice(self) -> None:
        """Test that close can be called multiple times without error."""
        self.queue.close()
        # Second close should not raise
        self.queue.close()


if __name__ == "__main__":
    unittest.main()
