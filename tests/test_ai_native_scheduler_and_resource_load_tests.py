import json
import time
import unittest

from agent_environment_lab.ai_native.intent_scheduler import (
    IntentScheduler,
    DependencyNotMetError,
    IntentNotFoundError,
    InvalidStatusTransitionError,
    RetryStrategy,
    SchedulerEntry,
    IntentSchedulerError,
)
from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    BudgetExhaustedError,
)
from agent_environment_lab.ai_native.budget_planner import BudgetPlanner
from agent_environment_lab.ai_native.scheduler_and_resource_load_tests import (
    LoadConfig,
    LoadResult,
    run_load_test,
)


class TestSchedulerAndResourceLoadTests(unittest.TestCase):
    def setUp(self):
        self.scheduler = IntentScheduler(":memory:")
        self.allocator = ResourceAllocator(":memory:")
        self.planner = BudgetPlanner(":memory:")

    def tearDown(self):
        self.scheduler.close()
        self.allocator.close()
        self.planner.close()

    def test_basic_load_no_budget(self):
        config = LoadConfig(
            num_tasks=10,
            deadline_probability=0.0,
            dependency_probability=0.0,
            retry_strategy=RetryStrategy.NO_RETRY,
            max_retries=0,
        )
        result = run_load_test(
            self.scheduler, self.allocator, self.planner, config, seed=1
        )
        self.assertEqual(result.total_registered, 10)
        # At least one task should have progressed beyond registration
        self.assertTrue(
            result.total_completed + result.total_failed + result.total_cancelled > 0
        )
        # Sanity: no task should be both completed and failed
        for t in result.tasks:
            self.assertFalse(t.completed and t.failed)

    def test_dependency_ordering(self):
        config = LoadConfig(
            num_tasks=5,
            deadline_probability=0.0,
            dependency_probability=1.0,  # each task depends on preceding one (except first)
            retry_strategy=RetryStrategy.NO_RETRY,
            max_retries=0,
            pause_probability=0.0,
            cancel_probability=0.0,
            fail_probability=0.0,
        )
        result = run_load_test(
            self.scheduler, self.allocator, self.planner, config, seed=1
        )
        # All tasks should eventually reach a terminal state
        terminal = {"completed", "failed", "cancelled"}
        entries = [self.scheduler.get(t.intent_id) for t in result.tasks]
        statuses = {e.status for e in entries if e is not None}
        self.assertTrue(terminal.issuperset(statuses) or not statuses.difference(terminal))

    def test_deadline_causes_failure(self):
        # Set deadlines in the past so tasks fail immediately
        config = LoadConfig(
            num_tasks=5,
            deadline_probability=1.0,
            deadline_min_seconds=-0.001,
            deadline_max_seconds=-0.001,
            retry_strategy=RetryStrategy.NO_RETRY,
        )
        result = run_load_test(
            self.scheduler, self.allocator, self.planner, config, seed=1
        )
        self.assertGreaterEqual(result.total_failed, 1)

    def test_retry_with_backoff(self):
        config = LoadConfig(
            num_tasks=2,
            retry_strategy=RetryStrategy.EXPONENTIAL_BACKOFF,
            max_retries=2,
            retry_delay_seconds=0.001,
            fail_probability=1.0,
            cancel_probability=0.0,
            pause_probability=0.0,
        )
        result = run_load_test(
            self.scheduler, self.allocator, self.planner, config, seed=1
        )
        # After max retries the tasks should be failed
        self.assertGreaterEqual(result.total_failed, 1)
        retry_events = [e for e in result.scheduler_events if e.get("to_status") == "retrying"]
        self.assertGreater(len(retry_events), 0)

    def test_pause_cancel(self):
        config = LoadConfig(
            num_tasks=10,
            pause_probability=0.5,
            cancel_probability=0.3,
            fail_probability=0.0,
            retry_strategy=RetryStrategy.NO_RETRY,
        )
        result = run_load_test(
            self.scheduler, self.allocator, self.planner, config, seed=1
        )
        self.assertGreater(result.total_paused, 0)
        self.assertGreater(result.total_cancelled, 0)
        # Paused tasks should eventually be resumed or cancelled
        for t in result.tasks:
            if t.paused and not t.cancelled:
                # Should have been resumed at least once
                self.assertTrue(t.resumed)

    def test_budget_exhausted(self):
        config = LoadConfig(
            num_tasks=5,
            budget_limit=0.1,
            fail_probability=1.0,  # every running task will attempt to allocate
            retry_strategy=RetryStrategy.NO_RETRY,
        )
        result = run_load_test(
            self.scheduler, self.allocator, self.planner, config, seed=1
        )
        self.assertGreaterEqual(result.total_budget_exhausted, 1)
        # Verify that budget was not exceeded for any task
        for t in result.tasks:
            usage = self.allocator.get_usage(t.intent_id, "cpu_time")
            self.assertLessEqual(usage.total_used, config.budget_limit + 1e-9)

    def test_policy_denial(self):
        # Policy denies tasks whose id has an even hash (pseudo-random)
        def deny_even_hash(intent_id: str) -> bool:
            return hash(intent_id) % 2 != 0

        config = LoadConfig(
            num_tasks=20,
            policy_check=deny_even_hash,
        )
        result = run_load_test(
            self.scheduler, self.allocator, self.planner, config, seed=1
        )
        # Not all tasks may be registered; some should be missing
        self.assertLessEqual(result.total_registered, config.num_tasks)
        # At least one task must be registered (if not all denied)
        self.assertGreater(result.total_registered, 0)

    def test_serialization_roundtrip(self):
        config = LoadConfig(num_tasks=3)
        result = run_load_test(
            self.scheduler, self.allocator, self.planner, config, seed=1
        )
        json_str = result.to_json()
        data = json.loads(json_str)
        self.assertIn("config", data)
        self.assertIn("tasks", data)
        self.assertIn("scheduler_events", data)
        self.assertEqual(len(data["tasks"]), result.total_registered)
        # Simple sanity: all events have required keys
        for ev in data["scheduler_events"]:
            self.assertIn("event_id", ev)
            self.assertIn("intent_id", ev)

    def test_no_invalid_transitions(self):
        """Run a moderate load and verify that no invalid state transitions occurred."""
        config = LoadConfig(
            num_tasks=15,
            deadline_probability=0.2,
            dependency_probability=0.2,
            retry_strategy=RetryStrategy.FIXED,
            max_retries=1,
            retry_delay_seconds=0.001,
            pause_probability=0.1,
            cancel_probability=0.1,
            fail_probability=0.1,
        )
        result = run_load_test(
            self.scheduler, self.allocator, self.planner, config, seed=7
        )
        # Check that each task's status is valid according to the scheduler's state machine.
        valid_transitions = {
            "": {"pending"},
            "pending": {"running", "paused", "cancelled", "failed"},
            "running": {"completed", "failed", "paused", "cancelled"},
            "paused": {"running", "cancelled"},
            "completed": set(),
            "failed": {"retrying", "cancelled"},
            "cancelled": set(),
            "retrying": {"running", "failed", "cancelled"},
        }
        events = result.scheduler_events
        # Reconstruct per-intent state sequence
        intent_states: dict[str, str] = {}
        for ev in events:
            intent_id = ev["intent_id"]
            from_status = ev["from_status"]
            to_status = ev["to_status"]
            if from_status not in valid_transitions:
                self.fail(f"Unknown from_status {from_status!r}")
            if to_status not in valid_transitions:
                self.fail(f"Unknown to_status {to_status!r}")
            allowed_from = valid_transitions[from_status]
            if to_status not in allowed_from:
                self.fail(
                    f"Invalid transition {from_status!r} -> {to_status!r} for {intent_id}"
                )
            intent_states[intent_id] = to_status

        # All terminal states are allowed
        terminal = {"completed", "cancelled", "failed"}
        for t in result.tasks:
            entry = self.scheduler.get(t.intent_id)
            if entry is not None:
                self.assertIn(entry.status, valid_transitions)

        # Every started task should have appeared in events
        started_ids = {t.intent_id for t in result.tasks if t.started}
        for ev in events:
            if ev["to_status"] == "running":
                started_ids.discard(ev["intent_id"])
        self.assertEqual(
            len(started_ids), 0,
            "Some tasks were marked started without a corresponding event"
        )


if __name__ == "__main__":
    unittest.main()
