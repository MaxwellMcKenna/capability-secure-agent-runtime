"""Tests for the AI-native eval harness."""

import os
import tempfile
import unittest
from src.agent_environment_lab.ai_native.eval_harness import (
    EvalTask,
    EvalRun,
    EvalScore,
    EvalHarness,
)


class TestEvalHarness(unittest.TestCase):
    """Test suite for EvalHarness."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.persist_path = os.path.join(self.temp_dir, "test_eval_runs.jsonl")
        self.harness = EvalHarness(persist_path=self.persist_path)

    def tearDown(self):
        if os.path.exists(self.persist_path):
            os.remove(self.persist_path)
        os.rmdir(self.temp_dir)

    def test_pass_task(self):
        """Test a task that passes verification."""
        task = EvalTask(
            task_id="test-pass",
            name="Pass Task",
            setup="none",
            goal="return 42",
            expected=42,
            verifier=lambda result, expected: result == expected,
        )
        run = self.harness.run_task(task, task_fn=lambda: 42)
        self.assertTrue(run.success)
        self.assertIsNone(run.error)
        self.assertGreaterEqual(run.latency, 0)

    def test_fail_task(self):
        """Test a task that fails verification."""
        task = EvalTask(
            task_id="test-fail",
            name="Fail Task",
            setup="none",
            goal="return 0",
            expected=1,
            verifier=lambda result, expected: result == expected,
        )
        run = self.harness.run_task(task, task_fn=lambda: 0)
        self.assertFalse(run.success)
        self.assertIsNone(run.error)

    def test_task_exception(self):
        """Test a task that raises an exception."""
        def failing_fn():
            raise ValueError("something went wrong")

        task = EvalTask(
            task_id="test-exception",
            name="Exception Task",
            setup="none",
            goal="raise error",
            expected=None,
            verifier=lambda result, expected: True,
        )
        run = self.harness.run_task(task, task_fn=failing_fn)
        self.assertFalse(run.success)
        self.assertEqual(run.error, "something went wrong")

    def test_persistence(self):
        """Test that runs are persisted to JSONL and can be loaded."""
        task = EvalTask(
            task_id="test-persist",
            name="Persist Task",
            setup="none",
            goal="return 1",
            expected=1,
            verifier=lambda result, expected: result == expected,
        )
        run = self.harness.run_task(task, task_fn=lambda: 1)
        self.assertTrue(run.success)

        # Load runs from file
        loaded_runs = self.harness.load_runs()
        self.assertEqual(len(loaded_runs), 1)
        self.assertEqual(loaded_runs[0].run_id, run.run_id)
        self.assertTrue(loaded_runs[0].success)

    def test_aggregate_summary(self):
        """Test aggregate score computation."""
        # Create two passing tasks and one failing task
        pass_task = EvalTask(
            task_id="agg-pass",
            name="Agg Pass",
            setup="none",
            goal="return 1",
            expected=1,
            verifier=lambda result, expected: result == expected,
        )
        fail_task = EvalTask(
            task_id="agg-fail",
            name="Agg Fail",
            setup="none",
            goal="return 0",
            expected=1,
            verifier=lambda result, expected: result == expected,
        )

        self.harness.run_task(pass_task, task_fn=lambda: 1, cost=0.5)
        self.harness.run_task(pass_task, task_fn=lambda: 1, cost=0.3)
        self.harness.run_task(fail_task, task_fn=lambda: 0, cost=0.2)

        score = self.harness.aggregate()
        self.assertEqual(score.total_tasks, 3)
        self.assertEqual(score.passed, 2)
        self.assertEqual(score.failed, 1)
        self.assertAlmostEqual(score.pass_rate, 2 / 3)
        self.assertAlmostEqual(score.total_cost, 1.0)
        self.assertGreater(score.avg_latency, 0)

    def test_aggregate_empty(self):
        """Test aggregate with no runs."""
        score = self.harness.aggregate()
        self.assertEqual(score.total_tasks, 0)
        self.assertEqual(score.passed, 0)
        self.assertEqual(score.failed, 0)
        self.assertEqual(score.pass_rate, 0.0)

    def test_clear_runs(self):
        """Test clearing runs removes in-memory and persisted data."""
        task = EvalTask(
            task_id="test-clear",
            name="Clear Task",
            setup="none",
            goal="return 1",
            expected=1,
            verifier=lambda result, expected: result == expected,
        )
        self.harness.run_task(task, task_fn=lambda: 1)
        self.assertEqual(len(self.harness._runs), 1)
        self.assertTrue(os.path.exists(self.persist_path))

        self.harness.clear_runs()
        self.assertEqual(len(self.harness._runs), 0)
        self.assertFalse(os.path.exists(self.persist_path))

    def test_metrics_fields(self):
        """Test that all metrics fields are recorded correctly."""
        task = EvalTask(
            task_id="test-metrics",
            name="Metrics Task",
            setup="none",
            goal="return 1",
            expected=1,
            verifier=lambda result, expected: result == expected,
        )
        run = self.harness.run_task(
            task,
            task_fn=lambda: 1,
            cost=2.0,
            unsafe_denials=1,
            verified_commits=3,
            reusable_capabilities_created=5,
        )
        self.assertEqual(run.cost, 2.0)
        self.assertEqual(run.unsafe_denials, 1)
        self.assertEqual(run.verified_commits, 3)
        self.assertEqual(run.reusable_capabilities_created, 5)

    def test_eval_run_to_dict_roundtrip(self):
        """Test EvalRun serialization roundtrip."""
        run = EvalRun(
            run_id="test-rt",
            task_id="t1",
            task_name="Roundtrip",
            success=True,
            latency=0.123,
            cost=1.0,
            unsafe_denials=0,
            verified_commits=1,
            reusable_capabilities_created=2,
        )
        d = run.to_dict()
        restored = EvalRun.from_dict(d)
        self.assertEqual(restored.run_id, run.run_id)
        self.assertEqual(restored.success, run.success)
        self.assertAlmostEqual(restored.latency, run.latency)

    def test_eval_score_to_dict_roundtrip(self):
        """Test EvalScore serialization roundtrip."""
        score = EvalScore(
            total_tasks=10,
            passed=8,
            failed=2,
            avg_latency=0.5,
            total_cost=5.0,
            total_unsafe_denials=1,
            total_verified_commits=3,
            total_reusable_capabilities_created=4,
            pass_rate=0.8,
        )
        d = score.to_dict()
        restored = EvalScore.from_dict(d)
        self.assertEqual(restored.total_tasks, score.total_tasks)
        self.assertAlmostEqual(restored.pass_rate, score.pass_rate)


if __name__ == "__main__":
    unittest.main()
