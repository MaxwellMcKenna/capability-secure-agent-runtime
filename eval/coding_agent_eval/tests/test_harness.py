from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.coding_agent_eval.harness import (  # noqa: E402
    Comparator,
    Run,
    Task,
    UsageAdapter,
    classify_regressions,
    cost_adjusted_solve_rate,
    criterion_to_command,
    expand_command,
    expand_env,
    load_tasks,
    percent_lift,
)
from eval.coding_agent_eval.mcpfs_wrapper import (  # noqa: E402
    MCPFSWrapper,
    RecordingToolRunner,
    StubBaselineAgent,
    ToolCallRequest,
)


def make_task(task_id: str = "task-1") -> Task:
    return Task(
        task_id=task_id,
        repo_url="https://example.com/repo.git",
        base_commit="abc123",
        prompt="Fix the bug.",
        success_criteria=["python3 -m pytest tests/test_bug.py"],
        max_diff_lines=50,
        time_budget_seconds=600,
        language_stack="python",
    )


def make_run(
    *,
    task_id: str = "task-1",
    agent_id: str = "agent",
    agent_kind: str = "baseline",
    success: bool = True,
    total_tokens: int = 1000,
    wall_clock_seconds: float = 0.0,
    regression_count: int = 0,
    review_score: float = 3.0,
    first_commit: float | None = 10.0,
    passing: float | None = 100.0,
    branch_count: int = 0,
    pre_diff_test_run: dict[str, str] | None = None,
    post_diff_test_run: dict[str, str] | None = None,
) -> Run:
    return Run(
        run_id=f"{task_id}-{agent_id}-{agent_kind}",
        task_id=task_id,
        agent_id=agent_id,
        agent_kind=agent_kind,
        start_ts="2026-04-27T00:00:00Z",
        end_ts="2026-04-27T00:05:00Z",
        total_tokens=total_tokens,
        wall_clock_seconds=wall_clock_seconds,
        exit_status="passed" if success else "exit_1",
        diff_path="/tmp/diff.patch",
        commit_log=[],
        review_score=review_score,
        success=success,
        regression_count=regression_count,
        pre_diff_test_run=pre_diff_test_run or {},
        post_diff_test_run=post_diff_test_run or {},
        latency_to_first_commit_seconds=first_commit,
        latency_to_passing_state_seconds=passing,
        plan_branch_count=branch_count,
    )


class HarnessTests(unittest.TestCase):
    def test_task_parsing_accepts_time_budget_alias(self) -> None:
        task = Task.from_dict(
            {
                "task_id": "t",
                "repo_url": "https://example.com/repo.git",
                "base_commit": "abc",
                "prompt": "Do it.",
                "success_criteria": ["tests/test_a.py::test_b"],
                "max_diff_lines": 25,
                "time_budget": 123,
                "language_stack": "python",
            }
        )
        self.assertEqual(task.time_budget_seconds, 123)
        self.assertEqual(task.success_criteria, ["tests/test_a.py::test_b"])

    def test_task_parsing_rejects_missing_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing required fields"):
            Task.from_dict({"task_id": "t"})

    def test_load_tasks_reads_json_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "task.json"
            path.write_text(json.dumps(make_task().to_dict()), encoding="utf-8")
            tasks = load_tasks(Path(tmp))
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].task_id, "task-1")

    def test_run_serialization_round_trips(self) -> None:
        run = make_run(total_tokens=1234, branch_count=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "run.json"
            run.write_json(path)
            loaded = Run.from_file(path)
        self.assertEqual(loaded.total_tokens, 1234)
        self.assertEqual(loaded.plan_branch_count, 3)

    def test_run_deserialization_rejects_missing_required_fields(self) -> None:
        with self.assertRaisesRegex(ValueError, "run missing required fields"):
            Run.from_dict({"run_id": "r"})

    def test_usage_adapter_parses_json_usage_shape(self) -> None:
        usage = UsageAdapter("codex").parse(
            '{"usage": {"input_tokens": 100, "output_tokens": 25, "total_tokens": 125, "cost_usd": 0.02}}',
            "",
        )
        self.assertEqual(usage["input_tokens"], 100)
        self.assertEqual(usage["output_tokens"], 25)
        self.assertEqual(usage["total_tokens"], 125)
        self.assertEqual(usage["cost_usd"], 0.02)

    def test_usage_adapter_parses_text_usage_shape(self) -> None:
        usage = UsageAdapter("claude_code").parse(
            "Input tokens: 1,000\nOutput tokens: 250\nTotal cost: $0.15",
            "",
        )
        self.assertEqual(usage["input_tokens"], 1000)
        self.assertEqual(usage["output_tokens"], 250)
        self.assertEqual(usage["total_tokens"], 1250)
        self.assertEqual(usage["cost_usd"], 0.15)

    def test_expand_command_and_env_for_capability_agent(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "work"
            run_dir = Path(tmp) / "run"
            prompt_path = run_dir / "PROMPT.md"
            command = expand_command(
                ["python3.13", "tools/run_capability_agent.py"],
                make_task(),
                work,
                prompt_path,
                run_dir,
            )
            env = expand_env(
                {"CAPABILITY_AGENT_REPO": "{working_dir}", "STATIC": "x"},
                make_task(),
                work,
                prompt_path,
                run_dir,
            )
        self.assertEqual(command[1], str(ROOT / "tools" / "run_capability_agent.py"))
        self.assertEqual(env["CAPABILITY_AGENT_REPO"], str(work))
        self.assertEqual(env["STATIC"], "x")

    def test_cost_adjusted_solve_rate_uses_cost_proxy(self) -> None:
        runs = [
            make_run(success=True, total_tokens=1000, wall_clock_seconds=0),
            make_run(success=False, total_tokens=1000, wall_clock_seconds=0),
        ]
        self.assertEqual(cost_adjusted_solve_rate(runs, cost_per_1k_tokens=0.01), 50.0)

    def test_percent_lift_handles_zero_baseline(self) -> None:
        self.assertEqual(percent_lift(0.0, 0.0), 0.0)
        self.assertEqual(percent_lift(0.0, 1.0), 100.0)

    def test_comparator_opens_gate_for_large_lift_without_regression_delta(self) -> None:
        task = make_task()
        runs = [
            make_run(agent_kind="baseline", total_tokens=1000, regression_count=1),
            make_run(agent_kind="treatment", total_tokens=500, regression_count=1, branch_count=3),
        ]
        report = Comparator(cost_per_1k_tokens=0.01).compare_task(task, runs)
        self.assertGreaterEqual(report.solve_rate_lift_pct, 10.0)
        self.assertEqual(report.regression_delta, 0)
        self.assertTrue(report.gate_open)

    def test_comparator_closes_gate_when_regressions_increase(self) -> None:
        task = make_task()
        runs = [
            make_run(agent_kind="baseline", total_tokens=1000, regression_count=0),
            make_run(agent_kind="treatment", total_tokens=500, regression_count=1, branch_count=3),
        ]
        report = Comparator(cost_per_1k_tokens=0.01).compare_task(task, runs)
        self.assertFalse(report.gate_open)
        self.assertEqual(report.regression_delta, 1)

    def test_classify_regressions_counts_pass_to_fail(self) -> None:
        summary = classify_regressions(
            {"test_a": "pass", "test_b": "pass"},
            {"test_a": "pass", "test_b": "fail"},
        )
        self.assertEqual(summary["regressions"], 1)
        self.assertEqual(summary["unchanged_passing"], 1)

    def test_classify_regressions_counts_tests_made_passing(self) -> None:
        summary = classify_regressions(
            {"test_a": "fail", "test_b": "error"},
            {"test_a": "pass", "test_b": "pass"},
        )
        self.assertEqual(summary["fixes"], 2)
        self.assertEqual(summary["regressions"], 0)

    def test_classify_regressions_counts_unchanged_failing(self) -> None:
        summary = classify_regressions(
            {"test_a": "fail", "test_b": "error"},
            {"test_a": "fail", "test_b": "skip"},
        )
        self.assertEqual(summary["unchanged_failing"], 2)

    def test_classify_regressions_counts_added_and_removed_tests(self) -> None:
        summary = classify_regressions(
            {"test_a": "pass", "test_removed": "pass"},
            {"test_a": "pass", "test_added": "fail"},
        )
        self.assertEqual(summary["new_tests_added"], 1)
        self.assertEqual(summary["new_tests_removed"], 1)

    def test_comparator_uses_pre_post_regression_classifier(self) -> None:
        task = make_task()
        runs = [
            make_run(
                agent_kind="baseline",
                total_tokens=1000,
                regression_count=99,
                pre_diff_test_run={"test_a": "pass"},
                post_diff_test_run={"test_a": "pass"},
            ),
            make_run(
                agent_kind="treatment",
                total_tokens=500,
                regression_count=0,
                pre_diff_test_run={"test_a": "pass"},
                post_diff_test_run={"test_a": "fail"},
                branch_count=3,
            ),
        ]
        report = Comparator(cost_per_1k_tokens=0.01).compare_task(task, runs)
        self.assertEqual(report.regression_delta, 1)
        self.assertFalse(report.gate_open)

    def test_aggregate_reports_treatment_lift_and_review_delta(self) -> None:
        tasks = [make_task()]
        runs = [
            make_run(agent_kind="baseline", total_tokens=1000, review_score=3.0),
            make_run(agent_kind="treatment", total_tokens=500, review_score=4.0, branch_count=4),
        ]
        aggregate = Comparator(cost_per_1k_tokens=0.01).aggregate(tasks, runs)
        self.assertEqual(aggregate["task_count"], 1)
        self.assertGreater(aggregate["solve_rate_lift_pct"], 10.0)
        self.assertEqual(aggregate["review_score_delta"], 1.0)
        self.assertTrue(aggregate["gate_open"])

    def test_criterion_to_command_wraps_plain_pytest_selector(self) -> None:
        self.assertEqual(
            criterion_to_command("tests/test_file.py::test_case"),
            "python3 -m pytest tests/test_file.py::test_case",
        )
        self.assertEqual(criterion_to_command("npm test"), "npm test")

    def test_mcpfs_wrapper_allows_permitted_call(self) -> None:
        runner = RecordingToolRunner(results={"read_file": {"contents": "x"}})
        wrapper = MCPFSWrapper(
            StubBaselineAgent(
                [ToolCallRequest(name="read_file", arguments={"target_id": "repo", "path": "a.py"})]
            ),
            runner,
        )
        responses = wrapper.run("prompt", Path.cwd())
        self.assertTrue(responses[0].allowed)
        self.assertEqual(responses[0].result, {"contents": "x"})
        self.assertEqual([call.name for call in runner.calls], ["read_file"])

    def test_mcpfs_wrapper_blocks_and_logs_denied_call(self) -> None:
        runner = RecordingToolRunner()
        wrapper = MCPFSWrapper(
            StubBaselineAgent(
                [ToolCallRequest(name="delete_file", arguments={"target_id": "repo", "path": "a.py"})]
            ),
            runner,
        )
        responses = wrapper.run("prompt", Path.cwd())
        self.assertFalse(responses[0].allowed)
        self.assertEqual(runner.calls, [])
        self.assertEqual(wrapper.denial_log[0]["tool"], "delete_file")
        self.assertGreater(wrapper.plan_branch_count, 1)

    def test_mcpfs_wrapper_speculative_retry_with_attenuated_authority_succeeds(self) -> None:
        runner = RecordingToolRunner(results={"edit_file": {"patched": True}})
        wrapper = MCPFSWrapper(
            StubBaselineAgent(
                [ToolCallRequest(name="write_file", arguments={"target_id": "repo", "path": "a.py"})]
            ),
            runner,
        )
        first = wrapper.run("prompt", Path.cwd())[0]
        retry = wrapper.attenuated_retry(
            ToolCallRequest(name="edit_file", arguments={"target_id": "repo", "path": "a.py"}),
            allowed_actions=("edit_file",),
            target_ids=("repo",),
        )
        self.assertFalse(first.allowed)
        self.assertTrue(retry.allowed)
        self.assertEqual(retry.result, {"patched": True})
        self.assertGreater(wrapper.plan_branch_count, 1)


if __name__ == "__main__":
    unittest.main()
