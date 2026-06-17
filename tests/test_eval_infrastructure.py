from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.coding_agent_eval import run_eval  # noqa: E402
from eval.coding_agent_eval.harness import (  # noqa: E402
    AgentConfig,
    Comparator,
    Metrics,
    PerTaskReport,
    Run,
    StubDryRunAgent,
    Task,
    load_agent_config,
)


TASKS_DIR = ROOT / "eval" / "coding_agent_eval" / "tasks"


def make_task(task_id: str = "dry_task") -> Task:
    return Task(
        task_id=task_id,
        repo_url="https://github.com/example/project.git",
        base_commit="abc123",
        prompt="Make a tiny change.",
        success_criteria=["python3 -c 'import sys; sys.exit(1)'"],
        max_diff_lines=80,
        time_budget_seconds=1800,
        language_stack="python",
    )


def make_run(
    *,
    task_id: str = "task",
    agent_kind: str,
    success: bool = True,
    total_tokens: int = 1000,
    regression_count: int = 0,
) -> Run:
    return Run(
        run_id=f"{task_id}-{agent_kind}",
        task_id=task_id,
        agent_id=f"{agent_kind}_agent",
        agent_kind=agent_kind,
        start_ts="2026-04-27T00:00:00Z",
        end_ts="2026-04-27T00:00:01Z",
        total_tokens=total_tokens,
        wall_clock_seconds=0.0,
        exit_status="passed" if success else "exit_1",
        diff_path="/tmp/diff.patch",
        commit_log=[],
        review_score=0.0,
        input_tokens=80,
        output_tokens=20,
        success=success,
        regression_count=regression_count,
    )


class EvalInfrastructureTests(unittest.TestCase):
    def test_all_twenty_task_json_files_load(self) -> None:
        paths = sorted(path for path in TASKS_DIR.glob("*.json") if not path.name.startswith("."))
        tasks = [Task.from_file(path) for path in paths]
        self.assertEqual(len(tasks), 20)
        self.assertEqual(len({task.task_id for task in tasks}), 20)
        self.assertEqual(len({task.repo_url for task in tasks}), 5)
        self.assertEqual({task.language_stack for task in tasks}, {"python"})

    def test_each_task_has_required_eval_fields(self) -> None:
        for path in sorted(TASKS_DIR.glob("*.json")):
            if path.name.startswith("."):
                continue
            with self.subTest(path=path.name):
                task = Task.from_file(path)
                parsed = urlparse(task.repo_url)
                self.assertTrue(task.prompt.strip())
                self.assertGreaterEqual(len(task.success_criteria), 1)
                self.assertEqual(parsed.scheme, "https")
                self.assertTrue(parsed.netloc)
                self.assertTrue(parsed.path.endswith(".git"))
                self.assertGreaterEqual(task.max_diff_lines, 60)
                self.assertLessEqual(task.max_diff_lines, 120)
                self.assertEqual(task.time_budget_seconds, 1800)

    def test_agents_json_example_parses_correctly(self) -> None:
        path = ROOT / "eval" / "coding_agent_eval" / "agents.json.example"
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertIn("_comment", data)
        self.assertEqual(
            set(data["agents"]),
            {"claude_code", "codex_cli", "mcpfs_treatment"},
        )
        self.assertEqual(data["agents"]["mcpfs_treatment"]["command"], ["python3.13", "tools/run_capability_agent.py"])
        self.assertEqual(data["agents"]["mcpfs_treatment"]["env"]["DEEPSEEK_API_KEY"], "${DEEPSEEK_API_KEY}")
        self.assertEqual(data["agents"]["mcpfs_treatment"]["env"]["CAPABILITY_AGENT_REPO"], "{working_dir}")

    def test_load_agent_config_substitutes_env_placeholders(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config_path = Path(tmp) / "agents.json"
            config_path.write_text(
                json.dumps(
                    {
                        "agents": {
                            "agent": {
                                "command": ["tool", "${EVAL_TOKEN}"],
                                "prompt_stdin": True,
                                "usage_adapter": "custom",
                                "env": {
                                    "TOKEN": "${EVAL_TOKEN}",
                                    "MIXED": "prefix-${EVAL_TOKEN}-suffix",
                                    "MISSING": "${EVAL_MISSING_TOKEN}",
                                },
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"EVAL_TOKEN": "secret"}, clear=False):
                config = load_agent_config(config_path)["agent"]
        self.assertEqual(config.command, ["tool", "secret"])
        self.assertEqual(config.env["TOKEN"], "secret")
        self.assertEqual(config.env["MIXED"], "prefix-secret-suffix")
        self.assertEqual(config.env["MISSING"], "")

    def test_dry_run_mode_produces_report_without_real_clone(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            task_path = tmp_path / "task.json"
            task_path.write_text(json.dumps(make_task().to_dict()), encoding="utf-8")
            output_dir = tmp_path / "out"

            def fake_run_checked(command: list[str], cwd: Path) -> None:
                self.assertEqual(command[0], "git")
                if command[1] == "clone":
                    checkout = Path(command[-1])
                    checkout.mkdir(parents=True)
                    (checkout / "module.py").write_text("VALUE = 1\n", encoding="utf-8")

            argv = [
                "run_eval",
                "--tasks",
                str(task_path),
                "--baselines",
                "claude_code",
                "--treatment",
                "mcpfs_treatment",
                "--output",
                str(output_dir),
                "--dry-run",
            ]
            stdout = StringIO()
            with patch.object(run_eval, "run_checked", side_effect=fake_run_checked), patch.object(sys, "argv", argv):
                with redirect_stdout(stdout):
                    self.assertEqual(run_eval.main(), 0)
            self.assertTrue((output_dir / "REPORT.md").exists())
            self.assertIn("DRY RUN COMPLETE", stdout.getvalue())

    def test_stub_dry_run_agent_returns_valid_run(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "module.py").write_text("VALUE = 1\n", encoding="utf-8")
            run = StubDryRunAgent(AgentConfig("stub", ["stub"], "stub"), "baseline").invoke(make_task(), work)
        self.assertIsInstance(run, Run)
        self.assertEqual(run.exit_status, "passed")
        self.assertEqual(run.total_tokens, 100)
        self.assertEqual(run.input_tokens, 80)
        self.assertEqual(run.output_tokens, 20)
        self.assertTrue(run.usage_report["dry_run"])

    def test_run_vm_eval_script_exists_and_is_executable(self) -> None:
        path = ROOT / "eval" / "coding_agent_eval" / "run_vm_eval.sh"
        self.assertTrue(path.exists())
        self.assertTrue(os.access(path, os.X_OK))

    def test_vm_setup_script_exists_and_is_executable(self) -> None:
        path = ROOT / "eval" / "coding_agent_eval" / "vm_setup.sh"
        self.assertTrue(path.exists())
        self.assertTrue(os.access(path, os.X_OK))

    def test_dry_run_eval_script_exists_and_is_executable(self) -> None:
        path = ROOT / "dry_run_eval.sh"
        self.assertTrue(path.exists())
        self.assertTrue(os.access(path, os.X_OK))

    def test_comparator_aggregate_works_on_dry_run_stub_runs(self) -> None:
        task = make_task("aggregate_task")
        runs = [
            make_run(task_id=task.task_id, agent_kind="baseline", total_tokens=100),
            make_run(task_id=task.task_id, agent_kind="treatment", total_tokens=100),
        ]
        aggregate = Comparator().aggregate([task], runs)
        self.assertEqual(aggregate["task_count"], 1)
        self.assertEqual(aggregate["run_count"], 2)
        self.assertIn("baseline_metrics", aggregate)
        self.assertIn("treatment_metrics", aggregate)

    def test_per_task_report_gate_closed_when_lift_under_threshold(self) -> None:
        task = make_task("gate_closed")
        report = Comparator().compare_task(
            task,
            [
                make_run(task_id=task.task_id, agent_kind="baseline", total_tokens=1000),
                make_run(task_id=task.task_id, agent_kind="treatment", total_tokens=950),
            ],
        )
        self.assertIsInstance(report, PerTaskReport)
        self.assertLess(report.solve_rate_lift_pct, 10)
        self.assertFalse(report.gate_open)

    def test_per_task_report_gate_open_when_lift_and_regressions_pass(self) -> None:
        task = make_task("gate_open")
        report = Comparator().compare_task(
            task,
            [
                make_run(task_id=task.task_id, agent_kind="baseline", total_tokens=1000),
                make_run(task_id=task.task_id, agent_kind="treatment", total_tokens=500),
            ],
        )
        self.assertIsInstance(report, PerTaskReport)
        self.assertGreaterEqual(report.solve_rate_lift_pct, 10)
        self.assertLessEqual(report.regression_delta, 0)
        self.assertTrue(report.gate_open)

    def test_per_task_report_dataclass_can_represent_closed_gate(self) -> None:
        metrics = Metrics(0.0, 0, None, None, 0.0)
        report = PerTaskReport("manual", metrics, metrics, 9.0, 0, 0.0, None, None, False)
        self.assertFalse(report.gate_open)


if __name__ == "__main__":
    unittest.main()
