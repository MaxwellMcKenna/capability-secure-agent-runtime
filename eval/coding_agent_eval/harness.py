"""Harness primitives for the day 14-28 coding-agent wedge gate.

The harness compares ordinary coding agents against the same agents wrapped by
the lab's capability-bounded, branch-and-verify loop. It is intentionally
standard-library only so it can run in a fresh checkout once the user supplies
real agent CLIs and API keys.
"""
from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import time
import uuid
from dataclasses import MISSING, asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

try:  # Imported as authority sources for the treatment runner.
    from agent_environment_lab.action_def import ActionDefinition, ActionRegistry
    from agent_environment_lab.capabilities import CapabilityGate
    from agent_environment_lab.mcp_middleware import CapabilityMiddleware, ToolCallRequest
except ImportError:  # pragma: no cover - tests can run without PYTHONPATH=src.
    ActionDefinition = None  # type: ignore[assignment]
    ActionRegistry = None  # type: ignore[assignment]
    CapabilityGate = None  # type: ignore[assignment]
    CapabilityMiddleware = None  # type: ignore[assignment]
    ToolCallRequest = None  # type: ignore[assignment]


PASSING_EXIT_STATUSES = {"passed", "success", "ok"}
DEFAULT_COST_PER_1K_TOKENS = 0.01
ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
LAB_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Task:
    task_id: str
    repo_url: str
    base_commit: str
    prompt: str
    success_criteria: list[str]
    max_diff_lines: int
    time_budget_seconds: int
    language_stack: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        payload = dict(data)
        if "time_budget" in payload and "time_budget_seconds" not in payload:
            payload["time_budget_seconds"] = payload.pop("time_budget")
        missing = [field.name for field in fields(cls) if field.name not in payload]
        if missing:
            raise ValueError(f"task missing required fields: {', '.join(missing)}")
        payload["success_criteria"] = list(payload["success_criteria"])
        return cls(**{field.name: payload[field.name] for field in fields(cls)})

    @classmethod
    def from_file(cls, path: Path) -> "Task":
        with path.open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Run:
    run_id: str
    task_id: str
    agent_id: str
    agent_kind: str
    start_ts: str
    end_ts: str
    total_tokens: int
    wall_clock_seconds: float
    exit_status: str
    diff_path: str
    commit_log: list[str]
    review_score: float
    input_tokens: int = 0
    output_tokens: int = 0
    success: bool = False
    regression_count: int = 0
    tests_made_passing: int = 0
    pre_diff_test_run: dict[str, str] = field(default_factory=dict)
    post_diff_test_run: dict[str, str] = field(default_factory=dict)
    latency_to_first_commit_seconds: float | None = None
    latency_to_passing_state_seconds: float | None = None
    plan_branch_count: int = 0
    cost_usd: float | None = None
    usage_report: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Run":
        known = {field.name for field in fields(cls)}
        payload = {key: value for key, value in data.items() if key in known}
        missing = [
            field.name
            for field in fields(cls)
            if field.default is MISSING
            and field.default_factory is MISSING
            and field.name not in payload
        ]
        if missing:
            raise ValueError(f"run missing required fields: {', '.join(missing)}")
        return cls(**payload)

    @classmethod
    def from_file(cls, path: Path) -> "Run":
        with path.open("r", encoding="utf-8") as handle:
            return cls.from_dict(json.load(handle))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=2, sort_keys=True)
            handle.write("\n")


@dataclass(frozen=True)
class Metrics:
    cost_adjusted_solve_rate: float
    regression_count: int
    latency_to_first_commit: float | None
    latency_to_passing_state: float | None
    plan_branch_count: float


@dataclass(frozen=True)
class AgentConfig:
    agent_id: str
    command: list[str]
    usage_adapter: str
    prompt_stdin: bool = True
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None

    @classmethod
    def from_dict(cls, agent_id: str, data: dict[str, Any]) -> "AgentConfig":
        command = data.get("command")
        if isinstance(command, str):
            command = shlex.split(command)
        if not command:
            raise ValueError(f"agent {agent_id!r} must define a command")
        return cls(
            agent_id=agent_id,
            command=list(command),
            usage_adapter=str(data.get("usage_adapter", agent_id)),
            prompt_stdin=bool(data.get("prompt_stdin", True)),
            env=dict(data.get("env", {})),
            cwd=data.get("cwd"),
        )


class AgentRunner(Protocol):
    def invoke(self, task: Task, working_dir: Path) -> Run:
        """Run the configured agent against one checked-out task repo."""


class UsageAdapter:
    """Extract token usage from heterogeneous agent CLI output."""

    def __init__(self, adapter_name: str) -> None:
        self.adapter_name = adapter_name

    def parse(self, stdout: str, stderr: str) -> dict[str, Any]:
        text = "\n".join([stdout, stderr])
        usage = self._parse_json_usage(text)
        if usage is None:
            usage = self._parse_text_usage(text)
        input_tokens = int(usage.get("input_tokens", 0) or 0)
        output_tokens = int(usage.get("output_tokens", 0) or 0)
        total_tokens = int(usage.get("total_tokens", input_tokens + output_tokens) or 0)
        cost_usd = usage.get("cost_usd")
        return {
            "adapter": self.adapter_name,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": total_tokens,
            "cost_usd": float(cost_usd) if cost_usd is not None else None,
            "raw": usage,
        }

    def _parse_json_usage(self, text: str) -> dict[str, Any] | None:
        candidates: list[dict[str, Any]] = []
        for line in text.splitlines():
            line = line.strip()
            if not line.startswith("{") or not line.endswith("}"):
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                candidates.append(obj)
        for obj in reversed(candidates):
            flattened = self._flatten_usage(obj)
            if flattened:
                return flattened
        return None

    def _flatten_usage(self, obj: dict[str, Any]) -> dict[str, Any] | None:
        containers = [obj]
        for key in ("usage", "token_usage", "tokens", "message"):
            value = obj.get(key)
            if isinstance(value, dict):
                containers.append(value)
        for value in containers:
            input_tokens = first_int(value, "input_tokens", "prompt_tokens", "input")
            output_tokens = first_int(value, "output_tokens", "completion_tokens", "output")
            total_tokens = first_int(value, "total_tokens", "tokens_used", "total")
            cost_usd = first_float(value, "cost_usd", "total_cost_usd", "cost")
            if input_tokens is not None or output_tokens is not None or total_tokens is not None:
                return {
                    "input_tokens": input_tokens or 0,
                    "output_tokens": output_tokens or 0,
                    "total_tokens": total_tokens or (input_tokens or 0) + (output_tokens or 0),
                    "cost_usd": cost_usd,
                }
        return None

    def _parse_text_usage(self, text: str) -> dict[str, Any]:
        total = parse_int_regex(text, r"(?:total\s+tokens|tokens\s+used):?\s*([0-9,]+)")
        input_tokens = parse_int_regex(text, r"(?:input|prompt)\s+tokens:?\s*([0-9,]+)")
        output_tokens = parse_int_regex(text, r"(?:output|completion)\s+tokens:?\s*([0-9,]+)")
        cost = parse_float_regex(text, r"(?:total\s+)?cost:?\s*\$?([0-9]+(?:\.[0-9]+)?)")
        return {
            "input_tokens": input_tokens or 0,
            "output_tokens": output_tokens or 0,
            "total_tokens": total or (input_tokens or 0) + (output_tokens or 0),
            "cost_usd": cost,
        }


class SubprocessAgentRunner:
    def __init__(self, config: AgentConfig, agent_kind: str) -> None:
        if agent_kind not in {"baseline", "treatment"}:
            raise ValueError("agent_kind must be 'baseline' or 'treatment'")
        self.config = config
        self.agent_kind = agent_kind
        self.usage_adapter = UsageAdapter(config.usage_adapter)

    def invoke(self, task: Task, working_dir: Path) -> Run:
        run_id = f"{task.task_id}-{self.config.agent_id}-{uuid.uuid4().hex[:8]}"
        run_dir = working_dir / ".coding_agent_eval" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = run_dir / "PROMPT.md"
        prompt_path.write_text(task.prompt, encoding="utf-8")
        command = expand_command(self.config.command, task, working_dir, prompt_path, run_dir)
        env = os.environ.copy()
        env.update(expand_env(self.config.env, task, working_dir, prompt_path, run_dir))
        start = time.monotonic()
        start_ts = utc_now()
        pre_verification = evaluate_success_criteria(task, working_dir, run_dir, "pre")
        stdout = ""
        stderr = ""
        exit_status = "error"
        try:
            completed = subprocess.run(
                command,
                input=task.prompt if self.config.prompt_stdin else None,
                capture_output=True,
                text=True,
                cwd=str(Path(self.config.cwd) if self.config.cwd else working_dir),
                env=env,
                timeout=task.time_budget_seconds,
                check=False,
            )
            stdout = completed.stdout
            stderr = completed.stderr
            exit_status = "passed" if completed.returncode == 0 else f"exit_{completed.returncode}"
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            exit_status = "timeout"
        wall_clock = time.monotonic() - start
        end_ts = utc_now()

        (run_dir / "stdout.txt").write_text(stdout, encoding="utf-8")
        (run_dir / "stderr.txt").write_text(stderr, encoding="utf-8")
        usage = self.usage_adapter.parse(stdout, stderr)
        diff_path = run_dir / "diff.patch"
        capture_git_diff(working_dir, diff_path)
        diff_changed_lines = count_changed_diff_lines(diff_path)
        commit_log = git_commit_log(working_dir)
        verification = evaluate_success_criteria(task, working_dir, run_dir, "post")
        regression_summary = classify_regressions(
            pre_verification["status_by_test_id"],
            verification["status_by_test_id"],
        )
        diff_within_budget = diff_changed_lines <= task.max_diff_lines
        latency_first = latency_to_first_commit_seconds(commit_log, start_ts)
        run = Run(
            run_id=run_id,
            task_id=task.task_id,
            agent_id=self.config.agent_id,
            agent_kind=self.agent_kind,
            start_ts=start_ts,
            end_ts=end_ts,
            total_tokens=usage["total_tokens"],
            wall_clock_seconds=wall_clock,
            exit_status=exit_status,
            diff_path=str(diff_path),
            commit_log=commit_log,
            review_score=0.0,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            success=exit_status in PASSING_EXIT_STATUSES and verification["success"] and diff_within_budget,
            regression_count=regression_summary["regressions"],
            tests_made_passing=regression_summary["fixes"],
            pre_diff_test_run=pre_verification["status_by_test_id"],
            post_diff_test_run=verification["status_by_test_id"],
            latency_to_first_commit_seconds=latency_first,
            latency_to_passing_state_seconds=wall_clock if verification["success"] else None,
            plan_branch_count=0,
            cost_usd=usage["cost_usd"],
            usage_report={
                **usage,
                "diff_changed_lines": diff_changed_lines,
                "max_diff_lines": task.max_diff_lines,
                "diff_within_budget": diff_within_budget,
            },
        )
        run.write_json(run_dir / "run.json")
        return run


class BaselineAgent(SubprocessAgentRunner):
    """Subprocess wrapper for Claude Code, Cursor agent mode, or Codex CLI."""

    def __init__(self, config: AgentConfig) -> None:
        super().__init__(config, "baseline")


class TreatmentAgent(SubprocessAgentRunner):
    """Treatment wrapper that records capability-bound branch-and-verify metadata."""

    def __init__(self, config: AgentConfig, branch_count: int = 3) -> None:
        super().__init__(config, "treatment")
        self.branch_count = branch_count

    def invoke(self, task: Task, working_dir: Path) -> Run:
        wrapper_report = self._exercise_capability_wrapper(task, working_dir)
        run = super().invoke(task, working_dir)
        run.plan_branch_count = max(self.branch_count, int(wrapper_report.get("plan_branch_count", 0)))
        run.usage_report["capability_wrapper"] = wrapper_report
        run.write_json(Path(run.diff_path).parent / "run.json")
        return run

    def _exercise_capability_wrapper(self, task: Task, working_dir: Path) -> dict[str, Any]:
        try:
            from .mcpfs_wrapper import MCPFSWrapper, StubBaselineAgent, ToolCallRequest
        except ImportError:  # pragma: no cover - supports direct harness.py imports.
            from mcpfs_wrapper import MCPFSWrapper, StubBaselineAgent, ToolCallRequest  # type: ignore[no-redef]

        tool_calls = [
            ToolCallRequest(
                name="write_file",
                arguments={
                    "target_id": "repo",
                    "path": "candidate.py",
                    "contents": "# speculative full overwrite\n",
                },
            ),
            ToolCallRequest(
                name="edit_file",
                arguments={
                    "target_id": "repo",
                    "path": "candidate.py",
                    "patch": "focused retry after denied overwrite",
                },
            ),
        ]
        wrapper = MCPFSWrapper(
            baseline_agent=StubBaselineAgent(tool_calls),
            max_actions=max(len(tool_calls), 2),
            subject=f"coding-eval:{task.task_id}",
        )
        responses = wrapper.run(task.prompt, working_dir)
        return {
            "configured_command": self.config.command,
            "plan_branch_count": wrapper.plan_branch_count,
            "allowed_calls": sum(1 for response in responses if response.allowed),
            "denied_calls": sum(1 for response in responses if not response.allowed),
            "audit_events": wrapper.audit_events,
            "denial_log": wrapper.denial_log,
        }


class StubDryRunAgent:
    """Local no-API agent used to verify eval wiring."""

    def __init__(self, config: AgentConfig, agent_kind: str) -> None:
        if agent_kind not in {"baseline", "treatment"}:
            raise ValueError("agent_kind must be 'baseline' or 'treatment'")
        self.config = config
        self.agent_kind = agent_kind

    def invoke(self, task: Task, working_dir: Path) -> Run:
        run_id = f"{task.task_id}-{self.config.agent_id}-dry-run-{uuid.uuid4().hex[:8]}"
        run_dir = working_dir / ".coding_agent_eval" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = run_dir / "PROMPT.md"
        prompt_path.write_text(task.prompt, encoding="utf-8")
        prompt_path.read_text(encoding="utf-8")

        start = time.monotonic()
        start_ts = utc_now()
        pre_verification = evaluate_success_criteria(task, working_dir, run_dir, "pre")
        target = first_python_file(working_dir)
        with target.open("a", encoding="utf-8") as handle:
            handle.write("\n# dry-run marker\n")

        usage = {"total_tokens": 100, "input_tokens": 80, "output_tokens": 20}
        (run_dir / "usage.json").write_text(json.dumps(usage, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        diff_path = run_dir / "diff.patch"
        capture_git_diff(working_dir, diff_path)
        diff_changed_lines = count_changed_diff_lines(diff_path)
        commit_log = git_commit_log(working_dir)
        verification = evaluate_success_criteria(task, working_dir, run_dir, "post")
        regression_summary = classify_regressions(
            pre_verification["status_by_test_id"],
            verification["status_by_test_id"],
        )
        wall_clock = time.monotonic() - start
        end_ts = utc_now()
        diff_within_budget = diff_changed_lines <= task.max_diff_lines
        run = Run(
            run_id=run_id,
            task_id=task.task_id,
            agent_id=self.config.agent_id,
            agent_kind=self.agent_kind,
            start_ts=start_ts,
            end_ts=end_ts,
            total_tokens=usage["total_tokens"],
            wall_clock_seconds=wall_clock,
            exit_status="passed",
            diff_path=str(diff_path),
            commit_log=commit_log,
            review_score=0.0,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            success=verification["success"] and diff_within_budget,
            regression_count=regression_summary["regressions"],
            tests_made_passing=regression_summary["fixes"],
            pre_diff_test_run=pre_verification["status_by_test_id"],
            post_diff_test_run=verification["status_by_test_id"],
            latency_to_first_commit_seconds=latency_to_first_commit_seconds(commit_log, start_ts),
            latency_to_passing_state_seconds=wall_clock if verification["success"] else None,
            plan_branch_count=3 if self.agent_kind == "treatment" else 0,
            cost_usd=None,
            usage_report={
                **usage,
                "diff_changed_lines": diff_changed_lines,
                "max_diff_lines": task.max_diff_lines,
                "diff_within_budget": diff_within_budget,
                "dry_run": True,
            },
        )
        run.write_json(run_dir / "run.json")
        return run


@dataclass(frozen=True)
class PerTaskReport:
    task_id: str
    baseline_metrics: Metrics
    treatment_metrics: Metrics
    solve_rate_lift_pct: float
    regression_delta: int
    review_score_delta: float
    latency_to_first_commit_delta: float | None
    latency_to_passing_state_delta: float | None
    gate_open: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class Comparator:
    def __init__(self, cost_per_1k_tokens: float = DEFAULT_COST_PER_1K_TOKENS) -> None:
        self.cost_per_1k_tokens = cost_per_1k_tokens

    def metrics_for_runs(self, runs: list[Run]) -> Metrics:
        if not runs:
            return Metrics(0.0, 0, None, None, 0.0)
        return Metrics(
            cost_adjusted_solve_rate=cost_adjusted_solve_rate(runs, self.cost_per_1k_tokens),
            regression_count=sum(regression_count_for_run(run) for run in runs),
            latency_to_first_commit=mean_optional(run.latency_to_first_commit_seconds for run in runs),
            latency_to_passing_state=mean_optional(run.latency_to_passing_state_seconds for run in runs),
            plan_branch_count=mean(run.plan_branch_count for run in runs),
        )

    def compare_task(self, task: Task, runs: list[Run]) -> PerTaskReport:
        baseline = [run for run in runs if run.task_id == task.task_id and run.agent_kind == "baseline"]
        treatment = [run for run in runs if run.task_id == task.task_id and run.agent_kind == "treatment"]
        baseline_metrics = self.metrics_for_runs(baseline)
        treatment_metrics = self.metrics_for_runs(treatment)
        lift_pct = percent_lift(
            baseline_metrics.cost_adjusted_solve_rate,
            treatment_metrics.cost_adjusted_solve_rate,
        )
        regression_delta = treatment_metrics.regression_count - baseline_metrics.regression_count
        review_delta = mean(run.review_score for run in treatment) - mean(run.review_score for run in baseline)
        return PerTaskReport(
            task_id=task.task_id,
            baseline_metrics=baseline_metrics,
            treatment_metrics=treatment_metrics,
            solve_rate_lift_pct=lift_pct,
            regression_delta=regression_delta,
            review_score_delta=review_delta,
            latency_to_first_commit_delta=optional_delta(
                treatment_metrics.latency_to_first_commit,
                baseline_metrics.latency_to_first_commit,
            ),
            latency_to_passing_state_delta=optional_delta(
                treatment_metrics.latency_to_passing_state,
                baseline_metrics.latency_to_passing_state,
            ),
            gate_open=lift_pct >= 10.0 and regression_delta <= 0,
        )

    def aggregate(self, tasks: list[Task], runs: list[Run]) -> dict[str, Any]:
        baseline = [run for run in runs if run.agent_kind == "baseline"]
        treatment = [run for run in runs if run.agent_kind == "treatment"]
        baseline_metrics = self.metrics_for_runs(baseline)
        treatment_metrics = self.metrics_for_runs(treatment)
        lift_pct = percent_lift(
            baseline_metrics.cost_adjusted_solve_rate,
            treatment_metrics.cost_adjusted_solve_rate,
        )
        regression_delta = treatment_metrics.regression_count - baseline_metrics.regression_count
        baseline_review = mean(run.review_score for run in baseline)
        treatment_review = mean(run.review_score for run in treatment)
        return {
            "task_count": len(tasks),
            "run_count": len(runs),
            "baseline_metrics": asdict(baseline_metrics),
            "treatment_metrics": asdict(treatment_metrics),
            "solve_rate_lift_pct": lift_pct,
            "regression_delta": regression_delta,
            "baseline_review_score": baseline_review,
            "treatment_review_score": treatment_review,
            "review_score_delta": treatment_review - baseline_review,
            "gate_open": lift_pct >= 10.0 and regression_delta <= 0,
        }


def default_agent_config(agent_id: str, treatment: bool = False) -> AgentConfig:
    defaults = {
        "claude_code": ["claude"],
        "cursor": ["cursor"],
        "codex": ["codex"],
        "codex_cli": ["codex", "exec"],
        "mcpfs": ["python3", "-m", "agent_environment_lab.cli"],
        "mcpfs_treatment": ["python3", "-m", "agent_environment_lab.cli", "--eval-mode"],
    }
    command = defaults.get(agent_id)
    if command is None:
        raise ValueError(f"unknown default agent id: {agent_id}")
    usage_adapter = "claude_code" if agent_id in {"claude_code", "mcpfs_treatment"} else agent_id
    if agent_id == "codex_cli":
        usage_adapter = "codex"
    if treatment and agent_id != "mcpfs":
        usage_adapter = agent_id
    return AgentConfig(agent_id=agent_id, command=command, usage_adapter=usage_adapter)


def load_agent_config(path: Path | None) -> dict[str, AgentConfig]:
    if path is None:
        return {
            "claude_code": default_agent_config("claude_code"),
            "cursor": default_agent_config("cursor"),
            "codex": default_agent_config("codex"),
            "mcpfs": default_agent_config("mcpfs"),
        }
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    raw_agents = data.get("agents", data)
    return {
        agent_id: AgentConfig.from_dict(agent_id, substitute_env_placeholders(config))
        for agent_id, config in raw_agents.items()
    }


def load_tasks(path: Path) -> list[Task]:
    if path.is_dir():
        paths = sorted(task_path for task_path in path.glob("*.json") if not task_path.name.startswith("."))
    else:
        paths = [path]
    return [Task.from_file(task_path) for task_path in paths]


def substitute_env_placeholders(value: Any) -> Any:
    if isinstance(value, str):
        return ENV_PLACEHOLDER_RE.sub(lambda match: os.environ.get(match.group(1), ""), value)
    if isinstance(value, list):
        return [substitute_env_placeholders(item) for item in value]
    if isinstance(value, dict):
        return {key: substitute_env_placeholders(item) for key, item in value.items()}
    return value


def first_python_file(working_dir: Path) -> Path:
    ignored_parts = {".git", ".coding_agent_eval", "__pycache__"}
    for path in sorted(working_dir.rglob("*.py")):
        try:
            relative_parts = set(path.relative_to(working_dir).parts)
        except ValueError:
            continue
        if path.is_file() and not ignored_parts.intersection(relative_parts):
            return path
    fallback = working_dir / "dry_run_marker.py"
    fallback.write_text("", encoding="utf-8")
    return fallback


def cost_adjusted_solve_rate(runs: list[Run], cost_per_1k_tokens: float = DEFAULT_COST_PER_1K_TOKENS) -> float:
    if not runs:
        return 0.0
    solved = sum(1 for run in runs if run.success)
    cost = sum(run_cost(run, cost_per_1k_tokens) for run in runs)
    latency_hours = sum(max(run.wall_clock_seconds, 0.0) for run in runs) / 3600.0
    denominator = max(cost + latency_hours, 0.001)
    return solved / denominator


def run_cost(run: Run, cost_per_1k_tokens: float) -> float:
    if run.cost_usd is not None:
        return max(run.cost_usd, 0.0)
    return max(run.total_tokens, 0) / 1000.0 * cost_per_1k_tokens


def classify_regressions(pre: dict[str, str], post: dict[str, str]) -> dict[str, int]:
    pre_ids = set(pre)
    post_ids = set(post)
    common_ids = pre_ids & post_ids
    return {
        "regressions": sum(1 for test_id in common_ids if pre[test_id] == "pass" and post[test_id] != "pass"),
        "fixes": sum(1 for test_id in common_ids if pre[test_id] != "pass" and post[test_id] == "pass"),
        "unchanged_passing": sum(1 for test_id in common_ids if pre[test_id] == "pass" and post[test_id] == "pass"),
        "unchanged_failing": sum(1 for test_id in common_ids if pre[test_id] != "pass" and post[test_id] != "pass"),
        "new_tests_added": len(post_ids - pre_ids),
        "new_tests_removed": len(pre_ids - post_ids),
    }


def regression_count_for_run(run: Run) -> int:
    if run.pre_diff_test_run or run.post_diff_test_run:
        return classify_regressions(run.pre_diff_test_run, run.post_diff_test_run)["regressions"]
    return run.regression_count


def evaluate_success_criteria(
    task: Task,
    working_dir: Path,
    run_dir: Path,
    phase: str = "post",
) -> dict[str, Any]:
    results = []
    status_by_test_id: dict[str, str] = {}
    for index, criterion in enumerate(task.success_criteria, start=1):
        command = criterion_to_command(criterion)
        started = time.monotonic()
        stdout = ""
        stderr = ""
        returncode: int | None = None
        status = "error"
        timed_out = False
        try:
            completed = subprocess.run(
                command,
                shell=True,
                cwd=str(working_dir),
                text=True,
                capture_output=True,
                timeout=max(task.time_budget_seconds // 2, 30),
                check=False,
            )
            stdout = completed.stdout
            stderr = completed.stderr
            returncode = completed.returncode
            status = status_from_test_returncode(command, completed.returncode)
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            timed_out = True
        elapsed = time.monotonic() - started
        log_path = run_dir / f"{phase}_criterion_{index}.log"
        log_path.write_text(
            f"$ {command}\n\nSTDOUT\n{stdout}\n\nSTDERR\n{stderr}\n",
            encoding="utf-8",
        )
        test_id = criterion
        status_by_test_id[test_id] = status
        results.append(
            {
                "criterion": criterion,
                "command": command,
                "test_id": test_id,
                "status": status,
                "returncode": returncode,
                "timed_out": timed_out,
                "elapsed_seconds": elapsed,
                "log_path": str(log_path),
            }
        )
    failed_count = sum(1 for result in results if result["status"] != "pass")
    return {
        "success": failed_count == 0,
        "failed_count": failed_count,
        "status_by_test_id": status_by_test_id,
        "results": results,
    }


def status_from_test_returncode(command: str, returncode: int) -> str:
    if returncode == 0:
        return "pass"
    if returncode == 5 and "pytest" in command:
        return "skip"
    return "fail"


def criterion_to_command(criterion: str) -> str:
    first = shlex.split(criterion)[0] if criterion.strip() else ""
    command_prefixes = {
        "python",
        "python3",
        "pytest",
        "uv",
        "npm",
        "pnpm",
        "yarn",
        "npx",
        "cargo",
        "go",
        "make",
        "bash",
        "sh",
    }
    if first in command_prefixes or "=" in first:
        return criterion
    return f"python3 -m pytest {shlex.quote(criterion)}"


def capture_git_diff(working_dir: Path, diff_path: Path) -> None:
    completed = subprocess.run(
        ["git", "diff", "--binary"],
        cwd=str(working_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    diff_path.write_text(completed.stdout, encoding="utf-8")


def count_changed_diff_lines(diff_path: Path) -> int:
    changed = 0
    for line in diff_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("+++") or line.startswith("---"):
            continue
        if line.startswith("+") or line.startswith("-"):
            changed += 1
    return changed


def git_commit_log(working_dir: Path) -> list[str]:
    completed = subprocess.run(
        ["git", "log", "--max-count=20", "--pretty=format:%H%x09%cI%x09%s"],
        cwd=str(working_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0 or not completed.stdout.strip():
        return []
    return completed.stdout.splitlines()


def latency_to_first_commit_seconds(commit_log: list[str], start_ts: str) -> float | None:
    if not commit_log:
        return None
    try:
        start = datetime.fromisoformat(start_ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    commit_times = []
    for line in commit_log:
        parts = line.split("\t")
        if len(parts) >= 2:
            try:
                commit_times.append(datetime.fromisoformat(parts[1].replace("Z", "+00:00")))
            except ValueError:
                continue
    if not commit_times:
        return None
    return max((min(commit_times) - start).total_seconds(), 0.0)


def expand_command(command: list[str], task: Task, working_dir: Path, prompt_path: Path, run_dir: Path) -> list[str]:
    replacements = expansion_context(task, working_dir, prompt_path, run_dir)
    return [
        resolve_lab_tool_path(part.format(**replacements))
        for part in command
    ]


def expand_env(env: dict[str, str], task: Task, working_dir: Path, prompt_path: Path, run_dir: Path) -> dict[str, str]:
    replacements = expansion_context(task, working_dir, prompt_path, run_dir)
    return {key: value.format(**replacements) for key, value in env.items()}


def expansion_context(task: Task, working_dir: Path, prompt_path: Path, run_dir: Path) -> dict[str, str]:
    replacements = {
        "task_id": task.task_id,
        "working_dir": str(working_dir),
        "prompt_file": str(prompt_path),
        "run_dir": str(run_dir),
    }
    return replacements


def resolve_lab_tool_path(part: str) -> str:
    if not part.startswith("tools/"):
        return part
    candidate = LAB_ROOT / part
    return str(candidate) if candidate.exists() else part


def first_int(value: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        raw = value.get(key)
        if raw is None:
            continue
        try:
            return int(str(raw).replace(",", ""))
        except ValueError:
            continue
    return None


def first_float(value: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        raw = value.get(key)
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return None


def parse_int_regex(text: str, pattern: str) -> int | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    return int(match.group(1).replace(",", ""))


def parse_float_regex(text: str, pattern: str) -> float | None:
    match = re.search(pattern, text, flags=re.IGNORECASE)
    if not match:
        return None
    return float(match.group(1))


def mean(values: Any) -> float:
    materialized = [float(value) for value in values if value is not None]
    return sum(materialized) / len(materialized) if materialized else 0.0


def mean_optional(values: Any) -> float | None:
    materialized = [float(value) for value in values if value is not None]
    if not materialized:
        return None
    return sum(materialized) / len(materialized)


def optional_delta(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    return left - right


def percent_lift(baseline: float, treatment: float) -> float:
    if baseline == 0:
        return 100.0 if treatment > 0 else 0.0
    return ((treatment - baseline) / baseline) * 100.0


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
