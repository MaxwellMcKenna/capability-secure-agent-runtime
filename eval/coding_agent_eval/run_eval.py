"""CLI entry point for the day 14-28 coding-agent empirical wedge gate."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

try:
    from .harness import (
        BaselineAgent,
        Comparator,
        Run,
        StubDryRunAgent,
        Task,
        TreatmentAgent,
        default_agent_config,
        load_agent_config,
        load_tasks,
    )
except ImportError:  # pragma: no cover - supports `python3 run_eval.py ...`.
    from harness import (  # type: ignore[no-redef]
        BaselineAgent,
        Comparator,
        Run,
        StubDryRunAgent,
        Task,
        TreatmentAgent,
        default_agent_config,
        load_agent_config,
        load_tasks,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the coding-agent wedge-gate eval.")
    parser.add_argument("--tasks", type=Path, required=True, help="Task JSON file or directory.")
    parser.add_argument(
        "--baselines",
        nargs="+",
        default=["claude_code"],
        help="Baseline agent ids to run, e.g. claude_code cursor codex.",
    )
    parser.add_argument("--treatment", default="mcpfs", help="Treatment agent id, usually mcpfs.")
    parser.add_argument("--output", type=Path, required=True, help="Output directory for runs and report.")
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON agent command config.")
    parser.add_argument("--scratch", type=Path, default=None, help="Optional scratch checkout directory.")
    parser.add_argument("--dry-run", action="store_true", help="Verify wiring with a local stub agent.")
    args = parser.parse_args()

    tasks = load_tasks(args.tasks)
    agent_configs = load_agent_config(args.config)
    output_dir = args.output
    output_dir.mkdir(parents=True, exist_ok=True)
    scratch_root = args.scratch or output_dir / "scratch"
    scratch_root.mkdir(parents=True, exist_ok=True)

    runs: list[Run] = []
    for task in tasks:
        for baseline_id in args.baselines:
            config = agent_configs.get(baseline_id) or default_agent_config(baseline_id)
            working_dir = prepare_checkout(task, scratch_root, f"{baseline_id}-baseline")
            if args.dry_run:
                run = StubDryRunAgent(config, "baseline").invoke(task, working_dir)
            else:
                run = BaselineAgent(config).invoke(task, working_dir)
            persist_run(run, output_dir)
            runs.append(run)

        treatment_config = agent_configs.get(args.treatment) or default_agent_config(args.treatment)
        working_dir = prepare_checkout(task, scratch_root, f"{args.treatment}-treatment")
        if args.dry_run:
            run = StubDryRunAgent(treatment_config, "treatment").invoke(task, working_dir)
        else:
            run = TreatmentAgent(treatment_config).invoke(task, working_dir)
        persist_run(run, output_dir)
        runs.append(run)

    comparator = Comparator()
    report_path = output_dir / "REPORT.md"
    report_path.write_text(render_report(tasks, runs, comparator), encoding="utf-8")
    write_json(output_dir / "runs.json", [run.to_dict() for run in runs])
    if args.dry_run:
        print("DRY RUN COMPLETE — wiring verified")
    return 0


def prepare_checkout(task: Task, scratch_root: Path, suffix: str) -> Path:
    task_dir = scratch_root / task.task_id / suffix
    if task_dir.exists():
        shutil.rmtree(task_dir)
    task_dir.parent.mkdir(parents=True, exist_ok=True)
    run_checked(["git", "clone", "--quiet", task.repo_url, str(task_dir)], cwd=scratch_root)
    run_checked(["git", "checkout", "--quiet", task.base_commit], cwd=task_dir)
    return task_dir


def persist_run(run: Run, output_dir: Path) -> None:
    run.write_json(output_dir / "runs" / f"{run.run_id}.json")


def run_checked(command: list[str], cwd: Path) -> None:
    completed = subprocess.run(command, cwd=str(cwd), text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed ({completed.returncode}): {' '.join(command)}\n"
            f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
        )


def render_report(tasks: list[Task], runs: list[Run], comparator: Comparator) -> str:
    aggregate = comparator.aggregate(tasks, runs)
    per_task = [comparator.compare_task(task, runs) for task in tasks]
    generated = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    lines = [
        "# Coding-Agent Empirical Wedge Gate",
        "",
        f"Generated: `{generated}`",
        "",
        "## Day-28 Decision Gate",
        "",
        (
            f"Treatment lifts cost-adjusted solve rate by "
            f"{aggregate['solve_rate_lift_pct']:.1f}% "
            f"(gate threshold: >=10%)."
        ),
        (
            f"Regression delta: {aggregate['regression_delta']} "
            f"(gate threshold: <=0)."
        ),
        "",
        f"Gate decision: **{'OPEN' if aggregate['gate_open'] else 'CLOSED'}**",
        "",
        "## Aggregate Stats",
        "",
        "| Metric | Baseline | Treatment | Delta |",
        "|---|---:|---:|---:|",
    ]
    baseline = aggregate["baseline_metrics"]
    treatment = aggregate["treatment_metrics"]
    lines.extend(
        [
            metric_row(
                "Cost-adjusted solve rate",
                baseline["cost_adjusted_solve_rate"],
                treatment["cost_adjusted_solve_rate"],
            ),
            metric_row("Regression count", baseline["regression_count"], treatment["regression_count"]),
            metric_row(
                "Latency to first commit (s)",
                baseline["latency_to_first_commit"],
                treatment["latency_to_first_commit"],
            ),
            metric_row(
                "Latency to passing state (s)",
                baseline["latency_to_passing_state"],
                treatment["latency_to_passing_state"],
            ),
            metric_row("Plan branch count", baseline["plan_branch_count"], treatment["plan_branch_count"]),
            metric_row(
                "Human review score",
                aggregate["baseline_review_score"],
                aggregate["treatment_review_score"],
            ),
            "",
            "## Per-Task Results",
            "",
            "| Task | Solve-rate lift | Regression delta | Review delta | First commit delta (s) | Passing delta (s) | Gate |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for report in per_task:
        lines.append(
            "| "
            + " | ".join(
                [
                    report.task_id,
                    f"{report.solve_rate_lift_pct:.1f}%",
                    str(report.regression_delta),
                    f"{report.review_score_delta:.2f}",
                    format_optional(report.latency_to_first_commit_delta),
                    format_optional(report.latency_to_passing_state_delta),
                    "OPEN" if report.gate_open else "CLOSED",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Runs",
            "",
            "| Run | Task | Agent | Kind | Success | Tokens | Wall clock (s) | Regressions | Review | Diff |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for run in runs:
        lines.append(
            "| "
            + " | ".join(
                [
                    run.run_id,
                    run.task_id,
                    run.agent_id,
                    run.agent_kind,
                    "yes" if run.success else "no",
                    str(run.total_tokens),
                    f"{run.wall_clock_seconds:.1f}",
                    str(run.regression_count),
                    f"{run.review_score:.1f}",
                    f"`{run.diff_path}`",
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "Open the coding-agent wedge only if aggregate lift is at least 10% and regression delta is non-positive.",
            "If lift is under 5%, or if lift arrives with more regressions, the v4 plan says to pivot the wedge before the v0 runtime burn.",
            "",
        ]
    )
    return "\n".join(lines)


def metric_row(label: str, baseline: float | int | None, treatment: float | int | None) -> str:
    delta = None if baseline is None or treatment is None else float(treatment) - float(baseline)
    return f"| {label} | {format_optional(baseline)} | {format_optional(treatment)} | {format_optional(delta)} |"


def format_optional(value: float | int | None) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, int):
        return str(value)
    return f"{value:.2f}"


def write_json(path: Path, data: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    raise SystemExit(main())
