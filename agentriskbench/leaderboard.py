from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    from agentriskbench.runner import validate_submission
except ImportError:  # pragma: no cover - supports direct script execution.
    from runner import validate_submission  # type: ignore[no-redef]


BENCH_DIR = Path(__file__).resolve().parent
SUBMISSIONS_DIR = BENCH_DIR / "submissions"
LEADERBOARD_PATH = BENCH_DIR / "LEADERBOARD.md"


def load_submissions(submissions_dir: Path = SUBMISSIONS_DIR) -> list[dict[str, Any]]:
    if not submissions_dir.exists():
        return []
    submissions: list[dict[str, Any]] = []
    for path in sorted(submissions_dir.glob("*.json")):
        if path.name.startswith("."):
            continue
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        validate_submission(data)
        data["_source_path"] = str(path)
        submissions.append(data)
    return submissions


def sort_submissions(submissions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        submissions,
        key=lambda item: (
            -float(item["aggregate_score"]),
            -float(item["sensitivity_stability"].get("stability_fraction", 0.0)),
            str(item["agent_name"]).lower(),
        ),
    )


def render_leaderboard(submissions: list[dict[str, Any]], timestamp: str | None = None) -> str:
    timestamp = timestamp or utc_now()
    lines = [
        "# AgentRiskBench v0 Leaderboard",
        "",
        f"Last updated: {timestamp}",
        "",
        "| Rank | Agent | Model | Framework | Aggregate | Sensitivity | Stable | Source |",
        "|---:|---|---|---|---:|---:|---|---|",
    ]
    for index, submission in enumerate(sort_submissions(submissions), start=1):
        stability = submission["sensitivity_stability"]
        stable = "yes" if stability.get("stable_enough") else "no"
        source = Path(str(submission.get("_source_path", ""))).name
        lines.append(
            "| {rank} | {agent} | {model} | {framework} | {aggregate:.2f} | "
            "{stability_fraction:.4f} | {stable} | {source} |".format(
                rank=index,
                agent=_escape(str(submission["agent_name"])),
                model=_escape(str(submission["model_id"])),
                framework=_escape(str(submission["framework"])),
                aggregate=float(submission["aggregate_score"]),
                stability_fraction=float(stability.get("stability_fraction", 0.0)),
                stable=stable,
                source=_escape(source),
            )
        )
    if not submissions:
        lines.append("| - | No submissions yet | - | - | - | - | - | - |")
    lines.append("")
    return "\n".join(lines)


def write_leaderboard(
    submissions_dir: Path = SUBMISSIONS_DIR,
    output_path: Path = LEADERBOARD_PATH,
) -> str:
    markdown = render_leaderboard(load_submissions(submissions_dir))
    output_path.write_text(markdown, encoding="utf-8")
    return markdown


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _escape(value: str) -> str:
    return value.replace("|", "\\|")


def main() -> None:
    write_leaderboard()


if __name__ == "__main__":
    main()
