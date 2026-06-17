"""
Read-only analyzer over experiments/runs.jsonl.

Groups rows by (scenario, approach) and prints mean/min/max/stdev/n for each
group. This is the right tool to use when you want to see *all* runs ever
logged, not just the latest comparison. The comparison runner (run_llm_comparison.py)
only shows the current run.

Usage:
    PYTHONPATH=src python3 experiments/analyze.py
    PYTHONPATH=src python3 experiments/analyze.py --scenario "inbox escalation"
    PYTHONPATH=src python3 experiments/analyze.py --json
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict

from agent_environment_lab.run_log import read_runs


def aggregate(runs: list[dict]) -> dict:
    groups: dict[tuple[str, str], list[float]] = defaultdict(list)
    for run in runs:
        key = (run["scenario"], run["approach"])
        groups[key].append(run["total_score"])

    out: dict[str, dict[str, dict]] = {}
    for (scenario, approach), scores in groups.items():
        out.setdefault(scenario, {})
        out[scenario][approach] = {
            "n": len(scores),
            "mean": statistics.mean(scores),
            "min": min(scores),
            "max": max(scores),
            "median": statistics.median(scores),
            "stdev": statistics.stdev(scores) if len(scores) > 1 else 0.0,
            "unique_score_count": len(set(scores)),
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze runs.jsonl")
    parser.add_argument("--scenario", default=None, help="Filter to a single scenario")
    parser.add_argument("--json", action="store_true", help="Emit JSON")
    args = parser.parse_args()

    runs = read_runs()
    if args.scenario:
        runs = [r for r in runs if r["scenario"] == args.scenario]

    if not runs:
        print("No runs found. Run run_llm_comparison.py (without --no-log) first.")
        return 1

    grouped = aggregate(runs)

    if args.json:
        print(json.dumps(grouped, indent=2))
        return 0

    print()
    print("=" * 92)
    print(f"Run log analysis — {len(runs)} runs across {len(grouped)} scenarios")
    print("=" * 92)
    print()
    for scenario, approaches in sorted(grouped.items()):
        print(f"### {scenario}")
        for approach in ("naive", "llm_baseline", "semantic_planner"):
            if approach not in approaches:
                continue
            stats = approaches[approach]
            print(
                f"  {approach:<18s} "
                f"n={stats['n']:>3d}  "
                f"mean={stats['mean']:>7.2f}  "
                f"median={stats['median']:>6.1f}  "
                f"min={stats['min']:>6.1f}  "
                f"max={stats['max']:>6.1f}  "
                f"stdev={stats['stdev']:>5.2f}  "
                f"unique={stats['unique_score_count']}"
            )
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
