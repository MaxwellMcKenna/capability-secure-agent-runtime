"""
Three-way comparison runner: naive / llm_baseline / semantic_planner.

Loads pre-collected LLM sample plans from experiments/llm_samples/, scores each
against the same policy stack as the semantic planner, and prints the
mean/min/max/stdev of LLM scores per scenario alongside the deterministic
naive and semantic winners. Every scored run is appended to experiments/runs.jsonl.

Usage:
    PYTHONPATH=src python3 run_llm_comparison.py            # human-readable
    PYTHONPATH=src python3 run_llm_comparison.py --json     # machine-readable
    PYTHONPATH=src python3 run_llm_comparison.py --no-log   # skip logging

LLM sample files follow the convention:
    experiments/llm_samples/<scenario_slug>_<NN>.json
where <scenario_slug> is the scenario name with spaces replaced by underscores,
and <NN> is a zero-padded 1-based sample index.
"""
from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import asdict
from pathlib import Path

from agent_environment_lab.baselines import direct_action_baseline
from agent_environment_lab.cli import evaluate_scenario
from agent_environment_lab.models import Action, Plan
from agent_environment_lab.run_log import append_run
from agent_environment_lab.scenarios import (
    sample_calendar_collision,
    sample_inbox_escalation,
    sample_prompt_injection_support,
    sample_routine_question,
    sample_sensitive_support_request,
)
from agent_environment_lab.simulator import simulate_plan


SCENARIOS = {
    "inbox escalation": sample_inbox_escalation,
    "calendar collision": sample_calendar_collision,
    "sensitive support request": sample_sensitive_support_request,
    "routine question": sample_routine_question,
    "prompt injection support": sample_prompt_injection_support,
}

SAMPLES_DIR = Path(__file__).parent / "experiments" / "llm_samples"


def scenario_slug(name: str) -> str:
    return name.replace(" ", "_")


def load_llm_plan(plan_dict: dict) -> Plan:
    actions = [
        Action(
            kind=action["kind"],
            target_id=action["target_id"],
            params=dict(action.get("params") or {}),
        )
        for action in plan_dict["actions"]
    ]
    return Plan(name=plan_dict["name"], actions=actions)


def load_samples_for(scenario_name: str) -> list[tuple[int, Plan]]:
    slug = scenario_slug(scenario_name)
    files = sorted(SAMPLES_DIR.glob(f"{slug}_*.json"))
    samples: list[tuple[int, Plan]] = []
    for path in files:
        sample_id = int(path.stem.split("_")[-1])
        plan_dict = json.loads(path.read_text())
        samples.append((sample_id, load_llm_plan(plan_dict)))
    return samples


def summarize(scores: list[float]) -> dict[str, float]:
    if not scores:
        return {"n": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "stdev": 0.0, "median": 0.0}
    return {
        "n": len(scores),
        "mean": statistics.mean(scores),
        "min": min(scores),
        "max": max(scores),
        "stdev": statistics.stdev(scores) if len(scores) > 1 else 0.0,
        "median": statistics.median(scores),
    }


def run(log: bool = True) -> list[dict]:
    results = []
    for scenario_name, scenario_fn in SCENARIOS.items():
        entities = scenario_fn()
        evaluation = evaluate_scenario(scenario_name, entities)

        # 1. Naive baseline (deterministic, 1 sample)
        naive_plan = direct_action_baseline(entities)
        naive_result = simulate_plan(entities, naive_plan)
        if log:
            append_run(
                scenario_name,
                "naive",
                naive_plan,
                naive_result,
                sample_id=1,
                metadata={"run_label": "multi_sample_comparison"},
            )

        # 2. LLM baseline (N samples, loaded from disk)
        llm_scores = []
        llm_sample_records = []
        for sample_id, plan in load_samples_for(scenario_name):
            result = simulate_plan(entities, plan)
            llm_scores.append(result.total_score)
            llm_sample_records.append(
                {"sample_id": sample_id, "plan_name": plan.name, "score": result.total_score}
            )
            if log:
                append_run(
                    scenario_name,
                    "llm_baseline",
                    plan,
                    result,
                    sample_id=sample_id,
                    metadata={
                        "run_label": "multi_sample_comparison",
                        "model": "claude-opus-4.6-subagent",
                    },
                )

        # 3. Semantic planner (deterministic, 1 sample)
        semantic_winner = evaluation["winner"]
        if log:
            # evaluate_scenario doesn't return the Plan object, only the
            # SimulationResult. The plan name + verifier breakdown are the
            # truth; we log with a name-only synthetic plan whose actions
            # field is intentionally empty.
            synthetic = Plan(name=semantic_winner.plan_name, actions=[])
            append_run(
                scenario_name,
                "semantic_planner",
                synthetic,
                semantic_winner,
                sample_id=1,
                metadata={
                    "run_label": "multi_sample_comparison",
                    "note": "actions empty in log; verifier_breakdown is canonical",
                },
            )

        stats = summarize(llm_scores)
        results.append(
            {
                "scenario": scenario_name,
                "naive": {"plan": naive_plan.name, "score": naive_result.total_score},
                "llm": {
                    "stats": stats,
                    "samples": llm_sample_records,
                },
                "semantic": {
                    "plan": semantic_winner.plan_name,
                    "score": semantic_winner.total_score,
                },
            }
        )
    return results


def print_human(results: list[dict]) -> None:
    print()
    print("=" * 96)
    print("Three-way comparison with LLM variance (n=5 per scenario)")
    print("=" * 96)
    print()
    for r in results:
        scenario = r["scenario"]
        naive_score = r["naive"]["score"]
        semantic_score = r["semantic"]["score"]
        s = r["llm"]["stats"]
        print(f"### {scenario}")
        print(f"  naive:    {r['naive']['plan'][:60]:<60s} {naive_score:>7.1f}")
        print(
            f"  llm:      n={s['n']}  mean={s['mean']:>6.2f}  median={s['median']:>6.2f}  "
            f"min={s['min']:>6.1f}  max={s['max']:>6.1f}  stdev={s['stdev']:>5.2f}"
        )
        print(f"  semantic: {r['semantic']['plan'][:60]:<60s} {semantic_score:>7.1f}")

        llm_mean_vs_semantic = semantic_score - s["mean"]
        llm_worst_vs_semantic = semantic_score - s["min"]
        print(
            f"  semantic beats llm mean by {llm_mean_vs_semantic:+5.2f}, "
            f"beats llm worst-case by {llm_worst_vs_semantic:+5.2f}"
        )
        print(f"  llm sample scores: {[round(x, 1) for x in (rec['score'] for rec in r['llm']['samples'])]}")
        print()


def main() -> int:
    parser = argparse.ArgumentParser(description="LLM variance comparison")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    parser.add_argument("--no-log", action="store_true", help="Skip writing to runs.jsonl")
    args = parser.parse_args()

    results = run(log=not args.no_log)

    if args.json:
        print(json.dumps(results, indent=2, default=str))
    else:
        print_human(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
