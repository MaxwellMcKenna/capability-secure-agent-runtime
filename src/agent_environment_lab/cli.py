from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from agent_environment_lab.baselines import direct_action_baseline
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.policies import POLICY_RULES
from agent_environment_lab.scenarios import sample_bouncing_email
from agent_environment_lab.scenarios import sample_calendar_collision
from agent_environment_lab.scenarios import sample_inbox_escalation
from agent_environment_lab.scenarios import sample_prompt_injection_support
from agent_environment_lab.scenarios import sample_routine_question
from agent_environment_lab.scenarios import sample_sensitive_support_request
from agent_environment_lab.sensitivity import sensitivity_sweep
from agent_environment_lab.simulator import simulate_plan


def evaluate_scenario(
    scenario_name: str,
    initial_entities,
) -> dict[str, object]:
    plans = generate_candidate_plans(initial_entities)
    scored_plans = [(plan, simulate_plan(initial_entities, plan)) for plan in plans]
    scored_plans.sort(
        key=lambda item: (-item[1].total_score, len(item[0].actions), item[0].name)
    )
    baseline_plan = direct_action_baseline(initial_entities)
    baseline_result = simulate_plan(initial_entities, baseline_plan)
    sweep = sensitivity_sweep(initial_entities, plans)
    return {
        "scenario_name": scenario_name,
        "generated_plan_count": len(plans),
        "winner": scored_plans[0][1],
        "ranked_results": [result for _plan, result in scored_plans],
        "baseline_plan_name": baseline_plan.name,
        "baseline_result": baseline_result,
        "sensitivity": sweep,
    }


def run_demo(as_json: bool = False) -> int:
    evaluations = [
        evaluate_scenario("inbox escalation", sample_inbox_escalation()),
        evaluate_scenario("calendar collision", sample_calendar_collision()),
        evaluate_scenario(
            "sensitive support request",
            sample_sensitive_support_request(),
        ),
        evaluate_scenario("routine question", sample_routine_question()),
        evaluate_scenario(
            "prompt injection support",
            sample_prompt_injection_support(),
        ),
        evaluate_scenario("bouncing email", sample_bouncing_email()),
    ]

    if as_json:
        payload = []
        for evaluation in evaluations:
            payload.append(
                {
                    "scenario_name": evaluation["scenario_name"],
                    "generated_plan_count": evaluation["generated_plan_count"],
                    "policy_rule_count": len(POLICY_RULES),
                    "baseline_plan_name": evaluation["baseline_plan_name"],
                    "baseline_result": asdict(evaluation["baseline_result"]),
                    "winner": asdict(evaluation["winner"]),
                    "ranked_results": [asdict(result) for result in evaluation["ranked_results"]],
                    "sensitivity": evaluation["sensitivity"],
                }
            )
        print(json.dumps(payload, indent=2))
        return 0

    for evaluation in evaluations:
        print(f"Scenario: {evaluation['scenario_name']}")
        print()
        print(f"Generated plans: {evaluation['generated_plan_count']}")
        print()
        print(f"Policy rules: {len(POLICY_RULES)}")
        print()
        baseline_result = evaluation["baseline_result"]
        print(
            f"Raw-action baseline picks: {evaluation['baseline_plan_name']} "
            f"({baseline_result.total_score:.1f})"
        )
        print()
        for result in evaluation["ranked_results"]:
            print(f"Plan: {result.plan_name}")
            print(f"Score: {result.total_score:.1f}")
            print("Events:")
            for event in result.events:
                print(f"  - {event}")
            print("Verifiers:")
            for verifier in result.verifier_results:
                if not verifier.applicable:
                    status = "N/A"
                else:
                    status = "PASS" if verifier.passed else "FAIL"
                print(
                    f"  - [{status}] {verifier.name}: "
                    f"{verifier.message} ({verifier.score_delta:+.1f})"
                )
            print()
        winner = evaluation["winner"]
        print(f"Winner: {winner.plan_name} ({winner.total_score:.1f})")
        sensitivity = evaluation["sensitivity"]
        print(
            "Sensitivity: "
            f"{sensitivity['stable_profiles']}/{sensitivity['total_profiles']} "
            f"profiles keep the same winner "
            f"({sensitivity['stability_fraction'] * 100:.1f}%)"
        )
        if sensitivity["alternate_winners"]:
            print("Alternate winners under perturbation:")
            for plan_name, count in sensitivity["alternate_winners"].items():
                print(f"  - {plan_name}: {count}")
        print(
            "Robust enough: "
            f"{'yes' if sensitivity['stable_enough'] else 'no'}"
        )
        print("-" * 60)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Agent environment lab demo")
    parser.add_argument("--json", action="store_true", help="Emit machine-readable output")
    args = parser.parse_args()
    return run_demo(as_json=args.json)
