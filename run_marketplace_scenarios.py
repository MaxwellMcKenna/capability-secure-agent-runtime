"""
Phase 1 verification: run all marketplace scenarios through the planner
and simulator, show top-scoring plans, verify policy stability.

This proves the marketplace domain works with zero framework changes —
just new ActionDefinitions, new PolicyRules, and entity selectors.

Usage:
    python run_marketplace_scenarios.py
    python run_marketplace_scenarios.py --sensitivity   # run 4096-perturbation sweep
"""
from __future__ import annotations

import argparse
import random
from typing import Any

from agent_environment_lab.action_def import ActionRegistry
from agent_environment_lab.models import Entity
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.policy_registry import PolicyRegistry
from agent_environment_lab.simulator import simulate_plan

from agent_environment_lab.domains.marketplace.actions import marketplace_definitions
from agent_environment_lab.domains.marketplace.policies import marketplace_policies
from agent_environment_lab.domains.marketplace.scenarios import all_marketplace_scenarios


# Marketplace entity types the planner should reason about
MARKETPLACE_ACTIONABLE_TYPES = {
    "task_need",    # buyer's desire to post a job
    "job",          # open or in-negotiation job
    "proposal",     # submitted proposal
    "contract",     # active contract
    "deliverable",  # pending verification
}


def build_marketplace_registry() -> ActionRegistry:
    """Create an ActionRegistry with marketplace actions and entity selectors."""
    registry = ActionRegistry()
    registry.register_all(marketplace_definitions())
    # Tell the planner which entities to reason about
    registry.add_entity_selector(
        lambda e: e.entity_type in MARKETPLACE_ACTIONABLE_TYPES
    )
    return registry


def build_marketplace_policy_registry() -> PolicyRegistry:
    """Create a PolicyRegistry with just marketplace policies.

    (Core policies from policy_registry.CORE_POLICIES are excluded here
    because they're triage-focused. The marketplace has its own
    plan-bounded and latency analogs inside its policy suite.)
    """
    registry = PolicyRegistry()
    registry.register_all(marketplace_policies())
    return registry


def run_scenario(name: str, entities: list[Entity], max_depth: int = 5) -> dict[str, Any]:
    """Run one scenario and return top plans with scores."""
    action_registry = build_marketplace_registry()
    policy_registry = build_marketplace_policy_registry()

    plans = generate_candidate_plans(
        entities, max_depth=max_depth, top_n=20, registry=action_registry,
    )

    results = []
    for plan in plans:
        result = simulate_plan(
            entities, plan,
            registry=action_registry,
            policy_registry=policy_registry,
        )
        results.append(result)

    results.sort(key=lambda r: -r.total_score)

    return {
        "scenario": name,
        "num_plans_explored": len(plans),
        "top_plans": results[:5],
        "all_plans": results,
    }


def print_scenario_report(scenario_result: dict[str, Any]) -> None:
    name = scenario_result["scenario"]
    print(f"\n{'=' * 70}")
    print(f"SCENARIO: {name}")
    print(f"{'=' * 70}")
    print(f"Plans explored: {scenario_result['num_plans_explored']}")
    print()
    print("Top 5 plans by score:")
    print()

    for i, result in enumerate(scenario_result["top_plans"], 1):
        print(f"  Plan {i}: score={result.total_score:+.1f}")
        print(f"    Actions ({len(result.plan_name.split(' -> '))}): {result.plan_name[:100]}")
        # Show which policies fired
        fired = [
            (v.name, v.passed, v.score_delta)
            for v in result.verifier_results
            if v.applicable
        ]
        if fired:
            for pname, passed, delta in fired:
                status = "✓" if passed else "✗"
                print(f"    {status} {pname:30s} {delta:+.1f}")
        print()


def sensitivity_sweep(name: str, entities: list[Entity], num_perturbations: int = 4096) -> dict:
    """Run N random weight perturbations, measure plan stability.

    Returns pct_same_winner (0-100), which measures how often the same
    plan ranks first after perturbing policy weights.
    """
    random.seed(42)
    action_registry = build_marketplace_registry()
    policy_registry = build_marketplace_policy_registry()

    # Get baseline top plan
    plans = generate_candidate_plans(
        entities, max_depth=5, top_n=20, registry=action_registry,
    )
    baseline_results = [
        simulate_plan(entities, p, registry=action_registry, policy_registry=policy_registry)
        for p in plans
    ]
    baseline_results.sort(key=lambda r: -r.total_score)
    baseline_winner = baseline_results[0].plan_name

    # Perturb and measure
    rule_names = [rule.name for rule, _ in marketplace_policies()]
    same_winner_count = 0
    for _ in range(num_perturbations):
        weights = {
            rn: random.uniform(0.5, 2.0) for rn in rule_names
        }
        perturbed = [
            simulate_plan(
                entities, p,
                weight_profile=weights,
                registry=action_registry,
                policy_registry=policy_registry,
            )
            for p in plans
        ]
        perturbed.sort(key=lambda r: -r.total_score)
        if perturbed[0].plan_name == baseline_winner:
            same_winner_count += 1

    pct = 100.0 * same_winner_count / num_perturbations
    return {
        "scenario": name,
        "baseline_winner": baseline_winner,
        "num_perturbations": num_perturbations,
        "pct_same_winner": pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1 marketplace scenarios")
    parser.add_argument("--sensitivity", action="store_true",
                        help="Run sensitivity sweep (4096 perturbations per scenario)")
    parser.add_argument("--scenarios", nargs="*",
                        help="Only run specified scenario names")
    args = parser.parse_args()

    scenarios = all_marketplace_scenarios()
    if args.scenarios:
        scenarios = {k: v for k, v in scenarios.items() if k in args.scenarios}

    print(f"\nRunning {len(scenarios)} marketplace scenario(s)...")

    all_reports = {}
    for name, builder in scenarios.items():
        entities = builder()
        report = run_scenario(name, entities)
        print_scenario_report(report)
        all_reports[name] = report

    if args.sensitivity:
        print(f"\n{'#' * 70}")
        print("SENSITIVITY SWEEP (4096 perturbations each)")
        print(f"{'#' * 70}")
        for name, builder in scenarios.items():
            entities = builder()
            sweep = sensitivity_sweep(name, entities)
            print(f"\n  {sweep['scenario']}")
            print(f"    Baseline winner: {sweep['baseline_winner'][:80]}")
            print(f"    Stability: {sweep['pct_same_winner']:.1f}%")

    print("\n" + "=" * 70)
    print("Phase 1 verification complete.")
    print(f"{len(scenarios)} scenarios × {sum(r['num_plans_explored'] for r in all_reports.values())} total plans explored.")


if __name__ == "__main__":
    main()
