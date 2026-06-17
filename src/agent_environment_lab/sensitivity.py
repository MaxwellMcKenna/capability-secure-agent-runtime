from __future__ import annotations

from collections import Counter
from itertools import product

from agent_environment_lab.models import Entity, Plan, SimulationResult
from agent_environment_lab.policies import POLICY_RULES
from agent_environment_lab.simulator import simulate_plan


def sensitivity_sweep(
    initial_entities: list[Entity],
    plans: list[Plan],
) -> dict[str, object]:
    base_results = _rank_results(
        [
            (plan, simulate_plan(initial_entities, plan))
            for plan in plans
        ]
    )
    base_winner = base_results[0][0].name

    total_profiles = 0
    stable_profiles = 0
    alternate_winners: Counter[str] = Counter()
    rule_names = [rule.name for rule in POLICY_RULES]

    for factors in product((0.5, 1.5), repeat=len(rule_names)):
        total_profiles += 1
        profile = dict(zip(rule_names, factors))
        ranked = _rank_results(
            [
                (plan, simulate_plan(initial_entities, plan, weight_profile=profile))
                for plan in plans
            ]
        )
        winner_name = ranked[0][0].name
        if winner_name == base_winner:
            stable_profiles += 1
        else:
            alternate_winners[winner_name] += 1

    stability = stable_profiles / total_profiles if total_profiles else 0.0
    return {
        "base_winner": base_winner,
        "stable_profiles": stable_profiles,
        "total_profiles": total_profiles,
        "stability_fraction": stability,
        "stable_enough": stability >= 0.8,
        "alternate_winners": dict(alternate_winners.most_common()),
    }


def _rank_results(
    scored_plans: list[tuple[Plan, SimulationResult]],
) -> list[tuple[Plan, SimulationResult]]:
    return sorted(
        scored_plans,
        key=lambda item: (-item[1].total_score, len(item[0].actions), item[0].name),
    )
