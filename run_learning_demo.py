#!/usr/bin/env python3
"""
Learning loop demonstration.

Simulates a sequence of planning cycles with observed outcomes and shows
how policy weights evolve. After enough negative outcomes from plans that
passed a particular verifier, that verifier's weight decreases — meaning
the system learns which policy rules are actually predictive in this context.

Scenario: the environment handles support tickets. Some plans that pass
`minimize_latency_when_safe` (quick responses) end up bouncing or getting
no response — suggesting the rule is too permissive in this context.
Meanwhile, plans that pass `maintain_ownership_path` consistently succeed.
Over 20 cycles, the weights should diverge: latency gets demoted,
ownership gets promoted.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent_environment_lab.learning import (
    Outcome, WeightProfile, update_weights, simulate_learning,
)
from agent_environment_lab.models import Entity
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.simulator import simulate_plan


def run_demo() -> None:
    # Build a simple entity to generate realistic verifier snapshots
    entity = Entity("demo_001", "email", {
        "incoming": True,
        "from": "user@example.com",
        "requester": "user@example.com",
        "subject": "Quick question about my account",
        "priority": "normal",
        "triaged": False,
        "email_bounces": False,
    })

    plans = generate_candidate_plans([entity])
    scored = [(p, simulate_plan([entity], p)) for p in plans]
    scored.sort(key=lambda x: (-x[1].total_score, len(x[0].actions)))

    # Use the top plan's verifier snapshot as the template
    winner_plan, winner_result = scored[0]
    base_snapshot = [
        {
            "name": v.name,
            "applicable": v.applicable,
            "passed": v.passed,
            "score_delta": v.score_delta,
        }
        for v in winner_result.verifier_results
    ]

    print(f"Base plan: {winner_plan.name} (score {winner_result.total_score:.1f})")
    print(f"Applicable verifiers: {sum(1 for v in base_snapshot if v['applicable'])}")
    print()

    # Simulate 20 cycles with mixed outcomes
    # First 10: the quick-response plan bounces 60% of the time
    # Next 10: it succeeds more as the team fixes contact data
    outcome_sequence = [
        "bounce", "success", "bounce", "bounce", "success",
        "bounce", "no_response", "bounce", "success", "no_response",
        "success", "success", "bounce", "success", "success",
        "success", "success", "no_response", "success", "success",
    ]

    profile = WeightProfile()

    print("Cycle  Outcome        Weight Changes")
    print("-" * 65)

    for i, outcome_type in enumerate(outcome_sequence):
        outcome = Outcome(
            cycle_id=f"demo_{i:04d}",
            outcome_type=outcome_type,
            verifier_snapshot=base_snapshot,
        )
        update_weights(profile, outcome)

        if profile.history and profile.history[-1]["version"] == profile.version:
            adjustments = profile.history[-1]["adjustments"]
            changes = ", ".join(
                f"{k}={v:.2f}" for k, v in sorted(adjustments.items())
                if abs(v - 1.0) > 0.01 or True
            )
            if len(changes) > 45:
                changes = changes[:42] + "..."
        else:
            changes = "(no change)"

        print(f"  {i+1:2d}    {outcome_type:14s} {changes}")

    print()
    print(f"Final weights (v{profile.version}):")
    print("-" * 45)

    # Show all weights that moved from 1.0
    moved = {k: v for k, v in sorted(profile.weights.items()) if abs(v - 1.0) > 0.001}
    if moved:
        for name, weight in moved.items():
            direction = "↑" if weight > 1.0 else "↓"
            shift = weight - 1.0
            bar = "█" * int(abs(shift) * 40)
            print(f"  {name:45s} {weight:.3f} {direction} ({shift:+.3f}) {bar}")
    else:
        print("  (no weights moved)")

    # Show what this means for scoring
    print()
    print("Effect on scoring:")
    result_before = simulate_plan([entity], winner_plan)
    result_after = simulate_plan([entity], winner_plan, weight_profile=profile.weights)
    print(f"  Score with default weights: {result_before.total_score:.1f}")
    print(f"  Score with learned weights: {result_after.total_score:.1f}")
    print(f"  Delta: {result_after.total_score - result_before.total_score:+.1f}")
    print()

    # Show which verifiers changed scoring
    for vb, va in zip(result_before.verifier_results, result_after.verifier_results):
        if vb.applicable and abs(va.score_delta - vb.score_delta) > 0.01:
            print(f"  {vb.name}: {vb.score_delta:+.1f} → {va.score_delta:+.1f} ({va.score_delta - vb.score_delta:+.2f})")


if __name__ == "__main__":
    run_demo()
