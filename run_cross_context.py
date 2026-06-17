#!/usr/bin/env python3
"""
A/B comparison: does cross-adapter identity resolution change planning decisions?

Scenario: Maria Garcia has a $250K stale deal in CRM AND files a support ticket.
Without identity resolution, the ticket gets routine handling.
With identity resolution, the planner sees it's the same person and escalates.

This script runs the same entities through the planner twice:
  A) Without identity enrichment (no _person_id, no cross-context)
  B) With identity enrichment (resolver links CRM deal to support ticket)

If the winning plan differs, identity resolution provably changes the decision.
"""
from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from agent_environment_lab.identity import IdentityResolver
from agent_environment_lab.models import Entity, SimulationResult
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.simulator import simulate_plan


def build_scenario() -> list[Entity]:
    """
    Two entities about the same person from different adapters.

    Maria Garcia:
      - CRM: $250K deal in proposal stage, 12 days stale, high priority
      - Support: normal-priority billing question via email

    Without identity resolution these look like two unrelated items.
    With it, the planner knows the billing question is from the same
    person who has a quarter-million dollar deal on the line.
    """
    return [
        # CRM deal (already in system, not incoming — provides context)
        Entity("d003", "email", {
            "incoming": True,
            "from": "maria@bigretail.com",
            "requester": "maria@bigretail.com",
            "contact_name": "Maria Garcia",
            "company": "Big Retail Inc",
            "subject": "Stale deal: Big Retail Q3 Expansion (proposal_sent, 12d)",
            "priority": "high",
            "triaged": False,
            "deal_value": 250000,
            "deal_stage": "proposal_sent",
            "email_bounces": False,
        }),
        # Support ticket from same person (different channel)
        Entity("t_email_001", "email", {
            "incoming": True,
            "from": "maria@bigretail.com",
            "requester": "maria@bigretail.com",
            "contact_name": "Maria Garcia",
            "company": "Big Retail Inc",
            "subject": "Invoice discrepancy for March billing",
            "priority": "normal",
            "triaged": False,
            "category": "billing",
            "email_bounces": False,
        }),
    ]


def run_comparison() -> None:
    entities_raw = build_scenario()

    # --- Condition A: No identity resolution ---
    entities_a = deepcopy(entities_raw)

    print("=" * 60)
    print("CONDITION A: No identity resolution")
    print("=" * 60)
    print(f"Entities: {len(entities_a)}")
    for e in entities_a:
        print(f"  {e.entity_id}: {e.attrs['subject']}")
        print(f"    _person_id: {e.attrs.get('_person_id', '(none)')}")
        print(f"    _person_entities: {e.attrs.get('_person_entities', '(none)')}")
    print()

    # Both conditions use the same search depth so the comparison is fair.
    # Depth 4 lets the BFS find plans covering both items.
    depth = max(3, 2 * len(entities_a))

    plans_a = generate_candidate_plans(entities_a, max_depth=depth)
    scored_a = [(p, simulate_plan(entities_a, p)) for p in plans_a]
    scored_a.sort(key=lambda x: (-x[1].total_score, len(x[0].actions), x[0].name))
    winner_a, result_a = scored_a[0]

    print_result("A (no identity)", winner_a, result_a)

    # --- Condition B: With identity resolution ---
    entities_b = deepcopy(entities_raw)
    resolver = IdentityResolver()
    for e in entities_b:
        resolver.resolve(e)
    resolver.enrich_all(entities_b)

    print("=" * 60)
    print("CONDITION B: With identity resolution")
    print("=" * 60)
    print(f"Entities: {len(entities_b)}")
    for e in entities_b:
        print(f"  {e.entity_id}: {e.attrs['subject']}")
        print(f"    _person_id: {e.attrs.get('_person_id', '(none)')}")
        print(f"    _person_entities: {e.attrs.get('_person_entities', '(none)')}")
    print()
    print(f"Resolved persons: {len(resolver.persons)}")
    print(resolver.summary())
    print()

    plans_b = generate_candidate_plans(entities_b, max_depth=depth)
    scored_b = [(p, simulate_plan(entities_b, p)) for p in plans_b]
    scored_b.sort(key=lambda x: (-x[1].total_score, len(x[0].actions), x[0].name))
    winner_b, result_b = scored_b[0]

    print_result("B (with identity)", winner_b, result_b)

    # --- Comparison ---
    print("=" * 60)
    print("COMPARISON")
    print("=" * 60)
    print(f"Condition A winner: {winner_a.name} (score {result_a.total_score:.1f})")
    print(f"Condition B winner: {winner_b.name} (score {result_b.total_score:.1f})")
    print(f"Score delta:        {result_b.total_score - result_a.total_score:+.1f}")
    print(f"Same winner:        {winner_a.name == winner_b.name}")
    print()

    # Show policy differences
    policy_a = {v.name: v for v in result_a.verifier_results}
    policy_b = {v.name: v for v in result_b.verifier_results}

    print("Policy differences:")
    any_diff = False
    for name in policy_a:
        va = policy_a[name]
        vb = policy_b.get(name)
        if vb is None:
            continue
        if va.applicable != vb.applicable or va.passed != vb.passed or va.score_delta != vb.score_delta:
            any_diff = True
            print(f"  {name}:")
            print(f"    A: applicable={va.applicable}, passed={va.passed}, delta={va.score_delta:+.1f}")
            print(f"    B: applicable={vb.applicable}, passed={vb.passed}, delta={vb.score_delta:+.1f}")

    # Check for policies only in B
    for name in policy_b:
        if name not in policy_a:
            vb = policy_b[name]
            any_diff = True
            print(f"  {name}: (new in B)")
            print(f"    B: applicable={vb.applicable}, passed={vb.passed}, delta={vb.score_delta:+.1f}")

    if not any_diff:
        print("  (none)")

    # Verdict
    print()
    if winner_a.name != winner_b.name:
        print("RESULT: Identity resolution CHANGED the winning plan.")
        print("The environment makes a different (better) decision when it knows")
        print("items are from the same person across adapters.")
    elif result_b.total_score > result_a.total_score:
        print("RESULT: Same winner, but identity resolution changed the SCORE.")
        print("Cross-context awareness affected policy evaluation.")
    else:
        print("RESULT: No difference. Identity resolution did not affect this scenario.")


def print_result(label: str, plan, result: SimulationResult) -> None:
    print(f"Winner ({label}): {plan.name}")
    print(f"Score: {result.total_score:.1f}")
    print()
    print("Actions:")
    for action in plan.actions:
        print(f"  - {action.kind} → {action.target_id}")
    print()
    print("Verifiers:")
    for v in result.verifier_results:
        if not v.applicable:
            status = "N/A"
        else:
            status = "PASS" if v.passed else "FAIL"
        print(f"  [{status}] {v.name} ({v.score_delta:+.1f}): {v.message}")
    print()


if __name__ == "__main__":
    run_comparison()
