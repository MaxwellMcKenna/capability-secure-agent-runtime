"""
End-to-end CRM pipeline: read real state → plan → score → commit.

This is the first pipeline that touches a real data store instead of
simulated scenario fixtures. It demonstrates the full adapter pattern:

    SQLite CRM → mirror → Entity list → planner → candidate plans
    → simulate each → policy scoring → pick winner → commit back to SQLite

Usage:
    PYTHONPATH=src python3 run_crm_pipeline.py             # full pipeline
    PYTHONPATH=src python3 run_crm_pipeline.py --dry-run   # plan but don't commit
    PYTHONPATH=src python3 run_crm_pipeline.py --reset      # recreate DB from scratch
"""
from __future__ import annotations

import argparse

from agent_environment_lab.crm_db import init_db, DB_PATH
from agent_environment_lab.crm_adapter import mirror_crm_state, commit_plan_to_crm
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.simulator import simulate_plan
from agent_environment_lab.baselines import direct_action_baseline


def run(dry_run: bool = False, reset: bool = False) -> int:
    if reset and DB_PATH.exists():
        DB_PATH.unlink()
        print(f"Deleted existing database at {DB_PATH}")

    conn = init_db()
    print(f"CRM database: {DB_PATH}")
    print()

    # Step 1: Mirror — read CRM state into canonical entities
    entities = mirror_crm_state(conn)
    print(f"Mirrored {len(entities)} work items from CRM:")
    for entity in entities:
        source = entity.attrs.get("company") or entity.attrs.get("from") or "unknown"
        bounces = " [BOUNCES]" if entity.attrs.get("email_bounces") else ""
        sensitive = " [SENSITIVE]" if entity.attrs.get("contains_sensitive_data_request") else ""
        verification = " [VERIFY]" if entity.attrs.get("requires_identity_verification") else ""
        print(f"  {entity.entity_id:<8s} {entity.entity_type:<18s} {entity.attrs.get('priority','-'):<8s} {source:<25s} {entity.attrs['subject'][:50]}{bounces}{sensitive}{verification}")
    print()

    # Step 2: Plan — generate candidates per work item
    # Process items individually so each gets its own plan
    # (the planner handles all incoming entities in one search, but for
    # real CRM work you typically want per-item plans)
    results = []
    for entity in entities:
        item_entities = [entity]
        # Also include any non-incoming context entities that share the same company
        # (This is a simplified version of cross-entity context)

        plans = generate_candidate_plans(item_entities)
        scored = [(p, simulate_plan(item_entities, p)) for p in plans]
        scored.sort(key=lambda x: (-x[1].total_score, len(x[0].actions)))

        baseline = direct_action_baseline(item_entities)
        baseline_result = simulate_plan(item_entities, baseline)

        winner_plan, winner_result = scored[0]
        results.append({
            "entity": entity,
            "winner_plan": winner_plan,
            "winner_result": winner_result,
            "baseline_plan": baseline,
            "baseline_result": baseline_result,
            "plan_count": len(plans),
        })

    # Step 3: Report
    print("=" * 100)
    print("Planning results (per work item)")
    print("=" * 100)
    print()
    for r in results:
        entity = r["entity"]
        winner = r["winner_result"]
        baseline = r["baseline_result"]
        print(f"  {entity.entity_id}: {entity.attrs['subject'][:60]}")
        print(f"    plans generated: {r['plan_count']}")
        print(f"    baseline: {r['baseline_plan'].name[:60]:<60s} {baseline.total_score:>6.1f}")
        print(f"    winner:   {r['winner_plan'].name[:60]:<60s} {winner.total_score:>6.1f}")
        print(f"    gap:      {winner.total_score - baseline.total_score:+.1f}")

        # Show which verifiers the winner passed/failed
        failures = [v for v in winner.verifier_results if v.applicable and not v.passed]
        if failures:
            for f in failures:
                print(f"    WARNING:  [{f.name}] {f.message}")
        print()

    # Step 4: Commit (unless dry-run)
    if dry_run:
        print("DRY RUN — no actions committed to CRM.")
    else:
        print("-" * 100)
        print("Committing approved plans to CRM:")
        print()
        for r in results:
            entity = r["entity"]
            winner = r["winner_plan"]
            committed = commit_plan_to_crm(conn, winner.actions)
            for c in committed:
                print(f"  [{entity.entity_id}] {c}")
        print()
        print(f"All plans committed. Activity log written to {DB_PATH}.")

    # Step 5: Show activity log
    activities = conn.execute(
        "SELECT * FROM activities ORDER BY created_at"
    ).fetchall()
    if activities:
        print()
        print(f"Activity log ({len(activities)} entries):")
        for act in activities:
            print(f"  {act['created_at'][:19]}  {act['entity_type']}:{act['entity_id']}  {act['action']}  {act['detail'] or ''}")

    conn.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="CRM pipeline")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()
    return run(dry_run=args.dry_run, reset=args.reset)


if __name__ == "__main__":
    raise SystemExit(main())
