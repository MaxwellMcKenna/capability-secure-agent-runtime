"""
GitHub Issues triage pipeline (READ-ONLY).

Fetches real open issues from a public GitHub repo, mirrors them into
canonical entities, runs the planner and policy scorer, and reports
what the environment WOULD do if it had write access.

No writes to GitHub. No auth needed. Safe to run against any public repo.

Usage:
    PYTHONPATH=src python3 run_github_pipeline.py
    PYTHONPATH=src python3 run_github_pipeline.py --repo facebook/react --limit 5
"""
from __future__ import annotations

import argparse

from agent_environment_lab.github_adapter import mirror_github_issues, describe_commit
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.simulator import simulate_plan
from agent_environment_lab.baselines import direct_action_baseline


def run(repo: str, limit: int) -> int:
    print(f"Fetching {limit} most recent open issues from {repo}...")
    print()

    entities = mirror_github_issues(repo, limit=limit)
    if not entities:
        print("No issues found (or all are pull requests).")
        return 1

    incoming = [e for e in entities if e.attrs.get("incoming")]
    already_triaged = [e for e in entities if e.attrs.get("triaged")]

    print(f"Mirrored {len(entities)} issues ({len(incoming)} untriaged, {len(already_triaged)} already triaged):")
    print()
    for entity in entities:
        labels = ", ".join(entity.attrs.get("labels", [])[:3]) or "no labels"
        triaged = " [TRIAGED]" if entity.attrs.get("triaged") else ""
        bounces = " [BOUNCES]" if entity.attrs.get("email_bounces") else ""
        bug = " [BUG]" if entity.attrs.get("is_bug") else ""
        print(f"  {entity.entity_id:<10s} {entity.attrs['priority']:<8s} {entity.attrs['from']:<25s} {entity.attrs['subject'][:55]}{triaged}{bug}{bounces}")
        print(f"             {labels}  ({entity.attrs.get('comment_count', 0)} comments)")
    print()

    if not incoming:
        print("All issues are already triaged. Nothing for the planner to do.")
        return 0

    print("=" * 100)
    print(f"Planning triage for {len(incoming)} untriaged issues")
    print("=" * 100)
    print()

    for entity in incoming:
        item_entities = [entity]

        try:
            plans = generate_candidate_plans(item_entities)
        except ValueError:
            print(f"  {entity.entity_id}: No planner templates matched. Skipping.")
            print()
            continue

        scored = [(p, simulate_plan(item_entities, p)) for p in plans]
        scored.sort(key=lambda x: (-x[1].total_score, len(x[0].actions)))

        baseline = direct_action_baseline(item_entities)
        baseline_result = simulate_plan(item_entities, baseline)

        winner_plan, winner_result = scored[0]

        print(f"  {entity.entity_id}: {entity.attrs['subject'][:65]}")
        print(f"    from: {entity.attrs['from']}  priority: {entity.attrs['priority']}  comments: {entity.attrs.get('comment_count', 0)}")
        print(f"    baseline:  {baseline.name[:55]:<55s} {baseline_result.total_score:>6.1f}")
        print(f"    winner:    {winner_plan.name[:55]:<55s} {winner_result.total_score:>6.1f}")
        print(f"    gap:       {winner_result.total_score - baseline_result.total_score:+.1f}")
        print()
        print(f"    Proposed actions (READ-ONLY — not committed):")
        for desc in describe_commit(winner_plan.actions):
            print(f"      {desc}")
        print()

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="GitHub Issues triage pipeline (read-only)")
    parser.add_argument("--repo", default="anthropics/claude-code", help="owner/repo to fetch from")
    parser.add_argument("--limit", type=int, default=10, help="max issues to fetch")
    args = parser.parse_args()
    return run(repo=args.repo, limit=args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
