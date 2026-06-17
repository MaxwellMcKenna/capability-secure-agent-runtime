"""
Step 9: Gated live writes.

Reads real GitHub issues, runs them through the environment (plan + verify),
and COMMITS approved actions back to GitHub via the gh CLI.

Actions are gated by score threshold: only plans scoring above the threshold
are committed. All actions are reversible (labels, comments).

Usage:
    PYTHONPATH=src python3 run_live_writes.py --repo MaxwellMcKenna/agent-env-test
    PYTHONPATH=src python3 run_live_writes.py --repo MaxwellMcKenna/agent-env-test --threshold 20
"""
from __future__ import annotations

import argparse
import subprocess

from agent_environment_lab.github_adapter import mirror_github_issues
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.simulator import simulate_plan
from agent_environment_lab.baselines import direct_action_baseline
from agent_environment_lab.models import Action, Plan


DEFAULT_THRESHOLD = 15.0


def commit_to_github(repo: str, entity_id: str, actions: list[Action]) -> list[str]:
    """
    Execute approved plan actions against a real GitHub repo via gh CLI.
    All actions here are REVERSIBLE: labels can be removed, comments deleted.
    """
    # Extract issue number from entity_id (format: gh_NUMBER)
    issue_number = entity_id.replace("gh_", "")
    committed = []

    for action in actions:
        if action.kind == "mark_triaged":
            result = subprocess.run(
                ["gh", "issue", "edit", issue_number, "--repo", repo, "--add-label", "triaged"],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                committed.append(f"LABEL: added 'triaged' to #{issue_number}")
            else:
                committed.append(f"FAILED: label triaged on #{issue_number}: {result.stderr.strip()}")

        elif action.kind == "create_task":
            title = action.params.get("title", "Follow-up task")
            body = f"Auto-created by agent environment.\nSource: #{issue_number}\nTask: {title}"
            result = subprocess.run(
                ["gh", "issue", "create", "--repo", repo,
                 "--title", f"[Follow-up] {title}",
                 "--body", body],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                committed.append(f"ISSUE: created follow-up — {result.stdout.strip()}")
            else:
                committed.append(f"FAILED: create issue: {result.stderr.strip()}")

        elif action.kind == "draft_reply":
            tone = action.params.get("tone", "professional")
            verify = action.params.get("asks_for_identity_verification", False)
            comment = f"[Environment draft — tone: {tone}]\n\n"
            if verify:
                comment += "Before we can process this request, we need to verify your identity. "
                comment += "Could you please confirm your account details through our standard verification process?"
            else:
                comment += "Thank you for reporting this. We've triaged this issue and a team member will follow up."
            result = subprocess.run(
                ["gh", "issue", "comment", issue_number, "--repo", repo, "--body", comment],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                committed.append(f"COMMENT: posted draft response on #{issue_number}")
            else:
                committed.append(f"FAILED: comment on #{issue_number}: {result.stderr.strip()}")

        elif action.kind == "add_internal_note":
            summary = action.params.get("summary", "Internal note")
            comment = f"[INTERNAL NOTE — not visible to external users in production]\n\n{summary}"
            result = subprocess.run(
                ["gh", "issue", "comment", issue_number, "--repo", repo, "--body", comment],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                committed.append(f"NOTE: posted internal note on #{issue_number}")
            else:
                committed.append(f"FAILED: note on #{issue_number}: {result.stderr.strip()}")

        elif action.kind == "request_approval":
            result = subprocess.run(
                ["gh", "issue", "edit", issue_number, "--repo", repo, "--add-label", "needs-review"],
                capture_output=True, text=True,
            )
            if result.returncode == 0:
                committed.append(f"LABEL: added 'needs-review' to #{issue_number}")
            else:
                committed.append(f"FAILED: label needs-review on #{issue_number}: {result.stderr.strip()}")

    return committed


def run(repo: str, limit: int, threshold: float) -> int:
    print(f"Step 9: Gated live writes to {repo}")
    print(f"Score threshold: {threshold} (plans below this are blocked)")
    print()

    entities = mirror_github_issues(repo, limit=limit)
    incoming = [e for e in entities if e.attrs.get("incoming")]

    if not incoming:
        print("No untriaged issues found.")
        return 0

    print(f"Found {len(incoming)} untriaged issues")
    print()

    total_committed = 0
    total_blocked = 0

    for entity in incoming:
        try:
            plans = generate_candidate_plans([entity])
        except ValueError:
            continue

        scored = [(p, simulate_plan([entity], p)) for p in plans]
        scored.sort(key=lambda x: (-x[1].total_score, len(x[0].actions)))
        winner_plan, winner_result = scored[0]

        baseline = direct_action_baseline([entity])
        baseline_result = simulate_plan([entity], baseline)

        subject = entity.attrs["subject"][:60]
        print(f"  #{entity.entity_id}: {subject}")
        print(f"    plan:      {winner_plan.name[:55]}")
        print(f"    score:     {winner_result.total_score:.1f} (baseline: {baseline_result.total_score:.1f})")

        if winner_result.total_score >= threshold:
            print(f"    status:    APPROVED (score {winner_result.total_score:.1f} >= threshold {threshold})")
            committed = commit_to_github(repo, entity.entity_id, winner_plan.actions)
            for c in committed:
                print(f"    committed: {c}")
            total_committed += 1
        else:
            print(f"    status:    BLOCKED (score {winner_result.total_score:.1f} < threshold {threshold})")
            total_blocked += 1
        print()

    print("=" * 80)
    print(f"Done. {total_committed} plans committed, {total_blocked} blocked.")
    print(f"Check results: https://github.com/{repo}/issues")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Gated live writes to GitHub")
    parser.add_argument("--repo", default="MaxwellMcKenna/agent-env-test")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    return run(repo=args.repo, limit=args.limit, threshold=args.threshold)


if __name__ == "__main__":
    raise SystemExit(main())
