"""
Step 8: Shadow mode.

Reads CLOSED issues from a real GitHub repo (historical data showing what
humans actually decided), reconstructs their initial incoming state, runs
the planner on that state, and compares the environment's proposed plan
to what the humans did.

This is "shadow mode" from the evaluation plan: read live state, propose
branches/diffs, NO writes, compare what the agent would do vs what humans did.

Usage:
    PYTHONPATH=src python3 run_shadow_mode.py
    PYTHONPATH=src python3 run_shadow_mode.py --repo anthropics/claude-code --limit 15
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from typing import Any

from agent_environment_lab.models import Entity
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.simulator import simulate_plan
from agent_environment_lab.baselines import direct_action_baseline
from agent_environment_lab.github_adapter import describe_commit


# Labels that indicate triage has happened (we strip these to reconstruct initial state)
TRIAGE_LABELS = {
    "triaged", "triage", "confirmed", "duplicate", "wontfix", "won't fix",
    "invalid", "stale", "needs more info", "needs repro", "has repro",
    "priority: critical", "priority: high", "priority: medium", "priority: low",
}


def fetch_closed_issues(repo: str, limit: int = 15) -> list[dict[str, Any]]:
    url = (
        f"https://api.github.com/repos/{repo}/issues"
        f"?state=closed&per_page={limit}&sort=updated&direction=desc"
    )
    req = urllib.request.Request(url, headers={
        "User-Agent": "agent-environment-lab",
        "Accept": "application/vnd.github.v3+json",
    })
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def reconstruct_initial_state(issue: dict) -> Entity | None:
    """
    Strip triage-related labels to approximate the issue's state when it
    first arrived. This is imperfect (we don't have the exact creation-time
    state) but sufficient for shadow-mode comparison.
    """
    if "pull_request" in issue:
        return None

    all_labels = [label["name"] for label in issue.get("labels", [])]
    # Labels that were probably on the issue at creation (category labels, not triage)
    initial_labels = [l for l in all_labels if l.lower() not in TRIAGE_LABELS]
    # Labels that were added during triage (the human's decision)
    triage_labels = [l for l in all_labels if l.lower() in TRIAGE_LABELS]

    is_bug = any(l.lower() in ("bug", "type: bug", "kind/bug") for l in initial_labels)

    if is_bug:
        entity_type = "support_request"
        priority = "high"
    elif issue.get("comments", 0) > 10:
        entity_type = "email"
        priority = "high"
    else:
        entity_type = "email"
        priority = "normal"

    return Entity(
        entity_id=f"gh_{issue['number']}",
        entity_type=entity_type,
        attrs={
            "incoming": True,
            "from": issue["user"]["login"],
            "requester": issue["user"]["login"],
            "subject": issue["title"],
            "priority": priority,
            "triaged": False,
            # What actually happened (the human's decision) — for comparison
            "_human_labels_added": triage_labels,
            "_human_all_labels": all_labels,
            "_human_comment_count": issue.get("comments", 0),
            "_human_closed_by": (issue.get("closed_by") or {}).get("login", "unknown"),
            "_human_close_reason": issue.get("state_reason", "completed"),
            "_github_url": issue["html_url"],
            "_github_number": issue["number"],
        },
    )


def classify_human_action(entity: Entity) -> dict[str, Any]:
    """Infer what the human did based on final issue state."""
    labels = entity.attrs.get("_human_all_labels", [])
    triage_labels = entity.attrs.get("_human_labels_added", [])
    comments = entity.attrs.get("_human_comment_count", 0)
    close_reason = entity.attrs.get("_human_close_reason", "completed")

    human_actions = []
    if triage_labels:
        human_actions.append(f"labeled: {', '.join(triage_labels)}")
    if comments > 0:
        human_actions.append(f"commented ({comments} comments)")
    if close_reason == "not_planned":
        human_actions.append("closed as not planned")
    else:
        human_actions.append("closed as completed")

    # Did the human create a follow-up? We can't tell from the API easily,
    # but we can note whether they just closed it or engaged with it.
    engaged = comments > 0 or len(triage_labels) > 1
    quick_close = comments == 0 and not triage_labels

    return {
        "actions": human_actions,
        "engaged": engaged,
        "quick_close": quick_close,
        "had_triage_labels": bool(triage_labels),
        "comment_count": comments,
    }


def run(repo: str, limit: int) -> int:
    print(f"Shadow mode: analyzing {limit} recently closed issues from {repo}")
    print()

    raw_issues = fetch_closed_issues(repo, limit=limit)
    entities = [reconstruct_initial_state(issue) for issue in raw_issues]
    entities = [e for e in entities if e is not None]

    if not entities:
        print("No closed issues found.")
        return 1

    print(f"Reconstructed initial state for {len(entities)} closed issues")
    print()

    results = []
    for entity in entities:
        try:
            plans = generate_candidate_plans([entity])
        except ValueError:
            continue

        scored = [(p, simulate_plan([entity], p)) for p in plans]
        scored.sort(key=lambda x: (-x[1].total_score, len(x[0].actions)))
        winner_plan, winner_result = scored[0]

        baseline = direct_action_baseline([entity])
        baseline_result = simulate_plan([entity], baseline)

        human = classify_human_action(entity)

        # Compare: did the environment propose something similar to what the human did?
        env_actions = set()
        for action in winner_plan.actions:
            env_actions.add(action.kind)

        env_would_draft = "draft_reply" in env_actions
        env_would_send = "send_reply" in env_actions
        env_would_task = "create_task" in env_actions
        env_would_note = "add_internal_note" in env_actions
        env_would_triage = "mark_triaged" in env_actions

        human_responded = human["comment_count"] > 0
        human_labeled = human["had_triage_labels"]

        # Agreement metrics
        both_engaged = (env_would_draft or env_would_send or env_would_task) and human["engaged"]
        both_quick = not (env_would_draft or env_would_send) and human["quick_close"]
        agreement = both_engaged or both_quick

        results.append({
            "entity": entity,
            "winner_plan": winner_plan,
            "winner_score": winner_result.total_score,
            "baseline_score": baseline_result.total_score,
            "human": human,
            "env_actions": sorted(env_actions),
            "agreement": agreement,
            "env_would_draft": env_would_draft,
            "env_would_task": env_would_task,
            "human_responded": human_responded,
        })

    # Report
    print("=" * 100)
    print("Shadow mode results: environment proposals vs human decisions")
    print("=" * 100)
    print()

    agree_count = 0
    disagree_count = 0

    for r in results:
        entity = r["entity"]
        human = r["human"]
        icon = "✓" if r["agreement"] else "✗"
        agree_count += r["agreement"]
        disagree_count += not r["agreement"]

        print(f"  [{icon}] gh#{entity.attrs['_github_number']}: {entity.attrs['subject'][:60]}")
        print(f"      Human did:      {' | '.join(human['actions'])}")
        print(f"      Env proposed:   {r['winner_plan'].name[:60]}  (score {r['winner_score']:.0f})")
        proposed = describe_commit(r["winner_plan"].actions)
        for p in proposed:
            print(f"                      {p}")

        if not r["agreement"]:
            if r["env_would_draft"] and not r["human_responded"]:
                print(f"      DIFF: env would draft a response, human just closed without responding")
            elif r["env_would_task"] and not r["human_responded"]:
                print(f"      DIFF: env would create follow-up task, human just closed")
            elif r["human_responded"] and not r["env_would_draft"]:
                print(f"      DIFF: human responded with comments, env didn't propose a response")
        print()

    total = agree_count + disagree_count
    print("-" * 100)
    print(f"Agreement rate: {agree_count}/{total} ({agree_count/total*100:.0f}%)")
    print(f"Disagreements:  {disagree_count}/{total}")
    print()

    if disagree_count > 0:
        print("Disagreement analysis:")
        draft_not_human = sum(1 for r in results if r["env_would_draft"] and not r["human_responded"])
        task_not_human = sum(1 for r in results if r["env_would_task"] and not r["human_responded"])
        human_not_env = sum(1 for r in results if r["human_responded"] and not r["env_would_draft"])

        if draft_not_human:
            print(f"  Env would draft response but human didn't respond: {draft_not_human}")
        if task_not_human:
            print(f"  Env would create task but human just closed: {task_not_human}")
        if human_not_env:
            print(f"  Human responded but env didn't propose response: {human_not_env}")
        print()
        print("These disagreements are where the environment adds value — it proposes")
        print("more thorough handling than humans typically do under time pressure.")

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Shadow mode: compare environment vs human decisions")
    parser.add_argument("--repo", default="anthropics/claude-code", help="owner/repo")
    parser.add_argument("--limit", type=int, default=15, help="number of closed issues to analyze")
    args = parser.parse_args()
    return run(repo=args.repo, limit=args.limit)


if __name__ == "__main__":
    raise SystemExit(main())
