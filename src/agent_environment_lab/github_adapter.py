"""
GitHub Issues adapter: REST API → canonical Entity objects.

Fetches open issues from a public repo, normalizes them into the same
Entity objects the planner already knows how to handle. No new action
types needed — the canonical actions (mark_triaged, create_task,
draft_reply, add_internal_note, request_approval) map naturally to
GitHub operations:

    mark_triaged     → add "triaged" label
    create_task      → create follow-up issue
    draft_reply      → prepare comment (not posted)
    send_reply       → post comment
    add_internal_note → internal-only comment
    request_approval  → add "needs-review" label

This adapter is READ-ONLY by default. The commit step is stubbed but
not wired to real GitHub writes (we don't spam repos we don't own).

Usage:
    from agent_environment_lab.github_adapter import mirror_github_issues
    entities = mirror_github_issues("anthropics/claude-code", limit=10)
"""
from __future__ import annotations

import json
import urllib.request
from typing import Any

from agent_environment_lab.models import Action, Entity


def fetch_issues(
    repo: str,
    limit: int = 10,
    state: str = "open",
) -> list[dict[str, Any]]:
    """Fetch issues from GitHub REST API. No auth needed for public repos."""
    url = (
        f"https://api.github.com/repos/{repo}/issues"
        f"?state={state}&per_page={limit}&sort=created&direction=desc"
    )
    req = urllib.request.Request(url, headers={
        "User-Agent": "agent-environment-lab",
        "Accept": "application/vnd.github.v3+json",
    })
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def mirror_github_issues(
    repo: str,
    limit: int = 10,
) -> list[Entity]:
    """
    Fetch GitHub issues and normalize into canonical Entity objects.

    This is the adapter's MIRROR step: raw API response → typed entities
    with stable IDs and meaningful attributes.
    """
    raw_issues = fetch_issues(repo, limit=limit)
    entities: list[Entity] = []

    for issue in raw_issues:
        # Skip pull requests (GitHub API returns PRs in the issues endpoint)
        if "pull_request" in issue:
            continue

        labels = [label["name"] for label in issue.get("labels", [])]
        assignees = [a["login"] for a in issue.get("assignees", [])]

        is_bug = any(l.lower() in ("bug", "type: bug", "kind/bug") for l in labels)
        is_feature = any(l.lower() in ("enhancement", "feature", "feature request", "type: feature") for l in labels)
        is_triaged = any(l.lower() in ("triaged", "triage", "confirmed") for l in labels)
        has_priority_label = any("priority" in l.lower() or "p0" in l.lower() or "p1" in l.lower() for l in labels)

        # Determine entity type based on labels/content
        if is_bug:
            entity_type = "support_request"
        else:
            entity_type = "email"

        # Determine priority heuristically
        if has_priority_label or "urgent" in (issue.get("title") or "").lower():
            priority = "high"
        elif is_bug:
            priority = "high"
        elif issue.get("comments", 0) > 10:
            priority = "high"
        else:
            priority = "normal"

        entities.append(Entity(
            entity_id=f"gh_{issue['number']}",
            entity_type=entity_type,
            attrs={
                "incoming": not is_triaged,
                "from": issue["user"]["login"],
                "requester": issue["user"]["login"],
                "subject": issue["title"],
                "priority": priority,
                "triaged": is_triaged,
                "github_number": issue["number"],
                "github_repo": repo,
                "github_url": issue["html_url"],
                "labels": labels,
                "assignees": assignees,
                "comment_count": issue.get("comments", 0),
                "is_bug": is_bug,
                "is_feature": is_feature,
                "body_preview": (issue.get("body") or "")[:200],
                "created_at": issue.get("created_at", ""),
            },
        ))

    return entities


def describe_commit(actions: list[Action]) -> list[str]:
    """
    Translate canonical actions into human-readable GitHub operation descriptions.
    This is what WOULD happen if we committed. Read-only for now.
    """
    descriptions: list[str] = []
    for action in actions:
        if action.kind == "mark_triaged":
            descriptions.append(f"Would add label 'triaged' to #{action.target_id}")
        elif action.kind == "create_task":
            title = action.params.get("title", "Follow-up")
            descriptions.append(f"Would create linked issue: '{title}'")
        elif action.kind == "draft_reply":
            descriptions.append(f"Would draft comment (tone: {action.params.get('tone', 'professional')})")
        elif action.kind == "send_reply":
            descriptions.append(f"Would post comment on #{action.target_id}")
        elif action.kind == "add_internal_note":
            descriptions.append(f"Would add internal note: {action.params.get('summary', '')[:60]}")
        elif action.kind == "request_approval":
            descriptions.append(f"Would add label 'needs-review' to #{action.target_id}")
        else:
            descriptions.append(f"Would {action.kind} on #{action.target_id}")
    return descriptions
