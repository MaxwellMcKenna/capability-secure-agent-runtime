"""
Generate a visual diff/review HTML page from the CRM and GitHub pipelines.

This is the "diff is a trust primitive" claim made tangible: every proposed
plan is rendered as a reviewable card showing what the environment wants to
do, why, and what policies it passed or failed. A human can review and
approve/reject each plan before any real commit happens.

Usage:
    PYTHONPATH=src python3 generate_review.py
    open data/review.html
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path

from agent_environment_lab.crm_db import init_db
from agent_environment_lab.crm_adapter import mirror_crm_state
from agent_environment_lab.github_adapter import mirror_github_issues, describe_commit
from agent_environment_lab.planner import generate_candidate_plans
from agent_environment_lab.simulator import simulate_plan
from agent_environment_lab.baselines import direct_action_baseline

OUTPUT_PATH = Path(__file__).parent / "data" / "review.html"


def plan_items(entities, source_label):
    items = []
    for entity in entities:
        if not entity.attrs.get("incoming"):
            continue
        try:
            plans = generate_candidate_plans([entity])
        except ValueError:
            continue

        scored = [(p, simulate_plan([entity], p)) for p in plans]
        scored.sort(key=lambda x: (-x[1].total_score, len(x[0].actions)))
        winner_plan, winner_result = scored[0]

        baseline = direct_action_baseline([entity])
        baseline_result = simulate_plan([entity], baseline)

        items.append({
            "source": source_label,
            "entity_id": entity.entity_id,
            "entity_type": entity.entity_type,
            "subject": entity.attrs.get("subject", ""),
            "from": entity.attrs.get("from", "unknown"),
            "priority": entity.attrs.get("priority", "normal"),
            "labels": entity.attrs.get("labels", []),
            "github_url": entity.attrs.get("github_url", ""),
            "plan_name": winner_plan.name,
            "plan_score": winner_result.total_score,
            "baseline_score": baseline_result.total_score,
            "gap": winner_result.total_score - baseline_result.total_score,
            "actions": describe_commit(winner_plan.actions),
            "verifiers": [
                {
                    "name": v.name,
                    "passed": v.passed,
                    "applicable": v.applicable,
                    "delta": v.score_delta,
                    "message": v.message,
                }
                for v in winner_result.verifier_results
            ],
            "plan_count": len(plans),
        })
    return items


def render_html(items):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    cards = ""
    for item in items:
        priority_color = {"high": "#e74c3c", "medium": "#f39c12", "normal": "#3498db", "low": "#95a5a6"}
        p_color = priority_color.get(item["priority"], "#95a5a6")

        source_badge = f'<span class="badge source">{html.escape(item["source"])}</span>'
        type_badge = f'<span class="badge type">{html.escape(item["entity_type"])}</span>'
        priority_badge = f'<span class="badge" style="background:{p_color}">{html.escape(item["priority"])}</span>'

        label_badges = ""
        for label in item.get("labels", [])[:4]:
            label_badges += f'<span class="badge label">{html.escape(label)}</span> '

        actions_html = ""
        for action in item["actions"]:
            actions_html += f'<div class="action-item">&#9654; {html.escape(action)}</div>\n'

        verifiers_html = ""
        for v in item["verifiers"]:
            if not v["applicable"]:
                continue
            icon = "&#10003;" if v["passed"] else "&#10007;"
            cls = "pass" if v["passed"] else "fail"
            verifiers_html += f'<div class="verifier {cls}">{icon} {html.escape(v["name"])} <span class="delta">({v["delta"]:+.1f})</span></div>\n'

        link = ""
        if item.get("github_url"):
            link = f' <a href="{html.escape(item["github_url"])}" target="_blank" class="gh-link">&#8599; GitHub</a>'

        score_class = "score-good" if item["plan_score"] >= 20 else "score-ok" if item["plan_score"] >= 10 else "score-low"

        cards += f"""
        <div class="card">
            <div class="card-header">
                <div class="badges">{source_badge} {type_badge} {priority_badge} {label_badges}</div>
                <div class="score {score_class}">{item['plan_score']:.0f}</div>
            </div>
            <div class="card-title">{html.escape(item['subject'][:80])}{link}</div>
            <div class="card-meta">from: {html.escape(item['from'])} &middot; {item['plan_count']} plans evaluated &middot; baseline: {item['baseline_score']:.1f} &middot; gap: {item['gap']:+.1f}</div>

            <div class="section-label">PROPOSED ACTIONS</div>
            <div class="actions">{actions_html}</div>

            <div class="section-label">POLICY CHECKS</div>
            <div class="verifiers">{verifiers_html}</div>

            <div class="card-actions">
                <button class="btn approve" onclick="this.textContent='&#10003; Approved'; this.disabled=true; this.classList.add('done')">Approve</button>
                <button class="btn reject" onclick="this.textContent='&#10007; Rejected'; this.disabled=true; this.classList.add('done')">Reject</button>
                <button class="btn edit">Edit plan</button>
            </div>
        </div>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent Environment — Plan Review</title>
<style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; background: #0d1117; color: #c9d1d9; padding: 24px; }}
    h1 {{ color: #58a6ff; font-size: 22px; margin-bottom: 4px; }}
    .subtitle {{ color: #8b949e; font-size: 13px; margin-bottom: 24px; }}
    .cards {{ display: flex; flex-direction: column; gap: 16px; max-width: 800px; }}
    .card {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 20px; }}
    .card-header {{ display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 8px; }}
    .badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .badge {{ font-size: 11px; padding: 2px 8px; border-radius: 12px; color: white; background: #30363d; }}
    .badge.source {{ background: #1f6feb; }}
    .badge.type {{ background: #388bfd40; color: #58a6ff; border: 1px solid #388bfd; }}
    .badge.label {{ background: #21262d; color: #8b949e; border: 1px solid #30363d; }}
    .score {{ font-size: 28px; font-weight: 700; font-variant-numeric: tabular-nums; }}
    .score-good {{ color: #3fb950; }}
    .score-ok {{ color: #d29922; }}
    .score-low {{ color: #f85149; }}
    .card-title {{ font-size: 16px; font-weight: 600; color: #e6edf3; margin-bottom: 4px; }}
    .card-meta {{ font-size: 12px; color: #8b949e; margin-bottom: 16px; }}
    .gh-link {{ color: #58a6ff; text-decoration: none; font-size: 13px; }}
    .section-label {{ font-size: 10px; text-transform: uppercase; letter-spacing: 1px; color: #8b949e; margin: 12px 0 6px; }}
    .actions {{ margin-bottom: 8px; }}
    .action-item {{ font-size: 13px; padding: 4px 0; color: #b1bac4; font-family: 'SF Mono', 'Fira Code', monospace; }}
    .verifiers {{ margin-bottom: 16px; }}
    .verifier {{ font-size: 12px; padding: 2px 0; }}
    .verifier.pass {{ color: #3fb950; }}
    .verifier.fail {{ color: #f85149; }}
    .delta {{ color: #8b949e; }}
    .card-actions {{ display: flex; gap: 8px; }}
    .btn {{ padding: 6px 16px; border-radius: 6px; border: 1px solid #30363d; font-size: 13px; cursor: pointer; transition: all 0.15s; }}
    .btn.approve {{ background: #238636; color: white; border-color: #2ea043; }}
    .btn.approve:hover {{ background: #2ea043; }}
    .btn.reject {{ background: #21262d; color: #f85149; border-color: #f8514933; }}
    .btn.reject:hover {{ background: #da3633; color: white; }}
    .btn.edit {{ background: #21262d; color: #8b949e; }}
    .btn.edit:hover {{ background: #30363d; }}
    .btn.done {{ opacity: 0.6; cursor: default; }}
    .summary {{ background: #161b22; border: 1px solid #30363d; border-radius: 8px; padding: 16px 20px; margin-bottom: 24px; max-width: 800px; }}
    .summary-row {{ display: flex; justify-content: space-between; font-size: 14px; padding: 2px 0; }}
    .summary-label {{ color: #8b949e; }}
    .summary-value {{ color: #e6edf3; font-weight: 600; }}
</style>
</head>
<body>
<h1>Agent Environment — Plan Review</h1>
<div class="subtitle">Generated {now} &middot; {len(items)} work items &middot; read-only mode</div>

<div class="summary">
    <div class="summary-row"><span class="summary-label">Total items</span><span class="summary-value">{len(items)}</span></div>
    <div class="summary-row"><span class="summary-label">High priority</span><span class="summary-value">{sum(1 for i in items if i['priority'] == 'high')}</span></div>
    <div class="summary-row"><span class="summary-label">Average plan score</span><span class="summary-value">{sum(i['plan_score'] for i in items) / len(items):.1f}</span></div>
    <div class="summary-row"><span class="summary-label">Average gap vs baseline</span><span class="summary-value">{sum(i['gap'] for i in items) / len(items):+.1f}</span></div>
</div>

<div class="cards">
{cards}
</div>
</body>
</html>"""


def main():
    # Gather data from both adapters
    print("Running CRM pipeline...")
    conn = init_db()
    crm_entities = mirror_crm_state(conn)
    conn.close()

    print("Fetching GitHub issues...")
    gh_entities = mirror_github_issues("anthropics/claude-code", limit=8)

    print("Planning...")
    items = []
    items.extend(plan_items(crm_entities, "CRM"))
    items.extend(plan_items(gh_entities, "GitHub"))

    # Sort: high priority first, then by score descending
    priority_order = {"high": 0, "medium": 1, "normal": 2, "low": 3}
    items.sort(key=lambda x: (priority_order.get(x["priority"], 9), -x["plan_score"]))

    print(f"Generating review page for {len(items)} work items...")
    html_content = render_html(items)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(html_content)
    print(f"Written to {OUTPUT_PATH}")
    print(f"Open in browser: file://{OUTPUT_PATH}")


if __name__ == "__main__":
    main()
