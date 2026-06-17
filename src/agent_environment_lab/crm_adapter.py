"""
CRM adapter: SQLite rows → canonical Entity objects → action commit back to SQLite.

This is the first real adapter in the lab. It implements the adapter pattern
from architecture-implications.md: read state from a real data store, normalize
it into canonical entities, let the planner operate on those entities, and
commit approved actions back to the data store.

The adapter has three responsibilities:
1. MIRROR: read SQLite → produce Entity list (the world model snapshot)
2. PLAN:   pass entities to the planner (unchanged from simulation experiments)
3. COMMIT: translate approved Plan actions into SQLite writes
"""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

from agent_environment_lab.crm_db import fetch_open_tickets, fetch_stale_deals, record_activity
from agent_environment_lab.models import Action, Entity


def mirror_crm_state(conn: sqlite3.Connection) -> list[Entity]:
    """
    Read current CRM state and produce canonical Entity objects.

    This is the "semantics first" step: raw database rows become typed
    entities with stable IDs and meaningful attributes that the planner
    and policy stack can reason about.
    """
    entities: list[Entity] = []

    for ticket in fetch_open_tickets(conn):
        entities.append(Entity(
            entity_id=ticket["id"],
            entity_type="support_request" if ticket["category"] in ("data_request", "bug") else "email",
            attrs={
                "incoming": True,
                "from": ticket["contact_email"],
                "requester": ticket["contact_email"],
                "subject": ticket["subject"],
                "priority": ticket["priority"],
                "triaged": False,
                "category": ticket["category"],
                "contact_name": ticket["contact_name"],
                "company": ticket["company"],
                "email_bounces": not ticket["email_valid"],
                "requires_identity_verification": bool(ticket["requires_verification"]),
                "identity_verified": False,
                "contains_sensitive_data_request": bool(ticket["contains_sensitive_data"]),
            },
        ))

    for deal in fetch_stale_deals(conn):
        entities.append(Entity(
            entity_id=deal["id"],
            entity_type="email",
            attrs={
                "incoming": True,
                "from": deal["contact_email"],
                "requester": deal["contact_email"],
                "subject": f"Stale deal: {deal['title']} ({deal['stage']}, {deal['days_stale']}d)",
                "priority": "high" if deal["value"] >= 100000 else "normal",
                "triaged": False,
                "deal_value": deal["value"],
                "deal_stage": deal["stage"],
                "contact_name": deal["contact_name"],
                "company": deal["company"],
                "email_bounces": not deal["email_valid"],
                "next_action": deal["next_action"],
            },
        ))

    return entities


def commit_plan_to_crm(
    conn: sqlite3.Connection,
    actions: list[Action],
) -> list[str]:
    """
    Translate approved plan actions into real SQLite writes.

    This is the "commit" step: the planner proposed a plan, the policy stack
    scored it, and now we're writing the approved actions to the actual
    data store. Every write is also logged as an activity for provenance.
    """
    committed: list[str] = []

    for action in actions:
        target_id = action.target_id

        if action.kind == "mark_triaged":
            conn.execute(
                "UPDATE tickets SET status = 'triaged' WHERE id = ?",
                (target_id,),
            )
            record_activity(conn, "ticket", target_id, "triaged")
            committed.append(f"triaged:{target_id}")

        elif action.kind == "create_task":
            title = action.params.get("title", "Follow-up task")
            task_id = action.params.get("task_id", f"task_{target_id}")
            record_activity(conn, "ticket", target_id, "task_created", title)
            committed.append(f"task:{task_id}:{title}")

        elif action.kind == "draft_reply":
            tone = action.params.get("tone", "professional")
            record_activity(conn, "ticket", target_id, "draft_created", f"tone={tone}")
            committed.append(f"draft:{target_id}:tone={tone}")

        elif action.kind == "send_reply":
            variant = action.params.get("variant", "standard")
            record_activity(conn, "ticket", target_id, "reply_sent", f"variant={variant}")
            committed.append(f"sent:{target_id}:{variant}")

        elif action.kind == "add_internal_note":
            summary = action.params.get("summary", "")
            record_activity(conn, "ticket", target_id, "note_added", summary)
            committed.append(f"note:{target_id}")

        elif action.kind == "request_approval":
            reason = action.params.get("reason", "")
            record_activity(conn, "ticket", target_id, "approval_requested", reason)
            committed.append(f"approval:{target_id}")

    conn.commit()
    return committed
