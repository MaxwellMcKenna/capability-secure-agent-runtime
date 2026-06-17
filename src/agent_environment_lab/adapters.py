"""
Adapter protocol for the persistent runtime.

Each adapter knows how to poll an external system and return canonical
Entity objects. The runtime calls poll() on a schedule, diffs the result
against known state, and feeds deltas into the planning pipeline.

Adapters can also contribute action definitions and policy rules,
making the system extensible: new adapters bring new capabilities
without changing the core framework.
"""
from __future__ import annotations

from typing import Any, Protocol, TYPE_CHECKING

from agent_environment_lab.models import Action, Entity

if TYPE_CHECKING:
    from agent_environment_lab.action_def import ActionDefinition


class Adapter(Protocol):
    """Interface for a pollable data source that can contribute capabilities."""

    name: str

    def poll(self) -> list[Entity]:
        """Return current entities from the external system."""
        ...

    def commit(self, actions: list[Action]) -> list[str]:
        """Write approved actions back. Returns list of commit descriptions."""
        ...

    def action_definitions(self) -> list["ActionDefinition"]:
        """Return action definitions this adapter contributes. Default: none."""
        return []

    def policy_rules(self) -> list[tuple[Any, Any]]:
        """Return (PolicyRule, evaluator) pairs this adapter contributes. Default: none."""
        return []


class CRMAdapter:
    """Wraps the existing CRM mirror/commit functions for polling."""

    name = "crm"

    def __init__(self, db_path: str | None = None) -> None:
        from agent_environment_lab.crm_db import get_connection, create_schema, DB_PATH
        from pathlib import Path

        path = Path(db_path) if db_path else DB_PATH
        self._conn = get_connection(path)
        create_schema(self._conn)

    def poll(self) -> list[Entity]:
        from agent_environment_lab.crm_adapter import mirror_crm_state
        return mirror_crm_state(self._conn)

    def commit(self, actions: list[Action]) -> list[str]:
        from agent_environment_lab.crm_adapter import commit_plan_to_crm
        return commit_plan_to_crm(self._conn, actions)

    def action_definitions(self) -> list["ActionDefinition"]:
        from agent_environment_lab.domains.triage import triage_definitions
        return triage_definitions()

    def policy_rules(self) -> list[tuple[Any, Any]]:
        from agent_environment_lab.domains.triage.policies import triage_policies
        return triage_policies()


class GitHubAdapter:
    """Wraps the existing GitHub mirror for polling. Read-only."""

    name = "github"

    def __init__(self, repo: str, limit: int = 10) -> None:
        self._repo = repo
        self._limit = limit

    def poll(self) -> list[Entity]:
        from agent_environment_lab.github_adapter import mirror_github_issues
        return mirror_github_issues(self._repo, limit=self._limit)

    def commit(self, actions: list[Action]) -> list[str]:
        from agent_environment_lab.github_adapter import describe_commit
        return describe_commit(actions)


class SalesPipelineAdapter:
    """Polls CRM deals as deal entities for the sales pipeline domain."""

    name = "sales"

    def __init__(self, db_path: str | None = None) -> None:
        from agent_environment_lab.crm_db import get_connection, create_schema, DB_PATH
        from pathlib import Path

        path = Path(db_path) if db_path else DB_PATH
        self._conn = get_connection(path)
        create_schema(self._conn)

    def poll(self) -> list[Entity]:
        from agent_environment_lab.crm_db import fetch_stale_deals
        deals = fetch_stale_deals(self._conn, min_days=0)  # all active deals
        entities: list[Entity] = []
        for deal in deals:
            entities.append(Entity(
                entity_id=deal["id"],
                entity_type="deal",
                attrs={
                    "incoming": True,  # makes the planner consider them
                    "deal_stage": deal["stage"],
                    "deal_value": deal["value"],
                    "days_stale": deal["days_stale"],
                    "next_action": deal["next_action"],
                    "contact_name": deal["contact_name"],
                    "contact_email": deal["contact_email"],
                    "from": deal["contact_email"],
                    "company": deal["company"],
                    "subject": deal["title"],
                    "email_bounces": not deal["email_valid"],
                    "triaged": False,
                },
            ))
        return entities

    def commit(self, actions: list[Action]) -> list[str]:
        from agent_environment_lab.crm_db import record_activity
        committed: list[str] = []
        for action in actions:
            tid = action.target_id or ""
            if action.kind == "advance_deal":
                to_stage = action.params.get("to_stage", "?")
                record_activity(self._conn, "deal", tid, "stage_advanced", f"→ {to_stage}")
                committed.append(f"advanced:{tid}→{to_stage}")
            elif action.kind == "schedule_followup":
                reason = action.params.get("reason", "")
                record_activity(self._conn, "deal", tid, "followup_scheduled", reason)
                committed.append(f"followup:{tid}")
            elif action.kind == "flag_at_risk":
                reason = action.params.get("reason", "")
                record_activity(self._conn, "deal", tid, "flagged_at_risk", reason)
                committed.append(f"flagged:{tid}")
            elif action.kind == "draft_proposal":
                record_activity(self._conn, "deal", tid, "proposal_drafted")
                committed.append(f"proposal:{tid}")
            elif action.kind == "log_touchpoint":
                action_taken = action.params.get("action_taken", "")
                record_activity(self._conn, "deal", tid, "touchpoint_logged", action_taken)
                committed.append(f"touchpoint:{tid}")
            else:
                committed.append(f"{action.kind}:{tid}")
        self._conn.commit()
        return committed

    def action_definitions(self) -> list["ActionDefinition"]:
        from agent_environment_lab.domains.sales import sales_definitions
        return sales_definitions()

    def policy_rules(self) -> list[tuple[Any, Any]]:
        from agent_environment_lab.domains.sales.policies import sales_policies
        return sales_policies()


class GmailPollingAdapter:
    """Wraps the Gmail adapter for the runtime polling interface."""

    name = "gmail"

    def __init__(self, token_path: str | None = None, query: str = "is:unread in:inbox", max_results: int = 15) -> None:
        from agent_environment_lab.gmail_adapter import GmailAdapter as _GA
        from pathlib import Path
        self._inner = _GA(Path(token_path) if token_path else None, query, max_results)

    def poll(self) -> list[Entity]:
        return self._inner.poll()

    def commit(self, actions: list[Action]) -> list[str]:
        return self._inner.commit(actions)


class CalendarPollingAdapter:
    """Wraps the Calendar adapter for the runtime polling interface."""

    name = "calendar"

    def __init__(self, token_path: str | None = None, hours_ahead: int = 48) -> None:
        from agent_environment_lab.calendar_adapter import CalendarAdapter as _CA
        from pathlib import Path
        self._inner = _CA(Path(token_path) if token_path else None, hours_ahead=hours_ahead)

    def poll(self) -> list[Entity]:
        return self._inner.poll()

    def commit(self, actions: list[Action]) -> list[str]:
        return self._inner.commit(actions)


class FixtureAdapter:
    """Static entities for testing. Always returns the same snapshot."""

    name = "fixture"

    def __init__(self, entities: list[Entity]) -> None:
        self._entities = entities

    def poll(self) -> list[Entity]:
        return list(self._entities)

    def commit(self, actions: list[Action]) -> list[str]:
        return [f"fixture:{a.kind}:{a.target_id}" for a in actions]
