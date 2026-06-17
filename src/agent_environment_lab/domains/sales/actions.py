"""
Sales pipeline action definitions.

Actions:
  advance_deal      — move a deal to the next pipeline stage
  schedule_followup — create a follow-up task with a deadline
  flag_at_risk      — mark a stale or troubled deal as at-risk
  draft_proposal    — prepare a proposal document for review
  log_touchpoint    — record a customer interaction

These are structurally different from triage actions:
  - They operate on deal entities, not incoming work items
  - They model progression (stages), not resolution (triage)
  - Their policies care about pipeline hygiene, not response paths
"""
from __future__ import annotations

from agent_environment_lab.action_def import ActionDefinition
from agent_environment_lab.models import Action, Entity


# --- Pipeline stages in order ---

STAGES = [
    "prospecting",
    "qualification",
    "proposal_sent",
    "negotiation",
    "closed_won",
    "closed_lost",
]

STAGE_ORDER = {stage: i for i, stage in enumerate(STAGES)}


def _is_deal(entity: Entity) -> bool:
    return entity.entity_type == "deal" and entity.attrs.get("deal_stage") is not None


def _is_active_deal(entity: Entity) -> bool:
    return _is_deal(entity) and entity.attrs.get("deal_stage") not in ("closed_won", "closed_lost")


def _next_stage(current: str) -> str | None:
    idx = STAGE_ORDER.get(current)
    if idx is None or idx >= len(STAGES) - 2:  # can't advance past negotiation automatically
        return None
    return STAGES[idx + 1]


def _has_artifact(state, source_id: str, entity_type: str) -> bool:
    return any(
        e.entity_type == entity_type and e.attrs.get("source_id") == source_id
        for e in state.entities.values()
    )


def _next_id(state, prefix: str, source_id: str) -> str:
    scoped = f"{prefix}_{source_id}_"
    count = sum(1 for eid in state.entities if eid.startswith(scoped))
    return f"{scoped}{count + 1:02d}"


# --- advance_deal ---

def _advance_deal_schema(state, entity: Entity) -> list[Action]:
    if not _is_active_deal(entity):
        return []
    current = entity.attrs.get("deal_stage", "")
    target = _next_stage(current)
    if target is None:
        return []
    # Don't advance if already advanced this cycle
    if _has_artifact(state, entity.entity_id, "stage_advance"):
        return []
    return [Action(
        kind="advance_deal", target_id=entity.entity_id,
        params={
            "advance_id": _next_id(state, "advance", entity.entity_id),
            "from_stage": current,
            "to_stage": target,
        },
    )]


def _advance_deal_effect(state, action: Action) -> None:
    entity = state.entities.get(action.target_id)
    if entity:
        entity.attrs["deal_stage"] = action.params["to_stage"]
    advance_id = action.params["advance_id"]
    state.entities[advance_id] = Entity(
        entity_id=advance_id, entity_type="stage_advance",
        attrs={
            "source_id": action.target_id,
            "from_stage": action.params["from_stage"],
            "to_stage": action.params["to_stage"],
        },
    )
    state.events.append(f"deal_advanced:{action.target_id}:{action.params['to_stage']}")


# --- schedule_followup ---

def _schedule_followup_schema(state, entity: Entity) -> list[Action]:
    if not _is_active_deal(entity):
        return []
    if _has_artifact(state, entity.entity_id, "followup_task"):
        return []
    days_stale = entity.attrs.get("days_stale", 0)
    if days_stale < 3:
        return []  # don't schedule followups for fresh deals
    urgency = "urgent" if days_stale > 14 else "standard"
    return [Action(
        kind="schedule_followup", target_id=entity.entity_id,
        params={
            "followup_id": _next_id(state, "followup", entity.entity_id),
            "urgency": urgency,
            "reason": f"Deal stale for {days_stale} days in {entity.attrs.get('deal_stage', '?')}",
        },
    )]


def _schedule_followup_effect(state, action: Action) -> None:
    followup_id = action.params["followup_id"]
    state.entities[followup_id] = Entity(
        entity_id=followup_id, entity_type="followup_task",
        attrs={
            "source_id": action.target_id,
            "urgency": action.params.get("urgency", "standard"),
            "reason": action.params.get("reason", ""),
            "status": "open",
        },
    )
    state.events.append(f"followup_scheduled:{followup_id}")


# --- flag_at_risk ---

def _flag_at_risk_schema(state, entity: Entity) -> list[Action]:
    if not _is_active_deal(entity):
        return []
    if entity.attrs.get("health") == "at_risk":
        return []  # already flagged
    if _has_artifact(state, entity.entity_id, "risk_flag"):
        return []
    days_stale = entity.attrs.get("days_stale", 0)
    value = entity.attrs.get("deal_value", 0)
    # Flag if stale and valuable
    if days_stale < 14 and value < 50000:
        return []
    reason = []
    if days_stale >= 14:
        reason.append(f"stale {days_stale}d")
    if value >= 100000:
        reason.append(f"high value ${value:,.0f}")
    return [Action(
        kind="flag_at_risk", target_id=entity.entity_id,
        params={
            "flag_id": _next_id(state, "risk", entity.entity_id),
            "reason": ", ".join(reason),
        },
    )]


def _flag_at_risk_effect(state, action: Action) -> None:
    entity = state.entities.get(action.target_id)
    if entity:
        entity.attrs["health"] = "at_risk"
    flag_id = action.params["flag_id"]
    state.entities[flag_id] = Entity(
        entity_id=flag_id, entity_type="risk_flag",
        attrs={
            "source_id": action.target_id,
            "reason": action.params.get("reason", ""),
        },
    )
    state.events.append(f"deal_flagged:{action.target_id}")


# --- draft_proposal ---

def _draft_proposal_schema(state, entity: Entity) -> list[Action]:
    if not _is_active_deal(entity):
        return []
    stage = entity.attrs.get("deal_stage", "")
    # Only draft proposals when in qualification or proposal_sent
    if stage not in ("qualification", "proposal_sent"):
        return []
    if _has_artifact(state, entity.entity_id, "proposal_draft"):
        return []
    return [Action(
        kind="draft_proposal", target_id=entity.entity_id,
        params={
            "proposal_id": _next_id(state, "proposal", entity.entity_id),
            "deal_value": entity.attrs.get("deal_value", 0),
            "company": entity.attrs.get("company", "Unknown"),
        },
    )]


def _draft_proposal_effect(state, action: Action) -> None:
    proposal_id = action.params["proposal_id"]
    state.entities[proposal_id] = Entity(
        entity_id=proposal_id, entity_type="proposal_draft",
        attrs={
            "source_id": action.target_id,
            "deal_value": action.params.get("deal_value", 0),
            "company": action.params.get("company", ""),
            "status": "draft",
            "ready_for_review": True,
        },
    )
    state.events.append(f"proposal_drafted:{proposal_id}")


# --- log_touchpoint ---

def _log_touchpoint_schema(state, entity: Entity) -> list[Action]:
    if not _is_active_deal(entity):
        return []
    if _has_artifact(state, entity.entity_id, "touchpoint"):
        return []
    next_action = entity.attrs.get("next_action")
    if not next_action:
        return []
    return [Action(
        kind="log_touchpoint", target_id=entity.entity_id,
        params={
            "touchpoint_id": _next_id(state, "touch", entity.entity_id),
            "action_taken": next_action,
        },
    )]


def _log_touchpoint_effect(state, action: Action) -> None:
    touchpoint_id = action.params["touchpoint_id"]
    state.entities[touchpoint_id] = Entity(
        entity_id=touchpoint_id, entity_type="touchpoint",
        attrs={
            "source_id": action.target_id,
            "action_taken": action.params.get("action_taken", ""),
        },
    )
    state.events.append(f"touchpoint_logged:{touchpoint_id}")


# --- Bundle ---

def sales_definitions() -> list[ActionDefinition]:
    """Return all sales pipeline action definitions."""
    return [
        ActionDefinition(
            kind="advance_deal",
            schema=_advance_deal_schema,
            effect=_advance_deal_effect,
            reversible=False,
            description="Move a deal to the next pipeline stage.",
        ),
        ActionDefinition(
            kind="schedule_followup",
            schema=_schedule_followup_schema,
            effect=_schedule_followup_effect,
            reversible=True,
            description="Schedule a follow-up task for a stale deal.",
        ),
        ActionDefinition(
            kind="flag_at_risk",
            schema=_flag_at_risk_schema,
            effect=_flag_at_risk_effect,
            reversible=True,
            description="Flag a deal as at-risk based on staleness or value.",
        ),
        ActionDefinition(
            kind="draft_proposal",
            schema=_draft_proposal_schema,
            effect=_draft_proposal_effect,
            reversible=True,
            description="Prepare a proposal document for review.",
        ),
        ActionDefinition(
            kind="log_touchpoint",
            schema=_log_touchpoint_schema,
            effect=_log_touchpoint_effect,
            reversible=True,
            description="Record a customer interaction.",
        ),
    ]
