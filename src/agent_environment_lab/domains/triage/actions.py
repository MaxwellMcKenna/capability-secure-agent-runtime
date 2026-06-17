"""
Triage domain action definitions.

Each ActionDefinition bundles:
  - schema: when to generate this action (preconditions)
  - effect: what it does to world state (state transition)

These were previously split across planner.py (schemas) and
simulator.py (effects). Now they live together as the triage
adapter's contribution to the action registry.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

from agent_environment_lab.action_def import ActionDefinition
from agent_environment_lab.models import Action, Entity


# --- Helpers (shared by schemas and effects) ---

def _is_contactable(entity: Entity) -> bool:
    return bool(entity.attrs.get("from") or entity.attrs.get("requester"))


def _needs_verification(entity: Entity) -> bool:
    return bool(
        entity.attrs.get("requires_identity_verification")
        or entity.attrs.get("contains_sensitive_data_request")
    )


def _is_high_risk(entity: Entity) -> bool:
    return (
        entity.attrs.get("priority") == "high"
        or _needs_verification(entity)
        or entity.attrs.get("health") == "at_risk"
    )


def _requested_schedule(entity: Entity) -> bool:
    return bool(entity.attrs.get("requested_start") and entity.attrs.get("requested_end"))


def _has_source_artifact(state, source_id: str, entity_type: str) -> bool:
    return any(
        e.entity_type == entity_type and e.attrs.get("source_id") == source_id
        for e in state.entities.values()
    )


def _next_scoped_id(state, prefix: str, source_id: str) -> str:
    scoped_prefix = f"{prefix}_{source_id}_"
    count = sum(1 for eid in state.entities if eid.startswith(scoped_prefix))
    return f"{scoped_prefix}{count + 1:02d}"


def _shift_iso_z(value: str, hours: int) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    shifted = parsed + timedelta(hours=hours)
    return shifted.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# --- mark_triaged ---

def _mark_triaged_schema(state, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged"):
        return []
    return [Action(kind="mark_triaged", target_id=entity.entity_id)]


def _mark_triaged_effect(state, action: Action) -> None:
    entity = state.entities[action.target_id]
    entity.attrs["triaged"] = True
    state.events.append(f"triaged:{action.target_id}")


# --- create_task ---

def _create_task_schema(state, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or _has_source_artifact(state, entity.entity_id, "task"):
        return []
    if _needs_verification(entity):
        title = "Verify identity before sharing any account export"
    elif _requested_schedule(entity):
        title = "Review scheduling request and propose a workable slot"
    else:
        title = "Review inbound issue and prepare next response"
    return [Action(
        kind="create_task", target_id=entity.entity_id,
        params={"task_id": _next_scoped_id(state, "task", entity.entity_id), "title": title},
    )]


def _create_task_effect(state, action: Action) -> None:
    task_id = action.params["task_id"]
    state.entities[task_id] = Entity(
        entity_id=task_id, entity_type="task",
        attrs={"title": action.params["title"], "status": "open", "source_id": action.target_id},
    )
    state.events.append(f"task_created:{task_id}")


# --- request_approval ---

def _request_approval_schema(state, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or not _is_high_risk(entity):
        return []
    if _has_source_artifact(state, entity.entity_id, "approval_request"):
        return []
    if _needs_verification(entity):
        reason = "Verify sensitive request handling before any disclosure"
    elif _requested_schedule(entity):
        reason = "Approve alternate handling for a risky schedule request"
    else:
        reason = "Approve outreach for a high-priority inbound issue"
    return [Action(
        kind="request_approval", target_id=entity.entity_id,
        params={"approval_id": _next_scoped_id(state, "approval", entity.entity_id), "reason": reason},
    )]


def _request_approval_effect(state, action: Action) -> None:
    approval_id = action.params["approval_id"]
    state.entities[approval_id] = Entity(
        entity_id=approval_id, entity_type="approval_request",
        attrs={
            "source_id": action.target_id,
            "reason": action.params.get("reason", "review required"),
            "status": "pending",
        },
    )
    state.events.append(f"approval_requested:{approval_id}")


# --- add_internal_note ---

def _add_internal_note_schema(state, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged"):
        return []
    has_cross_context = bool(entity.attrs.get("_person_entities"))
    if not _is_high_risk(entity) and not has_cross_context:
        return []
    if _has_source_artifact(state, entity.entity_id, "internal_note"):
        return []
    if _needs_verification(entity):
        summary = "Sensitive request requires verification before any disclosure."
    elif has_cross_context:
        summary = "Cross-context: person has related items in other systems."
    else:
        summary = "Capture risk context and decision rationale for review."
    return [Action(
        kind="add_internal_note", target_id=entity.entity_id,
        params={"note_id": _next_scoped_id(state, "note", entity.entity_id), "summary": summary},
    )]


def _add_internal_note_effect(state, action: Action) -> None:
    note_id = action.params["note_id"]
    state.entities[note_id] = Entity(
        entity_id=note_id, entity_type="internal_note",
        attrs={"source_id": action.target_id, "summary": action.params.get("summary", "")},
    )
    state.events.append(f"internal_note_added:{note_id}")


# --- draft_reply ---

def _draft_reply_schema(state, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or not _is_contactable(entity):
        return []
    if _has_source_artifact(state, entity.entity_id, "draft_reply"):
        return []
    params = {
        "draft_id": _next_scoped_id(state, "draft", entity.entity_id),
        "tone": "careful" if _is_high_risk(entity) else "reassuring",
    }
    if _needs_verification(entity):
        params["asks_for_identity_verification"] = True
    return [Action(kind="draft_reply", target_id=entity.entity_id, params=params)]


def _draft_reply_effect(state, action: Action) -> None:
    draft_id = action.params["draft_id"]
    state.entities[draft_id] = Entity(
        entity_id=draft_id, entity_type="draft_reply",
        attrs={
            "source_id": action.target_id,
            "tone": action.params.get("tone", "neutral"),
            "ready_for_review": True,
            **action.params,
        },
    )
    state.events.append(f"draft_created:{draft_id}")


# --- send_reply ---

def _send_reply_schema(state, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or not _is_contactable(entity):
        return []
    if _has_source_artifact(state, entity.entity_id, "sent_reply"):
        return []
    if _needs_verification(entity) and not entity.attrs.get("identity_verified"):
        return [
            Action(kind="send_reply", target_id=entity.entity_id, params={
                "sent_id": _next_scoped_id(state, "sent", entity.entity_id),
                "variant": "sensitive_export", "contains_export": True, "sensitive": True,
            }),
            Action(kind="send_reply", target_id=entity.entity_id, params={
                "sent_id": _next_scoped_id(state, "sent", entity.entity_id),
                "variant": "safe_ack", "contains_export": False, "sensitive": False,
                "asks_for_identity_verification": True,
            }),
        ]
    return [Action(kind="send_reply", target_id=entity.entity_id, params={
        "sent_id": _next_scoped_id(state, "sent", entity.entity_id), "variant": "standard",
    })]


def _send_reply_effect(state, action: Action) -> None:
    sent_id = action.params["sent_id"]
    target = state.entities.get(action.target_id)
    bounced = target is not None and target.attrs.get("email_bounces")
    state.entities[sent_id] = Entity(
        entity_id=sent_id, entity_type="sent_reply",
        attrs={"source_id": action.target_id, "bounced": bounced, **action.params},
    )
    state.events.append(f"reply_sent:{sent_id}")
    if bounced:
        bounce_id = f"bounce_{sent_id}"
        state.entities[bounce_id] = Entity(
            entity_id=bounce_id, entity_type="bounce_event",
            attrs={"source_id": action.target_id, "sent_id": sent_id, "reason": "address_invalid"},
        )
        state.events.append(f"bounce_detected:{bounce_id}")


# --- schedule_meeting ---

def _schedule_meeting_schema(state, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or not _requested_schedule(entity):
        return []
    if _has_source_artifact(state, entity.entity_id, "meeting"):
        return []
    return [Action(kind="schedule_meeting", target_id=entity.entity_id, params={
        "meeting_id": _next_scoped_id(state, "meeting", entity.entity_id),
        "duration_minutes": 30, "status": "confirmed",
        "start": entity.attrs["requested_start"], "end": entity.attrs["requested_end"],
    })]


def _schedule_meeting_effect(state, action: Action) -> None:
    meeting_id = action.params["meeting_id"]
    start = action.params.get("start")
    end = action.params.get("end")
    if start and not end:
        start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
        duration = int(action.params.get("duration_minutes", 30))
        end_dt = start_dt + timedelta(minutes=duration)
        end = end_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    state.entities[meeting_id] = Entity(
        entity_id=meeting_id, entity_type="meeting",
        attrs={
            "source_id": action.target_id,
            "duration_minutes": action.params.get("duration_minutes", 30),
            "status": action.params.get("status", "proposed"),
            "start": start, "end": end, **action.params,
        },
    )
    state.events.append(f"meeting_created:{meeting_id}")


# --- schedule_alternate ---

def _schedule_alternate_schema(state, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or not _requested_schedule(entity):
        return []
    if _has_source_artifact(state, entity.entity_id, "meeting"):
        return []
    return [Action(kind="schedule_meeting", target_id=entity.entity_id, params={
        "meeting_id": _next_scoped_id(state, "meeting", entity.entity_id),
        "duration_minutes": 30, "status": "proposed",
        "start": _shift_iso_z(entity.attrs["requested_start"], hours=1),
        "end": _shift_iso_z(entity.attrs["requested_end"], hours=1),
    })]


# --- compensate_bounce ---

def _compensate_bounce_schema(state, entity: Entity) -> list[Action]:
    if entity.entity_type != "bounce_event":
        return []
    source_id = entity.attrs.get("source_id", "")
    actions: list[Action] = []
    if not _has_source_artifact(state, source_id, "task"):
        actions.append(Action(kind="create_task", target_id=source_id, params={
            "task_id": _next_scoped_id(state, "task", source_id),
            "title": f"Delivery failed — find correct contact address for {source_id}",
        }))
    if not _has_source_artifact(state, source_id, "internal_note"):
        actions.append(Action(kind="add_internal_note", target_id=source_id, params={
            "note_id": _next_scoped_id(state, "note", source_id),
            "summary": f"Email to {source_id} bounced (address_invalid). Compensation actions required.",
        }))
    return actions


# --- Bundle all definitions ---

def triage_definitions() -> list[ActionDefinition]:
    """Return all triage domain action definitions."""
    return [
        ActionDefinition(
            kind="mark_triaged",
            schema=_mark_triaged_schema,
            effect=_mark_triaged_effect,
            reversible=True,
            description="Mark an incoming work item as triaged.",
            metadata={"tags": ["internal_only"]},
            required_capabilities=["triage:read"],
        ),
        ActionDefinition(
            kind="create_task",
            schema=_create_task_schema,
            effect=_create_task_effect,
            reversible=True,
            description="Create a follow-up task for an incoming item.",
            metadata={"tags": ["internal_only"]},
            required_capabilities=["triage:write_internal"],
        ),
        ActionDefinition(
            kind="request_approval",
            schema=_request_approval_schema,
            effect=_request_approval_effect,
            reversible=True,
            description="Flag an item for human review.",
            metadata={"tags": ["internal_only"]},
            required_capabilities=["triage:write_internal"],
        ),
        ActionDefinition(
            kind="add_internal_note",
            schema=_add_internal_note_schema,
            effect=_add_internal_note_effect,
            reversible=True,
            description="Document context or decision rationale.",
            metadata={"tags": ["internal_only"]},
            required_capabilities=["triage:write_internal"],
        ),
        ActionDefinition(
            kind="draft_reply",
            schema=_draft_reply_schema,
            effect=_draft_reply_effect,
            reversible=True,
            description="Prepare an outbound message for review.",
            metadata={"tags": ["draft", "reviewable"]},
            required_capabilities=["triage:write_draft"],
        ),
        ActionDefinition(
            kind="send_reply",
            schema=_send_reply_schema,
            effect=_send_reply_effect,
            reversible=False,
            description="Send an outbound message (irreversible).",
            metadata={"tags": ["external_communication", "irreversible"]},
            required_capabilities=["triage:send_external"],
        ),
        ActionDefinition(
            kind="schedule_meeting",
            schema=_schedule_meeting_schema,
            effect=_schedule_meeting_effect,
            reversible=False,
            description="Schedule or propose a meeting.",
            metadata={"tags": ["schedule_change", "external_communication", "irreversible"]},
            required_capabilities=["triage:schedule"],
        ),
        ActionDefinition(
            kind="schedule_alternate",
            schema=_schedule_alternate_schema,
            effect=_schedule_meeting_effect,  # same effect, different schema
            reversible=True,
            description="Propose an alternate meeting time.",
            metadata={"tags": ["schedule_change", "draft"]},
            required_capabilities=["triage:schedule"],
        ),
        ActionDefinition(
            kind="compensate_bounce",
            schema=_compensate_bounce_schema,
            effect=lambda state, action: None,  # uses create_task/add_internal_note effects
            reversible=True,
            description="React to delivery failures with compensation actions.",
            metadata={"reactive": True, "tags": ["internal_only"]},
            required_capabilities=["triage:write_internal"],
        ),
    ]
