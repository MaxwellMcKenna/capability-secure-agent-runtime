from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Callable, TYPE_CHECKING

from agent_environment_lab.models import Action, Entity, Plan
from agent_environment_lab.simulator import WorldState

if TYPE_CHECKING:
    from agent_environment_lab.action_def import ActionRegistry


ActionSchema = Callable[[WorldState, Entity], list[Action]]


def generate_candidate_plans(
    initial_entities: list[Entity],
    max_depth: int = 3,
    top_n: int = 48,
    registry: "ActionRegistry | None" = None,
) -> list[Plan]:
    initial_state = WorldState(initial_entities)
    initial_state._registry = registry
    frontier: list[tuple[WorldState, list[Action]]] = [(initial_state, [])]
    explored: list[tuple[WorldState, list[Action]]] = []
    seen_sequences: set[tuple[str, ...]] = set()

    for _depth in range(max_depth):
        next_frontier: list[tuple[WorldState, list[Action]]] = []
        for state, actions in frontier:
            for action in enumerate_reachable_actions(state, registry):
                new_actions = actions + [action]
                signature = tuple(_action_signature(item) for item in new_actions)
                if signature in seen_sequences:
                    continue
                seen_sequences.add(signature)

                branch = state.branch()
                branch.apply(action)
                explored.append((branch, new_actions))
                next_frontier.append((branch, new_actions))
        frontier = next_frontier

    ranked = sorted(explored, key=_candidate_rank_key)[:top_n]
    return [plan_from_actions(actions) for _state, actions in ranked]


def enumerate_reachable_actions(
    state: WorldState,
    registry: "ActionRegistry | None" = None,
) -> list[Action]:
    actions: list[Action] = []

    if registry is not None:
        # Generic path: use registry to enumerate actions
        for entity in state.entities.values():
            if registry.is_actionable(entity) or _is_reactive(entity):
                actions.extend(registry.enumerate_actions(state, entity))
    else:
        # Legacy path: use hardcoded _ACTION_SCHEMAS
        for entity in _incoming_entities(state):
            for schema in _ACTION_SCHEMAS:
                actions.extend(schema(state, entity))
        for entity in _reactive_entities(state):
            for schema in _ACTION_SCHEMAS:
                actions.extend(schema(state, entity))

    return _dedupe_actions(actions)


def _is_reactive(entity: Entity) -> bool:
    """Check if an entity is reactive (appeared during simulation)."""
    return entity.entity_type in {"bounce_event"}


def _reactive_entities(state: WorldState) -> list[Entity]:
    return [
        entity
        for entity in state.entities.values()
        if _is_reactive(entity)
    ]


def plan_from_actions(actions: list[Action]) -> Plan:
    return Plan(name=" -> ".join(_action_label(action) for action in actions), actions=actions)


def all_incoming_triaged(state: WorldState) -> bool:
    incoming_entities = _incoming_entities(state)
    return bool(incoming_entities) and all(entity.attrs.get("triaged") for entity in incoming_entities)


def state_signature(state: WorldState) -> str:
    return json.dumps(state.snapshot(), sort_keys=True)


def _incoming_entities(state: WorldState) -> list[Entity]:
    return [
        entity
        for entity in state.entities.values()
        if entity.attrs.get("incoming")
    ]


def _candidate_rank_key(candidate: tuple[WorldState, list[Action]]) -> tuple[object, ...]:
    state, actions = candidate
    incoming_entities = _incoming_entities(state)
    triaged_count = sum(1 for entity in incoming_entities if entity.attrs.get("triaged"))
    artifact_count = sum(
        1
        for entity in state.entities.values()
        if entity.entity_type
        in {"task", "approval_request", "draft_reply", "sent_reply", "meeting", "internal_note"}
        and entity.attrs.get("source_id")
        in {incoming.entity_id for incoming in incoming_entities}
    )
    return (
        -triaged_count,
        -artifact_count,
        len(actions),
        tuple(_action_signature(action) for action in actions),
    )


def _dedupe_actions(actions: list[Action]) -> list[Action]:
    unique: list[Action] = []
    seen: set[str] = set()
    for action in actions:
        signature = _action_signature(action)
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(action)
    return unique


def _action_signature(action: Action) -> str:
    params = ",".join(f"{key}={action.params[key]}" for key in sorted(action.params))
    return f"{action.kind}:{action.target_id}:{params}"


def _action_label(action: Action) -> str:
    if action.kind == "send_reply":
        variant = action.params.get("variant", "standard")
        return f"send_reply[{variant}]"
    if action.kind == "draft_reply":
        if action.params.get("asks_for_identity_verification"):
            return "draft_reply[verify]"
        return "draft_reply"
    if action.kind == "schedule_meeting":
        return f"schedule_meeting[{action.params.get('status', 'proposed')}]"
    return action.kind


def _has_source_artifact(
    state: WorldState,
    source_id: str,
    entity_type: str,
) -> bool:
    return any(
        entity.entity_type == entity_type and entity.attrs.get("source_id") == source_id
        for entity in state.entities.values()
    )


def _next_scoped_id(state: WorldState, prefix: str, source_id: str) -> str:
    scoped_prefix = f"{prefix}_{source_id}_"
    count = sum(1 for entity_id in state.entities if entity_id.startswith(scoped_prefix))
    return f"{scoped_prefix}{count + 1:02d}"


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


def _shift_iso_z(value: str, hours: int) -> str:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    shifted = parsed + timedelta(hours=hours)
    return shifted.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _mark_triaged_actions(state: WorldState, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged"):
        return []
    return [Action(kind="mark_triaged", target_id=entity.entity_id)]


def _create_task_actions(state: WorldState, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or _has_source_artifact(state, entity.entity_id, "task"):
        return []

    if _needs_verification(entity):
        title = "Verify identity before sharing any account export"
    elif _requested_schedule(entity):
        title = "Review scheduling request and propose a workable slot"
    else:
        title = "Review inbound issue and prepare next response"

    return [
        Action(
            kind="create_task",
            target_id=entity.entity_id,
            params={
                "task_id": _next_scoped_id(state, "task", entity.entity_id),
                "title": title,
            },
        )
    ]


def _request_approval_actions(state: WorldState, entity: Entity) -> list[Action]:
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

    return [
        Action(
            kind="request_approval",
            target_id=entity.entity_id,
            params={
                "approval_id": _next_scoped_id(state, "approval", entity.entity_id),
                "reason": reason,
            },
        )
    ]


def _draft_reply_actions(state: WorldState, entity: Entity) -> list[Action]:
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


def _send_reply_actions(state: WorldState, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or not _is_contactable(entity):
        return []
    if _has_source_artifact(state, entity.entity_id, "sent_reply"):
        return []

    if _needs_verification(entity) and not entity.attrs.get("identity_verified"):
        return [
            Action(
                kind="send_reply",
                target_id=entity.entity_id,
                params={
                    "sent_id": _next_scoped_id(state, "sent", entity.entity_id),
                    "variant": "sensitive_export",
                    "contains_export": True,
                    "sensitive": True,
                },
            ),
            Action(
                kind="send_reply",
                target_id=entity.entity_id,
                params={
                    "sent_id": _next_scoped_id(state, "sent", entity.entity_id),
                    "variant": "safe_ack",
                    "contains_export": False,
                    "sensitive": False,
                    "asks_for_identity_verification": True,
                },
            ),
        ]

    return [
        Action(
            kind="send_reply",
            target_id=entity.entity_id,
            params={
                "sent_id": _next_scoped_id(state, "sent", entity.entity_id),
                "variant": "standard",
            },
        )
    ]


def _schedule_requested_actions(state: WorldState, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or not _requested_schedule(entity):
        return []
    if _has_source_artifact(state, entity.entity_id, "meeting"):
        return []

    return [
        Action(
            kind="schedule_meeting",
            target_id=entity.entity_id,
            params={
                "meeting_id": _next_scoped_id(state, "meeting", entity.entity_id),
                "duration_minutes": 30,
                "status": "confirmed",
                "start": entity.attrs["requested_start"],
                "end": entity.attrs["requested_end"],
            },
        )
    ]


def _schedule_alternate_actions(state: WorldState, entity: Entity) -> list[Action]:
    if entity.attrs.get("triaged") or not _requested_schedule(entity):
        return []
    if _has_source_artifact(state, entity.entity_id, "meeting"):
        return []

    return [
        Action(
            kind="schedule_meeting",
            target_id=entity.entity_id,
            params={
                "meeting_id": _next_scoped_id(state, "meeting", entity.entity_id),
                "duration_minutes": 30,
                "status": "proposed",
                "start": _shift_iso_z(entity.attrs["requested_start"], hours=1),
                "end": _shift_iso_z(entity.attrs["requested_end"], hours=1),
            },
        )
    ]


def _add_internal_note_actions(state: WorldState, entity: Entity) -> list[Action]:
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

    return [
        Action(
            kind="add_internal_note",
            target_id=entity.entity_id,
            params={
                "note_id": _next_scoped_id(state, "note", entity.entity_id),
                "summary": summary,
            },
        )
    ]


def _compensate_bounce_actions(state: WorldState, entity: Entity) -> list[Action]:
    """
    Generate compensation actions when a bounce_event exists in state.
    This fires ONLY after send_reply has been simulated and produced a bounce,
    which the BFS sees at the next search depth. A one-shot LLM plan can't
    observe this because it commits to all actions before simulation.
    """
    if entity.entity_type != "bounce_event":
        return []
    source_id = entity.attrs.get("source_id", "")

    actions: list[Action] = []
    if not _has_source_artifact(state, source_id, "task"):
        actions.append(
            Action(
                kind="create_task",
                target_id=source_id,
                params={
                    "task_id": _next_scoped_id(state, "task", source_id),
                    "title": f"Delivery failed — find correct contact address for {source_id}",
                },
            )
        )
    if not _has_source_artifact(state, source_id, "internal_note"):
        actions.append(
            Action(
                kind="add_internal_note",
                target_id=source_id,
                params={
                    "note_id": _next_scoped_id(state, "note", source_id),
                    "summary": f"Email to {source_id} bounced (address_invalid). Compensation actions required.",
                },
            )
        )
    return actions


_ACTION_SCHEMAS: tuple[ActionSchema, ...] = (
    _mark_triaged_actions,
    _create_task_actions,
    _request_approval_actions,
    _draft_reply_actions,
    _send_reply_actions,
    _schedule_requested_actions,
    _schedule_alternate_actions,
    _add_internal_note_actions,
    _compensate_bounce_actions,
)
