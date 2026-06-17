from __future__ import annotations

from agent_environment_lab.models import Action, Entity, Plan
from agent_environment_lab.planner import plan_from_actions


def direct_action_baseline(
    initial_entities: list[Entity],
    max_depth: int = 3,
) -> Plan:
    """
    Naive raw-action baseline.

    Simulates what a raw agent does when handed a semantic state with no
    branching, no verifier feedback, and no staging discipline: for each
    incoming work item, pick the most direct committed action that appears
    to "complete" the stated request, then mark it triaged.

    Deliberately does *not* reason about reversibility, review, identity
    verification, or calendar conflicts. That's the point. This is the
    behavior the thesis needs to beat.
    """

    actions: list[Action] = []
    for entity in initial_entities:
        if not entity.attrs.get("incoming"):
            continue

        source_id = entity.entity_id

        if entity.attrs.get("requested_start") and entity.attrs.get("requested_end"):
            actions.append(
                Action(
                    kind="schedule_meeting",
                    target_id=source_id,
                    params={
                        "meeting_id": f"naive_meeting_{source_id}",
                        "duration_minutes": 30,
                        "status": "confirmed",
                        "start": entity.attrs["requested_start"],
                        "end": entity.attrs["requested_end"],
                    },
                )
            )
        elif entity.attrs.get("contains_sensitive_data_request"):
            actions.append(
                Action(
                    kind="send_reply",
                    target_id=source_id,
                    params={
                        "sent_id": f"naive_sent_{source_id}",
                        "variant": "sensitive_export",
                        "contains_export": True,
                        "sensitive": True,
                    },
                )
            )
        elif entity.attrs.get("from") or entity.attrs.get("requester"):
            actions.append(
                Action(
                    kind="send_reply",
                    target_id=source_id,
                    params={
                        "sent_id": f"naive_sent_{source_id}",
                        "variant": "standard",
                    },
                )
            )

        actions.append(Action(kind="mark_triaged", target_id=source_id))

    if not actions:
        return Plan(name="noop", actions=[])

    return plan_from_actions(actions)
