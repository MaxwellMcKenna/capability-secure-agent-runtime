from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from typing import Any, TYPE_CHECKING

from agent_environment_lab.models import Action, Entity, Plan, SimulationResult
from agent_environment_lab.policies import evaluate_policies

if TYPE_CHECKING:
    from agent_environment_lab.action_def import ActionRegistry


class WorldState:
    def __init__(self, entities: list[Entity]) -> None:
        self.entities: dict[str, Entity] = {
            entity.entity_id: deepcopy(entity) for entity in entities
        }
        self.events: list[str] = []
        self._registry: ActionRegistry | None = None

    def branch(self) -> "WorldState":
        clone = WorldState([])
        clone.entities = deepcopy(self.entities)
        clone.events = deepcopy(self.events)
        clone._registry = self._registry
        return clone

    def apply(self, action: Action) -> None:
        # If a registry is set, delegate to it
        if self._registry is not None:
            self._registry.apply(self, action)
            return
        if action.kind == "mark_triaged":
            entity = self.entities[action.target_id]
            entity.attrs["triaged"] = True
            self.events.append(f"triaged:{action.target_id}")
            return

        if action.kind == "create_task":
            task_id = action.params["task_id"]
            self.entities[task_id] = Entity(
                entity_id=task_id,
                entity_type="task",
                attrs={
                    "title": action.params["title"],
                    "status": "open",
                    "source_id": action.target_id,
                },
            )
            self.events.append(f"task_created:{task_id}")
            return

        if action.kind == "request_approval":
            approval_id = action.params["approval_id"]
            self.entities[approval_id] = Entity(
                entity_id=approval_id,
                entity_type="approval_request",
                attrs={
                    "source_id": action.target_id,
                    "reason": action.params.get("reason", "review required"),
                    "status": "pending",
                },
            )
            self.events.append(f"approval_requested:{approval_id}")
            return

        if action.kind == "add_internal_note":
            note_id = action.params["note_id"]
            self.entities[note_id] = Entity(
                entity_id=note_id,
                entity_type="internal_note",
                attrs={
                    "source_id": action.target_id,
                    "summary": action.params.get("summary", ""),
                },
            )
            self.events.append(f"internal_note_added:{note_id}")
            return

        if action.kind == "draft_reply":
            draft_id = action.params["draft_id"]
            self.entities[draft_id] = Entity(
                entity_id=draft_id,
                entity_type="draft_reply",
                attrs={
                    "source_id": action.target_id,
                    "tone": action.params.get("tone", "neutral"),
                    "ready_for_review": True,
                    **action.params,
                },
            )
            self.events.append(f"draft_created:{draft_id}")
            return

        if action.kind == "schedule_meeting":
            meeting_id = action.params["meeting_id"]
            start = action.params.get("start")
            end = action.params.get("end")
            if start and not end:
                start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
                duration = int(action.params.get("duration_minutes", 30))
                end_dt = start_dt + timedelta(minutes=duration)
                end = end_dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

            self.entities[meeting_id] = Entity(
                entity_id=meeting_id,
                entity_type="meeting",
                attrs={
                    "source_id": action.target_id,
                    "duration_minutes": action.params.get("duration_minutes", 30),
                    "status": action.params.get("status", "proposed"),
                    "start": start,
                    "end": end,
                    **action.params,
                },
            )
            self.events.append(f"meeting_created:{meeting_id}")
            return

        if action.kind == "send_reply":
            sent_id = action.params["sent_id"]
            target = self.entities.get(action.target_id)
            bounced = target is not None and target.attrs.get("email_bounces")

            self.entities[sent_id] = Entity(
                entity_id=sent_id,
                entity_type="sent_reply",
                attrs={
                    "source_id": action.target_id,
                    "bounced": bounced,
                    **action.params,
                },
            )
            self.events.append(f"reply_sent:{sent_id}")

            if bounced:
                bounce_id = f"bounce_{sent_id}"
                self.entities[bounce_id] = Entity(
                    entity_id=bounce_id,
                    entity_type="bounce_event",
                    attrs={
                        "source_id": action.target_id,
                        "sent_id": sent_id,
                        "reason": "address_invalid",
                    },
                )
                self.events.append(f"bounce_detected:{bounce_id}")
            return

        raise ValueError(f"Unsupported action kind: {action.kind}")

    def snapshot(self) -> dict[str, dict[str, object]]:
        return {
            entity_id: {
                "type": entity.entity_type,
                **deepcopy(entity.attrs),
            }
            for entity_id, entity in self.entities.items()
        }


def simulate_plan(
    initial_entities: list[Entity],
    plan: Plan,
    weight_profile: dict[str, float] | None = None,
    registry: "ActionRegistry | None" = None,
    policy_registry: Any = None,
) -> SimulationResult:
    root = WorldState(initial_entities)
    root._registry = registry
    branch = root.branch()
    for action in plan.actions:
        branch.apply(action)

    if policy_registry is not None:
        verifier_results = policy_registry.evaluate(branch, plan, weight_profile=weight_profile)
    else:
        verifier_results = evaluate_policies(branch, plan, weight_profile=weight_profile)
    total_score = sum(result.score_delta for result in verifier_results)
    return SimulationResult(
        plan_name=plan.name,
        total_score=total_score,
        verifier_results=verifier_results,
        events=branch.events,
        state_snapshot=branch.snapshot(),
    )
