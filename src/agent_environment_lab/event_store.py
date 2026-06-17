"""
Append-only event store for the persistent runtime.

Every state change — entity arrivals, planning cycles, commits — is recorded
as a JSONL event. On restart, replay the log to rebuild in-memory state.

This is the persistence backbone: the in-memory WorldState is a cache,
the event log is the source of truth.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class Event:
    kind: str  # entity_arrived, entity_updated, cycle_completed, plan_committed
    ts: str
    data: dict[str, Any] = field(default_factory=dict)


def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


class EventStore:
    """Append-only JSONL event log with replay."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, event: Event) -> None:
        with self._path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(event), sort_keys=True) + "\n")

    def replay(self) -> list[Event]:
        if not self._path.exists():
            return []
        events: list[Event] = []
        with self._path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                events.append(Event(
                    kind=raw["kind"],
                    ts=raw["ts"],
                    data=raw.get("data", {}),
                ))
        return events

    def entity_arrived(self, entity_id: str, entity_type: str, attrs: dict[str, Any], source: str) -> Event:
        event = Event(
            kind="entity_arrived",
            ts=now_iso(),
            data={
                "entity_id": entity_id,
                "entity_type": entity_type,
                "attrs": attrs,
                "source": source,
            },
        )
        self.append(event)
        return event

    def entity_updated(self, entity_id: str, changed_attrs: dict[str, Any], source: str) -> Event:
        event = Event(
            kind="entity_updated",
            ts=now_iso(),
            data={
                "entity_id": entity_id,
                "changed_attrs": changed_attrs,
                "source": source,
            },
        )
        self.append(event)
        return event

    def cycle_completed(
        self,
        trigger_ids: list[str],
        plans_scored: int,
        winner_name: str,
        winner_score: float,
        winner_actions: list[dict[str, Any]],
        verifier_breakdown: list[dict[str, Any]],
        auto_committed: bool,
    ) -> Event:
        event = Event(
            kind="cycle_completed",
            ts=now_iso(),
            data={
                "trigger_ids": trigger_ids,
                "plans_scored": plans_scored,
                "winner_name": winner_name,
                "winner_score": winner_score,
                "winner_actions": winner_actions,
                "verifier_breakdown": verifier_breakdown,
                "auto_committed": auto_committed,
            },
        )
        self.append(event)
        return event

    def plan_committed(
        self,
        plan_name: str,
        committed_actions: list[str],
        adapter: str,
    ) -> Event:
        event = Event(
            kind="plan_committed",
            ts=now_iso(),
            data={
                "plan_name": plan_name,
                "committed_actions": committed_actions,
                "adapter": adapter,
            },
        )
        self.append(event)
        return event

    def capability_granted(
        self,
        cycle_id: str,
        plan_name: str,
        adapter: str,
        decisions: list[dict[str, Any]],
    ) -> Event:
        """The full plan passed authorization. Recorded for audit symmetry with denials."""
        event = Event(
            kind="capability_granted",
            ts=now_iso(),
            data={
                "cycle_id": cycle_id,
                "plan_name": plan_name,
                "adapter": adapter,
                "decisions": decisions,
            },
        )
        self.append(event)
        return event

    def capability_denied(
        self,
        cycle_id: str,
        plan_name: str,
        adapter: str,
        decisions: list[dict[str, Any]],
        denial_summary: str,
    ) -> Event:
        """
        At least one action in the plan lacked authority.
        The whole plan is rejected (all-or-nothing). No adapter side-effect occurred.

        This event is the product: a buyer should be able to read it and
        understand exactly what untrusted input attempted, what authority
        was missing, and that no external state changed.
        """
        event = Event(
            kind="capability_denied",
            ts=now_iso(),
            data={
                "cycle_id": cycle_id,
                "plan_name": plan_name,
                "adapter": adapter,
                "decisions": decisions,
                "denial_summary": denial_summary,
            },
        )
        self.append(event)
        return event

    @property
    def path(self) -> Path:
        return self._path
