"""
CausalMemoryMiner: mine summaries from causal ledger traces.

Extracts repeated failures, best instruments, best agents, and denied authority patterns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .causal_ledger import CausalEvent, CausalLedger


@dataclass
class MinedInsight:
    """A mined insight from causal ledger events."""
    insight_type: str  # "failure_pattern", "best_instrument", "best_agent", "authority_denial"
    label: str
    count: int
    details: dict[str, Any] = field(default_factory=dict)


class CausalMemoryMiner:
    """Mine summaries from a CausalLedger."""

    def __init__(self, ledger: CausalLedger) -> None:
        self._ledger = ledger

    def mine_failures(self) -> list[MinedInsight]:
        """Mine repeated failure patterns from ledger events.

        Looks for events where passed is False, grouped by event_type and actor_id.
        Returns insights for patterns with count >= 2.
        """
        events = self._ledger.replay()
        failure_map: dict[tuple[str, str], int] = {}
        for ev in events:
            if ev.passed is False:
                key = (ev.event_type, ev.actor_id)
                failure_map[key] = failure_map.get(key, 0) + 1

        insights: list[MinedInsight] = []
        for (event_type, actor_id), count in failure_map.items():
            if count >= 2:
                insights.append(MinedInsight(
                    insight_type="failure_pattern",
                    label=f"Repeated failure: {event_type} by {actor_id}",
                    count=count,
                    details={"event_type": event_type, "actor_id": actor_id},
                ))
        return insights

    def mine_successes(self) -> list[MinedInsight]:
        """Mine best instruments and best agents from successful events.

        Best instrument: event_type with highest count of passed=True events.
        Best agent: actor_id with highest count of passed=True events.
        Returns up to one insight per category.
        """
        events = self._ledger.replay()
        instrument_counts: dict[str, int] = {}
        agent_counts: dict[str, int] = {}
        for ev in events:
            if ev.passed is True:
                instrument_counts[ev.event_type] = instrument_counts.get(ev.event_type, 0) + 1
                agent_counts[ev.actor_id] = agent_counts.get(ev.actor_id, 0) + 1

        insights: list[MinedInsight] = []
        if instrument_counts:
            best_instrument = max(instrument_counts, key=instrument_counts.get)
            insights.append(MinedInsight(
                insight_type="best_instrument",
                label=f"Best instrument: {best_instrument}",
                count=instrument_counts[best_instrument],
                details={"event_type": best_instrument, "success_count": instrument_counts[best_instrument]},
            ))
        if agent_counts:
            best_agent = max(agent_counts, key=agent_counts.get)
            insights.append(MinedInsight(
                insight_type="best_agent",
                label=f"Best agent: {best_agent}",
                count=agent_counts[best_agent],
                details={"actor_id": best_agent, "success_count": agent_counts[best_agent]},
            ))
        return insights

    def mine_authority_denials(self) -> list[MinedInsight]:
        """Mine denied authority patterns from ledger events.

        Looks for events where event_type contains 'deny' or 'denied' (case-insensitive),
        grouped by authority_ref. Returns insights for patterns with count >= 1.
        """
        events = self._ledger.replay()
        denial_map: dict[str, int] = {}
        for ev in events:
            if "deny" in ev.event_type.lower() or "denied" in ev.event_type.lower():
                denial_map[ev.authority_ref] = denial_map.get(ev.authority_ref, 0) + 1

        insights: list[MinedInsight] = []
        for authority_ref, count in denial_map.items():
            insights.append(MinedInsight(
                insight_type="authority_denial",
                label=f"Authority denial: {authority_ref}",
                count=count,
                details={"authority_ref": authority_ref, "denial_count": count},
            ))
        return insights

    def summarize(self) -> list[MinedInsight]:
        """Produce a full summary of all mined insights.

        Combines results from mine_failures, mine_successes, and mine_authority_denials.
        """
        insights: list[MinedInsight] = []
        insights.extend(self.mine_failures())
        insights.extend(self.mine_successes())
        insights.extend(self.mine_authority_denials())
        return insights
