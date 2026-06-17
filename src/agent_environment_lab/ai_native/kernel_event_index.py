"""
Kernel event index: indexes causal events by object, authority, proof,
actor, route, trust domain, and mission.

Provides a deterministic, replayable in-memory index over a CausalLedger
with optional indexing policy gating.  Later waves can inspect, replay,
and verify the index state.
"""

from __future__ import annotations

import dataclasses
import json
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger


# ---------------------------------------------------------------------------
# Extraction helpers
# ---------------------------------------------------------------------------


def _extract_proof(event: CausalEvent) -> str | None:
    """Extract a proof reference from an event.

    Look first in event.evidence["proof_ref"].
    If missing, construct a synthetic proof ref when a verifier is present
    and the event passed (verifier != "" and passed is True).
    """
    proof_ref = event.evidence.get("proof_ref", "")
    if proof_ref:
        return proof_ref
    if event.verifier and event.passed is True:
        return f"ai://proof/verifier_{event.verifier}_{event.event_id}"
    return None


def _extract_route(event: CausalEvent) -> str | None:
    """Extract a route reference from event metadata or evidence."""
    # Check metadata first, then evidence
    route_ref = event.metadata.get("route_id", "") or event.evidence.get("route_id", "")
    if route_ref:
        return route_ref
    # Fallback: if event_type is "mesh.route" and evidence has "route_id"
    if event.event_type == "mesh.route":
        return event.evidence.get("route_id", "")
    return None


def _extract_trust_domain(event: CausalEvent) -> str | None:
    """Extract a trust domain from event metadata or evidence."""
    domain = event.metadata.get("trust_domain", "") or event.evidence.get("trust_domain", "")
    if domain:
        return domain
    return None


# ---------------------------------------------------------------------------
# KernelEventIndex
# ---------------------------------------------------------------------------


class KernelEventIndex:
    """In-memory index over causal events with multiple lookup dimensions.

    Dimensions indexed:
        - object    (event.object_ref)
        - authority (event.authority_ref)
        - proof     (extracted from evidence or verifier/passed)
        - actor     (event.actor_id)
        - route     (extracted from metadata/evidence)
        - trust_domain (extracted from metadata/evidence)
        - mission   (event.intent_id)

    An optional ``index_policy`` callable receives each CausalEvent and
    must return True for it to be included in the index.  This allows
    enforcement of proof-of-authority or other gating policies.
    """

    def __init__(
        self,
        index_policy: Callable[[CausalEvent], bool] = lambda _: True,
    ) -> None:
        self._index_policy = index_policy
        # storage: event_id -> CausalEvent
        self._events: Dict[str, CausalEvent] = {}
        # indices: dimension -> key -> set of event_ids
        self._by_object: Dict[str, Set[str]] = defaultdict(set)
        self._by_authority: Dict[str, Set[str]] = defaultdict(set)
        self._by_proof: Dict[str, Set[str]] = defaultdict(set)
        self._by_actor: Dict[str, Set[str]] = defaultdict(set)
        self._by_route: Dict[str, Set[str]] = defaultdict(set)
        self._by_trust_domain: Dict[str, Set[str]] = defaultdict(set)
        self._by_mission: Dict[str, Set[str]] = defaultdict(set)

    # ------------------------------------------------------------------
    # Incremental indexing
    # ------------------------------------------------------------------

    def add_event(self, event: CausalEvent) -> None:
        """Add a single causal event to the index.

        The index is updated immediately.  This allows consumers to
        index events as they arrive without rebuilding the whole index.
        """
        self._add_event(event)

    # ------------------------------------------------------------------
    # Rebuild from ledger
    # ------------------------------------------------------------------

    def rebuild(self, ledger: CausalLedger) -> None:
        """Clear the index and rebuild it from all events in the ledger."""
        self._events.clear()
        self._clear_indices()
        for event in ledger.replay():
            self._add_event(event)

    def _add_event(self, event: CausalEvent) -> None:
        if not self._index_policy(event):
            return
        self._events[event.event_id] = event
        # object
        if event.object_ref:
            self._by_object[event.object_ref].add(event.event_id)
        # authority
        if event.authority_ref:
            self._by_authority[event.authority_ref].add(event.event_id)
        # proof
        proof = _extract_proof(event)
        if proof:
            self._by_proof[proof].add(event.event_id)
        # actor
        if event.actor_id:
            self._by_actor[event.actor_id].add(event.event_id)
        # route
        route = _extract_route(event)
        if route:
            self._by_route[route].add(event.event_id)
        # trust domain
        domain = _extract_trust_domain(event)
        if domain:
            self._by_trust_domain[domain].add(event.event_id)
        # mission (intent)
        if event.intent_id:
            self._by_mission[event.intent_id].add(event.event_id)

    # ------------------------------------------------------------------
    # Query methods
    # ------------------------------------------------------------------

    def _resolve(self, event_ids: Set[str]) -> List[CausalEvent]:
        """Return a list of events for the given ids, sorted by created_at."""
        events = [self._events[eid] for eid in event_ids if eid in self._events]
        events.sort(key=lambda e: e.created_at)
        return events

    def by_object(self, object_ref: str) -> List[CausalEvent]:
        """Return events for a given object_ref."""
        return self._resolve(self._by_object.get(object_ref, set()))

    def by_authority(self, authority_ref: str) -> List[CausalEvent]:
        """Return events for a given authority_ref."""
        return self._resolve(self._by_authority.get(authority_ref, set()))

    def by_proof(self, proof_ref: str) -> List[CausalEvent]:
        """Return events for a given proof reference."""
        return self._resolve(self._by_proof.get(proof_ref, set()))

    def by_actor(self, actor_id: str) -> List[CausalEvent]:
        """Return events for a given actor_id."""
        return self._resolve(self._by_actor.get(actor_id, set()))

    def by_route(self, route_id: str) -> List[CausalEvent]:
        """Return events for a given route_id."""
        return self._resolve(self._by_route.get(route_id, set()))

    def by_trust_domain(self, domain: str) -> List[CausalEvent]:
        """Return events for a given trust_domain."""
        return self._resolve(self._by_trust_domain.get(domain, set()))

    def by_mission(self, intent_id: str) -> List[CausalEvent]:
        """Return events for a given mission (intent_id)."""
        return self._resolve(self._by_mission.get(intent_id, set()))

    # ------------------------------------------------------------------
    # Inspection helpers
    # ------------------------------------------------------------------

    def all_events(self) -> List[CausalEvent]:
        """Return all indexed events sorted by created_at."""
        events = list(self._events.values())
        events.sort(key=lambda e: e.created_at)
        return events

    def event_count(self) -> int:
        """Return number of events currently in the index."""
        return len(self._events)

    # ------------------------------------------------------------------
    # Serialization (for tests, inspection, replay)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the index to a JSON-compatible dict.

        Returns a dict with 'events' (list of event dicts) and 'indices'
        (mapping of dimension to key->list of event_ids).
        """
        events_list = [dataclasses.asdict(e) for e in self.all_events()]

        def _sets_to_lists(idx: Dict[str, Set[str]]) -> Dict[str, List[str]]:
            return {k: sorted(v) for k, v in idx.items()}

        return {
            "events": events_list,
            "indices": {
                "by_object": _sets_to_lists(self._by_object),
                "by_authority": _sets_to_lists(self._by_authority),
                "by_proof": _sets_to_lists(self._by_proof),
                "by_actor": _sets_to_lists(self._by_actor),
                "by_route": _sets_to_lists(self._by_route),
                "by_trust_domain": _sets_to_lists(self._by_trust_domain),
                "by_mission": _sets_to_lists(self._by_mission),
            },
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        *,
        index_policy: Callable[[CausalEvent], bool] = lambda _: True,
    ) -> KernelEventIndex:
        """Restore an index from a dict produced by to_dict().

        The restored index will contain the same events and index mappings.
        """
        index = cls(index_policy=index_policy)
        # Recreate events
        for raw in data.get("events", []):
            # Build CausalEvent from dict
            passed = None
            if "passed" in raw and raw["passed"] is not None:
                passed = raw["passed"]
            event = CausalEvent(
                event_id=raw["event_id"],
                event_type=raw["event_type"],
                actor_id=raw["actor_id"],
                intent_id=raw["intent_id"],
                object_ref=raw["object_ref"],
                authority_ref=raw["authority_ref"],
                evidence=raw.get("evidence", {}),
                before_state=raw.get("before_state", {}),
                after_state=raw.get("after_state", {}),
                verifier=raw.get("verifier", ""),
                passed=passed,
                created_at=raw["created_at"],
                metadata=raw.get("metadata", {}),
            )
            index._add_event(event)
        # Indices are rebuilt during _add_event above, so we can ignore data["indices"]
        return index

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _clear_indices(self) -> None:
        self._by_object.clear()
        self._by_authority.clear()
        self._by_proof.clear()
        self._by_actor.clear()
        self._by_route.clear()
        self._by_trust_domain.clear()
        self._by_mission.clear()
