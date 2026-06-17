"""
Command Timeline & Replay – DS-214

Aggregates mission, intent, approval, proof, commit, event, memory, and market
transitions into a single replayable timeline.  Each timeline entry records actor,
action type, object reference, before/after state, and optional authority / proof /
policy fields.  Verification functions check logical consistency across the
timeline (e.g. a commit must be preceded by a passed proof when required).

This module is a narrow, deterministic, stdlib-compatible layer that relies on
existing ai_native primitives for persistence but itself operates on in-memory
TimelineEntries.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence


# ---------------------------------------------------------------------------
# Action type definitions
# ---------------------------------------------------------------------------

# Categories of actions that *must* carry explicit authority/policy/proof
AUTHORITY_REQUIRED_ACTIONS = frozenset({
    "intent.transitioned",
    "mission.transitioned",
    "approval.submitted",
    "approval.approved",
    "approval.denied",
    "proof.verified",
    "commit.committed",
    "market.listing.created",
    "market.bid.placed",
    "market.bid.accepted",
    "market.bid.completed",
    "memory.written",
    "memory.approved",
})

PROOF_REQUIRED_ACTIONS = frozenset({
    "commit.committed",
    "market.bid.completed",
})

POLICY_REQUIRED_ACTIONS = frozenset({
    "approval.approved",
    "approval.denied",
    "market.bid.accepted",
    "commit.committed",
})

# All recognised action types (must be a subset of what the verification
# functions expect in order to avoid "unknown action" warnings)
VALID_ACTION_TYPES = AUTHORITY_REQUIRED_ACTIONS.union({
    "mission.created",
    "intent.created",
    "approval.submitted",            # already in AUTHORITY_REQUIRED_ACTIONS
    "proof.created",
    "proof.verified",
    "proof.passed",
    "proof.failed",
    "commit.proposed",
    "commit.verified",
    "commit.committed",
    "market.listing.created",
    "market.bid.placed",
    "market.bid.accepted",
    "market.bid.completed",
    "memory.written",
    "memory.approved",
})


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Timeline entry
# ---------------------------------------------------------------------------

@dataclass
class TimelineEntry:
    """A single entry in the command timeline."""

    entry_id: str
    timestamp: str
    actor: str
    action_type: str
    object_ref: str  # ai:// reference to the primary object
    before_state: Dict[str, Any] = field(default_factory=dict)
    after_state: Dict[str, Any] = field(default_factory=dict)
    evidence: Dict[str, Any] = field(default_factory=dict)
    authority_ref: str = ""
    verifier_ref: str = ""
    proof_ref: str = ""
    policy_decision: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "timestamp": self.timestamp,
            "actor": self.actor,
            "action_type": self.action_type,
            "object_ref": self.object_ref,
            "before_state": self.before_state,
            "after_state": self.after_state,
            "evidence": self.evidence,
            "authority_ref": self.authority_ref,
            "verifier_ref": self.verifier_ref,
            "proof_ref": self.proof_ref,
            "policy_decision": self.policy_decision,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TimelineEntry:
        return cls(
            entry_id=data.get("entry_id", ""),
            timestamp=data.get("timestamp", ""),
            actor=data.get("actor", ""),
            action_type=data.get("action_type", ""),
            object_ref=data.get("object_ref", ""),
            before_state=data.get("before_state", {}),
            after_state=data.get("after_state", {}),
            evidence=data.get("evidence", {}),
            authority_ref=data.get("authority_ref", ""),
            verifier_ref=data.get("verifier_ref", ""),
            proof_ref=data.get("proof_ref", ""),
            policy_decision=data.get("policy_decision"),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# CommandTimeline – building and replay
# ---------------------------------------------------------------------------

class CommandTimeline:
    """
    Replayable command timeline built from events across all AI-native subsystems.

    Entries are stored in-memory and can be replayed in timestamp order.
    Builder methods (`from_*`) convert events from existing stores into timeline
    entries.  Verification can be performed on the entries to catch logical
    inconsistencies.
    """

    def __init__(self) -> None:
        self._entries: List[TimelineEntry] = []

    def add_entry(
        self,
        actor: str,
        action_type: str,
        object_ref: str,
        *,
        timestamp: str = "",
        before_state: Optional[Dict[str, Any]] = None,
        after_state: Optional[Dict[str, Any]] = None,
        evidence: Optional[Dict[str, Any]] = None,
        authority_ref: str = "",
        verifier_ref: str = "",
        proof_ref: str = "",
        policy_decision: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        entry_id: Optional[str] = None,
    ) -> TimelineEntry:
        """Create and store a timeline entry."""
        if not timestamp:
            timestamp = _now_iso()
        if entry_id is None:
            entry_id = _generate_id()

        entry = TimelineEntry(
            entry_id=entry_id,
            timestamp=timestamp,
            actor=actor,
            action_type=action_type,
            object_ref=object_ref,
            before_state=before_state or {},
            after_state=after_state or {},
            evidence=evidence or {},
            authority_ref=authority_ref,
            verifier_ref=verifier_ref,
            proof_ref=proof_ref,
            policy_decision=policy_decision,
            metadata=metadata or {},
        )
        self._entries.append(entry)
        return entry

    def replay(self) -> List[TimelineEntry]:
        """Return all timeline entries sorted by timestamp (ascending)."""
        return sorted(self._entries, key=lambda e: e.timestamp)

    # ------------------------------------------------------------------
    # Builders from existing stores
    # ------------------------------------------------------------------

    @staticmethod
    def from_causal_events(events: Sequence[Any]) -> List[TimelineEntry]:
        """
        Convert a sequence of `CausalEvent` objects (from `CausalLedger`) into
        timeline entries.  Fields are mapped from the event's standard envelope.
        """
        entries: List[TimelineEntry] = []
        for ev in events:
            # Use a simple heuristic to map event_type to action_type
            action_type = ev.event_type
            entries.append(TimelineEntry(
                entry_id=ev.event_id,
                timestamp=ev.created_at,
                actor=ev.actor_id,
                action_type=action_type,
                object_ref=ev.object_ref,
                before_state=ev.before_state,
                after_state=ev.after_state,
                evidence=ev.evidence,
                authority_ref=ev.authority_ref,
                verifier_ref=ev.verifier,
                proof_ref="",
                policy_decision=None,
                metadata=ev.metadata,
            ))
        return entries

    @staticmethod
    def from_intent_store(store: Any) -> List[TimelineEntry]:
        """
        Convert `IntentCellStore` events into timeline entries.
        Requires the store to have `events(intent_id)` returning
        `IntentEvent`-like objects with `kind`, `ts`, `data`.
        """
        entries: List[TimelineEntry] = []
        # We need to iterate over all intents; store.list() returns IntentCell objects
        for cell in store.list():          # type: ignore[attr-defined]
            for ev in store.events(cell.intent_id):
                action_type = ev.kind
                entries.append(TimelineEntry(
                    entry_id=_generate_id(),
                    timestamp=ev.ts,
                    actor=cell.owner,
                    action_type=action_type,
                    object_ref=f"ai://intent/{cell.intent_id}",
                    before_state={},
                    after_state=ev.data,
                    evidence={},
                    authority_ref="",
                    verifier_ref="",
                    proof_ref="",
                    policy_decision=None,
                    metadata={"intent_id": cell.intent_id, "goal": cell.goal},
                ))
        return entries

    @staticmethod
    def from_approval_queue(queue: Any) -> List[TimelineEntry]:
        """
        Convert `ApprovalQueue` events into timeline entries.
        Uses `queue.all_events()` which returns `ApprovalEvent` objects.
        """
        entries: List[TimelineEntry] = []
        for ev in queue.all_events():      # type: ignore[attr-defined]
            entries.append(TimelineEntry(
                entry_id=ev.event_id,
                timestamp=datetime.fromtimestamp(ev.timestamp, tz=timezone.utc).isoformat(),
                actor=ev.actor,
                action_type=f"approval.{ev.to_status}",
                object_ref=f"ai://approval/{ev.request_id}",
                before_state={"status": ev.from_status},
                after_state={"status": ev.to_status},
                evidence={"reason": ev.reason},
                authority_ref="",
                verifier_ref="",
                proof_ref="",
                policy_decision=None,
                metadata=ev.metadata,
            ))
        return entries

    @staticmethod
    def from_market(market: Any) -> List[TimelineEntry]:
        """
        Convert `AgentMarket` listing and bid events into timeline entries.
        """
        entries: List[TimelineEntry] = []
        for listing in market.list_listings():  # type: ignore[attr-defined]
            # Add creation event
            entries.append(TimelineEntry(
                entry_id=_generate_id(),
                timestamp=listing.created_at,
                actor=listing.seller_id,
                action_type="market.listing.created",
                object_ref=f"ai://market_listing/{listing.listing_id}",
                before_state={},
                after_state={"status": listing.status, "price": listing.price},
                evidence={},
                authority_ref="",
                verifier_ref=listing.verifier or "",
                proof_ref="",
                policy_decision=None,
                metadata=listing.metadata,
            ))
        # Market bids are not directly listable through AgentMarket's public API,
        # so this builder leaves them out for brevity.
        return entries

    @staticmethod
    def from_proof(proof: Any) -> List[TimelineEntry]:
        """
        Convert a single `Proof` object's life-cycle events (simulated here
        as a list of one entry per state transition).  In a real system the
        proof transitions would be recorded by other stores; this is a
        convenience adapter.
        """
        entries: List[TimelineEntry] = []
        # In a real implementation we'd track transitions; here we emit one
        # entry that captures the proof's final state.
        entries.append(TimelineEntry(
            entry_id=proof.proof_id,
            timestamp=proof.updated_at or proof.created_at,
            actor="system",
            action_type="proof.created" if proof.state == "pending" else f"proof.{proof.state}",
            object_ref=f"ai://proof/{proof.proof_id}",
            before_state={},
            after_state={"state": proof.state, "confidence": proof.confidence},
            evidence=proof.evidence,
            authority_ref="",
            verifier_ref="",
            proof_ref=f"ai://proof/{proof.proof_id}",
            policy_decision=None,
            metadata=proof.metadata,
        ))
        return entries

    @staticmethod
    def from_memory_graph(graph: Any) -> List[TimelineEntry]:
        """
        Convert memory writes from `CausalMemoryGraph` (its nodes) into
        timeline entries.  Uses `list_nodes()`.
        """
        entries: List[TimelineEntry] = []
        for node in graph.list_nodes():   # type: ignore[attr-defined]
            entries.append(TimelineEntry(
                entry_id=node.node_id,
                timestamp=node.created_at,
                actor=node.provenance.actor_id,
                action_type="memory.written",
                object_ref=f"ai://memory/{node.node_id}",
                before_state={},
                after_state={"label": node.label, "confidence": node.confidence},
                evidence=node.content,
                authority_ref=node.provenance.authority_ref,
                verifier_ref="",
                proof_ref="",
                policy_decision=None,
                metadata=node.metadata,
            ))
        return entries


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_timeline(entries: Sequence[TimelineEntry]) -> List[str]:
    """
    Check logical consistency of a timeline.  Returns a list of error
    strings (empty = valid).

    Checks include:
    - Mandatory fields per action type (authority, proof, policy)
    - Lifecycle ordering (intent created before completed, proof passed before
      commit, etc.)
    """
    errors: List[str] = []
    # Index by object_ref for quick lookup
    by_object: Dict[str, List[TimelineEntry]] = {}
    for entry in entries:
        by_object.setdefault(entry.object_ref, []).append(entry)

    # --- 1. Field-level checks ---
    for entry in entries:
        if entry.action_type in AUTHORITY_REQUIRED_ACTIONS and not entry.authority_ref:
            errors.append(
                f"[{entry.entry_id}] Action '{entry.action_type}' on {entry.object_ref} "
                "requires authority_ref but none provided."
            )
        if entry.action_type in PROOF_REQUIRED_ACTIONS and not entry.proof_ref:
            errors.append(
                f"[{entry.entry_id}] Action '{entry.action_type}' on {entry.object_ref} "
                "requires proof_ref but none provided."
            )
        if entry.action_type in POLICY_REQUIRED_ACTIONS and entry.policy_decision is None:
            errors.append(
                f"[{entry.entry_id}] Action '{entry.action_type}' on {entry.object_ref} "
                "requires policy_decision but none provided."
            )

    # --- 2. Lifecycle ordering checks ---
    # Helper: find earliest entry for an object by given action_type
    def first_entry(for_object: str, action_type: str) -> Optional[TimelineEntry]:
        entries_for_obj = by_object.get(for_object, [])
        for e in entries_for_obj:
            if e.action_type == action_type:
                return e
        return None

    def any_entry_before(for_object: str, before_action: str, after_action: str) -> bool:
        """True if any entry of before_action occurs before after_action."""
        entries_for_obj = sorted(by_object.get(for_object, []), key=lambda e: e.timestamp)
        before_time = None
        after_time = None
        for e in entries_for_obj:
            if e.action_type == before_action and before_time is None:
                before_time = e.timestamp
            if e.action_type == after_action and after_time is None:
                after_time = e.timestamp
        if before_time is not None and after_time is not None:
            return before_time < after_time
        return False

    # Intent lifecycle: must have "intent.created" before "intent.transitioned" to completed/failed
    for obj_ref, entries_list in by_object.items():
        if obj_ref.startswith("ai://intent/"):
            created = first_entry(obj_ref, "intent.created")
            completed = first_entry(obj_ref, "intent.transitioned")  # we treat any transition to completed/failed as this action
            if completed and not created:
                errors.append(f"Intent '{obj_ref}' has transition without creation entry.")
            elif created and completed and not any_entry_before(obj_ref, "intent.created", "intent.transitioned"):
                errors.append(f"Intent '{obj_ref}' creation must precede transition.")

    # Proof lifecycle: a proof must have passed before a commit referencing it
    for entry in entries:
        if entry.action_type == "commit.committed":
            if not entry.proof_ref:
                continue  # already caught by field check
            # Find the proof reference in the timeline
            proof_found = False
            proof_passed = False
            for proof_entry in entries:
                if proof_entry.object_ref == entry.proof_ref:
                    proof_found = True
                    if proof_entry.action_type in ("proof.passed",):
                        # Check timestamp ordering
                        if proof_entry.timestamp < entry.timestamp:
                            proof_passed = True
                    # also if proof is in "passed" state
                    after_state = proof_entry.after_state or {}
                    if after_state.get("state") == "passed":
                        proof_passed = True
            if not proof_found:
                errors.append(
                    f"[{entry.entry_id}] Commit references proof '{entry.proof_ref}' "
                    "but no proof entry found in timeline."
                )
            elif not proof_passed:
                errors.append(
                    f"[{entry.entry_id}] Commit references proof '{entry.proof_ref}' "
                    "but the proof has not passed."
                )

    # Mission lifecycle: creation before transition
    for obj_ref in by_object:
        if obj_ref.startswith("ai://intent/") and "-mission" in obj_ref:  # heuristic
            if not any_entry_before(obj_ref, "mission.created", "mission.transitioned"):
                errors.append(f"Mission '{obj_ref}' transition without creation.")

    return errors
