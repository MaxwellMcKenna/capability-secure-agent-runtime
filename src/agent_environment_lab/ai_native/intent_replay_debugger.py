"""Intent Replay Debugger for the AI-native substrate.

Replays intent state, events, decisions, authority, and proofs to explain
why work advanced or stopped. Models state transitions explicitly so that
later waves can inspect, replay, or verify them.  Where authority, money,
side effects, memory, or cross-peer communication appear, explicit
policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional

from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class IntentReplayEntry:
    """A single step in the replay of an intent's lifecycle."""
    timestamp: str                     # ISO 8601 timestamp
    event_type: str                    # concise event kind e.g. "intent.created"
    description: str                   # human-readable explanation
    actor: str = ""                   # who or what triggered the event
    authority_ref: str = ""            # ai:// reference to a capability grant
    proof_ref: str = ""               # ai:// reference to a proof, if any
    data: Dict[str, Any] = field(default_factory=dict)   # full event data
    before_state: Dict[str, Any] = field(default_factory=dict)
    after_state: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "IntentReplayEntry":
        """Deserialize from a dictionary."""
        return cls(
            timestamp=d.get("timestamp", ""),
            event_type=d.get("event_type", ""),
            description=d.get("description", ""),
            actor=d.get("actor", ""),
            authority_ref=d.get("authority_ref", ""),
            proof_ref=d.get("proof_ref", ""),
            data=d.get("data", {}),
            before_state=d.get("before_state", {}),
            after_state=d.get("after_state", {}),
        )


# ---------------------------------------------------------------------------
# Replay debugger
# ---------------------------------------------------------------------------


class IntentReplayDebugger:
    """
    Replays an intent's lifecycle by combining records from the intent
    store, scheduler, causal ledger, and capability wallet.

    The optional proof lookup callback can be used to enrich entries
    with proof references when a verifier or proof is involved.
    """

    def __init__(
        self,
        intent_store: IntentCellStore,
        scheduler: Optional[IntentScheduler] = None,
        ledger: Optional[CausalLedger] = None,
        wallet: Optional[CapabilityWallet] = None,
        proof_lookup: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    ) -> None:
        """
        Args:
            intent_store: Required intent cell store.
            scheduler: Optional intent scheduler for planning events.
            ledger: Optional causal ledger for authority & side‑effect events.
            wallet: Optional capability wallet to resolve authority references.
            proof_lookup: Optional function that takes a proof reference (ai:// uri)
                          and returns a dictionary with details (id, passed, etc.).
        """
        self.intent_store = intent_store
        self.scheduler = scheduler
        self.ledger = ledger
        self.wallet = wallet
        self.proof_lookup = proof_lookup

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def replay(self, intent_id: str) -> List[IntentReplayEntry]:
        """
        Build an ordered timeline of replay entries for the given intent.

        The timeline is constructed from:
        - IntentCellStore events (life‑cycle transitions)
        - IntentScheduler events (if available)
        - CausalLedger events for the same intent_id
        Events are sorted by their timestamp (string order, assuming ISO 8601).

        Returns:
            A list of IntentReplayEntry sorted chronologically.
        Raises:
            KeyError: if the intent does not exist in the store.
        """
        cell = self.intent_store.require(intent_id)

        entries: List[IntentReplayEntry] = []

        # 1. Intent cell life‑cycle events
        for ev in self.intent_store.events(intent_id):
            entries.append(self._intent_event_to_entry(ev, cell))

        # 2. Scheduler events
        if self.scheduler is not None:
            try:
                for sev in self.scheduler.events(intent_id):
                    entries.append(self._scheduler_event_to_entry(sev, cell))
            except Exception:
                # scheduler may not have the intent; ignore
                pass

        # 3. Causal ledger events
        if self.ledger is not None:
            for cev in self.ledger.list(intent_id=intent_id):
                entries.append(self._causal_event_to_entry(cev, cell))

        # 4. Sort by timestamp
        entries.sort(key=lambda e: e.timestamp or "")

        return entries

    def explain(self, intent_id: str) -> str:
        """
        Produce a human-readable summary that answers "why did the
        intent advance or stop?" by walking the replay timeline.
        """
        entries = self.replay(intent_id)
        if not entries:
            return "No events found for this intent."

        lines = []
        prev_status = None
        for entry in entries:
            lines.append(f"[{entry.timestamp}] {entry.event_type}")
            lines.append(f"   {entry.description}")
            if entry.authority_ref:
                lines.append(f"   authority: {entry.authority_ref}")
            if entry.proof_ref:
                lines.append(f"   proof: {entry.proof_ref}")
            if entry.actor:
                lines.append(f"   actor: {entry.actor}")
            # highlight state transitions
            if entry.after_state.get("status"):
                new_status = entry.after_state["status"]
                if prev_status is not None and prev_status != new_status:
                    lines.append(f"   status change: {prev_status} → {new_status}")
                prev_status = new_status
            lines.append("")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Internal helpers – mapping specific event types to entries
    # ------------------------------------------------------------------

    def _intent_event_to_entry(self, ev, cell) -> IntentReplayEntry:
        kind = ev.kind
        data = ev.data
        ts = ev.ts

        if kind == "intent.created":
            desc = f"Intent '{cell.intent_id}' created with goal: {cell.goal}"
            before = {}
            after = {"status": "active", "goal": cell.goal, "owner": cell.owner}
        elif kind == "intent.transitioned":
            before = {"status": data.get("from", "")}
            after = {"status": data.get("to", "")}
            reason = data.get("reason", "")
            desc = f"Status changed from '{before['status']}' to '{after['status']}'"
            if reason:
                desc += f" (reason: {reason})"
        else:
            desc = f"Unrecognised intent event: {kind}"
            before = {}
            after = {}

        return IntentReplayEntry(
            timestamp=ts,
            event_type=kind,
            description=desc,
            actor="intent_cell",
            data=data,
            before_state=before,
            after_state=after,
        )

    def _scheduler_event_to_entry(self, sev, cell) -> IntentReplayEntry:
        from_status = sev.from_status
        to_status = sev.to_status
        ts_float = sev.timestamp
        # convert float timestamp to ISO 8601
        from datetime import datetime, timezone
        ts = datetime.fromtimestamp(ts_float, tz=timezone.utc).isoformat()
        reason = sev.reason
        desc = f"Scheduler transition: {from_status} → {to_status}"
        if reason:
            desc += f" (reason: {reason})"
        return IntentReplayEntry(
            timestamp=ts,
            event_type="scheduler.transition",
            description=desc,
            actor="scheduler",
            authority_ref="",
            proof_ref="",
            data={
                "from": from_status,
                "to": to_status,
                "reason": reason,
            },
            before_state={"status": from_status},
            after_state={"status": to_status},
        )

    def _causal_event_to_entry(self, cev, cell) -> IntentReplayEntry:
        event_type = cev.event_type
        ts = cev.created_at
        desc = f"Causal event '{event_type}' by {cev.actor_id}"
        if cev.verifier:
            desc += f" (verifier: {cev.verifier})"
        if cev.passed is not None:
            desc += f" (passed: {cev.passed})"
        authority_ref = cev.authority_ref
        proof_ref = ""
        # if a proof lookup is provided and the verifier field looks like a proof reference,
        # we can try to resolve it.
        if self.proof_lookup and cev.verifier and cev.verifier.startswith("ai://proof/"):
            resolved = self.proof_lookup(cev.verifier)
            if isinstance(resolved, dict):
                proof_ref = cev.verifier

        return IntentReplayEntry(
            timestamp=ts,
            event_type=f"causal.{event_type}",
            description=desc,
            actor=cev.actor_id,
            authority_ref=authority_ref,
            proof_ref=proof_ref,
            data={
                "object_ref": cev.object_ref,
                "evidence": cev.evidence,
                "verifier": cev.verifier,
                "passed": cev.passed,
            },
            before_state=cev.before_state,
            after_state=cev.after_state,
        )


# ---------------------------------------------------------------------------
# Serialization helpers for the full replay report
# ---------------------------------------------------------------------------


def replay_entries_to_json(entries: List[IntentReplayEntry]) -> str:
    """Serialize a list of IntentReplayEntry to a JSON string."""
    payload = [e.to_dict() for e in entries]
    return json.dumps(payload, indent=2, sort_keys=True)


def replay_entries_from_json(raw: str) -> List[IntentReplayEntry]:
    """Deserialize a JSON string back to a list of IntentReplayEntry."""
    payload = json.loads(raw)
    if not isinstance(payload, list):
        raise ValueError("Expected a JSON array")
    return [IntentReplayEntry.from_dict(d) for d in payload]
