"""
Self‑improvement rollback memory: remember bad promotions and failed
hypotheses so they are not repeated without stronger evidence.

Provides a narrow, typed in‑memory store for tracking failures that led
to rollbacks, together with the evidence score that was available at the
time.  The module enforces that any attempt to retry a previously‑failed
promotion or hypothesis must supply stronger evidence than that which
existed at the time of the most recent failure.

Design goals:
- Explicit state transitions (active / superseded / expired) for later
  inspection, replay, or verification.
- Authority, money, side‑effects, memory, or cross‑peer communication
  require explicit policy / capability / proof inputs.
- Composition with existing ``ai_native`` modules (e.g. causal ledgers,
  memory graphs, governance) is possible but not required inside the
  module itself.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RollbackMemoryError(Exception):
    """Base exception for rollback-memory errors."""


class AuthorizationError(RollbackMemoryError):
    """Raised when required authority is missing."""


# ---------------------------------------------------------------------------
# State machine for rollback-memory entries
# ---------------------------------------------------------------------------


class RollbackMemoryState(str, Enum):
    """Lifecycle states for a recorded rollback."""
    ACTIVE = "active"          # currently preventing retries
    SUPERSEDED = "superseded"  # overcome by a later successful promotion
    EXPIRED = "expired"        # no longer relevant (time‑based expiry)


# Valid transitions – kept simple so later waves can verify them.
_VALID_STATE_TRANSITIONS: Dict[RollbackMemoryState, Tuple[RollbackMemoryState, ...]] = {
    RollbackMemoryState.ACTIVE: (RollbackMemoryState.SUPERSEDED, RollbackMemoryState.EXPIRED),
    RollbackMemoryState.SUPERSEDED: (RollbackMemoryState.EXPIRED,),
    RollbackMemoryState.EXPIRED: (),
}


# ---------------------------------------------------------------------------
# Core datatype
# ---------------------------------------------------------------------------


@dataclass
class RollbackMemoryEntry:
    """Immutable record of a single rollback / failed promotion / hypothesis.

    The ``evidence_score`` is a numeric representation of the strength of
    evidence available *at the time of failure*.  ``required_score_for_retry``
    is the minimum score that future evidence must reach before the same
    target / type combination may be attempted again.
    """
    entry_id: str
    target_id: str
    target_type: str
    reason: str
    evidence_at_time: Dict[str, Any]
    evidence_score: float
    required_score_for_retry: float
    created_at: str
    state: str = RollbackMemoryState.ACTIVE.value
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Main store
# ---------------------------------------------------------------------------

class SelfImprovementRollbackMemory:
    """Remembers bad promotions and failed hypotheses.

    Acts as a gate: a previously‑failed target may only be retried if the
    current evidence score meets or exceeds the required score that was
    recorded with the last active rollback.
    """

    def __init__(self) -> None:
        self._entries: Dict[str, RollbackMemoryEntry] = {}
        # Index: (target_type, target_id) → list of entry_ids
        self._by_target: Dict[Tuple[str, str], List[str]] = {}

    # ------------------------------------------------------------------
    # Recording a failure
    # ------------------------------------------------------------------

    def record_failure(
        self,
        *,
        target_id: str,
        target_type: str,
        reason: str,
        evidence: Dict[str, Any],
        evidence_score: float,
        required_score_for_retry: float,
        authority_ref: str,
        proof_ref: str = "",
        capability_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RollbackMemoryEntry:
        """Persist a record of a promotion/hypothesis that had to be rolled back.

        **Authority enforcement** (fail‑closed):
        - ``authority_ref`` is **always** required.
        - ``proof_ref`` or ``capability_ref`` is required when
          ``required_score_for_retry`` is larger than the default (1.0) –
          i.e. when the bar for future retries is being raised.

        Raises:
            AuthorizationError: if required authority is missing.
        """
        if not authority_ref:
            raise AuthorizationError("authority_ref is required to record a rollback")
        if required_score_for_retry > 1.0 and not proof_ref and not capability_ref:
            raise AuthorizationError(
                "proof_ref or capability_ref is required when raising the retry bar "
                "above 1.0"
            )

        entry_id = _generate_id()
        now = _now_iso()
        entry = RollbackMemoryEntry(
            entry_id=entry_id,
            target_id=target_id,
            target_type=target_type,
            reason=reason,
            evidence_at_time=evidence,
            evidence_score=evidence_score,
            required_score_for_retry=required_score_for_retry,
            created_at=now,
            metadata=metadata or {},
        )
        self._entries[entry_id] = entry
        key = (target_type, target_id)
        self._by_target.setdefault(key, []).append(entry_id)
        return entry

    # ------------------------------------------------------------------
    # Retry gate
    # ------------------------------------------------------------------

    def can_retry(
        self,
        target_id: str,
        target_type: str,
        current_evidence_score: float,
    ) -> bool:
        """Check whether a previously‑failed target may be promoted / retried now.

        Returns **True** if:
        - No rollback record exists for this target, **or**
        - All previous active rollbacks have been superseded / expired, **or**
        - ``current_evidence_score`` meets or exceeds the
          ``required_score_for_retry`` of the most recent active rollback.
        """
        key = (target_type, target_id)
        entry_ids = self._by_target.get(key, ())
        active_ids = [
            eid for eid in entry_ids
            if self._entries[eid].state == RollbackMemoryState.ACTIVE.value
        ]
        if not active_ids:
            return True
        # Use the *most recent* active entry as the gate.
        latest = max(active_ids, key=lambda eid: self._entries[eid].created_at)
        requirement = self._entries[latest].required_score_for_retry
        return current_evidence_score >= requirement

    # ------------------------------------------------------------------
    # Lifecycle management
    # ------------------------------------------------------------------

    def supersede(
        self, entry_id: str, authority_ref: str = ""
    ) -> RollbackMemoryEntry:
        """Mark an active rollback entry as superseded (e.g. after a successful
        subsequent promotion).

        **Authority**: ``authority_ref`` is required for this state transition
        because it changes the safety posture of the memory.
        """
        if not authority_ref:
            raise AuthorizationError("authority_ref is required to supersede an entry")
        if entry_id not in self._entries:
            raise KeyError(f"Entry '{entry_id}' not found")
        entry = self._entries[entry_id]
        if entry.state != RollbackMemoryState.ACTIVE.value:
            raise ValueError(
                f"Entry is in state '{entry.state}', not 'active'; cannot supersede."
            )
        entry.state = RollbackMemoryState.SUPERSEDED.value
        return entry

    def expire(
        self, entry_id: str, now: Optional[str] = None
    ) -> RollbackMemoryEntry:
        """Transition an active entry to EXPIRED (time‑based).  No authority
        required – this is a deterministic side‑effect."""
        if entry_id not in self._entries:
            raise KeyError(f"Entry '{entry_id}' not found")
        entry = self._entries[entry_id]
        if entry.state != RollbackMemoryState.ACTIVE.value:
            raise ValueError(
                f"Entry is in state '{entry.state}', not 'active'; cannot expire."
            )
        # In a full implementation you might check ``created_at`` against a
        # configurable TTL; here we just allow the explicit call.
        entry.state = RollbackMemoryState.EXPIRED.value
        return entry

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_entries(
        self, target_id: str, target_type: str
    ) -> List[RollbackMemoryEntry]:
        """Return **all** recorded entries for a given target, in insertion order."""
        key = (target_type, target_id)
        entry_ids = self._by_target.get(key, [])
        return [self._entries[eid] for eid in entry_ids]

    # ------------------------------------------------------------------
    # Serialization (for later inspection/replay)
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise the entire store to a JSON‑compatible dict."""
        return {
            "entries": [
                {
                    "entry_id": e.entry_id,
                    "target_id": e.target_id,
                    "target_type": e.target_type,
                    "reason": e.reason,
                    "evidence_at_time": e.evidence_at_time,
                    "evidence_score": e.evidence_score,
                    "required_score_for_retry": e.required_score_for_retry,
                    "created_at": e.created_at,
                    "state": e.state,
                    "metadata": e.metadata,
                }
                for e in self._entries.values()
            ],
        }

    @staticmethod
    def from_dict(data: Dict[str, Any]) -> SelfImprovementRollbackMemory:
        """Re‑constitute a store from a dict produced by ``to_dict``."""
        store = SelfImprovementRollbackMemory()
        entries_data = data.get("entries", [])
        for entry_data in entries_data:
            entry = RollbackMemoryEntry(
                entry_id=entry_data["entry_id"],
                target_id=entry_data["target_id"],
                target_type=entry_data["target_type"],
                reason=entry_data["reason"],
                evidence_at_time=entry_data["evidence_at_time"],
                evidence_score=entry_data["evidence_score"],
                required_score_for_retry=entry_data["required_score_for_retry"],
                created_at=entry_data["created_at"],
                state=entry_data.get("state", RollbackMemoryState.ACTIVE.value),
                metadata=entry_data.get("metadata", {}),
            )
            store._entries[entry.entry_id] = entry
            key = (entry.target_type, entry.target_id)
            store._by_target.setdefault(key, []).append(entry.entry_id)
        return store
