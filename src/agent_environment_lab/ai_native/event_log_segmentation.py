"""
Event log segmentation for causal ledgers.

Segment event logs by object, mission, trust zone, time, proof, and
compaction policy. Models explicit state transitions (collecting → built
→ finalized/compacted/expired) so later waves can inspect, replay, or
verify the segmentation process. Authority-bearing operations require
capability proofs.

Implements the DS-402 change: event log segmentation as a narrow,
composable module that integrates with existing CausalLedger and
EventCompactor primitives.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_SEGMENTATION_CRITERIA = frozenset({
    "object",
    "mission",
    "trust_zone",
    "time_window",
    "proof",
    "compaction_policy",
})

VALID_SEGMENT_STATES = frozenset({
    "collecting",  # still being built
    "built",       # final set of events assigned
    "finalized",   # no further changes allowed
    "compacted",   # events have been compacted into a snapshot
    "expired",     # segment is no longer relevant
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SegmentationError(Exception):
    """Base exception for segmentation errors."""
    pass


class InvalidSegmentationPolicyError(SegmentationError):
    """Raised when a policy is invalid."""
    pass


class AuthorizationError(SegmentationError):
    """Raised when a required capability proof is missing or insufficient."""
    pass


class SegmentNotFoundError(SegmentationError):
    """Raised when a segment ID is not found."""
    pass


class InvalidStateTransitionError(SegmentationError):
    """Raised when an invalid state transition is attempted."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SegmentationCriterion:
    """A single criterion that defines how events are grouped into a segment."""
    type: str  # one of VALID_SEGMENTATION_CRITERIA
    value: Any  # the specific value that events must match

    def __post_init__(self) -> None:
        if self.type not in VALID_SEGMENTATION_CRITERIA:
            raise InvalidSegmentationPolicyError(
                f"Unknown criterion type {self.type!r}. "
                f"Must be one of {sorted(VALID_SEGMENTATION_CRITERIA)}"
            )

    def matches(self, event: CausalEvent) -> bool:
        """Check whether an event matches this criterion."""
        if self.type == "object":
            return event.object_ref == self.value
        elif self.type == "mission":
            mission_id = event.metadata.get("mission_id")
            return mission_id == self.value
        elif self.type == "trust_zone":
            trust_zone = event.metadata.get("trust_zone")
            return trust_zone == self.value
        elif self.type == "time_window":
            # value should be a dict with optional 'start', 'end' ISO strings.
            if not isinstance(self.value, dict):
                return False
            start_str = self.value.get("start")
            end_str = self.value.get("end")
            if start_str is None or end_str is None:
                return False
            try:
                event_ts = datetime.fromisoformat(event.created_at.replace("Z", "+00:00"))
                start_ts = datetime.fromisoformat(start_str.replace("Z", "+00:00"))
                end_ts = datetime.fromisoformat(end_str.replace("Z", "+00:00"))
            except (ValueError, TypeError):
                return False
            return start_ts <= event_ts <= end_ts
        elif self.type == "proof":
            # event represents a proof; for simplicity we match on a field.
            # Use evidence or metadata; here we assume event.metadata['proof_ref'] exists.
            proof_ref = event.metadata.get("proof_ref")
            return proof_ref == self.value
        elif self.type == "compaction_policy":
            # This criterion is used to tag segments that should be compacted
            # under a certain policy. For now, we treat any event as matching
            # if the policy reference is present (the segment will be created
            # when building segments). We'll use the value as a string.
            # If a compaction_policy criterion is present, we create a segment
            # for that policy and add events that are not yet compacted.
            # Actually, we can't match per event; we'll handle this in Segmenter.
            return False  # not used per-event
        return False


@dataclass(frozen=True)
class SegmentationPolicy:
    """A policy that defines how events should be segmented."""
    policy_id: str
    criteria: List[SegmentationCriterion] = field(default_factory=list)
    required_capabilities: List[str] = field(default_factory=list)
    description: str = ""

    def __post_init__(self) -> None:
        for crit in self.criteria:
            if crit.type not in VALID_SEGMENTATION_CRITERIA:
                raise InvalidSegmentationPolicyError(
                    f"Unknown criterion type {crit.type!r}"
                )


@dataclass
class Segment:
    """A segment of events defined by one or more criteria."""
    segment_id: str
    criterion_type: str       # the type of criterion that created this segment
    criterion_value: Any      # the value that defines this segment
    event_ids: List[str] = field(default_factory=list)
    state: str = "collecting"  # one of VALID_SEGMENT_STATES
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.state not in VALID_SEGMENT_STATES:
            raise ValueError(f"Unknown segment state: {self.state!r}")
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> dict:
        """Serialise to a JSON-compatible dict."""
        return {
            "segment_id": self.segment_id,
            "criterion_type": self.criterion_type,
            "criterion_value": self.criterion_value,
            "event_ids": self.event_ids,
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> Segment:
        """Deserialise from a dict."""
        return cls(
            segment_id=data["segment_id"],
            criterion_type=data["criterion_type"],
            criterion_value=data["criterion_value"],
            event_ids=data.get("event_ids", []),
            state=data.get("state", "collecting"),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )

    # State transition helpers
    def _transition(self, new_state: str) -> None:
        if new_state not in VALID_SEGMENT_STATES:
            raise InvalidStateTransitionError(f"Unknown state: {new_state!r}")
        valid_transitions = {
            "collecting": {"built", "finalized", "expired"},
            "built": {"finalized", "compacted", "expired"},
            "finalized": {"compacted"},
            "compacted": set(),  # terminal
            "expired": set(),
        }
        allowed = valid_transitions.get(self.state, set())
        if new_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition from '{self.state}' to '{new_state}'"
            )
        self.state = new_state
        self.updated_at = _now_iso()

    def mark_built(self) -> None:
        self._transition("built")

    def mark_finalized(self) -> None:
        self._transition("finalized")

    def mark_compacted(self) -> None:
        self._transition("compacted")

    def mark_expired(self) -> None:
        self._transition("expired")


# ---------------------------------------------------------------------------
# Segment store (in-memory with optional persistence hooks)
# ---------------------------------------------------------------------------


class SegmentStore:
    """Simple in-memory store for segments.

    Provides add, get, list, and delete operations. Can be extended
    to use SQLite or another backend.
    """

    def __init__(self) -> None:
        self._segments: Dict[str, Segment] = {}

    def add(self, segment: Segment) -> Segment:
        self._segments[segment.segment_id] = segment
        return segment

    def get(self, segment_id: str) -> Optional[Segment]:
        return self._segments.get(segment_id)

    def require(self, segment_id: str) -> Segment:
        seg = self.get(segment_id)
        if seg is None:
            raise SegmentNotFoundError(f"Segment '{segment_id}' not found")
        return seg

    def list(self, criterion_type: Optional[str] = None) -> List[Segment]:
        if criterion_type is not None:
            return [
                s for s in self._segments.values()
                if s.criterion_type == criterion_type
            ]
        return list(self._segments.values())

    def delete(self, segment_id: str) -> bool:
        if segment_id in self._segments:
            del self._segments[segment_id]
            return True
        return False


# ---------------------------------------------------------------------------
# Segmenter
# ---------------------------------------------------------------------------


class Segmenter:
    """Segment causal ledger events according to a SegmentationPolicy.

    The segmenter can be configured with a required capability that must
    be present in the capability proof provided to segment().

    Authority-bearing operations (segment, finalize, compact) check for
    required capabilities.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        segment_store: Optional[SegmentStore] = None,
        required_capability: Optional[str] = "segment.read",
    ) -> None:
        self._ledger = ledger
        self._store = segment_store or SegmentStore()
        self._required_capability = required_capability

    def _check_authority(
        self,
        capability_proof: Optional[Dict[str, Any]],
    ) -> None:
        if self._required_capability and capability_proof is None:
            raise AuthorizationError(
                "Capability proof required for segmentation operation"
            )
        if capability_proof is not None:
            caps = capability_proof.get("capabilities", [])
            if self._required_capability and self._required_capability not in caps:
                raise AuthorizationError(
                    f"Capability proof must include "
                    f"'{self._required_capability}'"
                )

    def segment(
        self,
        policy: SegmentationPolicy,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> List[Segment]:
        """Segment events from the ledger according to the given policy.

        Args:
            policy: The segmentation policy defining criteria.
            capability_proof: Optional proof of authority.

        Returns:
            The list of created segments.

        Raises:
            AuthorizationError: If the capability proof is insufficient.
            InvalidSegmentationPolicyError: If the policy is invalid.
        """
        self._check_authority(capability_proof)
        if not policy.criteria:
            raise InvalidSegmentationPolicyError("Policy must have at least one criterion")

        # Clear any existing segments from this session? We'll keep them
        # because the store is persistent. We'll create new segments based
        # on the policy. Overwrite previous segments for the same criterion?
        # Simpler: clear all segments before re-segmenting.
        # But we don't want to clear segments not produced by this policy.
        # I will generate a set of segments and return them, but not clear
        # the store entirely. For now, we'll create new segments and add them.
        # To avoid duplicates, we'll generate unique ids and add them.
        events = self._ledger.replay()
        if not events:
            return []

        segments_map: Dict[str, Segment] = {}

        for event in events:
            for criterion in policy.criteria:
                if criterion.type == "compaction_policy":
                    # Compaction_policy criteria are handled per policy, not per event.
                    continue
                if criterion.matches(event):
                    # Build a key from criterion type and value to group events
                    key = f"{criterion.type}:{criterion.value}"
                    if key not in segments_map:
                        seg = Segment(
                            segment_id=_generate_id(),
                            criterion_type=criterion.type,
                            criterion_value=criterion.value,
                            state="collecting",
                        )
                        segments_map[key] = seg
                        self._store.add(seg)
                    seg = segments_map[key]
                    if event.event_id not in seg.event_ids:
                        seg.event_ids.append(event.event_id)

        # Handle compaction_policy: create one segment per compaction policy
        for criterion in policy.criteria:
            if criterion.type == "compaction_policy":
                seg = Segment(
                    segment_id=_generate_id(),
                    criterion_type=criterion.type,
                    criterion_value=criterion.value,
                    state="collecting",
                    metadata={"compaction_policy_ref": criterion.value},
                )
                # Populate it with all event IDs that are not yet compacted?
                # We'll just add all event IDs from the ledger for simplicity.
                for event in events:
                    seg.event_ids.append(event.event_id)
                self._store.add(seg)
                segments_map[f"compaction_policy:{criterion.value}"] = seg

        # Mark all created segments as "built"
        for seg in segments_map.values():
            if seg.state == "collecting":
                seg.mark_built()

        return list(segments_map.values())

    def finalize_segment(
        self,
        segment_id: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> Segment:
        """Finalize a segment so no further events can be added.

        Args:
            segment_id: The segment to finalize.
            capability_proof: Required authority proof.

        Returns:
            The updated segment.

        Raises:
            SegmentNotFoundError: If the segment doesn't exist.
            AuthorizationError: If the capability proof fails.
            InvalidStateTransitionError: If the segment is not in 'built' state.
        """
        self._check_authority(capability_proof)
        segment = self._store.require(segment_id)
        segment.mark_finalized()
        return segment

    def compact_segment(
        self,
        segment_id: str,
        compactor: Any,  # expected to be EventCompactor from ledger_and_event_compaction
        grant: Any,  # a valid wallet grant for compactor
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> Segment:
        """Compact the events in a segment using an external EventCompactor.

        Requires the segment to be in 'built' or 'finalized' state and the
        caller to hold appropriate authority.

        Args:
            segment_id: The segment to compact.
            compactor: An EventCompactor instance.
            grant: A capability grant authorizing compaction for the intent.
            capability_proof: Optional proof for segmentation authority.

        Returns:
            The updated segment (state = compacted).

        Raises:
            AuthorizationError: If capability proof fails.
            SegmentNotFoundError: If segment does not exist.
            InvalidStateTransitionError: If segment is not in a compactable state.
        """
        self._check_authority(capability_proof)
        segment = self._store.require(segment_id)
        if segment.state not in ("built", "finalized"):
            raise InvalidStateTransitionError(
                f"Segment must be in 'built' or 'finalized' state to compact, "
                f"currently {segment.state!r}"
            )
        # The compactor might need an intent_id; we can extract from the first
        # event or default to "segment-intent". We'll use segment_id as a fake
        # intent for compaction purposes.
        try:
            snapshot = compactor.compact_intent(
                ledger=self._ledger,
                intent_id=segment_id,  # treat segment as an intent for compaction
                grant=grant,
                actor_id="event_log_segmentation.compact",
            )
        except Exception as e:
            raise SegmentationError(f"Compaction failed for segment {segment_id}: {e}") from e

        segment.metadata["compaction_snapshot_id"] = snapshot.snapshot_id
        segment.mark_compacted()
        return segment

    def get_segment(self, segment_id: str) -> Optional[Segment]:
        return self._store.get(segment_id)

    def list_segments(self, criterion_type: Optional[str] = None) -> List[Segment]:
        return self._store.list(criterion_type)

    # Serialisation helpers for the whole set of segments
    def to_dicts(self) -> List[dict]:
        """Return a list of segment dicts."""
        return [s.to_dict() for s in self._store.list()]

    @classmethod
    def from_dicts(
        cls,
        ledger: CausalLedger,
        data: List[dict],
    ) -> Segmenter:
        """Reconstruct a Segmenter from a list of segment dicts."""
        segmenter = cls(ledger)
        for d in data:
            segment = Segment.from_dict(d)
            segmenter._store.add(segment)
        return segmenter


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())
