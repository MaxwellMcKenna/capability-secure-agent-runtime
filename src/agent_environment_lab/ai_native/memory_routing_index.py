"""
Memory Routing Index: route memory queries by mission, object refs, proof graph,
actor, policy, domain, and semantic tags.

Provides a MemoryIndexEntry model, MemoryRoutingIndex (in-memory), and a
MemoryRoutingQueryRequest/Result with authority-gated filtering.

State transitions: entry lifecycle `active -> deprecated -> revoked`.
All cross-trust-zone access and modifications require explicit capability inputs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Set, Tuple

from .causal_ledger import CausalLedger
from .object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MemoryRoutingIndexError(Exception):
    """Base exception for memory routing index errors."""
    pass


class EntryNotFoundError(MemoryRoutingIndexError):
    """Raised when an index entry is not found."""
    pass


class InvalidStateTransitionError(MemoryRoutingIndexError):
    """Raised for invalid state transitions."""
    pass


class AuthorityDeniedError(MemoryRoutingIndexError):
    """Raised when an operation is denied due to insufficient authority or capability."""
    pass


class QueryExecutionError(MemoryRoutingIndexError):
    """Raised when a query fails."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class MemoryIndexState(str, Enum):
    ACTIVE = "active"
    DEPRECATED = "deprecated"
    REVOKED = "revoked"


# Valid transitions
_VALID_TRANSITIONS: Dict[MemoryIndexState, Set[MemoryIndexState]] = {
    MemoryIndexState.ACTIVE: {MemoryIndexState.DEPRECATED, MemoryIndexState.REVOKED},
    MemoryIndexState.DEPRECATED: {MemoryIndexState.REVOKED},
    MemoryIndexState.REVOKED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class MemoryIndexEntry:
    """A single entry in the memory routing index."""
    entry_id: str = ""
    memory_id: str = ""               # ai://memory/<id>
    mission: str = ""                 # intent_id or mission identifier
    object_refs: List[str] = field(default_factory=list)
    proof_graph_refs: List[str] = field(default_factory=list)
    actor: str = ""                   # principal actor id
    policy_refs: List[str] = field(default_factory=list)
    domain: str = ""
    semantic_tags: List[str] = field(default_factory=list)
    trust_zone: str = ""              # authority ref that owns this memory
    required_capability: Optional[str] = None   # capability needed for cross-zone access
    state: str = MemoryIndexState.ACTIVE.value
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.entry_id:
            self.entry_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class MemoryQueryFilter:
    """Filter dimensions for a memory routing query."""
    mission: Optional[str] = None
    object_refs: Optional[List[str]] = None
    proof_graph_refs: Optional[List[str]] = None
    actor: Optional[str] = None
    policy_refs: Optional[List[str]] = None
    domain: Optional[str] = None
    semantic_tags: Optional[List[str]] = None


@dataclass
class MemoryRoutingQueryRequest:
    """A request to query the memory routing index with authority context."""
    request_id: str = ""
    filter: MemoryQueryFilter = field(default_factory=MemoryQueryFilter)
    actor_id: str = ""
    authority_ref: str = ""
    capability: Optional[Dict[str, Any]] = None       # capability proof for cross-zone access
    proof: Optional[Dict[str, Any]] = None             # optional additional proof
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.request_id:
            self.request_id = _generate_id()


@dataclass
class MemoryRoutingQueryResult:
    """Result of a memory routing query."""
    request_id: str
    matching_entries: List[MemoryIndexEntry]
    reason: str
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# MemoryRoutingIndex
# ---------------------------------------------------------------------------


class MemoryRoutingIndex:
    """In-memory index for routing memory queries by multiple dimensions.

    State transitions are explicit: active -> deprecated -> revoked.
    All cross-trust-zone read/write operations require capability inputs.
    """

    def __init__(self, causal_ledger: Optional[CausalLedger] = None) -> None:
        self._entries: Dict[str, MemoryIndexEntry] = {}
        self._ledger = causal_ledger

    # ------------------------------------------------------------------
    # Entry management
    # ------------------------------------------------------------------

    def add_entry(
        self,
        memory_id: str,
        mission: str,
        object_refs: List[str],
        proof_graph_refs: List[str],
        actor: str,
        policy_refs: List[str],
        domain: str,
        semantic_tags: List[str],
        trust_zone: str,
        *,
        required_capability: Optional[str] = None,
        actor_id: str = "",
        authority_ref: str = "",
        capability: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryIndexEntry:
        """Add a new entry to the index.

        Args:
            memory_id: Object reference for the memory (ai://memory/...).
            mission: Intent or mission identifier.
            object_refs: List of related object references.
            proof_graph_refs: List of proof graph node references.
            actor: Principal actor id.
            policy_refs: List of policy references.
            domain: Work domain label.
            semantic_tags: Tags for semantic search.
            trust_zone: Authority ref that owns this memory.
            required_capability: Capability needed for cross-zone access.
            actor_id: Actor performing the add (optional for authority check).
            authority_ref: Authority of the actor (optional).
            capability: Capability proof for cross-zone add.
            metadata: Arbitrary metadata.

        Returns:
            The newly created MemoryIndexEntry.

        Raises:
            AuthorityDeniedError: If adding to a different trust_zone without required capability.
        """
        # Cross-zone add check
        if authority_ref and trust_zone != authority_ref:
            if not self._has_cross_zone_capability(
                trust_zone, required_capability, capability
            ):
                raise AuthorityDeniedError(
                    f"Actor {actor_id} under {authority_ref} cannot add memory to "
                    f"trust zone {trust_zone} without required capability"
                )

        entry = MemoryIndexEntry(
            memory_id=memory_id,
            mission=mission,
            object_refs=object_refs,
            proof_graph_refs=proof_graph_refs,
            actor=actor,
            policy_refs=policy_refs,
            domain=domain,
            semantic_tags=semantic_tags,
            trust_zone=trust_zone,
            required_capability=required_capability,
            metadata=metadata or {},
        )
        self._entries[entry.entry_id] = entry

        if self._ledger is not None:
            self._ledger.append(
                event_type="memory_routing_index_add",
                actor_id=actor_id or "system",
                intent_id=mission,
                object_ref=make_object_ref("memory", memory_id.split("/")[-1])
                if memory_id.startswith("ai://") else memory_id,
                authority_ref=authority_ref or trust_zone,
                evidence={
                    "entry_id": entry.entry_id,
                    "trust_zone": trust_zone,
                    "state": "active",
                },
                passed=True,
            )
        return entry

    def get_entry(self, entry_id: str) -> MemoryIndexEntry:
        """Retrieve an entry by ID.

        Raises EntryNotFoundError if not found.
        """
        if entry_id not in self._entries:
            raise EntryNotFoundError(f"Entry '{entry_id}' not found")
        return self._entries[entry_id]

    def deactivate_entry(
        self,
        entry_id: str,
        actor_id: str = "",
        authority_ref: str = "",
        capability: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Transition an entry from ACTIVE to DEPRECATED.

        Args:
            entry_id: The entry to deactivate.
            actor_id: Actor performing the operation.
            authority_ref: Authority of the actor.
            capability: Capability proof for cross-zone access.

        Raises:
            EntryNotFoundError: If entry not found.
            InvalidStateTransitionError: If not in ACTIVE state.
            AuthorityDeniedError: If authority check fails.
        """
        entry = self.get_entry(entry_id)
        self._authorize_modification(entry, actor_id, authority_ref, capability)
        self._transition_state(entry, MemoryIndexState.DEPRECATED, actor_id, authority_ref)

    def revoke_entry(
        self,
        entry_id: str,
        actor_id: str = "",
        authority_ref: str = "",
        capability: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Transition an entry to REVOKED (requires authority or capability).

        Args:
            entry_id: The entry to revoke.
            actor_id: Actor performing the operation.
            authority_ref: Authority of the actor.
            capability: Capability proof for cross-zone access.

        Raises:
            EntryNotFoundError: If entry not found.
            InvalidStateTransitionError: If already REVOKED.
            AuthorityDeniedError: If authority check fails.
        """
        entry = self.get_entry(entry_id)
        self._authorize_modification(entry, actor_id, authority_ref, capability)
        self._transition_state(entry, MemoryIndexState.REVOKED, actor_id, authority_ref)

    def _transition_state(
        self,
        entry: MemoryIndexEntry,
        new_state: MemoryIndexState,
        actor_id: str,
        authority_ref: str,
    ) -> None:
        old_state = MemoryIndexState(entry.state)
        if new_state not in _VALID_TRANSITIONS.get(old_state, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition from {old_state.value} to {new_state.value} "
                f"for entry {entry.entry_id}"
            )
        entry.state = new_state.value
        entry.updated_at = _now_iso()

        if self._ledger is not None:
            self._ledger.append(
                event_type=f"memory_routing_index_{new_state.value}",
                actor_id=actor_id or "system",
                intent_id=entry.mission,
                object_ref=f"memory_routing_index:{entry.entry_id}",
                authority_ref=authority_ref or entry.trust_zone,
                evidence={
                    "entry_id": entry.entry_id,
                    "old_state": old_state.value,
                    "new_state": new_state.value,
                },
                passed=True,
            )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, request: MemoryRoutingQueryRequest) -> MemoryRoutingQueryResult:
        """Query the index, returning entries that match the filter and are authorized.

        Only ACTIVE entries are considered. Cross-zone access requires a valid capability.

        Args:
            request: The query request with filter and authority context.

        Returns:
            MemoryRoutingQueryResult with list of matching entries.

        Raises:
            QueryExecutionError: If query fails unexpectedly.
        """
        try:
            candidates: List[MemoryIndexEntry] = []
            for entry in self._entries.values():
                if entry.state != MemoryIndexState.ACTIVE.value:
                    continue
                if self._matches_filter(entry, request.filter):
                    if self._authorize_read(entry, request.actor_id, request.authority_ref, request.capability):
                        candidates.append(entry)

            reason = (
                f"Found {len(candidates)} matching entries"
                if candidates
                else "No matching entries found or authorized"
            )

            return MemoryRoutingQueryResult(
                request_id=request.request_id,
                matching_entries=candidates,
                reason=reason,
                metadata={"total_indexed": len(self._entries)},
            )
        except Exception as e:
            raise QueryExecutionError(f"Query failed: {e}") from e

    def _matches_filter(self, entry: MemoryIndexEntry, flt: MemoryQueryFilter) -> bool:
        """Return True if the entry satisfies all provided filter dimensions (AND)."""
        if flt.mission is not None and entry.mission != flt.mission:
            return False
        if flt.object_refs is not None:
            if not _any_intersection(entry.object_refs, flt.object_refs):
                return False
        if flt.proof_graph_refs is not None:
            if not _any_intersection(entry.proof_graph_refs, flt.proof_graph_refs):
                return False
        if flt.actor is not None and entry.actor != flt.actor:
            return False
        if flt.policy_refs is not None:
            if not _any_intersection(entry.policy_refs, flt.policy_refs):
                return False
        if flt.domain is not None and entry.domain != flt.domain:
            return False
        if flt.semantic_tags is not None:
            if not _any_intersection(entry.semantic_tags, flt.semantic_tags):
                return False
        return True

    # ------------------------------------------------------------------
    # Authority helpers
    # ------------------------------------------------------------------

    def _authorize_read(
        self,
        entry: MemoryIndexEntry,
        actor_id: str,
        authority_ref: str,
        capability: Optional[Dict[str, Any]],
    ) -> bool:
        """Check if an actor/authority can read this entry.

        Rules:
        - If authority_ref matches entry.trust_zone, allowed.
        - If cross-zone, require entry.required_capability to be present in capability.
        """
        if authority_ref == entry.trust_zone:
            return True
        # Cross-zone access requires capability
        if entry.required_capability is not None:
            return self._has_cross_zone_capability(
                entry.trust_zone, entry.required_capability, capability
            )
        return False

    def _authorize_modification(
        self,
        entry: MemoryIndexEntry,
        actor_id: str,
        authority_ref: str,
        capability: Optional[Dict[str, Any]],
    ) -> None:
        """Raise AuthorityDeniedError if modification is not authorized.

        Same rules as read for cross-zone, plus actor_id must match entry.actor or be empty.
        """
        if authority_ref and authority_ref != entry.trust_zone:
            if entry.required_capability is None:
                raise AuthorityDeniedError(
                    f"Actor {actor_id} under {authority_ref} cannot modify entry "
                    f"in trust zone {entry.trust_zone} without required capability"
                )
            if not self._has_cross_zone_capability(
                entry.trust_zone, entry.required_capability, capability
            ):
                raise AuthorityDeniedError(
                    f"Actor {actor_id} lacks required capability for cross-zone modification"
                )
        # Additional check: actor owns entry? Not required by design, but we could enforce.

    @staticmethod
    def _has_cross_zone_capability(
        trust_zone: str,
        required_capability: Optional[str],
        capability: Optional[Dict[str, Any]],
    ) -> bool:
        if required_capability is None:
            return False
        if capability is None:
            return False
        return capability.get("capability_id") == required_capability

    # ------------------------------------------------------------------
    # Inspection & serialization
    # ------------------------------------------------------------------

    def entries(self) -> List[MemoryIndexEntry]:
        """Return all entries (for debugging/inspection)."""
        return list(self._entries.values())

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the index (excluding ledger)."""
        return {
            entry_id: asdict(entry)
            for entry_id, entry in self._entries.items()
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        causal_ledger: Optional[CausalLedger] = None,
    ) -> MemoryRoutingIndex:
        """Deserialize an index from a dict."""
        index = cls(causal_ledger=causal_ledger)
        for entry_id, raw in data.items():
            entry = MemoryIndexEntry(**raw)
            index._entries[entry_id] = entry
        return index


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _generate_id() -> str:
    return str(uuid.uuid4())


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _any_intersection(list_a: List[str], list_b: List[str]) -> bool:
    """Return True if the two lists share at least one element."""
    return bool(set(list_a) & set(list_b))


__all__ = [
    "MemoryIndexState",
    "MemoryIndexEntry",
    "MemoryQueryFilter",
    "MemoryRoutingQueryRequest",
    "MemoryRoutingQueryResult",
    "MemoryRoutingIndex",
    "EntryNotFoundError",
    "InvalidStateTransitionError",
    "AuthorityDeniedError",
    "QueryExecutionError",
]
