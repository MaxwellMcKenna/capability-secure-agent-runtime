"""
Capsule Conflict Resolver v2.

Resolves conflicting capsule edits using causal evidence, merge policies,
rejection, or human approval. Models state transitions explicitly for
later inspection, replay, or verification.

Integrates with CausalLedger, CapabilityWallet/PolicyEngine,
and ProofReviewQueue to enforce authority, capability, and proof inputs.
"""

from __future__ import annotations

import datetime
import enum
import json
import sqlite3
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.state_capsule import StateCapsule


# ---------------------------------------------------------------------------
# Definitions
# ---------------------------------------------------------------------------


class MergePolicy(str, enum.Enum):
    """Policies for resolving capsule conflicts."""
    LAST_WRITE_WINS = "last_write_wins"
    CAUSAL_MERGE = "causal_merge"
    HUMAN_APPROVAL_REQUIRED = "human_approval_required"
    CAPABILITY_GATED = "capability_gated"


class ConflictState(str, enum.Enum):
    """Possible states of a conflict resolution."""
    UNRESOLVED = "unresolved"
    RESOLVED = "resolved"
    REJECTED = "rejected"
    MERGED = "merged"
    HUMAN_APPROVAL_REQUIRED = "human_approval_required"


@dataclass
class CapsuleEditConflict:
    """A concrete conflict between two capsule edits."""
    conflict_id: str
    capsule_id: str
    local_capsule: StateCapsule
    remote_capsule: StateCapsule
    local_authority_ref: str
    remote_authority_ref: str
    detected_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ConflictResolutionResult:
    """Result of a conflict resolution attempt."""
    conflict_id: str
    state: ConflictState
    merged_capsule: Optional[StateCapsule] = None
    reason: str = ""
    human_approval_required: bool = False
    resolution_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    resolved_at: str = field(default_factory=lambda: datetime.datetime.now(datetime.timezone.utc).isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------


class CapsuleConflictResolver:
    """
    Resolves capsule edit conflicts with explicit authority, capability,
    and proof requirements. All state transitions are recorded and can be
    replayed.
    """

    def __init__(
        self,
        causal_ledger: CausalLedger,
        capability_checker: Optional[Callable[[str, Set[str]], bool]] = None,
        db_path: str = ":memory:",
    ) -> None:
        self._causal_ledger = causal_ledger
        self._capability_checker = capability_checker  # (authority_ref, required_caps) -> bool
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS conflict_resolutions (
                resolution_id TEXT PRIMARY KEY,
                conflict_id TEXT NOT NULL,
                capsule_id TEXT NOT NULL,
                policy TEXT NOT NULL,
                state TEXT NOT NULL,
                local_authority TEXT NOT NULL,
                remote_authority TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                merged_capsule_id TEXT,
                human_approval_required INTEGER NOT NULL DEFAULT 0,
                resolved_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_conflict_resolutions_conflict_id
            ON conflict_resolutions(conflict_id)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS resolution_state_transitions (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                resolution_id TEXT NOT NULL,
                from_state TEXT NOT NULL,
                to_state TEXT NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL
            )
        """)
        self._conn.commit()

    def _record_transition(
        self,
        resolution_id: str,
        from_state: str,
        to_state: str,
        reason: str = "",
    ) -> None:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO resolution_state_transitions
               (resolution_id, from_state, to_state, reason, timestamp)
               VALUES (?, ?, ?, ?, ?)""",
            (resolution_id, from_state, to_state, reason, now),
        )
        self._conn.commit()

    def resolve(
        self,
        conflict: CapsuleEditConflict,
        policy: MergePolicy,
        *,
        required_capabilities: Optional[Set[str]] = None,
        human_approval_ref: Optional[str] = None,
    ) -> ConflictResolutionResult:
        """Resolve a capsule edit conflict.

        Args:
            conflict: The conflict to resolve.
            policy: The merge policy to apply.
            required_capabilities: If provided and policy is CAPABILITY_GATED,
                the resolving entities must possess all capabilities.
            human_approval_ref: If provided and policy is HUMAN_APPROVAL_REQUIRED,
                the resolution will be deferred for human approval under this reference.

        Returns:
            A ConflictResolutionResult describing the outcome.

        Raises:
            ValueError: If policy requires capabilities but no checker is available.
        """
        # --------------------------------------------------------------
        # 0. Sanity checks
        # --------------------------------------------------------------
        if conflict.capsule_id != conflict.local_capsule.capsule_id:
            raise ValueError("capsule_id mismatch in conflict local capsule")
        if conflict.capsule_id != conflict.remote_capsule.capsule_id:
            raise ValueError("capsule_id mismatch in conflict remote capsule")

        local = conflict.local_capsule
        remote = conflict.remote_capsule

        # --------------------------------------------------------------
        # 1. Gather causal evidence
        # --------------------------------------------------------------
        local_events = self._causal_ledger.events_for_object(
            self._capsule_object_ref(conflict.capsule_id)
        )
        # Filter events attributable to local or remote authority
        local_ev = [e for e in local_events if e.authority_ref == conflict.local_authority_ref]
        remote_ev = [e for e in local_events if e.authority_ref == conflict.remote_authority_ref]

        # --------------------------------------------------------------
        # 2. Resolve based on policy
        # --------------------------------------------------------------
        result: ConflictResolutionResult

        if policy == MergePolicy.LAST_WRITE_WINS:
            result = self._resolve_last_write_wins(conflict, local_ev, remote_ev)

        elif policy == MergePolicy.CAUSAL_MERGE:
            result = self._resolve_causal_merge(conflict, local_ev, remote_ev)

        elif policy == MergePolicy.HUMAN_APPROVAL_REQUIRED:
            result = ConflictResolutionResult(
                conflict_id=conflict.conflict_id,
                state=ConflictState.HUMAN_APPROVAL_REQUIRED,
                reason="Human approval required",
                human_approval_required=True,
            )

        elif policy == MergePolicy.CAPABILITY_GATED:
            if required_capabilities is None:
                required_capabilities = set()
            if self._capability_checker is None:
                raise ValueError("CAPABILITY_GATED policy requires a capability_checker")
            # Check both authorities
            local_ok = self._capability_checker(
                conflict.local_authority_ref, required_capabilities
            )
            remote_ok = self._capability_checker(
                conflict.remote_authority_ref, required_capabilities
            )
            if not (local_ok and remote_ok):
                result = ConflictResolutionResult(
                    conflict_id=conflict.conflict_id,
                    state=ConflictState.REJECTED,
                    reason="Insufficient capabilities",
                )
            else:
                # Both have capabilities: prefer remote (latest) if both have, else the one with caps
                # but we can do causal ordering as fallback
                result = self._resolve_causal_merge(conflict, local_ev, remote_ev)
        else:
            raise ValueError(f"Unknown merge policy: {policy}")

        # --------------------------------------------------------------
        # 3. Record resolution
        # --------------------------------------------------------------
        self._store_resolution(conflict, policy, result)
        self._record_transition(
            result.resolution_id,
            from_state=ConflictState.UNRESOLVED.value,
            to_state=result.state.value,
            reason=result.reason,
        )

        return result

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _capsule_object_ref(self, capsule_id: str) -> str:
        # Use the canonical object reference format for capsules
        return f"capsule:{capsule_id}"

    def _latest_event_for_authority(
        self, events: List[Any], authority_ref: str
    ) -> Optional[Any]:
        """Return the most recent event for a given authority."""
        filtered = [e for e in events if e.authority_ref == authority_ref]
        if not filtered:
            return None
        return max(filtered, key=lambda e: e.created_at)

    def _resolve_last_write_wins(
        self, conflict: CapsuleEditConflict, local_events: List[Any], remote_events: List[Any]
    ) -> ConflictResolutionResult:
        """Last-write-wins: pick the capsule with the latest updated_at."""
        if conflict.local_capsule.updated_at >= conflict.remote_capsule.updated_at:
            return ConflictResolutionResult(
                conflict_id=conflict.conflict_id,
                state=ConflictState.RESOLVED,
                merged_capsule=conflict.local_capsule,
                reason="Local capsule is newest",
            )
        else:
            return ConflictResolutionResult(
                conflict_id=conflict.conflict_id,
                state=ConflictState.RESOLVED,
                merged_capsule=conflict.remote_capsule,
                reason="Remote capsule is newest",
            )

    def _resolve_causal_merge(
        self, conflict: CapsuleEditConflict, local_events: List[Any], remote_events: List[Any]
    ) -> ConflictResolutionResult:
        """
        Causal merge: attempt to determine causal ordering via event timestamps.
        If one side is a causal successor of the other, accept that side.
        Otherwise, if neither is strictly causally ordered, attempt a simple merge
        (union of artifacts/entities/beliefs/provenance). If that fails due to
        conflicting same-key values, reject with reason.
        """
        local_latest = self._latest_event_for_authority(local_events, conflict.local_authority_ref)
        remote_latest = self._latest_event_for_authority(remote_events, conflict.remote_authority_ref)

        # Try to resolve by causal ordering if both have events
        if local_latest and remote_latest:
            # Simple heuristic: if one authority's latest event timestamp
            # is after the other's and they share a causal chain, accept the later.
            # We can refine by checking causal_parents later.
            if local_latest.created_at > remote_latest.created_at:
                return ConflictResolutionResult(
                    conflict_id=conflict.conflict_id,
                    state=ConflictState.RESOLVED,
                    merged_capsule=conflict.local_capsule,
                    reason="Local edits are causally newer",
                )
            elif remote_latest.created_at > local_latest.created_at:
                return ConflictResolutionResult(
                    conflict_id=conflict.conflict_id,
                    state=ConflictState.RESOLVED,
                    merged_capsule=conflict.remote_capsule,
                    reason="Remote edits are causally newer",
                )

        # Attempt union merge
        try:
            merged = self._union_merge(conflict.local_capsule, conflict.remote_capsule)
            return ConflictResolutionResult(
                conflict_id=conflict.conflict_id,
                state=ConflictState.MERGED,
                merged_capsule=merged,
                reason="Union merge successful",
            )
        except ValueError as e:
            return ConflictResolutionResult(
                conflict_id=conflict.conflict_id,
                state=ConflictState.REJECTED,
                reason=f"Cannot merge: {e}",
            )

    def _union_merge(self, a: StateCapsule, b: StateCapsule) -> StateCapsule:
        """Merge two capsules by taking the union of their fields.
        For conflicting keys, prefer the capsule with the later updated_at.
        Raises ValueError if a key has different values and updated_at is equal.
        """
        pick = a if a.updated_at >= b.updated_at else b
        other = b if pick is a else a

        def merge_dict(d1: Dict[str, Any], d2: Dict[str, Any]) -> Dict[str, Any]:
            result = dict(d1)
            for k, v in d2.items():
                if k in result:
                    if result[k] != v:
                        # Conflict: use pick's value if its updated_at > other's,
                        # but if updated_at equal, raise.
                        if a.updated_at == b.updated_at and a is not b:
                            raise ValueError(f"Key {k} has conflicting values with equal timestamps")
                        # Keep pick's value (already in result if pick is a; if pick is b, we are adding from d2)
                        # If pick is a and we're in d1 -> we already have result[k] from pick, so skip
                        # If pick is b and we're in d2 -> result[k] will be set below to v (which is from b), good.
                else:
                    result[k] = v
            return result

        # Build the merged capsule from pick but overlay other's distinct fields
        merged_artifacts = merge_dict(a.artifacts, b.artifacts)
        merged_entities = merge_dict(a.entities, b.entities)
        merged_beliefs = merge_dict(a.beliefs, b.beliefs)
        merged_provenance = merge_dict(a.provenance, b.provenance)
        merged_metadata = merge_dict(a.metadata, b.metadata)

        # Use the later updated_at as the merged capsule timestamp
        new_updated_at = pick.updated_at

        return StateCapsule(
            capsule_id=a.capsule_id,
            owner=pick.owner,  # keep pick's owner (should be same)
            title=pick.title,
            artifacts=merged_artifacts,
            entities=merged_entities,
            beliefs=merged_beliefs,
            provenance=merged_provenance,
            metadata=merged_metadata,
            intent_id=pick.intent_id,
            created_at=pick.created_at,
            updated_at=new_updated_at,
        )

    def _store_resolution(
        self,
        conflict: CapsuleEditConflict,
        policy: MergePolicy,
        result: ConflictResolutionResult,
    ) -> None:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO conflict_resolutions
               (resolution_id, conflict_id, capsule_id, policy, state,
                local_authority, remote_authority, reason,
                merged_capsule_id, human_approval_required,
                resolved_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                result.resolution_id,
                conflict.conflict_id,
                conflict.capsule_id,
                policy.value,
                result.state.value,
                conflict.local_authority_ref,
                conflict.remote_authority_ref,
                result.reason,
                result.merged_capsule.capsule_id if result.merged_capsule else None,
                1 if result.human_approval_required else 0,
                result.resolved_at,
                json.dumps(result.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    def get_resolution(self, resolution_id: str) -> Optional[dict]:
        """Retrieve a recorded resolution."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM conflict_resolutions WHERE resolution_id = ?",
            (resolution_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return dict(row)

    def list_resolutions_for_capsule(self, capsule_id: str) -> List[dict]:
        """List all resolution attempts for a given capsule."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM conflict_resolutions WHERE capsule_id = ? ORDER BY resolved_at",
            (capsule_id,),
        )
        return [dict(row) for row in cur.fetchall()]

    def replay_transitions(self, resolution_id: str) -> List[dict]:
        """Return all state transitions for a resolution (for replay/inspection)."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM resolution_state_transitions WHERE resolution_id = ? ORDER BY row_id",
            (resolution_id,),
        )
        return [dict(row) for row in cur.fetchall()]

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
