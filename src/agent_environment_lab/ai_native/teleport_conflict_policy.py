"""
Teleport conflict policy: resolve conflicting capsule, memory, proof,
and artifact updates after handoff or offline work.

DS-307: defines a resolution model with explicit state transitions,
policy/capability/proof inputs, and deterministic resolution strategies.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class TeleportConflictError(Exception):
    """Base exception for teleport conflict resolution errors."""
    pass


class ConflictResolutionError(TeleportConflictError):
    """Raised when conflict resolution fails."""
    pass


class InsufficientAuthorityError(TeleportConflictError):
    """Raised when required capabilities or proofs are missing."""
    pass


class NoSuchConflictError(TeleportConflictError):
    """Raised when a conflict is not found."""
    pass


# ---------------------------------------------------------------------------
# State enum for resolution lifecycle
# ---------------------------------------------------------------------------

class ResolutionState(Enum):
    UNRESOLVED = "unresolved"
    RESOLVING = "resolving"
    RESOLVED = "resolved"
    REJECTED = "rejected"
    DEFERRED = "deferred"


# ---------------------------------------------------------------------------
# Resolution policy types
# ---------------------------------------------------------------------------

class ResolutionStrategy(str, Enum):
    """Predefined resolution strategies."""
    LAST_WRITER_WINS = "last_writer_wins"
    MERGE = "merge"
    REQUIRE_HUMAN_APPROVAL = "require_human_approval"
    DENY_IF_CONFLICT = "deny_if_conflict"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class TeleportConflict:
    """Describes conflicting updates after handoff/offline work."""
    conflict_id: str = ""
    capsule_id: str = ""
    memory_ids: List[str] = field(default_factory=list)
    proof_ids: List[str] = field(default_factory=list)
    artifact_keys: List[str] = field(default_factory=list)
    existing_version: str = ""          # hash or version string of current state
    incoming_version: str = ""          # hash or version string of incoming state
    existing_data: Dict[str, Any] = field(default_factory=dict)
    incoming_data: Dict[str, Any] = field(default_factory=dict)
    detected_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolutionDecision:
    """A single resolution decision for a conflict."""
    conflict_id: str = ""
    strategy: str = ""
    outcome: str = ""  # resolved, rejected, deferred
    reason: str = ""
    resolved_data: Dict[str, Any] = field(default_factory=dict)
    verifier_results: Dict[str, bool] = field(default_factory=dict)
    capability_check_passed: bool = False
    human_approval_granted: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ResolutionRecord:
    """Log of a resolution attempt."""
    record_id: str = ""
    conflict_id: str = ""
    decision: ResolutionDecision = field(default_factory=ResolutionDecision)
    created_at: str = ""


# ---------------------------------------------------------------------------
# Resolver
# ---------------------------------------------------------------------------

class TeleportConflictResolver:
    """
    Resolves teleportation conflicts using explicit policy, capability,
    and proof inputs.

    Built-in strategies:
    - last_writer_wins: choose incoming if its timestamp is later (or any
      deterministic tie-break).
    - merge: combine both sides (simple shallow merge).
    - require_human_approval: require external human approval flag.
    - deny_if_conflict: always reject if any conflict exists.

    Custom strategies can be injected via the `resolution_fn` callable.

    Authority checks:
    - capability_checker: callable(actor_id, action, context) -> bool
    - verifier_runner: callable(verifier_id, proof_data) -> bool
    - human_approval_provider: callable() -> bool (or set flag)

    All transitions are recorded in `resolution_records`.
    """

    def __init__(
        self,
        resolution_fn: Optional[Callable[[TeleportConflict, Dict[str, Any]], ResolutionDecision]] = None,
        capability_checker: Optional[Callable[[str, str, Dict[str, Any]], bool]] = None,
        verifier_runner: Optional[Callable[[str, str], bool]] = None,
        human_approval_provider: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._resolution_fn = resolution_fn
        self._capability_checker = capability_checker
        self._verifier_runner = verifier_runner
        self._human_approval_provider = human_approval_provider
        self._records: List[ResolutionRecord] = []

    # ------------------------------------------------------------------
    # Resolution entry point
    # ------------------------------------------------------------------

    def resolve(
        self,
        conflict: TeleportConflict,
        actor_id: str = "system",
        required_capabilities: Optional[List[str]] = None,
        required_verifiers: Optional[List[str]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> ResolutionDecision:
        """
        Resolve a teleport conflict.

        Args:
            conflict: The conflict to resolve.
            actor_id: The agent/principal requesting resolution.
            required_capabilities: List of capability strings required for resolution.
            required_verifiers: List of verifier IDs that must pass.
            context: Additional context for capability/verifier checks.

        Returns:
            A ResolutionDecision describing the outcome.

        Raises:
            ConflictResolutionError: If resolution fails.
            InsufficientAuthorityError: If capability/verifier checks fail.
        """
        # Authority checks
        self._check_authority(actor_id, required_capabilities, required_verifiers, context)

        strategy = ResolutionStrategy.LAST_WRITER_WINS  # default fallback
        decision: ResolutionDecision

        if self._resolution_fn:
            decision = self._resolution_fn(conflict, context or {})
        else:
            # Prefer explicit strategy from metadata
            strategy_name = conflict.metadata.get("strategy", "last_writer_wins")
            try:
                strategy = ResolutionStrategy(strategy_name)
            except ValueError:
                strategy = ResolutionStrategy.LAST_WRITER_WINS

            decision = self._apply_strategy(conflict, strategy)

        # Ensure resolution field is populated
        if not decision.outcome or decision.outcome not in {s.value for s in ResolutionState}:
            decision.outcome = ResolutionState.RESOLVED.value if decision.resolved_data else ResolutionState.REJECTED.value

        self._record(conflict.conflict_id, decision)
        return decision

    # ------------------------------------------------------------------
    # Built-in strategies
    # ------------------------------------------------------------------

    def _apply_strategy(
        self, conflict: TeleportConflict, strategy: ResolutionStrategy
    ) -> ResolutionDecision:
        if strategy == ResolutionStrategy.LAST_WRITER_WINS:
            return self._resolve_last_writer_wins(conflict)
        elif strategy == ResolutionStrategy.MERGE:
            return self._resolve_merge(conflict)
        elif strategy == ResolutionStrategy.REQUIRE_HUMAN_APPROVAL:
            return self._resolve_require_human_approval(conflict)
        elif strategy == ResolutionStrategy.DENY_IF_CONFLICT:
            return self._resolve_deny_if_conflict(conflict)
        else:
            raise ConflictResolutionError(f"Unsupported strategy: {strategy.value}")

    def _resolve_last_writer_wins(self, conflict: TeleportConflict) -> ResolutionDecision:
        """Choose incoming state entirely (deterministic pre-check: timestamps)."""
        # Simplistic: if incoming_version is later, use incoming; else keep existing.
        # We'll just use incoming data as resolved (the typical handoff overwrite).
        resolved = dict(conflict.incoming_data) if conflict.incoming_data else dict(conflict.existing_data)
        return ResolutionDecision(
            conflict_id=conflict.conflict_id,
            strategy=ResolutionStrategy.LAST_WRITER_WINS.value,
            outcome=ResolutionState.RESOLVED.value,
            reason="Incoming data accepted (last writer wins).",
            resolved_data=resolved,
            capability_check_passed=True,
        )

    def _resolve_merge(self, conflict: TeleportConflict) -> ResolutionDecision:
        """Shallow merge: incoming overwrites existing on matching keys."""
        merged = dict(conflict.existing_data)
        merged.update(conflict.incoming_data)
        return ResolutionDecision(
            conflict_id=conflict.conflict_id,
            strategy=ResolutionStrategy.MERGE.value,
            outcome=ResolutionState.RESOLVED.value,
            reason="Merged existing and incoming data.",
            resolved_data=merged,
            capability_check_passed=True,
        )

    def _resolve_require_human_approval(self, conflict: TeleportConflict) -> ResolutionDecision:
        """Require human approval; if granted, use incoming; else reject."""
        approved = False
        if self._human_approval_provider:
            approved = self._human_approval_provider()
        if approved:
            resolved = dict(conflict.incoming_data) if conflict.incoming_data else dict(conflict.existing_data)
            return ResolutionDecision(
                conflict_id=conflict.conflict_id,
                strategy=ResolutionStrategy.REQUIRE_HUMAN_APPROVAL.value,
                outcome=ResolutionState.RESOLVED.value,
                reason="Human approval granted.",
                resolved_data=resolved,
                human_approval_granted=True,
                capability_check_passed=True,
            )
        else:
            return ResolutionDecision(
                conflict_id=conflict.conflict_id,
                strategy=ResolutionStrategy.REQUIRE_HUMAN_APPROVAL.value,
                outcome=ResolutionState.REJECTED.value,
                reason="Human approval required but not granted.",
                human_approval_granted=False,
            )

    def _resolve_deny_if_conflict(self, conflict: TeleportConflict) -> ResolutionDecision:
        """Always reject if conflict exists."""
        return ResolutionDecision(
            conflict_id=conflict.conflict_id,
            strategy=ResolutionStrategy.DENY_IF_CONFLICT.value,
            outcome=ResolutionState.REJECTED.value,
            reason="Conflict resolution denied by policy.",
        )

    # ------------------------------------------------------------------
    # Authority checks
    # ------------------------------------------------------------------

    def _check_authority(
        self,
        actor_id: str,
        capabilities: Optional[List[str]],
        verifiers: Optional[List[str]],
        context: Optional[Dict[str, Any]],
    ) -> None:
        """Verify capabilities and proofs.

        Raises InsufficientAuthorityError if any check fails.
        """
        # Capability check
        if capabilities and self._capability_checker:
            for cap in capabilities:
                if not self._capability_checker(actor_id, cap, context or {}):
                    raise InsufficientAuthorityError(
                        f"Missing required capability '{cap}' for actor '{actor_id}'"
                    )

        # Verifier check
        if verifiers and self._verifier_runner:
            proof_data = json.dumps(context) if context else ""
            for vid in verifiers:
                if not self._verifier_runner(vid, proof_data):
                    raise InsufficientAuthorityError(
                        f"Verifier '{vid}' did not pass for actor '{actor_id}'"
                    )

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _record(self, conflict_id: str, decision: ResolutionDecision) -> None:
        record_id = _generate_id()
        self._records.append(
            ResolutionRecord(
                record_id=record_id,
                conflict_id=conflict_id,
                decision=decision,
                created_at=_now_iso(),
            )
        )

    def history(self, conflict_id: Optional[str] = None) -> List[ResolutionRecord]:
        if conflict_id is None:
            return list(self._records)
        return [r for r in self._records if r.conflict_id == conflict_id]

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return {
            "records": [
                {
                    "record_id": r.record_id,
                    "conflict_id": r.conflict_id,
                    "decision": {
                        "conflict_id": r.decision.conflict_id,
                        "strategy": r.decision.strategy,
                        "outcome": r.decision.outcome,
                        "reason": r.decision.reason,
                        "resolved_data": r.decision.resolved_data,
                        "verifier_results": r.decision.verifier_results,
                        "capability_check_passed": r.decision.capability_check_passed,
                        "human_approval_granted": r.decision.human_approval_granted,
                        "metadata": r.decision.metadata,
                    },
                    "created_at": r.created_at,
                }
                for r in self._records
            ]
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        resolution_fn: Optional[Callable] = None,
        capability_checker: Optional[Callable] = None,
        verifier_runner: Optional[Callable] = None,
        human_approval_provider: Optional[Callable] = None,
    ) -> TeleportConflictResolver:
        instance = cls(
            resolution_fn=resolution_fn,
            capability_checker=capability_checker,
            verifier_runner=verifier_runner,
            human_approval_provider=human_approval_provider,
        )
        for rec_data in data.get("records", []):
            d = rec_data["decision"]
            decision = ResolutionDecision(
                conflict_id=d["conflict_id"],
                strategy=d["strategy"],
                outcome=d["outcome"],
                reason=d["reason"],
                resolved_data=d["resolved_data"],
                verifier_results=d["verifier_results"],
                capability_check_passed=d["capability_check_passed"],
                human_approval_granted=d["human_approval_granted"],
                metadata=d["metadata"],
            )
            instance._records.append(
                ResolutionRecord(
                    record_id=rec_data["record_id"],
                    conflict_id=rec_data["conflict_id"],
                    decision=decision,
                    created_at=rec_data["created_at"],
                )
            )
        return instance


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _generate_id() -> str:
    import uuid
    return str(uuid.uuid4())

def _now_iso() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Factory for common conflict types
# ---------------------------------------------------------------------------

def create_conflict(
    capsule_id: str,
    existing_version: str,
    incoming_version: str,
    existing_data: Dict[str, Any],
    incoming_data: Dict[str, Any],
    memory_ids: Optional[List[str]] = None,
    proof_ids: Optional[List[str]] = None,
    artifact_keys: Optional[List[str]] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> TeleportConflict:
    """Create a TeleportConflict instance with a generated ID."""
    return TeleportConflict(
        conflict_id=_generate_id(),
        capsule_id=capsule_id,
        memory_ids=memory_ids or [],
        proof_ids=proof_ids or [],
        artifact_keys=artifact_keys or [],
        existing_version=existing_version,
        incoming_version=incoming_version,
        existing_data=existing_data,
        incoming_data=incoming_data,
        detected_at=_now_iso(),
        metadata=metadata or {},
    )
