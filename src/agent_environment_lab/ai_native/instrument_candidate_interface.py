"""
Candidate instrument interface: represents candidate tools and improvements
separately from production instruments.

Provides state-machine management for candidate instruments, gated promotion
through governance, and serialization for inspectability.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from .instrument import InstrumentManifest, InstrumentRegistry
from .self_improvement_governance import (
    SelfImprovementGovernance,
    GovernanceDecision,
)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class CandidateState(Enum):
    """Explicit candidate instrument states for tracking and replay."""
    PROPOSED = "proposed"
    EVALUATING = "evaluating"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED = "failed"
    PROMOTED = "promoted"


# Allowed transitions
_TRANSITIONS: dict[CandidateState, set[CandidateState]] = {
    CandidateState.PROPOSED: {CandidateState.EVALUATING, CandidateState.REJECTED, CandidateState.FAILED},
    CandidateState.EVALUATING: {CandidateState.ACCEPTED, CandidateState.REJECTED, CandidateState.FAILED},
    CandidateState.ACCEPTED: {CandidateState.PROMOTED},
    CandidateState.REJECTED: set(),
    CandidateState.FAILED: set(),
    CandidateState.PROMOTED: set(),
}


class CandidateError(Exception):
    """Base exception for candidate interface errors."""
    pass


class InvalidCandidateStateError(CandidateError):
    """Raised when a state transition is invalid."""
    def __init__(self, candidate_id: str, current: CandidateState, next_state: CandidateState) -> None:
        self.candidate_id = candidate_id
        self.current = current
        self.next_state = next_state
        super().__init__(
            f"Invalid transition for candidate {candidate_id!r}: "
            f"{current.value} -> {next_state.value}"
        )


class PromoteDeniedError(CandidateError):
    """Raised when promotion is denied by governance or invalid state."""
    def __init__(self, instrument_id: str, reason: str) -> None:
        super().__init__(
            f"Promotion denied for {instrument_id!r}: {reason}"
        )


@dataclass
class CandidateInstrument:
    """A candidate instrument being considered for promotion to production."""
    candidate_id: str
    manifest: InstrumentManifest
    state: CandidateState = CandidateState.PROPOSED
    score: float = 0.0
    evaluation_notes: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def transition_to(self, new_state: CandidateState) -> None:
        """Attempt state transition, raising if invalid."""
        allowed = _TRANSITIONS.get(self.state, set())
        if new_state not in allowed:
            raise InvalidCandidateStateError(
                self.candidate_id, self.state, new_state
            )
        self.state = new_state
        self.updated_at = _now_iso()


class CandidateInstrumentStore:
    """
    In-memory store for candidate instruments with explicit state transitions.

    Candidates are kept separate from production instruments until explicitly
    promoted through governance gates.
    """

    def __init__(self) -> None:
        self._candidates: dict[str, CandidateInstrument] = {}

    def propose(
        self,
        manifest: InstrumentManifest,
        metadata: Optional[dict[str, Any]] = None,
    ) -> CandidateInstrument:
        """Create a new candidate instrument from a manifest.

        Args:
            manifest: The instrument manifest (not yet registered).
            metadata: Additional metadata.

        Returns:
            A CandidateInstrument in PROPOSED state.
        """
        candidate_id = _generate_id()
        now = _now_iso()
        candidate = CandidateInstrument(
            candidate_id=candidate_id,
            manifest=manifest,
            state=CandidateState.PROPOSED,
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        self._candidates[candidate_id] = candidate
        return candidate

    def get(self, candidate_id: str) -> CandidateInstrument:
        """Retrieve a candidate instrument by ID."""
        if candidate_id not in self._candidates:
            raise KeyError(f"Candidate instrument '{candidate_id}' not found")
        return self._candidates[candidate_id]

    def list_all(self) -> list[CandidateInstrument]:
        """List all candidate instruments."""
        return list(self._candidates.values())

    def list_by_state(self, state: CandidateState) -> list[CandidateInstrument]:
        """List candidates in a given state."""
        return [c for c in self._candidates.values() if c.state == state]

    def remove(self, candidate_id: str) -> None:
        """Remove a candidate instrument."""
        if candidate_id not in self._candidates:
            raise KeyError(f"Candidate instrument '{candidate_id}' not found")
        del self._candidates[candidate_id]

    # State transition helpers
    def start_evaluation(self, candidate_id: str) -> CandidateInstrument:
        """Move candidate from PROPOSED to EVALUATING."""
        candidate = self.get(candidate_id)
        candidate.transition_to(CandidateState.EVALUATING)
        return candidate

    def accept(self, candidate_id: str, score: float = 1.0, notes: str = "") -> CandidateInstrument:
        """Accept a candidate after evaluation."""
        candidate = self.get(candidate_id)
        candidate.transition_to(CandidateState.ACCEPTED)
        candidate.score = score
        candidate.evaluation_notes = notes
        return candidate

    def reject(self, candidate_id: str, notes: str = "") -> CandidateInstrument:
        """Reject a candidate."""
        candidate = self.get(candidate_id)
        candidate.transition_to(CandidateState.REJECTED)
        candidate.evaluation_notes = notes
        return candidate

    def fail(self, candidate_id: str, notes: str = "") -> CandidateInstrument:
        """Mark candidate as failed (e.g., test failure)."""
        candidate = self.get(candidate_id)
        candidate.transition_to(CandidateState.FAILED)
        candidate.evaluation_notes = notes
        return candidate


# ---------------------------------------------------------------------------
# Promotion interface
# ---------------------------------------------------------------------------

def promote_candidate(
    candidate: CandidateInstrument,
    registry: InstrumentRegistry,
    governance: SelfImprovementGovernance,
    power_check: Optional[dict[str, Any]] = None,
) -> None:
    """
    Promote an accepted candidate to the production instrument registry,
    subject to governance policy.

    Args:
        candidate: Must be in ACCEPTED state.
        registry: The production registry to register into.
        governance: Governance service for authority checks.
        power_check: Optional dict with `authority_ref` for governance evaluation.

    Raises:
        PromoteDeniedError: If not in ACCEPTED state or governance denies.
        CandidateError: If registration fails for other reasons.
    """
    if candidate.state != CandidateState.ACCEPTED:
        raise PromoteDeniedError(
            candidate.candidate_id,
            f"Candidate must be ACCEPTED, current state: {candidate.state.value}",
        )

    # Evaluate against governance
    authority_ref = (power_check or {}).get("authority_ref", "")
    if not authority_ref:
        raise PromoteDeniedError(
            candidate.candidate_id,
            "authority_ref is required for promotion"
        )

    decision = governance.evaluate_change(
        change_type="instrument_promotion",
        description=f"Promoting candidate instrument {candidate.manifest.name}",
        proposed_by="candidate_interface",
        authority_ref=authority_ref,
        payload={"candidate_id": candidate.candidate_id},
    )

    if not decision.allowed:
        raise PromoteDeniedError(
            candidate.candidate_id,
            f"Governance denied: {decision.reason}",
        )

    # Register manifest in production registry
    try:
        registry.register(candidate.manifest)
    except ValueError as e:
        raise CandidateError(f"Registration failed: {e}") from e

    # Transition to PROMOTED
    candidate.transition_to(CandidateState.PROMOTED)


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------

def candidate_to_dict(candidate: CandidateInstrument) -> dict[str, Any]:
    """Serialize a CandidateInstrument to a JSON-compatible dict."""
    d = {
        "candidate_id": candidate.candidate_id,
        "manifest": {
            "instrument_id": candidate.manifest.instrument_id,
            "name": candidate.manifest.name,
            "version": candidate.manifest.version,
            "description": candidate.manifest.description,
            "input_schema": candidate.manifest.input_schema,
            "output_schema": candidate.manifest.output_schema,
            "required_capabilities": list(candidate.manifest.required_capabilities),
            "verifier": candidate.manifest.verifier,
            "cost_model": candidate.manifest.cost_model,
            "risk": candidate.manifest.risk,
            "provenance": candidate.manifest.provenance,
        },
        "state": candidate.state.value,
        "score": candidate.score,
        "evaluation_notes": candidate.evaluation_notes,
        "created_at": candidate.created_at,
        "updated_at": candidate.updated_at,
        "metadata": candidate.metadata,
    }
    return d


def candidate_from_dict(data: dict[str, Any]) -> CandidateInstrument:
    """Deserialize a CandidateInstrument from a dict."""
    manifest_data = data["manifest"]
    manifest = InstrumentManifest(
        instrument_id=manifest_data["instrument_id"],
        name=manifest_data["name"],
        version=manifest_data["version"],
        description=manifest_data["description"],
        input_schema=manifest_data.get("input_schema", {}),
        output_schema=manifest_data.get("output_schema", {}),
        required_capabilities=tuple(manifest_data.get("required_capabilities", [])),
        verifier=manifest_data["verifier"],
        cost_model=manifest_data.get("cost_model", ""),
        risk=manifest_data.get("risk", "low"),
        provenance=manifest_data.get("provenance", ""),
    )
    return CandidateInstrument(
        candidate_id=data["candidate_id"],
        manifest=manifest,
        state=CandidateState(data["state"]),
        score=data.get("score", 0.0),
        evaluation_notes=data.get("evaluation_notes", ""),
        created_at=data.get("created_at", ""),
        updated_at=data.get("updated_at", ""),
        metadata=data.get("metadata", {}),
    )
