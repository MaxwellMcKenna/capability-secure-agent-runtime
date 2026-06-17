"""
Learning Hypothesis Model: represent learned claims with scope, confidence,
evidence, counterexamples, and expiry.

Part of the AI-native substrate's governed learning loop.  Model state
transitions explicitly enough that later waves can inspect, replay, or verify
them.  Where authority, money, side effects, memory, or cross-peer
communication appear, explicit policy / capability / proof inputs are required.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class HypothesisError(Exception):
    """Base exception for hypothesis model errors."""


class InvalidTransitionError(HypothesisError):
    """Raised when a state transition is invalid."""

    def __init__(
        self, hypothesis_id: str, from_state: str, to_state: str
    ) -> None:
        self.hypothesis_id = hypothesis_id
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Invalid transition for hypothesis {hypothesis_id!r}: "
            f"{from_state} -> {to_state}"
        )


class MissingAuthorityError(HypothesisError):
    """Raised when a required authority_ref is missing."""

    def __init__(self, operation: str) -> None:
        self.operation = operation
        super().__init__(f"authority_ref is required for '{operation}'")


class InsufficientEvidenceError(HypothesisError):
    """Raised when confidence cannot be computed due to lack of evidence."""


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class HypothesisScope(str, Enum):
    """Scope of a learned hypothesis."""
    GLOBAL = "global"          # Shared across all agents / peers
    LOCAL = "local"            # Relevant only to a single agent
    SESSION = "session"        # Lives for the current session
    PER_PEER = "per_peer"      # Applicable to a specific peer


class HypothesisState(str, Enum):
    """Explicit lifecycle states for a hypothesis."""
    PROPOSED = "proposed"
    EXPERIMENTAL = "experimental"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    SUPERSEDED = "superseded"
    EXPIRED = "expired"


# ---------------------------------------------------------------------------
# Transition type
# ---------------------------------------------------------------------------

# Valid transitions from each state
_VALID_TRANSITIONS: Dict[HypothesisState, Tuple[HypothesisState, ...]] = {
    HypothesisState.PROPOSED: (
        HypothesisState.EXPERIMENTAL,
        HypothesisState.REJECTED,
    ),
    HypothesisState.EXPERIMENTAL: (
        HypothesisState.ACCEPTED,
        HypothesisState.REJECTED,
        HypothesisState.EXPIRED,
    ),
    HypothesisState.ACCEPTED: (
        HypothesisState.SUPERSEDED,
        HypothesisState.EXPIRED,
    ),
    HypothesisState.REJECTED: (
        HypothesisState.ACCEPTED,  # a rejected claim could be re-examined
        HypothesisState.EXPIRED,
    ),
    HypothesisState.SUPERSEDED: (
        HypothesisState.EXPIRED,
    ),
    HypothesisState.EXPIRED: (),  # terminal
}


# ---------------------------------------------------------------------------
# Confidence computation
# ---------------------------------------------------------------------------

# Default confidence function: ratio of evidence to total (evidence +
# counterexamples) with smoothing.
def _default_confidence_function(
    evidence: List[Dict[str, Any]],
    counterexamples: List[Dict[str, Any]],
) -> float:
    """Compute confidence from evidence and counterexamples."""
    if not evidence and not counterexamples:
        raise InsufficientEvidenceError(
            "Cannot compute confidence without evidence or counterexamples"
        )
    # Smoothing constant avoids 0/1 extremes with no data
    e_count = len(evidence)
    ce_count = len(counterexamples)
    total = e_count + ce_count + 1  # add-1 smoothing
    return e_count / total


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HypothesisTransition:
    """Immutable record of a state transition."""
    transition_id: str
    hypothesis_id: str
    from_state: HypothesisState
    to_state: HypothesisState
    timestamp: datetime
    authority_ref: str  # may be empty for system-induced transitions (expiry)
    metadata: Dict[str, Any]  # proofs, capabilities, reason


@dataclass
class LearnedHypothesis:
    """A learned claim with scope, confidence, evidence, counterexamples, and expiry.

    State transitions are recorded to enable later inspection, replay, or
    verification.  Operations that mutate the hypothesis require an explicit
    ``authority_ref`` (and, where relevant, additional proof inputs).
    """

    hypothesis_id: str
    claim: str
    scope: HypothesisScope
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    counterexamples: List[Dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    expiry: Optional[datetime] = None
    state: HypothesisState = HypothesisState.PROPOSED
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    transitions: List[HypothesisTransition] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    # -- validation helpers ---------------------------------------------------

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        """Check whether the hypothesis has passed its expiry."""
        if self.expiry is None:
            return False
        return (now or datetime.now(timezone.utc)) > self.expiry

    # -- transition management ------------------------------------------------

    def _validate_transition(
        self, to_state: HypothesisState, authority_ref: str
    ) -> None:
        """Raise if the transition is not allowed.

        Requires ``authority_ref`` for all transitions except those that are
        purely time-driven (EXPIRED).
        """
        current = self.state

        if to_state not in _VALID_TRANSITIONS.get(current, ()):
            raise InvalidTransitionError(
                self.hypothesis_id, current.value, to_state.value
            )

        # EXPIRED may be triggered without explicit authority (time-driven)
        if to_state != HypothesisState.EXPIRED and not authority_ref:
            raise MissingAuthorityError(f"transition to {to_state.value}")

    def _record_transition(
        self,
        from_state: HypothesisState,
        to_state: HypothesisState,
        authority_ref: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Record a state transition."""
        self.transitions.append(
            HypothesisTransition(
                transition_id=str(uuid.uuid4()),
                hypothesis_id=self.hypothesis_id,
                from_state=from_state,
                to_state=to_state,
                timestamp=datetime.now(timezone.utc),
                authority_ref=authority_ref,
                metadata=metadata or {},
            )
        )

    def transition_to(
        self,
        new_state: HypothesisState,
        authority_ref: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Transition the hypothesis to a new state.

        ``authority_ref`` is required for all transitions except EXPIRED.
        The transition is recorded and ``updated_at`` is refreshed.
        """
        self._validate_transition(new_state, authority_ref)
        old_state = self.state
        self.state = new_state
        self.updated_at = datetime.now(timezone.utc)
        self._record_transition(old_state, new_state, authority_ref, metadata)

    # -- public action methods ------------------------------------------------

    def propose(self, authority_ref: str) -> None:
        """Mark the hypothesis as PROPOSED (usually the starting state).

        Can only be called when in an uninitialised state; after creation the
        state is already PROPOSED.
        """
        if self.state != HypothesisState.PROPOSED:
            raise InvalidTransitionError(
                self.hypothesis_id, self.state.value, HypothesisState.PROPOSED.value
            )
        # Already proposed from creation; just enforce authority
        if not authority_ref:
            raise MissingAuthorityError("propose")
        self.updated_at = datetime.now(timezone.utc)

    def start_experiment(self, authority_ref: str) -> None:
        """Move from PROPOSED to EXPERIMENTAL state."""
        self.transition_to(HypothesisState.EXPERIMENTAL, authority_ref)

    def accept(self, authority_ref: str) -> None:
        """Move to ACCEPTED state (requires appropriate authority)."""
        self.transition_to(HypothesisState.ACCEPTED, authority_ref)

    def reject(self, authority_ref: str) -> None:
        """Move to REJECTED state (requires appropriate authority)."""
        self.transition_to(HypothesisState.REJECTED, authority_ref)

    def supersede(self, authority_ref: str, superseding_hypothesis_id: str) -> None:
        """Move to SUPERSEDED state, providing the ID of the superseding hypothesis."""
        self.transition_to(
            HypothesisState.SUPERSEDED,
            authority_ref,
            metadata={"superseded_by": superseding_hypothesis_id},
        )

    def check_expiry(self, now: Optional[datetime] = None) -> bool:
        """Automatically transition to EXPIRED if the hypothesis has expired.

        Returns True if the transition occurred, False otherwise.

        This does **not** require authority because expiry is a
        deterministic, time-driven side effect.
        """
        if self.state == HypothesisState.EXPIRED:
            return False
        if self.is_expired(now):
            self.transition_to(HypothesisState.EXPIRED, "")  # no authority needed
            return True
        return False

    # -- evidence and counterexample management -------------------------------

    def add_evidence(
        self, item: Dict[str, Any], authority_ref: str
    ) -> None:
        """Add an evidence item to the hypothesis.

        Requires authority_ref.
        """
        if not authority_ref:
            raise MissingAuthorityError("add_evidence")
        self.evidence.append(item)
        self.updated_at = datetime.now(timezone.utc)

    def add_counterexample(
        self, item: Dict[str, Any], authority_ref: str
    ) -> None:
        """Add a counterexample to the hypothesis.

        Requires authority_ref.
        """
        if not authority_ref:
            raise MissingAuthorityError("add_counterexample")
        self.counterexamples.append(item)
        self.updated_at = datetime.now(timezone.utc)

    # -- confidence -----------------------------------------------------------

    def compute_confidence(
        self,
        confidence_fn: Optional[
            Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], float]
        ] = None,
    ) -> float:
        """Compute and return confidence from evidence and counterexamples.

        By default uses a simple evidence-weight ratio.  A custom callable can
        be supplied; this is a **policy entry point** (what function is used
        should itself be governed).
        """
        fn = confidence_fn if confidence_fn is not None else _default_confidence_function
        return fn(self.evidence, self.counterexamples)

    def update_confidence(
        self,
        confidence_fn: Optional[
            Callable[[List[Dict[str, Any]], List[Dict[str, Any]]], float]
        ] = None,
    ) -> None:
        """Recalculate and store confidence."""
        self.confidence = self.compute_confidence(confidence_fn)
        self.updated_at = datetime.now(timezone.utc)

    # -- serialization --------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialise to a JSON-compatible dict."""
        return {
            "hypothesis_id": self.hypothesis_id,
            "claim": self.claim,
            "scope": self.scope.value,
            "evidence": self.evidence,
            "counterexamples": self.counterexamples,
            "confidence": self.confidence,
            "expiry": self.expiry.isoformat() if self.expiry else None,
            "state": self.state.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "transitions": [
                {
                    "transition_id": t.transition_id,
                    "hypothesis_id": t.hypothesis_id,
                    "from_state": t.from_state.value,
                    "to_state": t.to_state.value,
                    "timestamp": t.timestamp.isoformat(),
                    "authority_ref": t.authority_ref,
                    "metadata": t.metadata,
                }
                for t in self.transitions
            ],
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LearnedHypothesis:
        """Deserialise from a dict (as produced by ``to_dict``)."""
        hyp = cls(
            hypothesis_id=data["hypothesis_id"],
            claim=data["claim"],
            scope=HypothesisScope(data["scope"]),
            evidence=data.get("evidence", []),
            counterexamples=data.get("counterexamples", []),
            confidence=data.get("confidence", 0.0),
            expiry=(
                datetime.fromisoformat(data["expiry"]) if data.get("expiry") else None
            ),
            state=HypothesisState(data.get("state", "proposed")),
            metadata=data.get("metadata", {}),
        )
        hyp.created_at = datetime.fromisoformat(data["created_at"]) if data.get("created_at") else hyp.created_at
        hyp.updated_at = datetime.fromisoformat(data["updated_at"]) if data.get("updated_at") else hyp.updated_at
        hyp.transitions = [
            HypothesisTransition(
                transition_id=t["transition_id"],
                hypothesis_id=t["hypothesis_id"],
                from_state=HypothesisState(t["from_state"]),
                to_state=HypothesisState(t["to_state"]),
                timestamp=datetime.fromisoformat(t["timestamp"]),
                authority_ref=t.get("authority_ref", ""),
                metadata=t.get("metadata", {}),
            )
            for t in data.get("transitions", [])
        ]
        return hyp


# ---------------------------------------------------------------------------
# Public factory function
# ---------------------------------------------------------------------------


def create_hypothesis(
    claim: str,
    scope: HypothesisScope,
    evidence: Optional[List[Dict[str, Any]]] = None,
    counterexamples: Optional[List[Dict[str, Any]]] = None,
    confidence: float = 0.0,
    expiry: Optional[datetime] = None,
    metadata: Optional[Dict[str, Any]] = None,
    hypothesis_id: Optional[str] = None,
) -> LearnedHypothesis:
    """Create a new hypothesis in PROPOSED state.

    All parameters are explicit; authority is not checked at creation time
    because creation itself is not a governed state transition.
    """
    return LearnedHypothesis(
        hypothesis_id=hypothesis_id or str(uuid.uuid4()),
        claim=claim,
        scope=scope,
        evidence=evidence or [],
        counterexamples=counterexamples or [],
        confidence=confidence,
        expiry=expiry,
        metadata=metadata or {},
    )

