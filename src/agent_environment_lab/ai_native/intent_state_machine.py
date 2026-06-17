"""
Intent State Machine: enforce allowed transitions for intent execution.

Models the lifecycle of an intent as a first-class process:
planned, ready, running, waiting, blocked, reviewing, committed, failed,
cancelled, rolled-back.

Transitions may require explicit policy, capability, or proof inputs.
Maintains an event log suitable for later inspection, replay, and verification.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, FrozenSet, Optional, Set, Tuple


# ---------------------------------------------------------------------------
# States and allowed transitions
# ---------------------------------------------------------------------------

VALID_STATES: FrozenSet[str] = frozenset({
    "planned",
    "ready",
    "running",
    "waiting",
    "blocked",
    "reviewing",
    "committed",
    "failed",
    "cancelled",
    "rolled-back",
})

# Maps current state -> set of allowed next states
_ALLOWED_TRANSITIONS: Dict[str, Set[str]] = {
    "planned":        {"ready", "cancelled"},
    "ready":          {"running", "cancelled"},
    "running":        {"waiting", "blocked", "reviewing", "committed", "failed", "cancelled"},
    "waiting":        {"running", "cancelled"},
    "blocked":        {"ready", "cancelled"},
    "reviewing":      {"committed", "failed", "cancelled"},
    "committed":      {"rolled-back"},
    "failed":         {"planned"},
    "cancelled":      set(),
    "rolled-back":    {"planned"},
}

# Transitions that require explicit authority (grant_id / capability)
_AUTHORITY_REQUIRED: Set[Tuple[str, str]] = {
    ("planned", "cancelled"),
    ("ready", "cancelled"),
    ("running", "cancelled"),
    ("waiting", "cancelled"),
    ("blocked", "cancelled"),
    ("reviewing", "cancelled"),
    ("committed", "rolled-back"),
    ("running", "committed"),
    ("running", "failed"),
    ("reviewing", "committed"),
    ("reviewing", "failed"),
}

# Transitions that require a proof (e.g. verifier evidence)
_PROOF_REQUIRED: Set[Tuple[str, str]] = {
    ("running", "committed"),
    ("reviewing", "committed"),
    ("committed", "rolled-back"),
}

# Transitions that should record a side-effect or memory checkpoint policy
_POLICY_REQUIRED: Set[Tuple[str, str]] = {
    ("running", "committed"),
    ("running", "failed"),
    ("committed", "rolled-back"),
}

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class IntentStateMachineError(Exception):
    """Base exception for intent state machine errors."""
    pass


class InvalidStateError(IntentStateMachineError):
    """Raised when an unknown state is encountered."""
    def __init__(self, state: str) -> None:
        self.state = state
        super().__init__(f"Invalid state: {state!r}")


class InvalidTransitionError(IntentStateMachineError):
    """Raised when a state transition is not allowed."""
    def __init__(self, from_state: str, to_state: str) -> None:
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Invalid transition from {from_state!r} to {to_state!r}"
        )


class MissingAuthorityError(IntentStateMachineError):
    """Raised when a transition requires authority input that is missing."""
    def __init__(self, from_state: str, to_state: str) -> None:
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Transition from {from_state!r} to {to_state!r} requires explicit authority"
        )


class MissingProofError(IntentStateMachineError):
    """Raised when a transition requires a proof that is missing."""
    def __init__(self, from_state: str, to_state: str) -> None:
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Transition from {from_state!r} to {to_state!r} requires a proof"
        )


class MissingPolicyError(IntentStateMachineError):
    """Raised when a transition requires a policy reference that is missing."""
    def __init__(self, from_state: str, to_state: str) -> None:
        self.from_state = from_state
        self.to_state = to_state
        super().__init__(
            f"Transition from {from_state!r} to {to_state!r} requires a policy"
        )


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class TransitionEvent:
    """Record of a single state transition."""
    event_id: str
    from_state: str
    to_state: str
    timestamp: str
    reason: str = ""
    authority: Optional[str] = None
    proof: Optional[str] = None
    policy: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "event_id": self.event_id,
            "from_state": self.from_state,
            "to_state": self.to_state,
            "timestamp": self.timestamp,
            "reason": self.reason,
            "authority": self.authority,
            "proof": self.proof,
            "policy": self.policy,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> TransitionEvent:
        """Deserialize from a dictionary (as produced by to_dict)."""
        return cls(
            event_id=data["event_id"],
            from_state=data["from_state"],
            to_state=data["to_state"],
            timestamp=data["timestamp"],
            reason=data.get("reason", ""),
            authority=data.get("authority"),
            proof=data.get("proof"),
            policy=data.get("policy"),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _validate_state(state: str) -> None:
    if state not in VALID_STATES:
        raise InvalidStateError(state)


def _is_allowed(from_state: str, to_state: str) -> bool:
    allowed = _ALLOWED_TRANSITIONS.get(from_state, set())
    return to_state in allowed


def _check_authority(from_state: str, to_state: str, authority: Optional[str]) -> None:
    if (from_state, to_state) in _AUTHORITY_REQUIRED:
        if authority is None:
            raise MissingAuthorityError(from_state, to_state)

def _check_proof(from_state: str, to_state: str, proof: Optional[str]) -> None:
    if (from_state, to_state) in _PROOF_REQUIRED:
        if proof is None:
            raise MissingProofError(from_state, to_state)

def _check_policy(from_state: str, to_state: str, policy: Optional[str]) -> None:
    if (from_state, to_state) in _POLICY_REQUIRED:
        if policy is None:
            raise MissingPolicyError(from_state, to_state)


# ---------------------------------------------------------------------------
# IntentStateMachine
# ---------------------------------------------------------------------------


class IntentStateMachine:
    """
    Finite state machine for intent execution.

    Maintains the current state and a chronological log of transition events.
    Transitions may require authority, proof, or policy references.
    The initial state is always "planned".

    Example::

        sm = IntentStateMachine()
        sm.transition("ready")
        sm.transition("running")
        sm.transition("committed", authority="grant-xyz", proof="hash-abc", policy="commit-policy")
        ...
        for event in sm.event_log():
            print(event)
    """

    def __init__(self, initial_state: str = "planned") -> None:
        _validate_state(initial_state)
        self._state = initial_state
        self._events: list[TransitionEvent] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def state(self) -> str:
        """Return the current state."""
        return self._state

    def can_transition_to(self, to_state: str) -> bool:
        """Check whether a transition to ``to_state`` is syntactically allowed."""
        _validate_state(to_state)
        return _is_allowed(self._state, to_state)

    def allowed_transitions(self) -> Set[str]:
        """Return the set of states reachable from the current state."""
        return _ALLOWED_TRANSITIONS.get(self._state, set()).copy()

    def transition(
        self,
        to_state: str,
        *,
        reason: str = "",
        authority: Optional[str] = None,
        proof: Optional[str] = None,
        policy: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> TransitionEvent:
        """
        Perform a state transition.

        Args:
            to_state: Name of the target state.
            reason: Human-readable reason.
            authority: An authority reference (e.g., grant id) when required.
            proof: A proof reference (e.g., verifier hash) when required.
            policy: A policy reference when required.
            metadata: Optional arbitrary metadata.

        Returns:
            The TransitionEvent record appended to the machine's log.

        Raises:
            InvalidStateError: if ``to_state`` is not a valid state.
            InvalidTransitionError: if the transition is not allowed.
            MissingAuthorityError: if the transition requires an authority reference but none was given.
            MissingProofError: if the transition requires a proof but none was given.
            MissingPolicyError: if the transition requires a policy but none was given.
        """
        _validate_state(to_state)

        if not _is_allowed(self._state, to_state):
            raise InvalidTransitionError(self._state, to_state)

        _check_authority(self._state, to_state, authority)
        _check_proof(self._state, to_state, proof)
        _check_policy(self._state, to_state, policy)

        event = TransitionEvent(
            event_id=_generate_id(),
            from_state=self._state,
            to_state=to_state,
            timestamp=_now_iso(),
            reason=reason,
            authority=authority,
            proof=proof,
            policy=policy,
            metadata=metadata or {},
        )
        self._events.append(event)
        self._state = to_state
        return event

    # ------------------------------------------------------------------
    # Inspection and replay
    # ------------------------------------------------------------------

    def event_log(self) -> list[TransitionEvent]:
        """Return a copy of the ordered list of transition events."""
        return list(self._events)

    def replay(self) -> list[dict[str, Any]]:
        """Return the event log as a list of dicts for inspection purposes."""
        return [ev.to_dict() for ev in self._events]

    def verify_sequence(self) -> bool:
        """
        Verify that the recorded sequence of transitions is valid.

        Checks contiguity and that every transition respects the allowed
        transition table. Authority / proof / policy checks are not re‑evaluated;
        this only checks that the chain of states is syntactically valid.

        Returns:
            ``True`` if the sequence is valid, or ``False`` if there are gaps
            or forbidden transitions.
        """
        prev = "planned"  # we know the first event came from planned; real path starts from there
        for ev in self._events:
            if ev.from_state != prev:
                return False
            if not _is_allowed(ev.from_state, ev.to_state):
                return False
            prev = ev.to_state
        return True

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the entire machine to a JSON-compatible dictionary."""
        return {
            "state": self._state,
            "events": [ev.to_dict() for ev in self._events],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> IntentStateMachine:
        """
        Deserialize an ``IntentStateMachine`` from a dictionary.

        The state and event log are re‑constructed; the caller is responsible
        for ensuring the data comes from a trusted source.
        """
        state = data.get("state", "planned")
        machine = cls(initial_state=state)
        events_list = data.get("events", [])
        machine._state = "planned"  # reset, then replay events to build correct state
        machine._events = []
        for ev_dict in events_list:
            ev = TransitionEvent.from_dict(ev_dict)
            # Re‑apply transition logic to validate and re‑build internal state.
            # We skip authority/proof/policy checks here because the event already
            # exists – but we still enforce structural validity.
            machine.transition(
                to_state=ev.to_state,
                reason=ev.reason,
                authority=ev.authority,
                proof=ev.proof,
                policy=ev.policy,
                metadata=ev.metadata,
            )
        # Ensure final state matches what was stored
        machine._state = state
        return machine
