"""
Substrate object lifecycle: state machine for core AI-native objects.

Models create, activate, suspend, resume, complete, fail, archive, and delete
transitions. Every transition requires explicit authority (capability/proof)
and emits a causal event. The lifecycle is uniform across all core object
kinds that carry a ``state`` field.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Dict, Mapping, Optional

from .causal_ledger import CausalEvent, CausalLedger
from .object_ref import is_object_ref, parse_object_ref

# ---------------------------------------------------------------------------
# Lifecycle states and transitions
# ---------------------------------------------------------------------------


class LifecycleState(str, Enum):
    """Valid states for any AI‑native object with a lifecycle."""
    CREATED = "created"
    ACTIVE = "active"
    SUSPENDED = "suspended"
    COMPLETED = "completed"
    FAILED = "failed"
    ARCHIVED = "archived"
    DELETED = "deleted"


VALID_TRANSITIONS: Mapping[LifecycleState, frozenset[LifecycleState]] = {
    LifecycleState.CREATED: frozenset({
        LifecycleState.ACTIVE,
        LifecycleState.SUSPENDED,
        LifecycleState.COMPLETED,
        LifecycleState.FAILED,
        LifecycleState.ARCHIVED,
        LifecycleState.DELETED,
    }),
    LifecycleState.ACTIVE: frozenset({
        LifecycleState.SUSPENDED,
        LifecycleState.COMPLETED,
        LifecycleState.FAILED,
        LifecycleState.ARCHIVED,
        LifecycleState.DELETED,
    }),
    LifecycleState.SUSPENDED: frozenset({
        LifecycleState.ACTIVE,      # resume
        LifecycleState.COMPLETED,
        LifecycleState.FAILED,
        LifecycleState.ARCHIVED,
        LifecycleState.DELETED,
    }),
    LifecycleState.COMPLETED: frozenset({
        LifecycleState.ARCHIVED,
        LifecycleState.DELETED,
    }),
    LifecycleState.FAILED: frozenset({
        LifecycleState.ARCHIVED,
        LifecycleState.DELETED,
    }),
    LifecycleState.ARCHIVED: frozenset({
        LifecycleState.DELETED,
    }),
    LifecycleState.DELETED: frozenset(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class LifecycleError(Exception):
    """Base exception for lifecycle violations."""
    pass


class InvalidTransitionError(LifecycleError):
    """The requested state transition is not allowed."""

    def __init__(self, current: LifecycleState, target: LifecycleState) -> None:
        super().__init__(f"Cannot transition from {current.value} to {target.value}")


class AuthorityDeniedError(LifecycleError):
    """The actor does not hold the necessary authority for the transition."""

    def __init__(self, actor: str, action: str, target: str) -> None:
        super().__init__(
            f"Actor {actor!r} is not authorized to perform {action!r} on {target!r}"
        )


class InvalidObjectRefError(LifecycleError):
    """The provided object reference is malformed."""

    def __init__(self, ref: str) -> None:
        super().__init__(f"Invalid object reference: {ref!r}")


# ---------------------------------------------------------------------------
# Authority checker protocol
# ---------------------------------------------------------------------------

# An AuthorityChecker is a callable with signature:
#   (actor_ref: str, action: str, object_ref: str) -> bool
#
# It must return True only if *actor_ref* is allowed to perform *action*
# on *object_ref* under current policies, capabilities, or proofs.
#
# A simple built-in checker that relies on a CapabilityWallet is provided
# in ``WalletAuthorityChecker``.
AuthorityChecker = Callable[[str, str, str], bool]


# ---------------------------------------------------------------------------
# Built-in authority checker using CapabilityWallet
# ---------------------------------------------------------------------------


class WalletAuthorityChecker:
    """Authority checker that delegates to a CapabilityWallet."""

    def __init__(self, wallet: Any) -> None:
        """
        Args:
            wallet: A CapabilityWallet instance from
                    ``agent_environment_lab.ai_native.capability_wallet``.
        """
        self._wallet = wallet

    def __call__(self, actor_ref: str, action: str, object_ref: str) -> bool:
        """Check if *actor_ref* holds a non‑revoked capability for the transition."""
        # We use the wallet's ``check`` method, which expects
        # (subject, int(obj_id or intent), adapter="*", action="*").
        # For lifecycle transitions we map action → the allowed action string.
        try:
            # actor_ref is the subject (e.g., an agent reference).
            # object_ref is the target object.
            # We'll interpret the operation as the action (e.g., "activate").
            # The wallet check is: wallet.check(subject, object_id, adapter="*", action=action).
            return self._wallet.check(
                subject=actor_ref,
                object_id=object_ref,
                adapter="*",
                action=action,
            )
        except Exception:
            return False


# ---------------------------------------------------------------------------
# Lifecycle manager
# ---------------------------------------------------------------------------


class ObjectLifecycleManager:
    """Manages state transitions for any AI‑native object with a lifecycle.

    Ensures transitions conform to the valid state graph and are authorised
    by an explicit authority checker. Every successful transition emits a
    causal event into the ledger.
    """

    def __init__(
        self,
        ledger: CausalLedger,
        authority_checker: AuthorityChecker,
    ) -> None:
        """
        Args:
            ledger: The causal ledger where transition events will be recorded.
            authority_checker: A callable that decides if a given actor is
                               authorized to perform a transition. Must not
                               be *None*.
        """
        if ledger is None:
            raise TypeError("ledger must not be None")
        if authority_checker is None:
            raise TypeError("authority_checker must not be None")
        self._ledger = ledger
        self._authority = authority_checker

    # ------------------------------------------------------------------
    # Transition validation helpers
    # ------------------------------------------------------------------

    def is_transition_allowed(
        self,
        from_state: LifecycleState,
        to_state: LifecycleState,
    ) -> bool:
        """Return *True* if a direct transition from *from_state* to *to_state*
        is permitted by the lifecycle graph."""
        allowed = VALID_TRANSITIONS.get(from_state, frozenset())
        return to_state in allowed

    def _validate_ref(self, ref: str, field_name: str) -> str:
        """Validate and return a canonicalised object reference."""
        if not ref or not is_object_ref(ref):
            raise InvalidObjectRefError(ref)
        return ref

    # ------------------------------------------------------------------
    # Core transition method
    # ------------------------------------------------------------------

    def transition(
        self,
        object_ref: str,
        from_state: LifecycleState,
        to_state: LifecycleState,
        actor_ref: str,
        authority_ref: str,  # the capability/agent reference authorising the actor
        evidence: Optional[Dict[str, Any]] = None,
        intent_id: str = "",
        correlation_id: Optional[str] = None,
    ) -> CausalEvent:
        """Execute a lifecycle transition.

        Args:
            object_ref: Canonical ``ai://`` reference of the object.
            from_state: Expected current lifecycle state.
            to_state: Desired target lifecycle state.
            actor_ref: Reference of the agent performing the transition.
            authority_ref: Reference of the capability or agent that grants
                           *actor_ref* the right to perform this transition.
            evidence: Optional dict with supporting evidence (e.g., proofs).
            intent_id: Optional intent identifier associated with this action.
            correlation_id: Optional correlation identifier for grouping events.

        Returns:
            The newly appended causal event.

        Raises:
            InvalidObjectRefError: If any reference is malformed.
            InvalidTransitionError: If the transition is not allowed.
            AuthorityDeniedError: If *authority_checker* rejects the operation.
        """
        object_ref = self._validate_ref(object_ref, "object_ref")
        actor_ref = self._validate_ref(actor_ref, "actor_ref")
        authority_ref = self._validate_ref(authority_ref, "authority_ref")

        # 1. Validate transition graph
        if not self.is_transition_allowed(from_state, to_state):
            raise InvalidTransitionError(from_state, to_state)

        # 2. Check authority – the operation identifier is the target state name
        action = to_state.value
        if not self._authority(actor_ref, action, object_ref):
            raise AuthorityDeniedError(actor_ref, action, object_ref)

        # 3. Emit causal event
        return self._ledger.append(
            event_type="lifecycle.transition",
            actor_id=actor_ref,
            intent_id=intent_id,
            object_ref=object_ref,
            authority_ref=authority_ref,
            evidence=evidence or {},
            before_state={"state": from_state.value},
            after_state={"state": to_state.value},
            metadata={
                "from_state": from_state.value,
                "to_state": to_state.value,
            },
            correlation_id=correlation_id,
        )
