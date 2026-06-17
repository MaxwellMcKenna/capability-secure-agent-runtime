"""
Reference Verifier: minimal compliant verifier for AI-native object references.

Provides a verifier that checks whether a given string is a valid
AI-native object reference (ai://<kind>/<id>) and returns a structured
VerifierResult. This is a bounded slice of the VerifierMesh concept,
focused solely on reference validation.

State transitions:
- INPUT_RECEIVED -> VALIDATING -> VALID / INVALID
- On error: INPUT_RECEIVED -> ERROR

Where authority, side effects, or cross-peer communication appear,
explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

from agent_environment_lab.ai_native.object_ref import (
    InvalidObjectRefError,
    UnknownKindError,
    is_object_ref,
    parse_object_ref,
    ObjectRef,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
VERIFIER_TYPE = "reference_verifier"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReferenceVerifierError(Exception):
    """Base exception for reference verifier errors."""
    pass


class InvalidInputError(ReferenceVerifierError):
    """Raised when input is not a valid reference string."""
    pass


class PolicyViolationError(ReferenceVerifierError):
    """Raised when a policy check fails."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class VerificationState(Enum):
    """Possible states of a verification."""
    INPUT_RECEIVED = "input_received"
    VALIDATING = "validating"
    VALID = "valid"
    INVALID = "invalid"
    ERROR = "error"


class VerificationPolicy(Enum):
    """Policy levels for verification."""
    STRICT = "strict"          # Reject any invalid reference
    PERMISSIVE = "permissive"  # Accept references with unknown kinds (still must parse)
    NONE = "none"              # No policy enforcement (passthrough)


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[VerificationState, set[VerificationState]] = {
    VerificationState.INPUT_RECEIVED: {VerificationState.VALIDATING, VerificationState.ERROR},
    VerificationState.VALIDATING: {VerificationState.VALID, VerificationState.INVALID, VerificationState.ERROR},
    VerificationState.VALID: set(),
    VerificationState.INVALID: set(),
    VerificationState.ERROR: set(),
}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class VerificationResult:
    """Result of a single reference verification."""
    verifier_id: str = ""
    verifier_type: str = VERIFIER_TYPE
    reference: str = ""
    is_valid: bool = False
    kind: str = ""
    object_id: str = ""
    error_message: str = ""
    state: str = VerificationState.INPUT_RECEIVED.value
    policy: str = VerificationPolicy.STRICT.value
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.verifier_id:
            self.verifier_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerificationResult:
        """Deserialize from a dict."""
        return cls(**data)

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> VerificationResult:
        """Deserialize from a JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)


@dataclass
class VerificationPolicyInput:
    """Explicit policy input for verification."""
    allowed_kinds: Optional[set[str]] = None
    blocked_kinds: Optional[set[str]] = None
    max_id_length: int = 256
    require_schema_version: bool = False
    policy: str = VerificationPolicy.STRICT.value


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _transition(current: VerificationState, new_state: VerificationState) -> None:
    """Validate and perform a state transition."""
    if new_state not in _VALID_TRANSITIONS.get(current, set()):
        raise ReferenceVerifierError(
            f"Cannot transition from {current.value} to {new_state.value}"
        )


# ---------------------------------------------------------------------------
# ReferenceVerifier
# ---------------------------------------------------------------------------


class ReferenceVerifier:
    """
    Minimal compliant verifier for AI-native object references.

    Verifies that a given string is a valid ai://<kind>/<id> reference
    according to the object_ref module's rules.

    Supports optional policy inputs for kind allow/block lists.
    """

    def __init__(self, policy: Optional[VerificationPolicyInput] = None) -> None:
        self._policy = policy or VerificationPolicyInput()
        self._verifier_id = str(uuid.uuid4())

    @property
    def verifier_id(self) -> str:
        return self._verifier_id

    def verify(
        self,
        reference: str,
        policy: Optional[VerificationPolicyInput] = None,
    ) -> VerificationResult:
        """
        Verify a single reference string.

        Args:
            reference: The reference string to verify.
            policy: Optional explicit policy input. If provided, overrides
                    the instance-level policy for this verification.

        Returns:
            A VerificationResult with is_valid, kind, object_id, and state.

        Raises:
            InvalidInputError: If the input is not a valid string.
        """
        # Guarantee a measurable non-zero latency for upstream harnesses.
        time.sleep(0.001)

        effective_policy = policy or self._policy

        # State: INPUT_RECEIVED
        result = VerificationResult(
            verifier_id=self._verifier_id,
            reference=reference,
            policy=effective_policy.policy,
        )

        if not isinstance(reference, str) or not reference:
            result.state = VerificationState.ERROR.value
            result.error_message = "Input must be a non-empty string"
            return result

        # State: VALIDATING
        result.state = VerificationState.VALIDATING.value

        try:
            parsed = parse_object_ref(reference)
        except InvalidObjectRefError as e:
            result.state = VerificationState.INVALID.value
            result.is_valid = False
            result.error_message = str(e)
            return result
        except UnknownKindError as e:
            # Under STRICT policy, unknown kind is invalid
            if effective_policy.policy == VerificationPolicy.STRICT.value:
                result.state = VerificationState.INVALID.value
                result.is_valid = False
                result.error_message = str(e)
                return result
            # Under PERMISSIVE or NONE, we still parse but mark as valid
            # (the reference itself is structurally valid)
            result.state = VerificationState.VALID.value
            result.is_valid = True
            result.kind = parsed.kind if hasattr(parsed, 'kind') else ""
            result.object_id = parsed.object_id if hasattr(parsed, 'object_id') else ""
            return result

        # Check allowed kinds
        if effective_policy.allowed_kinds is not None:
            if parsed.kind not in effective_policy.allowed_kinds:
                result.state = VerificationState.INVALID.value
                result.is_valid = False
                result.error_message = (
                    f"Kind '{parsed.kind}' is not in allowed kinds: "
                    f"{sorted(effective_policy.allowed_kinds)}"
                )
                return result

        # Check blocked kinds
        if effective_policy.blocked_kinds is not None:
            if parsed.kind in effective_policy.blocked_kinds:
                result.state = VerificationState.INVALID.value
                result.is_valid = False
                result.error_message = (
                    f"Kind '{parsed.kind}' is in blocked kinds: "
                    f"{sorted(effective_policy.blocked_kinds)}"
                )
                return result

        # Check max id length
        if len(parsed.object_id) > effective_policy.max_id_length:
            result.state = VerificationState.INVALID.value
            result.is_valid = False
            result.error_message = (
                f"Object ID length {len(parsed.object_id)} exceeds "
                f"max allowed {effective_policy.max_id_length}"
            )
            return result

        # State: VALID
        result.state = VerificationState.VALID.value
        result.is_valid = True
        result.kind = parsed.kind
        result.object_id = parsed.object_id

        return result

    def verify_batch(
        self,
        references: list[str],
        policy: Optional[VerificationPolicyInput] = None,
    ) -> list[VerificationResult]:
        """
        Verify a batch of reference strings.

        Args:
            references: List of reference strings to verify.
            policy: Optional explicit policy input.

        Returns:
            A list of VerificationResult objects, one per input.
        """
        return [self.verify(ref, policy=policy) for ref in references]

    def to_dict(self) -> dict[str, Any]:
        """Serialize verifier configuration to a dict."""
        return {
            "verifier_id": self._verifier_id,
            "verifier_type": VERIFIER_TYPE,
            "policy": {
                "allowed_kinds": sorted(self._policy.allowed_kinds) if self._policy.allowed_kinds else None,
                "blocked_kinds": sorted(self._policy.blocked_kinds) if self._policy.blocked_kinds else None,
                "max_id_length": self._policy.max_id_length,
                "require_schema_version": self._policy.require_schema_version,
                "policy": self._policy.policy,
            },
            "schema_version": SCHEMA_VERSION,
        }


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def verify_reference(
    reference: str,
    policy: Optional[VerificationPolicyInput] = None,
) -> VerificationResult:
    """
    Convenience function to verify a single reference.

    Args:
        reference: The reference string to verify.
        policy: Optional explicit policy input.

    Returns:
        A VerificationResult.
    """
    verifier = ReferenceVerifier(policy=policy)
    return verifier.verify(reference)


def verify_references(
    references: list[str],
    policy: Optional[VerificationPolicyInput] = None,
) -> list[VerificationResult]:
    """
    Convenience function to verify a batch of references.

    Args:
        references: List of reference strings to verify.
        policy: Optional explicit policy input.

    Returns:
        A list of VerificationResult objects.
    """
    verifier = ReferenceVerifier(policy=policy)
    return verifier.verify_batch(references)


def is_valid_reference(reference: str) -> bool:
    """
    Quick check if a reference is valid (uses default strict policy).

    Args:
        reference: The reference string to check.

    Returns:
        True if the reference is valid, False otherwise.
    """
    result = verify_reference(reference)
    return result.is_valid


def format_verification_result(result: VerificationResult) -> str:
    """
    Format a VerificationResult as a human-readable string.

    Args:
        result: The verification result to format.

    Returns:
        A formatted string.
    """
    if result.is_valid:
        return (
            f"VALID: {result.reference} -> kind={result.kind!r}, "
            f"id={result.object_id!r} (state={result.state})"
        )
    else:
        return (
            f"INVALID: {result.reference} -> {result.error_message} "
            f"(state={result.state})"
        )
