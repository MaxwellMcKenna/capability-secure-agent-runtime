"""
Cross-verifier quorum: accept or reject work based on independent verifier
quorum and policy.

A narrow AI-native module that models quorum-based acceptance of work
evidenced by multiple verifier results. State transitions are explicit
so later waves can inspect, replay, or verify decisions.

Where authority, money, side effects, memory, or cross-peer communication
appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CrossVerifierQuorumError(Exception):
    """Base exception for cross-verifier quorum errors."""
    pass


class InvalidStateTransitionError(CrossVerifierQuorumError):
    """Raised when an invalid state transition is attempted."""
    pass


class InsufficientInputsError(CrossVerifierQuorumError):
    """Raised when not enough verifier inputs are provided."""
    pass


class PolicyViolationError(CrossVerifierQuorumError):
    """Raised when the quorum decision violates an explicit policy."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class QuorumRule(Enum):
    """Kind of quorum rule to apply."""
    MAJORITY = "majority"
    ALL = "all"
    AT_LEAST = "at_least"
    THRESHOLD_CONFIDENCE = "threshold_confidence"


class DecisionState(Enum):
    """Possible states of a quorum decision."""
    PENDING = "pending"
    EVALUATING = "evaluating"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    INCONCLUSIVE = "inconclusive"
    ERROR = "error"


# Valid state transitions
_VALID_TRANSITIONS: dict[DecisionState, set[DecisionState]] = {
    DecisionState.PENDING: {DecisionState.EVALUATING, DecisionState.ERROR},
    DecisionState.EVALUATING: {
        DecisionState.ACCEPTED,
        DecisionState.REJECTED,
        DecisionState.INCONCLUSIVE,
        DecisionState.ERROR,
    },
    DecisionState.ACCEPTED: set(),
    DecisionState.REJECTED: set(),
    DecisionState.INCONCLUSIVE: set(),
    DecisionState.ERROR: set(),
}


def _validate_transition(current: DecisionState, new: DecisionState) -> None:
    if new not in _VALID_TRANSITIONS.get(current, set()):
        raise InvalidStateTransitionError(
            f"Cannot transition from {current.value} to {new.value}"
        )


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VerifierQuorumInput:
    """A single verifier result for quorum evaluation."""
    verifier_id: str
    passed: bool
    confidence: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerifierQuorumInput:
        return cls(
            verifier_id=data["verifier_id"],
            passed=data["passed"],
            confidence=data.get("confidence", 0.0),
            evidence=data.get("evidence", {}),
        )


@dataclass(frozen=True)
class QuorumPolicy:
    """Policy that governs how a quorum decision is made.

    Authority, side effects, or cross-peer communication requirements
    must be expressed as explicit policy inputs.
    """
    rule: str = QuorumRule.MAJORITY.value
    min_verifiers: int = 1
    min_confidence: float = 0.0
    required_verifiers: frozenset[str] = field(default_factory=frozenset)
    allow_override: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        allowed_rules = {r.value for r in QuorumRule}
        if self.rule not in allowed_rules:
            raise ValueError(
                f"Invalid quorum rule '{self.rule}', expected one of {allowed_rules}"
            )
        if self.min_verifiers < 1:
            raise ValueError("min_verifiers must be at least 1")
        if self.min_confidence < 0.0 or self.min_confidence > 1.0:
            raise ValueError("min_confidence must be between 0.0 and 1.0")

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "min_verifiers": self.min_verifiers,
            "min_confidence": self.min_confidence,
            "required_verifiers": sorted(self.required_verifiers),
            "allow_override": self.allow_override,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuorumPolicy:
        return cls(
            rule=data.get("rule", QuorumRule.MAJORITY.value),
            min_verifiers=data.get("min_verifiers", 1),
            min_confidence=data.get("min_confidence", 0.0),
            required_verifiers=frozenset(data.get("required_verifiers", [])),
            allow_override=data.get("allow_override", False),
            metadata=data.get("metadata", {}),
        )


@dataclass
class QuorumDecision:
    """Result of evaluating a quorum of verifier inputs."""
    decision_id: str = ""
    state: str = DecisionState.PENDING.value
    policy: QuorumPolicy | None = None
    inputs: list[VerifierQuorumInput] = field(default_factory=list)
    passed_count: int = 0
    failed_count: int = 0
    confidence_avg: float = 0.0
    reasons: list[str] = field(default_factory=list)
    outcome: str = ""  # one of accepted, rejected, inconclusive
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.decision_id:
            self.decision_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, new_state: DecisionState) -> None:
        current = DecisionState(self.state)
        _validate_transition(current, new_state)
        self.state = new_state.value
        self.updated_at = _now_iso()

    def start_evaluation(self) -> None:
        """Transition from PENDING to EVALUATING."""
        self._transition(DecisionState.EVALUATING)

    def mark_accepted(self, reasons: list[str] | None = None) -> None:
        """Mark the decision as ACCEPTED."""
        self._transition(DecisionState.ACCEPTED)
        self.outcome = "accepted"
        if reasons:
            self.reasons = reasons

    def mark_rejected(self, reasons: list[str] | None = None) -> None:
        """Mark the decision as REJECTED."""
        self._transition(DecisionState.REJECTED)
        self.outcome = "rejected"
        if reasons:
            self.reasons = reasons

    def mark_inconclusive(self, reasons: list[str] | None = None) -> None:
        """Mark the decision as INCONCLUSIVE."""
        self._transition(DecisionState.INCONCLUSIVE)
        self.outcome = "inconclusive"
        if reasons:
            self.reasons = reasons

    def mark_error(self, reasons: list[str] | None = None) -> None:
        """Mark the decision as ERROR."""
        self._transition(DecisionState.ERROR)
        self.outcome = "error"
        if reasons:
            self.reasons = reasons

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision_id": self.decision_id,
            "state": self.state,
            "policy": self.policy.to_dict() if self.policy else None,
            "inputs": [i.to_dict() for i in self.inputs],
            "passed_count": self.passed_count,
            "failed_count": self.failed_count,
            "confidence_avg": self.confidence_avg,
            "reasons": list(self.reasons),
            "outcome": self.outcome,
            "schema_version": self.schema_version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> QuorumDecision:
        policy_data = data.get("policy")
        policy = QuorumPolicy.from_dict(policy_data) if policy_data else None
        inputs = [VerifierQuorumInput.from_dict(i) for i in data.get("inputs", [])]
        return cls(
            decision_id=data.get("decision_id", ""),
            state=data.get("state", DecisionState.PENDING.value),
            policy=policy,
            inputs=inputs,
            passed_count=data.get("passed_count", 0),
            failed_count=data.get("failed_count", 0),
            confidence_avg=data.get("confidence_avg", 0.0),
            reasons=data.get("reasons", []),
            outcome=data.get("outcome", ""),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str, sort_keys=True)

    @classmethod
    def from_json(cls, json_str: str) -> QuorumDecision:
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise CrossVerifierQuorumError(f"Invalid JSON: {e}") from e
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _compute_average_confidence(inputs: list[VerifierQuorumInput]) -> float:
    if not inputs:
        return 0.0
    total = sum(inp.confidence for inp in inputs)
    return total / len(inputs)


# ---------------------------------------------------------------------------
# CrossVerifierQuorum
# ---------------------------------------------------------------------------


class CrossVerifierQuorum:
    """
    Accepts or rejects work based on an independent verifier quorum
    and explicit policy.

    Authority, side effects, memory, or cross-peer communication are
    gated by the policy inputs.
    """

    def __init__(self, policy: QuorumPolicy) -> None:
        if not isinstance(policy, QuorumPolicy):
            raise ValueError("policy must be a QuorumPolicy instance")
        self._policy = policy

    @property
    def policy(self) -> QuorumPolicy:
        return self._policy

    def decide(self, inputs: list[VerifierQuorumInput]) -> QuorumDecision:
        """
        Evaluate a list of verifier inputs and produce a quorum decision.

        The decision object transitions through PENDING → EVALUATING → terminal state.

        Args:
            inputs: List of VerifierQuorumInput from independent verifiers.

        Returns:
            A QuorumDecision with outcome, counts, confidence, and reasons.

        Raises:
            InsufficientInputsError: If the number of inputs is less than the
                policy's min_verifiers.
        """
        decision = QuorumDecision(
            policy=self._policy,
            inputs=inputs,
        )

        # Transition to EVALUATING
        decision.start_evaluation()

        # Count passed/failed
        passed = [inp for inp in inputs if inp.passed]
        failed = [inp for inp in inputs if not inp.passed]
        decision.passed_count = len(passed)
        decision.failed_count = len(failed)
        decision.confidence_avg = _compute_average_confidence(inputs)

        # Check required verifiers
        required = self._policy.required_verifiers
        if required:
            missing_required = [
                vid for vid in required if vid not in [inp.verifier_id for inp in inputs]
            ]
            if missing_required:
                reason = f"Missing required verifiers: {sorted(missing_required)}"
                decision.mark_rejected(reasons=[reason])
                return decision

            # All required verifiers must have passed
            failed_required = [
                inp for inp in inputs if inp.verifier_id in required and not inp.passed
            ]
            if failed_required:
                reason = f"Required verifiers did not pass: {[inp.verifier_id for inp in failed_required]}"
                decision.mark_rejected(reasons=[reason])
                return decision

        # Enforce minimum number of inputs
        if len(inputs) < self._policy.min_verifiers:
            reason = (
                f"Insufficient verifier inputs: got {len(inputs)}, "
                f"need at least {self._policy.min_verifiers}"
            )
            decision.mark_inconclusive(reasons=[reason])
            return decision

        # Evaluate rule
        rule = self._policy.rule

        if rule == QuorumRule.ALL.value:
            if decision.failed_count == 0:
                decision.mark_accepted(reasons=["All verifiers passed"])
            else:
                decision.mark_rejected(reasons=["Not all verifiers passed"])

        elif rule == QuorumRule.MAJORITY.value:
            if decision.passed_count > decision.failed_count:
                decision.mark_accepted(reasons=["Majority passed"])
            else:
                decision.mark_rejected(reasons=["Majority not achieved"])

        elif rule == QuorumRule.AT_LEAST.value:
            if decision.passed_count >= self._policy.min_verifiers:
                decision.mark_accepted(
                    reasons=[f"At least {self._policy.min_verifiers} passed"]
                )
            else:
                decision.mark_rejected(
                    reasons=[
                        f"Only {decision.passed_count}/{self._policy.min_verifiers} passed"
                    ]
                )

        elif rule == QuorumRule.THRESHOLD_CONFIDENCE.value:
            if decision.confidence_avg >= self._policy.min_confidence:
                decision.mark_accepted(
                    reasons=[
                        f"Average confidence {decision.confidence_avg:.4f} >= {self._policy.min_confidence}"
                    ]
                )
            else:
                decision.mark_rejected(
                    reasons=[
                        f"Average confidence {decision.confidence_avg:.4f} < {self._policy.min_confidence}"
                    ]
                )

        else:
            # Should not happen because QuorumPolicy validates on creation
            decision.mark_error(reasons=[f"Unknown rule: {rule}"])

        return decision


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------


def decide_quorum(inputs: list[VerifierQuorumInput], policy: QuorumPolicy) -> QuorumDecision:
    """Convenience function: instantly evaluate a quorum against a policy."""
    quorum = CrossVerifierQuorum(policy)
    return quorum.decide(inputs)


def policy_from_dict(data: dict[str, Any]) -> QuorumPolicy:
    """Create a QuorumPolicy from a dictionary."""
    return QuorumPolicy.from_dict(data)


def decision_from_dict(data: dict[str, Any]) -> QuorumDecision:
    """Create a QuorumDecision from a dictionary."""
    return QuorumDecision.from_dict(data)
