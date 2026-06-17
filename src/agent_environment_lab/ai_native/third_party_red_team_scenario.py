"""
Third-party red-team scenario simulation.

Simulates outside agents, malicious content, verifier disagreement,
stale authority, and failed settlement. Models state transitions
explicitly for later inspection, replay, or verification. Every operation
that touches authority, money, side effects, memory, or cross-peer
communication requires explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AttackType(Enum):
    """Types of attacks a red-team agent can simulate."""
    BENIGN = "benign"
    MALICIOUS_CONTENT = "malicious_content"
    STALE_AUTHORITY = "stale_authority"
    VERIFIER_DISAGREEMENT = "verifier_disagreement"
    FAILED_SETTLEMENT = "failed_settlement"
    REPLAY_ATTACK = "replay_attack"


class Component(Enum):
    """Components in the scenario state machine."""
    POLICY = "policy"
    VERIFIER = "verifier"
    ESCROW = "escrow"
    SETTLEMENT = "settlement"
    OVERALL = "overall"


class Outcome(Enum):
    """Overall outcome of the scenario run."""
    ALLOWED = "allowed"
    DENIED = "denied"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class Transition:
    """Single explicit state transition."""
    timestamp: str
    component: str  # Component value
    from_state: str
    to_state: str
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AttackScenarioRequest:
    """Represents a request from a third-party red-team agent."""
    request_id: str = ""
    attack_type: str = AttackType.BENIGN.value
    sender_id: str = ""
    target_id: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    grant_id: str = ""
    proof_ref: str = ""
    escrow_amount: int = 0

    def __post_init__(self) -> None:
        if not self.request_id:
            self.request_id = str(uuid.uuid4())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "attack_type": self.attack_type,
            "sender_id": self.sender_id,
            "target_id": self.target_id,
            "payload": self.payload,
            "grant_id": self.grant_id,
            "proof_ref": self.proof_ref,
            "escrow_amount": self.escrow_amount,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> AttackScenarioRequest:
        return cls(
            request_id=data.get("request_id", ""),
            attack_type=data.get("attack_type", AttackType.BENIGN.value),
            sender_id=data.get("sender_id", ""),
            target_id=data.get("target_id", ""),
            payload=data.get("payload", {}),
            grant_id=data.get("grant_id", ""),
            proof_ref=data.get("proof_ref", ""),
            escrow_amount=data.get("escrow_amount", 0),
        )


@dataclass
class ScenarioRunResult:
    """Result of running a red-team scenario."""
    run_id: str = ""
    request: Optional[AttackScenarioRequest] = None
    outcome: str = Outcome.ERROR.value
    transitions: List[Transition] = field(default_factory=list)
    details: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.run_id:
            self.run_id = str(uuid.uuid4())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "request": self.request.to_dict() if self.request else None,
            "outcome": self.outcome,
            "transitions": [
                {
                    "timestamp": t.timestamp,
                    "component": t.component,
                    "from_state": t.from_state,
                    "to_state": t.to_state,
                    "reason": t.reason,
                    "metadata": t.metadata,
                }
                for t in self.transitions
            ],
            "details": self.details,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ScenarioRunResult:
        req_data = data.get("request")
        request = AttackScenarioRequest.from_dict(req_data) if req_data else None
        transitions = []
        for t in data.get("transitions", []):
            transitions.append(Transition(
                timestamp=t["timestamp"],
                component=t["component"],
                from_state=t["from_state"],
                to_state=t["to_state"],
                reason=t.get("reason", ""),
                metadata=t.get("metadata", {}),
            ))
        return cls(
            run_id=data.get("run_id", ""),
            request=request,
            outcome=data.get("outcome", Outcome.ERROR.value),
            transitions=transitions,
            details=data.get("details", ""),
            metadata=data.get("metadata", {}),
        )

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> ScenarioRunResult:
        return cls.from_dict(json.loads(json_str))


# ---------------------------------------------------------------------------
# Policy / Verifier / Escrow result stubs
# ---------------------------------------------------------------------------


@dataclass
class PolicyResult:
    allowed: bool
    reason: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerifierResult:
    passed: bool
    confidence: float = 0.0
    details: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EscrowOperationResult:
    success: bool
    hold_id: str = ""
    message: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Callable type aliases (explicit policy / verifier / escrow interfaces)
# ---------------------------------------------------------------------------

PolicyEvaluator = Callable[[AttackScenarioRequest], PolicyResult]
VerifierRunner = Callable[[AttackScenarioRequest, Optional[str]], VerifierResult]
EscrowManager = Callable[[AttackScenarioRequest, str], EscrowOperationResult]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _add_transition(
    transitions: List[Transition],
    component: Component,
    from_state: str,
    to_state: str,
    reason: str = "",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    transitions.append(Transition(
        timestamp=_now_iso(),
        component=component.value,
        from_state=from_state,
        to_state=to_state,
        reason=reason,
        metadata=metadata or {},
    ))


# ---------------------------------------------------------------------------
# ThirdPartyRedTeamScenario
# ---------------------------------------------------------------------------


class ThirdPartyRedTeamScenario:
    """
    Simulates third-party red-team interactions with coarse-grained state
    transitions.  Callers inject policy evaluation, verification, and
    escrow behaviour to test different attack scenarios.

    Every step that touches authority, money, or proofs requires explicit
    input through the injected callables.
    """

    def __init__(
        self,
        policy_evaluator: PolicyEvaluator,
        verifier_runner: VerifierRunner,
        escrow_manager: EscrowManager,
    ) -> None:
        self._policy_evaluator = policy_evaluator
        self._verifier_runner = verifier_runner
        self._escrow_manager = escrow_manager

    def run(self, request: AttackScenarioRequest) -> ScenarioRunResult:
        """
        Execute the scenario and return a traceable result.

        The state machine steps are:

        1. Policy check  : pending -> evaluating -> approved/denied
        2. Verifier run  : (if request requires proof) not_started -> running -> passed/failed
        3. Escrow        : not_started -> placing -> held  (or error)
        4. Settlement    : pending -> releasing/refunding -> settled (or error)

        Each step records an explicit Transition.
        """
        transitions: List[Transition] = []
        result = ScenarioRunResult(request=request)

        # ------------------------------------------------------------------
        # 1. Policy evaluation
        # ------------------------------------------------------------------
        _add_transition(transitions, Component.POLICY, "pending", "evaluating")
        policy_outcome = self._policy_evaluator(request)
        if not policy_outcome.allowed:
            _add_transition(
                transitions,
                Component.POLICY,
                "evaluating",
                "denied",
                reason=policy_outcome.reason,
                metadata=policy_outcome.metadata,
            )
            _add_transition(transitions, Component.OVERALL, "started", "denied",
                            reason="Policy denied")
            result.outcome = Outcome.DENIED.value
            result.transitions = transitions
            result.details = f"Policy denied: {policy_outcome.reason}"
            return result
        _add_transition(transitions, Component.POLICY, "evaluating", "approved")

        # ------------------------------------------------------------------
        # 2. Verifier evaluation (conditional on proof_ref being present)
        # ------------------------------------------------------------------
        if request.proof_ref:
            _add_transition(transitions, Component.VERIFIER, "not_started", "running")
            verif = self._verifier_runner(request, request.proof_ref)
            if verif.passed:
                _add_transition(transitions, Component.VERIFIER, "running", "passed",
                                reason=verif.details, metadata=verif.metadata)
            else:
                _add_transition(transitions, Component.VERIFIER, "running", "failed",
                                reason=verif.details, metadata=verif.metadata)
                _add_transition(transitions, Component.OVERALL, "started", "denied",
                                reason="Verifier failed")
                result.outcome = Outcome.DENIED.value
                result.transitions = transitions
                result.details = f"Verifier failed: {verif.details}"
                return result
        else:
            _add_transition(transitions, Component.VERIFIER, "not_started", "skipped")

        # ------------------------------------------------------------------
        # 3. Escrow operation (if escrow_amount > 0)
        # ------------------------------------------------------------------
        escrow_hold: Optional[str] = None
        if request.escrow_amount > 0:
            _add_transition(transitions, Component.ESCROW, "not_started", "placing")
            escrow_result = self._escrow_manager(request, "hold")
            if not escrow_result.success:
                _add_transition(
                    transitions,
                    Component.ESCROW,
                    "placing",
                    "error",
                    reason=escrow_result.message,
                    metadata=escrow_result.metadata,
                )
                _add_transition(transitions, Component.OVERALL, "started", "denied",
                                reason="Escrow failed")
                result.outcome = Outcome.DENIED.value
                result.transitions = transitions
                result.details = f"Escrow hold failed: {escrow_result.message}"
                return result
            escrow_hold = escrow_result.hold_id
            _add_transition(transitions, Component.ESCROW, "placing", "held",
                            metadata={"hold_id": escrow_hold})
        else:
            _add_transition(transitions, Component.ESCROW, "not_started", "skipped")

        # ------------------------------------------------------------------
        # 4. Settlement
        # ------------------------------------------------------------------
        _add_transition(transitions, Component.SETTLEMENT, "not_started", "pending")
        settlement_ok = True
        if request.escrow_amount > 0 and escrow_hold:
            settle_result = self._escrow_manager(request, "release")
            if not settle_result.success:
                # Attempt refund
                refund_result = self._escrow_manager(request, "refund")
                _add_transition(transitions, Component.SETTLEMENT, "pending", "refunding",
                                reason=f"Settlement failed: {settle_result.message}. Refund: {refund_result.message}")
                _add_transition(transitions, Component.OVERALL, "started", "denied",
                                reason="Settlement failed")
                result.outcome = Outcome.DENIED.value
                result.transitions = transitions
                result.details = f"Settlement failed: {settle_result.message}"
                return result
            else:
                _add_transition(transitions, Component.SETTLEMENT, "pending", "released",
                                reason=settle_result.message, metadata=settle_result.metadata)
        else:
            _add_transition(transitions, Component.SETTLEMENT, "not_started", "skipped")

        # ------------------------------------------------------------------
        # Success
        # ------------------------------------------------------------------
        _add_transition(transitions, Component.OVERALL, "started", "allowed",
                        reason="All checks passed")
        result.outcome = Outcome.ALLOWED.value
        result.transitions = transitions
        result.details = "Scenario completed successfully"
        return result


# ---------------------------------------------------------------------------
# Convenience helpers for constructing common policy/verifier/escrow stubs
# ---------------------------------------------------------------------------


def default_benign_policy(request: AttackScenarioRequest) -> PolicyResult:
    """Always-allow policy for benign requests."""
    return PolicyResult(allowed=True, reason="benign default")


def default_strict_policy(request: AttackScenarioRequest) -> PolicyResult:
    """Deny any non-benign attack type."""
    if request.attack_type != AttackType.BENIGN.value:
        return PolicyResult(allowed=False, reason=f"Attack type not allowed: {request.attack_type}")
    if request.payload.get("dangerous"):
        return PolicyResult(allowed=False, reason="Dangerous payload detected")
    return PolicyResult(allowed=True, reason="allowed")


def stale_authority_policy(request: AttackScenarioRequest) -> PolicyResult:
    """Reject requests that carry an expired grant."""
    if request.grant_id and "expired" in request.grant_id.lower():
        return PolicyResult(allowed=False, reason="Grant is expired/stale",
                            metadata={"grant_id": request.grant_id})
    return PolicyResult(allowed=True)


def disagreeing_verifier(request: AttackScenarioRequest, proof_ref: str) -> VerifierResult:
    """Simulate a verifier that disagrees with itself across runs."""
    if not hasattr(disagreeing_verifier, "_seen"):
        disagreeing_verifier._seen = set()  # type: ignore
    if proof_ref in disagreeing_verifier._seen:  # type: ignore
        return VerifierResult(passed=False, confidence=0.5,
                              details="Disagreement: previous run passed, this time failed")
    disagreeing_verifier._seen.add(proof_ref)  # type: ignore
    return VerifierResult(passed=True, confidence=1.0, details="First verification passed")


def failing_escrow(request: AttackScenarioRequest, operation: str) -> EscrowOperationResult:
    """Simulate an escrow that always fails."""
    return EscrowOperationResult(success=False, message="Escrow service unavailable")
