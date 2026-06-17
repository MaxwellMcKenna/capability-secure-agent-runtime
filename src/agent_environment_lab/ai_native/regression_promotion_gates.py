"""
Regression promotion gates: promote only after benchmarks, verifier evidence,
policy checks, and rollback plans pass.

Provides typed dataclasses for evidence and a gate that evaluates the combined
inputs against explicit criteria. Models explicit state transitions:
PENDING -> EVALUATING -> PASSED / FAILED / DENIED.

Where authority, money, side effects, memory, or cross-peer communication
appear, the gate requires explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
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


class RegressionGateError(Exception):
    """Base exception for regression promotion gate errors."""

    pass


class InvalidStateTransitionError(RegressionGateError):
    """Raised when an invalid state transition is attempted."""

    pass


class MissingEvidenceError(RegressionGateError):
    """Raised when required evidence is missing."""

    pass


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


class GateState(str, Enum):
    """Possible states of a regression gate evaluation."""
    PENDING = "pending"
    EVALUATING = "evaluating"
    PASSED = "passed"
    FAILED = "failed"
    DENIED = "denied"


_VALID_TRANSITIONS: dict[GateState, set[GateState]] = {
    GateState.PENDING: {GateState.EVALUATING},
    GateState.EVALUATING: {GateState.PASSED, GateState.FAILED, GateState.DENIED},
    GateState.PASSED: set(),
    GateState.FAILED: set(),
    GateState.DENIED: set(),
}


# ---------------------------------------------------------------------------
# Evidence dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkEvidence:
    """Benchmark results for a candidate improvement."""
    benchmark_id: str
    name: str
    metrics: dict[str, float] = field(default_factory=dict)
    passed: bool = False
    threshold: Optional[dict[str, float]] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_complete(self) -> bool:
        """Check that the evidence includes required fields."""
        return bool(self.benchmark_id and self.name)


@dataclass(frozen=True)
class VerifierEvidence:
    """Verifier run results for a candidate improvement."""
    verifier_id: str
    passed: bool = False
    confidence: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_complete(self) -> bool:
        return bool(self.verifier_id and self.confidence >= 0.0)


@dataclass(frozen=True)
class PolicyCheckEvidence:
    """Policy evaluation outcome for a candidate improvement."""
    policy_id: str
    allowed: bool = False
    reason: str = ""
    domain: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_complete(self) -> bool:
        return bool(self.policy_id)


@dataclass(frozen=True)
class RollbackPlanEvidence:
    """Rollback plan for a candidate improvement."""
    plan_id: str
    description: str = ""
    steps: list[str] = field(default_factory=list)
    reversible: bool = False
    approved_by: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def is_complete(self) -> bool:
        return bool(self.plan_id)


# ---------------------------------------------------------------------------
# Gate input
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegressionGateInput:
    """All evidence required by the regression promotion gate."""
    gate_id: str
    target_id: str  # e.g., instrument_id, variant_id
    target_type: str  # e.g., "instrument_promotion", "variant_promotion"
    benchmarks: list[BenchmarkEvidence] = field(default_factory=list)
    verifier_evidence: list[VerifierEvidence] = field(default_factory=list)
    policy_checks: list[PolicyCheckEvidence] = field(default_factory=list)
    rollback_plan: Optional[RollbackPlanEvidence] = None
    authority_ref: str = ""
    capabilities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.gate_id:
            object.__setattr__(self, "gate_id", str(uuid.uuid4()))


# ---------------------------------------------------------------------------
# Gate decision
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegressionGateDecision:
    """Result of evaluating a regression gate."""
    decision_id: str
    gate_id: str
    target_id: str
    state: GateState
    passed: bool
    reason: str
    missing_evidence: list[str] = field(default_factory=list)
    failed_checks: list[str] = field(default_factory=list)
    created_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.decision_id:
            object.__setattr__(self, "decision_id", str(uuid.uuid4()))
        if not self.created_at:
            object.__setattr__(self, "created_at", _now_iso())


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------


class RegressionPromotionGate:
    """
    Gate that only allows promotion when benchmarks, verifier evidence,
    policy checks, and a rollback plan all pass.

    The gate requires explicit evidence for each check category. Missing
    or failing evidence leads to a FAILED or DENIED state. The state
    machine progresses from PENDING -> EVALUATING -> PASSED/FAILED/DENIED.
    """

    def evaluate(self, input: RegressionGateInput) -> RegressionGateDecision:
        """
        Evaluate a promotion candidate against all gate checks.

        Returns a RegressionGateDecision with state and whether promotion
        is allowed.
        """
        # Start evaluation
        state = GateState.EVALUATING
        decision_kwargs: dict[str, Any] = {
            "gate_id": input.gate_id,
            "target_id": input.target_id,
            "state": state,
            "passed": False,
            "reason": "",
        }

        # 1. Validate inputs are present
        missing: list[str] = []
        if not input.benchmarks:
            missing.append("benchmarks")
        if not input.verifier_evidence:
            missing.append("verifier_evidence")
        if not input.policy_checks:
            missing.append("policy_checks")
        if not input.rollback_plan:
            missing.append("rollback_plan")
        # Authority requirement: if cross‑peer or side effects appear, authority_ref must be provided
        # For simplicity, we require authority_ref when target_type involves promotion
        if input.target_type in ("instrument_promotion", "variant_promotion") and not input.authority_ref:
            missing.append("authority_ref")

        if missing:
            decision_kwargs["state"] = GateState.FAILED
            decision_kwargs["reason"] = f"Missing required evidence: {', '.join(missing)}"
            decision_kwargs["missing_evidence"] = missing
            return RegressionGateDecision(**decision_kwargs)

        # 2. Evaluate benchmarks
        benchmark_passed = all(b.passed for b in input.benchmarks)
        if not benchmark_passed:
            decision_kwargs["state"] = GateState.FAILED
            failed_names = [b.name for b in input.benchmarks if not b.passed]
            decision_kwargs["reason"] = f"Benchmarks failed: {', '.join(failed_names)}"
            decision_kwargs["failed_checks"] = [f"benchmark:{n}" for n in failed_names]
            return RegressionGateDecision(**decision_kwargs)

        # 3. Evaluate verifier evidence
        verifier_passed = all(v.passed for v in input.verifier_evidence)
        if not verifier_passed:
            decision_kwargs["state"] = GateState.FAILED
            failed_names = [v.verifier_id for v in input.verifier_evidence if not v.passed]
            decision_kwargs["reason"] = f"Verifiers failed: {', '.join(failed_names)}"
            decision_kwargs["failed_checks"] = [f"verifier:{n}" for n in failed_names]
            return RegressionGateDecision(**decision_kwargs)

        # 4. Evaluate policy checks
        policy_allowed = all(p.allowed for p in input.policy_checks)
        if not policy_allowed:
            denied_policies = [p.policy_id for p in input.policy_checks if not p.allowed]
            decision_kwargs["state"] = GateState.DENIED
            decision_kwargs["reason"] = f"Policy checks denied: {', '.join(denied_policies)}"
            decision_kwargs["failed_checks"] = [f"policy:{n}" for n in denied_policies]
            return RegressionGateDecision(**decision_kwargs)

        # 5. Evaluate rollback plan
        rollback = input.rollback_plan
        if not rollback.is_complete():
            decision_kwargs["state"] = GateState.FAILED
            decision_kwargs["reason"] = "Rollback plan is incomplete"
            decision_kwargs["failed_checks"] = ["rollback_plan"]
            return RegressionGateDecision(**decision_kwargs)
        # A rollback plan should be reversible or at least have steps
        if not rollback.reversible and not rollback.steps:
            decision_kwargs["state"] = GateState.DENIED
            decision_kwargs["reason"] = "Rollback plan is not reversible and has no steps"
            decision_kwargs["failed_checks"] = ["rollback_plan"]
            return RegressionGateDecision(**decision_kwargs)

        # All checks passed
        decision_kwargs["state"] = GateState.PASSED
        decision_kwargs["passed"] = True
        decision_kwargs["reason"] = "All regression promotion gates passed"
        return RegressionGateDecision(**decision_kwargs)

    # ------------------------------------------------------------------
    # Serialization helpers (for inspection / replay)
    # ------------------------------------------------------------------

    @staticmethod
    def input_to_dict(input: RegressionGateInput) -> dict[str, Any]:
        """Serialize gate input to a dict."""
        return {
            "gate_id": input.gate_id,
            "target_id": input.target_id,
            "target_type": input.target_type,
            "benchmarks": [
                {
                    "benchmark_id": b.benchmark_id,
                    "name": b.name,
                    "metrics": b.metrics,
                    "passed": b.passed,
                    "threshold": b.threshold,
                    "metadata": b.metadata,
                }
                for b in input.benchmarks
            ],
            "verifier_evidence": [
                {
                    "verifier_id": v.verifier_id,
                    "passed": v.passed,
                    "confidence": v.confidence,
                    "details": v.details,
                    "metadata": v.metadata,
                }
                for v in input.verifier_evidence
            ],
            "policy_checks": [
                {
                    "policy_id": p.policy_id,
                    "allowed": p.allowed,
                    "reason": p.reason,
                    "domain": p.domain,
                    "metadata": p.metadata,
                }
                for p in input.policy_checks
            ],
            "rollback_plan": (
                {
                    "plan_id": input.rollback_plan.plan_id,
                    "description": input.rollback_plan.description,
                    "steps": input.rollback_plan.steps,
                    "reversible": input.rollback_plan.reversible,
                    "approved_by": input.rollback_plan.approved_by,
                    "metadata": input.rollback_plan.metadata,
                }
                if input.rollback_plan
                else None
            ),
            "authority_ref": input.authority_ref,
            "capabilities": input.capabilities,
            "metadata": input.metadata,
        }

    @staticmethod
    def input_from_dict(data: dict[str, Any]) -> RegressionGateInput:
        """Deserialize gate input from a dict."""
        benchmarks = [
            BenchmarkEvidence(
                benchmark_id=b["benchmark_id"],
                name=b["name"],
                metrics=b.get("metrics", {}),
                passed=b.get("passed", False),
                threshold=b.get("threshold"),
                metadata=b.get("metadata", {}),
            )
            for b in data.get("benchmarks", [])
        ]
        verifiers = [
            VerifierEvidence(
                verifier_id=v.get("verifier_id", ""),
                passed=v.get("passed", False),
                confidence=v.get("confidence", 0.0),
                details=v.get("details", {}),
                metadata=v.get("metadata", {}),
            )
            for v in data.get("verifier_evidence", [])
        ]
        policies = [
            PolicyCheckEvidence(
                policy_id=p.get("policy_id", ""),
                allowed=p.get("allowed", False),
                reason=p.get("reason", ""),
                domain=p.get("domain", ""),
                metadata=p.get("metadata", {}),
            )
            for p in data.get("policy_checks", [])
        ]
        rp = data.get("rollback_plan")
        rollback = None
        if rp:
            rollback = RollbackPlanEvidence(
                plan_id=rp["plan_id"],
                description=rp.get("description", ""),
                steps=rp.get("steps", []),
                reversible=rp.get("reversible", False),
                approved_by=rp.get("approved_by", ""),
                metadata=rp.get("metadata", {}),
            )
        return RegressionGateInput(
            gate_id=data.get("gate_id", ""),
            target_id=data.get("target_id", ""),
            target_type=data.get("target_type", ""),
            benchmarks=benchmarks,
            verifier_evidence=verifiers,
            policy_checks=policies,
            rollback_plan=rollback,
            authority_ref=data.get("authority_ref", ""),
            capabilities=data.get("capabilities", []),
            metadata=data.get("metadata", {}),
        )

    @staticmethod
    def decision_to_dict(decision: RegressionGateDecision) -> dict[str, Any]:
        """Serialize gate decision to a dict."""
        return {
            "decision_id": decision.decision_id,
            "gate_id": decision.gate_id,
            "target_id": decision.target_id,
            "state": decision.state.value,
            "passed": decision.passed,
            "reason": decision.reason,
            "missing_evidence": decision.missing_evidence,
            "failed_checks": decision.failed_checks,
            "created_at": decision.created_at,
            "metadata": decision.metadata,
        }

    @staticmethod
    def decision_from_dict(data: dict[str, Any]) -> RegressionGateDecision:
        """Deserialize gate decision from a dict."""
        return RegressionGateDecision(
            decision_id=data.get("decision_id", ""),
            gate_id=data.get("gate_id", ""),
            target_id=data.get("target_id", ""),
            state=GateState(data.get("state", "pending")),
            passed=data.get("passed", False),
            reason=data.get("reason", ""),
            missing_evidence=data.get("missing_evidence", []),
            failed_checks=data.get("failed_checks", []),
            created_at=data.get("created_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
