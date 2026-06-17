"""
Improvement Verifier Bundle: aggregate benchmark, proof, security, privacy,
compatibility, and rollback evidence for candidate promotion.

Provides typed dataclasses and a bundle that collects the required evidence,
validates completeness, and produces a RegressionGateInput for promotion
evaluation.  Models explicit state transitions so later waves can inspect,
replay, or verify them.

Where authority, money, side effects, memory, or cross-peer communication
appear, the bundle requires explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional, List

from .regression_promotion_gates import (
    BenchmarkEvidence,
    RollbackPlanEvidence,
    VerifierEvidence,
    PolicyCheckEvidence,
    RegressionGateInput,
    RegressionGateDecision,
    RegressionPromotionGate,
)
from .proof_model import Proof
from .security_conformance import ConformanceSuiteResult, ConformanceTestResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# Bundle state machine
_STATE_PENDING = "pending"
_STATE_BUILDING = "building"
_STATE_READY = "ready"
_STATE_EVALUATED = "evaluated"
_STATE_PROMOTED = "promoted"
_STATE_DENIED = "denied"

_VALID_STATES = frozenset({
    _STATE_PENDING,
    _STATE_BUILDING,
    _STATE_READY,
    _STATE_EVALUATED,
    _STATE_PROMOTED,
    _STATE_DENIED,
})

_ALLOWED_TRANSITIONS: dict[str, frozenset[str]] = {
    _STATE_PENDING: frozenset({_STATE_BUILDING}),
    _STATE_BUILDING: frozenset({_STATE_READY, _STATE_DENIED}),
    _STATE_READY: frozenset({_STATE_EVALUATED}),
    _STATE_EVALUATED: frozenset({_STATE_PROMOTED, _STATE_DENIED}),
    _STATE_PROMOTED: frozenset(),
    _STATE_DENIED: frozenset(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BundleError(Exception):
    """Base exception for improvement verifier bundle errors."""
    pass


class InvalidStateTransitionError(BundleError):
    """Raised when an invalid state transition is attempted."""
    pass


class BundleIncompleteError(BundleError):
    """Raised when a required evidence piece is missing."""
    pass


class MissingAuthorityError(BundleError):
    """Raised when authority_ref is required but missing."""
    pass


# ---------------------------------------------------------------------------
# Evidence dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompatibilityCheckEvidence:
    """Compatibility check result for a candidate improvement."""
    compatible: bool
    target_version: str = ""
    issues: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PrivacyCheckEvidence:
    """Privacy/side-effect check result for a candidate improvement."""
    passed: bool
    issues: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Bundle dataclass
# ---------------------------------------------------------------------------


@dataclass
class ImprovementVerifierBundle:
    """Aggregated verifier evidence bundle for candidate promotion."""

    bundle_id: str = ""
    candidate_id: str = ""
    target_id: str = ""
    benchmark_evidence: list[BenchmarkEvidence] = field(default_factory=list)
    proof_evidence: list[Proof] = field(default_factory=list)
    security_evidence: Optional[ConformanceSuiteResult] = None
    privacy_evidence: list[PrivacyCheckEvidence] = field(default_factory=list)
    compatibility_evidence: list[CompatibilityCheckEvidence] = field(default_factory=list)
    rollback_evidence: Optional[RollbackPlanEvidence] = None
    authority_ref: str = ""
    capabilities: list[str] = field(default_factory=list)
    state: str = _STATE_PENDING
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.bundle_id:
            self.bundle_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.state not in _VALID_STATES:
            raise ValueError(f"Invalid initial state: {self.state}")

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def transition_to(self, new_state: str) -> None:
        """Attempt a state transition. Raises InvalidStateTransitionError if not allowed."""
        current = self.state
        allowed = _ALLOWED_TRANSITIONS.get(current, frozenset())
        if new_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition from {current!r} to {new_state!r}"
            )
        self.state = new_state
        self.updated_at = _now_iso()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def is_complete(self) -> bool:
        """Check that all required evidence categories are present and non-empty."""
        if not self.benchmark_evidence:
            return False
        if not self.proof_evidence:
            return False
        if self.rollback_evidence is None:
            return False
        if not self.authority_ref:
            return False
        # Security, privacy, compatibility are also required
        if self.security_evidence is None:
            return False
        if not self.privacy_evidence:
            return False
        if not self.compatibility_evidence:
            return False
        return True

    def require_complete(self) -> None:
        """Raise BundleIncompleteError if the bundle is incomplete."""
        if not self.is_complete():
            missing = []
            if not self.benchmark_evidence:
                missing.append("benchmark_evidence")
            if not self.proof_evidence:
                missing.append("proof_evidence")
            if self.rollback_evidence is None:
                missing.append("rollback_evidence")
            if not self.authority_ref:
                missing.append("authority_ref")
            if self.security_evidence is None:
                missing.append("security_evidence")
            if not self.privacy_evidence:
                missing.append("privacy_evidence")
            if not self.compatibility_evidence:
                missing.append("compatibility_evidence")
            raise BundleIncompleteError(
                f"Missing required evidence: {', '.join(missing)}"
            )

    # ------------------------------------------------------------------
    # Conversion helpers
    # ------------------------------------------------------------------

    def to_regression_gate_input(self) -> RegressionGateInput:
        """Convert bundle evidence into a RegressionGateInput for the gate."""
        self.require_complete()

        # Convert proof evidence to VerifierEvidence list
        verifier_evidence: list[VerifierEvidence] = []
        for proof in self.proof_evidence:
            ve = VerifierEvidence(
                verifier_id=f"proof:{proof.proof_id}",
                passed=(proof.state == "passed"),
                confidence=proof.confidence,
                details=proof.to_dict(),
            )
            verifier_evidence.append(ve)

        # Build policy checks from security, privacy, compatibility
        policy_checks: list[PolicyCheckEvidence] = []

        # Security conformance
        if self.security_evidence is not None:
            policy_checks.append(
                PolicyCheckEvidence(
                    policy_id="security_conformance",
                    allowed=self.security_evidence.passed,
                    reason="security conformance suite" if not self.security_evidence.passed else "",
                    domain="security",
                    metadata=self.security_evidence.to_dict(),
                )
            )

        # Each privacy check
        for priv in self.privacy_evidence:
            policy_checks.append(
                PolicyCheckEvidence(
                    policy_id="privacy_check",
                    allowed=priv.passed,
                    reason="; ".join(priv.issues) if not priv.passed else "",
                    domain="privacy",
                    metadata=dict(priv.details),
                )
            )

        # Each compatibility check
        for compat in self.compatibility_evidence:
            policy_checks.append(
                PolicyCheckEvidence(
                    policy_id="compatibility_check",
                    allowed=compat.compatible,
                    reason="; ".join(compat.issues) if not compat.compatible else "",
                    domain="compatibility",
                    metadata=dict(compat.details),
                )
            )

        return RegressionGateInput(
            gate_id=str(uuid.uuid4()),
            target_id=self.target_id,
            target_type="instrument_promotion",
            benchmarks=list(self.benchmark_evidence),
            verifier_evidence=verifier_evidence,
            policy_checks=policy_checks,
            rollback_plan=self.rollback_evidence,
            authority_ref=self.authority_ref,
            capabilities=list(self.capabilities),
        )

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, gate: RegressionPromotionGate) -> RegressionGateDecision:
        """Evaluate this bundle against the given regression promotion gate."""
        input_data = self.to_regression_gate_input()
        return gate.evaluate(input_data)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "bundle_id": self.bundle_id,
            "candidate_id": self.candidate_id,
            "target_id": self.target_id,
            "benchmark_evidence": [
                {
                    "benchmark_id": b.benchmark_id,
                    "name": b.name,
                    "metrics": b.metrics,
                    "passed": b.passed,
                    "threshold": b.threshold,
                    "metadata": b.metadata,
                }
                for b in self.benchmark_evidence
            ],
            "proof_evidence": [p.to_dict() for p in self.proof_evidence],
            "security_evidence": (
                self.security_evidence.to_dict()
                if self.security_evidence is not None
                else None
            ),
            "privacy_evidence": [
                {
                    "passed": p.passed,
                    "issues": p.issues,
                    "details": p.details,
                    "metadata": p.metadata,
                }
                for p in self.privacy_evidence
            ],
            "compatibility_evidence": [
                {
                    "compatible": c.compatible,
                    "target_version": c.target_version,
                    "issues": c.issues,
                    "details": c.details,
                    "metadata": c.metadata,
                }
                for c in self.compatibility_evidence
            ],
            "rollback_evidence": (
                None
                if self.rollback_evidence is None
                else {
                    "plan_id": self.rollback_evidence.plan_id,
                    "description": self.rollback_evidence.description,
                    "steps": self.rollback_evidence.steps,
                    "reversible": self.rollback_evidence.reversible,
                    "approved_by": self.rollback_evidence.approved_by,
                    "metadata": self.rollback_evidence.metadata,
                }
            ),
            "authority_ref": self.authority_ref,
            "capabilities": list(self.capabilities),
            "state": self.state,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ImprovementVerifierBundle:
        """Deserialize from a dict (as produced by to_dict)."""
        benchmarks = [
            BenchmarkEvidence(
                benchmark_id=b["benchmark_id"],
                name=b["name"],
                metrics=b.get("metrics", {}),
                passed=b.get("passed", False),
                threshold=b.get("threshold"),
                metadata=b.get("metadata", {}),
            )
            for b in data.get("benchmark_evidence", [])
        ]
        proofs = [Proof.from_dict(p) for p in data.get("proof_evidence", [])]

        sec_raw = data.get("security_evidence")
        security = None
        if sec_raw:
            results = [
                ConformanceTestResult(
                    test_name=r.get("test_name", ""),
                    passed=r.get("passed", False),
                    reason=r.get("reason", ""),
                    details=r.get("details", {}),
                )
                for r in sec_raw.get("results", [])
            ]
            security = ConformanceSuiteResult(
                suite_name=sec_raw.get("suite_name", ""),
                version=sec_raw.get("version", "1.0.0"),
                results=results,
                metadata=sec_raw.get("metadata", {}),
            )

        privacy = [
            PrivacyCheckEvidence(
                passed=p.get("passed", False),
                issues=p.get("issues", []),
                details=p.get("details", {}),
                metadata=p.get("metadata", {}),
            )
            for p in data.get("privacy_evidence", [])
        ]
        compat = [
            CompatibilityCheckEvidence(
                compatible=c.get("compatible", False),
                target_version=c.get("target_version", ""),
                issues=c.get("issues", []),
                details=c.get("details", {}),
                metadata=c.get("metadata", {}),
            )
            for c in data.get("compatibility_evidence", [])
        ]
        rb_raw = data.get("rollback_evidence")
        rollback = None
        if rb_raw:
            rollback = RollbackPlanEvidence(
                plan_id=rb_raw["plan_id"],
                description=rb_raw.get("description", ""),
                steps=rb_raw.get("steps", []),
                reversible=rb_raw.get("reversible", False),
                approved_by=rb_raw.get("approved_by", ""),
                metadata=rb_raw.get("metadata", {}),
            )

        return cls(
            bundle_id=data.get("bundle_id", ""),
            candidate_id=data.get("candidate_id", ""),
            target_id=data.get("target_id", ""),
            benchmark_evidence=benchmarks,
            proof_evidence=proofs,
            security_evidence=security,
            privacy_evidence=privacy,
            compatibility_evidence=compat,
            rollback_evidence=rollback,
            authority_ref=data.get("authority_ref", ""),
            capabilities=list(data.get("capabilities", [])),
            state=data.get("state", _STATE_PENDING),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def create_bundle(
    candidate_id: str,
    target_id: str,
    benchmark_evidence: list[BenchmarkEvidence],
    proof_evidence: list[Proof],
    security_evidence: ConformanceSuiteResult,
    privacy_evidence: list[PrivacyCheckEvidence],
    compatibility_evidence: list[CompatibilityCheckEvidence],
    rollback_evidence: RollbackPlanEvidence,
    authority_ref: str,
    capabilities: Optional[list[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> ImprovementVerifierBundle:
    """Create a new bundle in BUILDING state.

    All evidence is required. The caller must later transition to READY
    once the bundle is confirmed complete.
    """
    if not authority_ref:
        raise MissingAuthorityError("authority_ref is required")
    bundle = ImprovementVerifierBundle(
        candidate_id=candidate_id,
        target_id=target_id,
        benchmark_evidence=list(benchmark_evidence),
        proof_evidence=list(proof_evidence),
        security_evidence=security_evidence,
        privacy_evidence=list(privacy_evidence),
        compatibility_evidence=list(compatibility_evidence),
        rollback_evidence=rollback_evidence,
        authority_ref=authority_ref,
        capabilities=list(capabilities or []),
        metadata=dict(metadata or {}),
        state=_STATE_BUILDING,
    )
    return bundle
