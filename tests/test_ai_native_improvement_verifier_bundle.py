"""
Tests for ImprovementVerifierBundle.
"""

import json
import uuid
from datetime import datetime, timezone

import pytest

from agent_environment_lab.ai_native.improvement_verifier_bundle import (
    ImprovementVerifierBundle,
    CompatibilityCheckEvidence,
    PrivacyCheckEvidence,
    create_bundle,
    BundleIncompleteError,
    InvalidStateTransitionError,
    MissingAuthorityError,
    _STATE_PENDING,
    _STATE_BUILDING,
    _STATE_READY,
    _STATE_EVALUATED,
    _STATE_PROMOTED,
    _STATE_DENIED,
)
from agent_environment_lab.ai_native.regression_promotion_gates import (
    BenchmarkEvidence,
    RollbackPlanEvidence,
    RegressionPromotionGate,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.ai_native.security_conformance import (
    ConformanceSuiteResult,
    ConformanceTestResult,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def make_pass_proof(proof_id="p1") -> Proof:
    proof = Proof(proof_id=proof_id, claim="test", state=ProofState.PASSED.value, confidence=1.0)
    return proof


def make_fail_proof(proof_id="p2") -> Proof:
    proof = Proof(proof_id=proof_id, claim="test", state=ProofState.FAILED.value, confidence=0.0)
    return proof


def make_conformance_result(passed=True) -> ConformanceSuiteResult:
    results = [
        ConformanceTestResult(test_name="t1", passed=passed, reason="ok"),
    ]
    return ConformanceSuiteResult(suite_name="test", results=results, metadata={})


def make_minimal_bundle(**kwargs) -> ImprovementVerifierBundle:
    defaults = dict(
        candidate_id="cand_1",
        target_id="target_1",
        benchmark_evidence=[
            BenchmarkEvidence(benchmark_id="b1", name="speed", passed=True),
        ],
        proof_evidence=[make_pass_proof()],
        security_evidence=make_conformance_result(True),
        privacy_evidence=[PrivacyCheckEvidence(passed=True)],
        compatibility_evidence=[CompatibilityCheckEvidence(compatible=True)],
        rollback_evidence=RollbackPlanEvidence(
            plan_id="rb1", description="rollback", steps=["revert"], reversible=True,
        ),
        authority_ref="ai://principal/admin",
        capabilities=["*"],
    )
    defaults.update(kwargs)
    bundle = create_bundle(**defaults)
    bundle.transition_to(_STATE_READY)  # promote to ready
    return bundle


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestImprovementVerifierBundle:
    """Success, denial/failure, serialization, and edge cases."""

    def test_full_bundle_success_and_evaluation(self):
        """Success case: complete bundle passes regression gate."""
        bundle = make_minimal_bundle()
        assert bundle.is_complete()
        # Evaluate
        gate = RegressionPromotionGate()
        decision = bundle.evaluate(gate)
        assert decision.passed
        assert decision.state.value == "passed"
        # Transition to evaluated then promoted
        bundle.transition_to(_STATE_EVALUATED)
        assert bundle.state == _STATE_EVALUATED
        bundle.transition_to(_STATE_PROMOTED)
        assert bundle.state == _STATE_PROMOTED

    def test_incomplete_bundle_raises_on_gate_input(self):
        """Missing rollback evidence causes bundle to be incomplete."""
        bundle = make_minimal_bundle()
        bundle.rollback_evidence = None
        assert not bundle.is_complete()
        with pytest.raises(BundleIncompleteError):
            bundle.to_regression_gate_input()

    def test_bundle_missing_authority_fails(self):
        """Authority ref missing raises error at creation."""
        with pytest.raises(MissingAuthorityError):
            create_bundle(
                candidate_id="x",
                target_id="y",
                benchmark_evidence=[],
                proof_evidence=[],
                security_evidence=make_conformance_result(True),
                privacy_evidence=[],
                compatibility_evidence=[],
                rollback_evidence=RollbackPlanEvidence(plan_id="rb1"),
                authority_ref="",
            )

    def test_failed_security_denies_gate(self):
        """Security conformance failing causes gate to deny."""
        bundle = make_minimal_bundle(
            security_evidence=make_conformance_result(False),
        )
        gate = RegressionPromotionGate()
        decision = bundle.evaluate(gate)
        assert not decision.passed
        assert "security_conformance" in decision.failed_checks

    def test_failed_proof_denies_gate(self):
        """A failing proof leads to gate failure."""
        bundle = make_minimal_bundle(
            proof_evidence=[make_pass_proof(), make_fail_proof()],
        )
        gate = RegressionPromotionGate()
        decision = bundle.evaluate(gate)
        assert not decision.passed
        assert decision.failed_checks

    def test_privacy_denies_gate(self):
        """Privacy check failing blocks promotion."""
        bundle = make_minimal_bundle(
            privacy_evidence=[PrivacyCheckEvidence(passed=False, issues=["sensitive data"])],
        )
        gate = RegressionPromotionGate()
        decision = bundle.evaluate(gate)
        assert not decision.passed
        assert any("privacy_check" in c for c in decision.failed_checks)

    def test_compatibility_denies_gate(self):
        """Compatibility check failing blocks promotion."""
        bundle = make_minimal_bundle(
            compatibility_evidence=[CompatibilityCheckEvidence(compatible=False, issues=["api broken"])],
        )
        gate = RegressionPromotionGate()
        decision = bundle.evaluate(gate)
        assert not decision.passed
        assert any("compatibility_check" in c for c in decision.failed_checks)

    def test_serialization_roundtrip(self):
        """Bundle can be serialized and deserialized without loss."""
        bundle = make_minimal_bundle()
        data = bundle.to_dict()
        restored = ImprovementVerifierBundle.from_dict(data)
        assert restored.bundle_id == bundle.bundle_id
        assert restored.candidate_id == bundle.candidate_id
        assert restored.is_complete()
        # Evaluate restored bundle
        gate = RegressionPromotionGate()
        dec1 = bundle.evaluate(gate)
        dec2 = restored.evaluate(gate)
        assert dec1.passed == dec2.passed
        # Verify proof evidence restored
        assert len(restored.proof_evidence) == 1
        assert restored.proof_evidence[0].proof_id == bundle.proof_evidence[0].proof_id

    def test_state_transitions_invalid(self):
        """Invalid state transitions raise error."""
        bundle = ImprovementVerifierBundle()
        # from pending -> ready not allowed
        with pytest.raises(InvalidStateTransitionError):
            bundle.transition_to(_STATE_READY)
        bundle.transition_to(_STATE_BUILDING)
        with pytest.raises(InvalidStateTransitionError):
            bundle.transition_to(_STATE_EVALUATED)  # must be ready first
        bundle.transition_to(_STATE_READY)
        bundle.transition_to(_STATE_EVALUATED)
        # from evaluated -> denied
        bundle.transition_to(_STATE_DENIED)
        # terminal: denied -> anything raises
        with pytest.raises(InvalidStateTransitionError):
            bundle.transition_to(_STATE_PROMOTED)

    def test_empty_evidence_missing_authority_at_gate(self):
        """Bundle without authority_ref fails gate even if other evidence present."""
        bundle = make_minimal_bundle()
        bundle.authority_ref = ""
        # is_complete should return False because of missing authority
        assert not bundle.is_complete()
        with pytest.raises(BundleIncompleteError):
            bundle.to_regression_gate_input()

    def test_invalid_initial_state(self):
        """Creating a bundle with an invalid state raises ValueError."""
        with pytest.raises(ValueError):
            ImprovementVerifierBundle(state="phantom")


class TestConvenienceFactory:
    def test_create_bundle_sets_building_state(self):
        bundle = create_bundle(
            candidate_id="c1",
            target_id="t1",
            benchmark_evidence=[BenchmarkEvidence(benchmark_id="b", name="n")],
            proof_evidence=[make_pass_proof()],
            security_evidence=make_conformance_result(True),
            privacy_evidence=[PrivacyCheckEvidence(passed=True)],
            compatibility_evidence=[CompatibilityCheckEvidence(compatible=True)],
            rollback_evidence=RollbackPlanEvidence(plan_id="rb", steps=["stash"]),
            authority_ref="ai://principal/admin",
        )
        assert bundle.state == _STATE_BUILDING
        assert bundle.authority_ref == "ai://principal/admin"


class TestBundleEvidenceTypes:
    def test_privacy_evidence_frozen(self):
        p = PrivacyCheckEvidence(passed=False, issues=["leak"])
        with pytest.raises(Exception):
            p.passed = True  # frozen

    def test_compatibility_evidence_frozen(self):
        c = CompatibilityCheckEvidence(compatible=True, target_version="2.0")
        with pytest.raises(Exception):
            c.compatible = False
