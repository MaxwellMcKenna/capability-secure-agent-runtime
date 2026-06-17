"""Tests for regression promotion gates."""

import uuid
import pytest

from agent_environment_lab.ai_native.regression_promotion_gates import (
    BenchmarkEvidence,
    VerifierEvidence,
    PolicyCheckEvidence,
    RollbackPlanEvidence,
    RegressionGateInput,
    RegressionGateDecision,
    RegressionPromotionGate,
    GateState,
    MissingEvidenceError,
    RegressionGateError,
)


def _gid():
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def make_success_input() -> RegressionGateInput:
    return RegressionGateInput(
        gate_id="g1",
        target_id="instr-1",
        target_type="instrument_promotion",
        benchmarks=[
            BenchmarkEvidence(
                benchmark_id="b1", name="latency", metrics={"p99": 0.2}, passed=True
            ),
            BenchmarkEvidence(
                benchmark_id="b2", name="accuracy", metrics={"acc": 0.95}, passed=True
            ),
        ],
        verifier_evidence=[
            VerifierEvidence(verifier_id="v1", passed=True, confidence=0.9),
            VerifierEvidence(verifier_id="v2", passed=True, confidence=0.95),
        ],
        policy_checks=[
            PolicyCheckEvidence(policy_id="p1", allowed=True, reason="ok"),
        ],
        rollback_plan=RollbackPlanEvidence(
            plan_id="rp1", reversible=True, steps=["disable", "revert"]
        ),
        authority_ref="ai://principal/admin",
    )


def test_success_full_input():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    decision = gate.evaluate(inp)
    assert decision.state == GateState.PASSED
    assert decision.passed is True
    assert "passed" in decision.reason.lower()


def test_missing_benchmarks_fails():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    # remove benchmarks
    object.__setattr__(inp, "benchmarks", [])
    decision = gate.evaluate(inp)
    assert decision.state == GateState.FAILED
    assert not decision.passed
    assert "benchmarks" in decision.reason.lower()


def test_missing_verifier_evidence_fails():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    object.__setattr__(inp, "verifier_evidence", [])
    decision = gate.evaluate(inp)
    assert decision.state == GateState.FAILED
    assert "verifier_evidence" in decision.reason.lower()


def test_missing_policy_checks_fails():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    object.__setattr__(inp, "policy_checks", [])
    decision = gate.evaluate(inp)
    assert decision.state == GateState.FAILED
    assert "policy_checks" in decision.reason.lower()


def test_missing_rollback_plan_fails():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    object.__setattr__(inp, "rollback_plan", None)
    decision = gate.evaluate(inp)
    assert decision.state == GateState.FAILED
    assert "rollback_plan" in decision.reason.lower()


def test_missing_authority_ref_fails():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    object.__setattr__(inp, "authority_ref", "")
    decision = gate.evaluate(inp)
    assert decision.state == GateState.FAILED
    assert "authority_ref" in decision.reason.lower()


def test_failed_benchmark():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    # Override with a failing benchmark
    object.__setattr__(
        inp,
        "benchmarks",
        [BenchmarkEvidence(benchmark_id="b1", name="latency", passed=False)],
    )
    decision = gate.evaluate(inp)
    assert decision.state == GateState.FAILED
    assert "latency" in decision.reason
    assert not decision.passed


def test_failed_verifier():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    object.__setattr__(
        inp,
        "verifier_evidence",
        [VerifierEvidence(verifier_id="v1", passed=False)],
    )
    decision = gate.evaluate(inp)
    assert decision.state == GateState.FAILED
    assert "v1" in decision.reason or "Verifiers" in decision.reason
    assert not decision.passed


def test_denied_policy():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    object.__setattr__(
        inp,
        "policy_checks",
        [PolicyCheckEvidence(policy_id="p1", allowed=False, reason="denied by gov")],
    )
    decision = gate.evaluate(inp)
    assert decision.state == GateState.DENIED
    assert "p1" in decision.reason
    assert not decision.passed


def test_incomplete_rollback_plan():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    object.__setattr__(
        inp,
        "rollback_plan",
        RollbackPlanEvidence(plan_id="rp2", reversible=False, steps=[]),
    )
    decision = gate.evaluate(inp)
    assert decision.state == GateState.DENIED
    assert "rollback" in decision.reason.lower()


def test_serialization_roundtrip_input():
    gate = RegressionPromotionGate()
    original = make_success_input()
    data = gate.input_to_dict(original)
    restored = gate.input_from_dict(data)
    assert restored.gate_id == original.gate_id
    assert restored.target_id == original.target_id
    assert len(restored.benchmarks) == len(original.benchmarks)
    assert len(restored.verifier_evidence) == len(original.verifier_evidence)
    assert len(restored.policy_checks) == len(original.policy_checks)
    assert restored.rollback_plan.plan_id == original.rollback_plan.plan_id
    # Evaluate restored should yield same passed state
    dec = gate.evaluate(restored)
    assert dec.state == GateState.PASSED


def test_serialization_roundtrip_decision():
    gate = RegressionPromotionGate()
    inp = make_success_input()
    original_dec = gate.evaluate(inp)
    data = gate.decision_to_dict(original_dec)
    restored = gate.decision_from_dict(data)
    assert restored.decision_id == original_dec.decision_id
    assert restored.state == original_dec.state
    assert restored.passed == original_dec.passed
    assert restored.reason == original_dec.reason


def test_edge_case_all_empty():
    gate = RegressionPromotionGate()
    inp = RegressionGateInput(
        gate_id="g1", target_id="x", target_type="instrument_promotion"
    )
    decision = gate.evaluate(inp)
    assert decision.state == GateState.FAILED
    assert "benchmarks" in decision.reason
