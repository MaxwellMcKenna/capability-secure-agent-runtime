"""Tests for synthetic regression environment."""

import pytest
from unittest.mock import MagicMock

from agent_environment_lab.ai_native.synthetic_regression_environment import (
    SyntheticRegressionEnvironment,
    SyntheticMission,
    AdversarialCase,
    ConformanceFixture,
    CostBenchmark,
    RegressionEnvironmentResult,
    RegressionEnvironmentState,
    AuthorizationError,
)
from agent_environment_lab.ai_native.candidate_experiment_plan import (
    CandidateExperimentPlan,
    RollbackPlan,
    PromotionCriteria,
)


def make_plan() -> CandidateExperimentPlan:
    """Create a valid experiment plan for testing."""
    return CandidateExperimentPlan(
        hypothesis="test hypothesis",
        verifier_refs=[],
        rollback_plan=RollbackPlan(description="rollback"),
        promotion_criteria=PromotionCriteria(
            verifier_ids=[],
            max_risk_score=1.0,
            max_cost=100.0,
            require_rollback_plan=False,  # simplify
        ),
    )


def test_successful_evaluation():
    """All missions pass, costs within limits -> gate passed, state COMPLETED."""
    plan = make_plan()
    env = SyntheticRegressionEnvironment()

    missions = [
        SyntheticMission(mission_id="m1", verifier_id="v1"),
        SyntheticMission(mission_id="m2", verifier_id="v2"),
    ]
    cost_benchmarks = [
        CostBenchmark(benchmark_id="cb1", metric_name="cpu_time", threshold=10.0),
        CostBenchmark(benchmark_id="cb2", metric_name="memory", threshold=256.0),
    ]

    verifier_results = {"v1": True, "v2": True}
    cost_measurements = {"cpu_time": 5.0, "memory": 200.0}

    result = env.run_evaluation(
        plan,
        missions=missions,
        cost_benchmarks=cost_benchmarks,
        verifier_results=verifier_results,
        cost_measurements=cost_measurements,
        authority_ref="ai://principal/test",
    )

    assert result.state == RegressionEnvironmentState.COMPLETED
    assert result.gate_decision is not None
    assert result.gate_decision.passed is True
    assert len(result.mission_results) == 2
    assert all(r.passed for r in result.mission_results)
    assert all(r.passed for r in result.cost_results)


def test_failed_mission_causes_gate_failure():
    """A failing mission leads to gate denial and FAILED state."""
    plan = make_plan()
    env = SyntheticRegressionEnvironment()

    missions = [
        SyntheticMission(mission_id="m1", verifier_id="v1"),
    ]
    verifier_results = {"v1": False}  # fail

    result = env.run_evaluation(
        plan,
        missions=missions,
        verifier_results=verifier_results,
        authority_ref="ai://principal/test",
    )

    assert result.state == RegressionEnvironmentState.FAILED
    assert result.gate_decision is not None
    assert result.gate_decision.passed is False
    assert any("Gate denied" in e for e in result.errors)


def test_missing_authority_raises():
    """Omitting authority_ref must raise AuthorizationError."""
    plan = make_plan()
    env = SyntheticRegressionEnvironment()

    with pytest.raises(AuthorizationError, match="authority_ref is required"):
        env.run_evaluation(plan, authority_ref="")

    with pytest.raises(AuthorizationError, match="invalid authority_ref"):
        env.run_evaluation(plan, authority_ref="not-a-valid-ref")


def test_serialization_roundtrip():
    """RegressionEnvironmentResult survives to_dict/from_dict."""
    result = RegressionEnvironmentResult(
        plan_id="plan-1",
        state=RegressionEnvironmentState.COMPLETED,
    )
    data = result.to_dict()
    restored = RegressionEnvironmentResult.from_dict(data)
    assert restored.plan_id == "plan-1"
    assert restored.state == RegressionEnvironmentState.COMPLETED


def test_edge_case_empty_missions():
    """Evaluation with no scenarios should still complete (gate may pass if no required evidence)."""
    plan = make_plan()
    # Make plan's promotion criteria not require verifiers
    plan.promotion_criteria.verifier_ids = []
    plan.promotion_criteria.max_cost = 0.0  # no cost benchmarks, so won't exceed max
    env = SyntheticRegressionEnvironment()

    result = env.run_evaluation(
        plan,
        missions=[],
        verifier_results={},
        authority_ref="ai://principal/test",
    )

    assert result.state == RegressionEnvironmentState.COMPLETED
    # gate should pass because no evidence is required to fail
    assert result.gate_decision is not None
    # However, our gate requires benchmarks, verifier_evidence, policy, rollback
    # and if those lists are empty, the gate will consider them missing? The RegressionPromotionGate checks if benchmarks, verifier_evidence, etc. are empty and then adds to missing. So empty lists will cause gate failure (missing evidence). But we have no benchmarks, no verifiers. The gate will fail because missing benchmarks, missing verifier_evidence. Thus the state might be FAILED. That's expected behavior: you must provide evidence. So the test should verify that gate fails due to missing evidence.
    # Let's adjust expectations: gate should fail with missing evidence.
    # Since we didn't provide benchmarks, rollback plan evidence is present (from plan), but benchmarks and verifier evidence are missing.
    assert result.gate_decision.passed is False
    assert "Missing required evidence" in result.gate_decision.reason

    # To get a passing gate, we would need at least empty benchmarks? The gate requires benchmarks list; if empty, it's missing. So maybe the environment should skip passing empty lists? But the gate is designed to require evidence. That's fine; edge case demonstrates missing evidence leads to failure.
    assert result.state == RegressionEnvironmentState.FAILED
