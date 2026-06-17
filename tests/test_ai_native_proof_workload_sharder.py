"""
Tests for the proof workload sharder module (DS-406).
"""

import json
import uuid

import pytest

from agent_environment_lab.ai_native.proof_workload_sharder import (
    InsufficientVerifiersError,
    IndependenceConstraintError,
    InvalidShardPlanError,
    PlanStateTransitionError,
    ProofSharderError,
    ProofWorkload,
    ShardAssignment,
    ShardingPlan,
    VerifierAttributes,
    create_shard_plan,
    shard_assignment_from_dict,
    shard_assignment_to_dict,
    shard_plan_from_dict,
    shard_plan_to_dict,
    verifier_attrs_from_dict,
    verifier_attrs_to_dict,
    workload_from_dict,
    workload_to_dict,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_verifiers():
    """A set of verifiers with varying trust, cost, location, and independence groups."""
    return [
        VerifierAttributes(
            verifier_id="v-low-trust",
            trust_score=0.2,
            cost_per_verification=1.0,
            location="us-east",
            independence_group="provider-a",
        ),
        VerifierAttributes(
            verifier_id="v-high-trust",
            trust_score=0.9,
            cost_per_verification=5.0,
            location="us-east",
            independence_group="provider-b",
        ),
        VerifierAttributes(
            verifier_id="v-med-trust",
            trust_score=0.5,
            cost_per_verification=2.0,
            location="us-west",
            independence_group="provider-a",
        ),
        VerifierAttributes(
            verifier_id="v-eu",
            trust_score=0.7,
            cost_per_verification=3.0,
            location="eu-west",
            independence_group="provider-c",
        ),
        VerifierAttributes(
            verifier_id="v-cheap-low",
            trust_score=0.0,
            cost_per_verification=0.1,
            location="us-east",
            independence_group="provider-d",
        ),
    ]


@pytest.fixture
def low_risk_workload():
    return ProofWorkload(proof_id="proof-1", risk_score=0.1, required_quorum=1)


@pytest.fixture
def high_risk_workload():
    return ProofWorkload(
        proof_id="proof-2",
        risk_score=0.9,
        required_quorum=2,
        independence_constraint=True,
    )


# ---------------------------------------------------------------------------
# Unit tests for data types
# ---------------------------------------------------------------------------


def test_proof_workload_valid_creation():
    wl = ProofWorkload("p1")
    assert wl.proof_id == "p1"
    assert wl.risk_score == 0.5
    assert wl.required_quorum == 1


def test_proof_workload_invalid_risk():
    with pytest.raises(ValueError, match="risk_score"):
        ProofWorkload("p1", risk_score=1.5)


def test_proof_workload_invalid_quorum():
    with pytest.raises(ValueError, match="required_quorum"):
        ProofWorkload("p1", required_quorum=0)


def test_verifier_attrs_valid():
    va = VerifierAttributes("v1", trust_score=0.8, cost_per_verification=1.5)
    assert va.verifier_id == "v1"


def test_verifier_attrs_invalid_trust():
    with pytest.raises(ValueError, match="trust_score"):
        VerifierAttributes("v1", trust_score=-2.0)


# ---------------------------------------------------------------------------
# Shard assignment serialization
# ---------------------------------------------------------------------------


def test_shard_assignment_roundtrip():
    a1 = ShardAssignment.create("proof-1", "v1", "test reason")
    d = shard_assignment_to_dict(a1)
    a2 = shard_assignment_from_dict(d)
    assert a1 == a2


def test_shard_plan_roundtrip():
    plan = ShardingPlan(
        plan_id="plan-1",
        assignments=[
            ShardAssignment.create("p1", "v1"),
            ShardAssignment.create("p2", "v2"),
        ],
        state="planned",
        metadata={"desc": "test"},
    )
    d = shard_plan_to_dict(plan)
    plan2 = shard_plan_from_dict(d)
    assert plan.plan_id == plan2.plan_id
    assert plan.state == plan2.state
    assert plan.metadata == plan2.metadata
    assert len(plan.assignments) == len(plan2.assignments)


def test_workload_serialization():
    wl = ProofWorkload("p1", risk_score=0.8, required_quorum=2, data_locality="us-east")
    d = workload_to_dict(wl)
    wl2 = workload_from_dict(d)
    assert wl == wl2


def test_verifier_attrs_serialization():
    va = VerifierAttributes("v1", trust_score=0.6, location="eu-west", independence_group="g1")
    d = verifier_attrs_to_dict(va)
    va2 = verifier_attrs_from_dict(d)
    assert va == va2


# ---------------------------------------------------------------------------
# Basic shard planning
# ---------------------------------------------------------------------------


def test_single_low_risk_low_quorum(low_risk_workload, sample_verifiers):
    """Low risk workload with quorum=1 should pick the cheapest eligible verifier."""
    plan = create_shard_plan([low_risk_workload], sample_verifiers)
    assert len(plan.assignments) == 1
    a = plan.assignments[0]
    # Cheapest that meets risk threshold of 0.1: v-cheap-low (0.1 cost, trust 0.0) is eligible.
    assert a.verifier_id == "v-cheap-low"
    assert plan.state == "planned"


def test_high_risk_requires_high_trust(high_risk_workload, sample_verifiers):
    """High risk (0.9) demands trust >= 0.9. Only v-high-trust (0.9) qualifies. Should raise error."""
    with pytest.raises(InsufficientVerifiersError):
        create_shard_plan([high_risk_workload], sample_verifiers)


def test_high_risk_insufficient_verifiers(high_risk_workload, sample_verifiers):
    """High risk workload with quorum=2 but only one verifier meets trust threshold."""
    with pytest.raises(InsufficientVerifiersError, match="requires 2 verifiers"):
        create_shard_plan([high_risk_workload], sample_verifiers)


def test_independence_constraint_happy_path():
    """Workload requiring independence picks from distinct groups."""
    wl = ProofWorkload(
        proof_id="p-indep",
        risk_score=0.5,
        required_quorum=2,
        independence_constraint=True,
    )
    verifiers = [
        VerifierAttributes("v-a", trust_score=0.6, cost_per_verification=1, independence_group="g1"),
        VerifierAttributes("v-b", trust_score=0.6, cost_per_verification=2, independence_group="g2"),
        VerifierAttributes("v-c", trust_score=0.6, cost_per_verification=3, independence_group="g1"),
    ]
    plan = create_shard_plan([wl], verifiers)
    assert len(plan.assignments) == 2
    # Should pick cheapest distinct groups: v-a (cost 1, group g1) and v-b (cost 2, group g2)
    assigned_ids = {a.verifier_id for a in plan.assignments}
    assert assigned_ids == {"v-a", "v-b"}


def test_independence_constraint_failure():
    """Not enough distinct groups to meet quorum."""
    wl = ProofWorkload(
        proof_id="p-indep-fail",
        risk_score=0.5,
        required_quorum=2,
        independence_constraint=True,
    )
    verifiers = [
        VerifierAttributes("v-a", trust_score=0.6, cost_per_verification=1, independence_group="g1"),
        VerifierAttributes("v-b", trust_score=0.6, cost_per_verification=2, independence_group="g1"),
    ]
    with pytest.raises(IndependenceConstraintError, match="need.*2 distinct groups"):
        create_shard_plan([wl], verifiers)


def test_no_independence_constraint_allows_same_group():
    """Without independence, verifiers from same group are allowed."""
    wl = ProofWorkload(
        proof_id="p-no-indep",
        risk_score=0.5,
        required_quorum=2,
        independence_constraint=False,
    )
    verifiers = [
        VerifierAttributes("v-a", trust_score=0.6, cost_per_verification=1, independence_group="g1"),
        VerifierAttributes("v-b", trust_score=0.6, cost_per_verification=2, independence_group="g1"),
    ]
    plan = create_shard_plan([wl], verifiers)
    assert len(plan.assignments) == 2
    assigned = {a.verifier_id for a in plan.assignments}
    assert assigned == {"v-a", "v-b"}  # cheapest two


def test_data_locality_filter():
    """Workload with data_locality only considers verifiers in that location."""
    wl = ProofWorkload(
        proof_id="p-loc",
        risk_score=0.0,
        required_quorum=1,
        data_locality="eu-west",
    )
    verifiers = [
        VerifierAttributes("v-us", location="us-east", trust_score=0.5, cost_per_verification=1),
        VerifierAttributes("v-eu", location="eu-west", trust_score=0.5, cost_per_verification=5),
    ]
    plan = create_shard_plan([wl], verifiers)
    assert len(plan.assignments) == 1
    assert plan.assignments[0].verifier_id == "v-eu"


def test_fail_fast_off_skips_unsatisfied():
    """When fail_fast=False, workloads that can't be satisfied are skipped."""
    wl_ok = ProofWorkload("p-ok", risk_score=0.0, required_quorum=1)
    wl_bad = ProofWorkload("p-bad", risk_score=1.0, required_quorum=2)  # impossible
    verifiers = [
        VerifierAttributes("v", trust_score=0.5, cost_per_verification=1)
    ]
    plan = create_shard_plan([wl_bad, wl_ok], verifiers, fail_fast=False)
    # Should only have assignment for p-ok
    assert len(plan.assignments) == 1
    assert plan.assignments[0].proof_id == "p-ok"


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------


def test_plan_state_transitions():
    plan = ShardingPlan(plan_id="p1")
    assert plan.state == "planned"
    plan.commit()
    assert plan.state == "committed"
    plan.mark_executed()
    assert plan.state == "executed"
    # Cannot transition further
    with pytest.raises(PlanStateTransitionError):
        plan.mark_executed()
    with pytest.raises(PlanStateTransitionError):
        plan.commit()


def test_plan_can_transition_to_error():
    plan = ShardingPlan(plan_id="p1")
    plan.mark_error()
    assert plan.state == "error"
    # From error can't transition
    with pytest.raises(PlanStateTransitionError):
        plan.commit()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_empty_workloads():
    plan = create_shard_plan([], [VerifierAttributes("v", trust_score=0.5)])
    assert len(plan.assignments) == 0
    assert plan.state == "planned"


def test_no_verifiers_raises():
    wl = ProofWorkload("p1")
    with pytest.raises(InsufficientVerifiersError):
        create_shard_plan([wl], [])


def test_multiple_proofs_with_different_requirements(sample_verifiers):
    wl_easy = ProofWorkload("p-easy", risk_score=0.1, required_quorum=1, independence_constraint=False)
    wl_medium = ProofWorkload("p-medium", risk_score=0.5, required_quorum=2, independence_constraint=True)
    plan = create_shard_plan([wl_easy, wl_medium], sample_verifiers)
    # p-easy gets one verifier (cheapest with trust >= 0.1: v-cheap-low)
    # p-medium gets two verifiers from distinct groups with trust >= 0.5: v-med-trust (group a, cost 2), v-high-trust (group b, cost 5), v-eu (group c, cost 3)
    # Greedy independent selection: sorted by cost: v-med (2, group-a), v-eu (3, group-c), v-high (5, group-b). Pick v-med, then v-eu (group c distinct) -> quorum met.
    assert len(plan.assignments) == 3  # 1 + 2
    # Easiest: verify the sets
    easy_ids = [a.verifier_id for a in plan.assignments if a.proof_id == "p-easy"]
    medium_ids = [a.verifier_id for a in plan.assignments if a.proof_id == "p-medium"]
    assert easy_ids == ["v-cheap-low"]
    # The independent selection order: v-med-trust (group provider-a), v-eu (provider-c). v-high-trust is provider-b but not needed.
    assert set(medium_ids) == {"v-med-trust", "v-eu"}


def test_shard_assignment_reason_included():
    a = ShardAssignment.create("p1", "v1", "because yes")
    assert a.reason == "because yes"
    d = shard_assignment_to_dict(a)
    assert d["reason"] == "because yes"
