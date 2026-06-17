"""
Tests for the mission command API module.
Exercises mission creation, state transitions (success/denial/failure),
serialization, and edge cases.
"""

import json
import pytest

from agent_environment_lab.ai_native.mission_command_api import (
    ApprovalPolicy,
    Constraint,
    Goal,
    InvalidStatusTransitionError,
    Mission,
    MissionCommand,
    MissionNotFoundError,
    MissionStatus,
    ResourceNeeds,
    RiskTolerance,
    StopCondition,
    MissionCommandError,
    ApprovalRequiredError,
)


# -------------------------------------------------------------------
# Fixtures / helpers
# -------------------------------------------------------------------

@pytest.fixture
def command() -> MissionCommand:
    return MissionCommand()


def make_basic_mission() -> Mission:
    return Mission(
        mission_id="mission-001",
        name="Test Mission",
        description="A mission for testing",
        owner="tester",
        goals=[
            Goal(goal_id="g1", description="Goal 1", priority="high"),
            Goal(goal_id="g2", description="Goal 2"),
        ],
        constraints=[
            Constraint(
                constraint_id="c1",
                constraint_type="max_cost",
                config={"max_cost": 10.0},
                description="Cost must not exceed 10",
            ),
        ],
        resources=[
            ResourceNeeds(resource_type="model_calls", amount=100, unit="calls"),
        ],
        risk_tolerance=RiskTolerance(max_overall_score=0.5),
        approval_policy=ApprovalPolicy(require_approval_for_start=True, require_approval_for_cancel=True),
        stop_conditions=[
            StopCondition(stop_id="sc1", stop_type="time_limit", target="elapsed_seconds", threshold=3600.0),
        ],
    )


# -------------------------------------------------------------------
# Test: mission creation
# -------------------------------------------------------------------

def test_create_mission(command: MissionCommand) -> None:
    m = command.define_mission(
        name="My Mission",
        description="Do something great",
        owner="user-01",
    )
    assert m.name == "My Mission"
    assert m.status == MissionStatus.DEFINED.value
    assert len(m.goals) == 0
    assert len(m.constraints) == 0
    assert len(m.resources) == 0
    assert m.risk_tolerance is not None
    assert m.approval_policy is not None


def test_create_mission_with_all_fields(command: MissionCommand) -> None:
    goals = [Goal(goal_id="g1", description="Win")]
    constraints = [Constraint(constraint_id="c1", constraint_type="max_cost", config={"max_cost": 5})]
    resources = [ResourceNeeds(resource_type="cpu_time", amount=300)]
    risk = RiskTolerance(max_overall_score=0.3)
    approval = ApprovalPolicy(require_approval_for_start=False)
    stops = [StopCondition(stop_id="sc1", stop_type="cost_limit", target="cost", threshold=50)]
    m = command.define_mission(
        name="Full",
        description="All fields",
        owner="owner",
        goals=goals,
        constraints=constraints,
        resources=resources,
        risk_tolerance=risk,
        approval_policy=approval,
        stop_conditions=stops,
    )
    assert m.goals == goals
    assert m.constraints == constraints
    assert m.resources == resources
    assert m.risk_tolerance == risk
    assert m.approval_policy == approval
    assert m.stop_conditions == stops


# -------------------------------------------------------------------
# Test: state transitions (success)
# -------------------------------------------------------------------

def test_mission_lifecycle_success(command: MissionCommand) -> None:
    m = command.define_mission(name="Lifecycle", description="Test", owner="user")
    assert m.status == MissionStatus.DEFINED.value

    # Submit for approval
    m = command.submit_for_approval(m.mission_id, "ready for review", grant_id="g1")
    assert m.status == MissionStatus.PENDING_APPROVAL.value

    # Approve
    m = command.approve(m.mission_id, "looks good", grant_id="g1")
    assert m.status == MissionStatus.APPROVED.value

    # Start with approval (require_approval_for_start=True by default)
    m = command.start(m.mission_id, "go", grant_id="g2", approval_signature="sign-001")
    assert m.status == MissionStatus.ACTIVE.value

    # Pause (no approval required by default)
    m = command.pause(m.mission_id, "taking a break", grant_id="g2")
    assert m.status == MissionStatus.PAUSED.value

    # Resume
    m = command.resume(m.mission_id, "back to work", grant_id="g2")
    assert m.status == MissionStatus.ACTIVE.value

    # Complete (no approval required by default)
    m = command.complete(m.mission_id, "all done", grant_id="g2", proof="proof-ok")
    assert m.status == MissionStatus.COMPLETED.value


def test_mission_can_be_cancelled_from_defined(command: MissionCommand) -> None:
    m = command.define_mission(name="Cancel me", description="...", owner="x")
    m = command.cancel(m.mission_id, "no longer needed", grant_id="g1")
    assert m.status == MissionStatus.CANCELLED.value


def test_mission_can_fail_and_be_retried(command: MissionCommand) -> None:
    m = command.define_mission(name="Retry", description="...", owner="x")
    m = command.submit_for_approval(m.mission_id, grant_id="g1")
    m = command.approve(m.mission_id, grant_id="g1")
    m = command.start(m.mission_id, grant_id="g2", approval_signature="a")
    m = command.fail(m.mission_id, "something broke", grant_id="g2")
    assert m.status == MissionStatus.FAILED.value
    # Allow re-defining (FAILED -> DEFINED)
    m = command.define_mission(name="Retry", description="...", owner="x")
    assert m.status == MissionStatus.DEFINED.value


# -------------------------------------------------------------------
# Test: denial / invalid transitions
# -------------------------------------------------------------------

def test_invalid_submit_for_approval_from_approved_raises(command: MissionCommand) -> None:
    m = command.define_mission(name="Bad", description="...", owner="x")
    m = command.submit_for_approval(m.mission_id, grant_id="g1")
    m = command.approve(m.mission_id, grant_id="g1")
    with pytest.raises(InvalidStatusTransitionError):
        m.submit_for_approval(reason="try again", grant_id="g1")


def test_start_without_grant_id_raises(command: MissionCommand) -> None:
    m = command.define_mission(name="No grant", description="...", owner="x")
    m = command.submit_for_approval(m.mission_id, grant_id="g1")
    m = command.approve(m.mission_id, grant_id="g1")
    with pytest.raises(MissionCommandError, match="grant_id is required"):
        m.start(reason="go")


def test_start_without_approval_raises(command: MissionCommand) -> None:
    m = command.define_mission(name="Need approval", description="...", owner="x",
                                approval_policy=ApprovalPolicy(require_approval_for_start=True))
    m = command.submit_for_approval(m.mission_id, grant_id="g1")
    m = command.approve(m.mission_id, grant_id="g1")
    with pytest.raises(ApprovalRequiredError):
        m.start(reason="go", grant_id="g2")  # missing approval_signature


def test_complete_from_defined_raises(command: MissionCommand) -> None:
    m = command.define_mission(name="Cannot complete", description="...", owner="x")
    with pytest.raises(InvalidStatusTransitionError):
        m.complete(reason="done", grant_id="g1")


def test_cancel_completed_raises(command: MissionCommand) -> None:
    m = command.define_mission(name="Done", description="...", owner="x",
                                approval_policy=ApprovalPolicy(require_approval_for_start=False))
    m = command.submit_for_approval(m.mission_id, grant_id="g1")
    m = command.approve(m.mission_id, grant_id="g1")
    m = command.start(m.mission_id, grant_id="g2")
    m = command.complete(m.mission_id, grant_id="g2")
    with pytest.raises(InvalidStatusTransitionError):
        m.cancel(reason="oops", grant_id="g1")


def test_get_mission_not_found(command: MissionCommand) -> None:
    with pytest.raises(MissionNotFoundError):
        command.get_mission("nonexistent")


# -------------------------------------------------------------------
# Test: constraints, resources, risk, stop
# -------------------------------------------------------------------

def test_check_constraints_pass(command: MissionCommand) -> None:
    m = command.define_mission(
        name="Constrained",
        description="...",
        owner="x",
        constraints=[Constraint(constraint_type="max_cost", config={"max_cost": 100})],
    )
    passed, violations = m.check_constraints({"cost": 50})
    assert passed is True
    assert violations == []


def test_check_constraints_fail(command: MissionCommand) -> None:
    m = command.define_mission(
        name="Over budget",
        description="...",
        owner="x",
        constraints=[Constraint(constraint_type="max_cost", config={"max_cost": 10})],
    )
    passed, violations = m.check_constraints({"cost": 15})
    assert passed is False
    assert len(violations) == 1


def test_check_resources_sufficient(command: MissionCommand) -> None:
    m = command.define_mission(
        name="Resourced",
        description="...",
        owner="x",
        resources=[ResourceNeeds(resource_type="model_calls", amount=50, is_hard_limit=True)],
    )
    ok, msgs = m.check_resource_sufficiency({"model_calls": 100})
    assert ok is True
    assert msgs == []


def test_check_resources_insufficient(command: MissionCommand) -> None:
    m = command.define_mission(
        name="Under-resourced",
        description="...",
        owner="x",
        resources=[ResourceNeeds(resource_type="money_credits", amount=500, is_hard_limit=True)],
    )
    ok, msgs = m.check_resource_sufficiency({"money_credits": 200})
    assert ok is False
    assert len(msgs) == 1


def test_risk_tolerance_pass(command: MissionCommand) -> None:
    m = command.define_mission(
        name="Low risk",
        description="...",
        owner="x",
        risk_tolerance=RiskTolerance(max_overall_score=0.6),
    )
    ok, reason = m.check_risk(0.5)
    assert ok is True


def test_risk_tolerance_exceed(command: MissionCommand) -> None:
    m = command.define_mission(
        name="High risk",
        description="...",
        owner="x",
        risk_tolerance=RiskTolerance(max_overall_score=0.4),
    )
    ok, reason = m.check_risk(0.45)
    assert ok is False
    assert "exceeds max" in reason


def test_stop_condition_triggers(command: MissionCommand) -> None:
    m = command.define_mission(
        name="Stopable",
        description="...",
        owner="x",
        stop_conditions=[StopCondition(stop_type="cost_limit", target="total_cost", threshold=1000)],
    )
    any_triggered, triggered = m.check_stop_conditions({"total_cost": 1200})
    assert any_triggered is True
    assert len(triggered) == 1


def test_stop_condition_not_triggered(command: MissionCommand) -> None:
    m = command.define_mission(
        name="Safe",
        description="...",
        owner="x",
        stop_conditions=[StopCondition(stop_type="cost_limit", target="total_cost", threshold=1000)],
    )
    any_triggered, triggered = m.check_stop_conditions({"total_cost": 500})
    assert any_triggered is False


# -------------------------------------------------------------------
# Test: serialization
# -------------------------------------------------------------------

def test_mission_serialization_roundtrip(command: MissionCommand) -> None:
    original = make_basic_mission()
    data = original.to_dict()
    restored = Mission.from_dict(data)
    assert restored.mission_id == original.mission_id
    assert restored.name == original.name
    assert restored.status == original.status
    assert len(restored.goals) == len(original.goals)
    assert restored.goals[0].description == original.goals[0].description
    assert restored.constraints[0].config == original.constraints[0].config
    assert restored.risk_tolerance.max_overall_score == original.risk_tolerance.max_overall_score
    assert restored.approval_policy.require_approval_for_start == original.approval_policy.require_approval_for_start
    assert restored.stop_conditions[0].threshold == original.stop_conditions[0].threshold


# -------------------------------------------------------------------
# Test: edge case – empty mission, no fields
# -------------------------------------------------------------------

def test_empty_mission_passes_all_checks(command: MissionCommand) -> None:
    m = command.define_mission(name="Empty", description="", owner="x")
    assert m.check_constraints({}) == (True, [])
    assert m.check_resource_sufficiency({}) == (True, [])
    assert m.check_risk(0.0) == (True, "Risk within tolerance")
    any_triggered, triggered = m.check_stop_conditions({})
    assert any_triggered is False


# -------------------------------------------------------------------
# Test: events recording
# -------------------------------------------------------------------

def test_events_are_recorded(command: MissionCommand) -> None:
    m = command.define_mission(name="Eventful", description="...", owner="x")
    # Submit -> event recorded
    m = command.submit_for_approval(m.mission_id, grant_id="g1")
    assert len(m.events()) == 1
    m = command.approve(m.mission_id, grant_id="g1")
    assert len(m.events()) == 2
    m = command.start(m.mission_id, grant_id="g2", approval_signature="approve-1")
    assert len(m.events()) == 3
    # Events should be in order
    assert m.events()[0].to_status == "pending_approval"
    assert m.events()[1].to_status == "approved"
    assert m.events()[2].to_status == "active"


# -------------------------------------------------------------------
# Test: list and filter
# -------------------------------------------------------------------

def test_list_missions(command: MissionCommand) -> None:
    m1 = command.define_mission(name="A", description="a", owner="u1")
    m2 = command.define_mission(name="B", description="b", owner="u2")
    m2 = command.submit_for_approval(m2.mission_id, grant_id="g1")
    all_list = command.list_missions()
    assert len(all_list) == 2
    pending = command.list_missions(status="pending_approval")
    assert len(pending) == 1
    assert pending[0].mission_id == m2.mission_id
    by_owner = command.list_missions(owner="u2")
    assert len(by_owner) == 1
