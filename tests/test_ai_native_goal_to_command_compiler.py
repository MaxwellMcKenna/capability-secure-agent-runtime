"""Tests for the goal-to-command compiler."""

import pytest
from agent_environment_lab.ai_native.goal_to_command_compiler import (
    GoalInput,
    GoalToCommandCompiler,
    CompilationResult,
    ProofRequirement,
    AuthorityDeniedError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.command_object_protocol import (
    GoalCommand,
    ConstraintCommand,
    BudgetCommand,
    ApprovalCommand,
    StopCommand,
)


@pytest.fixture
def wallet():
    """In-memory wallet for authority tests."""
    return CapabilityWallet(":memory:")


@pytest.fixture
def full_goal_input():
    """A complete, valid GoalInput."""
    return GoalInput(
        description="Increase revenue by 20%",
        owner="alice",
        priority="high",
        required_capabilities=["sales_data", "marketing"],
        budget_limit=1000.0,
        risk_tolerance=0.7,
        constraints=[
            {
                "type": "max_cost",
                "config": {"max_cost": 500},
                "description": "Keep cost low",
            }
        ],
        success_criteria="Revenue increased by 20%",
        approval_policy={"require_approval_for_start": True},
    )


# ---------------------------------------------------------------------------
# Success path
# ---------------------------------------------------------------------------

def test_compile_success(full_goal_input):
    compiler = GoalToCommandCompiler()
    result = compiler.compile(full_goal_input)

    assert result.state == "compiled"
    assert isinstance(result.goal_command, GoalCommand)
    assert result.goal_command.description == "Increase revenue by 20%"
    assert result.goal_command.priority == "high"
    assert result.goal_command.metadata["owner"] == "alice"
    assert len(result.constraints) == 1
    assert result.constraints[0].constraint_type == "max_cost"
    assert result.budget_command is not None
    assert result.budget_command.amount == 1000.0
    assert result.approval_command is not None
    assert result.stop_condition is not None
    assert result.stop_condition.stop_type == "risk_threshold"
    assert result.risk_estimate is not None
    assert result.risk_estimate.overall_risk in ("low", "medium", "high")
    assert result.cost_estimate is not None
    assert result.prompts == []


def test_compile_minimal_input():
    compiler = GoalToCommandCompiler()
    goal = GoalInput(description="Simple goal", owner="bob")
    result = compiler.compile(goal)

    assert result.state == "compiled"
    assert result.goal_command.description == "Simple goal"
    assert result.constraints == []
    assert result.budget_command is None
    assert result.approval_command is None
    assert result.stop_condition is None
    assert result.risk_estimate is not None  # always computed
    assert result.cost_estimate is not None


def test_compile_generates_proof_requirements(full_goal_input):
    compiler = GoalToCommandCompiler()
    result = compiler.compile(full_goal_input)

    # Because budget and risk tolerance are set, proof requirements are generated
    assert len(result.proof_requirements) == 2
    claims = [p.claim for p in result.proof_requirements]
    assert "Budget capacity confirmed" in claims
    assert "Risk assessment completed and within tolerance" in claims


# ---------------------------------------------------------------------------
# Missing / invalid info
# ---------------------------------------------------------------------------

def test_compile_missing_description():
    compiler = GoalToCommandCompiler()
    result = compiler.compile(GoalInput(description="", owner="alice"))
    assert result.state == "awaiting_info"
    assert "description is required" in result.prompts


def test_compile_missing_owner():
    compiler = GoalToCommandCompiler()
    result = compiler.compile(GoalInput(description="Goal", owner="   "))
    assert result.state == "awaiting_info"
    assert any("owner" in p for p in result.prompts)


def test_compile_invalid_priority():
    compiler = GoalToCommandCompiler()
    result = compiler.compile(
        GoalInput(description="Goal", owner="alice", priority="urgent")
    )
    assert result.state == "awaiting_info"
    assert any("priority" in p.lower() for p in result.prompts)


def test_compile_negative_budget():
    compiler = GoalToCommandCompiler()
    result = compiler.compile(
        GoalInput(description="Goal", owner="alice", budget_limit=-10)
    )
    assert result.state == "awaiting_info"
    assert any("budget_limit" in p for p in result.prompts)


def test_compile_risk_out_of_range():
    compiler = GoalToCommandCompiler()
    result = compiler.compile(
        GoalInput(description="Goal", owner="alice", risk_tolerance=2.0)
    )
    assert result.state == "awaiting_info"
    assert any("risk_tolerance" in p for p in result.prompts)


# ---------------------------------------------------------------------------
# Authority enforcement
# ---------------------------------------------------------------------------

def test_authority_check_denied_no_grant(wallet):
    compiler = GoalToCommandCompiler(wallet=wallet)
    goal = GoalInput(description="Goal", owner="alice")
    with pytest.raises(AuthorityDeniedError, match="grant_id is required"):
        compiler.compile(goal, authority_check=True)


def test_authority_check_denied_invalid_grant(wallet):
    compiler = GoalToCommandCompiler(wallet=wallet)
    goal = GoalInput(description="Goal", owner="alice")
    # non-existent grant
    with pytest.raises(AuthorityDeniedError, match="Authority check failed"):
        compiler.compile(goal, authority_check=True, grant_id="no-such-grant")


def test_authority_check_success(wallet):
    grant = wallet.issue_for_intent(
        intent_id="intent-1",
        subject="compiler",
        allowed_actions=["compile", "*"],
        ttl_seconds=60,
    )
    compiler = GoalToCommandCompiler(wallet=wallet)
    goal = GoalInput(description="Goal", owner="alice")
    result = compiler.compile(goal, authority_check=True, grant_id=grant.grant_id)
    assert result.state == "compiled"


def test_authority_check_no_wallet_raises():
    compiler = GoalToCommandCompiler()
    goal = GoalInput(description="Goal", owner="alice")
    with pytest.raises(AuthorityDeniedError, match="No wallet"):
        compiler.compile(goal, authority_check=True, grant_id="some-grant")


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

def test_state_transitions(full_goal_input):
    compiler = GoalToCommandCompiler()
    assert compiler.state == "idle"
    result = compiler.compile(full_goal_input)
    assert compiler.state == "compiled"
    events = compiler.events
    # idle -> idle (init), idle -> analyzing, analyzing -> compiled
    assert len(events) == 3
    assert events[0].to_state == "idle"  # initial record
    assert events[1].to_state == "analyzing"
    assert events[2].to_state == "compiled"


def test_state_awaiting_info_on_invalid():
    compiler = GoalToCommandCompiler()
    result = compiler.compile(GoalInput(description="", owner="alice"))
    assert result.state == "awaiting_info"
    assert compiler.state == "awaiting_info"


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def test_compilation_result_serialization_roundtrip(full_goal_input):
    compiler = GoalToCommandCompiler()
    original = compiler.compile(full_goal_input)
    data = original.to_dict()

    restored = CompilationResult.from_dict(data)
    assert restored.goal_command.description == original.goal_command.description
    assert restored.state == original.state
    assert len(restored.constraints) == len(original.constraints)
    assert restored.constraints[0].constraint_type == original.constraints[0].constraint_type
    assert restored.risk_estimate.overall_risk == original.risk_estimate.overall_risk
    # Proof requirements should also roundtrip
    assert len(restored.proof_requirements) == len(original.proof_requirements)
    for r, o in zip(restored.proof_requirements, original.proof_requirements):
        assert r.claim == o.claim
        assert r.verifier == o.verifier
        assert r.required_evidence == o.required_evidence


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_compile_zero_budget():
    compiler = GoalToCommandCompiler()
    goal = GoalInput(description="Goal", owner="alice", budget_limit=0.0)
    result = compiler.compile(goal)
    assert result.budget_command is not None
    assert result.budget_command.amount == 0.0


def test_compile_explicit_risk_tolerance_zero():
    compiler = GoalToCommandCompiler()
    goal = GoalInput(description="Goal", owner="alice", risk_tolerance=0.0)
    result = compiler.compile(goal)
    assert result.stop_condition is not None
    assert result.stop_condition.threshold == 0.0


def test_no_proof_requirements_when_no_budget_or_risk():
    compiler = GoalToCommandCompiler()
    goal = GoalInput(description="Goal", owner="alice")
    result = compiler.compile(goal)
    assert result.proof_requirements == []


def test_partial_proof_requirements_only_budget():
    compiler = GoalToCommandCompiler()
    goal = GoalInput(description="Goal", owner="bob", budget_limit=500.0)
    result = compiler.compile(goal)
    assert len(result.proof_requirements) == 1
    assert result.proof_requirements[0].claim == "Budget capacity confirmed"


def test_partial_proof_requirements_only_risk():
    compiler = GoalToCommandCompiler()
    goal = GoalInput(description="Goal", owner="bob", risk_tolerance=0.5)
    result = compiler.compile(goal)
    assert len(result.proof_requirements) == 1
    assert result.proof_requirements[0].claim == "Risk assessment completed and within tolerance"
