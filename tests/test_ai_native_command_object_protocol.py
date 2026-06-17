"""Tests for the command object protocol."""

import pytest
from agent_environment_lab.ai_native.command_object_protocol import (
    GoalCommand,
    ConstraintCommand,
    ApprovalCommand,
    PolicyCommand,
    BudgetCommand,
    MemoryCommand,
    StopCommand,
    ReviewCommand,
    CommandObject,
    InvalidCommandTransitionError,
    CommandAuthorityDeniedError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _allow_checker(grant_id, action, target) -> bool:
    return True


def _deny_checker(grant_id, action, target) -> bool:
    return False


# ---------------------------------------------------------------------------
# GoalCommand tests
# ---------------------------------------------------------------------------

def test_goal_create_valid():
    g = GoalCommand(description="Increase revenue")
    valid, errors = g.validate()
    assert valid
    assert g.status == "pending"
    assert g.priority == "normal"


def test_goal_missing_description_fails_validation():
    g = GoalCommand()
    valid, errors = g.validate()
    assert not valid
    assert any("description" in e for e in errors)


def test_goal_invalid_priority_fails_validation():
    g = GoalCommand(description="test", priority="urgent")
    valid, errors = g.validate()
    assert not valid
    assert any("priority" in e for e in errors)


def test_goal_transition_approved_with_authority():
    g = GoalCommand(description="test")
    g.transition("approved", authority_checker=_allow_checker)
    assert g.status == "approved"


def test_goal_transition_denied_authority():
    g = GoalCommand(description="test")
    with pytest.raises(CommandAuthorityDeniedError):
        g.transition("approved", authority_checker=_deny_checker)


def test_goal_transition_no_authority_raises():
    g = GoalCommand(description="test")
    with pytest.raises(CommandAuthorityDeniedError):
        g.transition("approved")  # no checker


def test_goal_invalid_transition_raises():
    g = GoalCommand(description="test")
    with pytest.raises(InvalidCommandTransitionError):
        g.transition("completed")  # pending -> completed not allowed


def test_goal_serialization_roundtrip():
    g = GoalCommand(description="sell more", priority="high", success_criteria="meet target")
    d = g.to_dict()
    restored = CommandObject.from_dict(d)
    assert isinstance(restored, GoalCommand)
    assert restored.description == "sell more"
    assert restored.priority == "high"


# ---------------------------------------------------------------------------
# ConstraintCommand tests
# ---------------------------------------------------------------------------

def test_constraint_create():
    c = ConstraintCommand(constraint_type="max_cost", config={"max": 100})
    valid, _ = c.validate()
    assert valid


def test_constraint_activate():
    c = ConstraintCommand(constraint_type="max_cost")
    c.transition("active", authority_checker=_allow_checker)
    assert c.status == "active"


def test_constraint_disable_without_authority():
    c = ConstraintCommand(constraint_type="max_cost", status="active")
    # active -> disabled doesn't require authority per default
    c.transition("disabled")
    assert c.status == "disabled"


def test_constraint_serialization():
    c = ConstraintCommand(constraint_type="require_capability", config={"cap": "x"})
    d = c.to_dict()
    restored = CommandObject.from_dict(d)
    assert isinstance(restored, ConstraintCommand)
    assert restored.constraint_type == "require_capability"


# ---------------------------------------------------------------------------
# ApprovalCommand tests
# ---------------------------------------------------------------------------

def test_approval_create():
    a = ApprovalCommand(target_command_id="goal-123")
    valid, _ = a.validate()
    assert valid


def test_approval_approve_with_authority():
    a = ApprovalCommand(target_command_id="goal-123")
    a.transition("approved", authority_checker=_allow_checker)
    assert a.status == "approved"


def test_approval_denied_with_authority():
    a = ApprovalCommand(target_command_id="goal-123")
    with pytest.raises(CommandAuthorityDeniedError):
        a.transition("approved", authority_checker=_deny_checker)


def test_approval_no_authority_raises():
    a = ApprovalCommand(target_command_id="goal-123")
    with pytest.raises(CommandAuthorityDeniedError):
        a.transition("approved")


def test_approval_serialization():
    a = ApprovalCommand(target_command_id="goal-xyz", decision="pending")
    d = a.to_dict()
    restored = CommandObject.from_dict(d)
    assert isinstance(restored, ApprovalCommand)
    assert restored.target_command_id == "goal-xyz"


# ---------------------------------------------------------------------------
# PolicyCommand tests
# ---------------------------------------------------------------------------

def test_policy_create_valid():
    p = PolicyCommand(policy_name="deny-danger", domain="command")
    valid, _ = p.validate()
    assert valid


def test_policy_activate_with_authority():
    p = PolicyCommand(policy_name="test", domain="market")
    p.transition("active", authority_checker=_allow_checker)
    assert p.status == "active"


def test_policy_invalid_domain_fails_validation():
    p = PolicyCommand(policy_name="test", domain="unknown")
    valid, errors = p.validate()
    assert not valid
    assert any("domain" in e for e in errors)


# ---------------------------------------------------------------------------
# BudgetCommand tests
# ---------------------------------------------------------------------------

def test_budget_create():
    b = BudgetCommand(intent_id="intent-1", amount=500)
    valid, _ = b.validate()
    assert valid


def test_budget_commit_with_authority():
    b = BudgetCommand(intent_id="intent-1", amount=500)
    b.transition("committed", authority_checker=_allow_checker)
    assert b.status == "committed"


def test_budget_negative_amount_validation_fails():
    b = BudgetCommand(intent_id="intent-1", amount=-10)
    valid, errors = b.validate()
    assert not valid
    assert any("amount" in e for e in errors)


# ---------------------------------------------------------------------------
# MemoryCommand tests
# ---------------------------------------------------------------------------

def test_memory_create():
    m = MemoryCommand(label="memory-1")
    valid, _ = m.validate()
    assert valid


def test_memory_activate_with_authority():
    m = MemoryCommand(label="memory-1")
    m.transition("active", authority_checker=_allow_checker)
    assert m.status == "active"


def test_memory_missing_label_fails():
    m = MemoryCommand()
    valid, errors = m.validate()
    assert not valid
    assert any("label" in e for e in errors)


# ---------------------------------------------------------------------------
# StopCommand tests
# ---------------------------------------------------------------------------

def test_stop_create():
    s = StopCommand(stop_type="time_limit", threshold=3600)
    valid, _ = s.validate()
    assert valid


def test_stop_trigger_with_authority():
    s = StopCommand(stop_type="time_limit")
    s.transition("active", authority_checker=_allow_checker)
    s.transition("triggered", authority_checker=_allow_checker)
    assert s.status == "triggered"


def test_stop_cannot_trigger_from_pending():
    s = StopCommand(stop_type="time_limit")
    with pytest.raises(InvalidCommandTransitionError):
        s.transition("triggered", authority_checker=_allow_checker)


# ---------------------------------------------------------------------------
# ReviewCommand tests
# ---------------------------------------------------------------------------

def test_review_create():
    r = ReviewCommand(target_command_id="goal-1", review_type="risk")
    valid, _ = r.validate()
    assert valid


def test_review_approve_with_authority():
    r = ReviewCommand(target_command_id="goal-1", review_type="risk")
    r.transition("approved", authority_checker=_allow_checker)
    assert r.status == "approved"


def test_review_invalid_decision_fails_validation():
    r = ReviewCommand(target_command_id="goal-1", review_type="risk", decision="unknown")
    valid, errors = r.validate()
    assert not valid
    assert any("decision" in e for e in errors)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_from_dict_unknown_kind_raises():
    with pytest.raises(ValueError):
        CommandObject.from_dict({"kind": "nonexistent"})


def test_transition_from_terminal_state_raises():
    g = GoalCommand(description="test")
    g.transition("approved", authority_checker=_allow_checker)
    g.transition("active", authority_checker=_allow_checker)
    g.transition("completed", authority_checker=_allow_checker)
    with pytest.raises(InvalidCommandTransitionError):
        g.transition("active")  # completed is terminal


def test_authority_denied_contains_reason():
    g = GoalCommand(description="test")
    with pytest.raises(CommandAuthorityDeniedError) as exc_info:
        g.transition("approved", authority_checker=_deny_checker)
    assert "denied" in str(exc_info.value).lower()
