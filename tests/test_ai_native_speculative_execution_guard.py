"""Tests for speculative_execution_guard module.

Covers:
  - Successful branch creation
  - Rejection due to invalid authority, negative budget
  - Running a branch and budget tracking
  - Budget exceeded prevention
  - Commit with proof required and missing proof
  - Commit with correct proof
  - Explicit discard
  - Operations on non-active branches
  - Serialization roundtrip (state dict)
"""

import pytest
from unittest.mock import MagicMock, PropertyMock

from agent_environment_lab.ai_native.speculative_execution_guard import (
    SpeculativeExecutionGuard,
    SpeculativeBranchRequest,
    GuardDecision,
    SpeculativeBranchState,
    InvalidRequestError,
    BudgetExceededError,
    BranchNotActiveError,
    ProofRequiredError,
    AuthorityDeniedError,
    VALID_GUARD_STATUSES,
)
from agent_environment_lab.ai_native.shadow_world import ShadowBranch, ShadowRunResult

# A valid authority reference for tests
VALID_AUTH_REF = "ai://intent/test-intent"


class MockShadowWorld:
    """Minimal mock of ShadowWorld for testing."""

    def __init__(self):
        self.branches = {}
        self._next_id = 1

    def create_branch(self, intent_id, **kwargs) -> ShadowBranch:
        branch_id = f"branch-{self._next_id}"
        self._next_id += 1
        branch = ShadowBranch(branch_id=branch_id, intent_id=intent_id, status="active")
        self.branches[branch_id] = branch
        return branch

    def run(self, branch_id, *args, **kwargs) -> ShadowRunResult:
        if branch_id not in self.branches:
            raise ValueError("branch not found")
        # Default result with cost 1.0
        return ShadowRunResult(
            run_id="run-1",
            branch_id=branch_id,
            success=True,
            output={"result": "ok"},
            cost=kwargs.get("cost", 1.0),
        )

    def commit(self, branch_id, destination) -> None:
        if branch_id not in self.branches:
            raise ValueError("branch not found")
        branch = self.branches[branch_id]
        branch.status = "committed"

    def discard(self, branch_id) -> None:
        if branch_id in self.branches:
            del self.branches[branch_id]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sw():
    return MockShadowWorld()


@pytest.fixture
def guard(sw):
    return SpeculativeExecutionGuard(shadow_world=sw)


# ---------------------------------------------------------------------------
# Tests: branch creation
# ---------------------------------------------------------------------------


class TestBranchCreation:
    def test_valid_request_creates_branch(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-1",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
        )
        decision = guard.request_branch(req)
        assert decision.allowed is True
        assert decision.branch_id.startswith("branch-")
        state = guard.get_state(decision.branch_id)
        assert state is not None
        assert state.status == "active"
        assert state.authority_ref == req.authority_ref
        assert state.budget_cap == req.budget_cap
        assert state.proof_required is True
        assert state.budget_used == 0.0

    def test_negative_budget_raises(self, guard):
        with pytest.raises(InvalidRequestError, match="budget_cap"):
            SpeculativeBranchRequest(
                intent_id="intent-2",
                authority_ref=VALID_AUTH_REF,
                budget_cap=-1,
            )

    def test_invalid_authority_ref_raises(self, guard):
        with pytest.raises(InvalidRequestError, match="authority_ref"):
            SpeculativeBranchRequest(
                intent_id="intent-3",
                authority_ref="not-a-ref",
                budget_cap=10.0,
            )

    def test_missing_intent_id_raises(self, guard):
        with pytest.raises(InvalidRequestError, match="intent_id"):
            SpeculativeBranchRequest(
                intent_id="",
                authority_ref=VALID_AUTH_REF,
                budget_cap=10.0,
            )


# ---------------------------------------------------------------------------
# Tests: running and budget tracking
# ---------------------------------------------------------------------------


class TestRunning:
    def test_run_updates_budget_used(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-4",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
        )
        dec = guard.request_branch(req)
        result = guard.run_branch(dec.branch_id, cost=5.0)
        state = guard.get_state(dec.branch_id)
        assert state.budget_used == 5.0

    def test_budget_exceeded_raises(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-5",
            authority_ref=VALID_AUTH_REF,
            budget_cap=10.0,
        )
        dec = guard.request_branch(req)
        # First run with 6, second with 5 -> total 11 > 10
        guard.run_branch(dec.branch_id, cost=6.0)
        with pytest.raises(BudgetExceededError):
            guard.run_branch(dec.branch_id, cost=5.0)

    def test_run_on_nonexistent_branch_raises(self, guard):
        with pytest.raises(BranchNotActiveError):
            guard.run_branch("nonexistent")

    def test_run_on_discarded_branch_raises(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-6",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
        )
        dec = guard.request_branch(req)
        guard.discard_branch(dec.branch_id)
        with pytest.raises(BranchNotActiveError):
            guard.run_branch(dec.branch_id)


# ---------------------------------------------------------------------------
# Tests: commit
# ---------------------------------------------------------------------------


class TestCommit:
    def test_commit_with_proof_succeeds(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-7",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
            proof_required=True,
        )
        dec = guard.request_branch(req)
        state = guard.commit_branch(
            dec.branch_id,
            proof_ref="ai://proof/proof1",
            authority_ref=VALID_AUTH_REF,
        )
        assert state.status == "committed"
        assert state.proof_received is True

    def test_commit_missing_proof_raises(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-8",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
            proof_required=True,
        )
        dec = guard.request_branch(req)
        with pytest.raises(ProofRequiredError):
            guard.commit_branch(
                dec.branch_id,
                proof_ref="",
                authority_ref=VALID_AUTH_REF,
            )

    def test_commit_without_proof_when_not_required(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-9",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
            proof_required=False,
        )
        dec = guard.request_branch(req)
        state = guard.commit_branch(
            dec.branch_id,
            authority_ref=VALID_AUTH_REF,
        )
        assert state.status == "committed"
        assert state.proof_received is False

    def test_commit_with_invalid_authority_raises(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-10",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
        )
        dec = guard.request_branch(req)
        with pytest.raises(AuthorityDeniedError):
            guard.commit_branch(
                dec.branch_id,
                proof_ref="ai://proof/proof1",
                authority_ref="",
            )

    def test_commit_on_non_active_branch_raises(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-11",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
        )
        dec = guard.request_branch(req)
        guard.discard_branch(dec.branch_id)
        with pytest.raises(BranchNotActiveError):
            guard.commit_branch(dec.branch_id, proof_ref="p", authority_ref=VALID_AUTH_REF)


# ---------------------------------------------------------------------------
# Tests: discard
# ---------------------------------------------------------------------------


class TestDiscard:
    def test_discard_active_branch(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-12",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
        )
        dec = guard.request_branch(req)
        state = guard.discard_branch(dec.branch_id)
        assert state.status == "discarded"

    def test_discard_already_discarded_raises(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-13",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
        )
        dec = guard.request_branch(req)
        guard.discard_branch(dec.branch_id)
        with pytest.raises(BranchNotActiveError):
            guard.discard_branch(dec.branch_id)


# ---------------------------------------------------------------------------
# Tests: serialization of state
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_state_is_dataclass_as_dict(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-14",
            authority_ref=VALID_AUTH_REF,
            budget_cap=100.0,
        )
        dec = guard.request_branch(req)
        state = guard.get_state(dec.branch_id)
        d = {
            "branch_id": state.branch_id,
            "intent_id": state.intent_id,
            "status": state.status,
            "authority_ref": state.authority_ref,
            "budget_cap": state.budget_cap,
            "budget_used": state.budget_used,
            "proof_required": state.proof_required,
            "proof_received": state.proof_received,
            "created_at": state.created_at,
            "updated_at": state.updated_at,
            "metadata": state.metadata,
        }
        assert d["status"] == "active"
        assert d["budget_cap"] == 100.0


# ---------------------------------------------------------------------------
# Edge case: double create of same branch_id shouldn't happen but guard doesn't
# assign id; it's from SW. We just test that request rejects invalid.
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_request_with_empty_metadata_ok(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-15",
            authority_ref=VALID_AUTH_REF,
            budget_cap=5.0,
            metadata={},
        )
        dec = guard.request_branch(req)
        assert dec.allowed

    def test_get_unknown_branch_returns_none(self, guard):
        assert guard.get_state("unknown") is None

    def test_budget_exactly_at_cap_passes(self, guard):
        req = SpeculativeBranchRequest(
            intent_id="intent-16",
            authority_ref=VALID_AUTH_REF,
            budget_cap=10.0,
        )
        dec = guard.request_branch(req)
        # Use up exact budget
        guard.run_branch(dec.branch_id, cost=10.0)
        state = guard.get_state(dec.branch_id)
        assert state.budget_used == 10.0
