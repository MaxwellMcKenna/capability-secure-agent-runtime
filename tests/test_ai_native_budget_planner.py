"""
Tests for the BudgetPlanner module.
"""

import json
import os
import tempfile
import pytest

from agent_environment_lab.ai_native.budget_planner import (
    BudgetPlanner,
    BudgetAllocation,
    BudgetPlan,
    BudgetEvent,
    InsufficientBudgetError,
    AllocationNotFoundError,
    InvalidAllocationTypeError,
    InvalidStatusTransitionError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def planner(db_path: str) -> BudgetPlanner:
    """Create a BudgetPlanner with a temporary database."""
    bp = BudgetPlanner(db_path)
    yield bp
    bp.close()


# ---------------------------------------------------------------------------
# Tests: creation and basic properties
# ---------------------------------------------------------------------------


class TestBudgetPlannerCreation:
    def test_create_planner(self, planner: BudgetPlanner) -> None:
        """Test that a BudgetPlanner can be created."""
        assert planner is not None

    def test_planner_with_memory(self) -> None:
        """Test that a BudgetPlanner can be created with :memory:."""
        bp = BudgetPlanner(":memory:")
        assert bp is not None
        bp.close()


# ---------------------------------------------------------------------------
# Tests: set_budget and get_plan
# ---------------------------------------------------------------------------


class TestSetBudget:
    def test_set_budget(self, planner: BudgetPlanner) -> None:
        """Test setting a budget for an intent."""
        planner.set_budget("intent-1", 100.0)
        plan = planner.get_plan("intent-1")
        assert plan.intent_id == "intent-1"
        assert plan.total_budget == 100.0
        assert plan.allocated == 0.0
        assert plan.remaining == 100.0

    def test_set_budget_negative(self, planner: BudgetPlanner) -> None:
        """Test that setting a negative budget raises ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            planner.set_budget("intent-1", -10.0)

    def test_set_budget_zero(self, planner: BudgetPlanner) -> None:
        """Test setting a zero budget."""
        planner.set_budget("intent-1", 0.0)
        plan = planner.get_plan("intent-1")
        assert plan.total_budget == 0.0

    def test_set_budget_update(self, planner: BudgetPlanner) -> None:
        """Test updating an existing budget."""
        planner.set_budget("intent-1", 100.0)
        planner.set_budget("intent-1", 200.0)
        plan = planner.get_plan("intent-1")
        assert plan.total_budget == 200.0

    def test_get_plan_no_budget(self, planner: BudgetPlanner) -> None:
        """Test get_plan for an intent with no budget set."""
        plan = planner.get_plan("intent-nonexistent")
        assert plan.intent_id == "intent-nonexistent"
        assert plan.total_budget == 0.0
        assert plan.allocated == 0.0
        assert plan.remaining == 0.0
        assert plan.allocations == []


# ---------------------------------------------------------------------------
# Tests: allocate
# ---------------------------------------------------------------------------


class TestAllocate:
    def test_allocate_subcontract(self, planner: BudgetPlanner) -> None:
        """Test allocating budget for a subcontract."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        assert allocation.intent_id == "intent-1"
        assert allocation.allocation_type == "subcontract"
        assert allocation.target_ref == "contract-1"
        assert allocation.amount == 50.0
        assert allocation.status == "pending"

    def test_allocate_route(self, planner: BudgetPlanner) -> None:
        """Test allocating budget for a route."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "route", "route-1", 30.0)
        assert allocation.allocation_type == "route"
        assert allocation.target_ref == "route-1"
        assert allocation.amount == 30.0

    def test_allocate_exceeds_budget(self, planner: BudgetPlanner) -> None:
        """Test that allocating more than the budget raises InsufficientBudgetError."""
        planner.set_budget("intent-1", 50.0)
        with pytest.raises(InsufficientBudgetError):
            planner.allocate("intent-1", "subcontract", "contract-1", 100.0)

    def test_allocate_exact_budget(self, planner: BudgetPlanner) -> None:
        """Test allocating exactly the budget amount."""
        planner.set_budget("intent-1", 50.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        assert allocation.amount == 50.0
        plan = planner.get_plan("intent-1")
        assert plan.allocated == 50.0
        assert plan.remaining == 0.0

    def test_allocate_multiple(self, planner: BudgetPlanner) -> None:
        """Test multiple allocations within budget."""
        planner.set_budget("intent-1", 100.0)
        a1 = planner.allocate("intent-1", "subcontract", "contract-1", 40.0)
        a2 = planner.allocate("intent-1", "route", "route-1", 30.0)
        assert a1.status == "pending"
        assert a2.status == "pending"
        plan = planner.get_plan("intent-1")
        assert plan.allocated == 70.0
        assert plan.remaining == 30.0

    def test_allocate_negative_amount(self, planner: BudgetPlanner) -> None:
        """Test that allocating a negative amount raises ValueError."""
        planner.set_budget("intent-1", 100.0)
        with pytest.raises(ValueError, match="non-negative"):
            planner.allocate("intent-1", "subcontract", "contract-1", -10.0)

    def test_allocate_invalid_type(self, planner: BudgetPlanner) -> None:
        """Test that an invalid allocation type raises InvalidAllocationTypeError."""
        planner.set_budget("intent-1", 100.0)
        with pytest.raises(InvalidAllocationTypeError):
            planner.allocate("intent-1", "invalid_type", "ref-1", 10.0)

    def test_allocate_no_budget_set(self, planner: BudgetPlanner) -> None:
        """Test allocating when no budget is set (should succeed with no limit)."""
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        assert allocation.amount == 50.0
        plan = planner.get_plan("intent-1")
        # No budget set, so total_budget is 0, but allocated is tracked
        assert plan.allocated == 50.0


# ---------------------------------------------------------------------------
# Tests: status transitions
# ---------------------------------------------------------------------------


class TestStatusTransitions:
    def test_commit_allocation(self, planner: BudgetPlanner) -> None:
        """Test committing a pending allocation."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        committed = planner.commit_allocation(allocation.allocation_id)
        assert committed.status == "committed"

    def test_release_allocation(self, planner: BudgetPlanner) -> None:
        """Test releasing a committed allocation."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.commit_allocation(allocation.allocation_id)
        released = planner.release_allocation(allocation.allocation_id)
        assert released.status == "released"

    def test_revoke_pending_allocation(self, planner: BudgetPlanner) -> None:
        """Test revoking a pending allocation."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        revoked = planner.revoke_allocation(allocation.allocation_id)
        assert revoked.status == "revoked"

    def test_revoke_committed_allocation(self, planner: BudgetPlanner) -> None:
        """Test revoking a committed allocation."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.commit_allocation(allocation.allocation_id)
        revoked = planner.revoke_allocation(allocation.allocation_id)
        assert revoked.status == "revoked"

    def test_invalid_transition_from_released(self, planner: BudgetPlanner) -> None:
        """Test that releasing an already released allocation raises error."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.commit_allocation(allocation.allocation_id)
        planner.release_allocation(allocation.allocation_id)
        with pytest.raises(InvalidStatusTransitionError):
            planner.release_allocation(allocation.allocation_id)

    def test_invalid_transition_from_revoked(self, planner: BudgetPlanner) -> None:
        """Test that committing a revoked allocation raises error."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.revoke_allocation(allocation.allocation_id)
        with pytest.raises(InvalidStatusTransitionError):
            planner.commit_allocation(allocation.allocation_id)

    def test_invalid_transition_pending_to_released(self, planner: BudgetPlanner) -> None:
        """Test that releasing a pending allocation raises error."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        with pytest.raises(InvalidStatusTransitionError):
            planner.release_allocation(allocation.allocation_id)


# ---------------------------------------------------------------------------
# Tests: get_allocation and require_allocation
# ---------------------------------------------------------------------------


class TestGetAllocation:
    def test_get_allocation_found(self, planner: BudgetPlanner) -> None:
        """Test getting an existing allocation."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        fetched = planner.get_allocation(allocation.allocation_id)
        assert fetched is not None
        assert fetched.allocation_id == allocation.allocation_id
        assert fetched.amount == 50.0

    def test_get_allocation_not_found(self, planner: BudgetPlanner) -> None:
        """Test getting a non-existent allocation."""
        fetched = planner.get_allocation("nonexistent")
        assert fetched is None

    def test_require_allocation_found(self, planner: BudgetPlanner) -> None:
        """Test require_allocation with an existing allocation."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        fetched = planner.require_allocation(allocation.allocation_id)
        assert fetched.allocation_id == allocation.allocation_id

    def test_require_allocation_not_found(self, planner: BudgetPlanner) -> None:
        """Test require_allocation with a non-existent allocation."""
        with pytest.raises(AllocationNotFoundError):
            planner.require_allocation("nonexistent")


# ---------------------------------------------------------------------------
# Tests: list_allocations
# ---------------------------------------------------------------------------


class TestListAllocations:
    def test_list_all_allocations(self, planner: BudgetPlanner) -> None:
        """Test listing all allocations."""
        planner.set_budget("intent-1", 100.0)
        planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.allocate("intent-1", "route", "route-1", 30.0)
        allocations = planner.list_allocations()
        assert len(allocations) == 3  # includes budget marker

    def test_list_by_intent(self, planner: BudgetPlanner) -> None:
        """Test listing allocations filtered by intent."""
        planner.set_budget("intent-1", 100.0)
        planner.set_budget("intent-2", 200.0)
        planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.allocate("intent-2", "subcontract", "contract-2", 75.0)
        allocations = planner.list_allocations(intent_id="intent-1")
        # intent-1 has budget marker + 1 allocation = 2
        assert len(allocations) == 2

    def test_list_by_type(self, planner: BudgetPlanner) -> None:
        """Test listing allocations filtered by type."""
        planner.set_budget("intent-1", 100.0)
        planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.allocate("intent-1", "route", "route-1", 30.0)
        subcontracts = planner.list_allocations(allocation_type="subcontract")
        assert len(subcontracts) == 1
        assert subcontracts[0].allocation_type == "subcontract"

    def test_list_by_status(self, planner: BudgetPlanner) -> None:
        """Test listing allocations filtered by status."""
        planner.set_budget("intent-1", 100.0)
        a1 = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        a2 = planner.allocate("intent-1", "route", "route-1", 30.0)
        planner.commit_allocation(a1.allocation_id)
        pending = planner.list_allocations(status="pending")
        committed = planner.list_allocations(status="committed")
        assert len(pending) == 1  # a2 is pending
        assert len(committed) >= 1  # a1 + budget marker


# ---------------------------------------------------------------------------
# Tests: events
# ---------------------------------------------------------------------------


class TestEvents:
    def test_allocation_events(self, planner: BudgetPlanner) -> None:
        """Test that allocation events are recorded."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.commit_allocation(allocation.allocation_id)
        events = planner.allocation_events(allocation_id=allocation.allocation_id)
        assert len(events) == 2  # created + committed
        assert events[0].to_status == "pending"
        assert events[1].to_status == "committed"

    def test_allocation_events_by_intent(self, planner: BudgetPlanner) -> None:
        """Test filtering events by intent."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.commit_allocation(allocation.allocation_id)
        events = planner.allocation_events(intent_id="intent-1")
        assert len(events) >= 2

    def test_all_events(self, planner: BudgetPlanner) -> None:
        """Test retrieving all events."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.commit_allocation(allocation.allocation_id)
        all_events = planner.all_events()
        assert len(all_events) >= 2


# ---------------------------------------------------------------------------
# Tests: serialization / metadata
# ---------------------------------------------------------------------------


class TestMetadata:
    def test_allocation_with_metadata(self, planner: BudgetPlanner) -> None:
        """Test that allocation metadata is preserved."""
        planner.set_budget("intent-1", 100.0)
        meta = {"reason": "test", "priority": "high"}
        allocation = planner.allocate(
            "intent-1", "subcontract", "contract-1", 50.0, metadata=meta
        )
        assert allocation.metadata == meta

    def test_event_with_metadata(self, planner: BudgetPlanner) -> None:
        """Test that event metadata is preserved."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        meta = {"reason": "commit test"}
        planner.commit_allocation(allocation.allocation_id, metadata=meta)
        events = planner.allocation_events(allocation_id=allocation.allocation_id)
        commit_event = [e for e in events if e.to_status == "committed"][0]
        assert commit_event.metadata.get("reason") == "commit test"


# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_allocate_zero_amount(self, planner: BudgetPlanner) -> None:
        """Test allocating zero amount."""
        planner.set_budget("intent-1", 100.0)
        allocation = planner.allocate("intent-1", "subcontract", "contract-1", 0.0)
        assert allocation.amount == 0.0
        assert allocation.status == "pending"

    def test_revoked_allocation_not_counted_in_allocated(self, planner: BudgetPlanner) -> None:
        """Test that revoked allocations are not counted in allocated sum."""
        planner.set_budget("intent-1", 100.0)
        a1 = planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        a2 = planner.allocate("intent-1", "subcontract", "contract-2", 30.0)
        planner.revoke_allocation(a1.allocation_id)
        plan = planner.get_plan("intent-1")
        # Only a2 (30) should be counted; a1 is revoked
        assert plan.allocated == 30.0

    def test_multiple_intents_independent(self, planner: BudgetPlanner) -> None:
        """Test that budgets for different intents are independent."""
        planner.set_budget("intent-1", 100.0)
        planner.set_budget("intent-2", 200.0)
        planner.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner.allocate("intent-2", "subcontract", "contract-2", 150.0)
        plan1 = planner.get_plan("intent-1")
        plan2 = planner.get_plan("intent-2")
        assert plan1.allocated == 50.0
        assert plan1.remaining == 50.0
        assert plan2.allocated == 150.0
        assert plan2.remaining == 50.0

    def test_close_and_reopen(self, db_path: str) -> None:
        """Test that data persists after close and reopen."""
        planner1 = BudgetPlanner(db_path)
        planner1.set_budget("intent-1", 100.0)
        planner1.allocate("intent-1", "subcontract", "contract-1", 50.0)
        planner1.close()

        planner2 = BudgetPlanner(db_path)
        plan = planner2.get_plan("intent-1")
        assert plan.total_budget == 100.0
        assert plan.allocated == 50.0
        planner2.close()
