"""
Tests for the ResourceAllocator module.

Covers:
- Budget management (set, get, list, remove)
- Allocation (success, budget exhaustion, invalid types)
- Status transitions (exhaust, revoke, expire)
- Usage tracking
- Edge cases (negative amounts, unknown types, missing allocations)
"""

import json
import os
import tempfile
import time
import uuid
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.resource_allocator import (
    AllocationNotFoundError,
    BudgetExhaustedError,
    InvalidStatusTransitionError,
    ResourceAllocator,
    ResourceAllocation,
    ResourceBudget,
    ResourceUsage,
    UnknownResourceTypeError,
    VALID_RESOURCE_TYPES,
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
def allocator(db_path: str) -> ResourceAllocator:
    """Create a ResourceAllocator with a temporary database."""
    ra = ResourceAllocator(db_path)
    yield ra
    ra.close()


@pytest.fixture
def sample_intent_id() -> str:
    return f"test-intent-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Budget tests
# ---------------------------------------------------------------------------


class TestBudgetManagement:
    def test_set_and_get_budget(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        budget = allocator.set_budget(
            intent_id=sample_intent_id,
            resource_type="model_calls",
            limit=100,
            unit="calls",
            description="Model call budget",
        )
        assert budget.resource_type == "model_calls"
        assert budget.limit == 100
        assert budget.unit == "calls"
        assert budget.description == "Model call budget"

        retrieved = allocator.get_budget(sample_intent_id, "model_calls")
        assert retrieved is not None
        assert retrieved.limit == 100
        assert retrieved.unit == "calls"

    def test_get_budget_nonexistent(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        budget = allocator.get_budget(sample_intent_id, "cpu_time")
        assert budget is None

    def test_set_budget_update(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "storage", 1024, unit="bytes")
        allocator.set_budget(sample_intent_id, "storage", 2048, unit="bytes")
        budget = allocator.get_budget(sample_intent_id, "storage")
        assert budget is not None
        assert budget.limit == 2048

    def test_list_budgets(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", 100)
        allocator.set_budget(sample_intent_id, "cpu_time", 60)
        budgets = allocator.list_budgets(sample_intent_id)
        assert len(budgets) == 2
        types = {b.resource_type for b in budgets}
        assert types == {"model_calls", "cpu_time"}

    def test_list_budgets_all(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", 100)
        other_id = f"other-{uuid.uuid4().hex[:8]}"
        allocator.set_budget(other_id, "cpu_time", 60)
        budgets = allocator.list_budgets()
        assert len(budgets) == 2

    def test_remove_budget(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", 100)
        assert allocator.remove_budget(sample_intent_id, "model_calls") is True
        assert allocator.get_budget(sample_intent_id, "model_calls") is None

    def test_remove_budget_nonexistent(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        assert allocator.remove_budget(sample_intent_id, "model_calls") is False

    def test_set_budget_negative_limit(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            allocator.set_budget(sample_intent_id, "model_calls", -1)

    def test_set_budget_unknown_type(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        with pytest.raises(UnknownResourceTypeError):
            allocator.set_budget(sample_intent_id, "unknown_type", 100)


# ---------------------------------------------------------------------------
# Allocation tests
# ---------------------------------------------------------------------------


class TestAllocation:
    def test_allocate_success(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", 100, unit="calls")
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10, unit="calls")
        assert allocation.intent_id == sample_intent_id
        assert allocation.resource_type == "model_calls"
        assert allocation.amount == 10
        assert allocation.unit == "calls"
        assert allocation.status == "active"
        assert allocation.budget_limit == 100
        assert allocation.budget_used_before == 0
        assert allocation.budget_used_after == 10

    def test_allocate_without_budget(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        # No budget set: allocation should succeed (no limit)
        allocation = allocator.allocate(sample_intent_id, "cpu_time", 30, unit="seconds")
        assert allocation.status == "active"
        assert allocation.budget_limit == 0

    def test_allocate_budget_exhausted(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", 50, unit="calls")
        allocator.allocate(sample_intent_id, "model_calls", 30, unit="calls")
        with pytest.raises(BudgetExhaustedError) as excinfo:
            allocator.allocate(sample_intent_id, "model_calls", 30, unit="calls")
        assert excinfo.value.intent_id == sample_intent_id
        assert excinfo.value.resource_type == "model_calls"
        assert excinfo.value.used == 60
        assert excinfo.value.limit == 50

    def test_allocate_exact_budget(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "storage", 100, unit="MB")
        allocation = allocator.allocate(sample_intent_id, "storage", 100, unit="MB")
        assert allocation.status == "active"
        assert allocation.budget_used_after == 100

    def test_allocate_unknown_type(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        with pytest.raises(UnknownResourceTypeError):
            allocator.allocate(sample_intent_id, "unknown_type", 10)

    def test_allocate_negative_amount(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            allocator.allocate(sample_intent_id, "model_calls", -5)

    def test_get_allocation(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        created = allocator.allocate(sample_intent_id, "model_calls", 10)
        retrieved = allocator.get_allocation(created.allocation_id)
        assert retrieved is not None
        assert retrieved.allocation_id == created.allocation_id
        assert retrieved.amount == 10

    def test_get_allocation_nonexistent(self, allocator: ResourceAllocator) -> None:
        assert allocator.get_allocation("nonexistent-id") is None

    def test_require_allocation(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        created = allocator.allocate(sample_intent_id, "model_calls", 10)
        retrieved = allocator.require_allocation(created.allocation_id)
        assert retrieved.allocation_id == created.allocation_id

    def test_require_allocation_not_found(self, allocator: ResourceAllocator) -> None:
        with pytest.raises(AllocationNotFoundError):
            allocator.require_allocation("nonexistent-id")

    def test_list_allocations(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.allocate(sample_intent_id, "model_calls", 10)
        allocator.allocate(sample_intent_id, "cpu_time", 30)
        allocations = allocator.list_allocations(intent_id=sample_intent_id)
        assert len(allocations) == 2

    def test_list_allocations_filtered(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.allocate(sample_intent_id, "model_calls", 10)
        allocator.allocate(sample_intent_id, "cpu_time", 30)
        allocations = allocator.list_allocations(
            intent_id=sample_intent_id, resource_type="model_calls"
        )
        assert len(allocations) == 1
        assert allocations[0].resource_type == "model_calls"


# ---------------------------------------------------------------------------
# Status transition tests
# ---------------------------------------------------------------------------


class TestStatusTransitions:
    def test_exhaust_allocation(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10)
        exhausted = allocator.exhaust_allocation(allocation.allocation_id, reason="fully consumed")
        assert exhausted.status == "exhausted"

        # Verify persisted
        retrieved = allocator.require_allocation(allocation.allocation_id)
        assert retrieved.status == "exhausted"

    def test_revoke_allocation(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10)
        revoked = allocator.revoke_allocation(allocation.allocation_id, reason="policy violation")
        assert revoked.status == "revoked"

    def test_expire_allocation(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10)
        expired = allocator.expire_allocation(allocation.allocation_id, reason="TTL reached")
        assert expired.status == "expired"

    def test_transition_from_exhausted_to_revoked(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10)
        allocator.exhaust_allocation(allocation.allocation_id)
        revoked = allocator.revoke_allocation(allocation.allocation_id)
        assert revoked.status == "revoked"

    def test_invalid_transition_from_active_to_active(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10)
        with pytest.raises(InvalidStatusTransitionError):
            allocator._transition_allocation(allocation.allocation_id, "active")

    def test_invalid_transition_from_revoked(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10)
        allocator.revoke_allocation(allocation.allocation_id)
        with pytest.raises(InvalidStatusTransitionError):
            allocator.exhaust_allocation(allocation.allocation_id)


# ---------------------------------------------------------------------------
# Usage tracking tests
# ---------------------------------------------------------------------------


class TestUsageTracking:
    def test_get_usage_no_budget(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        usage = allocator.get_usage(sample_intent_id, "model_calls")
        assert usage.intent_id == sample_intent_id
        assert usage.resource_type == "model_calls"
        assert usage.total_used == 0
        assert usage.budget_limit == 0
        assert usage.remaining == 0
        assert usage.allocation_count == 0

    def test_get_usage_with_budget(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", 100, unit="calls")
        allocator.allocate(sample_intent_id, "model_calls", 30, unit="calls")
        usage = allocator.get_usage(sample_intent_id, "model_calls")
        assert usage.total_used == 30
        assert usage.budget_limit == 100
        assert usage.remaining == 70
        assert usage.allocation_count == 1

    def test_get_usage_multiple_allocations(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "cpu_time", 100, unit="seconds")
        allocator.allocate(sample_intent_id, "cpu_time", 20, unit="seconds")
        allocator.allocate(sample_intent_id, "cpu_time", 30, unit="seconds")
        usage = allocator.get_usage(sample_intent_id, "cpu_time")
        assert usage.total_used == 50
        assert usage.remaining == 50
        assert usage.allocation_count == 2

    def test_get_all_usage(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", 100)
        allocator.set_budget(sample_intent_id, "cpu_time", 60)
        allocator.allocate(sample_intent_id, "model_calls", 10)
        all_usage = allocator.get_all_usage(sample_intent_id)
        assert len(all_usage) == len(VALID_RESOURCE_TYPES)
        assert all_usage["model_calls"].total_used == 10
        assert all_usage["cpu_time"].total_used == 0
        assert all_usage["wall_time"].total_used == 0


# ---------------------------------------------------------------------------
# Event tests
# ---------------------------------------------------------------------------


class TestEvents:
    def test_allocation_events_created(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10)
        events = allocator.allocation_events(allocation_id=allocation.allocation_id)
        assert len(events) == 1
        assert events[0].from_status == ""
        assert events[0].to_status == "active"
        assert events[0].amount == 10

    def test_transition_events(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10)
        allocator.exhaust_allocation(allocation.allocation_id, reason="done")
        events = allocator.allocation_events(allocation_id=allocation.allocation_id)
        assert len(events) == 2
        assert events[1].from_status == "active"
        assert events[1].to_status == "exhausted"
        assert events[1].reason == "done"

    def test_all_events(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.allocate(sample_intent_id, "model_calls", 10)
        allocator.allocate(sample_intent_id, "cpu_time", 30)
        events = allocator.all_events()
        assert len(events) == 2


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_allocate_zero_amount(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocation = allocator.allocate(sample_intent_id, "model_calls", 0)
        assert allocation.amount == 0
        assert allocation.status == "active"

    def test_multiple_intents_independent_budgets(self, allocator: ResourceAllocator) -> None:
        id1 = f"intent-{uuid.uuid4().hex[:8]}"
        id2 = f"intent-{uuid.uuid4().hex[:8]}"
        allocator.set_budget(id1, "model_calls", 50)
        allocator.set_budget(id2, "model_calls", 100)
        allocator.allocate(id1, "model_calls", 50)
        allocator.allocate(id2, "model_calls", 100)
        usage1 = allocator.get_usage(id1, "model_calls")
        usage2 = allocator.get_usage(id2, "model_calls")
        assert usage1.total_used == 50
        assert usage2.total_used == 100

    def test_unknown_resource_type_in_get_usage(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        with pytest.raises(UnknownResourceTypeError):
            allocator.get_usage(sample_intent_id, "unknown_type")

    def test_unknown_resource_type_in_list_allocations(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        with pytest.raises(UnknownResourceTypeError):
            allocator.list_allocations(resource_type="unknown_type")

    def test_serialization_roundtrip(self, allocator: ResourceAllocator, sample_intent_id: str) -> None:
        allocator.set_budget(sample_intent_id, "model_calls", 100, unit="calls")
        allocation = allocator.allocate(sample_intent_id, "model_calls", 10, unit="calls")
        # Simulate serialization via dict
        data = {
            "allocation_id": allocation.allocation_id,
            "intent_id": allocation.intent_id,
            "resource_type": allocation.resource_type,
            "amount": allocation.amount,
            "unit": allocation.unit,
            "status": allocation.status,
            "budget_limit": allocation.budget_limit,
            "budget_used_before": allocation.budget_used_before,
            "budget_used_after": allocation.budget_used_after,
            "created_at": allocation.created_at,
            "updated_at": allocation.updated_at,
            "metadata": allocation.metadata,
        }
        json_str = json.dumps(data, sort_keys=True)
        restored = json.loads(json_str)
        assert restored["allocation_id"] == allocation.allocation_id
        assert restored["amount"] == 10
        assert restored["status"] == "active"

    def test_close_and_reopen(self, db_path: str, sample_intent_id: str) -> None:
        # Write data
        ra1 = ResourceAllocator(db_path)
        ra1.set_budget(sample_intent_id, "model_calls", 100)
        ra1.allocate(sample_intent_id, "model_calls", 10)
        ra1.close()

        # Reopen and verify
        ra2 = ResourceAllocator(db_path)
        usage = ra2.get_usage(sample_intent_id, "model_calls")
        assert usage.total_used == 10
        assert usage.budget_limit == 100
        ra2.close()
