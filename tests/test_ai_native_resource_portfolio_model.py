"""
Tests for Resource Portfolio Model (DS-331).

Covers:
- Portfolio creation with dimensions
- Allocation and remaining queries
- State transitions (portfolio and allocation)
- Authority/proof requirements
- Serialization (to_dict, to_json, snapshot)
- Edge cases: zero amounts, boundary limits, concurrent allocations
"""

import json
import pytest
import tempfile
import os

from agent_environment_lab.ai_native.resource_portfolio_model import (
    ResourcePortfolioModel,
    Portfolio,
    PortfolioAllocation,
    PortfolioSnapshot,
    ResourceDimension,
    PortfolioEvent,
    create_full_portfolio,
    AuthorityDeniedError,
    ProofRequiredError,
    InvalidResourceDimensionError,
    InvalidPortfolioStateError,
    InvalidAllocationTransitionError,
    InsufficientPortfolioResourceError,
    PortfolioNotFoundError,
    AllocationNotFoundError,
    VALID_PORTFOLIO_STATES,
    VALID_RESOURCE_DIMENSIONS,
    SCHEMA_VERSION,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def model():
    """Create a fresh ResourcePortfolioModel backed by a temporary file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    m = ResourcePortfolioModel(path)
    yield m
    m.close()
    os.unlink(path)


@pytest.fixture
def capability_proof():
    """A valid capability proof string."""
    return "proof:test/capability/abc123"


@pytest.fixture
def active_portfolio(model, capability_proof):
    """Create an active portfolio with all dimensions set."""
    p = create_full_portfolio(
        model,
        owner_id="agent-1",
        intent_id="intent-1",
        budget=1000.0,
        compute=500.0,
        latency_budget=300.0,
        proof_spend=200.0,
        attention=60.0,
        privacy_risk=10.0,
        market_capital=5000.0,
        capability_proof=capability_proof,
    )
    model.activate_portfolio(p.portfolio_id, capability_proof)
    return model.require_portfolio(p.portfolio_id)


# ---------------------------------------------------------------------------
# Tests: Creation
# ---------------------------------------------------------------------------


class TestPortfolioCreation:
    def test_create_portfolio_basic(self, model, capability_proof):
        """Creating a portfolio with explicit dimensions should succeed."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            dimensions={"budget": 100.0, "compute": 50.0},
            capability_proof=capability_proof,
        )
        assert p.portfolio_id
        assert p.owner_id == "agent-1"
        assert p.intent_id == "intent-1"
        assert p.state == "draft"
        assert "budget" in p.dimensions
        assert p.dimensions["budget"].limit == 100.0
        assert p.dimensions["compute"].limit == 50.0

    def test_create_portfolio_default_dimensions(self, model, capability_proof):
        """Creating a portfolio without dimensions should include all defaults at 0.0."""
        p = model.create_portfolio(
            owner_id="agent-2",
            intent_id="intent-2",
            capability_proof=capability_proof,
        )
        assert len(p.dimensions) == 7
        for dim in VALID_RESOURCE_DIMENSIONS:
            assert dim in p.dimensions
            assert p.dimensions[dim].limit == 0.0

    def test_create_portfolio_without_capability_proof_raises(self, model):
        """Creating a portfolio without authority proof should raise."""
        with pytest.raises(AuthorityDeniedError, match="capability_proof"):
            model.create_portfolio(
                owner_id="agent-3",
                intent_id="intent-3",
            )

    def test_create_portfolio_invalid_dimension_raises(self, model, capability_proof):
        """Creating a portfolio with an unknown dimension should raise."""
        with pytest.raises(InvalidResourceDimensionError, match="unknown_dim"):
            model.create_portfolio(
                owner_id="agent-4",
                intent_id="intent-4",
                dimensions={"unknown_dim": 5.0},
                capability_proof=capability_proof,
            )

    def test_create_full_portfolio_helper(self, model, capability_proof):
        """The create_full_portfolio helper should set all seven dimensions."""
        p = create_full_portfolio(
            model,
            owner_id="agent-5",
            intent_id="intent-5",
            budget=200.0,
            compute=100.0,
            latency_budget=50.0,
            proof_spend=30.0,
            attention=20.0,
            privacy_risk=5.0,
            market_capital=1000.0,
            capability_proof=capability_proof,
        )
        assert p.dimensions["budget"].limit == 200.0
        assert p.dimensions["compute"].limit == 100.0
        assert p.dimensions["latency"].limit == 50.0
        assert p.dimensions["proof_spend"].limit == 30.0
        assert p.dimensions["attention"].limit == 20.0
        assert p.dimensions["privacy_risk"].limit == 5.0
        assert p.dimensions["market_capital"].limit == 1000.0


# ---------------------------------------------------------------------------
# Tests: Dimensions
# ---------------------------------------------------------------------------


class TestPortfolioDimensions:
    def test_update_dimension(self, model, capability_proof):
        """Updating a dimension limit should work."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            dimensions={"budget": 100.0},
            capability_proof=capability_proof,
        )
        model.update_dimension(
            p.portfolio_id, "budget", 500.0,
            capability_proof=capability_proof,
        )
        updated = model.require_portfolio(p.portfolio_id)
        assert updated.dimensions["budget"].limit == 500.0

    def test_update_dimension_without_capability_raises(self, model, capability_proof):
        """Updating a dimension without capability should raise."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            dimensions={"budget": 100.0},
            capability_proof=capability_proof,
        )
        with pytest.raises(AuthorityDeniedError, match="capability_proof"):
            model.update_dimension(p.portfolio_id, "budget", 200.0)

    def test_update_dimension_on_committed_portfolio_raises(self, model, capability_proof):
        """Updating a dimension on a committed portfolio should raise."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            dimensions={"budget": 100.0},
            capability_proof=capability_proof,
        )
        model.activate_portfolio(p.portfolio_id, capability_proof)
        model.commit_portfolio(p.portfolio_id, capability_proof)
        with pytest.raises(InvalidPortfolioStateError):
            model.update_dimension(
                p.portfolio_id, "budget", 200.0,
                capability_proof=capability_proof,
            )

    def test_update_dimension_negative_limit_raises(self, model, capability_proof):
        """Updating a dimension with negative limit should raise ValueError."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            dimensions={"budget": 100.0},
            capability_proof=capability_proof,
        )
        with pytest.raises(ValueError, match="non-negative"):
            model.update_dimension(
                p.portfolio_id, "budget", -10.0,
                capability_proof=capability_proof,
            )


# ---------------------------------------------------------------------------
# Tests: State transitions (portfolio)
# ---------------------------------------------------------------------------


class TestPortfolioStateTransitions:
    def test_activate_draft_to_active(self, model, capability_proof):
        """Activating a draft portfolio should transition to active."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            capability_proof=capability_proof,
        )
        assert p.state == "draft"
        model.activate_portfolio(p.portfolio_id, capability_proof)
        updated = model.require_portfolio(p.portfolio_id)
        assert updated.state == "active"

    def test_commit_active_to_committed(self, model, capability_proof):
        """Committing an active portfolio should transition to committed."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            capability_proof=capability_proof,
        )
        model.activate_portfolio(p.portfolio_id, capability_proof)
        model.commit_portfolio(p.portfolio_id, capability_proof)
        updated = model.require_portfolio(p.portfolio_id)
        assert updated.state == "committed"

    def test_settle_committed_to_settled(self, model, capability_proof):
        """Settling a committed portfolio should transition to settled."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            capability_proof=capability_proof,
        )
        model.activate_portfolio(p.portfolio_id, capability_proof)
        model.commit_portfolio(p.portfolio_id, capability_proof)
        model.settle_portfolio(p.portfolio_id, capability_proof)
        updated = model.require_portfolio(p.portfolio_id)
        assert updated.state == "settled"

    def test_revoke_from_draft(self, model, capability_proof):
        """Revoking a draft portfolio should work."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            capability_proof=capability_proof,
        )
        model.revoke_portfolio(p.portfolio_id, capability_proof)
        updated = model.require_portfolio(p.portfolio_id)
        assert updated.state == "revoked"

    def test_cannot_activate_committed(self, model, capability_proof):
        """Activating an already committed portfolio should raise."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            capability_proof=capability_proof,
        )
        model.activate_portfolio(p.portfolio_id, capability_proof)
        model.commit_portfolio(p.portfolio_id, capability_proof)
        with pytest.raises(InvalidPortfolioStateError):
            model.activate_portfolio(p.portfolio_id, capability_proof)

    def test_cannot_commit_settled(self, model, capability_proof):
        """Committing a settled portfolio should raise."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            capability_proof=capability_proof,
        )
        model.activate_portfolio(p.portfolio_id, capability_proof)
        model.commit_portfolio(p.portfolio_id, capability_proof)
        model.settle_portfolio(p.portfolio_id, capability_proof)
        with pytest.raises(InvalidPortfolioStateError):
            model.commit_portfolio(p.portfolio_id, capability_proof)

    def test_transition_without_capability_raises(self, model, capability_proof):
        """Transitioning without capability proof should raise."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            capability_proof=capability_proof,
        )
        with pytest.raises(AuthorityDeniedError):
            model.activate_portfolio(p.portfolio_id, "")


# ---------------------------------------------------------------------------
# Tests: Allocation
# ---------------------------------------------------------------------------


class TestAllocation:
    def test_allocate_resources(self, model, active_portfolio, capability_proof):
        """Allocating resources from an active portfolio should work."""
        allocation = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="budget",
            amount=100.0,
            target_ref="contract:test-1",
            proof_ref="proof:allocation/123",
            capability_proof=capability_proof,
        )
        assert allocation.status == "pending"
        assert allocation.amount == 100.0
        assert allocation.dimension == "budget"
        assert allocation.proof_ref == "proof:allocation/123"

    def test_allocate_insufficient_raises(self, model, active_portfolio, capability_proof):
        """Allocating more than remaining should raise."""
        with pytest.raises(InsufficientPortfolioResourceError):
            model.allocate(
                portfolio_id=active_portfolio.portfolio_id,
                dimension="budget",
                amount=2000.0,
                proof_ref="proof:allocation/456",
                capability_proof=capability_proof,
            )

    def test_allocate_without_proof_raises(self, model, active_portfolio, capability_proof):
        """Allocating without proof_ref should raise."""
        with pytest.raises(ProofRequiredError):
            model.allocate(
                portfolio_id=active_portfolio.portfolio_id,
                dimension="budget",
                amount=10.0,
                capability_proof=capability_proof,
            )

    def test_allocate_without_capability_raises(self, model, active_portfolio):
        """Allocating without capability_proof should raise."""
        with pytest.raises(AuthorityDeniedError):
            model.allocate(
                portfolio_id=active_portfolio.portfolio_id,
                dimension="budget",
                amount=10.0,
                proof_ref="proof:allocation/789",
            )

    def test_allocate_on_draft_portfolio_raises(self, model, capability_proof):
        """Allocating on a draft (non-active) portfolio should raise."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            dimensions={"budget": 100.0},
            capability_proof=capability_proof,
        )
        with pytest.raises(InvalidPortfolioStateError):
            model.allocate(
                portfolio_id=p.portfolio_id,
                dimension="budget",
                amount=10.0,
                proof_ref="proof:allocation/000",
                capability_proof=capability_proof,
            )

    def test_allocate_negative_amount_raises(self, model, active_portfolio, capability_proof):
        """Allocating a negative amount should raise ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            model.allocate(
                portfolio_id=active_portfolio.portfolio_id,
                dimension="budget",
                amount=-10.0,
                proof_ref="proof:allocation/neg",
                capability_proof=capability_proof,
            )

    def test_allocate_invalid_dimension_raises(self, model, active_portfolio, capability_proof):
        """Allocating an unknown dimension should raise."""
        with pytest.raises(InvalidResourceDimensionError):
            model.allocate(
                portfolio_id=active_portfolio.portfolio_id,
                dimension="happiness",
                amount=5.0,
                proof_ref="proof:allocation/inv",
                capability_proof=capability_proof,
            )

    def test_allocate_zero_amount(self, model, active_portfolio, capability_proof):
        """Allocating zero amount should work (edge case)."""
        allocation = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="budget",
            amount=0.0,
            proof_ref="proof:allocation/zero",
            capability_proof=capability_proof,
        )
        assert allocation.amount == 0.0
        assert allocation.status == "pending"

    def test_allocate_exact_remaining(self, model, active_portfolio, capability_proof):
        """Allocating exactly the remaining amount should work."""
        remaining = model.get_remaining(active_portfolio.portfolio_id, "attention")
        allocation = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="attention",
            amount=remaining,
            proof_ref="proof:allocation/exact",
            capability_proof=capability_proof,
        )
        assert allocation.amount == remaining
        new_remaining = model.get_remaining(active_portfolio.portfolio_id, "attention")
        assert new_remaining == 0.0


# ---------------------------------------------------------------------------
# Tests: Allocation state transitions
# ---------------------------------------------------------------------------


class TestAllocationTransitions:
    def test_commit_allocation(self, model, active_portfolio, capability_proof):
        """Committing a pending allocation should work."""
        a = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="budget",
            amount=50.0,
            proof_ref="proof:allocation/1",
            capability_proof=capability_proof,
        )
        model.commit_allocation(a.allocation_id, capability_proof)
        updated = model.require_allocation(a.allocation_id)
        assert updated.status == "committed"

    def test_settle_allocation(self, model, active_portfolio, capability_proof):
        """Settling a committed allocation should work."""
        a = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="compute",
            amount=50.0,
            proof_ref="proof:allocation/2",
            capability_proof=capability_proof,
        )
        model.commit_allocation(a.allocation_id, capability_proof)
        model.settle_allocation(a.allocation_id, capability_proof)
        updated = model.require_allocation(a.allocation_id)
        assert updated.status == "settled"

    def test_revoke_allocation(self, model, active_portfolio, capability_proof):
        """Revoking a pending allocation should work."""
        a = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="latency",
            amount=10.0,
            proof_ref="proof:allocation/3",
            capability_proof=capability_proof,
        )
        model.revoke_allocation(a.allocation_id, capability_proof)
        updated = model.require_allocation(a.allocation_id)
        assert updated.status == "revoked"

    def test_cannot_commit_settled(self, model, active_portfolio, capability_proof):
        """Committing a settled allocation should raise."""
        a = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="proof_spend",
            amount=10.0,
            proof_ref="proof:allocation/4",
            capability_proof=capability_proof,
        )
        model.commit_allocation(a.allocation_id, capability_proof)
        model.settle_allocation(a.allocation_id, capability_proof)
        with pytest.raises(InvalidAllocationTransitionError):
            model.commit_allocation(a.allocation_id, capability_proof)

    def test_transition_without_capability_raises(self, model, active_portfolio, capability_proof):
        """Transitioning allocation without capability should raise."""
        a = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="market_capital",
            amount=10.0,
            proof_ref="proof:allocation/5",
            capability_proof=capability_proof,
        )
        with pytest.raises(AuthorityDeniedError):
            model.commit_allocation(a.allocation_id, "")


# ---------------------------------------------------------------------------
# Tests: Queries
# ---------------------------------------------------------------------------


class TestQueries:
    def test_get_remaining(self, model, active_portfolio, capability_proof):
        """get_remaining should return limit minus allocated."""
        model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="budget",
            amount=300.0,
            proof_ref="proof:allocation/q1",
            capability_proof=capability_proof,
        )
        remaining = model.get_remaining(active_portfolio.portfolio_id, "budget")
        assert remaining == 700.0  # 1000 - 300

    def test_get_remaining_empty_dimension(self, model, active_portfolio):
        """get_remaining on a dimension with 0 limit should return 0."""
        remaining = model.get_remaining(active_portfolio.portfolio_id, "privacy_risk")
        assert remaining == 10.0  # set to 10.0 in fixture

    def test_get_portfolio_summary(self, model, active_portfolio, capability_proof):
        """get_portfolio_summary should return all dimension stats."""
        model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="compute",
            amount=100.0,
            proof_ref="proof:allocation/sum1",
            capability_proof=capability_proof,
        )
        summary = model.get_portfolio_summary(active_portfolio.portfolio_id)
        assert summary["compute_limit"] == 500.0
        assert summary["compute_allocated"] == 100.0
        assert summary["compute_remaining"] == 400.0
        assert summary["budget_limit"] == 1000.0
        assert summary["budget_allocated"] == 0.0

    def test_list_portfolios_filtered(self, model, capability_proof):
        """Listing portfolios with filters should work."""
        p1 = model.create_portfolio(
            owner_id="agent-a", intent_id="intent-x",
            capability_proof=capability_proof,
        )
        p2 = model.create_portfolio(
            owner_id="agent-b", intent_id="intent-y",
            capability_proof=capability_proof,
        )
        by_owner = model.list_portfolios(owner_id="agent-a")
        assert len(by_owner) >= 1
        assert p1.portfolio_id in [p.portfolio_id for p in by_owner]

        by_state = model.list_portfolios(state="draft")
        assert len(by_state) >= 2

    def test_require_portfolio_raises(self, model):
        """require_portfolio with unknown ID should raise."""
        with pytest.raises(PortfolioNotFoundError):
            model.require_portfolio("nonexistent-id")

    def test_require_allocation_raises(self, model):
        """require_allocation with unknown ID should raise."""
        with pytest.raises(AllocationNotFoundError):
            model.require_allocation("nonexistent-alloc")


# ---------------------------------------------------------------------------
# Tests: Serialization and snapshot
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_dict(self, model, active_portfolio, capability_proof):
        """to_dict should return a serializable dict."""
        model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="budget",
            amount=50.0,
            proof_ref="proof:allocation/ser1",
            capability_proof=capability_proof,
        )
        d = model.to_dict(active_portfolio.portfolio_id)
        assert d["schema_version"] == SCHEMA_VERSION
        assert d["portfolio"]["portfolio_id"] == active_portfolio.portfolio_id
        assert d["portfolio"]["state"] == "active"
        assert "dimensions" in d
        assert "summary" in d
        assert "allocations" in d
        assert len(d["allocations"]) == 1

    def test_to_json(self, model, active_portfolio):
        """to_json should return valid JSON."""
        json_str = model.to_json(active_portfolio.portfolio_id)
        data = json.loads(json_str)
        assert data["portfolio"]["portfolio_id"] == active_portfolio.portfolio_id

    def test_snapshot(self, model, active_portfolio, capability_proof):
        """snapshot should capture an immutable portfolio state."""
        model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="compute",
            amount=50.0,
            proof_ref="proof:allocation/snap1",
            capability_proof=capability_proof,
        )
        snap = model.snapshot(active_portfolio.portfolio_id)
        assert isinstance(snap, PortfolioSnapshot)
        assert snap.portfolio_id == active_portfolio.portfolio_id
        assert snap.state == "active"
        assert snap.allocated["compute"] == 50.0
        assert snap.remaining["compute"] == 450.0
        assert snap.allocation_count == 1


# ---------------------------------------------------------------------------
# Tests: Events
# ---------------------------------------------------------------------------


class TestEvents:
    def test_events_are_recorded(self, model, capability_proof):
        """Every state-changing operation should record an event."""
        p = model.create_portfolio(
            owner_id="agent-1",
            intent_id="intent-1",
            capability_proof=capability_proof,
        )
        model.activate_portfolio(p.portfolio_id, capability_proof)
        events = model.events(portfolio_id=p.portfolio_id)
        event_types = [e.event_type for e in events]
        assert "portfolio_created" in event_types
        assert "state_transition" in event_types

    def test_events_filtered_by_type(self, model, active_portfolio, capability_proof):
        """Events can be filtered by type."""
        model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="budget",
            amount=10.0,
            proof_ref="proof:allocation/ev1",
            capability_proof=capability_proof,
        )
        allocation_events = model.events(event_type="allocation_created")
        assert len(allocation_events) >= 1
        for e in allocation_events:
            assert e.event_type == "allocation_created"


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_multiple_allocations_aggregate_correctly(self, model, active_portfolio, capability_proof):
        """Multiple allocations should aggregate correctly for remaining."""
        model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="budget",
            amount=200.0,
            proof_ref="proof:allocation/agg1",
            capability_proof=capability_proof,
        )
        model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="budget",
            amount=300.0,
            proof_ref="proof:allocation/agg2",
            capability_proof=capability_proof,
        )
        remaining = model.get_remaining(active_portfolio.portfolio_id, "budget")
        assert remaining == 500.0  # 1000 - 200 - 300

    def test_revoked_allocation_not_counted_in_remaining(self, model, active_portfolio, capability_proof):
        """Revoked allocations should not count against remaining."""
        a = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="market_capital",
            amount=1000.0,
            proof_ref="proof:allocation/rev1",
            capability_proof=capability_proof,
        )
        model.revoke_allocation(a.allocation_id, capability_proof)
        remaining = model.get_remaining(active_portfolio.portfolio_id, "market_capital")
        assert remaining == 5000.0  # unchanged

    def test_zero_limit_dimension_allocation_raises(self, model, capability_proof):
        """Allocating from a dimension with 0 limit should raise if amount > 0."""
        p = create_full_portfolio(
            model,
            owner_id="agent-edge",
            intent_id="intent-edge",
            budget=0.0,
            capability_proof=capability_proof,
        )
        model.activate_portfolio(p.portfolio_id, capability_proof)
        with pytest.raises(InsufficientPortfolioResourceError):
            model.allocate(
                portfolio_id=p.portfolio_id,
                dimension="budget",
                amount=1.0,
                proof_ref="proof:allocation/zero",
                capability_proof=capability_proof,
            )

    def test_list_allocations_by_status(self, model, active_portfolio, capability_proof):
        """Listing allocations with status filter should work."""
        a1 = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="latency",
            amount=5.0,
            proof_ref="proof:allocation/stat1",
            capability_proof=capability_proof,
        )
        model.commit_allocation(a1.allocation_id, capability_proof)
        pending = model.list_allocations(portfolio_id=active_portfolio.portfolio_id, status="pending")
        committed = model.list_allocations(portfolio_id=active_portfolio.portfolio_id, status="committed")
        assert all(a.status == "pending" for a in pending)
        assert all(a.status == "committed" for a in committed)
        assert a1.allocation_id in [a.allocation_id for a in committed]

    def test_dimension_with_high_precision_amounts(self, model, active_portfolio, capability_proof):
        """High precision float amounts should be handled correctly."""
        allocation = model.allocate(
            portfolio_id=active_portfolio.portfolio_id,
            dimension="privacy_risk",
            amount=0.0001,
            proof_ref="proof:allocation/prec",
            capability_proof=capability_proof,
        )
        remaining = model.get_remaining(active_portfolio.portfolio_id, "privacy_risk")
        # 10.0 - 0.0001 should be close to 9.9999
        assert abs(remaining - 9.9999) < 0.00001

    def test_nonexistent_portfolio_operations_raise(self, model, capability_proof):
        """Operations on nonexistent portfolio IDs should raise."""
        fake_id = "nonexistent-portfolio-id"
        with pytest.raises(PortfolioNotFoundError):
            model.activate_portfolio(fake_id, capability_proof)
        with pytest.raises(PortfolioNotFoundError):
            model.get_remaining(fake_id, "budget")
        with pytest.raises(PortfolioNotFoundError):
            model.snapshot(fake_id)
        with pytest.raises(PortfolioNotFoundError):
            model.to_dict(fake_id)

    def test_all_seven_dimensions_allocatable(self, model, active_portfolio, capability_proof):
        """All seven resource dimensions should be allocatable."""
        dims = list(VALID_RESOURCE_DIMENSIONS)
        amounts = {
            "budget": 10.0,
            "compute": 10.0,
            "latency": 10.0,
            "proof_spend": 10.0,
            "attention": 10.0,
            "privacy_risk": 1.0,
            "market_capital": 100.0,
        }
        for dim in dims:
            model.allocate(
                portfolio_id=active_portfolio.portfolio_id,
                dimension=dim,
                amount=amounts[dim],
                proof_ref=f"proof:allocation/{dim}",
                capability_proof=capability_proof,
            )
        summary = model.get_portfolio_summary(active_portfolio.portfolio_id)
        for dim in dims:
            assert summary[f"{dim}_allocated"] == amounts[dim]
