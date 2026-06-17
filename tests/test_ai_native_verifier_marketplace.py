"""
Tests for the Verifier Marketplace module.
"""

from __future__ import annotations

import json
import pytest
from agent_environment_lab.ai_native.verifier_marketplace import (
    VerifierMarketplace,
    VerifierMarketplaceRequest,
    VerifierMarketplaceOffer,
    VerifierContract,
    InvalidStateTransitionError,
    NotFoundError,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def marketplace() -> VerifierMarketplace:
    """Create an in-memory VerifierMarketplace for testing."""
    vm = VerifierMarketplace(db_path=":memory:")
    yield vm
    vm.close()


# ---------------------------------------------------------------------------
# Request tests
# ---------------------------------------------------------------------------


class TestCreateRequest:
    def test_create_request_success(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(
            requester_id="agent_a",
            verifier_type="command",
            description="Verify output correctness",
            required_capabilities=["proof", "check"],
            max_price=100.0,
            currency="FCT",
            deadline="2025-12-31T23:59:59Z",
        )
        assert req.request_id
        assert req.requester_id == "agent_a"
        assert req.verifier_type == "command"
        assert req.description == "Verify output correctness"
        assert req.required_capabilities == ["proof", "check"]
        assert req.max_price == 100.0
        assert req.currency == "FCT"
        assert req.deadline == "2025-12-31T23:59:59Z"
        assert req.state == "open"
        assert req.created_at
        assert req.updated_at

    def test_create_request_with_explicit_id(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(
            requester_id="agent_a",
            request_id="my-request-001",
        )
        assert req.request_id == "my-request-001"

    def test_create_request_duplicate_id_raises(self, marketplace: VerifierMarketplace) -> None:
        marketplace.create_request(requester_id="agent_a", request_id="dup")
        with pytest.raises(ValueError, match="already exists"):
            marketplace.create_request(requester_id="agent_b", request_id="dup")

    def test_create_request_defaults(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        assert req.verifier_type == "command"
        assert req.description == ""
        assert req.required_capabilities == []
        assert req.max_price == 0.0
        assert req.currency == "FCT"
        assert req.deadline == ""
        assert req.state == "open"
        assert req.metadata == {}


class TestGetRequest:
    def test_get_request_found(self, marketplace: VerifierMarketplace) -> None:
        created = marketplace.create_request(requester_id="agent_a")
        fetched = marketplace.get_request(created.request_id)
        assert fetched is not None
        assert fetched.request_id == created.request_id
        assert fetched.requester_id == "agent_a"

    def test_get_request_not_found(self, marketplace: VerifierMarketplace) -> None:
        assert marketplace.get_request("nonexistent") is None

    def test_require_request_found(self, marketplace: VerifierMarketplace) -> None:
        created = marketplace.create_request(requester_id="agent_a")
        fetched = marketplace.require_request(created.request_id)
        assert fetched.request_id == created.request_id

    def test_require_request_not_found(self, marketplace: VerifierMarketplace) -> None:
        with pytest.raises(NotFoundError, match="not found"):
            marketplace.require_request("nonexistent")


class TestListRequests:
    def test_list_all(self, marketplace: VerifierMarketplace) -> None:
        marketplace.create_request(requester_id="agent_a")
        marketplace.create_request(requester_id="agent_b")
        requests = marketplace.list_requests()
        assert len(requests) == 2

    def test_list_by_state(self, marketplace: VerifierMarketplace) -> None:
        r1 = marketplace.create_request(requester_id="agent_a")
        r2 = marketplace.create_request(requester_id="agent_b")
        marketplace.cancel_request(r2.request_id)
        open_reqs = marketplace.list_requests(state="open")
        cancelled_reqs = marketplace.list_requests(state="cancelled")
        assert len(open_reqs) == 1
        assert open_reqs[0].request_id == r1.request_id
        assert len(cancelled_reqs) == 1
        assert cancelled_reqs[0].request_id == r2.request_id

    def test_list_by_requester(self, marketplace: VerifierMarketplace) -> None:
        marketplace.create_request(requester_id="agent_a")
        marketplace.create_request(requester_id="agent_b")
        marketplace.create_request(requester_id="agent_a")
        agent_a_reqs = marketplace.list_requests(requester_id="agent_a")
        assert len(agent_a_reqs) == 2


class TestCancelRequest:
    def test_cancel_open_request(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        cancelled = marketplace.cancel_request(req.request_id)
        assert cancelled.state == "cancelled"

    def test_cancel_cancelled_request_raises(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        marketplace.cancel_request(req.request_id)
        with pytest.raises(InvalidStateTransitionError, match="Cannot transition"):
            marketplace.cancel_request(req.request_id)

    def test_cancel_nonexistent_raises(self, marketplace: VerifierMarketplace) -> None:
        with pytest.raises(NotFoundError):
            marketplace.cancel_request("nonexistent")


# ---------------------------------------------------------------------------
# Offer tests
# ---------------------------------------------------------------------------


class TestCreateOffer:
    def test_create_offer_success(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(
            request_id=req.request_id,
            provider_id="agent_b",
            price=50.0,
            currency="FCT",
            estimated_duration=120.0,
        )
        assert offer.offer_id
        assert offer.request_id == req.request_id
        assert offer.provider_id == "agent_b"
        assert offer.price == 50.0
        assert offer.currency == "FCT"
        assert offer.estimated_duration == 120.0
        assert offer.state == "pending"

    def test_create_offer_transitions_request_to_offered(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        updated = marketplace.require_request(req.request_id)
        assert updated.state == "offered"

    def test_create_offer_on_cancelled_request_raises(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        marketplace.cancel_request(req.request_id)
        with pytest.raises(InvalidStateTransitionError, match="Cannot create offer"):
            marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")

    def test_create_offer_nonexistent_request_raises(self, marketplace: VerifierMarketplace) -> None:
        with pytest.raises(NotFoundError):
            marketplace.create_offer(request_id="nonexistent", provider_id="agent_b")


class TestGetOffer:
    def test_get_offer_found(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        fetched = marketplace.get_offer(offer.offer_id)
        assert fetched is not None
        assert fetched.offer_id == offer.offer_id

    def test_get_offer_not_found(self, marketplace: VerifierMarketplace) -> None:
        assert marketplace.get_offer("nonexistent") is None


class TestListOffers:
    def test_list_by_request(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        marketplace.create_offer(request_id=req.request_id, provider_id="agent_c")
        offers = marketplace.list_offers(request_id=req.request_id)
        assert len(offers) == 2

    def test_list_by_provider(self, marketplace: VerifierMarketplace) -> None:
        req1 = marketplace.create_request(requester_id="agent_a")
        req2 = marketplace.create_request(requester_id="agent_a")
        marketplace.create_offer(request_id=req1.request_id, provider_id="agent_b")
        marketplace.create_offer(request_id=req2.request_id, provider_id="agent_b")
        offers = marketplace.list_offers(provider_id="agent_b")
        assert len(offers) == 2


class TestAcceptOffer:
    def test_accept_offer_creates_contract(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(
            request_id=req.request_id,
            provider_id="agent_b",
            price=50.0,
        )
        contract = marketplace.accept_offer(offer.offer_id)
        assert contract.contract_id
        assert contract.request_id == req.request_id
        assert contract.offer_id == offer.offer_id
        assert contract.requester_id == "agent_a"
        assert contract.provider_id == "agent_b"
        assert contract.price == 50.0
        assert contract.state == "active"

    def test_accept_offer_transitions(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        marketplace.accept_offer(offer.offer_id)
        # Offer should be accepted
        updated_offer = marketplace.require_offer(offer.offer_id)
        assert updated_offer.state == "accepted"
        # Request should be accepted
        updated_req = marketplace.require_request(req.request_id)
        assert updated_req.state == "accepted"

    def test_accept_already_accepted_offer_raises(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        marketplace.accept_offer(offer.offer_id)
        with pytest.raises(InvalidStateTransitionError, match="Cannot accept"):
            marketplace.accept_offer(offer.offer_id)

    def test_accept_nonexistent_offer_raises(self, marketplace: VerifierMarketplace) -> None:
        with pytest.raises(NotFoundError):
            marketplace.accept_offer("nonexistent")


class TestRejectOffer:
    def test_reject_offer(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        rejected = marketplace.reject_offer(offer.offer_id)
        assert rejected.state == "rejected"

    def test_reject_already_rejected_raises(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        marketplace.reject_offer(offer.offer_id)
        with pytest.raises(InvalidStateTransitionError):
            marketplace.reject_offer(offer.offer_id)


class TestWithdrawOffer:
    def test_withdraw_offer(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        withdrawn = marketplace.withdraw_offer(offer.offer_id)
        assert withdrawn.state == "withdrawn"

    def test_withdraw_accepted_offer_raises(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        marketplace.accept_offer(offer.offer_id)
        with pytest.raises(InvalidStateTransitionError):
            marketplace.withdraw_offer(offer.offer_id)


# ---------------------------------------------------------------------------
# Contract tests
# ---------------------------------------------------------------------------


class TestCompleteContract:
    def test_complete_contract_success(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        contract = marketplace.accept_offer(offer.offer_id)
        result = {"passed": True, "details": "All checks passed"}
        completed = marketplace.complete_contract(contract.contract_id, result)
        assert completed.state == "completed"
        assert completed.result == result

    def test_complete_contract_updates_request(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        contract = marketplace.accept_offer(offer.offer_id)
        marketplace.complete_contract(contract.contract_id, {"passed": True})
        updated_req = marketplace.require_request(req.request_id)
        assert updated_req.state == "completed"

    def test_complete_already_completed_raises(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        contract = marketplace.accept_offer(offer.offer_id)
        marketplace.complete_contract(contract.contract_id, {"passed": True})
        with pytest.raises(InvalidStateTransitionError):
            marketplace.complete_contract(contract.contract_id, {"passed": True})


class TestFailContract:
    def test_fail_contract_success(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        contract = marketplace.accept_offer(offer.offer_id)
        failed = marketplace.fail_contract(contract.contract_id, "Verifier crashed")
        assert failed.state == "failed"
        assert failed.result == {"error": "Verifier crashed"}

    def test_fail_contract_updates_request(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        contract = marketplace.accept_offer(offer.offer_id)
        marketplace.fail_contract(contract.contract_id, "error")
        updated_req = marketplace.require_request(req.request_id)
        assert updated_req.state == "failed"

    def test_fail_already_failed_raises(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        contract = marketplace.accept_offer(offer.offer_id)
        marketplace.fail_contract(contract.contract_id, "error")
        with pytest.raises(InvalidStateTransitionError):
            marketplace.fail_contract(contract.contract_id, "error again")


class TestListContracts:
    def test_list_by_requester(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        marketplace.accept_offer(offer.offer_id)
        contracts = marketplace.list_contracts(requester_id="agent_a")
        assert len(contracts) == 1

    def test_list_by_provider(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        marketplace.accept_offer(offer.offer_id)
        contracts = marketplace.list_contracts(provider_id="agent_b")
        assert len(contracts) == 1

    def test_list_by_state(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        contract = marketplace.accept_offer(offer.offer_id)
        marketplace.complete_contract(contract.contract_id, {"passed": True})
        active = marketplace.list_contracts(state="active")
        completed = marketplace.list_contracts(state="completed")
        assert len(active) == 0
        assert len(completed) == 1


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_full_lifecycle(self, marketplace: VerifierMarketplace) -> None:
        """Test a complete request -> offer -> accept -> complete flow."""
        # Create request
        req = marketplace.create_request(
            requester_id="agent_a",
            verifier_type="command",
            description="Verify test output",
            max_price=200.0,
        )
        assert req.state == "open"

        # Create offer
        offer = marketplace.create_offer(
            request_id=req.request_id,
            provider_id="agent_b",
            price=150.0,
        )
        assert offer.state == "pending"
        assert marketplace.require_request(req.request_id).state == "offered"

        # Accept offer
        contract = marketplace.accept_offer(offer.offer_id)
        assert contract.state == "active"
        assert marketplace.require_offer(offer.offer_id).state == "accepted"
        assert marketplace.require_request(req.request_id).state == "accepted"

        # Complete contract
        result = {"passed": True, "output": "All good"}
        completed = marketplace.complete_contract(contract.contract_id, result)
        assert completed.state == "completed"
        assert completed.result == result
        assert marketplace.require_request(req.request_id).state == "completed"

    def test_multiple_offers_single_request(self, marketplace: VerifierMarketplace) -> None:
        """Test that multiple offers can be made on the same request."""
        req = marketplace.create_request(requester_id="agent_a")
        offer1 = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        offer2 = marketplace.create_offer(request_id=req.request_id, provider_id="agent_c")
        assert offer1.state == "pending"
        assert offer2.state == "pending"
        offers = marketplace.list_offers(request_id=req.request_id)
        assert len(offers) == 2

    def test_accept_one_offer_rejects_others(self, marketplace: VerifierMarketplace) -> None:
        """Accepting one offer should not automatically reject others."""
        req = marketplace.create_request(requester_id="agent_a")
        offer1 = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        offer2 = marketplace.create_offer(request_id=req.request_id, provider_id="agent_c")
        marketplace.accept_offer(offer1.offer_id)
        # offer2 should still be pending (not automatically rejected)
        assert marketplace.require_offer(offer2.offer_id).state == "pending"

    def test_serialization_roundtrip(self, marketplace: VerifierMarketplace) -> None:
        """Test that request/offer/contract data survives serialization."""
        req = marketplace.create_request(
            requester_id="agent_a",
            verifier_type="command",
            description="Test",
            metadata={"key": "value"},
        )
        # Simulate serialization by converting to dict and back
        req_dict = {
            "request_id": req.request_id,
            "requester_id": req.requester_id,
            "verifier_type": req.verifier_type,
            "description": req.description,
            "required_capabilities": req.required_capabilities,
            "max_price": req.max_price,
            "currency": req.currency,
            "deadline": req.deadline,
            "state": req.state,
            "metadata": req.metadata,
            "created_at": req.created_at,
            "updated_at": req.updated_at,
        }
        json_str = json.dumps(req_dict, sort_keys=True)
        restored_dict = json.loads(json_str)
        restored = VerifierMarketplaceRequest(**restored_dict)
        assert restored.request_id == req.request_id
        assert restored.requester_id == req.requester_id
        assert restored.metadata == {"key": "value"}

    def test_offer_on_nonexistent_request_raises(self, marketplace: VerifierMarketplace) -> None:
        with pytest.raises(NotFoundError):
            marketplace.create_offer(request_id="does-not-exist", provider_id="agent_b")

    def test_accept_offer_on_cancelled_request_raises(self, marketplace: VerifierMarketplace) -> None:
        req = marketplace.create_request(requester_id="agent_a")
        offer = marketplace.create_offer(request_id=req.request_id, provider_id="agent_b")
        marketplace.cancel_request(req.request_id)
        # Offer is still pending but request is cancelled; accept should fail
        with pytest.raises(InvalidStateTransitionError):
            marketplace.accept_offer(offer.offer_id)
