"""
Tests for the escrow policy v2 module.

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.escrow_policy import (
    EscrowPolicyEngine,
    EscrowPolicyRecord,
    EscrowPolicyEvent,
    EscrowState,
    DisputeOutcome,
    EscrowPolicyError,
    InvalidStateError,
    InsufficientBalanceError,
    DeadlineExpiredError,
    ProofRequiredError,
    DisputeActiveError,
    AuthorizationError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _future_iso(seconds: int = 3600) -> str:
    """Return an ISO-8601 timestamp in the future."""
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _past_iso(seconds: int = 3600) -> str:
    """Return an ISO-8601 timestamp in the past."""
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _make_authority_proof() -> dict:
    return {"authority": "test", "nonce": str(uuid.uuid4())}


def _make_settlement_proof() -> dict:
    return {"settlement": "test", "nonce": str(uuid.uuid4())}


def _make_refund_proof() -> dict:
    return {"refund": "test", "nonce": str(uuid.uuid4())}


def _make_cancel_proof() -> dict:
    return {"cancel": "test", "nonce": str(uuid.uuid4())}


def _make_resolution_proof() -> dict:
    return {"resolution": "test", "nonce": str(uuid.uuid4())}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def engine() -> EscrowPolicyEngine:
    """Create an in-memory EscrowPolicyEngine."""
    eng = EscrowPolicyEngine(db_path=":memory:")
    yield eng
    eng.close()


@pytest.fixture
def engine_with_ledger() -> EscrowPolicyEngine:
    """Create an EscrowPolicyEngine with a simple mock ledger."""
    # Use a simple dict-based ledger for testing
    class MockLedger:
        def __init__(self):
            self.accounts = {}
            self.holds = []
            self.hold_id_counter = 0

        def create_account(self, agent_id: str, balance: int = 0):
            self.accounts[agent_id] = balance

        def hold(self, buyer: str, seller: str, amount: int, ref: str):
            if buyer not in self.accounts:
                raise ValueError(f"Buyer account not found: {buyer}")
            if self.accounts[buyer] < amount:
                raise ValueError(
                    f"Insufficient balance for buyer {buyer}: {self.accounts[buyer]} < {amount}"
                )
            self.accounts[buyer] -= amount
            self.hold_id_counter += 1
            hold = {
                "hold_id": self.hold_id_counter,
                "buyer": buyer,
                "seller": seller,
                "amount": amount,
                "ref": ref,
                "status": "held",
            }
            self.holds.append(hold)
            return hold

    ledger = MockLedger()
    ledger.create_account("buyer_1", 1000)
    ledger.create_account("buyer_2", 10)
    ledger.create_account("seller_1", 0)

    eng = EscrowPolicyEngine(db_path=":memory:", escrow_ledger=ledger)
    yield eng
    eng.close()


@pytest.fixture
def sample_policy(engine: EscrowPolicyEngine) -> EscrowPolicyRecord:
    """Create a sample escrow policy."""
    return engine.create_policy(
        contract_ref="contract://test/123",
        buyer="buyer_1",
        seller="seller_1",
        amount=500,
        deadline=_future_iso(),
        metadata={"task": "test task"},
    )


# ---------------------------------------------------------------------------
# Test: Create policy
# ---------------------------------------------------------------------------


class TestCreatePolicy:
    def test_create_success(self, engine: EscrowPolicyEngine) -> None:
        policy = engine.create_policy(
            contract_ref="contract://test/1",
            buyer="buyer_1",
            seller="seller_1",
            amount=500,
            deadline=_future_iso(),
        )
        assert policy.policy_id
        assert policy.contract_ref == "contract://test/1"
        assert policy.buyer == "buyer_1"
        assert policy.seller == "seller_1"
        assert policy.amount == 500
        assert policy.state == "pending"
        assert policy.currency == "FCT"
        assert policy.proof_ref == ""
        assert policy.dispute_ref == ""

    def test_create_with_explicit_id(self, engine: EscrowPolicyEngine) -> None:
        pid = "my-policy-001"
        policy = engine.create_policy(
            contract_ref="contract://test/2",
            buyer="buyer_1",
            seller="seller_1",
            amount=100,
            deadline=_future_iso(),
            policy_id=pid,
        )
        assert policy.policy_id == pid

    def test_create_with_metadata(self, engine: EscrowPolicyEngine) -> None:
        meta = {"task": "data processing", "priority": "high"}
        policy = engine.create_policy(
            contract_ref="contract://test/3",
            buyer="buyer_1",
            seller="seller_1",
            amount=200,
            deadline=_future_iso(),
            metadata=meta,
        )
        assert policy.metadata == meta

    def test_create_zero_amount_raises(self, engine: EscrowPolicyEngine) -> None:
        with pytest.raises(ValueError, match="Amount must be positive"):
            engine.create_policy(
                contract_ref="contract://test/4",
                buyer="buyer_1",
                seller="seller_1",
                amount=0,
                deadline=_future_iso(),
            )

    def test_create_negative_amount_raises(self, engine: EscrowPolicyEngine) -> None:
        with pytest.raises(ValueError, match="Amount must be positive"):
            engine.create_policy(
                contract_ref="contract://test/5",
                buyer="buyer_1",
                seller="seller_1",
                amount=-100,
                deadline=_future_iso(),
            )

    def test_create_past_deadline_raises(self, engine: EscrowPolicyEngine) -> None:
        with pytest.raises(ValueError, match="Deadline must be in the future"):
            engine.create_policy(
                contract_ref="contract://test/6",
                buyer="buyer_1",
                seller="seller_1",
                amount=100,
                deadline=_past_iso(),
            )

    def test_create_events_recorded(self, engine: EscrowPolicyEngine) -> None:
        policy = engine.create_policy(
            contract_ref="contract://test/7",
            buyer="buyer_1",
            seller="seller_1",
            amount=300,
            deadline=_future_iso(),
        )
        evts = engine.events(policy.policy_id)
        assert len(evts) == 1
        assert evts[0].event_type == "policy.created"
        assert evts[0].actor == "buyer_1"


# ---------------------------------------------------------------------------
# Test: Hold
# ---------------------------------------------------------------------------


class TestHold:
    def test_hold_success(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        policy = engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        assert policy.state == "held"

    def test_hold_without_authority_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        with pytest.raises(AuthorizationError, match="Authority proof is required"):
            engine.hold(sample_policy.policy_id, actor="buyer_1")

    def test_hold_wrong_state_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        # First hold succeeds
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        # Second hold should fail
        with pytest.raises(InvalidStateError, match="Cannot hold"):
            engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())

    def test_hold_expired_deadline_raises(self, engine: EscrowPolicyEngine) -> None:
        policy = engine.create_policy(
            contract_ref="contract://test/expired",
            buyer="buyer_1",
            seller="seller_1",
            amount=100,
            deadline=_past_iso(60),  # 1 minute in the past
        )
        with pytest.raises(DeadlineExpiredError, match="deadline expired"):
            engine.hold(policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())

    def test_hold_insufficient_balance_raises(self, engine_with_ledger: EscrowPolicyEngine) -> None:
        policy = engine_with_ledger.create_policy(
            contract_ref="contract://test/insufficient",
            buyer="buyer_2",  # Only has 10 credits
            seller="seller_1",
            amount=500,  # Needs 500
            deadline=_future_iso(),
        )
        with pytest.raises(InsufficientBalanceError, match="Insufficient balance"):
            engine_with_ledger.hold(policy.policy_id, actor="buyer_2", authority_proof=_make_authority_proof())

    def test_hold_sufficient_balance_succeeds(self, engine_with_ledger: EscrowPolicyEngine) -> None:
        policy = engine_with_ledger.create_policy(
            contract_ref="contract://test/sufficient",
            buyer="buyer_1",  # Has 1000 credits
            seller="seller_1",
            amount=500,
            deadline=_future_iso(),
        )
        result = engine_with_ledger.hold(policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        assert result.state == "held"


# ---------------------------------------------------------------------------
# Test: Submit proof
# ---------------------------------------------------------------------------


class TestSubmitProof:
    def test_submit_proof_success(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        policy = engine.submit_proof(
            sample_policy.policy_id,
            proof_ref="proof://test/abc",
            actor="seller_1",
            proof_data={"result": "success"},
        )
        assert policy.state == "proof_submitted"
        assert policy.proof_ref == "proof://test/abc"

    def test_submit_proof_empty_ref_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        with pytest.raises(ProofRequiredError, match="Proof reference is required"):
            engine.submit_proof(sample_policy.policy_id, proof_ref="", actor="seller_1")

    def test_submit_proof_wrong_state_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        # Policy is still pending, not held
        with pytest.raises(InvalidStateError, match="Cannot submit proof"):
            engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")

    def test_submit_proof_expired_deadline_raises(self, engine: EscrowPolicyEngine) -> None:
        policy = engine.create_policy(
            contract_ref="contract://test/expired2",
            buyer="buyer_1",
            seller="seller_1",
            amount=100,
            deadline=_past_iso(60),
        )
        # Force to held state (bypass deadline check for hold)
        engine._update_state(policy.policy_id, EscrowState.HELD, actor="system")
        with pytest.raises(DeadlineExpiredError, match="deadline expired"):
            engine.submit_proof(policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")


# ---------------------------------------------------------------------------
# Test: Verify proof
# ---------------------------------------------------------------------------


class TestVerifyProof:
    def test_verify_passed(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        policy = engine.verify_proof(
            sample_policy.policy_id,
            passed=True,
            actor="verifier_1",
            verifier_result={"confidence": 0.95},
        )
        assert policy.state == "verified"

    def test_verify_failed_refunds(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        policy = engine.verify_proof(
            sample_policy.policy_id,
            passed=False,
            actor="verifier_1",
            verifier_result={"confidence": 0.2},
        )
        assert policy.state == "refunded"

    def test_verify_wrong_state_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        with pytest.raises(InvalidStateError, match="Cannot verify proof"):
            engine.verify_proof(sample_policy.policy_id, passed=True, actor="verifier_1")


# ---------------------------------------------------------------------------
# Test: Release
# ---------------------------------------------------------------------------


class TestRelease:
    def test_release_success(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        engine.verify_proof(sample_policy.policy_id, passed=True, actor="verifier_1")
        policy = engine.release(sample_policy.policy_id, actor="buyer_1", settlement_proof=_make_settlement_proof())
        assert policy.state == "released"

    def test_release_without_settlement_proof_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        engine.verify_proof(sample_policy.policy_id, passed=True, actor="verifier_1")
        with pytest.raises(AuthorizationError, match="Settlement proof is required"):
            engine.release(sample_policy.policy_id, actor="buyer_1")

    def test_release_wrong_state_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        with pytest.raises(InvalidStateError, match="Cannot release"):
            engine.release(sample_policy.policy_id, actor="buyer_1", settlement_proof=_make_settlement_proof())


# ---------------------------------------------------------------------------
# Test: Refund
# ---------------------------------------------------------------------------


class TestRefund:
    def test_refund_from_verified(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        engine.verify_proof(sample_policy.policy_id, passed=True, actor="verifier_1")
        policy = engine.refund(sample_policy.policy_id, actor="buyer_1", refund_proof=_make_refund_proof())
        assert policy.state == "refunded"

    def test_refund_from_disputed(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/1", actor="buyer_1")
        policy = engine.refund(sample_policy.policy_id, actor="buyer_1", refund_proof=_make_refund_proof())
        assert policy.state == "refunded"

    def test_refund_without_proof_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        engine.verify_proof(sample_policy.policy_id, passed=True, actor="verifier_1")
        with pytest.raises(AuthorizationError, match="Refund proof is required"):
            engine.refund(sample_policy.policy_id, actor="buyer_1")

    def test_refund_wrong_state_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        with pytest.raises(InvalidStateError, match="Cannot refund"):
            engine.refund(sample_policy.policy_id, actor="buyer_1", refund_proof=_make_refund_proof())


# ---------------------------------------------------------------------------
# Test: Dispute
# ---------------------------------------------------------------------------


class TestDispute:
    def test_dispute_from_held(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        policy = engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/1", actor="buyer_1")
        assert policy.state == "disputed"
        assert policy.dispute_ref == "dispute://test/1"

    def test_dispute_from_proof_submitted(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        policy = engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/2", actor="buyer_1")
        assert policy.state == "disputed"

    def test_dispute_from_verified(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        engine.verify_proof(sample_policy.policy_id, passed=True, actor="verifier_1")
        policy = engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/3", actor="buyer_1")
        assert policy.state == "disputed"

    def test_dispute_wrong_state_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        with pytest.raises(InvalidStateError, match="Cannot dispute"):
            engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/4", actor="buyer_1")

    def test_dispute_empty_ref_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        with pytest.raises(ValueError, match="Dispute reference is required"):
            engine.dispute(sample_policy.policy_id, dispute_ref="", actor="buyer_1")


# ---------------------------------------------------------------------------
# Test: Resolve dispute
# ---------------------------------------------------------------------------


class TestResolveDispute:
    def test_resolve_claimant_wins(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/1", actor="buyer_1")
        policy = engine.resolve_dispute(
            sample_policy.policy_id,
            outcome="claimant_wins",
            actor="resolver_1",
            resolution_proof=_make_resolution_proof(),
        )
        assert policy.state == "refunded"

    def test_resolve_respondent_wins(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/2", actor="buyer_1")
        policy = engine.resolve_dispute(
            sample_policy.policy_id,
            outcome="respondent_wins",
            actor="resolver_1",
            resolution_proof=_make_resolution_proof(),
        )
        assert policy.state == "released"

    def test_resolve_split(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/3", actor="buyer_1")
        policy = engine.resolve_dispute(
            sample_policy.policy_id,
            outcome="split",
            actor="resolver_1",
            resolution_proof=_make_resolution_proof(),
        )
        assert policy.state == "released"

    def test_resolve_without_proof_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/4", actor="buyer_1")
        with pytest.raises(AuthorizationError, match="Resolution proof is required"):
            engine.resolve_dispute(sample_policy.policy_id, outcome="claimant_wins", actor="resolver_1")

    def test_resolve_invalid_outcome_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/5", actor="buyer_1")
        with pytest.raises(ValueError, match="Invalid dispute outcome"):
            engine.resolve_dispute(
                sample_policy.policy_id,
                outcome="invalid_outcome",
                actor="resolver_1",
                resolution_proof=_make_resolution_proof(),
            )

    def test_resolve_wrong_state_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        with pytest.raises(InvalidStateError, match="Cannot resolve dispute"):
            engine.resolve_dispute(
                sample_policy.policy_id,
                outcome="claimant_wins",
                actor="resolver_1",
                resolution_proof=_make_resolution_proof(),
            )


# ---------------------------------------------------------------------------
# Test: Cancel
# ---------------------------------------------------------------------------


class TestCancel:
    def test_cancel_from_pending(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        policy = engine.cancel(sample_policy.policy_id, actor="buyer_1", cancel_proof=_make_cancel_proof())
        assert policy.state == "cancelled"

    def test_cancel_from_held(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        policy = engine.cancel(sample_policy.policy_id, actor="buyer_1", cancel_proof=_make_cancel_proof())
        assert policy.state == "cancelled"

    def test_cancel_without_proof_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        with pytest.raises(AuthorizationError, match="Cancel proof is required"):
            engine.cancel(sample_policy.policy_id, actor="buyer_1")

    def test_cancel_wrong_state_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        with pytest.raises(InvalidStateError, match="Cannot cancel"):
            engine.cancel(sample_policy.policy_id, actor="buyer_1", cancel_proof=_make_cancel_proof())


# ---------------------------------------------------------------------------
# Test: Check expired
# ---------------------------------------------------------------------------


class TestCheckExpired:
    def test_expired_policy_transitions(self, engine: EscrowPolicyEngine) -> None:
        policy = engine.create_policy(
            contract_ref="contract://test/expired3",
            buyer="buyer_1",
            seller="seller_1",
            amount=100,
            deadline=_past_iso(60),
        )
        # Force to held state
        engine._update_state(policy.policy_id, EscrowState.HELD, actor="system")
        result = engine.check_expired(policy.policy_id)
        assert result.state == "expired"

    def test_non_expired_policy_unchanged(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        result = engine.check_expired(sample_policy.policy_id)
        assert result.state == "pending"

    def test_terminal_state_unchanged(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        engine.verify_proof(sample_policy.policy_id, passed=True, actor="verifier_1")
        engine.release(sample_policy.policy_id, actor="buyer_1", settlement_proof=_make_settlement_proof())
        result = engine.check_expired(sample_policy.policy_id)
        assert result.state == "released"


# ---------------------------------------------------------------------------
# Test: List and query
# ---------------------------------------------------------------------------


class TestListAndQuery:
    def test_list_policies(self, engine: EscrowPolicyEngine) -> None:
        p1 = engine.create_policy(
            contract_ref="contract://test/list1",
            buyer="buyer_1",
            seller="seller_1",
            amount=100,
            deadline=_future_iso(),
        )
        p2 = engine.create_policy(
            contract_ref="contract://test/list2",
            buyer="buyer_2",
            seller="seller_2",
            amount=200,
            deadline=_future_iso(),
        )
        all_policies = engine.list_policies()
        assert len(all_policies) >= 2

    def test_list_by_state(self, engine: EscrowPolicyEngine) -> None:
        p1 = engine.create_policy(
            contract_ref="contract://test/state1",
            buyer="buyer_1",
            seller="seller_1",
            amount=100,
            deadline=_future_iso(),
        )
        pending = engine.list_policies(state="pending")
        assert all(p.state == "pending" for p in pending)

    def test_list_by_buyer(self, engine: EscrowPolicyEngine) -> None:
        engine.create_policy(
            contract_ref="contract://test/buyer1",
            buyer="buyer_x",
            seller="seller_1",
            amount=100,
            deadline=_future_iso(),
        )
        engine.create_policy(
            contract_ref="contract://test/buyer2",
            buyer="buyer_y",
            seller="seller_1",
            amount=200,
            deadline=_future_iso(),
        )
        buyer_x_policies = engine.list_policies(buyer="buyer_x")
        assert len(buyer_x_policies) == 1
        assert buyer_x_policies[0].buyer == "buyer_x"

    def test_list_by_seller(self, engine: EscrowPolicyEngine) -> None:
        engine.create_policy(
            contract_ref="contract://test/seller1",
            buyer="buyer_1",
            seller="seller_z",
            amount=100,
            deadline=_future_iso(),
        )
        seller_z_policies = engine.list_policies(seller="seller_z")
        assert len(seller_z_policies) == 1
        assert seller_z_policies[0].seller == "seller_z"

    def test_get_policy_not_found(self, engine: EscrowPolicyEngine) -> None:
        assert engine.get_policy("nonexistent") is None

    def test_require_policy_not_found_raises(self, engine: EscrowPolicyEngine) -> None:
        with pytest.raises(KeyError, match="not found"):
            engine.require_policy("nonexistent")


# ---------------------------------------------------------------------------
# Test: Events
# ---------------------------------------------------------------------------


class TestEvents:
    def test_events_recorded(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        evts = engine.events(sample_policy.policy_id)
        assert len(evts) >= 3
        event_types = [e.event_type for e in evts]
        assert "policy.created" in event_types
        assert "state.held" in event_types
        assert "state.proof_submitted" in event_types

    def test_events_empty_for_new_policy(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        evts = engine.events(sample_policy.policy_id)
        assert len(evts) == 1  # Only the created event


# ---------------------------------------------------------------------------
# Test: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_policy_to_dict(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        d = engine.policy_to_dict(sample_policy)
        assert d["policy_id"] == sample_policy.policy_id
        assert d["contract_ref"] == sample_policy.contract_ref
        assert d["buyer"] == sample_policy.buyer
        assert d["seller"] == sample_policy.seller
        assert d["amount"] == sample_policy.amount
        assert d["state"] == sample_policy.state

    def test_policy_from_dict(self, engine: EscrowPolicyEngine) -> None:
        data = {
            "policy_id": "test-policy-001",
            "contract_ref": "contract://test/serial",
            "buyer": "buyer_1",
            "seller": "seller_1",
            "amount": 500,
            "currency": "FCT",
            "state": "held",
            "deadline": _future_iso(),
            "proof_ref": "proof://test/abc",
            "dispute_ref": "",
            "created_at": _future_iso(),
            "updated_at": _future_iso(),
            "metadata": {"task": "test"},
        }
        policy = engine.policy_from_dict(data)
        assert policy.policy_id == "test-policy-001"
        assert policy.contract_ref == "contract://test/serial"
        assert policy.buyer == "buyer_1"
        assert policy.seller == "seller_1"
        assert policy.amount == 500
        assert policy.state == "held"
        assert policy.proof_ref == "proof://test/abc"
        assert policy.metadata == {"task": "test"}


# ---------------------------------------------------------------------------
# Test: Summarize
# ---------------------------------------------------------------------------


class TestSummarize:
    def test_summarize(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        summary = engine.summarize(sample_policy.policy_id)
        assert summary["policy_id"] == sample_policy.policy_id
        assert summary["state"] == "held"
        assert summary["event_count"] >= 2
        assert len(summary["events"]) >= 2


# ---------------------------------------------------------------------------
# Test: Full lifecycle
# ---------------------------------------------------------------------------


class TestFullLifecycle:
    def test_successful_release(self, engine: EscrowPolicyEngine) -> None:
        """Test the full happy path: create -> hold -> proof -> verify -> release."""
        policy = engine.create_policy(
            contract_ref="contract://test/full",
            buyer="buyer_1",
            seller="seller_1",
            amount=1000,
            deadline=_future_iso(7200),
            metadata={"task": "full lifecycle test"},
        )
        assert policy.state == "pending"

        policy = engine.hold(policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        assert policy.state == "held"

        policy = engine.submit_proof(policy.policy_id, proof_ref="proof://test/full", actor="seller_1")
        assert policy.state == "proof_submitted"

        policy = engine.verify_proof(policy.policy_id, passed=True, actor="verifier_1")
        assert policy.state == "verified"

        policy = engine.release(policy.policy_id, actor="buyer_1", settlement_proof=_make_settlement_proof())
        assert policy.state == "released"

        # Verify events
        evts = engine.events(policy.policy_id)
        assert len(evts) == 6  # created, held, proof_submitted, verified, released, and the state transitions

    def test_proof_failure_refund(self, engine: EscrowPolicyEngine) -> None:
        """Test that proof failure leads to refund."""
        policy = engine.create_policy(
            contract_ref="contract://test/fail",
            buyer="buyer_1",
            seller="seller_1",
            amount=500,
            deadline=_future_iso(7200),
        )
        engine.hold(policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(policy.policy_id, proof_ref="proof://test/fail", actor="seller_1")
        policy = engine.verify_proof(policy.policy_id, passed=False, actor="verifier_1")
        assert policy.state == "refunded"

    def test_dispute_then_resolve(self, engine: EscrowPolicyEngine) -> None:
        """Test dispute lifecycle: dispute -> resolve -> release/refund."""
        policy = engine.create_policy(
            contract_ref="contract://test/dispute",
            buyer="buyer_1",
            seller="seller_1",
            amount=300,
            deadline=_future_iso(7200),
        )
        engine.hold(policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(policy.policy_id, proof_ref="proof://test/dispute", actor="seller_1")
        engine.dispute(policy.policy_id, dispute_ref="dispute://test/1", actor="buyer_1")
        assert policy.state == "disputed"  # Note: policy object is stale, need to re-fetch
        policy = engine.require_policy(policy.policy_id)
        assert policy.state == "disputed"

        policy = engine.resolve_dispute(
            policy.policy_id,
            outcome="respondent_wins",
            actor="resolver_1",
            resolution_proof=_make_resolution_proof(),
        )
        assert policy.state == "released"

    def test_cancel_before_hold(self, engine: EscrowPolicyEngine) -> None:
        """Test cancellation before any hold."""
        policy = engine.create_policy(
            contract_ref="contract://test/cancel",
            buyer="buyer_1",
            seller="seller_1",
            amount=100,
            deadline=_future_iso(7200),
        )
        policy = engine.cancel(policy.policy_id, actor="buyer_1", cancel_proof=_make_cancel_proof())
        assert policy.state == "cancelled"


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_duplicate_policy_id_raises(self, engine: EscrowPolicyEngine) -> None:
        pid = "duplicate-test"
        engine.create_policy(
            contract_ref="contract://test/dup1",
            buyer="buyer_1",
            seller="seller_1",
            amount=100,
            deadline=_future_iso(),
            policy_id=pid,
        )
        with pytest.raises(ValueError, match="UNIQUE constraint failed"):
            engine.create_policy(
                contract_ref="contract://test/dup2",
                buyer="buyer_2",
                seller="seller_2",
                amount=200,
                deadline=_future_iso(),
                policy_id=pid,
            )

    def test_hold_twice_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        with pytest.raises(InvalidStateError, match="Cannot hold"):
            engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())

    def test_release_twice_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.submit_proof(sample_policy.policy_id, proof_ref="proof://test/abc", actor="seller_1")
        engine.verify_proof(sample_policy.policy_id, passed=True, actor="verifier_1")
        engine.release(sample_policy.policy_id, actor="buyer_1", settlement_proof=_make_settlement_proof())
        with pytest.raises(InvalidStateError, match="Cannot release"):
            engine.release(sample_policy.policy_id, actor="buyer_1", settlement_proof=_make_settlement_proof())

    def test_dispute_twice_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/1", actor="buyer_1")
        with pytest.raises(InvalidStateError, match="Cannot dispute"):
            engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/2", actor="buyer_1")

    def test_resolve_twice_raises(self, engine: EscrowPolicyEngine, sample_policy: EscrowPolicyRecord) -> None:
        engine.hold(sample_policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
        engine.dispute(sample_policy.policy_id, dispute_ref="dispute://test/1", actor="buyer_1")
        engine.resolve_dispute(
            sample_policy.policy_id,
            outcome="claimant_wins",
            actor="resolver_1",
            resolution_proof=_make_resolution_proof(),
        )
        with pytest.raises(InvalidStateError, match="Cannot resolve dispute"):
            engine.resolve_dispute(
                sample_policy.policy_id,
                outcome="respondent_wins",
                actor="resolver_1",
                resolution_proof=_make_resolution_proof(),
            )

    def test_hold_with_expired_deadline_after_create(self, engine: EscrowPolicyEngine) -> None:
        """Create a policy with a deadline that expires before hold."""
        policy = engine.create_policy(
            contract_ref="contract://test/expired_hold",
            buyer="buyer_1",
            seller="seller_1",
            amount=100,
            deadline=_past_iso(60),
        )
        with pytest.raises(DeadlineExpiredError, match="deadline expired"):
            engine.hold(policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())

    def test_non_existent_policy_operations(self, engine: EscrowPolicyEngine) -> None:
        """All operations on non-existent policies should raise KeyError."""
        fake_id = "nonexistent-policy"
        with pytest.raises(KeyError, match="not found"):
            engine.hold(fake_id, actor="buyer_1", authority_proof=_make_authority_proof())
        with pytest.raises(KeyError, match="not found"):
            engine.submit_proof(fake_id, proof_ref="proof://test/abc", actor="seller_1")
        with pytest.raises(KeyError, match="not found"):
            engine.verify_proof(fake_id, passed=True, actor="verifier_1")
        with pytest.raises(KeyError, match="not found"):
            engine.release(fake_id, actor="buyer_1", settlement_proof=_make_settlement_proof())
        with pytest.raises(KeyError, match="not found"):
            engine.refund(fake_id, actor="buyer_1", refund_proof=_make_refund_proof())
        with pytest.raises(KeyError, match="not found"):
            engine.dispute(fake_id, dispute_ref="dispute://test/1", actor="buyer_1")
        with pytest.raises(KeyError, match="not found"):
            engine.resolve_dispute(fake_id, outcome="claimant_wins", actor="resolver_1", resolution_proof=_make_resolution_proof())
        with pytest.raises(KeyError, match="not found"):
            engine.cancel(fake_id, actor="buyer_1", cancel_proof=_make_cancel_proof())
        with pytest.raises(KeyError, match="not found"):
            engine.check_expired(fake_id)
        with pytest.raises(KeyError, match="not found"):
            engine.summarize(fake_id)

    def test_persistent_storage(self) -> None:
        """Test that policies persist across engine instances with the same DB."""
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        try:
            # Create engine and add a policy
            eng1 = EscrowPolicyEngine(db_path=db_path)
            policy = eng1.create_policy(
                contract_ref="contract://test/persist",
                buyer="buyer_1",
                seller="seller_1",
                amount=500,
                deadline=_future_iso(),
            )
            eng1.hold(policy.policy_id, actor="buyer_1", authority_proof=_make_authority_proof())
            eng1.close()

            # Re-open with same DB
            eng2 = EscrowPolicyEngine(db_path=db_path)
            retrieved = eng2.get_policy(policy.policy_id)
            assert retrieved is not None
            assert retrieved.state == "held"
            assert retrieved.amount == 500
            eng2.close()
        finally:
            os.unlink(db_path)
