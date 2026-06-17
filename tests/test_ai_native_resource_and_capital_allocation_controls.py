"""
Tests for resource_and_capital_allocation_controls.py

Tests are written for Python's built-in unittest so that they are
discoverable by ``python -m unittest`` without requiring pytest.
"""

import copy
import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock, patch

from agent_environment_lab.ai_native.resource_and_capital_allocation_controls import (
    AllocationError,
    AllocationRecord,
    InsufficientAuthorityError,
    InvalidAllocationStateError,
    InvalidResourceTypeError,
    InvalidTrustZoneError,
    MissingProofError,
    ResourceAndCapitalAllocationControls,
    _transitions,
    _validate_transition,
)
from agent_environment_lab.ai_native.capability_wallet import WalletGrant
from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    ResourceBudget,
    BudgetExhaustedError,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState, ScopeKind
from agent_environment_lab.ai_native.policy_engine import PolicyAction, PolicyEngine, PolicyResult


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _dummy_grant(grant_id, allowed_actions, status="active", expires_in_hours=1):
    return WalletGrant(
        grant_id=grant_id,
        token_id="tok_" + grant_id,
        intent_id="test_intent",
        subject="test_agent",
        adapter="test_adapter",
        allowed_actions=allowed_actions,
        granted_capabilities=[],
        target_ids=None,
        caveats=[],
        expires_at=(datetime.now(timezone.utc) + timedelta(hours=expires_in_hours)).isoformat(),
        status=status,
        parent_grant_id=None,
        created_at=_now_iso(),
        metadata={},
    )


class TestAllocationControls(unittest.TestCase):

    def setUp(self):
        self.wallet = MagicMock()
        self.wallet.require = MagicMock()
        self.allocator = MagicMock(spec=ResourceAllocator)
        self.allocator.get_budget = MagicMock(return_value=None)
        self.allocator.set_budget = MagicMock()
        self.allocator.allocate = MagicMock(return_value=MagicMock(allocation_id="alloc-1"))

        self.controls = ResourceAndCapitalAllocationControls(
            wallet=self.wallet,
            allocator=self.allocator,
            policy_engine=None,
            proof_verifier=None,
        )

    # -----------------------------------------------------------------------
    # State machine validation
    # -----------------------------------------------------------------------

    def test_valid_transitions(self):
        # Valid transitions
        _validate_transition("submitted", "authorizing")
        _validate_transition("authorizing", "approved")
        _validate_transition("approved", "committed")
        _validate_transition("committed", "released")

        with self.assertRaises(InvalidAllocationStateError):
            _validate_transition("submitted", "committed")
        with self.assertRaises(InvalidAllocationStateError):
            _validate_transition("approved", "authorizing")

    # -----------------------------------------------------------------------
    # Basic allocate – success
    # -----------------------------------------------------------------------

    def test_allocate_success(self):
        grant = _dummy_grant("grant1", ["allocate:model_calls"])
        self.wallet.require.return_value = grant
        self.allocator.get_budget.return_value = None
        self.allocator.allocate.return_value = MagicMock(allocation_id="alloc-1")

        record = self.controls.allocate(
            mission_id="m1",
            trust_zone="restricted",
            resource_type="model_calls",
            amount=5.0,
            grant_id="grant1",
        )
        self.assertEqual(record.state, "committed")
        self.assertEqual(record.resource_allocation_id, "alloc-1")
        self.allocator.set_budget.assert_called_once()
        self.allocator.allocate.assert_called_once()
        self.wallet.require.assert_called_with("grant1")

    # -----------------------------------------------------------------------
    # Deny – insufficient authority
    # -----------------------------------------------------------------------

    def test_allocate_insufficient_authority(self):
        grant = _dummy_grant("grant2", ["other"])
        self.wallet.require.return_value = grant

        with self.assertRaises(InsufficientAuthorityError):
            self.controls.allocate(
                mission_id="m1",
                trust_zone="restricted",
                resource_type="model_calls",
                amount=5.0,
                grant_id="grant2",
            )
        records = self.controls.list_allocations()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].state, "denied")

    def test_allocate_expired_grant(self):
        grant = _dummy_grant("grant3", ["allocate:model_calls"], expires_in_hours=-1)
        self.wallet.require.return_value = grant

        with self.assertRaises(InsufficientAuthorityError):
            self.controls.allocate(
                mission_id="m1",
                trust_zone="restricted",
                resource_type="model_calls",
                amount=5.0,
                grant_id="grant3",
            )

    def test_allocate_revoked_grant(self):
        grant = _dummy_grant("grant4", ["allocate:model_calls"], status="revoked")
        self.wallet.require.return_value = grant

        with self.assertRaises(InsufficientAuthorityError):
            self.controls.allocate(
                mission_id="m1",
                trust_zone="restricted",
                resource_type="model_calls",
                amount=5.0,
                grant_id="grant4",
            )

    # -----------------------------------------------------------------------
    # Deny – budget exhausted
    # -----------------------------------------------------------------------

    def test_allocate_budget_exhausted(self):
        grant = _dummy_grant("grant1", ["allocate:model_calls"])
        self.wallet.require.return_value = grant
        self.allocator.get_budget.return_value = ResourceBudget(
            resource_type="model_calls", limit=10.0, unit="calls"
        )
        self.allocator.allocate.side_effect = BudgetExhaustedError("m1", "model_calls", 11, 10)

        with self.assertRaises(AllocationError, msg="budget exhausted"):
            self.controls.allocate(
                mission_id="m1",
                trust_zone="restricted",
                resource_type="model_calls",
                amount=11.0,
                grant_id="grant1",
            )
        record = self.controls.list_allocations()[0]
        self.assertEqual(record.state, "denied")

    # -----------------------------------------------------------------------
    # Invalid trust zone / resource type
    # -----------------------------------------------------------------------

    def test_invalid_trust_zone(self):
        grant = _dummy_grant("grant1", ["allocate:model_calls"])
        self.wallet.require.return_value = grant
        with self.assertRaises(InvalidTrustZoneError):
            self.controls.allocate(
                mission_id="m1",
                trust_zone="bogus",
                resource_type="model_calls",
                amount=1.0,
                grant_id="grant1",
            )

    def test_invalid_resource_type(self):
        grant = _dummy_grant("grant1", ["allocate:model_calls"])
        self.wallet.require.return_value = grant
        with self.assertRaises(InvalidResourceTypeError):
            self.controls.allocate(
                mission_id="m1",
                trust_zone="public",
                resource_type="pixie_dust",
                amount=1.0,
                grant_id="grant1",
            )

    # -----------------------------------------------------------------------
    # Money/capital requires proof
    # -----------------------------------------------------------------------

    def test_money_allocation_missing_proof(self):
        grant = _dummy_grant("grant1", ["allocate:money_credits"])
        self.wallet.require.return_value = grant

        with self.assertRaises(MissingProofError):
            self.controls.allocate(
                mission_id="m1",
                trust_zone="private",
                resource_type="money_credits",
                amount=100.0,
                grant_id="grant1",
            )

    def test_money_allocation_with_proof(self):
        grant = _dummy_grant("grant1", ["allocate:money_credits"])
        self.wallet.require.return_value = grant
        self.allocator.get_budget.return_value = None

        proof = Proof(
            proof_id="proof1",
            claim="Needs money",
            state=ProofState.PASSED.value,
            scope={"kind": ScopeKind.COMMIT.value},
        )
        self.controls._proof_verifier = lambda p: True

        record = self.controls.allocate(
            mission_id="m1",
            trust_zone="private",
            resource_type="money_credits",
            amount=100.0,
            grant_id="grant1",
            proof=proof,
        )
        self.assertEqual(record.state, "committed")

    # -----------------------------------------------------------------------
    # Release allocation
    # -----------------------------------------------------------------------

    def test_release_success(self):
        grant = _dummy_grant("grant1", ["allocate:model_calls"])
        self.wallet.require.return_value = grant
        self.allocator.allocate.return_value = MagicMock(allocation_id="alloc-1")

        record = self.controls.allocate(
            mission_id="m1",
            trust_zone="restricted",
            resource_type="model_calls",
            amount=1.0,
            grant_id="grant1",
        )
        grant2 = _dummy_grant("grant1", ["allocate:model_calls"])
        self.wallet.require.return_value = grant2
        released = self.controls.release(record.allocation_id, grant_id="grant1")
        self.assertEqual(released.state, "released")

    def test_release_wrong_state(self):
        grant = _dummy_grant("grant1", ["allocate:model_calls"])
        self.wallet.require.return_value = grant
        self.allocator.allocate.return_value = MagicMock(allocation_id="alloc-1")

        record = self.controls.allocate(
            mission_id="m1",
            trust_zone="restricted",
            resource_type="model_calls",
            amount=1.0,
            grant_id="grant1",
        )
        record.state = "denied"
        with self.assertRaises(InvalidAllocationStateError):
            self.controls.release(record.allocation_id, grant_id="grant1")

    # -----------------------------------------------------------------------
    # Serialization
    # -----------------------------------------------------------------------

    def test_allocation_record_serialization(self):
        record = AllocationRecord(
            allocation_id="a1",
            mission_id="m1",
            trust_zone="public",
            resource_type="cpu_time",
            amount=3.14,
            unit="s",
            state="submitted",
            grant_id="g1",
            proof_id="",
            created_at=_now_iso(),
            updated_at=_now_iso(),
            metadata={"key": "value"},
        )
        d = record.to_dict()
        self.assertEqual(d["allocation_id"], "a1")
        self.assertEqual(d["metadata"]["key"], "value")

        roundtrip = AllocationRecord.from_dict(d)
        self.assertEqual(roundtrip.allocation_id, "a1")

    # -----------------------------------------------------------------------
    # List allocations with filters
    # -----------------------------------------------------------------------

    def test_list_allocations(self):
        r1 = AllocationRecord(
            allocation_id="r1",
            mission_id="m1",
            trust_zone="restricted",
            resource_type="model_calls",
            amount=1,
            unit="",
            state="committed",
            grant_id="g1",
            proof_id="",
            created_at=_now_iso(),
            updated_at=_now_iso(),
        )
        r2 = AllocationRecord(
            allocation_id="r2",
            mission_id="m2",
            trust_zone="public",
            resource_type="model_calls",
            amount=2,
            unit="",
            state="committed",
            grant_id="g2",
            proof_id="",
            created_at=_now_iso(),
            updated_at=_now_iso(),
        )
        self.controls._records["r1"] = r1
        self.controls._records["r2"] = r2

        self.assertEqual(len(self.controls.list_allocations(mission_id="m1")), 1)
        self.assertEqual(len(self.controls.list_allocations(trust_zone="public")), 1)
        self.assertEqual(len(self.controls.list_allocations(state="committed")), 2)
        self.assertEqual(len(self.controls.list_allocations(mission_id="m3")), 0)

    # -----------------------------------------------------------------------
    # Edge case: negative amount
    # -----------------------------------------------------------------------

    def test_negative_amount(self):
        grant = _dummy_grant("grant1", ["allocate:model_calls"])
        self.wallet.require.return_value = grant
        with self.assertRaises(ValueError, msg="non-negative"):
            self.controls.allocate(
                mission_id="m1",
                trust_zone="public",
                resource_type="model_calls",
                amount=-5,
                grant_id="grant1",
            )

if __name__ == "__main__":
    unittest.main()
