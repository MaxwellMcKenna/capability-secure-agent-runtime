"""Tests for local_command_surface_service."""

import datetime
import json
import unittest

from agent_environment_lab.ai_native.local_command_surface_service import (
    CommandSurfaceItem,
    LocalCommandSurfaceService,
    ItemNotFoundError,
    InvalidStatusTransitionError,
    AuthorityDeniedError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


class TestCommandSurfaceItem(unittest.TestCase):
    def test_serialization_roundtrip(self):
        now = "2026-05-01T12:00:00.000Z"
        item = CommandSurfaceItem(
            item_id="abc-123",
            command_type="mission.transition",
            target="ai://intent/42",
            params={"from": "active", "to": "completed"},
            status="pending",
            created_at=now,
            updated_at=now,
            metadata={"priority": "high"},
        )
        d = item.to_dict()
        restored = CommandSurfaceItem.from_dict(d)
        self.assertEqual(restored.item_id, item.item_id)
        self.assertEqual(restored.command_type, item.command_type)
        self.assertEqual(restored.target, item.target)
        self.assertEqual(restored.params, item.params)
        self.assertEqual(restored.status, item.status)
        self.assertEqual(restored.metadata, item.metadata)

    def test_from_dict_missing_fields_defaults(self):
        d = {"item_id": "x"}
        item = CommandSurfaceItem.from_dict(d)
        self.assertEqual(item.item_id, "x")
        self.assertEqual(item.command_type, "")
        self.assertEqual(item.target, "")
        self.assertEqual(item.status, "pending")


class TestLocalCommandSurfaceService(unittest.TestCase):
    def setUp(self):
        self.service = LocalCommandSurfaceService()
        self.wallet = CapabilityWallet(db_path=":memory:")
        self.service_with_wallet = LocalCommandSurfaceService(wallet=self.wallet)

    # ------------------------------------------------------------------
    # Submit
    # ------------------------------------------------------------------
    def test_submit_item_returns_pending(self):
        item = self.service.submit(
            command_type="mission.transition",
            target="ai://intent/1",
        )
        self.assertEqual(item.status, "pending")
        self.assertEqual(item.command_type, "mission.transition")
        self.assertEqual(item.target, "ai://intent/1")

    def test_submit_respects_grant(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent_1",
            subject="tester",
            allowed_actions=["command_surface:submit"],
            ttl_seconds=3600,
        )
        item = self.service_with_wallet.submit(
            command_type="mission.transition",
            target="ai://intent/1",
            grant_id=grant.grant_id,
        )
        self.assertEqual(item.status, "pending")

    def test_submit_without_grant_does_not_check(self):
        # Service without wallet should succeed even with a grant_id string
        item = self.service.submit(
            command_type="mission.transition",
            target="ai://intent/1",
            grant_id="nonexistent",
        )
        self.assertEqual(item.status, "pending")

    def test_submit_invalid_grant_denied(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent_2",
            subject="tester",
            allowed_actions=["different_action"],
            ttl_seconds=3600,
        )
        with self.assertRaises(AuthorityDeniedError):
            self.service_with_wallet.submit(
                command_type="mission.transition",
                target="ai://intent/2",
                grant_id=grant.grant_id,
            )

    def test_submit_revoked_grant_denied(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent_3",
            subject="tester",
            allowed_actions=["command_surface:submit"],
            ttl_seconds=3600,
        )
        self.wallet.revoke(grant.grant_id)
        with self.assertRaises(AuthorityDeniedError):
            self.service_with_wallet.submit(
                command_type="mission.transition",
                target="ai://intent/3",
                grant_id=grant.grant_id,
            )

    # ------------------------------------------------------------------
    # Get / require / list
    # ------------------------------------------------------------------
    def test_get_existing_item(self):
        item = self.service.submit("type_x", "ai://target/x")
        fetched = self.service.get(item.item_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.item_id, item.item_id)

    def test_get_missing_returns_none(self):
        self.assertIsNone(self.service.get("nonexistent"))

    def test_require_raises_when_missing(self):
        with self.assertRaises(ItemNotFoundError):
            self.service.require("nonexistent")

    def test_list_all(self):
        self.service.submit("type_a", "ai://target/a")
        self.service.submit("type_b", "ai://target/b")
        items = self.service.list()
        self.assertEqual(len(items), 2)

    def test_list_filter_by_status(self):
        item = self.service.submit("type_a", "ai://target/a")
        self.service.approve(item.item_id, "approver1")
        pending = self.service.list(status="pending")
        approved = self.service.list(status="approved")
        self.assertEqual(len(pending), 0)
        self.assertEqual(len(approved), 1)

    def test_list_filter_by_command_type(self):
        self.service.submit("type_a", "ai://target/a")
        self.service.submit("type_b", "ai://target/b")
        a_items = self.service.list(command_type="type_a")
        self.assertEqual(len(a_items), 1)
        self.assertEqual(a_items[0].command_type, "type_a")

    # ------------------------------------------------------------------
    # Approve
    # ------------------------------------------------------------------
    def test_approve_pending(self):
        item = self.service.submit("mission.transition", "ai://intent/10")
        approved = self.service.approve(item.item_id, "boss")
        self.assertEqual(approved.status, "approved")

    def test_approve_with_grant(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent_10",
            subject="tester",
            allowed_actions=["command_surface:submit", "command_surface:approve"],
            ttl_seconds=3600,
        )
        item = self.service_with_wallet.submit(
            command_type="mission.transition",
            target="ai://intent/10",
            grant_id=grant.grant_id,
        )
        approved = self.service_with_wallet.approve(
            item.item_id, "boss", grant_id=grant.grant_id
        )
        self.assertEqual(approved.status, "approved")

    def test_approve_denied_already_processed(self):
        item = self.service.submit("mission.transition", "ai://intent/20")
        self.service.deny(item.item_id, "boss")
        with self.assertRaises(InvalidStatusTransitionError):
            self.service.approve(item.item_id, "boss")

    def test_approve_nonexistent(self):
        with self.assertRaises(ItemNotFoundError):
            self.service.approve("nonexistent", "boss")

    # ------------------------------------------------------------------
    # Deny
    # ------------------------------------------------------------------
    def test_deny_pending(self):
        item = self.service.submit("mission.transition", "ai://intent/30")
        denied = self.service.deny(item.item_id, "boss", reason="not needed")
        self.assertEqual(denied.status, "denied")
        self.assertEqual(denied.metadata["transition_reason"], "not needed")

    def test_deny_approved_fails(self):
        item = self.service.submit("mission.transition", "ai://intent/31")
        self.service.approve(item.item_id, "boss")
        with self.assertRaises(InvalidStatusTransitionError):
            self.service.deny(item.item_id, "boss")

    # ------------------------------------------------------------------
    # Execute
    # ------------------------------------------------------------------
    def test_execute_approved(self):
        item = self.service.submit("mission.transition", "ai://intent/40")
        self.service.approve(item.item_id, "boss")
        executed = self.service.execute(item.item_id, "executor")
        self.assertEqual(executed.status, "executed")

    def test_execute_pending_fails(self):
        item = self.service.submit("mission.transition", "ai://intent/41")
        with self.assertRaises(InvalidStatusTransitionError):
            self.service.execute(item.item_id, "executor")

    def test_execute_with_grant(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent_40",
            subject="tester",
            allowed_actions=["command_surface:submit", "command_surface:approve",
                             "command_surface:execute"],
            ttl_seconds=3600,
        )
        item = self.service_with_wallet.submit(
            command_type="mission.transition",
            target="ai://intent/40",
            grant_id=grant.grant_id,
        )
        self.service_with_wallet.approve(item.item_id, "boss", grant_id=grant.grant_id)
        executed = self.service_with_wallet.execute(
            item.item_id, "executor", grant_id=grant.grant_id
        )
        self.assertEqual(executed.status, "executed")

    # ------------------------------------------------------------------
    # Cancel
    # ------------------------------------------------------------------
    def test_cancel_pending(self):
        item = self.service.submit("mission.transition", "ai://intent/50")
        cancelled = self.service.cancel(item.item_id, "canceller")
        self.assertEqual(cancelled.status, "cancelled")

    def test_cancel_approved(self):
        item = self.service.submit("mission.transition", "ai://intent/51")
        self.service.approve(item.item_id, "boss")
        cancelled = self.service.cancel(item.item_id, "canceller")
        self.assertEqual(cancelled.status, "cancelled")

    def test_cancel_executed_fails(self):
        item = self.service.submit("mission.transition", "ai://intent/52")
        self.service.approve(item.item_id, "boss")
        self.service.execute(item.item_id, "executor")
        with self.assertRaises(InvalidStatusTransitionError):
            self.service.cancel(item.item_id, "canceller")

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------
    def test_submit_empty_command_type_raises(self):
        with self.assertRaises(ValueError):
            self.service.submit("", "target")

    def test_submit_empty_target_raises(self):
        with self.assertRaises(ValueError):
            self.service.submit("type", "")

    def test_expired_grant_denied(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent_exp",
            subject="tester",
            allowed_actions=["command_surface:submit"],
            ttl_seconds=-1,  # immediately expired
        )
        with self.assertRaises(AuthorityDeniedError):
            self.service_with_wallet.submit(
                command_type="mission.transition",
                target="ai://intent/exp",
                grant_id=grant.grant_id,
            )


if __name__ == "__main__":
    unittest.main()
