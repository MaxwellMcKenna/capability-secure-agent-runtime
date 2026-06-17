"""
Tests for the private enterprise mesh scenario.

Covers policy zone creation, action request/approval/rejection lifecycle,
audit, revocation, backup, compliance export, and edge cases.
"""

import json
import unittest

from agent_environment_lab.ai_native.private_enterprise_mesh_scenario import (
    PrivateEnterpriseMesh,
    Zone,
    ApprovalRequest,
    ConstraintRule,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.authority_audit import AuthorityAuditReport


def _make_wallet_and_ledger():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    return wallet, ledger


def _make_mesh():
    wallet, ledger = _make_wallet_and_ledger()
    return PrivateEnterpriseMesh(wallet, ledger)


class TestPrivateEnterpriseMesh(unittest.TestCase):

    def test_create_zone_and_retrieve(self):
        mesh = _make_mesh()
        rules = [
            ConstraintRule(
                rule_id="r1",
                rule_type="human_approval_required",
                config={},
                enabled=True,
                description="Require human approval for all actions",
            )
        ]
        zone = mesh.create_zone("finance", "admin-finance", rules)
        self.assertEqual(zone.zone_id, "finance")
        self.assertEqual(zone.admin_id, "admin-finance")
        retrieved = mesh.get_zone("finance")
        self.assertIs(retrieved, zone)
        rules_list = zone.constraint_field.list_rules()
        self.assertEqual(len(rules_list), 1)
        self.assertEqual(rules_list[0].rule_id, "r1")

    def test_create_zone_duplicate_raises(self):
        mesh = _make_mesh()
        mesh.create_zone("hr", "admin-hr", [])
        with self.assertRaises(ValueError) as cm:
            mesh.create_zone("hr", "another-admin", [])
        self.assertIn("already exists", str(cm.exception))

    def test_request_and_approve_action_success(self):
        mesh = _make_mesh()
        rules = [
            ConstraintRule("r1", "human_approval_required", config={}, enabled=True)
        ]
        mesh.create_zone("finance", "admin-finance", rules)

        req = mesh.request_action("finance", "transfer", "user-1", {"amount": 100})
        self.assertEqual(req.status, "pending")

        zone = mesh.get_zone("finance")
        _ = zone.constraint_field.evaluate.__self__

        result = mesh.approve_action("finance", req.request_id, "admin-finance")
        self.assertEqual(result.status, "executed")

        events = list(mesh._ledger.list())
        self.assertTrue(any("executed" in e.event_type for e in events))
        self.assertTrue(any("transfer" in e.event_type for e in events))

    def test_request_denied_without_approval(self):
        mesh = _make_mesh()
        rules = [
            ConstraintRule("r1", "human_approval_required", config={}, enabled=True)
        ]
        mesh.create_zone("finance", "admin-finance", rules)

        req = mesh.request_action("finance", "delete", "user-2")

        with self.assertRaises(PermissionError):
            mesh.approve_action("finance", req.request_id, "wrong-admin")

        result = mesh.reject_action("finance", req.request_id, "admin-finance")
        self.assertEqual(result.status, "rejected")

        events = list(mesh._ledger.list())
        self.assertFalse(any("executed" in e.event_type for e in events))
        self.assertTrue(any("rejected" in e.event_type for e in events))

    def test_approve_already_finalized_raises(self):
        mesh = _make_mesh()
        rules = [ConstraintRule("r1", "human_approval_required", config={}, enabled=True)]
        mesh.create_zone("finance", "admin-finance", rules)

        req = mesh.request_action("finance", "transfer", "user-1")
        mesh.approve_action("finance", req.request_id, "admin-finance")

        with self.assertRaises(ValueError) as cm:
            mesh.approve_action("finance", req.request_id, "admin-finance")
        self.assertIn("Cannot approve request with status 'executed'", str(cm.exception))

    def test_request_nonexistent_zone_raises(self):
        mesh = _make_mesh()
        with self.assertRaises(ValueError) as cm:
            mesh.request_action("ghost-zone", "read", "actor")
        self.assertIn("not found", str(cm.exception))

    def test_approve_wrong_zone_raises(self):
        mesh = _make_mesh()
        rules = [ConstraintRule("r1", "human_approval_required", config={}, enabled=True)]
        mesh.create_zone("zone-a", "admin-a", rules)
        req = mesh.request_action("zone-a", "action", "user")
        with self.assertRaises(ValueError) as cm:
            mesh.approve_action("zone-b", req.request_id, "admin-a")
        self.assertIn("not found", str(cm.exception))

    def test_audit_finds_issues(self):
        mesh = _make_mesh()
        wallet = mesh._wallet
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="user-x",
            allowed_actions=["delete", "exec"],
            ttl_seconds=3600,
        )
        report = mesh.run_audit()
        self.assertIsInstance(report, AuthorityAuditReport)
        self.assertGreater(report.total_findings, 0)

    def test_revoke_grant_and_audit(self):
        mesh = _make_mesh()
        wallet = mesh._wallet
        grant = wallet.issue_for_intent(
            intent_id="intent-1",
            subject="user-y",
            allowed_actions=["read"],
            ttl_seconds=3600,
        )
        mesh.revoke_grant(grant.grant_id)
        report = mesh.run_audit()
        self.assertGreaterEqual(report.total_findings, 0)

    def test_backup_state_structure(self):
        mesh = _make_mesh()
        rules = [ConstraintRule("r1", "human_approval_required", config={}, enabled=True)]
        mesh.create_zone("finance", "admin-finance", rules)
        req = mesh.request_action("finance", "transfer", "user-1")
        backup = mesh.backup_state()
        self.assertIn("zones", backup)
        self.assertIn("requests", backup)
        self.assertIn("finance", backup["zones"])
        self.assertEqual(len(backup["requests"]), 1)
        self.assertEqual(backup["requests"][0]["request_id"], req.request_id)

    def test_compliance_export_json(self):
        mesh = _make_mesh()
        rules = [ConstraintRule("r1", "human_approval_required", config={}, enabled=True)]
        mesh.create_zone("finance", "admin-finance", rules)
        req = mesh.request_action("finance", "transfer", "user-1")
        mesh.reject_action("finance", req.request_id, "admin-finance")

        exported = mesh.export_compliance(fmt="json")
        data = json.loads(exported)
        self.assertIn("authority", data)
        self.assertIn("events", data)
        self.assertTrue(any("rejected" in e["event_type"] for e in data["events"]))

    def test_export_unsupported_format_raises(self):
        mesh = _make_mesh()
        with self.assertRaises(ValueError) as cm:
            mesh.export_compliance(fmt="xml")
        self.assertIn("Unsupported export format", str(cm.exception))

    def test_action_blocked_by_non_human_rule(self):
        """An action blocked by a deny rule even with approval should be rejected."""
        mesh = _make_mesh()
        rules = [
            ConstraintRule("human-rule", "human_approval_required", config={}, enabled=True),
            ConstraintRule("cost-rule", "max_cost", config={"max_cost": 50}, enabled=True),
        ]
        mesh.create_zone("engineering", "admin-eng", rules)

        req = mesh.request_action("engineering", "launch", "user-1", cost=100.0)
        result = mesh.approve_action("engineering", req.request_id, "admin-eng")
        self.assertEqual(result.status, "rejected")
        events = list(mesh._ledger.list())
        self.assertTrue(any("rejected" in e.event_type for e in events))


if __name__ == "__main__":
    unittest.main()
