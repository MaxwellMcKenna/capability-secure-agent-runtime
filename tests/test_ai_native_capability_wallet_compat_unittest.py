"""Unittest coverage for CapabilityWallet compatibility grant helpers."""

from __future__ import annotations

import unittest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.models import Action


class CapabilityWalletCompatUnittest(unittest.TestCase):
    def test_create_grant_maps_to_intent_bound_authority(self) -> None:
        wallet = CapabilityWallet(":memory:")
        grant = wallet.create_grant(
            issuer="admin",
            holder="worker",
            allowed_actions=["work:run"],
            metadata={"intent_id": "intent-1"},
        )

        decision = wallet.authorize_action(
            grant.grant_id,
            Action(kind="work:run", target_id="task-1"),
            adapter_name="test",
        )

        self.assertTrue(decision.allowed, decision.reason)
        self.assertEqual(grant.intent_id, "intent-1")
        self.assertEqual(grant.subject, "worker")

    def test_issue_maps_principal_to_subject(self) -> None:
        wallet = CapabilityWallet(":memory:")
        grant = wallet.issue(
            principal="agent-alpha",
            allowed_actions=("incident:contain",),
            intent_id="incident-1",
        )

        self.assertEqual(grant.subject, "agent-alpha")
        self.assertEqual(grant.intent_id, "incident-1")
        self.assertIn("incident:contain", grant.allowed_actions)


if __name__ == "__main__":
    unittest.main()
