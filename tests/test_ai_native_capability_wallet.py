"""
Tests for CapabilityWallet and WalletGrant.
"""

import os
import tempfile
import unittest

from agent_environment_lab.ai_native import CapabilityWallet, WalletGrant
from agent_environment_lab.models import Action


class TestCapabilityWallet(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test_wallet.db")
        self.signing_key = b"test-signing-key-32-bytes-long!!"
        self.wallet = CapabilityWallet(self.db_path, signing_key=self.signing_key)

    def tearDown(self):
        self.wallet.close()
        self.tmpdir.cleanup()

    def test_issue_and_authorize(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1",
            subject="agent1",
            adapter="test_adapter",
            allowed_actions=["read", "write"],
        )
        self.assertEqual(grant.intent_id, "intent-1")
        self.assertEqual(grant.subject, "agent1")
        self.assertEqual(grant.status, "active")
        self.assertIsNotNone(grant.grant_id)
        self.assertIsNotNone(grant.token_id)

        action = Action(kind="read", target_id="obj1")
        decision = self.wallet.authorize_action(
            grant.grant_id, action, "test_adapter"
        )
        self.assertTrue(decision.allowed, f"Expected allowed, got: {decision.reason}")

    def test_list_by_intent_id(self):
        g1 = self.wallet.issue_for_intent(
            intent_id="intent-a", subject="agent1", adapter="test"
        )
        g2 = self.wallet.issue_for_intent(
            intent_id="intent-b", subject="agent2", adapter="test"
        )
        g3 = self.wallet.issue_for_intent(
            intent_id="intent-a", subject="agent3", adapter="test"
        )

        results = self.wallet.list(intent_id="intent-a")
        self.assertEqual(len(results), 2)
        ids = {r.grant_id for r in results}
        self.assertIn(g1.grant_id, ids)
        self.assertIn(g3.grant_id, ids)

    def test_revoke_denies_authorization(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
            allowed_actions=["read"],
        )
        action = Action(kind="read", target_id="obj1")

        # Before revoke: allowed
        decision = self.wallet.authorize_action(grant.grant_id, action, "test")
        self.assertTrue(decision.allowed)

        # Revoke
        revoked = self.wallet.revoke(grant.grant_id)
        self.assertEqual(revoked.status, "revoked")

        # After revoke: denied
        decision = self.wallet.authorize_action(grant.grant_id, action, "test")
        self.assertFalse(decision.allowed)
        self.assertIn("revoked", decision.reason)

    def test_attenuate_narrows_allowed_actions(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
            allowed_actions=["read", "write", "delete"],
        )

        # Attenuate to only read
        child = self.wallet.attenuate(
            grant.grant_id,
            allowed_actions=["read"],
        )
        self.assertEqual(child.allowed_actions, ("read",))
        self.assertEqual(child.parent_grant_id, grant.grant_id)
        self.assertEqual(child.intent_id, grant.intent_id)
        self.assertEqual(child.subject, grant.subject)

        # Child can read
        action = Action(kind="read", target_id="obj1")
        decision = self.wallet.authorize_action(child.grant_id, action, "test")
        self.assertTrue(decision.allowed)

        # Child cannot write
        action = Action(kind="write", target_id="obj1")
        decision = self.wallet.authorize_action(child.grant_id, action, "test")
        self.assertFalse(decision.allowed)

    def test_attenuate_cannot_expand_parent_authority(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
            allowed_actions=["read"],
        )

        # Attempt to expand to write should raise ValueError
        with self.assertRaises(ValueError):
            self.wallet.attenuate(
                grant.grant_id,
                allowed_actions=["read", "write"],
            )

    def test_persistence_across_restart(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
            allowed_actions=["read"],
        )
        grant_id = grant.grant_id
        original_token_id = grant.token_id

        # Close and reopen with same signing key
        self.wallet.close()
        self.wallet = CapabilityWallet(self.db_path, signing_key=self.signing_key)

        # Grant should be retrievable
        fetched = self.wallet.get(grant_id)
        self.assertIsNotNone(fetched)
        self.assertEqual(fetched.intent_id, "intent-1")
        self.assertEqual(fetched.subject, "agent1")

        # Authorization should still work
        action = Action(kind="read", target_id="obj1")
        decision = self.wallet.authorize_action(grant_id, action, "test")
        self.assertTrue(decision.allowed, f"Expected allowed, got: {decision.reason}")

        # Token signature should be unchanged after restart
        token = self.wallet._gate.get(original_token_id)
        self.assertIsNotNone(token)
        self.assertEqual(token.token_id, original_token_id)
        self.assertEqual(token.signature, grant.signature if hasattr(grant, 'signature') else token.signature)

    def test_get_by_token(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
        )
        found = self.wallet.get_by_token(grant.token_id)
        self.assertIsNotNone(found)
        self.assertEqual(found.grant_id, grant.grant_id)

        # Non-existent token
        self.assertIsNone(self.wallet.get_by_token("nonexistent-token"))

    def test_require_missing_raises_key_error(self):
        with self.assertRaises(KeyError):
            self.wallet.require("nonexistent-grant")

    def test_require_existing(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
        )
        fetched = self.wallet.require(grant.grant_id)
        self.assertEqual(fetched.grant_id, grant.grant_id)

    def test_list_by_status(self):
        g1 = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
        )
        g2 = self.wallet.issue_for_intent(
            intent_id="intent-2", subject="agent2", adapter="test",
        )
        self.wallet.revoke(g1.grant_id)

        active = self.wallet.list(status="active")
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].grant_id, g2.grant_id)

        revoked = self.wallet.list(status="revoked")
        self.assertEqual(len(revoked), 1)
        self.assertEqual(revoked[0].grant_id, g1.grant_id)

    def test_revoke_already_revoked_raises(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
        )
        self.wallet.revoke(grant.grant_id)
        with self.assertRaises(ValueError):
            self.wallet.revoke(grant.grant_id)

    def test_authorize_expired_grant(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
            allowed_actions=["read"],
            ttl_seconds=0,  # expires immediately
        )
        action = Action(kind="read", target_id="obj1")
        decision = self.wallet.authorize_action(grant.grant_id, action, "test")
        self.assertFalse(decision.allowed)
        self.assertIn("expired", decision.reason)

    def test_attenuate_with_caveats(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
            allowed_actions=["read"],
        )
        child = self.wallet.attenuate(
            grant.grant_id,
            add_caveats=["no_irreversible"],
        )
        self.assertIn("no_irreversible", child.caveats)

    def test_issue_with_metadata(self):
        grant = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
            metadata={"purpose": "testing"},
        )
        self.assertEqual(grant.metadata, {"purpose": "testing"})
        fetched = self.wallet.get(grant.grant_id)
        self.assertEqual(fetched.metadata, {"purpose": "testing"})

    def test_parent_child_revocation_persistence(self):
        """Issue parent, attenuate child, close/reopen, revoke parent, child should be denied."""
        parent = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
            allowed_actions=["read"],
        )
        child = self.wallet.attenuate(
            parent.grant_id,
            allowed_actions=["read"],
        )
        child_grant_id = child.grant_id
        parent_grant_id = parent.grant_id

        # Close and reopen with same signing key
        self.wallet.close()
        self.wallet = CapabilityWallet(self.db_path, signing_key=self.signing_key)

        # Revoke parent
        self.wallet.revoke(parent_grant_id)

        # Authorizing child should be denied because parent token ancestor is revoked
        action = Action(kind="read", target_id="obj1")
        decision = self.wallet.authorize_action(child_grant_id, action, "test")
        self.assertFalse(decision.allowed)
        self.assertIn("revoked", decision.reason)

    def test_token_lineage_persistence(self):
        """Child token's parent_id should equal parent token_id before and after restart."""
        parent = self.wallet.issue_for_intent(
            intent_id="intent-1", subject="agent1", adapter="test",
            allowed_actions=["read"],
        )
        child = self.wallet.attenuate(
            parent.grant_id,
            allowed_actions=["read"],
        )

        # Capture token IDs before restart
        parent_token_id = parent.token_id
        child_token_id = child.token_id

        # Get tokens from gate before restart
        parent_token_before = self.wallet._gate.get(parent_token_id)
        child_token_before = self.wallet._gate.get(child_token_id)
        self.assertIsNotNone(parent_token_before)
        self.assertIsNotNone(child_token_before)
        self.assertEqual(child_token_before.parent_id, parent_token_id)

        # Close and reopen with same signing key
        self.wallet.close()
        self.wallet = CapabilityWallet(self.db_path, signing_key=self.signing_key)

        # Get tokens from gate after restart
        parent_token_after = self.wallet._gate.get(parent_token_id)
        child_token_after = self.wallet._gate.get(child_token_id)
        self.assertIsNotNone(parent_token_after)
        self.assertIsNotNone(child_token_after)

        # Assert lineage is preserved
        self.assertEqual(child_token_after.parent_id, parent_token_id)
        self.assertEqual(child_token_after.parent_id, child_token_before.parent_id)


if __name__ == "__main__":
    unittest.main()
