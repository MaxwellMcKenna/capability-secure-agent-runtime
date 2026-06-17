"""
Tests for zero-trust mesh enforcement.

Exercises success, denial/failure for each required field, serialization,
and one edge case.
"""

import unittest

from agent_environment_lab.ai_native.zero_trust_mesh_enforcement import (
    ZeroTrustMeshEnforcement,
    ZeroTrustAction,
    MissingIdentityError,
    MissingTrustDomainError,
    MissingNonceError,
    InvalidProofError,
    MissingCapabilityError,
    CapabilityError,
    PolicyDeniedError,
    build_action_envelope_body,
)
from agent_environment_lab.ai_native.protocol_envelope import create_envelope, sign_envelope
from agent_environment_lab.ai_native.peer_discovery import (
    PeerRegistry,
    create_card,
)
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet


# Use a well-known test secret so signing and verification are guaranteed to match.
TEST_SECRET = b"zero-trust-mesh-test-secret-32b!"
SENDER_ID = "agent-sender"
RECIPIENT_ID = "agent-recipient"


def make_envelope(
    sender_id: str = SENDER_ID,
    recipient_id: str = RECIPIENT_ID,
    nonce: str = "nonce-1",
    body: dict | None = None,
    secret: bytes = TEST_SECRET,
):
    """Create a signed envelope for testing."""
    if body is None:
        body = build_action_envelope_body(
            action_type="mesh.ping",
            params={"key": "value"},
            grant_id="grant-123",
        )
    env = create_envelope(
        protocol="agent_port",
        message_type="mesh.ping",
        sender_ref=f"ai://agent/{sender_id}",
        recipient_ref=f"ai://agent/{recipient_id}",
        body=body,
        nonce=nonce,
    )
    return sign_envelope(env, secret)


class TestZeroTrustMeshEnforcement(unittest.TestCase):

    def setUp(self):
        # Shared components – use the same test secret everywhere.
        self.peer_registry = PeerRegistry(":memory:", secret=TEST_SECRET)
        self.wallet = CapabilityWallet(":memory:", signing_key=b"wallet-key--32-bytes-long!!")
        self.policy_engine = PolicyEngine(db_path=":memory:")
        self.secrets = {
            SENDER_ID: TEST_SECRET,
            RECIPIENT_ID: TEST_SECRET,
        }
        self.enforcer = ZeroTrustMeshEnforcement(
            self.peer_registry, self.wallet, self.policy_engine, self.secrets
        )

        # Register sender and recipient cards using the same test secret.
        self.sender_card = create_card(
            SENDER_ID, "Sender", "http://sender",
            public_metadata={"trust_domain": "trusted-zone"},
            secret=TEST_SECRET,
        )
        self.peer_registry.publish_card(self.sender_card)
        self.peer_registry.publish_card(
            create_card(RECIPIENT_ID, "Recipient", "http://recipient", secret=TEST_SECRET)
        )

        # Issue an active grant for the sender
        self.active_grant = self.wallet.issue_for_intent(
            intent_id="int-1",
            subject="agent-sender",
            adapter="*",
            allowed_actions=["mesh:*"],
            ttl_seconds=3600,
        )
        # Setup an allow-all policy for mesh domain to pass policy
        self.policy_engine.add_rule(
            domain="mesh", rule_name="allow_all", effect="allow", config={}
        )

    # ------------------------------------------------------------------
    # Success
    # ------------------------------------------------------------------

    def test_all_valid_success(self):
        body = build_action_envelope_body(
            action_type="mesh.ping",
            params={"key": "value"},
            grant_id=self.active_grant.grant_id,
        )
        envelope = make_envelope(body=body, nonce="ok-nonce")
        action = self.enforcer.validate(envelope)
        self.assertIsInstance(action, ZeroTrustAction)
        self.assertEqual(action.trust_domain, "trusted-zone")
        self.assertEqual(action.sender_id, SENDER_ID)
        self.assertEqual(action.recipient_id, RECIPIENT_ID)
        self.assertEqual(action.capability_grant_id, self.active_grant.grant_id)
        self.assertTrue(action.policy_allowed)

    # ------------------------------------------------------------------
    # Denial cases
    # ------------------------------------------------------------------

    def test_missing_trust_domain(self):
        # Remove trust_domain from sender card
        card_no_td = create_card(
            "agent-no-td", "NoTD", "http://notd",
            public_metadata={},
            secret=TEST_SECRET,
        )
        self.peer_registry.publish_card(card_no_td)
        env = make_envelope(sender_id="agent-no-td")
        with self.assertRaises(MissingTrustDomainError):
            self.enforcer.validate(env)

    def test_missing_nonce(self):
        env = make_envelope(nonce="")  # empty nonce
        with self.assertRaises(MissingNonceError):
            self.enforcer.validate(env)

    def test_invalid_signature(self):
        env = make_envelope(secret=b"wrong-secret-32-bytes-long-for-test!!")
        with self.assertRaises(InvalidProofError):
            self.enforcer.validate(env)

    def test_missing_grant_id_in_body(self):
        env = make_envelope(body={"action_type": "mesh.ping", "params": {}})
        with self.assertRaises(MissingCapabilityError):
            self.enforcer.validate(env)

    def test_inactive_grant(self):
        # Revoke the grant
        self.wallet.revoke(self.active_grant.grant_id, reason="test")
        body = build_action_envelope_body("mesh.ping", {}, self.active_grant.grant_id)
        env = make_envelope(body=body)
        with self.assertRaises(CapabilityError):
            self.enforcer.validate(env)

    def test_nonexistent_grant(self):
        body = build_action_envelope_body("mesh.ping", {}, "nonexistent")
        env = make_envelope(body=body)
        with self.assertRaises(CapabilityError):
            self.enforcer.validate(env)

    def test_policy_denied(self):
        # Add a deny-all rule
        self.policy_engine.add_rule(
            domain="mesh", rule_name="deny_all", effect="deny", config={}
        )
        body = build_action_envelope_body("mesh.ping", {}, self.active_grant.grant_id)
        env = make_envelope(body=body)
        with self.assertRaises(PolicyDeniedError):
            self.enforcer.validate(env)

    def test_missing_sender_card(self):
        # Remove sender card
        env = make_envelope(sender_id="agent-ghost")
        with self.assertRaises(MissingIdentityError):
            self.enforcer.validate(env)

    def test_invalid_sender_ref(self):
        # Invalid ref
        env = create_envelope(
            protocol="agent_port",
            message_type="mesh.ping",
            sender_ref="ai://bogus/not-agent",
            recipient_ref=f"ai://agent/{RECIPIENT_ID}",
            body=build_action_envelope_body("mesh.ping", {}, self.active_grant.grant_id),
            nonce="ok-nonce",
        )
        env = sign_envelope(env, TEST_SECRET)
        with self.assertRaises(MissingIdentityError):
            self.enforcer.validate(env)

    # ------------------------------------------------------------------
    # Serialization (ZeroTrustAction to dict)
    # ------------------------------------------------------------------

    def test_action_to_dict(self):
        body = build_action_envelope_body("mesh.ping", {}, self.active_grant.grant_id)
        env = make_envelope(body=body, nonce="test-nonce")
        action = self.enforcer.validate(env)
        d = action.to_dict()
        self.assertEqual(d["sender_id"], SENDER_ID)
        self.assertEqual(d["trust_domain"], "trusted-zone")
        self.assertEqual(d["capability_grant_id"], self.active_grant.grant_id)
        self.assertEqual(d["envelope_nonce"], "test-nonce")

    # ------------------------------------------------------------------
    # Edge case: empty public_metadata (no trust_domain key)
    # ------------------------------------------------------------------

    def test_public_metadata_without_trust_domain_key(self):
        card = create_card(
            "agent-meta", "Meta", "http://meta",
            public_metadata={"other": "data"},
            secret=TEST_SECRET,
        )
        self.peer_registry.publish_card(card)
        env = make_envelope(sender_id="agent-meta")
        with self.assertRaises(MissingTrustDomainError):
            self.enforcer.validate(env)


if __name__ == "__main__":
    unittest.main()
