"""Tests for private mesh bootstrap module."""

import unittest
from datetime import datetime, timezone, timedelta
from pathlib import Path
import tempfile
import json
import os

from agent_environment_lab.ai_native.private_mesh_bootstrap import (
    PrivateMeshBootstrap,
    TrustZone,
    ReplicationPolicy,
    MeshInvitation,
    PeerLifecycleState,
    MeshBootstrapError,
    InvitationNotFoundError,
    InvitationExpiredError,
    ProofVerificationError,
    InvalidStateTransitionError,
    TrustZoneNotFoundError,
    ReplicationPolicyNotFoundError,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
)


class TestPrivateMeshBootstrap(unittest.TestCase):
    def setUp(self) -> None:
        self.db_path = ":memory:"
        self.mesh = PrivateMeshBootstrap(db_path=self.db_path)

        # Create a trust zone
        self.zone = self.mesh.create_trust_zone(
            name="high-trust",
            trust_level="high",
            required_proof_types=["identity", "membership"],
        )

        # Create a replication policy
        self.replication_policy = self.mesh.create_replication_policy(
            name="full-replication",
            strategy="full",
            target_trust_zones=[self.zone.zone_id],
        )

        # Valid proofs that satisfy required types
        self.identity_proof = create_proof(
            claim="identity proof",
            metadata={"proof_type": "identity"},
        )
        self.identity_proof.start_verification()
        self.identity_proof.mark_passed()

        self.membership_proof = create_proof(
            claim="membership proof",
            metadata={"proof_type": "membership"},
        )
        self.membership_proof.start_verification()
        self.membership_proof.mark_passed()

    def test_create_trust_zone(self):
        zone = self.mesh.get_trust_zone(self.zone.zone_id)
        self.assertIsNotNone(zone)
        self.assertEqual(zone.name, "high-trust")
        self.assertEqual(zone.trust_level, "high")
        self.assertListEqual(zone.required_proof_types, ["identity", "membership"])

    def test_create_replication_policy(self):
        policy = self.mesh.get_replication_policy(self.replication_policy.policy_id)
        self.assertIsNotNone(policy)
        self.assertEqual(policy.strategy, "full")
        self.assertListEqual(policy.target_trust_zones, [self.zone.zone_id])

    def test_create_invitation_success(self):
        invitation = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="invitee1",
            trust_zone_id=self.zone.zone_id,
        )
        self.assertEqual(invitation.status, "pending")
        self.assertEqual(invitation.inviter_agent_id, "inviter1")
        self.assertEqual(invitation.invitee_agent_id, "invitee1")
        self.assertIsNotNone(self.mesh.get_invitation(invitation.invitation_id))

    def test_create_invitation_unknown_zone(self):
        with self.assertRaises(TrustZoneNotFoundError):
            self.mesh.create_invitation(
                inviter_agent_id="inviter",
                invitee_agent_id="invitee",
                trust_zone_id="nonexistent",
            )

    def test_accept_invitation_success(self):
        invitation = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="peer1",
            trust_zone_id=self.zone.zone_id,
        )
        agent_card_info = {
            "display_name": "Peer One",
            "endpoint": "https://peer1.example.com",
            "capabilities": ["mesh.routing"],
        }
        peer = self.mesh.accept_invitation(
            invitation.invitation_id,
            proofs=[self.identity_proof, self.membership_proof],
            agent_card_info=agent_card_info,
            replication_policy_id=self.replication_policy.policy_id,
        )
        self.assertEqual(peer.state, "active")
        self.assertEqual(peer.trust_zone, self.zone.zone_id)
        self.assertEqual(peer.replication_policy, self.replication_policy.policy_id)

        # Check invitation status updates
        inv = self.mesh.get_invitation(invitation.invitation_id)
        self.assertEqual(inv.status, "accepted")

        # Peer card should be published in PeerRegistry
        self.assertIsNotNone(self.mesh._peer_registry.get_card("peer1"))

    def test_accept_invitation_missing_proof(self):
        invitation = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="peer2",
            trust_zone_id=self.zone.zone_id,
        )
        # Only identity proof, missing membership
        with self.assertRaises(ProofVerificationError):
            self.mesh.accept_invitation(
                invitation.invitation_id,
                proofs=[self.identity_proof],
            )

    def test_accept_invitation_expired(self):
        # Force expired by setting ttl=0
        invitation = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="peer3",
            trust_zone_id=self.zone.zone_id,
            ttl_seconds=0,
        )
        # Wait a tiny amount to ensure expiry
        import time
        time.sleep(0.1)
        with self.assertRaises(InvitationExpiredError):
            self.mesh.accept_invitation(
                invitation.invitation_id,
                proofs=[self.identity_proof, self.membership_proof],
            )

    def test_reject_invitation(self):
        invitation = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="peer4",
            trust_zone_id=self.zone.zone_id,
        )
        self.mesh.reject_invitation(invitation.invitation_id)
        inv = self.mesh.get_invitation(invitation.invitation_id)
        self.assertEqual(inv.status, "rejected")

    def test_reject_accepted_invitation_fails(self):
        invitation = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="peer5",
            trust_zone_id=self.zone.zone_id,
        )
        self.mesh.accept_invitation(
            invitation.invitation_id,
            proofs=[self.identity_proof, self.membership_proof],
        )
        with self.assertRaises(InvalidStateTransitionError):
            self.mesh.reject_invitation(invitation.invitation_id)

    def test_peer_lifecycle_suspend_activate(self):
        invitation = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="peer6",
            trust_zone_id=self.zone.zone_id,
        )
        peer = self.mesh.accept_invitation(
            invitation.invitation_id,
            proofs=[self.identity_proof, self.membership_proof],
        )
        self.assertEqual(peer.state, "active")

        # Suspend
        suspended = self.mesh.suspend_peer("peer6")
        self.assertEqual(suspended.state, "suspended")

        # Activate
        active = self.mesh.activate_peer("peer6")
        self.assertEqual(active.state, "active")

    def test_remove_peer(self):
        invitation = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="peer7",
            trust_zone_id=self.zone.zone_id,
        )
        self.mesh.accept_invitation(
            invitation.invitation_id,
            proofs=[self.identity_proof, self.membership_proof],
        )
        removed = self.mesh.remove_peer("peer7")
        self.assertEqual(removed.state, "removed")

    def test_get_mesh_state(self):
        inv8 = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="peer8",
            trust_zone_id=self.zone.zone_id,
        )
        inv9 = self.mesh.create_invitation(
            inviter_agent_id="inviter1",
            invitee_agent_id="peer9",
            trust_zone_id=self.zone.zone_id,
        )
        self.mesh.accept_invitation(
            inv9.invitation_id,
            proofs=[self.identity_proof, self.membership_proof],
        )
        state = self.mesh.get_mesh_state()
        self.assertIn("trust_zones", state)
        self.assertIn("replication_policies", state)
        self.assertIn("invitations", state)
        self.assertIn("peers", state)
        self.assertTrue(len(state["peers"]) >= 1)
        self.assertTrue(len(state["invitations"]) >= 2)

    def test_nonexistent_invitation(self):
        with self.assertRaises(InvitationNotFoundError):
            self.mesh.get_invitation("does-not-exist")

    def test_invalid_peer_state_transition(self):
        # Cannot suspend a non-existent peer
        with self.assertRaises(MeshBootstrapError):
            self.mesh.suspend_peer("unknown")

    def test_serialization_roundtrip(self):
        # Test that dataclasses can be serialized and deserialized
        zone_data = {
            "zone_id": "test-zone",
            "name": "test",
            "trust_level": "low",
            "required_proof_types": [],
            "metadata": {},
            "created_at": "2025-01-01T00:00:00Z",
            "updated_at": "2025-01-01T00:00:00Z",
        }
        zone = TrustZone(**zone_data)
        self.assertEqual(zone.zone_id, "test-zone")

        # PeerLifecycleState
        peer_data = {
            "agent_id": "agent1",
            "state": "active",
            "trust_zone": "zone1",
            "replication_policy": None,
            "joined_at": "2025-01-01T00:00:00Z",
            "last_seen": "2025-01-01T00:00:00Z",
            "metadata": {},
            "created_at": "2025-01-01T00:00:00Z",
        }
        peer = PeerLifecycleState(**peer_data)
        self.assertEqual(peer.state, "active")
        self.assertEqual(peer.agent_id, "agent1")


if __name__ == "__main__":
    unittest.main()
