"""Tests for multi_peer_mesh_simulator."""

import json
import unittest

from agent_environment_lab.ai_native.multi_peer_mesh_simulator import (
    MultiPeerMeshSimulator,
    PeerConfig,
    PeerState,
    TransitionRecord,
    DuplicatePeerError,
    UnknownPeerError,
    InvalidProofError,
    InsufficientCapabilityError,
    RoutingFailedError,
)
from agent_environment_lab.ai_native.resource_allocator import ResourceBudget


class TestMultiPeerMeshSimulator(unittest.TestCase):
    def setUp(self):
        self.sim = MultiPeerMeshSimulator()
        self.alice_cfg = PeerConfig(
            peer_id="alice",
            display_name="Alice",
            trust_domain="domain-a",
            initial_capabilities=["read", "write", "delegate"],
        )
        self.bob_cfg = PeerConfig(
            peer_id="bob",
            display_name="Bob",
            trust_domain="domain-a",
            initial_capabilities=["read"],
        )

    def test_create_peer_success(self):
        state = self.sim.create_peer(self.alice_cfg)
        self.assertEqual(state.peer_id, "alice")
        self.assertEqual(state.trust_domain, "domain-a")
        self.assertIn("read", state.capabilities)
        self.assertEqual(state.status, "active")
        transitions = self.sim.get_transitions()
        self.assertEqual(len(transitions), 1)
        self.assertEqual(transitions[0].transition_type, "create")

    def test_create_duplicate_fails(self):
        self.sim.create_peer(self.alice_cfg)
        with self.assertRaises(DuplicatePeerError):
            self.sim.create_peer(self.alice_cfg)

    def test_sign_then_verify(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        proof = self.sim.sign_action("alice", "delegate", "read", "bob")
        self.assertTrue(self.sim.verify_action("alice", proof, "delegate", "read", "bob"))

    def test_verify_rejects_wrong_action(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        proof = self.sim.sign_action("alice", "delegate", "read", "bob")
        self.assertFalse(self.sim.verify_action("alice", proof, "revoke", "read", "bob"))

    def test_verify_rejects_wrong_peer(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        proof = self.sim.sign_action("alice", "delegate", "read", "bob")
        self.assertFalse(self.sim.verify_action("bob", proof, "delegate", "read", "bob"))

    def test_delegate_success(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        proof = self.sim.sign_action("alice", "delegate", "read", "bob")
        record = self.sim.delegate_capability("alice", "bob", "read", proof)
        self.assertEqual(record.transition_type, "delegate")
        bob_state = self.sim.get_peer("bob")
        self.assertIn("read", bob_state.capabilities)
        alice_state = self.sim.get_peer("alice")
        self.assertIn("read", alice_state.capabilities)

    def test_delegate_denied_invalid_proof(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        with self.assertRaises(InvalidProofError):
            self.sim.delegate_capability("alice", "bob", "read", "bad-proof")

    def test_delegate_denied_missing_capability(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        proof = self.sim.sign_action("alice", "delegate", "admin", "bob")
        with self.assertRaises(InsufficientCapabilityError):
            self.sim.delegate_capability("alice", "bob", "admin", proof)

    def test_revoke_success(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        proof_del = self.sim.sign_action("alice", "delegate", "read", "bob")
        self.sim.delegate_capability("alice", "bob", "read", proof_del)
        self.assertIn("read", self.sim.get_peer("bob").capabilities)
        proof_rev = self.sim.sign_action("alice", "revoke", "read", "bob")
        record = self.sim.revoke_capability("alice", "bob", "read", proof_rev)
        self.assertEqual(record.transition_type, "revoke")
        self.assertNotIn("read", self.sim.get_peer("bob").capabilities)

    def test_revoke_non_existent_capability(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        proof = self.sim.sign_action("alice", "revoke", "admin", "bob")
        record = self.sim.revoke_capability("alice", "bob", "admin", proof)
        self.assertFalse(record.details["was_present"])

    def test_route_success(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        proof = self.sim.sign_action("alice", "route", "read", "*")
        record = self.sim.route_request("read", "domain-a", "alice", proof)
        self.assertEqual(record.transition_type, "route")
        self.assertIn(record.details["selected_peer"], ("alice", "bob"))

    def test_route_unreachable_peer(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        self.sim.mark_unreachable("alice")
        proof = self.sim.sign_action("alice", "route", "read", "*")
        record = self.sim.route_request("read", "domain-a", "alice", proof)
        self.assertEqual(record.details["selected_peer"], "bob")

    def test_route_no_peer_found(self):
        self.sim.create_peer(self.alice_cfg)
        proof = self.sim.sign_action("alice", "route", "admin", "*")
        with self.assertRaises(RoutingFailedError):
            self.sim.route_request("admin", "domain-a", "alice", proof)

    def test_route_denied_invalid_proof(self):
        self.sim.create_peer(self.alice_cfg)
        with self.assertRaises(InvalidProofError):
            self.sim.route_request("read", "domain-a", "alice", "bad-proof")

    def test_route_denied_wrong_trust_domain(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        proof = self.sim.sign_action("alice", "route", "read", "*")
        with self.assertRaises(RoutingFailedError):
            self.sim.route_request("read", "domain-b", "alice", proof)

    def test_reconcile_basic(self):
        self.sim.create_peer(self.alice_cfg)
        self.sim.create_peer(self.bob_cfg)
        events = [
            {
                "event_id": "ev-1",
                "event_type": "test",
                "actor_id": "alice",
                "object_ref": "ai://capsule/1",
                "causal_parents": [],
                "state_snapshot": {"x": 0},
                "timestamp": "2025-01-01T00:00:00Z",
            }
        ]
        result = self.sim.reconcile(["alice", "bob"], events)
        self.assertTrue(result.accepted_events)

    def test_transition_roundtrip(self):
        rec = TransitionRecord(
            transition_id="t1",
            transition_type="delegate",
            timestamp="now",
            details={"a": 1},
            proof="proof-hex",
        )
        data = rec.to_dict()
        rec2 = TransitionRecord.from_dict(data)
        self.assertEqual(rec2.transition_id, rec.transition_id)
        self.assertEqual(rec2.transition_type, rec.transition_type)
        self.assertEqual(rec2.proof, rec.proof)

    def test_peer_state_roundtrip(self):
        ps = PeerState(
            peer_id="p1",
            display_name="P1",
            trust_domain="td",
            capabilities={"c1", "c2"},
            status="active",
            public_key_hex="abcdef",
            created_at="when",
            metadata={"m": 1},
        )
        data = ps.to_dict()
        ps2 = PeerState.from_dict(data)
        self.assertEqual(ps2.peer_id, ps.peer_id)
        self.assertEqual(ps2.capabilities, ps.capabilities)

    def test_get_unknown_peer(self):
        with self.assertRaises(UnknownPeerError):
            self.sim.get_peer("nobody")

    def test_resource_allocator_access(self):
        self.sim.create_peer(self.alice_cfg)
        alloc = self.sim.get_resource_allocator("alice")
        self.assertIsNotNone(alloc)
        alloc.set_budget("alice", "money_credits", 100.0, "credits")
        usage = alloc.get_usage("alice", "money_credits")
        self.assertEqual(usage.budget_limit, 100.0)

    def test_capsule_store_access(self):
        self.sim.create_peer(self.alice_cfg)
        store = self.sim.get_capsule_store("alice")
        self.assertIsNotNone(store)
        capsule = store.create_capsule(
            owner="alice",
            title="test",
            artifacts={},
            entities={},
            beliefs={},
            provenance={},
            metadata={},
        )
        self.assertIsNotNone(capsule.capsule_id)
