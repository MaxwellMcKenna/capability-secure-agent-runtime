"""
Tests for side-effect microkernel: success, denial, policy, serialization, and edge case.
"""

import os
import json
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from typing import Any, Dict

from agent_environment_lab.ai_native.side_effect_microkernel import (
    SideEffectMicrokernel,
    MicrokernelRequest,
    MicrokernelResult,
    UnsupportedKindError,
)
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.causal_memory_graph import CausalMemoryGraph
from agent_environment_lab.ai_native.constraint_field import ConstraintContext


class TestSideEffectMicrokernel(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        wallet_db = os.path.join(self.tmpdir, "wallet.db")
        ledger_db = os.path.join(self.tmpdir, "ledger.db")
        market_db = os.path.join(self.tmpdir, "market.db")
        rep_db = os.path.join(self.tmpdir, "rep.db")
        peer_db = os.path.join(self.tmpdir, "peer.db")

        self.wallet = CapabilityWallet(wallet_db, signing_key=b"test-key-32-bytes-long!!")
        self.ledger = CausalLedger(ledger_db)
        self.policy_engine = PolicyEngine(db_path=":memory:")
        self.gateway = SideEffectGateway(self.wallet, self.ledger)
        self.market = AgentMarket(market_db)
        self.peer_registry = PeerRegistry(peer_db)
        self.reputation = ReputationLedger(rep_db)
        self.mesh_router = MeshRouter(self.peer_registry, self.reputation, self.market)
        self.memory_graph = CausalMemoryGraph()

        self.microkernel = SideEffectMicrokernel(
            wallet=self.wallet,
            ledger=self.ledger,
            policy_engine=self.policy_engine,
            side_effect_gateway=self.gateway,
            market=self.market,
            mesh_router=self.mesh_router,
            memory_graph=self.memory_graph,
        )

    def tearDown(self):
        try:
            shutil.rmtree(self.tmpdir)
        except Exception:
            pass

    def _issue_grant(self, allowed_actions=None):
        if allowed_actions is None:
            allowed_actions = ["filesystem:exists"]
        return self.wallet.issue_for_intent(
            intent_id="test-intent",
            subject="tester",
            adapter="*",
            allowed_actions=allowed_actions,
            ttl_seconds=3600,
        )

    # ------------------------------------------------------------------
    # Success path: filesystem operation with valid grant
    # ------------------------------------------------------------------
    def test_filesystem_execute_with_valid_grant(self):
        grant = self._issue_grant()
        request = MicrokernelRequest(
            kind="filesystem",
            action="exists",
            params={"path": "."},
            grant_id=grant.grant_id,
            actor_id="tester",
            intent_id="test-intent",
        )
        result = self.microkernel.execute(request)
        self.assertTrue(result.success, f"Expected success but got error: {result.error}")
        self.assertIsNotNone(result.event_id)
        # Check that an event was recorded
        events = self.ledger.replay()
        self.assertTrue(any(e.event_type == "microkernel.filesystem.exists" for e in events),
                        "Expected a microkernel.filesystem.exists event")

    # ------------------------------------------------------------------
    # Denial: missing grant
    # ------------------------------------------------------------------
    def test_filesystem_execute_with_no_grant(self):
        request = MicrokernelRequest(
            kind="filesystem",
            action="exists",
            params={"path": "."},
            grant_id="nonexistent-grant",
            actor_id="tester",
            intent_id="test-intent",
        )
        result = self.microkernel.execute(request)
        self.assertFalse(result.success)
        self.assertIn("Capability denied", result.error or "")
        # No success event should be recorded
        events = self.ledger.replay()
        self.assertFalse(any(e.event_type == "microkernel.filesystem.exists" and e.passed for e in events),
                         "Should not have a passed event for denied action")

    # ------------------------------------------------------------------
    # Policy denial: command blocked by deny-all rule
    # ------------------------------------------------------------------
    def test_command_execute_with_policy_deny(self):
        # Add a deny-all rule for command domain
        self.policy_engine.add_rule(
            domain="command",
            rule_name="deny_all",
            effect="deny",
            config={},
            description="Deny all commands",
        )
        # Grant is required for the gateway but policy will deny first
        grant = self._issue_grant(allowed_actions=["command:execute"])
        request = MicrokernelRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
            grant_id=grant.grant_id,
            actor_id="tester",
            intent_id="test-intent",
        )
        result = self.microkernel.execute(request)
        self.assertFalse(result.success)
        self.assertIn("Policy denied", result.error or "")
        self.assertIsNotNone(result.policy_decision)

    # ------------------------------------------------------------------
    # Market: create listing with allow-all policy
    # ------------------------------------------------------------------
    def test_market_create_listing_with_policy_allow(self):
        # Add allow-all rule for market domain
        self.policy_engine.add_rule(
            domain="market",
            rule_name="allow_all",
            effect="allow",
            config={},
            description="Allow all market actions",
        )
        request = MicrokernelRequest(
            kind="market",
            action="create_listing",
            params={
                "seller_id": "alice",
                "affordance_name": "test_service",
                "description": "a test",
                "price": 10.0,
                "currency": "FCT",
            },
            actor_id="alice",
        )
        result = self.microkernel.execute(request)
        self.assertTrue(result.success)
        self.assertIn("listing_id", result.data)
        # Verify listing exists in market
        listing = self.market.get_listing(result.data["listing_id"])
        self.assertIsNotNone(listing)
        self.assertEqual(listing.affordance_name, "test_service")

    # ------------------------------------------------------------------
    # Mesh: routing with matching peer
    # ------------------------------------------------------------------
    def test_mesh_route(self):
        # Setup a peer with required capability
        card = create_card(
            agent_id="peer-1",
            display_name="Peer 1",
            endpoint="http://peer1",
            capabilities=["compute"],
        )
        self.peer_registry.publish_card(card)

        # Setup reputation for peer
        self.reputation.record("peer-1", "test", 10.0)

        # Setup a market listing for the peer's capability (optional but helps mesh router)
        self.market.create_listing(
            seller_id="peer-1",
            affordance_name="compute",
            required_capabilities=["compute"],
            price=5.0,
        )

        # Add allow-all policy for mesh
        self.policy_engine.add_rule(
            domain="mesh",
            rule_name="allow_all",
            effect="allow",
            config={},
            description="Allow all mesh routes",
        )
        request = MicrokernelRequest(
            kind="mesh",
            action="route",
            params={
                "required_capability": "compute",
            },
            actor_id="alice",
        )
        result = self.microkernel.execute(request)
        self.assertTrue(result.success)
        self.assertTrue(result.data["accepted"])
        self.assertEqual(result.data["candidate"]["agent_id"], "peer-1")

    # ------------------------------------------------------------------
    # Memory: add node
    # ------------------------------------------------------------------
    def test_memory_add_node(self):
        # Add allow-all policy for memory domain
        self.policy_engine.add_rule(
            domain="memory",
            rule_name="allow_all",
            effect="allow",
            config={},
            description="Allow all memory actions",
        )
        request = MicrokernelRequest(
            kind="memory",
            action="add_node",
            params={
                "node_type": "observation",
                "label": "test observation",
                "content": {"value": 42},
                "provenance_source": "test",
                "provenance_event_id": "ev-001",
            },
            actor_id="tester",
            authority_ref="ai://intent/test",
        )
        result = self.microkernel.execute(request)
        self.assertTrue(result.success)
        node_id = result.data["node_id"]
        self.assertIsNotNone(self.memory_graph.get_node(node_id))

    # ------------------------------------------------------------------
    # Serialization: MicrokernelRequest round-trip
    # ------------------------------------------------------------------
    def test_request_serialization(self):
        req = MicrokernelRequest(
            kind="filesystem",
            action="read",
            params={"path": "/tmp/test"},
            grant_id="grant-1",
            actor_id="actor-1",
        )
        data = req.to_dict()
        restored = MicrokernelRequest.from_dict(data)
        self.assertEqual(restored.kind, req.kind)
        self.assertEqual(restored.action, req.action)
        self.assertEqual(restored.params, req.params)
        self.assertEqual(restored.grant_id, req.grant_id)
        self.assertEqual(restored.actor_id, req.actor_id)

    # ------------------------------------------------------------------
    # Edge case: unsupported kind raises error
    # ------------------------------------------------------------------
    def test_unsupported_kind(self):
        request = MicrokernelRequest(
            kind="bogus",
            action="do_something",
            params={},
        )
        with self.assertRaises(UnsupportedKindError):
            self.microkernel.execute(request)

    # ------------------------------------------------------------------
    # Check without execution
    # ------------------------------------------------------------------
    def test_check_allowed(self):
        grant = self._issue_grant()
        request = MicrokernelRequest(
            kind="filesystem",
            action="exists",
            params={"path": "."},
            grant_id=grant.grant_id,
            actor_id="tester",
        )
        result = self.microkernel.check(request)
        self.assertTrue(result.success)

    def test_check_denied(self):
        request = MicrokernelRequest(
            kind="filesystem",
            action="exists",
            params={"path": "."},
            grant_id="nonexistent-grant",
            actor_id="tester",
        )
        result = self.microkernel.check(request)
        self.assertFalse(result.success)


if __name__ == "__main__":
    unittest.main()
