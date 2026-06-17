"""
Tests for AgentAddressAndRouteBook.
"""
import json
import os
import sqlite3
import tempfile
from typing import List
from unittest import TestCase

from agent_environment_lab.ai_native.agent_address_and_route_book import (
    AgentAddressEntry,
    AgentAddressAndRouteBook,
    AgentNotFoundError,
    DuplicateAgentError,
    InvalidAgentStateTransitionError,
    PermissionDeniedError,
    RouteBookEntry,
)


class TestAgentAddressAndRouteBook(TestCase):
    def setUp(self):
        # Use a temporary file so we can test persistence across close/open
        self.tmpfile = tempfile.NamedTemporaryFile(delete=False)
        self.db_path = self.tmpfile.name
        self.book = AgentAddressAndRouteBook(db_path=self.db_path)

    def tearDown(self):
        self.book.close()
        os.unlink(self.db_path)

    # ----------------------------------------------------------------
    # Registration and basic CRUD
    # ----------------------------------------------------------------

    def test_register_and_get_agent(self):
        entry = self.book.register_agent(
            agent_id="alice",
            display_name="Alice",
            capabilities=["nlp", "codegen"],
            trust_zone="internal",
            proof_requirements=[{"type": "identity"}],
            availability=0.9,
            endpoint="http://alice.local:8080",
        )
        self.assertEqual(entry.status, "REGISTERED")
        self.assertIsNotNone(entry.created_at)

        # Get by ID
        got = self.book.get_agent("alice")
        self.assertEqual(got.display_name, "Alice")
        self.assertIn("nlp", got.capabilities)
        self.assertEqual(got.trust_zone, "internal")
        self.assertEqual(got.availability, 0.9)
        self.assertEqual(got.endpoint, "http://alice.local:8080")

    def test_register_duplicate_raises(self):
        self.book.register_agent("alice", "Alice")
        with self.assertRaises(DuplicateAgentError):
            self.book.register_agent("alice", "Alice Again")

    def test_get_agent_not_found_raises(self):
        with self.assertRaises(AgentNotFoundError):
            self.book.get_agent("nobody")

    # ----------------------------------------------------------------
    # State transitions
    # ----------------------------------------------------------------

    def test_activate_from_registered(self):
        self.book.register_agent("alice", "Alice")
        active = self.book.activate_agent("alice")
        self.assertEqual(active.status, "ACTIVE")
        # ensure it persisted
        self.assertEqual(self.book.get_agent("alice").status, "ACTIVE")

    def test_suspend_active(self):
        self.book.register_agent("alice", "Alice")
        self.book.activate_agent("alice")
        suspended = self.book.suspend_agent("alice")
        self.assertEqual(suspended.status, "SUSPENDED")

    def test_reactivate_suspended(self):
        self.book.register_agent("alice", "Alice")
        self.book.activate_agent("alice")
        self.book.suspend_agent("alice")
        active = self.book.reactivate_agent("alice")
        self.assertEqual(active.status, "ACTIVE")

    def test_revoke_active(self):
        self.book.register_agent("alice", "Alice")
        self.book.activate_agent("alice")
        revoked = self.book.revoke_agent("alice")
        self.assertEqual(revoked.status, "REVOKED")
        # Cannot transition from REVOKED
        with self.assertRaises(InvalidAgentStateTransitionError):
            self.book.activate_agent("alice")

    def test_invalid_transition_raises(self):
        self.book.register_agent("alice", "Alice")
        # Try to suspend from REGISTERED (allowed)
        self.book.suspend_agent("alice")  # allowed (REGISTERED -> SUSPENDED)
        # reactivate from SUSPENDED
        self.book.reactivate_agent("alice")
        # Now ACTIVE, try to activate again
        with self.assertRaises(InvalidAgentStateTransitionError):
            self.book.activate_agent("alice")
        # Revoke from ACTIVE
        self.book.revoke_agent("alice")
        # Revoke from REVOKED not allowed
        with self.assertRaises(InvalidAgentStateTransitionError):
            self.book.revoke_agent("alice")

    # ----------------------------------------------------------------
    # Policy / authority gate
    # ----------------------------------------------------------------

    def test_policy_denies_register(self):
        def deny_register(action, target, token, ctx):
            if action == "agent:register":
                return False
            return True

        book = AgentAddressAndRouteBook(
            db_path=":memory:", policy_evaluator=deny_register
        )
        with self.assertRaises(PermissionDeniedError):
            book.register_agent("alice", "Alice")

    def test_policy_denies_activate(self):
        calls = []

        def evaluator(action, target, token, ctx):
            calls.append(action)
            if action == "agent:activate":
                return False
            return True

        book = AgentAddressAndRouteBook(
            db_path=":memory:", policy_evaluator=evaluator
        )
        book.register_agent("alice", "Alice")
        with self.assertRaises(PermissionDeniedError):
            book.activate_agent("alice")
        self.assertIn("agent:activate", calls)

    # ----------------------------------------------------------------
    # List and filter queries
    # ----------------------------------------------------------------

    def test_list_agents_by_capability(self):
        self.book.register_agent(
            "a", "A", capabilities=["x"], trust_zone="public"
        )
        self.book.register_agent(
            "b", "B", capabilities=["x", "y"], trust_zone="public"
        )
        self.book.register_agent(
            "c", "C", capabilities=["y"], trust_zone="internal"
        )
        self.book.activate_agent("a")
        self.book.activate_agent("b")
        self.book.activate_agent("c")

        x_agents = self.book.list_agents_by_capability("x")
        self.assertEqual(len(x_agents), 2)
        ids = {a.agent_id for a in x_agents}
        self.assertSetEqual(ids, {"a", "b"})

        y_agents = self.book.list_agents_by_capability("y")
        self.assertEqual(len(y_agents), 2)
        ids = {a.agent_id for a in y_agents}
        self.assertSetEqual(ids, {"b", "c"})

    def test_list_agents_by_trust_zone(self):
        self.book.register_agent("a", "A", trust_zone="public")
        self.book.register_agent("b", "B", trust_zone="internal")
        self.book.activate_agent("a")
        self.book.activate_agent("b")
        public = self.book.list_agents_by_trust_zone("public")
        self.assertEqual(len(public), 1)
        self.assertEqual(public[0].agent_id, "a")

    def test_list_agents_excludes_suspended_and_revoked(self):
        self.book.register_agent("a", "A")
        self.book.register_agent("b", "B")
        self.book.activate_agent("a")
        self.book.suspend_agent("a")
        self.book.activate_agent("b")
        self.book.revoke_agent("b")

        # Only active agents returned by default filters
        active_list = self.book.list_agents(status="ACTIVE")
        self.assertEqual(len(active_list), 0)

        all_agents = self.book.list_agents()
        self.assertEqual(len(all_agents), 2)

    # ----------------------------------------------------------------
    # Availability update
    # ----------------------------------------------------------------

    def test_update_availability(self):
        self.book.register_agent("alice", "Alice", availability=0.5)
        updated = self.book.update_availability("alice", 0.8)
        self.assertEqual(updated.availability, 0.8)
        self.assertEqual(self.book.get_agent("alice").availability, 0.8)

    def test_update_availability_out_of_range(self):
        self.book.register_agent("alice", "Alice")
        with self.assertRaises(ValueError):
            self.book.update_availability("alice", 1.5)
        with self.assertRaises(ValueError):
            self.book.update_availability("alice", -0.1)

    # ----------------------------------------------------------------
    # Proof verification
    # ----------------------------------------------------------------

    def test_verify_proofs(self):
        self.book.register_agent(
            "alice",
            "Alice",
            proof_requirements=[{"type": "identity"}, {"type": "verification"}],
        )
        # insufficient proofs
        self.assertFalse(self.book.verify_proofs("alice", ["identity"]))
        # satisfied
        self.assertTrue(
            self.book.verify_proofs("alice", ["identity", "verification"])
        )
        # agent with no requirements always passes
        self.book.register_agent("bob", "Bob")
        self.assertTrue(self.book.verify_proofs("bob", []))

    # ----------------------------------------------------------------
    # Routing
    # ----------------------------------------------------------------

    def _setup_routing_scenario(self):
        # Register and activate three agents
        self.book.register_agent(
            "sally",
            "Sally",
            capabilities=["nlp"],
            trust_zone="public",
            availability=0.9,
            reputation=4.5,
            proof_requirements=[{"type": "identity"}],
        )
        self.book.register_agent(
            "bob",
            "Bob",
            capabilities=["nlp", "codegen"],
            trust_zone="internal",
            availability=0.6,
            reputation=5.0,
            proof_requirements=[{"type": "identity"}, {"type": "clearance_level_2"}],
        )
        self.book.register_agent(
            "eve",
            "Eve",
            capabilities=["nlp"],
            trust_zone="public",
            availability=0.2,
            reputation=2.0,
            proof_requirements=[],
        )
        self.book.activate_agent("sally")
        self.book.activate_agent("bob")
        # leave Eve registered but not active (should be excluded)
        self.book.activate_agent("eve")
        # but then suspend Eve to test exclusion
        self.book.suspend_agent("eve")

    def test_route_success(self):
        self._setup_routing_scenario()

        result = self.book.route(
            "nlp",
            trust_zone="public",
            provided_proof_types=["identity"],
        )
        self.assertEqual(result.decision, "accepted")
        self.assertEqual(result.selected_agent_id, "sally")
        self.assertTrue(result.proofs_validated)
        self.assertIn("sally", result.reason)

    def test_route_no_matching_capability(self):
        self._setup_routing_scenario()
        result = self.book.route("unknown_capability")
        self.assertEqual(result.decision, "rejected")
        self.assertIsNone(result.selected_agent_id)

    def test_route_trust_zone_filter(self):
        self._setup_routing_scenario()
        result = self.book.route(
            "nlp",
            trust_zone="internal",
            provided_proof_types=["identity", "clearance_level_2"],
        )
        self.assertEqual(result.decision, "accepted")
        self.assertEqual(result.selected_agent_id, "bob")

    def test_route_proof_mismatch_rejected(self):
        self._setup_routing_scenario()
        # Sally requires identity; we provide nothing -> no match
        result = self.book.route(
            "nlp",
            trust_zone="public",
            provided_proof_types=[],
        )
        self.assertEqual(result.decision, "rejected")

    def test_route_availability_filter(self):
        self._setup_routing_scenario()
        # Eve is suspended, so only Sally and Bob are active.
        # Bob requires internal trust_zone and extra proof, but let's ignore trust zone
        # and provide required proofs -> Bob should be selected because higher reputation
        result = self.book.route(
            "nlp",
            provided_proof_types=["identity", "clearance_level_2"],
            min_availability=0.5,   # Sally 0.9, Bob 0.6 – both pass
        )
        # Bob has higher reputation (5.0 vs 4.5), so should be chosen
        self.assertEqual(result.decision, "accepted")
        self.assertEqual(result.selected_agent_id, "bob")

    def test_route_min_reputation(self):
        self._setup_routing_scenario()
        # require reputation > 5.0 (only Bob qualifies)
        result = self.book.route(
            "nlp",
            provided_proof_types=["identity", "clearance_level_2"],
            min_reputation=5.5,
        )
        self.assertEqual(result.decision, "rejected")

    def test_route_max_cost(self):
        # We haven't set a cost model; cost defaults to 0.0, so max_cost filter irrelevant.
        # Use a mock cost model
        class MockCostModel:
            def estimate_cost(self, capability, agent_id):
                if agent_id == "bob":
                    return 100.0
                return 0.0

        book = AgentAddressAndRouteBook(
            db_path=":memory:", cost_model=MockCostModel()
        )
        # register agents
        book.register_agent(
            "sally",
            "Sally",
            capabilities=["nlp"],
            trust_zone="public",
            availability=0.9,
            reputation=4.5,
            proof_requirements=[],
        )
        book.register_agent(
            "bob",
            "Bob",
            capabilities=["nlp"],
            trust_zone="public",
            availability=0.9,
            reputation=5.0,
            proof_requirements=[],
        )
        book.activate_agent("sally")
        book.activate_agent("bob")

        # With no max_cost limit, Bob wins (higher reputation)
        result = book.route("nlp")
        self.assertEqual(result.selected_agent_id, "bob")

        # Restrict max_cost to 50 -> Sally wins (Bob's cost 100.0 excluded)
        result = book.route("nlp", max_cost=50.0)
        self.assertEqual(result.selected_agent_id, "sally")

    # ----------------------------------------------------------------
    # Route history
    # ----------------------------------------------------------------

    def test_route_history(self):
        self._setup_routing_scenario()
        self.book.route("nlp", trust_zone="public", provided_proof_types=["identity"])
        self.book.route("codegen", trust_zone="internal")
        history = self.book.route_history()
        self.assertEqual(len(history), 2)
        self.assertEqual(history[0].required_capability, "codegen")  # latest first

    # ----------------------------------------------------------------
    # Serialization / export
    # ----------------------------------------------------------------

    def test_entry_serialization(self):
        entry = self.book.register_agent(
            "dave", "Dave", capabilities=["sre"],
            proof_requirements=[{"type": "passport"}],
        )
        data = entry.to_dict()
        restored = AgentAddressEntry.from_dict(data)
        self.assertEqual(restored.agent_id, "dave")
        self.assertEqual(restored.capabilities, ["sre"])
        self.assertEqual(restored.proof_requirements, [{"type": "passport"}])

    def test_export_agents(self):
        self.book.register_agent("a", "A", capabilities=["x"])
        self.book.register_agent("b", "B", capabilities=["y"])
        exported = self.book.export_agents()
        self.assertEqual(len(exported), 2)
        ids = {e["agent_id"] for e in exported}
        self.assertSetEqual(ids, {"a", "b"})

    def test_export_routes(self):
        self._setup_routing_scenario()
        self.book.route("nlp")
        routes_data = self.book.export_routes()
        self.assertEqual(len(routes_data), 1)
        self.assertEqual(routes_data[0]["required_capability"], "nlp")

    # ----------------------------------------------------------------
    # Edge cases
    # ----------------------------------------------------------------

    def test_register_with_no_capabilities(self):
        entry = self.book.register_agent("guest", "Guest")
        self.assertEqual(entry.capabilities, [])

    def test_suspend_inactive_agent(self):
        self.book.register_agent("alice", "Alice")
        # Suspend from REGISTERED is allowed
        suspended = self.book.suspend_agent("alice")
        self.assertEqual(suspended.status, "SUSPENDED")
        # Suspend again is invalid
        with self.assertRaises(InvalidAgentStateTransitionError):
            self.book.suspend_agent("alice")

    def test_reactivate_already_active(self):
        self.book.register_agent("alice", "Alice")
        self.book.activate_agent("alice")
        with self.assertRaises(InvalidAgentStateTransitionError):
            self.book.reactivate_agent("alice")

    def test_revoke_suspended(self):
        self.book.register_agent("alice", "Alice")
        self.book.suspend_agent("alice")
        revoked = self.book.revoke_agent("alice")
        self.assertEqual(revoked.status, "REVOKED")

    def test_serialize_and_load_preserves_fields(self):
        self.book.register_agent(
            "complex",
            "Complex",
            capabilities=["a", "b"],
            trust_zone="zone1",
            proof_requirements=[{"type": "t1", "level": 5}],
            availability=0.75,
            endpoint="http://x:1",
            metadata={"custom": True},
        )
        exported = self.book.export_agents()[0]
        self.assertEqual(exported["agent_id"], "complex")
        self.assertEqual(exported["capabilities"], ["a", "b"])
        self.assertEqual(exported["trust_zone"], "zone1")
        self.assertEqual(exported["proof_requirements"], [{"type": "t1", "level": 5}])
        self.assertEqual(exported["availability"], 0.75)
        self.assertEqual(exported["endpoint"], "http://x:1")
        self.assertEqual(exported["metadata"], {"custom": True})

    def test_close_and_reopen_persistence(self):
        self.book.register_agent("p", "P", capabilities=["q"])
        self.book.activate_agent("p")
        self.book.close()

        # Re-open
        book2 = AgentAddressAndRouteBook(db_path=self.db_path)
        agent = book2.get_agent("p")
        self.assertEqual(agent.status, "ACTIVE")
        self.assertEqual(agent.capabilities, ["q"])
        book2.close()
