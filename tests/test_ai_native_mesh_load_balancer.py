"""
Tests for the mesh load balancer (DS-407).
"""

import json
import unittest

from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card, AgentCard
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.mesh_observability import MeshObservability
from agent_environment_lab.ai_native.mesh_load_balancer import (
    MeshLoadBalancer,
    WorkRequest,
    LoadBalancingDecision,
    PeerLoadInfo,
    DEFAULT_WEIGHTS,
    REQUIRED_CAPABILITY_ASSIGN,
    InsufficientAuthorityError,
)


class TestMeshLoadBalancer(unittest.TestCase):
    def setUp(self):
        # In-memory stores
        self.peer_registry = PeerRegistry(db_path=":memory:")
        self.reputation_ledger = ReputationLedger(db_path=":memory:")
        self.agent_market = AgentMarket(db_path=":memory:")
        self.mesh_observability = MeshObservability(db_path=":memory:")
        self.valid_proof = {"capabilities": [REQUIRED_CAPABILITY_ASSIGN]}

        # Create a few peers with known characteristics
        self._create_peer("peer_a", 0.9, cap=["compute"], price=5.0, queue=0, failures=0, alive=True,
                          metadata={"privacy_level": "high", "region": "us-east"})
        self._create_peer("peer_b", 0.5, cap=["compute"], price=3.0, queue=5, failures=2, alive=True,
                          metadata={"privacy_level": "medium"})
        self._create_peer("peer_c", 0.8, cap=["storage"], price=10.0, queue=2, failures=0, alive=True)
        self._create_peer("peer_d", 0.7, cap=["compute"], price=4.0, queue=1, failures=0, alive=False,
                          metadata={"privacy_level": "high"})

        self.balancer = MeshLoadBalancer(
            peer_registry=self.peer_registry,
            reputation_ledger=self.reputation_ledger,
            agent_market=self.agent_market,
            mesh_observability=self.mesh_observability,
            db_path=":memory:",
            weights=DEFAULT_WEIGHTS,
        )

    def _create_peer(self, agent_id, reputation, cap, price, queue, failures, alive, metadata=None):
        """Helper to register a complete peer."""
        card = create_card(agent_id, agent_id, f"local://{agent_id}", capabilities=cap,
                           public_metadata=metadata or {})
        self.peer_registry.publish_card(card)
        self.reputation_ledger.record(agent_id, "initial_seed", reputation)

        # Create a market listing for each capability provided
        for c in cap:
            self.agent_market.create_listing(
                seller_id=agent_id,
                required_capabilities=[c],
                price=price,
                affordance_name=f"{agent_id}/{c}",
            )

        # Record observability data
        status = "alive" if alive else "unreachable"
        self.mesh_observability.record_liveness(agent_id, status, 10.0)
        if queue > 0:
            self.mesh_observability.record_queue_depth(agent_id, queue)
        for _ in range(failures):
            self.mesh_observability.record_failure(agent_id, "test", "test failure", category="internal")

    # ------------------------------------------------------------------
    # Success cases
    # ------------------------------------------------------------------

    def test_balance_picks_highest_score_peer(self):
        """peer_a (score = 10*0.9 - 1*5 - 0.1*0 - 1*0 = 9-5=4)
           peer_b (score = 10*0.5 - 1*3 - 0.1*5 - 1*2 = 5-3-0.5-2=-0.5)
           peer_a should win."""
        request = WorkRequest(required_capability="compute")
        decision = self.balancer.balance(request, capability_proof=self.valid_proof)
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.assigned_peer, "peer_a")

    def test_balance_respects_max_price(self):
        request = WorkRequest(required_capability="compute", max_price=4.0)
        decision = self.balancer.balance(request, capability_proof=self.valid_proof)
        # peer_a price 5 > 4, peer_b price 3 fits, peer_d is dead
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.assigned_peer, "peer_b")

    def test_balance_respects_min_reputation(self):
        request = WorkRequest(required_capability="compute", min_reputation=0.8)
        decision = self.balancer.balance(request, capability_proof=self.valid_proof)
        # peer_b rep 0.5 < 0.8 excluded
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.assigned_peer, "peer_a")

    def test_balance_respects_privacy_requirements(self):
        request = WorkRequest(
            required_capability="compute",
            privacy_requirements={"privacy_level": "high"},
        )
        decision = self.balancer.balance(request, capability_proof=self.valid_proof)
        # peer_a has high, peer_d has high but dead, peer_b has medium -> excluded
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.assigned_peer, "peer_a")

    def test_balance_storage_capability(self):
        request = WorkRequest(required_capability="storage")
        decision = self.balancer.balance(request, capability_proof=self.valid_proof)
        # only peer_c has storage
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.assigned_peer, "peer_c")

    # ------------------------------------------------------------------
    # Denial / failure cases
    # ------------------------------------------------------------------

    def test_balance_no_matching_capability(self):
        request = WorkRequest(required_capability="nonexistent")
        decision = self.balancer.balance(request, capability_proof=self.valid_proof)
        self.assertFalse(decision.accepted)
        self.assertIn("No peers with required capability", decision.reason)

    def test_balance_all_peers_excluded(self):
        request = WorkRequest(required_capability="compute", max_price=0.0)
        decision = self.balancer.balance(request, capability_proof=self.valid_proof)
        self.assertFalse(decision.accepted)
        self.assertIn("No eligible peer after filtering", decision.reason)

    def test_balance_dead_peer_excluded(self):
        self.mesh_observability.record_liveness("peer_d", "unreachable", 10)
        request = WorkRequest(required_capability="compute", privacy_requirements={"privacy_level": "high"})
        decision = self.balancer.balance(request, capability_proof=self.valid_proof)
        # peer_d dead, peer_a is the only high privacy
        self.assertTrue(decision.accepted)
        self.assertEqual(decision.assigned_peer, "peer_a")  # not dead

    # ------------------------------------------------------------------
    # Authority tests
    # ------------------------------------------------------------------

    def test_balance_missing_proof_raises(self):
        request = WorkRequest(required_capability="compute")
        with self.assertRaises(InsufficientAuthorityError):
            self.balancer.balance(request, capability_proof=None)

    def test_balance_insufficient_capability_raises(self):
        request = WorkRequest(required_capability="compute")
        with self.assertRaises(InsufficientAuthorityError):
            self.balancer.balance(request, capability_proof={"capabilities": ["other"]})

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def test_work_request_serialization(self):
        original = WorkRequest(
            request_id="r1",
            required_capability="comp",
            max_price=10.0,
            min_reputation=0.5,
            privacy_requirements={"level": "high"},
            metadata={"source": "test"},
        )
        d = original.to_dict()
        restored = WorkRequest.from_dict(d)
        self.assertEqual(original.request_id, restored.request_id)
        self.assertEqual(original.required_capability, restored.required_capability)
        self.assertEqual(original.max_price, restored.max_price)
        self.assertEqual(original.min_reputation, restored.min_reputation)
        self.assertEqual(original.privacy_requirements, restored.privacy_requirements)
        self.assertEqual(original.metadata, restored.metadata)

    def test_load_balancing_decision_serialization(self):
        decision = LoadBalancingDecision(
            request_id="r123",
            accepted=True,
            assigned_peer="peer_x",
            reason="test",
            score=42.0,
            candidate_scores=[{"agent_id": "peer_x", "score": 42.0}],
        )
        d = decision.to_dict()
        restored = LoadBalancingDecision.from_dict(d)
        self.assertEqual(decision.request_id, restored.request_id)
        self.assertEqual(decision.accepted, restored.accepted)
        self.assertEqual(decision.assigned_peer, restored.assigned_peer)
        self.assertEqual(decision.score, restored.score)
        self.assertEqual(decision.candidate_scores, restored.candidate_scores)

    # ------------------------------------------------------------------
    # Assignment history
    # ------------------------------------------------------------------

    def test_assignment_history_is_recorded(self):
        request = WorkRequest(required_capability="compute")
        self.balancer.balance(request, capability_proof=self.valid_proof)
        history = self.balancer.get_assignment_history(request_id=request.request_id)
        self.assertEqual(len(history), 1)
        self.assertTrue(history[0]["accepted"])

    # ------------------------------------------------------------------
    # Without observability (graceful degradation)
    # ------------------------------------------------------------------

    def test_balance_without_observability(self):
        balancer_no_obs = MeshLoadBalancer(
            peer_registry=self.peer_registry,
            reputation_ledger=self.reputation_ledger,
            agent_market=self.agent_market,
            db_path=":memory:",
        )
        request = WorkRequest(required_capability="compute")
        decision = balancer_no_obs.balance(request, capability_proof=self.valid_proof)
        # Should still pick a peer, likely peer_a because best score without load info
        self.assertTrue(decision.accepted)
        balancer_no_obs.close()


if __name__ == "__main__":
    unittest.main()
