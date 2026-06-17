"""
Tests for edge_and_local_compute_routing module.

Exercises success, denial, serialization round-trip, and an edge case.
"""

import json
import unittest

from agent_environment_lab.ai_native.edge_and_local_compute_routing import (
    ComputeNode,
    ComputeNodeType,
    DataClassification,
    EdgeRouter,
    EdgeRoutingError,
    NoMatchingNodeError,
    PolicyDeniedError,
    RoutePolicyContext,
    RoutePolicyResult,
    RouteRecord,
    RouteState,
    RoutingConstraints,
    RoutingDecision,
    RoutingRequest,
    default_policy_allow_all,
    policy_require_capability,
)


class TestEdgeAndLocalComputeRouting(unittest.TestCase):

    def setUp(self):
        self.router = EdgeRouter()

        # Register a handful of nodes covering different types
        self.local = ComputeNode(
            node_id="local-1",
            display_name="laptop",
            node_type=ComputeNodeType.LOCAL,
            trust_domain="personal",
            capabilities=frozenset({"compute", "storage"}),
            base_cost_per_hour=0.0,
            latency_ms=1,
        )
        self.vm = ComputeNode(
            node_id="vm-1",
            display_name="dev-vm",
            node_type=ComputeNodeType.VM,
            trust_domain="personal",
            capabilities=frozenset({"compute", "gpu"}),
            base_cost_per_hour=0.5,
            latency_ms=20,
        )
        self.peer = ComputeNode(
            node_id="peer-1",
            display_name="teammate",
            node_type=ComputeNodeType.PEER,
            trust_domain="team",
            capabilities=frozenset({"compute", "storage", "verify"}),
            base_cost_per_hour=0.1,
            latency_ms=10,
        )
        self.verifier = ComputeNode(
            node_id="verifier-1",
            display_name="verifier-box",
            node_type=ComputeNodeType.VERIFIER,
            trust_domain="verifier",
            capabilities=frozenset({"verify"}),
            base_cost_per_hour=1.0,
            latency_ms=40,
        )
        self.remote = ComputeNode(
            node_id="remote-1",
            display_name="cloud-worker",
            node_type=ComputeNodeType.REMOTE_WORKER,
            trust_domain="enterprise",
            capabilities=frozenset({"compute", "gpu", "storage"}),
            base_cost_per_hour=2.0,
            latency_ms=100,
        )

        for node in [self.local, self.vm, self.peer, self.verifier, self.remote]:
            self.router.register_node(node)

    # ------------------------------------------------------------------
    # Success: data locality makes local the best choice
    # ------------------------------------------------------------------
    def test_route_chooses_local_when_data_is_local(self):
        constraints = RoutingConstraints(
            allowed_node_types=frozenset({ComputeNodeType.LOCAL, ComputeNodeType.VM}),
            required_trust_domains=frozenset({"personal"}),
            data_classification=DataClassification.INTERNAL,
            data_locations=frozenset({ComputeNodeType.LOCAL}),
        )
        request = RoutingRequest(
            task_id="job-1",
            constraints=constraints,
            requested_by="principal-1",
        )
        ctx = RoutePolicyContext(principal_id="principal-1")
        decision = self.router.route(request, ctx, policy_checker=default_policy_allow_all)
        self.assertEqual(decision.state, RouteState.ACCEPTED)
        self.assertEqual(decision.selected_node_id, self.local.node_id)
        self.assertIn("laptop", decision.reason)

    # ------------------------------------------------------------------
    # Success: privacy / trust domain constraint selects peer over local
    # ------------------------------------------------------------------
    def test_route_respects_trust_domain(self):
        constraints = RoutingConstraints(
            required_trust_domains=frozenset({"team", "verifier"}),
            data_locations=frozenset({ComputeNodeType.PEER}),
        )
        request = RoutingRequest(task_id="job-2", constraints=constraints)
        ctx = RoutePolicyContext()
        decision = self.router.route(request, ctx, policy_checker=default_policy_allow_all)
        self.assertEqual(decision.state, RouteState.ACCEPTED)
        self.assertIn(decision.selected_node_id, {self.peer.node_id, self.verifier.node_id})
        # team trust domain + data locality bonus should favour peer
        self.assertEqual(decision.selected_node_id, self.peer.node_id)

    # ------------------------------------------------------------------
    # Denial: no node satisfies constraints → REJECTED
    # ------------------------------------------------------------------
    def test_route_rejects_when_no_candidate(self):
        constraints = RoutingConstraints(
            max_latency_ms=0.5,  # impossible
        )
        request = RoutingRequest(task_id="fast-only", constraints=constraints)
        ctx = RoutePolicyContext()
        decision = self.router.route(request, ctx, policy_checker=default_policy_allow_all)
        self.assertEqual(decision.state, RouteState.REJECTED)

    # ------------------------------------------------------------------
    # Serialization round-trip
    # ------------------------------------------------------------------
    def test_routing_request_serialization(self):
        constraints = RoutingConstraints(
            allowed_node_types=frozenset({ComputeNodeType.LOCAL, ComputeNodeType.VM}),
            required_trust_domains=frozenset({"personal"}),
            required_capabilities=frozenset({"compute"}),
            max_cost=5.0,
            max_latency_ms=50.0,
            data_classification=DataClassification.CONFIDENTIAL,
            data_locations=frozenset({ComputeNodeType.LOCAL}),
        )
        request = RoutingRequest(
            task_id="ser-test",
            constraints=constraints,
            requested_by="alice",
        )
        data = request.to_dict()
        restored = RoutingRequest.from_dict(data)
        self.assertEqual(restored.request_id, request.request_id)
        self.assertEqual(restored.task_id, request.task_id)
        self.assertEqual(
            restored.constraints.allowed_node_types,
            constraints.allowed_node_types,
        )
        self.assertEqual(
            restored.constraints.required_trust_domains,
            constraints.required_trust_domains,
        )
        self.assertEqual(restored.constraints.max_cost, 5.0)
        self.assertEqual(restored.constraints.data_classification, DataClassification.CONFIDENTIAL)
        self.assertEqual(
            restored.constraints.data_locations,
            frozenset({ComputeNodeType.LOCAL}),
        )

    # ------------------------------------------------------------------
    # Explicit policy: capability check
    # ------------------------------------------------------------------
    def test_policy_denies_when_capability_missing(self):
        checker = policy_require_capability("privileged")
        constraints = RoutingConstraints()
        request = RoutingRequest(task_id="cap-check", constraints=constraints)
        ctx = RoutePolicyContext(
            principal_id="bob",
            capability_tokens=frozenset({"basic"}),
        )
        # All nodes are included but the checker will reject each → final REJECTED
        decision = self.router.route(request, ctx, policy_checker=checker)
        self.assertEqual(decision.state, RouteState.REJECTED)
        # Verify that the log contains per-node rejections plus the final rejection
        log = self.router.get_route_log(request_id=request.request_id)
        states = [r.state for r in log]
        self.assertIn(RouteState.REJECTED, states)

    # ------------------------------------------------------------------
    # Edge case: tie-breaking deterministic
    # ------------------------------------------------------------------
    def test_deterministic_tie_breaking(self):
        # Use a fresh router with only the two tie-breaking nodes to
        # ensure no other nodes interfere with the scoring tie.
        self.router = EdgeRouter()

        # Two identical nodes except for node_id
        node_a = ComputeNode(
            node_id="tie-A",
            display_name="A",
            node_type=ComputeNodeType.LOCAL,
            trust_domain="test",
            latency_ms=5,
            base_cost_per_hour=0.1,
        )
        node_b = ComputeNode(
            node_id="tie-B",
            display_name="B",
            node_type=ComputeNodeType.LOCAL,
            trust_domain="test",
            latency_ms=5,
            base_cost_per_hour=0.1,
        )
        self.router.register_node(node_a)
        self.router.register_node(node_b)
        constraints = RoutingConstraints()
        request = RoutingRequest(task_id="tie")
        ctx = RoutePolicyContext()
        decision = self.router.route(request, ctx, policy_checker=default_policy_allow_all)
        self.assertEqual(decision.state, RouteState.ACCEPTED)
        # Lexicographic order by node_id: "tie-A" < "tie-B"
        self.assertEqual(decision.selected_node_id, "tie-A")


if __name__ == "__main__":
    unittest.main()
