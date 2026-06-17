from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from agent_environment_lab.belief import BeliefStore, Surprise
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.causal import (
    CausalEdge,
    CausalGraph,
    CausalNode,
    assert_cause,
    attribution,
    causal_edge_content_id,
    causal_node_content_id,
    find_confounders,
    intervene,
    propagate,
    prune_low_confidence,
)
from agent_environment_lab.goal import Goal, GoalStore
from agent_environment_lab.mcpfs import DirNode, Mcpfs, McpfsAuthorizer, McpfsPermissionDenied
from agent_environment_lab.mcpfs_causal import causal_dir
from agent_environment_lab.v0_runtime import V0Runtime


class CausalLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)

    def test_causal_node_and_edge_content_ids_are_deterministic(self) -> None:
        created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        left = CausalNode(kind="belief", referent_id="belief_a", description="launch date", created_at=created_at)
        right = CausalNode(kind="belief", referent_id="belief_a", description="launch date", created_at=created_at)
        edge_left = CausalEdge(source_id=left.node_id, target_id=right.node_id, strength=0.6, mechanism="supports", confidence=0.8)
        edge_right = CausalEdge(source_id=left.node_id, target_id=right.node_id, strength=0.2, mechanism="supports", confidence=0.4)
        self.assertEqual(left.node_id, right.node_id)
        self.assertEqual(left.node_id, causal_node_content_id("belief", "belief_a", "launch date", created_at))
        self.assertEqual(edge_left.edge_id, edge_right.edge_id)
        self.assertEqual(edge_left.edge_id, causal_edge_content_id(left.node_id, right.node_id, "supports"))

    def test_register_node_and_register_edge_persist(self) -> None:
        db_path = self.tmp_path / "causal.sqlite"
        graph = CausalGraph(db_path)
        nodes = self._nodes("a", "b")
        for node in nodes:
            graph.register_node(node)
        edge = CausalEdge(source_id=nodes[0].node_id, target_id=nodes[1].node_id, strength=0.5, mechanism="enables", confidence=0.6)
        graph.register_edge(edge)
        graph.close()
        reopened = CausalGraph(db_path)
        self.addCleanup(reopened.close)
        self.assertEqual(reopened.node(nodes[0].node_id).description, "a")  # type: ignore[union-attr]
        self.assertEqual(reopened.edge(edge.edge_id).strength, 0.5)  # type: ignore[union-attr]

    def test_in_edges_and_out_edges_return_correct_subsets(self) -> None:
        graph, nodes = self._chain("a", "b", "c")
        self.assertEqual([edge.source_id for edge in graph.in_edges(nodes[1].node_id)], [nodes[0].node_id])
        self.assertEqual([edge.target_id for edge in graph.out_edges(nodes[1].node_id)], [nodes[2].node_id])

    def test_causes_of_max_depth_one_returns_direct_parents_only(self) -> None:
        graph, nodes = self._chain("a", "b", "c", "d")
        causes = graph.causes_of(nodes[3].node_id, max_depth=1)
        self.assertEqual([node.node_id for node, _path in causes], [nodes[2].node_id])

    def test_causes_of_max_depth_three_traverses_three_levels(self) -> None:
        graph, nodes = self._chain("a", "b", "c", "d")
        causes = graph.causes_of(nodes[3].node_id, max_depth=3)
        self.assertEqual([node.node_id for node, _path in causes], [nodes[2].node_id, nodes[1].node_id, nodes[0].node_id])
        self.assertEqual(len(causes[-1][1]), 3)

    def test_effects_of_mirrors_causes_in_opposite_direction(self) -> None:
        graph, nodes = self._chain("a", "b", "c", "d")
        effects = graph.effects_of(nodes[0].node_id, max_depth=3)
        self.assertEqual([node.node_id for node, _path in effects], [nodes[1].node_id, nodes[2].node_id, nodes[3].node_id])

    def test_paths_finds_all_routes_between_nodes(self) -> None:
        graph = self._graph()
        a, b, c, d = self._nodes("a", "b", "c", "d")
        for node in (a, b, c, d):
            graph.register_node(node)
        assert_cause(graph, a.node_id, b.node_id, "a to b", 1.0, "asserted", 0.8)
        assert_cause(graph, b.node_id, d.node_id, "b to d", 1.0, "asserted", 0.8)
        assert_cause(graph, a.node_id, c.node_id, "a to c", 1.0, "asserted", 0.8)
        assert_cause(graph, c.node_id, d.node_id, "c to d", 1.0, "asserted", 0.8)
        self.assertEqual(len(graph.paths(a.node_id, d.node_id)), 2)

    def test_assert_cause_adds_new_edge(self) -> None:
        graph, nodes = self._chain("a", "b", register_edges=False)
        edge = assert_cause(graph, nodes[0].node_id, nodes[1].node_id, "enables", 0.4, "asserted", 0.5)
        self.assertIsNotNone(graph.edge(edge.edge_id))

    def test_assert_cause_existing_pair_updates_via_confidence_weighted_average(self) -> None:
        graph, nodes = self._chain("a", "b", register_edges=False)
        assert_cause(graph, nodes[0].node_id, nodes[1].node_id, "enables", 0.2, "asserted", 0.5)
        updated = assert_cause(graph, nodes[0].node_id, nodes[1].node_id, "enables", 0.8, "observed", 0.5)
        self.assertAlmostEqual(updated.strength, 0.5)
        self.assertAlmostEqual(updated.confidence, 0.75)
        self.assertEqual(updated.evidence_type, "observed")

    def test_propagate_computes_effect_predictions_correctly(self) -> None:
        graph, nodes = self._chain("a", "b", register_edges=False)
        assert_cause(graph, nodes[0].node_id, nodes[1].node_id, "enables", 0.5, "asserted", 0.8)
        predictions = propagate(graph, nodes[0].node_id, {"value": 2.0})
        self.assertAlmostEqual(predictions[nodes[1].node_id]["value"], 1.0)

    def test_propagate_negative_strength_produces_inverse_prediction(self) -> None:
        graph, nodes = self._chain("a", "b", register_edges=False)
        assert_cause(graph, nodes[0].node_id, nodes[1].node_id, "inhibits", -0.5, "asserted", 0.8)
        predictions = propagate(graph, nodes[0].node_id, {"value": 2.0})
        self.assertAlmostEqual(predictions[nodes[1].node_id]["value"], -1.0)

    def test_intervene_ignores_upstream_causes(self) -> None:
        graph, nodes = self._chain("a", "b", "c", register_edges=False)
        assert_cause(graph, nodes[0].node_id, nodes[1].node_id, "weakly enables", 0.1, "asserted", 0.8)
        assert_cause(graph, nodes[1].node_id, nodes[2].node_id, "strongly enables", 0.5, "asserted", 0.8)
        predictions = intervene(graph, nodes[1].node_id, 4.0)
        self.assertAlmostEqual(predictions[nodes[2].node_id]["value"], 2.0)

    def test_attribution_sorts_upstream_nodes_by_influence(self) -> None:
        graph = self._graph()
        a, b, target = self._nodes("a", "b", "target")
        for node in (a, b, target):
            graph.register_node(node)
        assert_cause(graph, a.node_id, target.node_id, "strong cause", 0.9, "observed", 0.9)
        assert_cause(graph, b.node_id, target.node_id, "weak cause", 0.2, "observed", 0.9)
        ranked = attribution(graph, target.node_id, {})
        self.assertEqual(ranked[0][0], a.node_id)

    def test_find_confounders_returns_nodes_with_edges_to_source_and_target(self) -> None:
        graph = self._graph()
        confounder, source, target, other = self._nodes("confounder", "source", "target", "other")
        for node in (confounder, source, target, other):
            graph.register_node(node)
        assert_cause(graph, confounder.node_id, source.node_id, "affects source", 0.5, "asserted", 0.8)
        assert_cause(graph, confounder.node_id, target.node_id, "affects target", 0.5, "asserted", 0.8)
        assert_cause(graph, other.node_id, target.node_id, "only target", 0.5, "asserted", 0.8)
        self.assertEqual([node.node_id for node in find_confounders(graph, source.node_id, target.node_id)], [confounder.node_id])

    def test_prune_low_confidence_removes_edges_below_threshold(self) -> None:
        graph = self._graph()
        a, b, c = self._nodes("a", "b", "c")
        for node in (a, b, c):
            graph.register_node(node)
        low = assert_cause(graph, a.node_id, b.node_id, "low", 0.5, "asserted", 0.2)
        high = assert_cause(graph, a.node_id, c.node_id, "high", 0.5, "asserted", 0.9)
        self.assertEqual(prune_low_confidence(graph, 0.3), 1)
        self.assertIsNone(graph.edge(low.edge_id))
        self.assertIsNotNone(graph.edge(high.edge_id))

    def test_high_confidence_edge_auto_registers_belief(self) -> None:
        belief_store = BeliefStore(self.tmp_path / "beliefs.sqlite")
        self.addCleanup(belief_store.close)
        graph = CausalGraph(self.tmp_path / "causal.sqlite", belief_store=belief_store)
        self.addCleanup(graph.close)
        nodes = self._nodes("user feedback", "feature spec")
        for node in nodes:
            graph.register_node(node)
        assert_cause(graph, nodes[0].node_id, nodes[1].node_id, "feedback informs spec", 0.8, "observed", 0.9)
        self.assertEqual(belief_store.count(), 1)
        self.assertIn("causally affects", belief_store.all_current()[0].proposition)

    def test_surprise_on_causal_node_lowers_confidence_on_in_edges(self) -> None:
        graph, nodes = self._chain("a", "b", register_edges=False)
        edge = assert_cause(graph, nodes[0].node_id, nodes[1].node_id, "enables", 0.5, "asserted", 0.8)
        graph.apply_surprise(nodes[1].node_id, Surprise("b", "ok", "bad", 0.25))
        updated = graph.edge(edge.edge_id)
        self.assertIsNotNone(updated)
        self.assertAlmostEqual(updated.confidence, 0.6)  # type: ignore[union-attr]

    def test_goal_achievability_hint_when_predicted_state_matches_goal_target(self) -> None:
        goal_store = GoalStore(self.tmp_path / "goals.sqlite")
        self.addCleanup(goal_store.close)
        goal = Goal("ship", {"kind": "max", "metric": "progress", "target_value": 1})
        goal_store.register(goal)
        graph = CausalGraph(self.tmp_path / "causal.sqlite", goal_store=goal_store)
        self.addCleanup(graph.close)
        event = CausalNode(kind="event", referent_id="event_feedback", description="feedback")
        goal_node = CausalNode(kind="goal", referent_id=goal.goal_id, description="ship goal")
        graph.register_node(event)
        graph.register_node(goal_node)
        assert_cause(graph, event.node_id, goal_node.node_id, "completes", 1.0, "asserted", 0.9)
        predictions = propagate(graph, event.node_id, {"value": 1.0})
        self.assertEqual(predictions[goal_node.node_id]["goal_status_hint"], "achievable")

    def test_mcpfs_causal_nodes_lists_nodes(self) -> None:
        fs, _gate, graph = self._causal_fs()
        node = CausalNode(kind="event", referent_id="event_a", description="a")
        graph.register_node(node)
        self.assertIn(node.node_id, fs.ls("/causal/nodes"))
        self.assertIn(node.node_id, json.loads(str(fs.cat("/causal/nodes"))))

    def test_mcpfs_post_causal_edges_requires_capability(self) -> None:
        fs, gate, graph = self._causal_fs()
        nodes = self._nodes("a", "b")
        for node in nodes:
            graph.register_node(node)
        fs.write(
            "/causal/edges",
            json.dumps(
                {
                    "source_id": nodes[0].node_id,
                    "target_id": nodes[1].node_id,
                    "mechanism": "enables",
                    "strength": 0.6,
                    "evidence_type": "asserted",
                    "confidence": 0.8,
                }
            ),
            self._causal_token(gate),
        )
        self.assertEqual(graph.count_edges(), 1)

    def test_mcpfs_post_causal_edges_denied_without_capability(self) -> None:
        fs, _gate, graph = self._causal_fs()
        nodes = self._nodes("a", "b")
        for node in nodes:
            graph.register_node(node)
        with self.assertRaises(McpfsPermissionDenied):
            fs.write(
                "/causal/edges",
                json.dumps(
                    {
                        "source_id": nodes[0].node_id,
                        "target_id": nodes[1].node_id,
                        "mechanism": "enables",
                        "strength": 0.6,
                        "evidence_type": "asserted",
                        "confidence": 0.8,
                    }
                ),
            )

    def test_v0runtime_assert_cause_helper_round_trips(self) -> None:
        runtime = V0Runtime.boot({"__base_dir__": str(self.tmp_path)})
        self.addCleanup(runtime.shutdown)
        nodes = self._nodes("a", "b")
        for node in nodes:
            runtime.causal_graph.register_node(node)
        edge = runtime.assert_cause(nodes[0].node_id, nodes[1].node_id, "enables", 0.6, "asserted", 0.8)
        self.assertIsNotNone(runtime.causal_graph.edge(edge.edge_id))

    def test_v0runtime_predict_effects_returns_dict(self) -> None:
        runtime = V0Runtime.boot({"__base_dir__": str(self.tmp_path)})
        self.addCleanup(runtime.shutdown)
        nodes = self._nodes("a", "b")
        for node in nodes:
            runtime.causal_graph.register_node(node)
        runtime.assert_cause(nodes[0].node_id, nodes[1].node_id, "enables", 0.6, "asserted", 0.8)
        predictions = runtime.predict_effects(nodes[0].node_id, {"value": 2.0})
        self.assertIsInstance(predictions, dict)
        self.assertAlmostEqual(predictions[nodes[1].node_id]["value"], 1.2)

    def _graph(self) -> CausalGraph:
        graph = CausalGraph(self.tmp_path / f"causal_{id(self)}_{len(getattr(self, '_cleanups', []))}.sqlite")
        self.addCleanup(graph.close)
        return graph

    def _nodes(self, *descriptions: str) -> tuple[CausalNode, ...]:
        created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        return tuple(
            CausalNode(kind="event", referent_id=f"event_{description}", description=description, created_at=created_at)
            for description in descriptions
        )

    def _chain(self, *descriptions: str, register_edges: bool = True) -> tuple[CausalGraph, tuple[CausalNode, ...]]:
        graph = self._graph()
        nodes = self._nodes(*descriptions)
        for node in nodes:
            graph.register_node(node)
        if register_edges:
            for left, right in zip(nodes, nodes[1:]):
                assert_cause(graph, left.node_id, right.node_id, f"{left.description} to {right.description}", 1.0, "asserted", 0.8)
        return graph, nodes

    def _causal_fs(self) -> tuple[Mcpfs, CapabilityGate, CausalGraph]:
        graph = self._graph()
        gate = CapabilityGate(signing_key=b"causal-test-key-32-bytes-long!!")
        authorizer = McpfsAuthorizer(gate=gate)
        root = DirNode("", authorizer=authorizer)
        root.add(causal_dir(graph, authorizer))
        return Mcpfs(root, authorizer=authorizer), gate, graph

    @staticmethod
    def _causal_token(gate: CapabilityGate) -> str:
        return gate.issue(
            subject="agent:test",
            adapter="mcpfs",
            allowed_actions=("causal:assert", "causal:intervene"),
            granted_capabilities=("causal:assert", "causal:intervene"),
        ).token_id


if __name__ == "__main__":
    unittest.main()
