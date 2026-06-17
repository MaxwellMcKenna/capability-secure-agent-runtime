from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from agent_environment_lab.belief import Surprise
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.causal import CausalGraph, CausalNode, assert_cause, intervene
from agent_environment_lab.counterfactual import (
    CounterfactualBranch,
    CounterfactualEngine,
    Intervention,
    compare,
    counterfactual_branch_content_id,
    imagine,
    imagine_for_goal,
    intervention_content_id,
    merge,
    prune_low_probability,
    regret,
    state_content_hash,
    top_alternatives,
)
from agent_environment_lab.goal import Goal, GoalStore
from agent_environment_lab.mcpfs import DirNode, Mcpfs, McpfsAuthorizer, McpfsPermissionDenied
from agent_environment_lab.mcpfs_counterfactual import counterfactual_dir
from agent_environment_lab.v0_runtime import V0Runtime


class CounterfactualLayerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp_path = Path(self._tmp.name)

    def test_branch_creation_deterministic_content_addressed(self) -> None:
        created_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
        intervention = Intervention(target_node_id="node_a", new_value=2, rationale="try more")
        parent_hash = state_content_hash({"progress": 1})
        left = CounterfactualBranch(
            parent_state_hash=parent_hash,
            interventions=(intervention,),
            created_at=created_at,
        )
        right = CounterfactualBranch(
            parent_state_hash=parent_hash,
            interventions=(intervention,),
            created_at=created_at,
        )
        self.assertEqual(left.branch_id, right.branch_id)
        self.assertEqual(left.branch_id, counterfactual_branch_content_id(parent_hash, (intervention,), created_at))

    def test_intervention_deterministic_content_addressed(self) -> None:
        left = Intervention(target_node_id="node_a", new_value=2, intervention_kind="set", rationale="try more")
        right = Intervention(target_node_id="node_a", new_value=2, intervention_kind="set", rationale="try more")
        self.assertEqual(left.intervention_id, right.intervention_id)
        self.assertEqual(
            left.intervention_id,
            intervention_content_id("node_a", None, 2, "set", "try more"),
        )

    def test_register_and_retrieve_persist(self) -> None:
        db_path = self.tmp_path / "counterfactual.sqlite"
        branch = self._branch("state_a", utility=0.7)
        engine = CounterfactualEngine(db_path)
        engine.register_branch(branch)
        engine.close()
        reopened = CounterfactualEngine(db_path)
        self.addCleanup(reopened.close)
        loaded = reopened.get(branch.branch_id)
        self.assertIsNotNone(loaded)
        self.assertEqual(loaded.utility_estimate, 0.7)  # type: ignore[union-attr]

    def test_imagine_creates_branch_with_correct_interventions(self) -> None:
        graph, nodes, _goal, _goal_store = self._goal_graph()
        intervention = Intervention(target_node_id=nodes["source"].node_id, new_value=2.0, rationale="boost source")
        branch = imagine({"progress": 0.0}, [intervention], graph)
        self.assertEqual(branch.interventions, (intervention,))
        self.assertEqual(branch.parent_state_hash, state_content_hash({"progress": 0.0}))

    def test_imagine_propagates_through_causal_graph(self) -> None:
        graph, nodes, _goal, _goal_store = self._goal_graph()
        branch = imagine(
            {"progress": 0.0},
            [Intervention(target_node_id=nodes["source"].node_id, new_value=2.0, rationale="boost")],
            graph,
        )
        self.assertAlmostEqual(branch.causal_predictions[nodes["middle"].node_id]["value"], 1.0)
        self.assertIn(nodes["goal"].node_id, branch.causal_predictions)

    def test_imagine_max_depth_one_only_computes_direct_effects(self) -> None:
        graph, nodes, _goal, _goal_store = self._goal_graph()
        branch = imagine(
            {"progress": 0.0},
            [Intervention(target_node_id=nodes["source"].node_id, new_value=2.0, rationale="boost")],
            graph,
            max_depth=1,
        )
        self.assertIn(nodes["middle"].node_id, branch.causal_predictions)
        self.assertNotIn(nodes["goal"].node_id, branch.causal_predictions)

    def test_compare_returns_correct_delta_utility(self) -> None:
        branch_a = self._branch("state", predictions={"n": {"value": 1.0}})
        branch_b = self._branch("state", predictions={"n": {"value": 3.0}})
        result = compare(branch_a, branch_b, lambda state: float(state["n"]))
        self.assertEqual(result["delta_utility"], 2.0)

    def test_compare_identifies_common_vs_novel_interventions(self) -> None:
        common = Intervention(target_node_id="a", new_value=1, rationale="common")
        novel = Intervention(target_node_id="b", new_value=2, rationale="novel")
        branch_a = self._branch("state", interventions=(common,))
        branch_b = self._branch("state", interventions=(common, novel))
        result = compare(branch_a, branch_b, lambda state: 0.0)
        self.assertEqual([item["intervention_id"] for item in result["common_interventions"]], [common.intervention_id])
        self.assertEqual([item["intervention_id"] for item in result["novel_interventions_in_b"]], [novel.intervention_id])

    def test_regret_returns_zero_when_actual_matches_branch(self) -> None:
        store = self._goal_store()
        goal = self._goal("Ship")
        store.register(goal)
        branch = self._branch(
            "state",
            predictions={"goal_node": {"value": 1.0, "goal_id": goal.goal_id, "goal_score": 1.0}},
        )
        self.assertEqual(regret({"goal_node": 1.0, "progress": 1.0}, branch, store), 0.0)

    def test_regret_returns_positive_when_alternative_had_higher_utility(self) -> None:
        store = self._goal_store()
        goal = self._goal("Ship")
        store.register(goal)
        branch = self._branch(
            "state",
            predictions={"goal_node": {"value": 1.0, "goal_id": goal.goal_id, "goal_score": 1.0}},
            utility=1.0,
        )
        self.assertGreater(regret({"progress": 0.2}, branch, store), 0.0)

    def test_merge_promotes_branch_to_actual_and_marks_merged(self) -> None:
        engine = self._engine()
        branch = self._branch("state", predictions={"n": {"value": 4.0}})
        engine.register_branch(branch)
        promoted = merge(branch, {"n": 1.0})
        self.assertEqual(promoted["n"], 4.0)
        self.assertEqual(engine.get(branch.branch_id).status, "merged")  # type: ignore[union-attr]

    def test_prune_low_probability_removes_weak_branches(self) -> None:
        engine = self._engine()
        weak = self._branch("state", probability=0.05)
        strong = self._branch("state", probability=0.8, predictions={"n": {"value": 2}})
        engine.register_branch(weak)
        engine.register_branch(strong)
        self.assertEqual(prune_low_probability(engine, min_weight=0.1), 1)
        self.assertEqual([branch.branch_id for branch in engine.list_active()], [strong.branch_id])
        self.assertEqual(engine.get(weak.branch_id).status, "rejected")  # type: ignore[union-attr]

    def test_top_alternatives_sorted_correctly(self) -> None:
        engine = self._engine()
        goal_id = "goal_ship"
        low = self._branch("state", predictions={"g": {"value": 0.2, "goal_id": goal_id, "goal_score": 0.2}}, utility=0.2)
        high = self._branch("state", predictions={"g": {"value": 0.9, "goal_id": goal_id, "goal_score": 0.9}}, utility=0.9)
        engine.register_branch(low)
        engine.register_branch(high)
        self.assertEqual([branch.branch_id for branch in top_alternatives(engine, goal_id)], [high.branch_id, low.branch_id])

    def test_imagine_for_goal_generates_branches_advancing_the_goal(self) -> None:
        graph, _nodes, goal, _goal_store = self._goal_graph()
        branches = imagine_for_goal(goal.goal_id, {"progress": 0.1}, graph, num_branches=3)
        self.assertGreaterEqual(len(branches), 1)
        self.assertGreater(branches[0].utility_estimate, 0.1)  # type: ignore[arg-type]

    def test_high_utility_branch_flags_goal_with_promising_branch_ids(self) -> None:
        graph, nodes, goal, goal_store = self._goal_graph(target=1)
        branch = imagine(
            {"progress": 0.1},
            [Intervention(target_node_id=nodes["source"].node_id, new_value=2.0, rationale="boost")],
            graph,
        )
        loaded = goal_store.get(goal.goal_id)
        self.assertIn(branch.branch_id, loaded.metadata["promising_branch_ids"])  # type: ignore[union-attr]

    def test_surprise_matching_branch_prediction_increases_probability_weight(self) -> None:
        engine = self._engine()
        branch = self._branch("state", probability=0.4, predictions={"n": {"value": "landed"}})
        engine.register_branch(branch)
        updated = engine.apply_surprise(Surprise("n", "missed", "landed", 0.8))
        self.assertEqual(len(updated), 1)
        self.assertGreater(engine.get(branch.branch_id).probability_weight, 0.4)  # type: ignore[union-attr]

    def test_intervene_on_causal_graph_auto_creates_counterfactual_branch(self) -> None:
        graph, nodes, _goal, _goal_store = self._goal_graph()
        engine = self._engine()
        graph.counterfactual_engine = engine
        intervene(graph, nodes["source"].node_id, 2.0)
        self.assertEqual(len(engine.list_active()), 1)
        self.assertEqual(engine.list_active()[0].interventions[0].target_node_id, nodes["source"].node_id)

    def test_list_active_filters_explored_rejected_merged(self) -> None:
        engine = self._engine()
        active = self._branch("state", predictions={"a": {"value": 1}})
        explored = replace(self._branch("state", predictions={"b": {"value": 2}}), status="explored")
        rejected = replace(self._branch("state", predictions={"c": {"value": 3}}), status="rejected")
        merged = replace(self._branch("state", predictions={"d": {"value": 4}}), status="merged")
        for branch in (active, explored, rejected, merged):
            engine.register_branch(branch)
        self.assertEqual([branch.branch_id for branch in engine.list_active()], [active.branch_id])

    def test_branches_from_filters_by_parent_state_hash(self) -> None:
        engine = self._engine()
        parent_a = state_content_hash({"a": 1})
        parent_b = state_content_hash({"b": 1})
        branch_a = self._branch(parent_a)
        branch_b = self._branch(parent_b)
        engine.register_branch(branch_a)
        engine.register_branch(branch_b)
        self.assertEqual([branch.branch_id for branch in engine.branches_from(parent_a)], [branch_a.branch_id])

    def test_mcpfs_counterfactual_lists_branches(self) -> None:
        fs, _gate, engine, _graph, _goal_store, _nodes = self._counterfactual_fs()
        branch = self._branch("state")
        engine.register_branch(branch)
        self.assertIn(branch.branch_id, json.loads(str(fs.cat("/counterfactual"))))

    def test_mcpfs_post_counterfactual_imagine_requires_capability(self) -> None:
        fs, gate, engine, _graph, _goal_store, nodes = self._counterfactual_fs()
        fs.write(
            "/counterfactual/imagine",
            json.dumps(
                {
                    "actual_state": {"progress": 0.0},
                    "interventions": [
                        {
                            "target_node_id": nodes["source"].node_id,
                            "new_value": 2.0,
                            "intervention_kind": "set",
                            "rationale": "boost",
                        }
                    ],
                }
            ),
            self._counterfactual_token(gate),
        )
        self.assertEqual(len(engine.list_active()), 1)

    def test_mcpfs_post_counterfactual_imagine_denied_without_capability(self) -> None:
        fs, _gate, _engine, _graph, _goal_store, nodes = self._counterfactual_fs()
        with self.assertRaises(McpfsPermissionDenied):
            fs.write(
                "/counterfactual/imagine",
                json.dumps(
                    {
                        "actual_state": {"progress": 0.0},
                        "interventions": [
                            {
                                "target_node_id": nodes["source"].node_id,
                                "new_value": 2.0,
                                "intervention_kind": "set",
                                "rationale": "boost",
                            }
                        ],
                    }
                ),
            )

    def test_v0runtime_imagine_helper_round_trips(self) -> None:
        runtime = V0Runtime.boot({"__base_dir__": str(self.tmp_path)})
        self.addCleanup(runtime.shutdown)
        nodes, _goal = self._install_runtime_goal_graph(runtime)
        branch = runtime.imagine(
            [Intervention(target_node_id=nodes["source"].node_id, new_value=2.0, rationale="boost")],
            {"progress": 0.0},
        )
        self.assertIsNotNone(runtime.counterfactual_engine.get(branch.branch_id))

    def test_v0runtime_regret_returns_float(self) -> None:
        runtime = V0Runtime.boot({"__base_dir__": str(self.tmp_path)})
        self.addCleanup(runtime.shutdown)
        nodes, _goal = self._install_runtime_goal_graph(runtime)
        branch = runtime.imagine(
            [Intervention(target_node_id=nodes["source"].node_id, new_value=2.0, rationale="boost")],
            {"progress": 0.0},
        )
        value = runtime.regret(branch.branch_id, {"progress": 0.1})
        self.assertIsInstance(value, float)

    def _engine(self) -> CounterfactualEngine:
        engine = CounterfactualEngine(self.tmp_path / f"counterfactual_{len(getattr(self, '_cleanups', []))}.sqlite")
        self.addCleanup(engine.close)
        return engine

    def _goal_store(self) -> GoalStore:
        store = GoalStore(self.tmp_path / f"goals_{len(getattr(self, '_cleanups', []))}.sqlite")
        self.addCleanup(store.close)
        return store

    def _goal(self, description: str, target: float = 1.0) -> Goal:
        return Goal(
            description,
            {"kind": "max", "metric": "progress", "target_value": target},
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )

    def _branch(
        self,
        parent_hash: str,
        *,
        interventions: tuple[Intervention, ...] | None = None,
        predictions: dict | None = None,
        utility: float | None = None,
        probability: float = 0.5,
    ) -> CounterfactualBranch:
        if not parent_hash.startswith("state_"):
            parent_hash = state_content_hash({"name": parent_hash})
        prediction_payload = predictions or {"node_a": {"value": 1}}
        first_node = sorted(prediction_payload)[0]
        first_prediction = prediction_payload[first_node]
        first_value = first_prediction.get("value") if isinstance(first_prediction, dict) else first_prediction
        return CounterfactualBranch(
            parent_state_hash=parent_hash,
            interventions=interventions or (Intervention(target_node_id=str(first_node), new_value=first_value, rationale="test"),),
            utility_estimate=utility,
            probability_weight=probability,
            causal_predictions=prediction_payload,
            created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        )

    def _goal_graph(self, target: float = 1.0) -> tuple[CausalGraph, dict[str, CausalNode], Goal, GoalStore]:
        goal_store = self._goal_store()
        goal = self._goal("Ship", target=target)
        goal_store.register(goal)
        graph = CausalGraph(self.tmp_path / f"causal_{len(getattr(self, '_cleanups', []))}.sqlite", goal_store=goal_store)
        self.addCleanup(graph.close)
        nodes = {
            "source": CausalNode(kind="event", referent_id="event_source", description="source"),
            "middle": CausalNode(kind="event", referent_id="event_middle", description="middle"),
            "goal": CausalNode(kind="goal", referent_id=goal.goal_id, description="ship goal"),
        }
        for node in nodes.values():
            graph.register_node(node)
        assert_cause(graph, nodes["source"].node_id, nodes["middle"].node_id, "source affects middle", 0.5, "asserted", 0.8)
        assert_cause(graph, nodes["middle"].node_id, nodes["goal"].node_id, "middle affects goal", 1.0, "asserted", 0.8)
        return graph, nodes, goal, goal_store

    def _counterfactual_fs(
        self,
    ) -> tuple[Mcpfs, CapabilityGate, CounterfactualEngine, CausalGraph, GoalStore, dict[str, CausalNode]]:
        graph, nodes, _goal, goal_store = self._goal_graph()
        engine = self._engine()
        graph.counterfactual_engine = engine
        gate = CapabilityGate(signing_key=b"counterfactual-test-key-32!!!")
        authorizer = McpfsAuthorizer(gate=gate)
        root = DirNode("", authorizer=authorizer)
        root.add(counterfactual_dir(engine, graph, goal_store, authorizer))
        return Mcpfs(root, authorizer=authorizer), gate, engine, graph, goal_store, nodes

    def _install_runtime_goal_graph(self, runtime: V0Runtime) -> tuple[dict[str, CausalNode], Goal]:
        goal = runtime.intend("Ship", {"kind": "max", "metric": "progress", "target_value": 1.0})
        nodes = {
            "source": CausalNode(kind="event", referent_id="event_source", description="source"),
            "goal": CausalNode(kind="goal", referent_id=goal.goal_id, description="ship goal"),
        }
        for node in nodes.values():
            runtime.causal_graph.register_node(node)
        runtime.assert_cause(nodes["source"].node_id, nodes["goal"].node_id, "source ships", 1.0, "asserted", 0.8)
        return nodes, goal

    @staticmethod
    def _counterfactual_token(gate: CapabilityGate) -> str:
        return gate.issue(
            subject="agent:test",
            adapter="mcpfs",
            allowed_actions=("counterfactual:imagine", "counterfactual:explore", "counterfactual:merge"),
            granted_capabilities=("counterfactual:imagine", "counterfactual:explore", "counterfactual:merge"),
        ).token_id


if __name__ == "__main__":
    unittest.main()
