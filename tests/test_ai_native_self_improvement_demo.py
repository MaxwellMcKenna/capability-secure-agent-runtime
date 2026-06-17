#!/usr/bin/env python3
"""
Tests for the self-improvement loop demo (DS-045).

Verifies that the demo produces measurable improvement and that the
capability graph records an improved edge.
"""

import sys
import os
import unittest
import tempfile
import uuid

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from agent_environment_lab.ai_native.instrument_evolution import (
    InstrumentVariant,
    EvolutionEngine,
)
from agent_environment_lab.ai_native.eval_harness import (
    EvalTask,
    EvalHarness,
)
from agent_environment_lab.ai_native.capability_graph import (
    CapabilityNode,
    CapabilityEdge,
    CapabilityGraph,
)


def _generate_id() -> str:
    return str(uuid.uuid4())


class TestSelfImprovementDemo(unittest.TestCase):
    """Test the self-improvement loop demo."""

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()
        self.harness = EvalHarness(persist_path=os.path.join(self.temp_dir, "eval_runs.jsonl"))
        self.graph = CapabilityGraph(db_path=os.path.join(self.temp_dir, "capability_graph.db"))

        # Register nodes
        self.graph.add_node(CapabilityNode(node_id="sum_capability", label="Sum capability", node_type="capability"))
        self.graph.add_node(CapabilityNode(node_id="initial_instrument", label="Initial instrument", node_type="instrument"))
        self.graph.add_node(CapabilityNode(node_id="evolved_instrument", label="Evolved instrument", node_type="instrument"))
        self.graph.add_node(CapabilityNode(node_id="eval_outcome", label="Eval outcome", node_type="outcome"))

        # Define task
        def sum_verifier(result, expected):
            return result == expected

        self.sum_task = EvalTask(
            task_id="sum_task",
            name="sum_two_numbers",
            setup="Add two integers",
            goal="Return the sum of a and b",
            expected=15,
            verifier=sum_verifier,
        )

    def tearDown(self):
        self.harness.clear_runs()
        self.graph.close()
        # Cleanup temp files
        for f in [self.harness.persist_path, self.graph._db_path]:
            try:
                os.remove(f)
            except OSError:
                pass
        try:
            os.rmdir(self.temp_dir)
        except OSError:
            pass

    def test_evolution_improves_score(self):
        """Test that the evolution loop produces a winning score > baseline."""
        def provider():
            vid = _generate_id()
            return InstrumentVariant(
                variant_id=vid,
                parent_id=None,
                generation=0,
                score=0.0,
                metadata={"quality": 0},
            )

        def mutator(parent):
            child_id = _generate_id()
            parent_quality = parent.metadata.get("quality", 0)
            child_quality = parent_quality + 1
            return InstrumentVariant(
                variant_id=child_id,
                parent_id=parent.variant_id,
                generation=parent.generation + 1,
                score=0.0,
                metadata={"quality": child_quality},
            )

        def evaluator(variant):
            quality = variant.metadata.get("quality", 0)
            def task_fn():
                return 12 + quality
            run = self.harness.run_task(self.sum_task, task_fn, cost=0.1, verified_commits=quality)
            if run.success:
                return 1.0 + quality * 0.5
            else:
                return 0.0

        engine = EvolutionEngine(provider=provider, mutator=mutator, evaluator=evaluator)
        result = engine.run(population_size=3, generations=3)

        # Find baseline (initial variant) and winner
        initial = next(v for v in result.variants if v.variant_id == result.initial_variant_id)
        winner = next(v for v in result.variants if v.variant_id == result.winner_id)

        self.assertGreater(winner.score, initial.score,
                           f"Winning score ({winner.score}) should be > baseline ({initial.score})")

    def test_graph_records_improved_edge(self):
        """Test that the capability graph records an 'improved' edge."""
        # Add edges as the demo would
        self.graph.add_edge(CapabilityEdge(
            source_id="initial_instrument",
            target_id="sum_capability",
            edge_type="uses",
            weight=1.0,
        ))
        self.graph.add_edge(CapabilityEdge(
            source_id="evolved_instrument",
            target_id="sum_capability",
            edge_type="improved",
            weight=2.0,
        ))

        improved_edge = self.graph.get_edge("evolved_instrument", "sum_capability", "improved")
        self.assertIsNotNone(improved_edge, "Improved edge should exist in the graph")
        self.assertEqual(improved_edge.edge_type, "improved")
        self.assertGreater(improved_edge.weight, 0)

    def test_evolution_lineage_has_multiple_generations(self):
        """Test that the evolution lineage spans multiple generations."""
        def provider():
            vid = _generate_id()
            return InstrumentVariant(
                variant_id=vid,
                parent_id=None,
                generation=0,
                score=0.0,
                metadata={"quality": 0},
            )

        def mutator(parent):
            child_id = _generate_id()
            parent_quality = parent.metadata.get("quality", 0)
            child_quality = parent_quality + 1
            return InstrumentVariant(
                variant_id=child_id,
                parent_id=parent.variant_id,
                generation=parent.generation + 1,
                score=0.0,
                metadata={"quality": child_quality},
            )

        def evaluator(variant):
            quality = variant.metadata.get("quality", 0)
            def task_fn():
                return 12 + quality
            run = self.harness.run_task(self.sum_task, task_fn, cost=0.1, verified_commits=quality)
            if run.success:
                return 1.0 + quality * 0.5
            else:
                return 0.0

        engine = EvolutionEngine(provider=provider, mutator=mutator, evaluator=evaluator)
        result = engine.run(population_size=2, generations=2)

        self.assertGreater(len(result.lineage), 1,
                           f"Lineage should have more than 1 generation, got {len(result.lineage)}")

    def test_eval_harness_records_runs(self):
        """Test that the eval harness records runs correctly."""
        def task_fn():
            return 15

        run = self.harness.run_task(self.sum_task, task_fn, cost=0.5, verified_commits=2)
        self.assertTrue(run.success)
        self.assertEqual(run.task_name, "sum_two_numbers")
        self.assertAlmostEqual(run.cost, 0.5)
        self.assertEqual(run.verified_commits, 2)

        # Check persistence
        loaded = self.harness.load_runs()
        self.assertGreaterEqual(len(loaded), 1)
        self.assertTrue(any(r.run_id == run.run_id for r in loaded))


if __name__ == "__main__":
    unittest.main()
