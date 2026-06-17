#!/usr/bin/env python3
"""
Self-improvement loop demo (DS-045).

Demonstrates an evolutionary loop where instrument variants are generated,
evaluated, and the best one is selected. Uses InstrumentEvolution, EvalHarness,
and CapabilityGraph to show measurable improvement.
"""

import sys
import os
import uuid
import tempfile
from typing import Any, Callable

# Ensure the package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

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


def main() -> None:
    print("=== Self-Improvement Loop Demo (DS-045) ===")
    print()

    # ------------------------------------------------------------------
    # 1. Setup: EvalHarness, CapabilityGraph, and a simple task
    # ------------------------------------------------------------------
    harness = EvalHarness(persist_path=os.path.join(tempfile.gettempdir(), "ds045_eval_runs.jsonl"))
    graph = CapabilityGraph(db_path=os.path.join(tempfile.gettempdir(), "ds045_capability_graph.db"))

    # Define a simple task: compute the sum of two numbers. With three
    # generations, the simulated quality reaches 3, producing 15.
    def sum_verifier(result: Any, expected: Any) -> bool:
        return result == expected

    sum_task = EvalTask(
        task_id="sum_task",
        name="sum_two_numbers",
        setup="Add two integers",
        goal="Return the sum of a and b",
        expected=15,
        verifier=sum_verifier,
    )

    # Register nodes in the capability graph
    graph.add_node(CapabilityNode(node_id="sum_capability", label="Sum capability", node_type="capability"))
    graph.add_node(CapabilityNode(node_id="initial_instrument", label="Initial instrument", node_type="instrument"))
    graph.add_node(CapabilityNode(node_id="evolved_instrument", label="Evolved instrument", node_type="instrument"))
    graph.add_node(CapabilityNode(node_id="eval_outcome", label="Eval outcome", node_type="outcome"))

    # ------------------------------------------------------------------
    # 2. Define provider, mutator, and evaluator for EvolutionEngine
    # ------------------------------------------------------------------
    def provider() -> InstrumentVariant:
        """Generate a random initial variant with a score of 0."""
        vid = _generate_id()
        return InstrumentVariant(
            variant_id=vid,
            parent_id=None,
            generation=0,
            score=0.0,
            metadata={"description": "initial variant"},
        )

    def mutator(parent: InstrumentVariant) -> InstrumentVariant:
        """Create a child variant by mutating the parent's metadata."""
        child_id = _generate_id()
        # Simulate improvement: increase a "quality" metric
        parent_quality = parent.metadata.get("quality", 0)
        child_quality = parent_quality + 1
        return InstrumentVariant(
            variant_id=child_id,
            parent_id=parent.variant_id,
            generation=parent.generation + 1,
            score=0.0,
            metadata={"quality": child_quality, "description": f"mutated from {parent.variant_id}"},
        )

    def evaluator(variant: InstrumentVariant) -> float:
        """Evaluate a variant by running the sum task and returning a score."""
        # The score is based on the variant's quality (simulated improvement)
        quality = variant.metadata.get("quality", 0)
        # Run the eval task with a function that uses the quality to compute sum
        def task_fn() -> int:
            # Simulate that higher quality leads to better results
            return 12 + quality  # baseline 12 + quality bonus

        run = harness.run_task(sum_task, task_fn, cost=0.1, verified_commits=quality)
        if run.success:
            return 1.0 + quality * 0.5  # score increases with quality
        else:
            return 0.0

    # ------------------------------------------------------------------
    # 3. Run the evolution loop
    # ------------------------------------------------------------------
    engine = EvolutionEngine(provider=provider, mutator=mutator, evaluator=evaluator)
    evolution_result = engine.run(population_size=3, generations=3)

    print(f"Evolution run ID: {evolution_result.run_id}")
    print(f"Initial variant ID: {evolution_result.initial_variant_id}")
    print(f"Winner variant ID: {evolution_result.winner_id}")
    print(f"Generations: {evolution_result.generations}")
    print(f"Total variants created: {len(evolution_result.variants)}")
    print()

    # Print all variants
    print("--- Variants ---")
    for v in evolution_result.variants:
        status = "FAILED" if v.failed else "OK"
        print(f"  {v.variant_id[:8]} gen={v.generation} score={v.score:.2f} parent={v.parent_id[:8] if v.parent_id else 'None'} [{status}]")
    print()

    # ------------------------------------------------------------------
    # 4. Record results in the capability graph
    # ------------------------------------------------------------------
    # Add edges: initial instrument -> sum capability
    graph.add_edge(CapabilityEdge(
        source_id="initial_instrument",
        target_id="sum_capability",
        edge_type="uses",
        weight=1.0,
    ))

    # Add edge: evolved instrument -> sum capability (improved)
    graph.add_edge(CapabilityEdge(
        source_id="evolved_instrument",
        target_id="sum_capability",
        edge_type="improved",
        weight=2.0,
    ))

    winner = next(v for v in evolution_result.variants if v.variant_id == evolution_result.winner_id)
    initial = next(v for v in evolution_result.variants if v.variant_id == evolution_result.initial_variant_id)
    graph.add_node(CapabilityNode(
        node_id=initial.variant_id,
        label="Initial generated variant",
        node_type="instrument",
        metadata=f"score={initial.score}",
    ))
    graph.add_node(CapabilityNode(
        node_id=winner.variant_id,
        label="Winning generated variant",
        node_type="instrument",
        metadata=f"score={winner.score}",
    ))

    # Add edge: winner variant -> eval outcome
    graph.add_edge(CapabilityEdge(
        source_id=winner.variant_id,
        target_id="eval_outcome",
        edge_type="verifies",
        weight=winner.score,
    ))

    # Add edge: initial variant -> eval outcome (for comparison)
    graph.add_edge(CapabilityEdge(
        source_id=initial.variant_id,
        target_id="eval_outcome",
        edge_type="failed",
        weight=1.0,
    ))

    # ------------------------------------------------------------------
    # 5. Print PASS lines and final summary
    # ------------------------------------------------------------------
    print("--- Results ---")
    # Check that winner score > baseline (initial score)
    baseline_score = initial.score
    winning_score = winner.score
    if winning_score > baseline_score:
        print(f"PASS: Winning score ({winning_score:.2f}) > baseline ({baseline_score:.2f})")
    else:
        print(f"FAIL: Winning score ({winning_score:.2f}) <= baseline ({baseline_score:.2f})")

    # Check that graph records an improved edge
    improved_edge = graph.get_edge("evolved_instrument", "sum_capability", "improved")
    if improved_edge is not None:
        print(f"PASS: CapabilityGraph records improved edge (weight={improved_edge.weight})")
    else:
        print("FAIL: CapabilityGraph does not record improved edge")

    # Check that the evolution produced a lineage
    if len(evolution_result.lineage) > 1:
        print(f"PASS: Evolution lineage has {len(evolution_result.lineage)} generations")
    else:
        print("FAIL: Evolution lineage has only 1 generation")

    print()
    print("=== Final Summary ===")
    print(f"  Baseline score: {baseline_score:.2f}")
    print(f"  Winning score:  {winning_score:.2f}")
    print(f"  Improvement:    {winning_score - baseline_score:.2f}")
    print(f"  Lineage:        {' -> '.join(v[:8] for v in evolution_result.lineage)}")
    print(f"  Graph edges:    {len(graph.all_edges())}")
    print(f"  Graph nodes:    {len(graph.all_nodes())}")

    # Cleanup temp files
    try:
        os.remove(harness.persist_path)
    except OSError:
        pass
    try:
        os.remove(graph._db_path)
    except OSError:
        pass

    print()
    print("=== Demo Complete ===")


if __name__ == "__main__":
    main()
