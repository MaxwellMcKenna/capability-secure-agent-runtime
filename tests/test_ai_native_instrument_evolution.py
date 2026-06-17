"""
Tests for the instrument evolution engine.

Uses fake mutator and evaluator callables; no network calls.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from src.agent_environment_lab.ai_native.instrument_evolution import (
    InstrumentVariant,
    EvolutionRun,
    EvolutionEngine,
)


def _generate_id() -> str:
    return str(uuid.uuid4())


def test_winner_chosen_by_score() -> None:
    """Verify that the variant with the highest score is selected as winner."""
    # Provider returns variants with fixed scores
    scores = iter([10.0, 20.0, 30.0])

    def provider() -> InstrumentVariant:
        return InstrumentVariant(
            variant_id=_generate_id(),
            parent_id=None,
            generation=0,
            score=0.0,
        )

    def mutator(parent: InstrumentVariant) -> InstrumentVariant:
        return InstrumentVariant(
            variant_id=_generate_id(),
            parent_id=parent.variant_id,
            generation=parent.generation + 1,
            score=0.0,
        )

    def evaluator(variant: InstrumentVariant) -> float:
        return next(scores)

    engine = EvolutionEngine(provider=provider, mutator=mutator, evaluator=evaluator)
    result = engine.run(population_size=3, generations=1)

    # The winner should have the highest score (30.0)
    assert result.winner_id is not None
    winner = next(v for v in result.variants if v.variant_id == result.winner_id)
    assert winner.score == 30.0


def test_lineage_recorded() -> None:
    """Verify that lineage tracks the winner of each generation."""
    # Use deterministic scores so we know the winner
    score_counter = iter(range(100, 0, -1))  # descending scores

    def provider() -> InstrumentVariant:
        return InstrumentVariant(
            variant_id=_generate_id(),
            parent_id=None,
            generation=0,
            score=0.0,
        )

    def mutator(parent: InstrumentVariant) -> InstrumentVariant:
        return InstrumentVariant(
            variant_id=_generate_id(),
            parent_id=parent.variant_id,
            generation=parent.generation + 1,
            score=0.0,
        )

    def evaluator(variant: InstrumentVariant) -> float:
        return next(score_counter)

    engine = EvolutionEngine(provider=provider, mutator=mutator, evaluator=evaluator)
    result = engine.run(population_size=2, generations=2)

    # Lineage should have 3 entries (gen 0 winner + gen 1 winner + gen 2 winner)
    assert len(result.lineage) == 3
    # Each entry should be a valid variant id
    for vid in result.lineage:
        assert any(v.variant_id == vid for v in result.variants)


def test_failed_variants_retained() -> None:
    """Verify that failed variants are retained in the result."""
    call_count = 0

    def provider() -> InstrumentVariant:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise ValueError("provider failure")
        return InstrumentVariant(
            variant_id=_generate_id(),
            parent_id=None,
            generation=0,
            score=0.0,
        )

    def mutator(parent: InstrumentVariant) -> InstrumentVariant:
        return InstrumentVariant(
            variant_id=_generate_id(),
            parent_id=parent.variant_id,
            generation=parent.generation + 1,
            score=0.0,
        )

    def evaluator(variant: InstrumentVariant) -> float:
        return 1.0

    engine = EvolutionEngine(provider=provider, mutator=mutator, evaluator=evaluator)
    result = engine.run(population_size=2, generations=1)

    # Should have 4 variants total (2 gen0 + 2 gen1)
    assert len(result.variants) == 4
    # One variant should be failed
    failed = [v for v in result.variants if v.failed]
    assert len(failed) == 1
    assert failed[0].error == "provider failure"
    # Winner should be a non-failed variant
    assert result.winner_id is not None
    winner = next(v for v in result.variants if v.variant_id == result.winner_id)
    assert not winner.failed
