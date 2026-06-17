"""
Instrument evolution engine.

Provides InstrumentVariant, EvolutionRun, and EvolutionEngine
for generating, evaluating, and selecting instrument variants
through an evolutionary loop.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class InstrumentVariant:
    """A single instrument variant produced during evolution."""
    variant_id: str
    parent_id: str | None
    generation: int
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)
    failed: bool = False
    error: str = ""


@dataclass
class EvolutionRun:
    """Record of a complete evolution run."""
    run_id: str
    initial_variant_id: str
    generations: int
    variants: list[InstrumentVariant]
    winner_id: str | None
    lineage: list[str]


class EvolutionEngine:
    """
    Evolution loop over instrument variants.

    Takes a provider (generates variants), a mutator (creates new variants
    from existing ones), and an evaluator (scores variants). Runs for a
    specified number of generations, selecting the best variant each round.
    """

    def __init__(
        self,
        provider: Callable[[], InstrumentVariant],
        mutator: Callable[[InstrumentVariant], InstrumentVariant],
        evaluator: Callable[[InstrumentVariant], float],
    ) -> None:
        self._provider = provider
        self._mutator = mutator
        self._evaluator = evaluator

    def run(
        self,
        population_size: int = 5,
        generations: int = 3,
    ) -> EvolutionRun:
        """
        Run the evolution loop.

        Args:
            population_size: Number of variants to generate per generation.
            generations: Number of generations to evolve.

        Returns:
            An EvolutionRun with all variants, winner, and lineage.
        """
        run_id = _generate_id()
        all_variants: list[InstrumentVariant] = []
        lineage: list[str] = []

        # Generation 0: initial population from provider
        initial_variants: list[InstrumentVariant] = []
        for _ in range(population_size):
            try:
                variant = self._provider()
                variant.generation = 0
                variant.score = self._evaluator(variant)
            except Exception as e:
                variant = InstrumentVariant(
                    variant_id=_generate_id(),
                    parent_id=None,
                    generation=0,
                    score=0.0,
                    failed=True,
                    error=str(e),
                )
            initial_variants.append(variant)
            all_variants.append(variant)

        # Select winner of generation 0
        winner = self._select_winner(initial_variants)
        initial_winner_id = winner.variant_id
        lineage.append(initial_winner_id)

        # Subsequent generations: mutate the winner
        for gen in range(1, generations + 1):
            gen_variants: list[InstrumentVariant] = []
            for _ in range(population_size):
                try:
                    variant = self._mutator(winner)
                    variant.parent_id = winner.variant_id
                    variant.generation = gen
                    variant.score = self._evaluator(variant)
                except Exception as e:
                    variant = InstrumentVariant(
                        variant_id=_generate_id(),
                        parent_id=winner.variant_id,
                        generation=gen,
                        score=0.0,
                        failed=True,
                        error=str(e),
                    )
                gen_variants.append(variant)
                all_variants.append(variant)

            # Select winner of this generation
            winner = self._select_winner(gen_variants)
            lineage.append(winner.variant_id)

        return EvolutionRun(
            run_id=run_id,
            initial_variant_id=initial_winner_id,
            generations=generations,
            variants=all_variants,
            winner_id=winner.variant_id,
            lineage=lineage,
        )

    def _select_winner(
        self, variants: Sequence[InstrumentVariant]
    ) -> InstrumentVariant:
        """Select the variant with the highest score (non-failed variants only)."""
        candidates = [v for v in variants if not v.failed]
        if not candidates:
            # If all failed, return the first variant (will have score 0)
            return variants[0]
        return max(candidates, key=lambda v: v.score)
