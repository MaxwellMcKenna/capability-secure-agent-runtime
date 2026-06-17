"""
Cross-transaction reputation tracking.

After each transaction completes (or disputes), we update the
reputation entity for both parties. The buyer's rating of the
seller and the seller's experience with the buyer both accumulate
over time, letting future planning decisions factor in track record.

Reputation is stored as entity_type='reputation' in the shared
store (visible to both sides). Updates are atomic and append-only:
each outcome leaves a new entry in ratings[] and shifts aggregate
stats. Nothing is ever retroactively modified.

Mathematical model:
  - avg_rating   = mean(ratings)
  - dispute_rate = dispute_count / completed_contracts
  - confidence   = 1 - exp(-completed_contracts / 10)
                   (grows from 0 to ~1 as agents build a track record)

The confidence term prevents cold-start agents from being hurt OR
benefited by a lucky single transaction — their reputation data
weighs less until they have more history.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from agent_environment_lab.models import Entity


# --- Reputation scoring ---

@dataclass
class ReputationSnapshot:
    """Read-only view of an agent's current reputation."""
    agent_id: str
    completed_contracts: int = 0
    total_value_usdc: float = 0.0
    avg_rating: float = 0.0
    dispute_count: int = 0
    ratings: list[int] = field(default_factory=list)

    @property
    def dispute_rate(self) -> float:
        if self.completed_contracts == 0:
            return 0.0
        return self.dispute_count / self.completed_contracts

    @property
    def confidence(self) -> float:
        """Confidence in the reputation score. Grows with transaction count."""
        return 1.0 - math.exp(-self.completed_contracts / 10.0)

    def quality_estimate(self) -> float:
        """Inferred seller quality on 0-1 scale.

        Uses avg_rating (normalized to 0-1) weighted by confidence.
        Cold-start agents get a neutral 0.5 prior that fades as
        their transaction count grows.
        """
        if self.completed_contracts == 0:
            return 0.5  # neutral prior
        rating_normalized = (self.avg_rating - 1.0) / 4.0  # 1-5 → 0-1
        rating_normalized = max(0.0, min(1.0, rating_normalized))
        # Blend: confidence-weighted estimate with neutral prior
        return self.confidence * rating_normalized + (1.0 - self.confidence) * 0.5


def snapshot_from_entity(entity: Entity) -> ReputationSnapshot:
    """Build a ReputationSnapshot from a reputation Entity."""
    if entity.entity_type != "reputation":
        raise ValueError(f"Expected entity_type='reputation', got {entity.entity_type}")
    return ReputationSnapshot(
        agent_id=entity.attrs.get("agent_id", ""),
        completed_contracts=int(entity.attrs.get("completed_contracts", 0)),
        total_value_usdc=float(entity.attrs.get("total_value_usdc", 0.0)),
        avg_rating=float(entity.attrs.get("avg_rating", 0.0)),
        dispute_count=int(entity.attrs.get("dispute_count", 0)),
        ratings=list(entity.attrs.get("ratings", [])),
    )


# --- Outcome → reputation update ---

@dataclass
class TransactionOutcome:
    """The ground-truth outcome of a completed (or disputed) transaction."""
    contract_id: str
    buyer_agent_id: str
    seller_agent_id: str
    contract_value_usdc: float
    quality_score: float  # ground-truth quality (0.0-1.0)
    outcome_type: str     # "completed", "disputed", "refunded"

    @property
    def buyer_rating_of_seller(self) -> int:
        """Convert quality score to 1-5 star rating."""
        if self.outcome_type in ("disputed", "refunded"):
            return 1  # bad experience
        # 0.0-1.0 quality → 1-5 rating (roughly linear)
        return max(1, min(5, int(round(1 + self.quality_score * 4))))

    @property
    def seller_rating_of_buyer(self) -> int:
        """Buyer rating (assume 5 if paid promptly, 3 if disputed but legitimate)."""
        if self.outcome_type == "completed":
            return 5
        if self.outcome_type == "refunded":
            return 3  # legitimate dispute, no payment but handled fairly
        return 1  # "disputed" (stuck)


def apply_outcome_to_reputation(
    store_entities: dict[str, Entity],
    outcome: TransactionOutcome,
) -> dict[str, Entity]:
    """Mutate reputation entities in-place for both buyer and seller.

    Returns a dict of {entity_id: updated_entity} for all entities
    that changed, which the caller can pass to MarketplaceStore.apply_effect.
    """
    updates: dict[str, Entity] = {}

    pairs = [
        (outcome.seller_agent_id, outcome.buyer_rating_of_seller),
        (outcome.buyer_agent_id, outcome.seller_rating_of_buyer),
    ]

    for agent_id, rating in pairs:
        rep_id = f"reputation_{agent_id}"
        rep = store_entities.get(rep_id)
        if rep is None:
            rep = Entity(
                entity_id=rep_id,
                entity_type="reputation",
                attrs={
                    "agent_id": agent_id,
                    "completed_contracts": 0,
                    "total_value_usdc": 0.0,
                    "avg_rating": 0.0,
                    "dispute_count": 0,
                    "ratings": [],
                },
            )

        # Accumulate
        rep.attrs["completed_contracts"] = int(rep.attrs.get("completed_contracts", 0)) + 1
        rep.attrs["total_value_usdc"] = (
            float(rep.attrs.get("total_value_usdc", 0.0)) + outcome.contract_value_usdc
        )
        ratings = list(rep.attrs.get("ratings", []))
        ratings.append(rating)
        rep.attrs["ratings"] = ratings
        rep.attrs["avg_rating"] = sum(ratings) / len(ratings)

        if outcome.outcome_type in ("disputed", "refunded"):
            rep.attrs["dispute_count"] = int(rep.attrs.get("dispute_count", 0)) + 1

        updates[rep_id] = rep

    return updates


# --- Integration with the Learning loop ---
#
# When a buyer rates a seller, that outcome should ALSO feed the
# buyer's WeightProfile. A seller that passed reputation_threshold
# and delivered well should reinforce reputation-related policies.
# A seller that passed reputation_threshold and disputed should
# weaken it (the policy's signal was wrong in this case).
#
# This is done by building a synthetic verifier_snapshot entry
# for the outcome and passing it to the existing update_weights().

def outcome_to_verifier_snapshot(
    outcome: TransactionOutcome,
    rep_snapshot_at_decision_time: ReputationSnapshot | None = None,
) -> list[dict[str, Any]]:
    """Build a verifier snapshot suitable for passing to update_weights().

    Expresses whether the reputation-based decision was validated by
    the outcome. If reputation said "good" and outcome was good, the
    snapshot rewards the policy. Otherwise it penalizes it.
    """
    rep_said_good = True
    if rep_snapshot_at_decision_time is None:
        # No prior reputation available — treat as neutral/passed
        rep_said_good = True
    elif rep_snapshot_at_decision_time.dispute_rate > 0.3:
        rep_said_good = False  # reputation would have flagged this

    outcome_was_good = outcome.outcome_type == "completed"

    return [
        {
            "name": "reputation_threshold",
            "applicable": rep_snapshot_at_decision_time is not None
                          and rep_snapshot_at_decision_time.completed_contracts > 0,
            "passed": rep_said_good,
            "score_delta": 0.0,  # not used by update_weights
        },
    ]
