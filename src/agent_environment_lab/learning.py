"""
Learning loop: outcome feedback → policy weight adjustment.

After a plan is committed, we can observe what happened:
  - Did the reply bounce?
  - Did the person respond?
  - Was the plan later overridden by a human?
  - Did the staged decision sit unreviewed for too long?

These outcomes feed back into the policy weight profile. If a verifier
consistently lets through bad plans (passes but outcome is bad), its
reward shrinks and penalty grows. If a verifier blocks good plans
(fails but outcome would have been fine), its penalty shrinks.

The weight profile is a multiplier per policy rule, starting at 1.0.
After each observed outcome, weights shift by a small delta in the
direction the outcome suggests.

This is NOT reinforcement learning — it's a simple exponential moving
average of verifier accuracy. The system converges to weights that
reflect which policy rules are actually predictive of good outcomes
in this deployment context.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_environment_lab.models import VerifierResult


@dataclass
class Outcome:
    """An observed outcome after a plan was committed."""
    cycle_id: str
    outcome_type: str  # success, bounce, no_response, human_override, timeout
    detail: str = ""
    verifier_snapshot: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class WeightProfile:
    """Mutable, versioned policy weight multipliers."""
    weights: dict[str, float] = field(default_factory=dict)
    version: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def get(self, rule_name: str) -> float:
        return self.weights.get(rule_name, 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": dict(self.weights),
            "version": self.version,
        }


# How much to shift weights per outcome observation.
# Small values → slow convergence, stable. Large → fast, noisy.
LEARNING_RATE = 0.05

# Weight floor/ceiling to prevent runaway
WEIGHT_MIN = 0.3
WEIGHT_MAX = 3.0

# Outcome classifications
POSITIVE_OUTCOMES = {"success", "acknowledged", "resolved"}
NEGATIVE_OUTCOMES = {"bounce", "no_response", "human_override", "timeout", "escalated"}


def update_weights(
    profile: WeightProfile,
    outcome: Outcome,
    learning_rate: float = LEARNING_RATE,
) -> WeightProfile:
    """
    Adjust policy weights based on an observed outcome.

    Logic:
    - For each verifier that was applicable in the plan:
      - If the outcome was POSITIVE:
        - Verifiers that PASSED get a small reward boost (they were right to pass)
        - Verifiers that FAILED get a small penalty reduction (they were wrong to block)
      - If the outcome was NEGATIVE:
        - Verifiers that PASSED get a small reward reduction (they were wrong to pass)
        - Verifiers that FAILED get a small penalty boost (they were right to block)

    This nudges the weight profile toward verifiers that are actually
    predictive of good outcomes in this context.
    """
    is_positive = outcome.outcome_type in POSITIVE_OUTCOMES
    is_negative = outcome.outcome_type in NEGATIVE_OUTCOMES

    if not is_positive and not is_negative:
        return profile  # neutral outcome, no adjustment

    adjustments: dict[str, float] = {}

    for verifier in outcome.verifier_snapshot:
        name = verifier.get("name", "")
        applicable = verifier.get("applicable", False)
        passed = verifier.get("passed", False)

        if not applicable or not name:
            continue

        current = profile.get(name)
        delta = 0.0

        if is_positive and passed:
            # Verifier passed, outcome good → reinforce (slight boost)
            delta = learning_rate
        elif is_positive and not passed:
            # Verifier failed, outcome good → it was wrong to penalize (reduce weight)
            delta = -learning_rate
        elif is_negative and passed:
            # Verifier passed, outcome bad → it was wrong to reward (reduce weight)
            delta = -learning_rate
        elif is_negative and not passed:
            # Verifier failed, outcome bad → it was right to block (boost)
            delta = learning_rate

        new_weight = max(WEIGHT_MIN, min(WEIGHT_MAX, current + delta))
        if new_weight != current:
            adjustments[name] = new_weight

    if adjustments:
        profile.weights.update(adjustments)
        profile.version += 1
        profile.history.append({
            "version": profile.version,
            "cycle_id": outcome.cycle_id,
            "outcome": outcome.outcome_type,
            "adjustments": {k: round(v, 3) for k, v in adjustments.items()},
        })

    return profile


def save_profile(profile: WeightProfile, path: Path) -> None:
    """Save weight profile to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "weights": {k: round(v, 4) for k, v in profile.weights.items()},
        "version": profile.version,
        "history": profile.history,
    }
    with path.open("w") as f:
        json.dump(data, f, indent=2)


def load_profile(path: Path) -> WeightProfile:
    """Load weight profile from disk, or return defaults if missing."""
    if not path.exists():
        return WeightProfile()
    with path.open("r") as f:
        data = json.load(f)
    return WeightProfile(
        weights=data.get("weights", {}),
        version=data.get("version", 0),
        history=data.get("history", []),
    )


def simulate_learning(
    verifier_snapshots: list[list[dict[str, Any]]],
    outcomes: list[str],
    learning_rate: float = LEARNING_RATE,
) -> WeightProfile:
    """
    Simulate a sequence of outcomes to show weight evolution.
    Useful for testing and demonstration.
    """
    profile = WeightProfile()

    for i, (snapshot, outcome_type) in enumerate(zip(verifier_snapshots, outcomes)):
        outcome = Outcome(
            cycle_id=f"sim_{i:04d}",
            outcome_type=outcome_type,
            verifier_snapshot=snapshot,
        )
        update_weights(profile, outcome, learning_rate)

    return profile
