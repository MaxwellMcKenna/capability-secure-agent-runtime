"""
AI-native benchmark scorecards.

Dataclasses and scoring functions for phase metrics across
authority_gating, branch_verification, capsule_transfer,
contract_settlement, instrument_reuse, and market_reputation.
"""

from __future__ import annotations
import dataclasses
import json
from typing import Dict, List, Optional


@dataclasses.dataclass(frozen=True)
class PhaseMetrics:
    """Raw metrics collected during a benchmark phase."""
    total_operations: int = 0
    successful_operations: int = 0
    total_duration_ms: float = 0.0
    error_count: int = 0
    extra: Dict[str, float] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Scorecard:
    """Computed scorecard for a single phase."""
    phase: str
    success_rate: float  # 0.0 to 1.0
    throughput_ops_per_sec: float
    error_rate: float  # 0.0 to 1.0
    score: float  # composite 0.0 to 1.0
    details: Dict[str, float] = dataclasses.field(default_factory=dict)


def compute_success_rate(metrics: PhaseMetrics) -> float:
    """Compute success rate from metrics."""
    if metrics.total_operations == 0:
        return 0.0
    return metrics.successful_operations / metrics.total_operations


def compute_throughput(metrics: PhaseMetrics) -> float:
    """Compute throughput in operations per second."""
    if metrics.total_duration_ms <= 0.0:
        return 0.0
    return metrics.successful_operations / (metrics.total_duration_ms / 1000.0)


def compute_error_rate(metrics: PhaseMetrics) -> float:
    """Compute error rate from metrics."""
    if metrics.total_operations == 0:
        return 0.0
    return metrics.error_count / metrics.total_operations


def compute_phase_score(metrics: PhaseMetrics) -> Scorecard:
    """Compute a composite scorecard for a single phase.

    The composite score is a weighted combination:
    - 40% success_rate
    - 30% throughput (normalized to 1.0 cap at 100 ops/sec)
    - 30% (1 - error_rate)
    """
    success_rate = compute_success_rate(metrics)
    throughput = compute_throughput(metrics)
    error_rate = compute_error_rate(metrics)

    # Normalize throughput: cap at 100 ops/sec
    normalized_throughput = min(throughput / 100.0, 1.0)

    # Composite score. No attempted work should not receive a free score for
    # having no errors.
    if metrics.total_operations == 0:
        score = 0.0
    else:
        score = 0.4 * success_rate + 0.3 * normalized_throughput + 0.3 * (1.0 - error_rate)

    return Scorecard(
        phase="",
        success_rate=success_rate,
        throughput_ops_per_sec=throughput,
        error_rate=error_rate,
        score=score,
        details={
            "total_operations": float(metrics.total_operations),
            "successful_operations": float(metrics.successful_operations),
            "total_duration_ms": metrics.total_duration_ms,
            "error_count": float(metrics.error_count),
        },
    )


def score_authority_gating(metrics: PhaseMetrics) -> Scorecard:
    """Score authority_gating phase."""
    sc = compute_phase_score(metrics)
    return dataclasses.replace(sc, phase="authority_gating")


def score_branch_verification(metrics: PhaseMetrics) -> Scorecard:
    """Score branch_verification phase."""
    sc = compute_phase_score(metrics)
    return dataclasses.replace(sc, phase="branch_verification")


def score_capsule_transfer(metrics: PhaseMetrics) -> Scorecard:
    """Score capsule_transfer phase."""
    sc = compute_phase_score(metrics)
    return dataclasses.replace(sc, phase="capsule_transfer")


def score_contract_settlement(metrics: PhaseMetrics) -> Scorecard:
    """Score contract_settlement phase."""
    sc = compute_phase_score(metrics)
    return dataclasses.replace(sc, phase="contract_settlement")


def score_instrument_reuse(metrics: PhaseMetrics) -> Scorecard:
    """Score instrument_reuse phase."""
    sc = compute_phase_score(metrics)
    return dataclasses.replace(sc, phase="instrument_reuse")


def score_market_reputation(metrics: PhaseMetrics) -> Scorecard:
    """Score market_reputation phase."""
    sc = compute_phase_score(metrics)
    return dataclasses.replace(sc, phase="market_reputation")


def scorecard_to_dict(sc: Scorecard) -> Dict[str, object]:
    """Convert a Scorecard to a JSON-serializable dict."""
    return {
        "phase": sc.phase,
        "success_rate": sc.success_rate,
        "throughput_ops_per_sec": sc.throughput_ops_per_sec,
        "error_rate": sc.error_rate,
        "score": sc.score,
        "details": dict(sc.details),
    }


def scorecard_to_json(sc: Scorecard, indent: Optional[int] = None) -> str:
    """Serialize a Scorecard to JSON string."""
    return json.dumps(scorecard_to_dict(sc), indent=indent)


def scorecards_to_json(scorecards: List[Scorecard], indent: Optional[int] = None) -> str:
    """Serialize a list of Scorecards to JSON string."""
    return json.dumps([scorecard_to_dict(sc) for sc in scorecards], indent=indent)
