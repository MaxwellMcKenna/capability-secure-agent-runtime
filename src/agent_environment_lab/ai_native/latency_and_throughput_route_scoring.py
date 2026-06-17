"""
Latency and throughput route scoring (DS-205).

Provides scoring for routes that balances cost, latency, proof confidence,
reputation, privacy, and availability. Deterministic weighted scoring with
explicit state transitions for audit, replay, and verification.

Composes with existing ai_native modules (MeshRouter, RoutePlanner,
ReputationLedger, VerifierMesh, CostModel, PeerRegistry).
"""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_WEIGHTS: dict[str, float] = {
    "cost": 0.20,            # lower cost is better
    "latency": 0.25,         # lower latency is better
    "proof_confidence": 0.15,  # higher is better
    "reputation": 0.15,      # higher is better
    "privacy": 0.10,         # higher is better
    "availability": 0.15,    # higher is better
}

# All dimensions that contribute to scoring
_SCORING_DIMENSIONS = frozenset({
    "cost",
    "latency",
    "proof_confidence",
    "reputation",
    "privacy",
    "availability",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ScoringError(Exception):
    """Base exception for route scoring errors."""
    pass


class InvalidWeightsError(ScoringError):
    """Raised when weights are invalid."""
    pass


class NoPeersError(ScoringError):
    """Raised when no peers are provided for scoring."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Validate and normalize weights to sum to 1.0."""
    # Ensure all required dimensions are present
    for dim in _SCORING_DIMENSIONS:
        if dim not in weights:
            raise InvalidWeightsError(f"Missing weight for dimension: {dim!r}")
        if not isinstance(weights[dim], (int, float)):
            raise InvalidWeightsError(
                f"Weight for {dim!r} must be a number, got {type(weights[dim]).__name__}"
            )
        if weights[dim] < 0.0:
            raise InvalidWeightsError(
                f"Weight for {dim!r} must be non-negative, got {weights[dim]}"
            )

    total = sum(weights.values())
    if total <= 0.0:
        raise InvalidWeightsError("Sum of weights must be positive")

    # Normalize to sum to 1.0
    return {k: v / total for k, v in weights.items()}


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LatencyMetric:
    """Latency measurement for a route or peer.

    All latency values are in milliseconds.
    """
    average_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    p99_latency_ms: float = 0.0
    sample_count: int = 0

    def __post_init__(self) -> None:
        for name in ("average_latency_ms", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms"):
            val = getattr(self, name)
            if val < 0:
                object.__setattr__(self, name, 0.0)
        if self.sample_count < 0:
            object.__setattr__(self, "sample_count", 0)


@dataclass(frozen=True)
class ThroughputMetric:
    """Throughput measurement for a route or peer."""
    requests_per_second: float = 0.0
    bytes_per_second: float = 0.0
    concurrent_capacity: int = 1
    sample_count: int = 0

    def __post_init__(self) -> None:
        if self.requests_per_second < 0:
            object.__setattr__(self, "requests_per_second", 0.0)
        if self.bytes_per_second < 0:
            object.__setattr__(self, "bytes_per_second", 0.0)
        if self.concurrent_capacity < 1:
            object.__setattr__(self, "concurrent_capacity", 1)
        if self.sample_count < 0:
            object.__setattr__(self, "sample_count", 0)


@dataclass
class RouteScoreEntry:
    """Score entry for a candidate route with individual dimension scores.

    All dimension scores are normalized to [0.0, 1.0] where 1.0 is best.

    State transitions:
    - Created -> computed (dimension scores and composite_score populated)
    - Can be serialized for audit/replay
    """
    entry_id: str = ""
    agent_id: str = ""
    capability: str = ""
    cost_score: float = 0.0
    latency_score: float = 0.0
    proof_confidence_score: float = 0.0
    reputation_score: float = 0.0
    privacy_score: float = 0.0
    availability_score: float = 0.0
    composite_score: float = 0.0
    latency_metric: Optional[LatencyMetric] = None
    throughput_metric: Optional[ThroughputMetric] = None
    weights: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_WEIGHTS))
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.entry_id:
            self.entry_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        d = asdict(self)
        if self.latency_metric is not None:
            d["latency_metric"] = asdict(self.latency_metric)
        if self.throughput_metric is not None:
            d["throughput_metric"] = asdict(self.throughput_metric)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RouteScoreEntry:
        """Deserialize from a dict."""
        latency_metric = None
        if "latency_metric" in data and data["latency_metric"] is not None:
            lm = data["latency_metric"]
            latency_metric = LatencyMetric(
                average_latency_ms=lm.get("average_latency_ms", 0.0),
                p50_latency_ms=lm.get("p50_latency_ms", 0.0),
                p95_latency_ms=lm.get("p95_latency_ms", 0.0),
                p99_latency_ms=lm.get("p99_latency_ms", 0.0),
                sample_count=lm.get("sample_count", 0),
            )

        throughput_metric = None
        if "throughput_metric" in data and data["throughput_metric"] is not None:
            tm = data["throughput_metric"]
            throughput_metric = ThroughputMetric(
                requests_per_second=tm.get("requests_per_second", 0.0),
                bytes_per_second=tm.get("bytes_per_second", 0.0),
                concurrent_capacity=tm.get("concurrent_capacity", 1),
                sample_count=tm.get("sample_count", 0),
            )

        return cls(
            entry_id=data.get("entry_id", ""),
            agent_id=data.get("agent_id", ""),
            capability=data.get("capability", ""),
            cost_score=data.get("cost_score", 0.0),
            latency_score=data.get("latency_score", 0.0),
            proof_confidence_score=data.get("proof_confidence_score", 0.0),
            reputation_score=data.get("reputation_score", 0.0),
            privacy_score=data.get("privacy_score", 0.0),
            availability_score=data.get("availability_score", 0.0),
            composite_score=data.get("composite_score", 0.0),
            latency_metric=latency_metric,
            throughput_metric=throughput_metric,
            weights=data.get("weights", dict(_DEFAULT_WEIGHTS)),
            metadata=data.get("metadata", {}),
            created_at=data.get("created_at", ""),
        )


@dataclass
class RouteScoringDecision:
    """Final scoring decision with ranked entries.

    State transitions:
    - Created -> computed (entries ranked, accepted/top_entry set)
    - Always has a decision_id for audit trail
    """
    decision_id: str = ""
    request_id: str = ""
    entries: list[RouteScoreEntry] = field(default_factory=list)
    accepted: bool = False
    top_entry: Optional[RouteScoreEntry] = None
    reason: str = ""
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.decision_id:
            self.decision_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return {
            "decision_id": self.decision_id,
            "request_id": self.request_id,
            "entries": [e.to_dict() for e in self.entries],
            "accepted": self.accepted,
            "top_entry": self.top_entry.to_dict() if self.top_entry else None,
            "reason": self.reason,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RouteScoringDecision:
        """Deserialize from a dict."""
        entries = [RouteScoreEntry.from_dict(e) for e in data.get("entries", [])]
        top_entry = None
        if data.get("top_entry"):
            top_entry = RouteScoreEntry.from_dict(data["top_entry"])
        return cls(
            decision_id=data.get("decision_id", ""),
            request_id=data.get("request_id", ""),
            entries=entries,
            accepted=data.get("accepted", False),
            top_entry=top_entry,
            reason=data.get("reason", ""),
            created_at=data.get("created_at", ""),
        )


@dataclass(frozen=True)
class RouteScoreRequest:
    """Request to score routes with required capability and peer metrics.

    Each peer dict in peer_scores must have:
        - agent_id: str
        - cost: float (raw cost, lower is better)
        - latency_ms: float (raw latency in ms, lower is better)
        - proof_confidence: float (0.0 to 1.0)
        - reputation: float (0.0 to 1.0)
        - privacy: float (0.0 to 1.0)
        - availability: float (0.0 to 1.0)

    Optional peer fields:
        - p50_latency_ms, p95_latency_ms, p99_latency_ms
        - latency_sample_count
        - requests_per_second, bytes_per_second, concurrent_capacity
        - throughput_sample_count
        - metadata: dict
    """
    request_id: str = field(default_factory=_generate_id)
    required_capability: str = ""
    peer_scores: list[dict[str, Any]] = field(default_factory=list)
    weights: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_WEIGHTS))
    min_composite_score: float = 0.0


# ---------------------------------------------------------------------------
# LatencyThroughputRouteScoring
# ---------------------------------------------------------------------------


class LatencyThroughputRouteScoring:
    """
    Scores routes by balancing cost, latency, proof confidence, reputation,
    privacy, and availability using weighted scoring.

    Features:
    - Deterministic: same input always produces same output
    - Normalizes raw cost and latency across the peer batch (0-1 range, inverted)
    - Applies configurable weights (default balances all six dimensions)
    - Ranks by composite score, tie-breaking on agent_id
    - Supports minimum composite score threshold for denial
    - Produces fully serializable decisions for audit/replay
    - Tracks latency and throughput metrics explicitly

    Usage:
        scorer = LatencyThroughputRouteScoring()
        request = RouteScoreRequest(
            required_capability="text_generation",
            peer_scores=[
                {
                    "agent_id": "agent_1",
                    "cost": 0.05,
                    "latency_ms": 120.0,
                    "proof_confidence": 0.95,
                    "reputation": 0.8,
                    "privacy": 0.9,
                    "availability": 0.99,
                },
                ...
            ],
        )
        decision = scorer.score_route(request)
        if decision.accepted:
            best = decision.top_entry
    """

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def score_route(self, request: RouteScoreRequest) -> RouteScoringDecision:
        """Score candidate routes and return a ranked decision.

        Steps:
        1. Validate and normalize weights
        2. Build RouteScoreEntry for each peer from raw metrics
        3. Normalize cost and latency across the batch (invert: lower -> higher)
        4. Compute composite_score = weighted sum of dimension scores
        5. Sort by composite_score descending, tie-break on agent_id
        6. Filter by min_composite_score
        7. Return RouteScoringDecision with top entry or denial reason

        Args:
            request: RouteScoreRequest with peer_scores and optional weights.

        Returns:
            RouteScoringDecision with ranked entries and accepted/top_entry.

        Raises:
            NoPeersError: If peer_scores is empty.
            InvalidWeightsError: If weights are invalid.
        """
        if not request.peer_scores:
            raise NoPeersError("No peers provided for scoring")

        weights = _normalize_weights(request.weights or dict(_DEFAULT_WEIGHTS))
        required_capability = request.required_capability

        # Build entries
        entries: list[RouteScoreEntry] = []
        raw_costs: list[float] = []
        raw_latencies: list[float] = []

        for peer in request.peer_scores:
            agent_id = str(peer.get("agent_id", ""))
            if not agent_id:
                continue  # skip peers without agent_id

            raw_cost = float(peer.get("cost", 0.0))
            raw_latency = float(peer.get("latency_ms", 0.0))
            proof_confidence = float(peer.get("proof_confidence", 0.0))
            reputation = float(peer.get("reputation", 0.0))
            privacy = float(peer.get("privacy", 0.0))
            availability = float(peer.get("availability", 0.0))

            raw_costs.append(raw_cost)
            raw_latencies.append(raw_latency)

            latency_metric = LatencyMetric(
                average_latency_ms=raw_latency,
                p50_latency_ms=float(peer.get("p50_latency_ms", raw_latency)),
                p95_latency_ms=float(peer.get("p95_latency_ms", raw_latency)),
                p99_latency_ms=float(peer.get("p99_latency_ms", raw_latency)),
                sample_count=int(peer.get("latency_sample_count", 0)),
            )

            throughput_metric = ThroughputMetric(
                requests_per_second=float(peer.get("requests_per_second", 0.0)),
                bytes_per_second=float(peer.get("bytes_per_second", 0.0)),
                concurrent_capacity=int(peer.get("concurrent_capacity", 1)),
                sample_count=int(peer.get("throughput_sample_count", 0)),
            )

            entry = RouteScoreEntry(
                agent_id=agent_id,
                capability=required_capability,
                # Dimension scores (raw values, normalized below)
                cost_score=raw_cost,
                latency_score=raw_latency,
                proof_confidence_score=self._clamp(proof_confidence, 0.0, 1.0),
                reputation_score=self._clamp(reputation, 0.0, 1.0),
                privacy_score=self._clamp(privacy, 0.0, 1.0),
                availability_score=self._clamp(availability, 0.0, 1.0),
                composite_score=0.0,
                latency_metric=latency_metric,
                throughput_metric=throughput_metric,
                weights=dict(weights),
                metadata=peer.get("metadata", {}),
            )
            entries.append(entry)

        if not entries:
            raise NoPeersError("No valid peers with agent_id in peer_scores")

        # Normalize cost and latency across the batch
        max_cost = max(raw_costs) if raw_costs else 1.0
        max_latency = max(raw_latencies) if raw_latencies else 1.0

        for entry in entries:
            # Cost: invert so 1.0 = cheapest, 0.0 = most expensive
            if max_cost > 0.0:
                entry.cost_score = self._clamp(1.0 - (entry.cost_score / max_cost), 0.0, 1.0)
            else:
                entry.cost_score = 1.0

            # Latency: invert so 1.0 = fastest, 0.0 = slowest
            if max_latency > 0.0:
                entry.latency_score = self._clamp(1.0 - (entry.latency_score / max_latency), 0.0, 1.0)
            else:
                entry.latency_score = 1.0

            # Compute composite score
            entry.composite_score = (
                entry.cost_score * weights["cost"]
                + entry.latency_score * weights["latency"]
                + entry.proof_confidence_score * weights["proof_confidence"]
                + entry.reputation_score * weights["reputation"]
                + entry.privacy_score * weights["privacy"]
                + entry.availability_score * weights["availability"]
            )

        # Sort by composite_score descending, tie-break on agent_id
        entries.sort(key=lambda e: (-e.composite_score, e.agent_id))

        # Filter by minimum composite score
        min_score = request.min_composite_score
        filtered = [e for e in entries if e.composite_score >= min_score]

        if not filtered:
            return RouteScoringDecision(
                request_id=request.request_id,
                entries=entries,
                accepted=False,
                top_entry=None,
                reason=(
                    f"No peers met minimum composite score of {min_score:.4f}. "
                    f"Best score: {entries[0].composite_score:.4f} from {entries[0].agent_id}"
                ),
            )

        top = filtered[0]
        return RouteScoringDecision(
            request_id=request.request_id,
            entries=filtered,
            accepted=True,
            top_entry=top,
            reason=f"Selected {top.agent_id} with composite_score={top.composite_score:.4f}",
        )

    # ------------------------------------------------------------------
    # Metric updates (explicit state transitions)
    # ------------------------------------------------------------------

    def update_latency(
        self,
        agent_id: str,
        new_latency_ms: float,
        p50_ms: float | None = None,
        p95_ms: float | None = None,
        p99_ms: float | None = None,
    ) -> LatencyMetric:
        """Record a new latency observation for an agent.

        This is an explicit state transition that can be recorded in the
        causal ledger for audit/replay. Returns the updated LatencyMetric.

        In a production implementation, this would update a persistent store.
        Currently returns a new LatencyMetric representing the observation.
        """
        if new_latency_ms < 0:
            new_latency_ms = 0.0

        return LatencyMetric(
            average_latency_ms=new_latency_ms,
            p50_latency_ms=p50_ms if p50_ms is not None else new_latency_ms,
            p95_latency_ms=p95_ms if p95_ms is not None else new_latency_ms,
            p99_latency_ms=p99_ms if p99_ms is not None else new_latency_ms,
            sample_count=1,
        )

    def update_throughput(
        self,
        agent_id: str,
        requests_per_second: float,
        bytes_per_second: float = 0.0,
        concurrent_capacity: int = 1,
    ) -> ThroughputMetric:
        """Record a new throughput observation for an agent.

        This is an explicit state transition. Returns the updated ThroughputMetric.
        """
        if requests_per_second < 0:
            requests_per_second = 0.0
        if bytes_per_second < 0:
            bytes_per_second = 0.0
        if concurrent_capacity < 1:
            concurrent_capacity = 1

        return ThroughputMetric(
            requests_per_second=requests_per_second,
            bytes_per_second=bytes_per_second,
            concurrent_capacity=concurrent_capacity,
            sample_count=1,
        )

    # ------------------------------------------------------------------
    # Weight management
    # ------------------------------------------------------------------

    @staticmethod
    def default_weights() -> dict[str, float]:
        """Return a copy of the default scoring weights."""
        return dict(_DEFAULT_WEIGHTS)

    @staticmethod
    def validate_weights(weights: dict[str, float]) -> dict[str, float]:
        """Validate and normalize weights. Raises InvalidWeightsError on failure."""
        return _normalize_weights(weights)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _clamp(value: float, low: float, high: float) -> float:
        return max(low, min(high, value))
