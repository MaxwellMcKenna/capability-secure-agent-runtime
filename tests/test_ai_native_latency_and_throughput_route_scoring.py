"""
Tests for latency and throughput route scoring (DS-205).

Covers: success, denial, edge cases, serialization, determinism.
"""

from __future__ import annotations

import json
import math
import sys
import os

# Ensure the source tree is on sys.path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_environment_lab.ai_native.latency_and_throughput_route_scoring import (
    LatencyThroughputRouteScoring,
    LatencyMetric,
    ThroughputMetric,
    RouteScoreEntry,
    RouteScoringDecision,
    RouteScoreRequest,
    ScoringError,
    InvalidWeightsError,
    NoPeersError,
    _DEFAULT_WEIGHTS,
    _SCORING_DIMENSIONS,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_peer(
    agent_id: str,
    cost: float = 0.05,
    latency_ms: float = 100.0,
    proof_confidence: float = 0.9,
    reputation: float = 0.8,
    privacy: float = 0.7,
    availability: float = 0.99,
    **kwargs,
) -> dict:
    d = {
        "agent_id": agent_id,
        "cost": cost,
        "latency_ms": latency_ms,
        "proof_confidence": proof_confidence,
        "reputation": reputation,
        "privacy": privacy,
        "availability": availability,
    }
    d.update(kwargs)
    return d


def _make_scorer() -> LatencyThroughputRouteScoring:
    return LatencyThroughputRouteScoring()


# ---------------------------------------------------------------------------
# Tests: success
# ---------------------------------------------------------------------------


def test_basic_scoring_multiple_peers():
    """Score multiple peers; best reputation and low latency should win."""
    scorer = _make_scorer()
    peers = [
        _make_peer("agent_a", cost=0.10, latency_ms=200.0, reputation=0.9),
        _make_peer("agent_b", cost=0.05, latency_ms=100.0, reputation=0.6),
        _make_peer("agent_c", cost=0.08, latency_ms=150.0, reputation=0.7),
    ]
    request = RouteScoreRequest(
        required_capability="text_gen",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)

    assert decision.accepted is True
    assert decision.top_entry is not None
    # agent_b has lowest cost and lowest latency, but lower reputation
    # agent_a has best reputation but higher cost/latency
    # The weighted score will determine the winner
    assert len(decision.entries) == 3


def test_best_peer_wins_clearly():
    """When one peer dominates all dimensions, it should be top."""
    scorer = _make_scorer()
    peers = [
        _make_peer("winner", cost=0.01, latency_ms=10.0, proof_confidence=1.0,
                    reputation=1.0, privacy=1.0, availability=1.0),
        _make_peer("loser", cost=1.0, latency_ms=1000.0, proof_confidence=0.0,
                    reputation=0.0, privacy=0.0, availability=0.0),
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    assert decision.top_entry is not None
    assert decision.top_entry.agent_id == "winner"
    assert decision.top_entry.composite_score > 0.5


def test_tie_broken_by_agent_id():
    """When two peers have identical scores, agent_id breaks the tie."""
    scorer = _make_scorer()
    # Two peers with identical metrics
    peer_data = {
        "cost": 0.05,
        "latency_ms": 100.0,
        "proof_confidence": 0.9,
        "reputation": 0.8,
        "privacy": 0.7,
        "availability": 0.99,
    }
    peers = [
        _make_peer("agent_aaa", **peer_data),
        _make_peer("agent_zzz", **peer_data),
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    assert decision.top_entry is not None
    # "agent_aaa" < "agent_zzz" lexicographically
    assert decision.top_entry.agent_id == "agent_aaa"


def test_custom_weights():
    """Custom weights change the scoring outcome."""
    scorer = _make_scorer()
    # agent_cheap has great cost, agent_fast has great latency
    peers = [
        _make_peer("agent_cheap", cost=0.01, latency_ms=500.0),
        _make_peer("agent_fast", cost=1.0, latency_ms=1.0),
    ]
    # Default weights: cost=0.20, latency=0.25 -> latency matters more
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    # With default weights, latency is weighted higher, so agent_fast should win
    assert decision.top_entry.agent_id == "agent_fast"

    # Custom weights: cost=0.80, latency=0.05 -> cost matters more
    custom_weights = {
        "cost": 0.80,
        "latency": 0.05,
        "proof_confidence": 0.05,
        "reputation": 0.05,
        "privacy": 0.02,
        "availability": 0.03,
    }
    request2 = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
        weights=custom_weights,
    )
    decision2 = scorer.score_route(request2)
    assert decision2.accepted is True
    # With cost-heavy weights, agent_cheap should win
    assert decision2.top_entry.agent_id == "agent_cheap"


def test_latency_and_throughput_metrics_preserved():
    """LatencyMetric and ThroughputMetric are carried through to the entry."""
    scorer = _make_scorer()
    peers = [
        _make_peer(
            "agent_1",
            cost=0.05,
            latency_ms=120.0,
            p50_latency_ms=100.0,
            p95_latency_ms=180.0,
            p99_latency_ms=200.0,
            latency_sample_count=100,
            requests_per_second=50.0,
            bytes_per_second=1024.0,
            concurrent_capacity=10,
            throughput_sample_count=50,
        ),
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    entry = decision.top_entry
    assert entry is not None
    assert entry.latency_metric is not None
    assert entry.latency_metric.average_latency_ms == 120.0
    assert entry.latency_metric.p50_latency_ms == 100.0
    assert entry.latency_metric.p95_latency_ms == 180.0
    assert entry.latency_metric.p99_latency_ms == 200.0
    assert entry.latency_metric.sample_count == 100

    assert entry.throughput_metric is not None
    assert entry.throughput_metric.requests_per_second == 50.0
    assert entry.throughput_metric.bytes_per_second == 1024.0
    assert entry.throughput_metric.concurrent_capacity == 10
    assert entry.throughput_metric.sample_count == 50


# ---------------------------------------------------------------------------
# Tests: denial / failure
# ---------------------------------------------------------------------------


def test_empty_peers_raises():
    """Empty peer list raises NoPeersError."""
    scorer = _make_scorer()
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=[],
    )
    try:
        scorer.score_route(request)
        assert False, "Expected NoPeersError"
    except NoPeersError:
        pass


def test_all_peers_below_min_composite_score():
    """No peer meets min_composite_score threshold -> denied."""
    scorer = _make_scorer()
    peers = [
        _make_peer("agent_x", cost=1.0, latency_ms=1000.0, proof_confidence=0.0,
                    reputation=0.0, privacy=0.0, availability=0.0),
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
        min_composite_score=0.5,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is False
    assert decision.top_entry is None
    assert "minimum composite score" in decision.reason.lower()


def test_peers_without_agent_id_skipped():
    """Peers missing agent_id are skipped; if none remain, NoPeersError."""
    scorer = _make_scorer()
    peers = [
        {"cost": 0.05, "latency_ms": 100.0},  # no agent_id
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    try:
        scorer.score_route(request)
        assert False, "Expected NoPeersError"
    except NoPeersError:
        pass


def test_invalid_weights_raises():
    """Invalid weights raise InvalidWeightsError."""
    scorer = _make_scorer()
    peers = [_make_peer("agent_1")]

    # Missing dimension
    bad_weights = {"cost": 0.5, "latency": 0.5}  # missing others
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
        weights=bad_weights,
    )
    try:
        scorer.score_route(request)
        assert False, "Expected InvalidWeightsError"
    except InvalidWeightsError:
        pass

    # Negative weight
    bad_weights2 = {
        "cost": 0.5,
        "latency": -0.1,
        "proof_confidence": 0.2,
        "reputation": 0.2,
        "privacy": 0.1,
        "availability": 0.1,
    }
    request2 = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
        weights=bad_weights2,
    )
    try:
        scorer.score_route(request2)
        assert False, "Expected InvalidWeightsError"
    except InvalidWeightsError:
        pass

    # All zero weights
    bad_weights3 = {
        "cost": 0.0,
        "latency": 0.0,
        "proof_confidence": 0.0,
        "reputation": 0.0,
        "privacy": 0.0,
        "availability": 0.0,
    }
    request3 = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
        weights=bad_weights3,
    )
    try:
        scorer.score_route(request3)
        assert False, "Expected InvalidWeightsError"
    except InvalidWeightsError:
        pass


# ---------------------------------------------------------------------------
# Tests: edge cases
# ---------------------------------------------------------------------------


def test_single_peer():
    """Single peer should always win if above threshold."""
    scorer = _make_scorer()
    peers = [_make_peer("only_peer")]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    assert decision.top_entry is not None
    assert decision.top_entry.agent_id == "only_peer"
    assert len(decision.entries) == 1


def test_all_zero_metrics():
    """All peers with zero metrics should produce equal scores."""
    scorer = _make_scorer()
    peers = [
        _make_peer("a", cost=0.0, latency_ms=0.0, proof_confidence=0.0,
                    reputation=0.0, privacy=0.0, availability=0.0),
        _make_peer("b", cost=0.0, latency_ms=0.0, proof_confidence=0.0,
                    reputation=0.0, privacy=0.0, availability=0.0),
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
        min_composite_score=0.0,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    # Both should have composite_score=0.0, tie-break on agent_id -> "a"
    assert decision.top_entry.agent_id == "a"


def test_very_high_latency():
    """Very high latency should push score down but not break."""
    scorer = _make_scorer()
    peers = [
        _make_peer("slow", latency_ms=1_000_000.0),
        _make_peer("fast", latency_ms=1.0),
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    assert decision.top_entry.agent_id == "fast"


def test_negative_metrics_clamped():
    """Negative cost/latency should be clamped to 0."""
    scorer = _make_scorer()
    peers = [
        _make_peer("neg_cost", cost=-5.0, latency_ms=-100.0, proof_confidence=1.0,
                    reputation=1.0, privacy=1.0, availability=1.0),
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    entry = decision.top_entry
    assert entry is not None
    # Negative values are clamped: cost_score and latency_score should be in [0,1]
    assert 0.0 <= entry.cost_score <= 1.0
    assert 0.0 <= entry.latency_score <= 1.0


def test_proof_confidence_out_of_range_clamped():
    """proof_confidence outside [0,1] is clamped."""
    scorer = _make_scorer()
    peers = [
        _make_peer("over", proof_confidence=5.0),
        _make_peer("under", proof_confidence=-2.0),
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    for entry in decision.entries:
        assert 0.0 <= entry.proof_confidence_score <= 1.0


def test_metadata_preserved():
    """Metadata dict is carried through to the entry."""
    scorer = _make_scorer()
    peers = [
        _make_peer("meta_peer", metadata={"zone": "eu-west", "tier": "premium"}),
    ]
    request = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    decision = scorer.score_route(request)
    assert decision.accepted is True
    assert decision.top_entry is not None
    assert decision.top_entry.metadata == {"zone": "eu-west", "tier": "premium"}


# ---------------------------------------------------------------------------
# Tests: serialization
# ---------------------------------------------------------------------------


def test_route_score_entry_serialization():
    """RouteScoreEntry can be serialized to/from dict."""
    entry = RouteScoreEntry(
        agent_id="test_agent",
        capability="test_cap",
        cost_score=0.5,
        latency_score=0.6,
        proof_confidence_score=0.7,
        reputation_score=0.8,
        privacy_score=0.9,
        availability_score=1.0,
        composite_score=0.75,
        latency_metric=LatencyMetric(
            average_latency_ms=100.0,
            p50_latency_ms=90.0,
            p95_latency_ms=150.0,
            p99_latency_ms=200.0,
            sample_count=50,
        ),
        throughput_metric=ThroughputMetric(
            requests_per_second=30.0,
            bytes_per_second=2048.0,
            concurrent_capacity=5,
            sample_count=25,
        ),
        metadata={"key": "value"},
    )

    d = entry.to_dict()
    restored = RouteScoreEntry.from_dict(d)

    assert restored.agent_id == "test_agent"
    assert restored.cost_score == 0.5
    assert restored.latency_score == 0.6
    assert restored.proof_confidence_score == 0.7
    assert restored.reputation_score == 0.8
    assert restored.privacy_score == 0.9
    assert restored.availability_score == 1.0
    assert restored.composite_score == 0.75
    assert restored.latency_metric is not None
    assert restored.latency_metric.average_latency_ms == 100.0
    assert restored.latency_metric.sample_count == 50
    assert restored.throughput_metric is not None
    assert restored.throughput_metric.requests_per_second == 30.0
    assert restored.metadata == {"key": "value"}


def test_route_score_entry_serialization_no_metrics():
    """RouteScoreEntry without metrics still serializes correctly."""
    entry = RouteScoreEntry(
        agent_id="bare",
        capability="bare_cap",
    )
    d = entry.to_dict()
    restored = RouteScoreEntry.from_dict(d)
    assert restored.agent_id == "bare"
    assert restored.latency_metric is None
    assert restored.throughput_metric is None


def test_route_scoring_decision_serialization():
    """RouteScoringDecision can be serialized to/from dict."""
    entry = RouteScoreEntry(
        agent_id="winner",
        capability="test",
        composite_score=0.85,
    )
    decision = RouteScoringDecision(
        request_id="req_1",
        entries=[entry],
        accepted=True,
        top_entry=entry,
        reason="Selected winner",
    )

    d = decision.to_dict()
    restored = RouteScoringDecision.from_dict(d)

    assert restored.decision_id == decision.decision_id
    assert restored.request_id == "req_1"
    assert restored.accepted is True
    assert restored.top_entry is not None
    assert restored.top_entry.agent_id == "winner"
    assert restored.reason == "Selected winner"
    assert len(restored.entries) == 1


def test_decision_serialization_denied():
    """Denied decision serializes with null top_entry."""
    decision = RouteScoringDecision(
        request_id="req_2",
        entries=[],
        accepted=False,
        top_entry=None,
        reason="No peers",
    )
    d = decision.to_dict()
    restored = RouteScoringDecision.from_dict(d)
    assert restored.accepted is False
    assert restored.top_entry is None
    assert restored.reason == "No peers"


# ---------------------------------------------------------------------------
# Tests: determinism
# ---------------------------------------------------------------------------


def test_deterministic_scoring():
    """Same input produces identical output (same scores, same order)."""
    scorer1 = _make_scorer()
    scorer2 = _make_scorer()

    peers = [
        _make_peer("a", cost=0.1, latency_ms=200.0),
        _make_peer("b", cost=0.05, latency_ms=100.0),
        _make_peer("c", cost=0.08, latency_ms=150.0),
    ]
    request = RouteScoreRequest(
        required_capability="test_det",
        peer_scores=peers,
    )

    decision1 = scorer1.score_route(request)
    decision2 = scorer2.score_route(request)

    assert decision1.accepted == decision2.accepted
    assert len(decision1.entries) == len(decision2.entries)
    for e1, e2 in zip(decision1.entries, decision2.entries):
        assert e1.agent_id == e2.agent_id
        assert e1.composite_score == e2.composite_score
        assert e1.cost_score == e2.cost_score
        assert e1.latency_score == e2.latency_score


# ---------------------------------------------------------------------------
# Tests: LatencyMetric and ThroughputMetric
# ---------------------------------------------------------------------------


def test_latency_metric_clamps_negative():
    """LatencyMetric clamps negative values."""
    lm = LatencyMetric(
        average_latency_ms=-50.0,
        p50_latency_ms=-10.0,
        p95_latency_ms=-5.0,
        p99_latency_ms=-1.0,
        sample_count=-3,
    )
    assert lm.average_latency_ms == 0.0
    assert lm.p50_latency_ms == 0.0
    assert lm.p95_latency_ms == 0.0
    assert lm.p99_latency_ms == 0.0
    assert lm.sample_count == 0


def test_throughput_metric_clamps_invalid():
    """ThroughputMetric clamps invalid values."""
    tm = ThroughputMetric(
        requests_per_second=-10.0,
        bytes_per_second=-200.0,
        concurrent_capacity=0,
        sample_count=-1,
    )
    assert tm.requests_per_second == 0.0
    assert tm.bytes_per_second == 0.0
    assert tm.concurrent_capacity == 1
    assert tm.sample_count == 0


def test_throughput_metric_min_capacity():
    """ThroughputMetric enforces minimum concurrent_capacity of 1."""
    tm = ThroughputMetric(concurrent_capacity=-5)
    assert tm.concurrent_capacity == 1

    tm2 = ThroughputMetric(concurrent_capacity=0)
    assert tm2.concurrent_capacity == 1

    tm3 = ThroughputMetric(concurrent_capacity=10)
    assert tm3.concurrent_capacity == 10


# ---------------------------------------------------------------------------
# Tests: weight normalization
# ---------------------------------------------------------------------------


def test_weights_normalized():
    """Weights are normalized to sum to 1.0."""
    scorer = _make_scorer()
    raw_weights = {
        "cost": 1.0,
        "latency": 2.0,
        "proof_confidence": 1.0,
        "reputation": 1.0,
        "privacy": 1.0,
        "availability": 4.0,  # sum = 10.0
    }
    normalized = scorer.validate_weights(raw_weights)
    total = sum(normalized.values())
    assert abs(total - 1.0) < 1e-9
    assert abs(normalized["cost"] - 0.1) < 1e-9
    assert abs(normalized["latency"] - 0.2) < 1e-9
    assert abs(normalized["availability"] - 0.4) < 1e-9


# ---------------------------------------------------------------------------
# Tests: update_latency / update_throughput (state transitions)
# ---------------------------------------------------------------------------


def test_update_latency_returns_metric():
    """update_latency returns a LatencyMetric with the new value."""
    scorer = _make_scorer()
    metric = scorer.update_latency(
        agent_id="agent_1",
        new_latency_ms=250.0,
        p50_ms=200.0,
        p95_ms=300.0,
        p99_ms=350.0,
    )
    assert isinstance(metric, LatencyMetric)
    assert metric.average_latency_ms == 250.0
    assert metric.p50_latency_ms == 200.0
    assert metric.p95_latency_ms == 300.0
    assert metric.p99_latency_ms == 350.0
    assert metric.sample_count == 1


def test_update_latency_defaults():
    """update_latency with only required arg fills defaults."""
    scorer = _make_scorer()
    metric = scorer.update_latency(agent_id="agent_1", new_latency_ms=50.0)
    assert metric.average_latency_ms == 50.0
    assert metric.p50_latency_ms == 50.0
    assert metric.p95_latency_ms == 50.0
    assert metric.p99_latency_ms == 50.0
    assert metric.sample_count == 1


def test_update_throughput_returns_metric():
    """update_throughput returns a ThroughputMetric with the new value."""
    scorer = _make_scorer()
    metric = scorer.update_throughput(
        agent_id="agent_1",
        requests_per_second=100.0,
        bytes_per_second=4096.0,
        concurrent_capacity=20,
    )
    assert isinstance(metric, ThroughputMetric)
    assert metric.requests_per_second == 100.0
    assert metric.bytes_per_second == 4096.0
    assert metric.concurrent_capacity == 20
    assert metric.sample_count == 1


def test_update_throughput_clamps_invalid():
    """update_throughput clamps invalid values."""
    scorer = _make_scorer()
    metric = scorer.update_throughput(
        agent_id="agent_1",
        requests_per_second=-5.0,
        bytes_per_second=-100.0,
        concurrent_capacity=0,
    )
    assert metric.requests_per_second == 0.0
    assert metric.bytes_per_second == 0.0
    assert metric.concurrent_capacity == 1


# ---------------------------------------------------------------------------
# Tests: default_weights
# ---------------------------------------------------------------------------


def test_default_weights_are_a_copy():
    """default_weights returns a copy, not a reference to the constant."""
    scorer = _make_scorer()
    w1 = scorer.default_weights()
    w2 = scorer.default_weights()
    assert w1 == w2
    assert w1 is not w2
    w1["cost"] = 999.0
    assert w2["cost"] != 999.0
    assert w2["cost"] == _DEFAULT_WEIGHTS["cost"]


# ---------------------------------------------------------------------------
# Tests: decision structure
# ---------------------------------------------------------------------------


def test_decision_has_ids():
    """Every decision has unique decision_id and request_id."""
    scorer = _make_scorer()
    peers = [_make_peer("a")]
    request1 = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    request2 = RouteScoreRequest(
        required_capability="test",
        peer_scores=peers,
    )
    d1 = scorer.score_route(request1)
    d2 = scorer.score_route(request2)
    assert d1.decision_id != d2.decision_id
    assert d1.request_id == request1.request_id
    assert d2.request_id == request2.request_id


# ---------------------------------------------------------------------------
# Run all tests
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])
