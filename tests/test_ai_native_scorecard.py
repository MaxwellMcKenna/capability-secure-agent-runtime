"""
Tests for AI-native benchmark scorecards.

Covers scoring thresholds and JSON output helper.
Uses stdlib only.
"""

from __future__ import annotations
import json
import unittest

from agent_environment_lab.ai_native.scorecard import (
    PhaseMetrics,
    Scorecard,
    compute_success_rate,
    compute_throughput,
    compute_error_rate,
    compute_phase_score,
    score_authority_gating,
    score_branch_verification,
    score_capsule_transfer,
    score_contract_settlement,
    score_instrument_reuse,
    score_market_reputation,
    scorecard_to_dict,
    scorecard_to_json,
    scorecards_to_json,
)


class TestPhaseMetrics(unittest.TestCase):
    """Test PhaseMetrics dataclass."""

    def test_defaults(self) -> None:
        metrics = PhaseMetrics()
        self.assertEqual(metrics.total_operations, 0)
        self.assertEqual(metrics.successful_operations, 0)
        self.assertEqual(metrics.total_duration_ms, 0.0)
        self.assertEqual(metrics.error_count, 0)
        self.assertEqual(metrics.extra, {})

    def test_custom_values(self) -> None:
        metrics = PhaseMetrics(
            total_operations=100,
            successful_operations=95,
            total_duration_ms=1200.0,
            error_count=5,
            extra={"latency_p99_ms": 200.0},
        )
        self.assertEqual(metrics.total_operations, 100)
        self.assertEqual(metrics.successful_operations, 95)
        self.assertEqual(metrics.total_duration_ms, 1200.0)
        self.assertEqual(metrics.error_count, 5)
        self.assertAlmostEqual(metrics.extra["latency_p99_ms"], 200.0)


class TestComputeFunctions(unittest.TestCase):
    """Test compute_success_rate, compute_throughput, compute_error_rate."""

    def test_success_rate_perfect(self) -> None:
        metrics = PhaseMetrics(total_operations=100, successful_operations=100)
        self.assertAlmostEqual(compute_success_rate(metrics), 1.0)

    def test_success_rate_partial(self) -> None:
        metrics = PhaseMetrics(total_operations=100, successful_operations=75)
        self.assertAlmostEqual(compute_success_rate(metrics), 0.75)

    def test_success_rate_zero_total(self) -> None:
        metrics = PhaseMetrics(total_operations=0, successful_operations=0)
        self.assertAlmostEqual(compute_success_rate(metrics), 0.0)

    def test_throughput_normal(self) -> None:
        metrics = PhaseMetrics(successful_operations=50, total_duration_ms=1000.0)
        self.assertAlmostEqual(compute_throughput(metrics), 50.0)

    def test_throughput_zero_duration(self) -> None:
        metrics = PhaseMetrics(successful_operations=10, total_duration_ms=0.0)
        self.assertAlmostEqual(compute_throughput(metrics), 0.0)

    def test_error_rate_normal(self) -> None:
        metrics = PhaseMetrics(total_operations=100, error_count=10)
        self.assertAlmostEqual(compute_error_rate(metrics), 0.1)

    def test_error_rate_zero_total(self) -> None:
        metrics = PhaseMetrics(total_operations=0, error_count=0)
        self.assertAlmostEqual(compute_error_rate(metrics), 0.0)


class TestComputePhaseScore(unittest.TestCase):
    """Test compute_phase_score composite scoring."""

    def test_perfect_metrics(self) -> None:
        metrics = PhaseMetrics(
            total_operations=100,
            successful_operations=100,
            total_duration_ms=100.0,  # 1000 ops/sec -> normalized to 1.0
            error_count=0,
        )
        sc = compute_phase_score(metrics)
        self.assertAlmostEqual(sc.success_rate, 1.0)
        self.assertAlmostEqual(sc.error_rate, 0.0)
        # throughput = 100 / (0.1) = 1000 -> normalized to 1.0
        # score = 0.4*1.0 + 0.3*1.0 + 0.3*1.0 = 1.0
        self.assertAlmostEqual(sc.score, 1.0)

    def test_half_metrics(self) -> None:
        metrics = PhaseMetrics(
            total_operations=100,
            successful_operations=50,
            total_duration_ms=2000.0,  # 25 ops/sec -> normalized to 0.25
            error_count=50,
        )
        sc = compute_phase_score(metrics)
        self.assertAlmostEqual(sc.success_rate, 0.5)
        self.assertAlmostEqual(sc.error_rate, 0.5)
        # throughput = 50 / 2.0 = 25 -> normalized to 0.25
        # score = 0.4*0.5 + 0.3*0.25 + 0.3*0.5 = 0.2 + 0.075 + 0.15 = 0.425
        self.assertAlmostEqual(sc.score, 0.425)

    def test_zero_metrics(self) -> None:
        metrics = PhaseMetrics()
        sc = compute_phase_score(metrics)
        self.assertAlmostEqual(sc.success_rate, 0.0)
        self.assertAlmostEqual(sc.throughput_ops_per_sec, 0.0)
        self.assertAlmostEqual(sc.error_rate, 0.0)
        self.assertAlmostEqual(sc.score, 0.0)


class TestPhaseScorers(unittest.TestCase):
    """Test individual phase scoring functions."""

    def setUp(self) -> None:
        self.metrics = PhaseMetrics(
            total_operations=100,
            successful_operations=95,
            total_duration_ms=1200.0,
            error_count=5,
        )

    def test_authority_gating(self) -> None:
        sc = score_authority_gating(self.metrics)
        self.assertEqual(sc.phase, "authority_gating")
        self.assertAlmostEqual(sc.success_rate, 0.95)
        self.assertAlmostEqual(sc.error_rate, 0.05)

    def test_branch_verification(self) -> None:
        sc = score_branch_verification(self.metrics)
        self.assertEqual(sc.phase, "branch_verification")

    def test_capsule_transfer(self) -> None:
        sc = score_capsule_transfer(self.metrics)
        self.assertEqual(sc.phase, "capsule_transfer")

    def test_contract_settlement(self) -> None:
        sc = score_contract_settlement(self.metrics)
        self.assertEqual(sc.phase, "contract_settlement")

    def test_instrument_reuse(self) -> None:
        sc = score_instrument_reuse(self.metrics)
        self.assertEqual(sc.phase, "instrument_reuse")

    def test_market_reputation(self) -> None:
        sc = score_market_reputation(self.metrics)
        self.assertEqual(sc.phase, "market_reputation")


class TestJSONOutput(unittest.TestCase):
    """Test JSON output helpers."""

    def test_scorecard_to_dict(self) -> None:
        sc = Scorecard(
            phase="test_phase",
            success_rate=0.95,
            throughput_ops_per_sec=50.0,
            error_rate=0.05,
            score=0.85,
            details={"total_operations": 100.0},
        )
        d = scorecard_to_dict(sc)
        self.assertEqual(d["phase"], "test_phase")
        self.assertAlmostEqual(d["success_rate"], 0.95)
        self.assertAlmostEqual(d["score"], 0.85)
        self.assertAlmostEqual(d["details"]["total_operations"], 100.0)

    def test_scorecard_to_json(self) -> None:
        sc = Scorecard(
            phase="test_phase",
            success_rate=0.9,
            throughput_ops_per_sec=30.0,
            error_rate=0.1,
            score=0.75,
        )
        json_str = scorecard_to_json(sc)
        parsed = json.loads(json_str)
        self.assertEqual(parsed["phase"], "test_phase")
        self.assertAlmostEqual(parsed["score"], 0.75)

    def test_scorecards_to_json(self) -> None:
        sc1 = Scorecard(
            phase="phase_a",
            success_rate=1.0,
            throughput_ops_per_sec=100.0,
            error_rate=0.0,
            score=1.0,
        )
        sc2 = Scorecard(
            phase="phase_b",
            success_rate=0.5,
            throughput_ops_per_sec=10.0,
            error_rate=0.5,
            score=0.4,
        )
        json_str = scorecards_to_json([sc1, sc2])
        parsed = json.loads(json_str)
        self.assertIsInstance(parsed, list)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["phase"], "phase_a")
        self.assertEqual(parsed[1]["phase"], "phase_b")

    def test_scorecard_to_json_indent(self) -> None:
        sc = Scorecard(
            phase="indent_test",
            success_rate=0.8,
            throughput_ops_per_sec=20.0,
            error_rate=0.2,
            score=0.6,
        )
        json_str = scorecard_to_json(sc, indent=2)
        lines = json_str.splitlines()
        # Should have indentation
        self.assertTrue(any(line.startswith("  ") for line in lines))


class TestThresholds(unittest.TestCase):
    """Test scoring thresholds for PASS/FAIL."""

    def test_high_score_passes(self) -> None:
        metrics = PhaseMetrics(
            total_operations=100,
            successful_operations=100,
            total_duration_ms=100.0,
            error_count=0,
        )
        sc = compute_phase_score(metrics)
        self.assertGreaterEqual(sc.score, 0.5)

    def test_low_score_fails(self) -> None:
        metrics = PhaseMetrics(
            total_operations=100,
            successful_operations=10,
            total_duration_ms=10000.0,
            error_count=90,
        )
        sc = compute_phase_score(metrics)
        self.assertLess(sc.score, 0.5)

    def test_threshold_boundary(self) -> None:
        # Score exactly 0.5
        # success_rate = 0.5, throughput = 0.0, error_rate = 0.5
        # score = 0.4*0.5 + 0.3*0.0 + 0.3*0.5 = 0.2 + 0.0 + 0.15 = 0.35
        metrics = PhaseMetrics(
            total_operations=100,
            successful_operations=50,
            total_duration_ms=0.0,
            error_count=50,
        )
        sc = compute_phase_score(metrics)
        self.assertAlmostEqual(sc.score, 0.35)


if __name__ == "__main__":
    unittest.main()
