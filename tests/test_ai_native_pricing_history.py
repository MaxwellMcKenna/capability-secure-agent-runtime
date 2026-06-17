"""
Tests for the PricingHistory module.
"""

import json
import os
import tempfile
import unittest

from agent_environment_lab.ai_native.pricing_history import (
    PriceObservation,
    PriceSummary,
    PricingHistory,
)


class TestPriceObservation(unittest.TestCase):
    """Test PriceObservation dataclass."""

    def test_defaults(self) -> None:
        obs = PriceObservation()
        self.assertTrue(obs.observation_id)
        self.assertEqual(obs.capability, "")
        self.assertEqual(obs.price, 0.0)
        self.assertEqual(obs.currency, "FCT")
        self.assertEqual(obs.quality, 0.0)
        self.assertEqual(obs.latency_ms, 0.0)
        self.assertEqual(obs.demand, 0.0)
        self.assertEqual(obs.proof_strength, 0.0)
        self.assertEqual(obs.provider_id, "")
        self.assertEqual(obs.buyer_id, "")
        self.assertEqual(obs.ref, "")
        self.assertEqual(obs.metadata, {})
        self.assertTrue(obs.created_at)

    def test_custom_values(self) -> None:
        obs = PriceObservation(
            capability="code_review",
            price=10.0,
            currency="FCT",
            quality=0.9,
            latency_ms=150.0,
            demand=0.7,
            proof_strength=0.95,
            provider_id="agent_provider_1",
            buyer_id="agent_buyer_1",
            ref="contract_123",
            metadata={"source": "market"},
        )
        self.assertEqual(obs.capability, "code_review")
        self.assertEqual(obs.price, 10.0)
        self.assertEqual(obs.quality, 0.9)
        self.assertEqual(obs.latency_ms, 150.0)
        self.assertEqual(obs.demand, 0.7)
        self.assertEqual(obs.proof_strength, 0.95)
        self.assertEqual(obs.provider_id, "agent_provider_1")
        self.assertEqual(obs.buyer_id, "agent_buyer_1")
        self.assertEqual(obs.ref, "contract_123")
        self.assertEqual(obs.metadata, {"source": "market"})


class TestPricingHistory(unittest.TestCase):
    """Test PricingHistory store."""

    def setUp(self) -> None:
        self.db_fd, self.db_path = tempfile.mkstemp(suffix=".db")
        self.store = PricingHistory(self.db_path)

    def tearDown(self) -> None:
        self.store.close()
        os.close(self.db_fd)
        os.unlink(self.db_path)

    def test_record_and_get_observation(self) -> None:
        obs = self.store.record_observation(
            capability="code_review",
            price=10.0,
            quality=0.9,
            latency_ms=150.0,
            demand=0.7,
            proof_strength=0.95,
            provider_id="agent_provider_1",
            buyer_id="agent_buyer_1",
            ref="contract_123",
        )
        self.assertTrue(obs.observation_id)
        self.assertEqual(obs.capability, "code_review")
        self.assertEqual(obs.price, 10.0)

        # Retrieve by capability
        results = self.store.get_observations(capability="code_review")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].observation_id, obs.observation_id)
        self.assertEqual(results[0].price, 10.0)

    def test_get_observations_with_filters(self) -> None:
        self.store.record_observation(
            capability="code_review",
            price=10.0,
            provider_id="p1",
            buyer_id="b1",
        )
        self.store.record_observation(
            capability="data_analysis",
            price=20.0,
            provider_id="p2",
            buyer_id="b2",
        )
        self.store.record_observation(
            capability="code_review",
            price=15.0,
            provider_id="p1",
            buyer_id="b2",
        )

        # Filter by capability
        results = self.store.get_observations(capability="code_review")
        self.assertEqual(len(results), 2)

        # Filter by provider
        results = self.store.get_observations(provider_id="p2")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].capability, "data_analysis")

        # Filter by buyer
        results = self.store.get_observations(buyer_id="b1")
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].capability, "code_review")

        # Combined filter
        results = self.store.get_observations(
            capability="code_review",
            provider_id="p1",
        )
        self.assertEqual(len(results), 2)

    def test_get_observations_limit(self) -> None:
        for i in range(5):
            self.store.record_observation(
                capability="test_cap",
                price=float(i),
            )
        results = self.store.get_observations(capability="test_cap", limit=3)
        self.assertEqual(len(results), 3)

    def test_get_observations_since(self) -> None:
        import time
        obs1 = self.store.record_observation(
            capability="test_cap",
            price=10.0,
        )
        time.sleep(0.01)
        obs2 = self.store.record_observation(
            capability="test_cap",
            price=20.0,
        )
        results = self.store.get_observations(
            capability="test_cap",
            since=obs1.created_at,
        )
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].observation_id, obs2.observation_id)

    def test_summary_after_records(self) -> None:
        self.store.record_observation(
            capability="code_review",
            price=10.0,
            quality=0.8,
            latency_ms=100.0,
            demand=0.5,
            proof_strength=0.9,
        )
        self.store.record_observation(
            capability="code_review",
            price=20.0,
            quality=0.9,
            latency_ms=200.0,
            demand=0.6,
            proof_strength=0.95,
        )
        self.store.record_observation(
            capability="code_review",
            price=30.0,
            quality=0.7,
            latency_ms=150.0,
            demand=0.7,
            proof_strength=0.85,
        )

        summary = self.store.get_summary("code_review")
        self.assertIsNotNone(summary)
        self.assertEqual(summary.capability, "code_review")
        self.assertEqual(summary.min_price, 10.0)
        self.assertEqual(summary.max_price, 30.0)
        self.assertAlmostEqual(summary.avg_price, 20.0)
        self.assertEqual(summary.median_price, 20.0)
        self.assertEqual(summary.count, 3)
        self.assertAlmostEqual(summary.avg_quality, 0.8)
        self.assertAlmostEqual(summary.avg_latency_ms, 150.0)
        self.assertAlmostEqual(summary.avg_demand, 0.6)
        self.assertAlmostEqual(summary.avg_proof_strength, 0.9)

    def test_summary_none_for_missing_capability(self) -> None:
        summary = self.store.get_summary("nonexistent")
        self.assertIsNone(summary)

    def test_list_capabilities(self) -> None:
        self.store.record_observation(capability="cap_a", price=1.0)
        self.store.record_observation(capability="cap_b", price=2.0)
        self.store.record_observation(capability="cap_a", price=3.0)

        caps = self.store.list_capabilities()
        self.assertEqual(sorted(caps), ["cap_a", "cap_b"])

    def test_get_trend(self) -> None:
        self.store.record_observation(
            capability="test_cap",
            price=10.0,
        )
        self.store.record_observation(
            capability="test_cap",
            price=20.0,
        )
        # Use a large window to ensure we get results
        trend = self.store.get_trend("test_cap", window_minutes=10080)  # 7 days
        self.assertEqual(len(trend), 2)

    def test_serialization_roundtrip(self) -> None:
        obs = PriceObservation(
            capability="test",
            price=42.0,
            quality=0.5,
            latency_ms=100.0,
            demand=0.3,
            proof_strength=0.8,
            provider_id="p",
            buyer_id="b",
            ref="r",
            metadata={"key": "value"},
        )
        d = obs.__dict__
        restored = PriceObservation(**d)
        self.assertEqual(restored.capability, "test")
        self.assertEqual(restored.price, 42.0)
        self.assertEqual(restored.metadata, {"key": "value"})

    def test_edge_case_zero_price(self) -> None:
        obs = self.store.record_observation(
            capability="free_service",
            price=0.0,
        )
        self.assertEqual(obs.price, 0.0)
        summary = self.store.get_summary("free_service")
        self.assertIsNotNone(summary)
        self.assertEqual(summary.min_price, 0.0)
        self.assertEqual(summary.max_price, 0.0)

    def test_edge_case_high_precision(self) -> None:
        obs = self.store.record_observation(
            capability="precise",
            price=0.0000001,
            quality=0.9999999,
            latency_ms=0.001,
            demand=0.0000001,
            proof_strength=1.0,
        )
        self.assertAlmostEqual(obs.price, 0.0000001)
        summary = self.store.get_summary("precise")
        self.assertIsNotNone(summary)
        self.assertAlmostEqual(summary.avg_price, 0.0000001)

    def test_denial_missing_capability(self) -> None:
        """Test that querying a non-existent capability returns empty list."""
        results = self.store.get_observations(capability="nonexistent")
        self.assertEqual(results, [])

    def test_denial_empty_summary(self) -> None:
        """Test that summary for non-existent capability returns None."""
        summary = self.store.get_summary("nonexistent")
        self.assertIsNone(summary)

    def test_multiple_currencies(self) -> None:
        self.store.record_observation(
            capability="test",
            price=10.0,
            currency="FCT",
        )
        self.store.record_observation(
            capability="test",
            price=20.0,
            currency="USD",
        )
        results = self.store.get_observations(capability="test")
        self.assertEqual(len(results), 2)
        currencies = {r.currency for r in results}
        self.assertEqual(currencies, {"FCT", "USD"})


if __name__ == "__main__":
    unittest.main()
