"""Tests for the benchmark_registry module (unittest version)."""

import json
import unittest

from agent_environment_lab.ai_native.benchmark_registry import (
    BenchmarkRegistry,
    BenchmarkSpec,
    BenchmarkRunRecord,
    BenchmarkNotFoundError,
    DuplicateBenchmarkError,
    DeniedBenchmarkError,
    _BENCHMARK_OPERATIONS,
)
from agent_environment_lab.ai_native.performance_benchmarks import BenchmarkResult


class TestBenchmarkRegistry(unittest.TestCase):
    """Tests for benchmark registry registration, execution, and persistence."""

    def setUp(self) -> None:
        self.registry = BenchmarkRegistry(db_path=":memory:")

    def tearDown(self) -> None:
        self.registry.close()

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def test_register_custom(self):
        dummy = lambda: BenchmarkResult(
            name="custom", operations=10, elapsed_seconds=0.1, throughput=100.0
        )
        spec = self.registry.register("custom.bench", "Custom Bench", "test", fn=dummy)
        self.assertEqual(spec.benchmark_id, "custom.bench")
        self.assertIsNotNone(self.registry.get("custom.bench"))

    def test_duplicate_register_raises(self):
        self.registry.register("dup.test", "Dup", "test")
        with self.assertRaises(DuplicateBenchmarkError):
            self.registry.register("dup.test", "Dup2", "test")

    def test_predefined_benchmarks_present(self):
        # All required categories should have at least one benchmark
        categories = {
            "scheduler", "ledger", "capability_gate", "mesh",
            "capsule_sync", "verifier", "memory", "market",
        }
        for cat in categories:
            self.assertGreaterEqual(
                len(self.registry.list(category=cat)), 1,
                f"No benchmarks in category {cat}",
            )

    def test_predefined_benchmarks_list_all(self):
        benchmarks = self.registry.list()
        # There are 13 predefined benchmarks (as defined in _PREDEFINED)
        self.assertEqual(len(benchmarks), 13)

    # ------------------------------------------------------------------
    # Running benchmarks
    # ------------------------------------------------------------------

    def test_run_success_ledger_append(self):
        record = self.registry.run("ledger.append")
        self.assertEqual(record.state, "completed")
        result = json.loads(record.result_json)
        self.assertEqual(result["name"], "ledger.append")
        self.assertEqual(result["operations"], _BENCHMARK_OPERATIONS)
        self.assertGreater(result["throughput"], 0)

    def test_run_custom_benchmark(self):
        def dummy() -> BenchmarkResult:
            return BenchmarkResult(
                name="custom", operations=10, elapsed_seconds=0.1, throughput=100.0,
            )
        self.registry.register("custom.run", "Custom Run", "test", fn=dummy)
        record = self.registry.run("custom.run")
        self.assertEqual(record.state, "completed")
        result = json.loads(record.result_json)
        self.assertEqual(result["name"], "custom")

    def test_run_memory_benchmark(self):
        record = self.registry.run("memory.miner")
        self.assertEqual(record.state, "completed")
        result = json.loads(record.result_json)
        self.assertEqual(result["name"], "memory.miner")
        self.assertGreater(result["throughput"], 0)

    def test_run_market_benchmark(self):
        record = self.registry.run("market.create_listing")
        self.assertEqual(record.state, "completed")
        result = json.loads(record.result_json)
        self.assertEqual(result["name"], "market.create_listing")
        self.assertGreater(result["throughput"], 0)

    def test_run_nonexistent_raises(self):
        with self.assertRaises(BenchmarkNotFoundError):
            self.registry.run("nonexistent.id")

    def test_run_with_required_capabilities_denied_no_proof(self):
        def dummy() -> BenchmarkResult:
            return BenchmarkResult(
                name="protected", operations=1, elapsed_seconds=0.0, throughput=1.0,
            )
        self.registry.register(
            "protected.bench",
            "Protected",
            "guard",
            required_capabilities=["super.power"],
            fn=dummy,
        )
        with self.assertRaises(DeniedBenchmarkError):
            self.registry.run("protected.bench")

    def test_run_with_required_capabilities_denied_insufficient_proof(self):
        def dummy() -> BenchmarkResult:
            return BenchmarkResult(
                name="protected", operations=1, elapsed_seconds=0.0, throughput=1.0,
            )
        self.registry.register(
            "protected.bench",
            "Protected",
            "guard",
            required_capabilities=["super.power"],
            fn=dummy,
        )
        with self.assertRaises(DeniedBenchmarkError):
            self.registry.run(
                "protected.bench",
                capability_proof={"capabilities": ["other"]},
            )

    def test_run_with_required_capabilities_allowed(self):
        def dummy() -> BenchmarkResult:
            return BenchmarkResult(
                name="ok", operations=1, elapsed_seconds=0.0, throughput=1.0,
            )
        self.registry.register(
            "ok.bench",
            "OK",
            "guard",
            required_capabilities=["super.power"],
            fn=dummy,
        )
        record = self.registry.run(
            "ok.bench",
            capability_proof={"capabilities": ["super.power", "extra"]},
        )
        self.assertEqual(record.state, "completed")
        result = json.loads(record.result_json)
        self.assertEqual(result["name"], "ok")

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def test_run_completes(self):
        record = self.registry.run("ledger.append")
        self.assertEqual(record.state, "completed")
        self.assertGreater(record.finished_at, record.started_at)

    def test_run_failed_due_to_exception(self):
        def faulty() -> BenchmarkResult:
            raise RuntimeError("boom")

        self.registry.register("faulty", "Faulty", "test", fn=faulty)
        record = self.registry.run("faulty")
        self.assertEqual(record.state, "failed")
        result = json.loads(record.result_json)
        self.assertIn("error", result)
        self.assertIn("boom", result["error"])

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def test_run_record_json_roundtrip(self):
        record = self.registry.run("ledger.append")
        stored = self.registry.get_run(record.run_id)
        self.assertIsNotNone(stored)
        parsed = json.loads(stored.result_json)
        self.assertEqual(parsed["name"], "ledger.append")
        self.assertGreater(parsed["throughput"], 0)

    def test_capability_proof_serialized(self):
        record = self.registry.run(
            "ledger.append", capability_proof={"capabilities": ["read"]}
        )
        stored = self.registry.get_run(record.run_id)
        proof = json.loads(stored.capability_proof_json)
        self.assertEqual(proof, {"capabilities": ["read"]})

    # ------------------------------------------------------------------
    # Edge cases
    # ------------------------------------------------------------------

    def test_register_without_fn_allowed(self):
        self.registry.register("no.fn", "No fn", "test")
        with self.assertRaisesRegex(BenchmarkNotFoundError, "No runnable function"):
            self.registry.run("no.fn")

    def test_register_with_none_fn(self):
        self.registry.register("none.fn", "None fn", "test", fn=None)
        with self.assertRaisesRegex(BenchmarkNotFoundError, "No runnable function"):
            self.registry.run("none.fn")

    def test_list_runs_empty(self):
        runs = self.registry.list_runs()
        self.assertEqual(len(runs), 0)

    def test_list_runs_filtered(self):
        self.registry.run("ledger.append")
        self.registry.run("ledger.replay")
        runs = self.registry.list_runs(benchmark_id="ledger.append")
        self.assertEqual(len(runs), 1)
        self.assertEqual(runs[0].benchmark_id, "ledger.append")


if __name__ == "__main__":
    unittest.main()
