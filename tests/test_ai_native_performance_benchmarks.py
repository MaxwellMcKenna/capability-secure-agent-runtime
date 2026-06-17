"""
Tests for the performance benchmarks module.

Verifies that benchmarks run without error, produce valid results,
and handle edge cases (zero operations, empty stores, etc.).
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List

import pytest

from agent_environment_lab.ai_native.performance_benchmarks import (
    BenchmarkResult,
    BenchmarkSuite,
    run_all_benchmarks,
    default_benchmarks,
    ci_benchmarks,
    _measure,
    benchmark_scheduler_register,
    benchmark_scheduler_transition,
    benchmark_ledger_append,
    benchmark_ledger_replay,
    benchmark_gate_issue,
    benchmark_gate_authorize,
    benchmark_mesh_route,
    benchmark_capsule_sync_export,
    benchmark_capsule_sync_import,
    benchmark_verifier_register,
    benchmark_verifier_run_static,
)
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler, RetryStrategy
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.mesh_router import MeshRouter, RouteRequest
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def scheduler() -> IntentScheduler:
    s = IntentScheduler(db_path=":memory:")
    yield s
    s.close()


@pytest.fixture
def ledger() -> CausalLedger:
    l = CausalLedger(db_path=":memory:")
    yield l
    l.close()


@pytest.fixture
def gate() -> CapabilityGate:
    return CapabilityGate()


@pytest.fixture
def peer_registry() -> PeerRegistry:
    pr = PeerRegistry(db_path=":memory:")
    yield pr
    pr.close()


@pytest.fixture
def reputation_ledger() -> ReputationLedger:
    rl = ReputationLedger(db_path=":memory:")
    yield rl
    rl.close()


@pytest.fixture
def agent_market() -> AgentMarket:
    am = AgentMarket(db_path=":memory:")
    yield am
    am.close()


@pytest.fixture
def router(peer_registry, reputation_ledger, agent_market) -> MeshRouter:
    r = MeshRouter(
        peer_registry=peer_registry,
        reputation_ledger=reputation_ledger,
        agent_market=agent_market,
        db_path=":memory:",
    )
    yield r
    r.close()


@pytest.fixture
def journal() -> CapsuleSyncJournal:
    j = CapsuleSyncJournal(db_path=":memory:")
    yield j
    j.close()


@pytest.fixture
def verifier_mesh() -> VerifierMesh:
    vm = VerifierMesh(db_path=":memory:")
    yield vm
    vm.close()


# ---------------------------------------------------------------------------
# BenchmarkResult and BenchmarkSuite tests
# ---------------------------------------------------------------------------


class TestBenchmarkResult:
    def test_create(self) -> None:
        result = BenchmarkResult(
            name="test",
            operations=100,
            elapsed_seconds=0.5,
            throughput=200.0,
            metadata={"key": "value"},
        )
        assert result.name == "test"
        assert result.operations == 100
        assert result.elapsed_seconds == 0.5
        assert result.throughput == 200.0
        assert result.metadata == {"key": "value"}

    def test_infinite_throughput(self) -> None:
        result = BenchmarkResult(
            name="instant",
            operations=100,
            elapsed_seconds=0.0,
            throughput=float("inf"),
        )
        assert result.throughput == float("inf")


class TestBenchmarkSuite:
    def test_empty_suite(self) -> None:
        suite = BenchmarkSuite()
        summary = suite.summary()
        assert summary["benchmarks"] == []
        assert summary["total_operations"] == 0
        assert summary["total_elapsed_seconds"] == 0.0

    def test_add_and_summary(self) -> None:
        suite = BenchmarkSuite()
        suite.add(BenchmarkResult("a", 10, 0.1, 100.0))
        suite.add(BenchmarkResult("b", 20, 0.2, 100.0))
        summary = suite.summary()
        assert len(summary["benchmarks"]) == 2
        assert summary["total_operations"] == 30
        assert summary["total_elapsed_seconds"] == 0.3


# ---------------------------------------------------------------------------
# _measure helper tests
# ---------------------------------------------------------------------------


class TestMeasure:
    def test_basic_measurement(self) -> None:
        counter = 0

        def fn() -> None:
            nonlocal counter
            counter += 1

        result = _measure("count", 100, fn)
        assert result.name == "count"
        assert result.operations == 100
        assert result.elapsed_seconds > 0
        assert result.throughput > 0
        assert counter == 100

    def test_zero_operations(self) -> None:
        result = _measure("zero", 0, lambda: None)
        assert result.operations == 0
        assert result.throughput == float("inf")

    def test_metadata(self) -> None:
        result = _measure("meta", 1, lambda: None, metadata={"env": "test"})
        assert result.metadata == {"env": "test"}


# ---------------------------------------------------------------------------
# Scheduler benchmark tests
# ---------------------------------------------------------------------------


class TestSchedulerBenchmarks:
    def test_register(self, scheduler: IntentScheduler) -> None:
        result = benchmark_scheduler_register(scheduler, operations=10)
        assert result.name == "scheduler.register"
        assert result.operations == 10
        assert result.throughput > 0

    def test_transition(self, scheduler: IntentScheduler) -> None:
        result = benchmark_scheduler_transition(scheduler, operations=10)
        assert result.name == "scheduler.transition"
        assert result.operations == 10
        assert result.throughput > 0

    def test_register_zero(self, scheduler: IntentScheduler) -> None:
        result = benchmark_scheduler_register(scheduler, operations=0)
        assert result.operations == 0

    def test_transition_zero(self, scheduler: IntentScheduler) -> None:
        result = benchmark_scheduler_transition(scheduler, operations=0)
        assert result.operations == 0


# ---------------------------------------------------------------------------
# Ledger benchmark tests
# ---------------------------------------------------------------------------


class TestLedgerBenchmarks:
    def test_append(self, ledger: CausalLedger) -> None:
        result = benchmark_ledger_append(ledger, operations=10)
        assert result.name == "ledger.append"
        assert result.operations == 10
        assert result.throughput > 0

    def test_replay(self, ledger: CausalLedger) -> None:
        result = benchmark_ledger_replay(ledger, operations=10)
        assert result.name == "ledger.replay"
        assert result.operations == 1
        assert result.throughput > 0
        assert result.metadata.get("events_in_store") == 10

    def test_append_zero(self, ledger: CausalLedger) -> None:
        result = benchmark_ledger_append(ledger, operations=0)
        assert result.operations == 0

    def test_replay_empty(self, ledger: CausalLedger) -> None:
        result = benchmark_ledger_replay(ledger, operations=0)
        assert result.operations == 1
        assert result.metadata.get("events_in_store") == 0


# ---------------------------------------------------------------------------
# Capability gate benchmark tests
# ---------------------------------------------------------------------------


class TestGateBenchmarks:
    def test_issue(self, gate: CapabilityGate) -> None:
        result = benchmark_gate_issue(gate, operations=10)
        assert result.name == "gate.issue"
        assert result.operations == 10
        assert result.throughput > 0

    def test_authorize(self, gate: CapabilityGate) -> None:
        result = benchmark_gate_authorize(gate, operations=10)
        assert result.name == "gate.authorize"
        assert result.operations == 10
        assert result.throughput > 0

    def test_issue_zero(self, gate: CapabilityGate) -> None:
        result = benchmark_gate_issue(gate, operations=0)
        assert result.operations == 0

    def test_authorize_zero(self, gate: CapabilityGate) -> None:
        result = benchmark_gate_authorize(gate, operations=0)
        assert result.operations == 0


# ---------------------------------------------------------------------------
# Mesh router benchmark tests
# ---------------------------------------------------------------------------


class TestMeshBenchmarks:
    def test_route(self, router: MeshRouter) -> None:
        # Pre-populate peers
        for i in range(3):
            card = create_card(
                agent_id=f"peer_{i}",
                display_name=f"Peer {i}",
                endpoint=f"local://peer_{i}",
                capabilities=["test_cap"],
            )
            router._peer_registry.publish_card(card)
            router._reputation_ledger.record(f"peer_{i}", 0.5)
            router._agent_market.create_listing(
                seller_id=f"peer_{i}",
                required_capabilities=["test_cap"],
                price=0.1,
                title=f"Listing {i}",
            )

        result = benchmark_mesh_route(router, operations=5)
        assert result.name == "mesh.route"
        assert result.operations == 5
        assert result.throughput > 0

    def test_route_no_peers(self, router: MeshRouter) -> None:
        result = benchmark_mesh_route(router, operations=5)
        assert result.name == "mesh.route"
        assert result.operations == 5
        assert result.throughput > 0  # Should still complete quickly


# ---------------------------------------------------------------------------
# Capsule sync benchmark tests
# ---------------------------------------------------------------------------


class TestCapsuleSyncBenchmarks:
    def test_export(self, journal: CapsuleSyncJournal) -> None:
        result = benchmark_capsule_sync_export(journal, operations=10)
        assert result.name == "capsule_sync.export"
        assert result.operations == 10
        assert result.throughput > 0

    def test_import(self, journal: CapsuleSyncJournal) -> None:
        result = benchmark_capsule_sync_import(journal, operations=10)
        assert result.name == "capsule_sync.import"
        assert result.operations == 10
        assert result.throughput > 0

    def test_export_zero(self, journal: CapsuleSyncJournal) -> None:
        result = benchmark_capsule_sync_export(journal, operations=0)
        assert result.operations == 0

    def test_import_zero(self, journal: CapsuleSyncJournal) -> None:
        result = benchmark_capsule_sync_import(journal, operations=0)
        assert result.operations == 0


# ---------------------------------------------------------------------------
# Verifier benchmark tests
# ---------------------------------------------------------------------------


class TestVerifierBenchmarks:
    def test_register(self, verifier_mesh: VerifierMesh) -> None:
        result = benchmark_verifier_register(verifier_mesh, operations=10)
        assert result.name == "verifier.register"
        assert result.operations == 10
        assert result.throughput > 0

    def test_run_static(self, verifier_mesh: VerifierMesh) -> None:
        result = benchmark_verifier_run_static(verifier_mesh, operations=10)
        assert result.name == "verifier.run_static"
        assert result.operations == 10
        assert result.throughput > 0

    def test_register_zero(self, verifier_mesh: VerifierMesh) -> None:
        result = benchmark_verifier_register(verifier_mesh, operations=0)
        assert result.operations == 0

    def test_run_static_zero(self, verifier_mesh: VerifierMesh) -> None:
        result = benchmark_verifier_run_static(verifier_mesh, operations=0)
        assert result.operations == 0


# ---------------------------------------------------------------------------
# Integration tests: run_all_benchmarks
# ---------------------------------------------------------------------------


class TestRunAllBenchmarks:
    def test_default_benchmarks(self) -> None:
        suite = default_benchmarks()
        summary = suite.summary()
        assert len(summary["benchmarks"]) > 0
        assert summary["total_operations"] > 0
        assert summary["total_elapsed_seconds"] > 0

    def test_ci_benchmarks(self) -> None:
        suite = ci_benchmarks()
        summary = suite.summary()
        assert len(summary["benchmarks"]) > 0
        assert summary["total_operations"] > 0
        assert summary["total_elapsed_seconds"] > 0

    def test_custom_counts(self) -> None:
        suite = run_all_benchmarks(
            operations_scheduler=5,
            operations_ledger=5,
            operations_gate=5,
            operations_mesh=3,
            operations_capsule_sync=5,
            operations_verifier=5,
        )
        summary = suite.summary()
        assert len(summary["benchmarks"]) > 0
        # Each benchmark name should appear
        names = {b["name"] for b in summary["benchmarks"]}
        assert "scheduler.register" in names
        assert "scheduler.transition" in names
        assert "ledger.append" in names
        assert "ledger.replay" in names
        assert "gate.issue" in names
        assert "gate.authorize" in names
        assert "mesh.route" in names
        assert "capsule_sync.export" in names
        assert "capsule_sync.import" in names
        assert "verifier.register" in names
        assert "verifier.run_static" in names

    def test_zero_counts(self) -> None:
        suite = run_all_benchmarks(
            operations_scheduler=0,
            operations_ledger=0,
            operations_gate=0,
            operations_mesh=0,
            operations_capsule_sync=0,
            operations_verifier=0,
        )
        summary = suite.summary()
        assert len(summary["benchmarks"]) > 0
        # All benchmarks should have zero operations
        for b in summary["benchmarks"]:
            assert b["operations"] == 0


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_benchmark_with_slow_function(self) -> None:
        """Verify that a slow function produces a lower throughput."""
        def slow() -> None:
            time.sleep(0.01)

        result = _measure("slow", 5, slow)
        assert result.operations == 5
        assert result.elapsed_seconds >= 0.05
        assert result.throughput < 200  # Should be slower than 200 ops/sec

    def test_benchmark_with_fast_function(self) -> None:
        """Verify that a fast function produces a high throughput."""
        def fast() -> None:
            pass

        result = _measure("fast", 1000, fast)
        assert result.operations == 1000
        assert result.throughput > 1000  # Should be very fast

    def test_scheduler_benchmark_with_large_operations(self, scheduler: IntentScheduler) -> None:
        """Verify that large operation counts don't cause errors."""
        result = benchmark_scheduler_register(scheduler, operations=500)
        assert result.operations == 500
        assert result.throughput > 0

    def test_ledger_benchmark_with_large_operations(self, ledger: CausalLedger) -> None:
        """Verify that large operation counts don't cause errors."""
        result = benchmark_ledger_append(ledger, operations=500)
        assert result.operations == 500
        assert result.throughput > 0

    def test_gate_benchmark_with_large_operations(self, gate: CapabilityGate) -> None:
        """Verify that large operation counts don't cause errors."""
        result = benchmark_gate_issue(gate, operations=500)
        assert result.operations == 500
        assert result.throughput > 0

    def test_verifier_benchmark_with_large_operations(self, verifier_mesh: VerifierMesh) -> None:
        """Verify that large operation counts don't cause errors."""
        result = benchmark_verifier_register(verifier_mesh, operations=500)
        assert result.operations == 500
        assert result.throughput > 0

    def test_capsule_sync_benchmark_with_large_operations(self, journal: CapsuleSyncJournal) -> None:
        """Verify that large operation counts don't cause errors."""
        result = benchmark_capsule_sync_export(journal, operations=500)
        assert result.operations == 500
        assert result.throughput > 0


# ---------------------------------------------------------------------------
# Determinism tests
# ---------------------------------------------------------------------------


class TestDeterminism:
    def test_benchmark_result_is_frozen(self) -> None:
        result = BenchmarkResult("test", 10, 0.5, 20.0)
        with pytest.raises(AttributeError):
            result.name = "changed"  # type: ignore[misc]

    def test_benchmark_suite_is_mutable(self) -> None:
        suite = BenchmarkSuite()
        suite.add(BenchmarkResult("a", 1, 0.1, 10.0))
        assert len(suite.results) == 1

    def test_repeated_benchmarks_produce_similar_results(self, scheduler: IntentScheduler) -> None:
        """Verify that repeated benchmarks produce similar throughput (within 2x)."""
        r1 = benchmark_scheduler_register(scheduler, operations=50)
        r2 = benchmark_scheduler_register(scheduler, operations=50)
        # Throughput should be within 2x of each other
        ratio = max(r1.throughput, r2.throughput) / min(r1.throughput, r2.throughput)
        assert ratio < 2.0, f"Throughput ratio {ratio} exceeds 2x"
