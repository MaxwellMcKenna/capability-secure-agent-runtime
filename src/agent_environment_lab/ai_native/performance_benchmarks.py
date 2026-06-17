"""
Performance benchmarks for AI-native substrate components.

Measures throughput for scheduler, ledger, capability gate, mesh, capsule sync,
and verifier operations. All benchmarks are deterministic and use in-memory
stores unless otherwise noted.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler, RetryStrategy
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.mesh_router import MeshRouter, RouteRequest
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market import AgentMarket, MarketListing
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Benchmark result types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BenchmarkResult:
    """Result of a single benchmark run."""
    name: str
    operations: int
    elapsed_seconds: float
    throughput: float  # operations per second
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkSuite:
    """Collection of benchmark results."""
    results: List[BenchmarkResult] = field(default_factory=list)

    def add(self, result: BenchmarkResult) -> None:
        self.results.append(result)

    def summary(self) -> Dict[str, Any]:
        """Return a summary dict with all results."""
        return {
            "benchmarks": [
                {
                    "name": r.name,
                    "operations": r.operations,
                    "elapsed_seconds": round(r.elapsed_seconds, 4),
                    "throughput": round(r.throughput, 2),
                    "metadata": r.metadata,
                }
                for r in self.results
            ],
            "total_operations": sum(r.operations for r in self.results),
            "total_elapsed_seconds": round(sum(r.elapsed_seconds for r in self.results), 4),
        }


# ---------------------------------------------------------------------------
# Benchmark helpers
# ---------------------------------------------------------------------------


def _measure(
    name: str,
    operations: int,
    fn: Callable[[], Any],
    metadata: Optional[Dict[str, Any]] = None,
) -> BenchmarkResult:
    """Measure throughput of a callable over a given number of operations."""
    start = time.monotonic()
    for _ in range(operations):
        fn()
    elapsed = time.monotonic() - start
    throughput = operations / elapsed if elapsed > 0 else float("inf")
    return BenchmarkResult(
        name=name,
        operations=operations,
        elapsed_seconds=elapsed,
        throughput=throughput,
        metadata=metadata or {},
    )


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Scheduler benchmarks
# ---------------------------------------------------------------------------


def benchmark_scheduler_register(
    scheduler: IntentScheduler,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of scheduler.register()."""
    ids: List[str] = []

    def setup() -> None:
        nonlocal ids
        ids = [_generate_id() for _ in range(operations)]

    setup()

    def op() -> None:
        intent_id = ids.pop()
        scheduler.register(
            intent_id=intent_id,
            priority=0,
            retry_strategy=RetryStrategy.NO_RETRY,
        )

    return _measure(
        name="scheduler.register",
        operations=operations,
        fn=op,
        metadata={"store": "sqlite:memory"},
    )


def benchmark_scheduler_transition(
    scheduler: IntentScheduler,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of scheduler state transitions (register + start + complete)."""
    ids: List[str] = [_generate_id() for _ in range(operations)]

    def op() -> None:
        intent_id = ids.pop()
        scheduler.register(
            intent_id=intent_id,
            priority=0,
            retry_strategy=RetryStrategy.NO_RETRY,
        )
        scheduler.start(intent_id)
        scheduler.complete(intent_id)

    return _measure(
        name="scheduler.transition",
        operations=operations,
        fn=op,
        metadata={"store": "sqlite:memory"},
    )


# ---------------------------------------------------------------------------
# Ledger benchmarks
# ---------------------------------------------------------------------------


def benchmark_ledger_append(
    ledger: CausalLedger,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of ledger.append()."""
    ids: List[str] = [_generate_id() for _ in range(operations)]

    def op() -> None:
        intent_id = ids.pop()
        ledger.append(
            event_type="benchmark.event",
            actor_id="benchmark",
            intent_id=intent_id,
            object_ref=f"/benchmark/{intent_id}",
            authority_ref="self",
            evidence={"key": "value"},
        )

    return _measure(
        name="ledger.append",
        operations=operations,
        fn=op,
        metadata={"store": "sqlite:memory"},
    )


def benchmark_ledger_replay(
    ledger: CausalLedger,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of ledger.replay() after appending events."""
    # Pre-populate
    for i in range(operations):
        ledger.append(
            event_type="benchmark.event",
            actor_id="benchmark",
            intent_id=_generate_id(),
            object_ref=f"/benchmark/{i}",
            authority_ref="self",
            evidence={"key": "value"},
        )

    def op() -> None:
        ledger.replay()

    return _measure(
        name="ledger.replay",
        operations=1,  # replay is a single operation over all events
        fn=op,
        metadata={"store": "sqlite:memory", "events_in_store": operations},
    )


# ---------------------------------------------------------------------------
# Capability gate benchmarks
# ---------------------------------------------------------------------------


def benchmark_gate_issue(
    gate: CapabilityGate,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of gate.issue()."""
    def op() -> None:
        gate.issue(
            subject="benchmark_subject",
            adapter="*",
            allowed_actions=("read", "write"),
            ttl_seconds=3600,
        )

    return _measure(
        name="gate.issue",
        operations=operations,
        fn=op,
        metadata={"algorithm": "HS256"},
    )


def benchmark_gate_authorize(
    gate: CapabilityGate,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of gate.authorize_action()."""
    # Pre-issue a token
    token = gate.issue(
        subject="benchmark_subject",
        adapter="*",
        allowed_actions=("read", "write"),
        ttl_seconds=3600,
    )
    action = Action(
        kind="read",
        target_id="benchmark_target",
        params={},
        capability_id=token.token_id,
    )

    def op() -> None:
        gate.authorize_action(
            action=action,
            adapter_name="benchmark",
            action_def=None,
            capability_id=token.token_id,
        )

    return _measure(
        name="gate.authorize",
        operations=operations,
        fn=op,
        metadata={"algorithm": "HS256"},
    )


# ---------------------------------------------------------------------------
# Mesh router benchmarks
# ---------------------------------------------------------------------------


def benchmark_mesh_route(
    router: MeshRouter,
    operations: int = 100,
) -> BenchmarkResult:
    """Measure throughput of router.route()."""
    # Pre-populate peers, reputation, and market listings
    for i in range(10):
        card = create_card(
            agent_id=f"peer_{i}",
            display_name=f"Peer {i}",
            endpoint=f"local://peer_{i}",
            capabilities=["benchmark_cap"],
        )
        router._peer_registry.publish_card(card)
        router._reputation_ledger.record(f"peer_{i}", 0.5 + (i * 0.05))
        router._agent_market.create_listing(
            seller_id=f"peer_{i}",
            required_capabilities=["benchmark_cap"],
            price=0.1 + (i * 0.01),
            title=f"Listing {i}",
        )

    request = RouteRequest(required_capability="benchmark_cap")

    def op() -> None:
        router.route(request)

    return _measure(
        name="mesh.route",
        operations=operations,
        fn=op,
        metadata={"peers": 10, "store": "sqlite:memory"},
    )


# ---------------------------------------------------------------------------
# Capsule sync benchmarks
# ---------------------------------------------------------------------------


def benchmark_capsule_sync_export(
    journal: CapsuleSyncJournal,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of journal.record_export()."""
    ids: List[str] = [_generate_id() for _ in range(operations)]

    def op() -> None:
        capsule_id = ids.pop()
        capsule_data = {
            "capsule_id": capsule_id,
            "owner": "benchmark",
            "title": "Benchmark Capsule",
            "artifacts": {"data": "value"},
            "updated_at": "2025-01-01T00:00:00.000000Z",
        }
        journal.record_export(capsule_id, capsule_data)

    return _measure(
        name="capsule_sync.export",
        operations=operations,
        fn=op,
        metadata={"store": "sqlite:memory"},
    )


def benchmark_capsule_sync_import(
    journal: CapsuleSyncJournal,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of journal.record_import()."""
    ids: List[str] = [_generate_id() for _ in range(operations)]

    def op() -> None:
        capsule_id = ids.pop()
        capsule_data = {
            "capsule_id": capsule_id,
            "owner": "benchmark",
            "title": "Benchmark Capsule",
            "artifacts": {"data": "value"},
            "updated_at": "2025-01-01T00:00:00.000000Z",
        }
        journal.record_import(capsule_id, capsule_data)

    return _measure(
        name="capsule_sync.import",
        operations=operations,
        fn=op,
        metadata={"store": "sqlite:memory"},
    )


# ---------------------------------------------------------------------------
# Verifier benchmarks
# ---------------------------------------------------------------------------


def benchmark_verifier_register(
    mesh: VerifierMesh,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of mesh.register()."""
    def op() -> None:
        spec = VerifierSpec(
            name="benchmark_verifier",
            verifier_type="static_check",
            check_data="truthy",
        )
        mesh.register(spec)

    return _measure(
        name="verifier.register",
        operations=operations,
        fn=op,
        metadata={"store": "sqlite:memory"},
    )


def benchmark_verifier_run_static(
    mesh: VerifierMesh,
    operations: int = 1000,
) -> BenchmarkResult:
    """Measure throughput of mesh.run() with static_check verifiers."""
    # Pre-register a static verifier
    spec = VerifierSpec(
        name="benchmark_static",
        verifier_type="static_check",
        check_data="truthy",
    )
    registered = mesh.register(spec)
    verifier_id = registered.verifier_id

    def op() -> None:
        mesh.run(verifier_id)

    return _measure(
        name="verifier.run_static",
        operations=operations,
        fn=op,
        metadata={"store": "sqlite:memory", "verifier_type": "static_check"},
    )


# ---------------------------------------------------------------------------
# Full benchmark suite
# ---------------------------------------------------------------------------


def run_all_benchmarks(
    operations_scheduler: int = 100,
    operations_ledger: int = 100,
    operations_gate: int = 100,
    operations_mesh: int = 50,
    operations_capsule_sync: int = 100,
    operations_verifier: int = 100,
) -> BenchmarkSuite:
    """Run all benchmarks with configurable operation counts.

    Args:
        operations_scheduler: Number of scheduler operations.
        operations_ledger: Number of ledger operations.
        operations_gate: Number of capability gate operations.
        operations_mesh: Number of mesh routing operations.
        operations_capsule_sync: Number of capsule sync operations.
        operations_verifier: Number of verifier operations.

    Returns:
        A BenchmarkSuite containing all results.
    """
    suite = BenchmarkSuite()

    # --- Scheduler benchmarks ---
    scheduler = IntentScheduler(db_path=":memory:")
    try:
        suite.add(benchmark_scheduler_register(scheduler, operations_scheduler))
        suite.add(benchmark_scheduler_transition(scheduler, operations_scheduler))
    finally:
        scheduler.close()

    # --- Ledger benchmarks ---
    ledger = CausalLedger(db_path=":memory:")
    try:
        suite.add(benchmark_ledger_append(ledger, operations_ledger))
        suite.add(benchmark_ledger_replay(ledger, operations_ledger))
    finally:
        ledger.close()

    # --- Capability gate benchmarks ---
    gate = CapabilityGate()
    try:
        suite.add(benchmark_gate_issue(gate, operations_gate))
        suite.add(benchmark_gate_authorize(gate, operations_gate))
    finally:
        pass  # No close needed for in-memory gate

    # --- Mesh router benchmarks ---
    peer_registry = PeerRegistry(db_path=":memory:")
    reputation_ledger = ReputationLedger(db_path=":memory:")
    agent_market = AgentMarket(db_path=":memory:")
    router = MeshRouter(
        peer_registry=peer_registry,
        reputation_ledger=reputation_ledger,
        agent_market=agent_market,
        db_path=":memory:",
    )
    try:
        suite.add(benchmark_mesh_route(router, operations_mesh))
    finally:
        router.close()
        peer_registry.close()
        reputation_ledger.close()
        agent_market.close()

    # --- Capsule sync benchmarks ---
    journal = CapsuleSyncJournal(db_path=":memory:")
    try:
        suite.add(benchmark_capsule_sync_export(journal, operations_capsule_sync))
        suite.add(benchmark_capsule_sync_import(journal, operations_capsule_sync))
    finally:
        journal.close()

    # --- Verifier benchmarks ---
    mesh = VerifierMesh(db_path=":memory:")
    try:
        suite.add(benchmark_verifier_register(mesh, operations_verifier))
        suite.add(benchmark_verifier_run_static(mesh, operations_verifier))
    finally:
        mesh.close()

    return suite


# ---------------------------------------------------------------------------
# Convenience: run with default counts
# ---------------------------------------------------------------------------


def default_benchmarks() -> BenchmarkSuite:
    """Run all benchmarks with default operation counts (small for CI)."""
    return run_all_benchmarks(
        operations_scheduler=100,
        operations_ledger=100,
        operations_gate=100,
        operations_mesh=50,
        operations_capsule_sync=100,
        operations_verifier=100,
    )


def ci_benchmarks() -> BenchmarkSuite:
    """Run a minimal set of benchmarks for CI (very small counts)."""
    return run_all_benchmarks(
        operations_scheduler=10,
        operations_ledger=10,
        operations_gate=10,
        operations_mesh=5,
        operations_capsule_sync=10,
        operations_verifier=10,
    )


# ---------------------------------------------------------------------------
# Module-level convenience
# ---------------------------------------------------------------------------


def run() -> BenchmarkSuite:
    """Run all benchmarks with default counts and return the suite."""
    return default_benchmarks()
