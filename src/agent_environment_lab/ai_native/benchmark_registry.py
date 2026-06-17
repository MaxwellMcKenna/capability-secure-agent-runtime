"""
Benchmark Registry: register, run, and inspect benchmarks for AI-native substrate components.

Provides a SQLite-backed registry where each benchmark has an id, category,
required capabilities, and a callable factory. Runs are recorded with explicit
state transitions (queued -> running -> completed/failed) and full result
serialisation. Authority, money, side-effects, memory, and cross-peer
communication considerations are addressed via required capabilities and
optional proof inputs.

Wave: Resource Economics And Performance (DS-201 – DS-210).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from agent_environment_lab.ai_native.performance_benchmarks import (
    BenchmarkResult,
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
    _measure,
)
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.models import Action


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_BENCHMARK_STATES = frozenset({"queued", "running", "completed", "failed"})

_BENCHMARK_OPERATIONS = 100  # default operation count for performance runs

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BenchmarkRegistryError(Exception):
    """Base exception for benchmark registry errors."""
    pass


class DuplicateBenchmarkError(BenchmarkRegistryError):
    """Raised when registering a benchmark with an existing id."""
    pass


class BenchmarkNotFoundError(BenchmarkRegistryError):
    """Raised when a benchmark id is not found."""
    pass


class DeniedBenchmarkError(BenchmarkRegistryError):
    """Raised when required capabilities or proofs are not satisfied."""
    pass


class InvalidStateTransitionError(BenchmarkRegistryError):
    """Raised when a benchmark run state transition is invalid."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class BenchmarkSpec:
    """Static definition of a benchmark."""
    benchmark_id: str
    name: str
    category: str
    required_capabilities: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BenchmarkRunRecord:
    """Record of a single benchmark execution."""
    run_id: str
    benchmark_id: str
    state: str  # queued, running, completed, failed
    result_json: str = ""  # serialized BenchmarkResult or error message
    capability_proof_json: str = ""  # optional proof provided at run time
    started_at: str = ""
    finished_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Pre-built benchmark factories
# ---------------------------------------------------------------------------

# Each factory returns a zero-argument callable that returns a BenchmarkResult.


def _factory_scheduler_register() -> Callable[[], BenchmarkResult]:
    def runner():
        scheduler = IntentScheduler(db_path=":memory:")
        try:
            return benchmark_scheduler_register(
                scheduler, operations=_BENCHMARK_OPERATIONS
            )
        finally:
            scheduler.close()
    return runner


def _factory_scheduler_transition() -> Callable[[], BenchmarkResult]:
    def runner():
        scheduler = IntentScheduler(db_path=":memory:")
        try:
            return benchmark_scheduler_transition(
                scheduler, operations=_BENCHMARK_OPERATIONS
            )
        finally:
            scheduler.close()
    return runner


def _factory_ledger_append() -> Callable[[], BenchmarkResult]:
    def runner():
        ledger = CausalLedger(db_path=":memory:")
        try:
            return benchmark_ledger_append(ledger, operations=_BENCHMARK_OPERATIONS)
        finally:
            ledger.close()
    return runner


def _factory_ledger_replay() -> Callable[[], BenchmarkResult]:
    def runner():
        ledger = CausalLedger(db_path=":memory:")
        try:
            return benchmark_ledger_replay(ledger, operations=_BENCHMARK_OPERATIONS)
        finally:
            ledger.close()
    return runner


def _factory_gate_issue() -> Callable[[], BenchmarkResult]:
    def runner():
        gate = CapabilityGate()
        return benchmark_gate_issue(gate, operations=_BENCHMARK_OPERATIONS)
    return runner


def _factory_gate_authorize() -> Callable[[], BenchmarkResult]:
    def runner():
        gate = CapabilityGate()
        return benchmark_gate_authorize(gate, operations=_BENCHMARK_OPERATIONS)
    return runner


def _factory_mesh_route() -> Callable[[], BenchmarkResult]:
    def runner():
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
            return benchmark_mesh_route(router, operations=50)
        finally:
            router.close()
            peer_registry.close()
            reputation_ledger.close()
            agent_market.close()
    return runner


def _factory_capsule_sync_export() -> Callable[[], BenchmarkResult]:
    def runner():
        journal = CapsuleSyncJournal(db_path=":memory:")
        try:
            return benchmark_capsule_sync_export(journal, operations=_BENCHMARK_OPERATIONS)
        finally:
            journal.close()
    return runner


def _factory_capsule_sync_import() -> Callable[[], BenchmarkResult]:
    def runner():
        journal = CapsuleSyncJournal(db_path=":memory:")
        try:
            return benchmark_capsule_sync_import(journal, operations=_BENCHMARK_OPERATIONS)
        finally:
            journal.close()
    return runner


def _factory_verifier_register() -> Callable[[], BenchmarkResult]:
    def runner():
        mesh = VerifierMesh(db_path=":memory:")
        try:
            return benchmark_verifier_register(mesh, operations=_BENCHMARK_OPERATIONS)
        finally:
            mesh.close()
    return runner


def _factory_verifier_run_static() -> Callable[[], BenchmarkResult]:
    def runner():
        mesh = VerifierMesh(db_path=":memory:")
        try:
            return benchmark_verifier_run_static(mesh, operations=_BENCHMARK_OPERATIONS)
        finally:
            mesh.close()
    return runner


def _factory_memory_miner() -> Callable[[], BenchmarkResult]:
    """Mine insights from a ledger with mixed events."""
    def _load_ledger(ledger: CausalLedger, operations: int) -> None:
        for i in range(operations):
            passed = (i % 5 != 0)  # some failures
            event_type = "test.event" if i % 3 else "denied.action"
            ledger.append(
                event_type=event_type,
                actor_id="benchmark",
                intent_id=f"intent_{i % 10}",
                object_ref=f"/benchmark/{i}",
                authority_ref="self" if i % 2 else "other",
                evidence={"key": "value"},
                passed=passed,
            )

    def runner():
        ledger = CausalLedger(db_path=":memory:")
        try:
            _load_ledger(ledger, 500)
            miner = CausalMemoryMiner(ledger)
            return _measure(
                name="memory.miner",
                operations=1,
                fn=miner.summarize,
                metadata={"type": "causal_memory_miner"},
            )
        finally:
            ledger.close()
    return runner


def _factory_market_create_listing() -> Callable[[], BenchmarkResult]:
    """Stress AgentMarket listing creation."""
    def runner():
        market = AgentMarket(db_path=":memory:")
        try:
            return _measure(
                name="market.create_listing",
                operations=_BENCHMARK_OPERATIONS,
                fn=lambda: market.create_listing(
                    seller_id="bench",
                    affordance_name="bench_cap",
                    price=1.0,
                ),
                metadata={"type": "agent_market"},
            )
        finally:
            market.close()
    return runner


# Registry of predefined benchmarks: benchmark_id -> (spec, factory)
_PREDEFINED = {
    "scheduler.register": (
        BenchmarkSpec("scheduler.register", "Scheduler Register", "scheduler"),
        _factory_scheduler_register,
    ),
    "scheduler.transition": (
        BenchmarkSpec("scheduler.transition", "Scheduler Transition", "scheduler"),
        _factory_scheduler_transition,
    ),
    "ledger.append": (
        BenchmarkSpec("ledger.append", "Ledger Append", "ledger"),
        _factory_ledger_append,
    ),
    "ledger.replay": (
        BenchmarkSpec("ledger.replay", "Ledger Replay", "ledger"),
        _factory_ledger_replay,
    ),
    "gate.issue": (
        BenchmarkSpec("gate.issue", "Capability Gate Issue", "capability_gate"),
        _factory_gate_issue,
    ),
    "gate.authorize": (
        BenchmarkSpec("gate.authorize", "Capability Gate Authorize", "capability_gate"),
        _factory_gate_authorize,
    ),
    "mesh.route": (
        BenchmarkSpec("mesh.route", "Mesh Route", "mesh"),
        _factory_mesh_route,
    ),
    "capsule.sync_export": (
        BenchmarkSpec("capsule.sync_export", "Capsule Sync Export", "capsule_sync"),
        _factory_capsule_sync_export,
    ),
    "capsule.sync_import": (
        BenchmarkSpec("capsule.sync_import", "Capsule Sync Import", "capsule_sync"),
        _factory_capsule_sync_import,
    ),
    "verifier.register": (
        BenchmarkSpec("verifier.register", "Verifier Register", "verifier"),
        _factory_verifier_register,
    ),
    "verifier.run_static": (
        BenchmarkSpec("verifier.run_static", "Verifier Run Static", "verifier"),
        _factory_verifier_run_static,
    ),
    "memory.miner": (
        BenchmarkSpec("memory.miner", "Causal Memory Miner", "memory"),
        _factory_memory_miner,
    ),
    "market.create_listing": (
        BenchmarkSpec("market.create_listing", "Market Create Listing", "market"),
        _factory_market_create_listing,
    ),
}


# ---------------------------------------------------------------------------
# BenchmarkRegistry
# ---------------------------------------------------------------------------


class BenchmarkRegistry:
    """
    SQLite-backed registry for benchmarks.

    Supports registering benchmarks (with optional required capabilities) and
    running them. Runs progress through queued → running → completed/failed.
    Required capabilities are checked against an optional capability proof that
    must be provided at run time.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        # In-memory registry of callable factories
        self._run_fns: Dict[str, Callable[[], BenchmarkResult]] = {}
        # Keep track of all registered benchmark ids for duplicate detection
        self._registered_ids: set = set()
        # Load all predefined benchmarks
        self._register_predefined()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS benchmarks (
                benchmark_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                required_capabilities TEXT NOT NULL DEFAULT '[]',
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                benchmark_id TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'queued',
                result_json TEXT NOT NULL DEFAULT '',
                capability_proof_json TEXT NOT NULL DEFAULT '',
                started_at TEXT NOT NULL DEFAULT '',
                finished_at TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (benchmark_id) REFERENCES benchmarks(benchmark_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_runs_benchmark_id
            ON runs(benchmark_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Predefined benchmarks
    # ------------------------------------------------------------------

    def _register_predefined(self) -> None:
        """Register the built-in benchmarks from _PREDEFINED."""
        for benchmark_id, (spec, factory) in _PREDEFINED.items():
            self._registered_ids.add(benchmark_id)
            self._persist_benchmark_spec(spec)
            self._run_fns[benchmark_id] = factory()

    # ------------------------------------------------------------------
    # Manual registration
    # ------------------------------------------------------------------

    def register(
        self,
        benchmark_id: str,
        name: str,
        category: str,
        required_capabilities: Optional[List[str]] = None,
        fn: Optional[Callable[[], BenchmarkResult]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> BenchmarkSpec:
        """
        Register a new benchmark.

        If fn is provided it must be a zero-argument callable returning a
        BenchmarkResult.  Duplicate benchmark_id raises DuplicateBenchmarkError.

        Returns the BenchmarkSpec.
        """
        with self._lock:
            if benchmark_id in self._registered_ids:
                raise DuplicateBenchmarkError(
                    f"Benchmark '{benchmark_id}' is already registered"
                )
            spec = BenchmarkSpec(
                benchmark_id=benchmark_id,
                name=name,
                category=category,
                required_capabilities=required_capabilities or [],
                metadata=metadata or {},
            )
            self._registered_ids.add(benchmark_id)
            self._persist_benchmark_spec(spec)
            if fn is not None:
                self._run_fns[benchmark_id] = fn
            return spec

    def _persist_benchmark_spec(self, spec: BenchmarkSpec) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "INSERT OR REPLACE INTO benchmarks (benchmark_id, name, category, required_capabilities, metadata) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                spec.benchmark_id,
                spec.name,
                spec.category,
                json.dumps(spec.required_capabilities, sort_keys=True),
                json.dumps(spec.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get(self, benchmark_id: str) -> Optional[BenchmarkSpec]:
        """Retrieve a BenchmarkSpec by id."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT benchmark_id, name, category, required_capabilities, metadata FROM benchmarks WHERE benchmark_id = ?",
            (benchmark_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return BenchmarkSpec(
            benchmark_id=row["benchmark_id"],
            name=row["name"],
            category=row["category"],
            required_capabilities=json.loads(row["required_capabilities"]),
            metadata=json.loads(row["metadata"]),
        )

    def list(self, category: Optional[str] = None) -> List[BenchmarkSpec]:
        """List all registered benchmarks, optionally filtered by category."""
        query = "SELECT benchmark_id, name, category, required_capabilities, metadata FROM benchmarks"
        params: list[Any] = []
        if category is not None:
            query += " WHERE category = ?"
            params.append(category)
        query += " ORDER BY benchmark_id"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [
            BenchmarkSpec(
                benchmark_id=row["benchmark_id"],
                name=row["name"],
                category=row["category"],
                required_capabilities=json.loads(row["required_capabilities"]),
                metadata=json.loads(row["metadata"]),
            )
            for row in cur.fetchall()
        ]

    # ------------------------------------------------------------------
    # Run a benchmark
    # ------------------------------------------------------------------

    def run(
        self,
        benchmark_id: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> BenchmarkRunRecord:
        """
        Execute a benchmark and return the run record.

        If the benchmark's required_capabilities are non-empty, a capability_proof
        dict must be provided that satisfies the requirements.  Currently the
        proof must contain a key 'capabilities' with a list of strings that
        includes all required capabilities.  Fails with DeniedBenchmarkError if
        not.

        The run record is persisted in the SQLite database with full JSON
        serialisation of the result.

        Returns a BenchmarkRunRecord (state = completed/failed).
        """
        with self._lock:
            spec = self.get(benchmark_id)
            if spec is None:
                raise BenchmarkNotFoundError(
                    f"Benchmark '{benchmark_id}' is not registered"
                )

            fn = self._run_fns.get(benchmark_id)
            if fn is None:
                raise BenchmarkNotFoundError(
                    f"No runnable function for benchmark '{benchmark_id}'"
                )

            # Check capabilities
            if spec.required_capabilities:
                if not capability_proof:
                    raise DeniedBenchmarkError(
                        f"Benchmark '{benchmark_id}' requires capabilities "
                        f"{spec.required_capabilities}, but no proof was provided"
                    )
                proof_caps = set(capability_proof.get("capabilities", []))
                if not set(spec.required_capabilities).issubset(proof_caps):
                    raise DeniedBenchmarkError(
                        f"Proof does not cover required capabilities: "
                        f"{set(spec.required_capabilities) - proof_caps}"
                    )

            run_id = _generate_id()
            record = BenchmarkRunRecord(
                run_id=run_id,
                benchmark_id=benchmark_id,
                state="queued",
                capability_proof_json=json.dumps(capability_proof or {}, sort_keys=True),
                metadata={"spec": spec.name},
            )
            self._persist_run(record)

        # Execute outside lock to allow concurrent runs (though benchmarks are fast)
        record.state = "running"
        record.started_at = _now_iso()
        self._update_run_state(record)

        try:
            result = fn()
            result_dict = asdict(result)
            # Convert any non-serializable types
            record.result_json = json.dumps(result_dict, default=str, sort_keys=True)
            record.state = "completed"
        except Exception as e:
            record.result_json = json.dumps({"error": str(e)})
            record.state = "failed"
        finally:
            record.finished_at = _now_iso()
            self._update_run_state(record)

        return record

    def _persist_run(self, record: BenchmarkRunRecord) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO runs (run_id, benchmark_id, state, result_json, capability_proof_json, started_at, finished_at, metadata) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                record.run_id,
                record.benchmark_id,
                record.state,
                record.result_json,
                record.capability_proof_json,
                record.started_at,
                record.finished_at,
                json.dumps(record.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

    def _update_run_state(self, record: BenchmarkRunRecord) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE runs SET state = ?, result_json = ?, started_at = ?, finished_at = ? WHERE run_id = ?",
            (
                record.state,
                record.result_json,
                record.started_at,
                record.finished_at,
                record.run_id,
            ),
        )
        self._conn.commit()

    def get_run(self, run_id: str) -> Optional[BenchmarkRunRecord]:
        """Retrieve a run record by id."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT run_id, benchmark_id, state, result_json, capability_proof_json, started_at, finished_at, metadata FROM runs WHERE run_id = ?",
            (run_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return BenchmarkRunRecord(
            run_id=row["run_id"],
            benchmark_id=row["benchmark_id"],
            state=row["state"],
            result_json=row["result_json"],
            capability_proof_json=row["capability_proof_json"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            metadata=json.loads(row["metadata"]),
        )

    def list_runs(self, benchmark_id: Optional[str] = None) -> List[BenchmarkRunRecord]:
        """List run records, optionally filtered by benchmark_id."""
        query = "SELECT * FROM runs"
        params: list[Any] = []
        if benchmark_id is not None:
            query += " WHERE benchmark_id = ?"
            params.append(benchmark_id)
        query += " ORDER BY started_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [
            BenchmarkRunRecord(
                run_id=row["run_id"],
                benchmark_id=row["benchmark_id"],
                state=row["state"],
                result_json=row["result_json"],
                capability_proof_json=row["capability_proof_json"],
                started_at=row["started_at"],
                finished_at=row["finished_at"],
                metadata=json.loads(row["metadata"]),
            )
            for row in cur.fetchall()
        ]

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
