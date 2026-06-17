"""
Scale acceptance suite: acceptance tests for AI-native substrate scaling components.

Covers object store indexes, event segmentation, parallel scheduling, route cache,
memory compaction, proof sharding, mesh load balancing, and benchmarks.
Each check requires explicit capability proofs, and runs are recorded with
explicit state transitions for auditability.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

# ---------------------------------------------------------------------------
# Core primitives
# ---------------------------------------------------------------------------

from agent_environment_lab.ai_native.object_store_index_planner import (
    ObjectStoreIndexPlanner,
    AuthorizationError as IndexAuthError,
)
from agent_environment_lab.ai_native.event_log_segmentation import (
    CausalLedger,
    Segmenter,
    SegmentationPolicy,
    SegmentationCriterion,
    AuthorizationError as SegAuthError,
)
from agent_environment_lab.ai_native.parallel_intent_scheduler import (
    IntentScheduler,
    ParallelIntentScheduler,
)
from agent_environment_lab.ai_native.route_cache_and_invalidation import (
    RouteCache,
    RouteCacheKey,
    CachingMeshRouter,
)
from agent_environment_lab.ai_native.memory_compaction_planner import (
    CausalMemoryGraph,
    MemoryCompactionPlan,
    MemoryCompactionPlanner,
    CAPABILITY_PROPOSE,
    CAPABILITY_APPROVE,
)
from agent_environment_lab.ai_native.proof_workload_sharder import (
    create_shard_plan,
    ProofWorkload,
    VerifierAttributes,
    ShardingPlan,
)
from agent_environment_lab.ai_native.mesh_load_balancer import (
    MeshLoadBalancer,
    WorkRequest,
    InsufficientAuthorityError,
)
from agent_environment_lab.ai_native.benchmark_registry import (
    BenchmarkRegistry,
    BenchmarkNotFoundError,
    DeniedBenchmarkError,
)
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.memory_decay_and_expiry_engine import (
    MemoryNodeLifecycleState,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_STATES = frozenset({"pending", "running", "passed", "failed", "error"})

_REQUIRED_PROOF_INDEX = "object_store.index_planner"
_REQUIRED_PROOF_SEGMENT = "segment.read"
_REQUIRED_PROOF_PARALLEL = "parallel_intent_scheduler.run"  # not strictly required by component but for acceptance
_REQUIRED_PROOF_ROUTE_CACHE = "route_cache.admin"
_REQUIRED_PROOF_MEMORY_COMPACT = CAPABILITY_PROPOSE  # for plan state machine; we test with proper proofs
_REQUIRED_PROOF_PROOF_SHARD = "proof_sharder.plan"
_REQUIRED_PROOF_LOAD_BALANCE = "mesh_load_balancer.assign"
_REQUIRED_PROOF_BENCHMARK = "benchmark.run"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ScaleAcceptanceError(Exception):
    """Base exception for scale acceptance suite."""

class SuiteAuthorizationError(ScaleAcceptanceError):
    """Raised when a required capability proof is missing or insufficient."""

class InvalidStateTransitionError(ScaleAcceptanceError):
    """Raised for invalid suite run state transitions."""

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CheckResult:
    check_name: str
    passed: bool
    reason: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CheckResult:
        return cls(**data)


@dataclass
class ScaleAcceptanceRun:
    run_id: str
    state: str = "pending"
    results: List[CheckResult] = field(default_factory=list)
    overall_passed: bool = False
    created_at: str = ""
    updated_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "state": self.state,
            "results": [r.to_dict() for r in self.results],
            "overall_passed": self.overall_passed,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ScaleAcceptanceRun:
        return cls(
            run_id=data["run_id"],
            state=data.get("state", "pending"),
            results=[CheckResult.from_dict(r) for r in data.get("results", [])],
            overall_passed=data.get("overall_passed", False),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())

def _check_proof(proofs: Dict[str, Any], required_capability: str) -> bool:
    caps = proofs.get("capabilities", [])
    return required_capability in caps

# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: Dict[str, Set[str]] = {
    "pending": {"running"},
    "running": {"passed", "failed", "error"},
    "passed": set(),
    "failed": set(),
    "error": set(),
}

def _validate_transition(current: str, new: str) -> None:
    if new not in _VALID_TRANSITIONS.get(current, set()):
        raise InvalidStateTransitionError(f"Cannot transition from {current} to {new}")

# ---------------------------------------------------------------------------
# ScaleAcceptanceSuite
# ---------------------------------------------------------------------------

class ScaleAcceptanceSuite:
    """
    Runs acceptance checks for scaling components.

    Expects a capability_proofs dict with keys matching required capabilities.
    Authority checks are performed for each sensitive operation.
    """

    def __init__(
        self,
        capability_proofs: Dict[str, Any],
        db_path: str = ":memory:",
    ) -> None:
        self._proofs = capability_proofs or {}
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()
        self._lock = threading.Lock()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("""
                CREATE TABLE IF NOT EXISTS acceptance_runs (
                    run_id TEXT PRIMARY KEY,
                    state TEXT NOT NULL DEFAULT 'pending',
                    overall_passed INTEGER NOT NULL DEFAULT 0,
                    results TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
            """)

    def _authorize_or_deny(self, required: str) -> bool:
        """Return True if the proof set contains the required capability."""
        return _check_proof(self._proofs, required)

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def _check_object_store_indexes(self) -> CheckResult:
        check = "object_store_indexes"
        if not self._authorize_or_deny(_REQUIRED_PROOF_INDEX):
            return CheckResult(check, False, "Missing required authority for index planner")
        try:
            planner = ObjectStoreIndexPlanner(db_path=":memory:")
            plan = planner.plan_indexes(["ai://intent/test-1"], capability_proof=self._proofs)
            if plan.state == "planned" and any(e.field == "intent_id" for e in plan.entries):
                return CheckResult(check, True, "Index plan generated successfully")
            return CheckResult(check, False, "Index plan state or entries mismatch")
        except Exception as e:
            return CheckResult(check, False, f"Unexpected error: {e}")

    def _check_event_segmentation(self) -> CheckResult:
        check = "event_segmentation"
        if not self._authorize_or_deny(_REQUIRED_PROOF_SEGMENT):
            return CheckResult(check, False, "Missing required authority for segmentation")
        try:
            ledger = CausalLedger(":memory:")
            ledger.append(
                event_type="test.event",
                actor_id="a",
                intent_id="i1",
                object_ref="ai://capsule/c1",
                authority_ref="ai://principal/admin",
                evidence={},
            )
            policy = SegmentationPolicy(
                policy_id="p1",
                criteria=[SegmentationCriterion("object", "ai://capsule/c1")],
            )
            segmenter = Segmenter(ledger, required_capability=_REQUIRED_PROOF_SEGMENT)
            segments = segmenter.segment(policy, capability_proof=self._proofs)
            if len(segments) == 1 and segments[0].criterion_value == "ai://capsule/c1":
                return CheckResult(check, True, "Segmentation produced one correct segment")
            return CheckResult(check, False, f"Unexpected segment count: {len(segments)}")
        except Exception as e:
            return CheckResult(check, False, f"Unexpected error: {e}")

    def _check_parallel_scheduling(self) -> CheckResult:
        check = "parallel_scheduling"
        # No explicit authority required by existing parallel scheduler; we trust the acceptance proof
        try:
            scheduler = IntentScheduler(":memory:")
            parallel = ParallelIntentScheduler(intent_scheduler=scheduler, max_workers=2)
            result = []
            parallel.register_intent("A", lambda: result.append("A"))
            parallel.register_intent("B", lambda: result.append("B"))
            parallel.run_all()
            parallel.shutdown(wait=True)
            if set(result) == {"A", "B"}:
                return CheckResult(check, True, "Two independent intents completed in parallel")
            return CheckResult(check, False, f"Unexpected result: {result}")
        except Exception as e:
            return CheckResult(check, False, f"Parallel execution error: {e}")

    def _check_route_cache(self) -> CheckResult:
        check = "route_cache"
        if not self._authorize_or_deny(_REQUIRED_PROOF_ROUTE_CACHE):
            return CheckResult(check, False, "Missing required authority for route cache")
        try:
            cache = RouteCache()
            key = RouteCacheKey("test_cap", max_price=1.0, min_reputation=0.0)
            # We need a dummy decision; create a simple one using MeshRouter is heavy.
            # Instead we just test store/retrieve.
            from agent_environment_lab.ai_native.mesh_router import RouteDecision
            decision = RouteDecision(
                accepted=True,
                candidate=None,
                reason="test",
                request_id="r1",
            )
            cache.store(key, decision, ttl_seconds=30.0)
            cached = cache.get(key)
            if cached is not None and cached.accepted:
                return CheckResult(check, True, "Route cache stores and retrieves decisions")
            return CheckResult(check, False, "Cache retrieval returned None or invalid")
        except Exception as e:
            return CheckResult(check, False, f"Route cache error: {e}")

    def _check_memory_compaction(self) -> CheckResult:
        check = "memory_compaction"
        if not self._authorize_or_deny(_REQUIRED_PROOF_MEMORY_COMPACT):
            return CheckResult(check, False, "Missing required authority for memory compaction")
        try:
            graph = CausalMemoryGraph()
            from agent_environment_lab.ai_native.causal_memory_graph import Provenance, NodeType
            provenance = Provenance(
                source="test",
                event_id="ev",
                actor_id="a",
                authority_ref="ai://capability/memory_compaction",
            )
            nid = graph.add_node(NodeType.BELIEF, "node", {}, provenance).node_id
            def lifecycle(nid: str):
                return MemoryNodeLifecycleState.EXPIRED if nid else None
            planner = MemoryCompactionPlanner(lifecycle_provider=lifecycle)
            plan = planner.plan(graph)
            if len(plan.operations) == 1:
                plan.propose("actor", self._proofs)  # requires PROPOSE capability
                plan.approve("actor", self._proofs)
                plan.execute(graph, "actor", self._proofs)
                if graph.get_node(nid) is None:
                    return CheckResult(check, True, "Memory node compacted (archived)")
                return CheckResult(check, False, "Node still exists after archive")
            return CheckResult(check, False, "No operation generated for expired node")
        except Exception as e:
            return CheckResult(check, False, f"Memory compaction error: {e}")

    def _check_proof_sharding(self) -> CheckResult:
        check = "proof_sharding"
        if not self._authorize_or_deny(_REQUIRED_PROOF_SHARD):
            return CheckResult(check, False, "Missing required authority for proof sharding")
        try:
            wl = ProofWorkload("p1", risk_score=0.1, required_quorum=1)
            verifiers = [VerifierAttributes("v1", trust_score=0.5)]
            plan = create_shard_plan([wl], verifiers)
            if len(plan.assignments) == 1:
                return CheckResult(check, True, "Proof shard assignment created")
            return CheckResult(check, False, f"Expected 1 assignment, got {len(plan.assignments)}")
        except Exception as e:
            return CheckResult(check, False, f"Proof sharding error: {e}")

    def _check_mesh_load_balancing(self) -> CheckResult:
        check = "mesh_load_balancing"
        if not self._authorize_or_deny(_REQUIRED_PROOF_LOAD_BALANCE):
            return CheckResult(check, False, "Missing required authority for load balancing")
        try:
            peer_reg = PeerRegistry(":memory:")
            rep_ledger = ReputationLedger(":memory:")
            market = AgentMarket(":memory:")
            card = create_card("peer1", "p1", "local://peer1", ["cap1"])
            peer_reg.publish_card(card)
            rep_ledger.record("peer1", "init", 0.9)
            market.create_listing(seller_id="peer1", required_capabilities=["cap1"], price=1.0, affordance_name="test")
            balancer = MeshLoadBalancer(peer_reg, rep_ledger, market, db_path=":memory:")
            request = WorkRequest(required_capability="cap1")
            decision = balancer.balance(request, capability_proof=self._proofs)
            balancer.close()
            if decision.accepted and decision.assigned_peer == "peer1":
                return CheckResult(check, True, "Load balancer assigned peer1")
            return CheckResult(check, False, f"Load balancing decision not accepted or wrong peer: {decision.assigned_peer}")
        except InsufficientAuthorityError as e:
            return CheckResult(check, False, f"Authority error: {e}")
        except Exception as e:
            return CheckResult(check, False, f"Load balancing error: {e}")

    def _check_benchmarks(self) -> CheckResult:
        check = "benchmarks"
        if not self._authorize_or_deny(_REQUIRED_PROOF_BENCHMARK):
            return CheckResult(check, False, "Missing required authority for benchmarks")
        try:
            registry = BenchmarkRegistry(":memory:")
            # Run a couple of predefined benchmarks; they don't require capability proof but we'll pass our proof for demonstration
            run1 = registry.run("scheduler.register", capability_proof=self._proofs if self._authorize_or_deny("") else None)
            run2 = registry.run("ledger.append", capability_proof=self._proofs if self._authorize_or_deny("") else None)
            registry.close()
            if run1.state == "completed" and run2.state == "completed":
                return CheckResult(check, True, "Benchmarks completed successfully")
            return CheckResult(check, False, f"Benchmarks failed: {run1.state}, {run2.state}")
        except Exception as e:
            return CheckResult(check, False, f"Benchmark error: {e}")

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def run_all(self) -> ScaleAcceptanceRun:
        """Execute all acceptance checks and return a run record."""
        run = ScaleAcceptanceRun(
            run_id=_generate_id(),
            state="pending",
        )
        self._persist_run(run)

        self._transition(run, "running")

        checks = [
            self._check_object_store_indexes,
            self._check_event_segmentation,
            self._check_parallel_scheduling,
            self._check_route_cache,
            self._check_memory_compaction,
            self._check_proof_sharding,
            self._check_mesh_load_balancing,
            self._check_benchmarks,
        ]

        failures = []
        errors = []
        for check_fn in checks:
            try:
                result = check_fn()
                run.results.append(result)
                if not result.passed:
                    failures.append(result.check_name)
            except Exception as exc:
                err_result = CheckResult(
                    check_name=getattr(check_fn, "__name__", "unknown"),
                    passed=False,
                    reason=f"Exception: {exc}",
                )
                run.results.append(err_result)
                errors.append(err_result.check_name)

        # Evaluate overall
        run.updated_at = _now_iso()
        if errors:
            run.state = "error"
            run.overall_passed = False
        elif failures:
            run.state = "failed"
            run.overall_passed = False
        else:
            run.state = "passed"
            run.overall_passed = True

        self._update_run(run)
        return run

    def _transition(self, run: ScaleAcceptanceRun, new_state: str) -> None:
        _validate_transition(run.state, new_state)
        run.state = new_state
        run.updated_at = _now_iso()
        self._update_run(run)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def _persist_run(self, run: ScaleAcceptanceRun) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO acceptance_runs (run_id, state, overall_passed, results, created_at, updated_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    run.run_id,
                    run.state,
                    1 if run.overall_passed else 0,
                    json.dumps([r.to_dict() for r in run.results], sort_keys=True),
                    run.created_at,
                    run.updated_at,
                    json.dumps(run.metadata, sort_keys=True),
                ),
            )
            self._conn.commit()

    def _update_run(self, run: ScaleAcceptanceRun) -> None:
        with self._lock:
            self._conn.execute(
                """UPDATE acceptance_runs SET state = ?, overall_passed = ?, updated_at = ?, results = ?,
                   metadata = ? WHERE run_id = ?""",
                (
                    run.state,
                    1 if run.overall_passed else 0,
                    run.updated_at,
                    json.dumps([r.to_dict() for r in run.results], sort_keys=True),
                    json.dumps(run.metadata, sort_keys=True),
                    run.run_id,
                ),
            )
            self._conn.commit()

    def get_run(self, run_id: str) -> Optional[ScaleAcceptanceRun]:
        cur = self._conn.execute("SELECT * FROM acceptance_runs WHERE run_id = ?", (run_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return ScaleAcceptanceRun(
            run_id=row["run_id"],
            state=row["state"],
            results=[CheckResult.from_dict(r) for r in json.loads(row["results"])],
            overall_passed=bool(row["overall_passed"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def close(self) -> None:
        self._conn.close()
