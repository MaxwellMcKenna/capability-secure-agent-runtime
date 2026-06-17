"""
Tests for the parallel intent scheduler.
Covers successful parallel execution, dependency ordering, authority/budget
denials, deadlock detection, and state serialisation.
"""

import time
import threading
import pytest

from agent_environment_lab.ai_native.intent_scheduler import (
    IntentScheduler,
    RetryStrategy,
)
from agent_environment_lab.ai_native.parallel_intent_scheduler import (
    ParallelIntentScheduler,
    DeadlockError,
    ParallelIntentEntry,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def scheduler():
    """In‑memory intent scheduler."""
    return IntentScheduler(":memory:")


@pytest.fixture
def parallel(scheduler):
    """Base parallel scheduler with no extra checks."""
    return ParallelIntentScheduler(intent_scheduler=scheduler, max_workers=4)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class _Barrier:
    """A simple reusable barrier for synchronising test threads."""
    def __init__(self, n):
        self._n = n
        self._count = 0
        self._cond = threading.Condition()

    def wait(self):
        with self._cond:
            self._count += 1
            if self._count < self._n:
                self._cond.wait()
            else:
                self._count = 0
                self._cond.notify_all()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_two_independent_intents_run_in_parallel(parallel, scheduler):
    """Two independent intents should overlap in time."""
    barrier = _Barrier(2)
    runs = []

    def work_a():
        barrier.wait()
        time.sleep(0.1)
        runs.append("a")

    def work_b():
        barrier.wait()
        time.sleep(0.1)
        runs.append("b")

    parallel.register_intent("A", work_a)
    parallel.register_intent("B", work_b)

    start = time.monotonic()
    parallel.run_all()
    elapsed = time.monotonic() - start

    assert set(runs) == {"a", "b"}
    # Both should have been submitted concurrently; total time < sum of sleeps (0.2)
    # Allow generous margin for CI jitter
    assert elapsed < 0.3, f"Expected parallel execution, took {elapsed:.2f}s"


def test_dependency_ordering(parallel, scheduler):
    """C depends on A and B; A and B run in parallel, C waits."""
    order = []

    def work_a():
        time.sleep(0.1)
        order.append("a")

    def work_b():
        time.sleep(0.1)
        order.append("b")

    def work_c():
        order.append("c")

    parallel.register_intent("A", work_a)
    parallel.register_intent("B", work_b)
    parallel.register_intent("C", work_c, dependencies=["A", "B"])

    parallel.run_all()

    # A and B must finish before C starts
    assert order[2] == "c"
    # A and B order may vary, but both before c
    assert "a" in order[:2]
    assert "b" in order[:2]


def test_authority_denied(parallel, scheduler):
    """Intent with unmet capability requirement stays blocked/failed."""
    wallet = CapabilityWallet(":memory:")
    # No grant is issued for this intent
    parallel = ParallelIntentScheduler(
        intent_scheduler=scheduler, capability_wallet=wallet, max_workers=2
    )

    called = []
    parallel.register_intent(
        "X",
        lambda: called.append(1),
        required_capabilities=["special.cap"],
    )

    parallel.run_all()

    # Work must not have been called
    assert called == []
    # State should be terminal (deadlock → FAILED)
    entry = next(e for e in parallel.get_state_summary() if e.intent_id == "X")
    assert entry.state == "FAILED"


def test_budget_exceeded(parallel, scheduler):
    """Intent requiring more budget than allocated is blocked."""
    res = ResourceAllocator(":memory:")
    res.set_budget("X", "money_credits", 10.0)
    parallel = ParallelIntentScheduler(
        intent_scheduler=scheduler,
        resource_allocator=res,
        max_workers=2,
    )
    called = []
    parallel.register_intent(
        "X",
        lambda: called.append(1),
        budget_required={"money_credits": 100.0},   # far more than allocated
    )
    parallel.run_all()
    assert called == []
    entry = next(e for e in parallel.get_state_summary() if e.intent_id == "X")
    assert entry.state == "FAILED"


def test_proof_required(parallel, scheduler):
    """Intent with unmet proof requirement stays blocked."""
    proofs = {"proof_x": True, "proof_y": False}  # y is false

    def proof_check(proof_id: str) -> bool:
        return proofs.get(proof_id, False)

    parallel = ParallelIntentScheduler(
        intent_scheduler=scheduler,
        proof_checker=proof_check,
        max_workers=2,
    )
    called = []
    parallel.register_intent(
        "Z",
        lambda: called.append(1),
        required_proofs=["proof_y"],
    )
    parallel.run_all()
    assert called == []
    entry = next(e for e in parallel.get_state_summary() if e.intent_id == "Z")
    assert entry.state == "FAILED"


def test_deadlock_detection_circular_dependencies(parallel, scheduler):
    """Circular dependencies cause deadlock detection and fail all remaining."""
    parallel.register_intent("P", lambda: None, dependencies=["Q"])
    parallel.register_intent("Q", lambda: None, dependencies=["P"])

    parallel.run_all()

    for e in parallel.get_state_summary():
        assert e.state == "FAILED"
        assert "deadlock" in e.block_reason.lower()


def test_state_serialisation(parallel, scheduler):
    """Round‑tripping state via get_state_summary / from_summary."""
    parallel.register_intent("A", lambda: None, required_capabilities=["cap_a"])
    # Let one intent complete successfully
    parallel.run_all()

    summary = parallel.get_state_summary()
    assert len(summary) == 1
    assert summary[0].intent_id == "A"
    assert summary[0].state in ("COMPLETED", "FAILED")  # depends on cap

    # Reconstruct a new scheduler with the same state
    work_map = {"A": lambda: None}
    parallel2 = ParallelIntentScheduler.from_summary(
        summary, intent_scheduler=scheduler, work_map=work_map,
    )
    summary2 = parallel2.get_state_summary()
    assert len(summary2) == 1
    assert summary2[0].state == summary[0].state


def test_invalid_transition_raises(parallel, scheduler):
    """Directly setting an invalid state transition should raise."""
    parallel.register_intent("X", lambda: None)
    with pytest.raises(Exception):
        parallel._set_state("X", "RUNNING", "illegal jump")  # from PENDING cannot go to RUNNING


def test_completed_dependency_unblocks_dependent(parallel, scheduler):
    """When a dependency finishes, a blocked intent becomes ready and runs."""
    order = []

    def a(): time.sleep(0.05); order.append("a")
    def b(): order.append("b")

    parallel.register_intent("A", a)
    parallel.register_intent("B", b, dependencies=["A"])
    # A will finish before B is evaluated, but the loop should pick up B after A completes
    parallel.run_all()

    assert order == ["a", "b"]
    for e in parallel.get_state_summary():
        assert e.state == "COMPLETED"
