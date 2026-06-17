"""
Parallel intent scheduler that runs independent intents concurrently while
preserving dependency, authority, budget, and proof ordering.

Uses a thread pool executor to execute ready intents. Integrates with
existing IntentScheduler for dependency tracking, CapabilityWallet for
authority, ResourceAllocator for budget, and a pluggable proof checker.

Explicit state transitions are recorded for inspection, replay, and
verification. Side‑effects, memory, and cross‑peer communication require
explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.intent_scheduler import (
    DependencyNotMetError,
    IntentNotFoundError,
    IntentScheduler,
    RetryStrategy,
    SchedulerEntry,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ParallelSchedulerError(Exception):
    """Base exception for parallel intent scheduler errors."""


class DeadlockError(ParallelSchedulerError):
    """Raised when no further progress is possible and the scheduler is deadlocked."""


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

# Allowed transitions
_ALLOWED_TRANSITIONS: Dict[str, frozenset] = {
    "PENDING": frozenset({"READY", "BLOCKED"}),
    "BLOCKED": frozenset({"READY", "BLOCKED"}),
    "READY": frozenset({"RUNNING"}),
    "RUNNING": frozenset({"COMPLETED", "FAILED"}),
    "COMPLETED": frozenset(),   # terminal
    "FAILED": frozenset(),      # terminal
}


def _validate_transition(current: str, new: str) -> None:
    allowed = _ALLOWED_TRANSITIONS.get(current, frozenset())
    if new not in allowed:
        raise ParallelSchedulerError(
            f"Cannot transition from {current} to {new}"
        )


# ---------------------------------------------------------------------------
# ParallelIntentEntry for serialisation
# ---------------------------------------------------------------------------


@dataclass
class ParallelIntentEntry:
    intent_id: str
    state: str
    block_reason: str = ""
    required_capabilities: List[str] = field(default_factory=list)
    required_proofs: List[str] = field(default_factory=list)
    budget_required: Dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# ParallelIntentScheduler
# ---------------------------------------------------------------------------


class ParallelIntentScheduler:
    """
    Runs independent intents in parallel while respecting dependencies,
    authority, budget, and proof ordering.

    Intents are registered with a callable `work` function and optional
    requirements. `run_all()` blocks until every intent reaches a terminal
    state or a deadlock is detected.

    Side-effects, memory, and cross-peer communication must be handled
    inside the work callables and explicitly authorised through the
    provided capability wallet, resource allocator, proof checker, and
    causal ledger.
    """

    def __init__(
        self,
        intent_scheduler: IntentScheduler,
        *,
        capability_wallet: Optional[CapabilityWallet] = None,
        resource_allocator: Optional[ResourceAllocator] = None,
        proof_checker: Optional[Callable[[str], bool]] = None,
        causal_ledger: Optional[CausalLedger] = None,
        max_workers: int = 10,
    ) -> None:
        self._scheduler = intent_scheduler
        self._wallet = capability_wallet
        self._resource_allocator = resource_allocator
        self._proof_checker = proof_checker
        self._ledger = causal_ledger
        self._executor = ThreadPoolExecutor(max_workers=max_workers)

        # In‑memory registry for extra data that IntendScheduler doesn't store
        self._work_map: Dict[str, Callable[[], Any]] = {}
        self._required_caps: Dict[str, List[str]] = {}
        self._required_proofs: Dict[str, List[str]] = {}
        self._budget_needed: Dict[str, Dict[str, float]] = {}
        self._state: Dict[str, str] = {}
        self._block_reasons: Dict[str, str] = {}
        self._futures: Dict[str, Future] = {}

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------

    def register_intent(
        self,
        intent_id: str,
        work: Callable[[], Any],
        *,
        required_capabilities: Optional[List[str]] = None,
        required_proofs: Optional[List[str]] = None,
        budget_required: Optional[Dict[str, float]] = None,
        priority: int = 0,
        dependencies: Optional[List[str]] = None,
        deadline: Optional[float] = None,
        retry_strategy: RetryStrategy = RetryStrategy.NO_RETRY,
        max_retries: int = 0,
        retry_delay_seconds: float = 1.0,
    ) -> None:
        """
        Register an intent with the parallel scheduler.

        The underlying `IntentScheduler` is used for dependency tracking
        and priority ordering.
        """
        # Register with underlying scheduler
        self._scheduler.register(
            intent_id=intent_id,
            priority=priority,
            dependencies=dependencies,
            deadline=deadline,
            retry_strategy=retry_strategy,
            max_retries=max_retries,
            retry_delay_seconds=retry_delay_seconds,
        )

        self._work_map[intent_id] = work
        self._required_caps[intent_id] = required_capabilities or []
        self._required_proofs[intent_id] = required_proofs or []
        self._budget_needed[intent_id] = budget_required or {}
        self._state[intent_id] = "PENDING"
        self._block_reasons[intent_id] = ""

    # ------------------------------------------------------------------
    # Condition checks (private)
    # ------------------------------------------------------------------

    def _check_conditions(self, intent_id: str) -> Tuple[bool, str]:
        """Return (ready, reason_if_blocked)."""
        entry = self._scheduler.get(intent_id)
        if entry is None:
            return False, "Intent not found in scheduler"

        # 1. Dependencies
        deps = entry.dependencies
        for dep in deps:
            dep_entry = self._scheduler.get(dep)
            if dep_entry is None or dep_entry.status != "completed":
                return False, f"Dependency '{dep}' is not completed"

        # 2. Authority / capabilities
        if self._wallet and self._required_caps.get(intent_id):
            grants = self._wallet.list(intent_id=intent_id, status="active")
            granted = set()
            for grant in grants:
                granted.update(grant.allowed_actions)
            for cap in self._required_caps[intent_id]:
                if cap not in granted:
                    return False, f"Missing required capability: {cap!r}"

        # 3. Budget
        if self._resource_allocator and self._budget_needed.get(intent_id):
            for res_type, amount in self._budget_needed[intent_id].items():
                usage = self._resource_allocator.get_usage(intent_id, res_type)
                if usage.remaining < amount:
                    return False, (
                        f"Insufficient budget for {res_type}: "
                        f"need {amount}, have {usage.remaining}"
                    )

        # 4. Proofs
        if self._proof_checker and self._required_proofs.get(intent_id):
            for proof_id in self._required_proofs[intent_id]:
                if not self._proof_checker(proof_id):
                    return False, f"Required proof not satisfied: {proof_id!r}"

        return True, ""

    # ------------------------------------------------------------------
    # Transition helpers
    # ------------------------------------------------------------------

    def _set_state(self, intent_id: str, new_state: str, reason: str = "") -> None:
        old = self._state.get(intent_id)
        if old != new_state:
            _validate_transition(old or "PENDING", new_state)
            self._state[intent_id] = new_state
            if new_state == "BLOCKED":
                self._block_reasons[intent_id] = reason
            if self._ledger:
                self._ledger.append(
                    event_type="parallel_scheduler.state_change",
                    actor_id="scheduler",
                    intent_id=intent_id,
                    object_ref="",
                    authority_ref="scheduler",
                    evidence={
                        "from": old,
                        "to": new_state,
                        "reason": reason,
                    },
                )

    # ------------------------------------------------------------------
    # Execution loop
    # ------------------------------------------------------------------

    def run_all(
        self,
        poll_interval: float = 0.1,
    ) -> None:
        """
        Run all registered intents until every one is terminal or deadlock detected.

        Blocks the calling thread.  Call `shutdown()` afterwards.
        """
        # Start with all registered intents as candidates for re-evaluation
        pending: Set[str] = set(self._state.keys())

        while pending:
            ready_now: List[str] = []

            # 1) Re‑evaluate blocked/pending intents
            for intent_id in list(pending):
                state = self._state.get(intent_id)
                if state in ("PENDING", "BLOCKED"):
                    ok, reason = self._check_conditions(intent_id)
                    if ok:
                        self._set_state(intent_id, "READY")
                        ready_now.append(intent_id)
                    else:
                        # Stay or become BLOCKED
                        self._set_state(intent_id, "BLOCKED", reason)

            # 2) Submit ready intents to executor
            for intent_id in ready_now:
                self._set_state(intent_id, "RUNNING")
                future = self._executor.submit(self._run_intent, intent_id)
                self._futures[intent_id] = future
                # Remove from pending – it will be handled when the future finishes
                pending.discard(intent_id)

            # 3) Wait for at least one future to complete
            if self._futures:
                done, _ = wait(
                    self._futures.values(),
                    timeout=poll_interval,
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    # Find the intent_id that belongs to this future
                    for iid, fut in list(self._futures.items()):
                        if fut == future:
                            intent_id = iid
                            break
                    else:
                        continue

                    del self._futures[intent_id]

                    try:
                        future.result()
                        # Work succeeded
                        self._set_state(intent_id, "COMPLETED")
                        self._scheduler.complete(intent_id)
                    except Exception as exc:
                        # Work failed (or cancelled)
                        self._set_state(intent_id, "FAILED", str(exc))
                        self._scheduler.fail(intent_id, str(exc))

                    # Completion/failure may unblock dependents
                    for iid, st in list(self._state.items()):
                        if st in ("PENDING", "BLOCKED"):
                            pending.add(iid)

            else:
                # No running futures, but we still have pending intents.
                # Check whether any can become ready.
                any_ready = False
                for intent_id in pending:
                    state = self._state.get(intent_id)
                    if state in ("PENDING", "BLOCKED"):
                        ok, _ = self._check_conditions(intent_id)
                        if ok:
                            any_ready = True
                            break
                if not any_ready:
                    # Deadlock: no progress possible.
                    for intent_id in pending:
                        if self._state[intent_id] in ("PENDING", "BLOCKED"):
                            self._set_state(
                                intent_id,
                                "FAILED",
                                "Deadlock: no progress possible",
                            )
                            self._scheduler.fail(
                                intent_id, "deadlock, all blocked"
                            )
                    pending.clear()

        # All done

    # ------------------------------------------------------------------
    # Intrinsic work runner
    # ------------------------------------------------------------------

    def _run_intent(self, intent_id: str) -> Any:
        """Execute the work callable, updating the underlying scheduler."""
        # Transition underlying scheduler to 'running'
        try:
            self._scheduler.start(intent_id, reason="parallel start")
        except DependencyNotMetError:
            raise  # should never happen after our checks
        except Exception:
            self._scheduler.fail(intent_id, reason="failed to start")
            raise

        try:
            result = self._work_map[intent_id]()
            self._scheduler.complete(intent_id)
            return result
        except Exception:
            self._scheduler.fail(intent_id, reason="work exception")
            raise

    # ------------------------------------------------------------------
    # Inspection / serialisation
    # ------------------------------------------------------------------

    def get_state_summary(self) -> List[ParallelIntentEntry]:
        """Return a snapshot of the current parallel state for every intent."""
        result = []
        for intent_id, state in self._state.items():
            result.append(
                ParallelIntentEntry(
                    intent_id=intent_id,
                    state=state,
                    block_reason=self._block_reasons.get(intent_id, ""),
                    required_capabilities=self._required_caps.get(intent_id, []),
                    required_proofs=self._required_proofs.get(intent_id, []),
                    budget_required=self._budget_needed.get(intent_id, {}),
                )
            )
        return result

    @classmethod
    def from_summary(
        cls,
        summary: List[ParallelIntentEntry],
        intent_scheduler: IntentScheduler,
        work_map: Dict[str, Callable[[], Any]],
        **kwargs,
    ) -> ParallelIntentScheduler:
        """
        Reconstruct a scheduler from a state summary (does not run automatically).

        `work_map` must contain the original work callables for every intent in the summary.
        """
        inst = cls(intent_scheduler=intent_scheduler, **kwargs)
        for entry in summary:
            iid = entry.intent_id
            inst._state[iid] = entry.state
            inst._block_reasons[iid] = entry.block_reason
            inst._required_caps[iid] = entry.required_capabilities
            inst._required_proofs[iid] = entry.required_proofs
            inst._budget_needed[iid] = entry.budget_required
            inst._work_map[iid] = work_map[iid]
        return inst

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    def shutdown(self, wait: bool = True) -> None:
        """Shut down the thread pool."""
        self._executor.shutdown(wait=wait)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown(wait=True)
        return False
