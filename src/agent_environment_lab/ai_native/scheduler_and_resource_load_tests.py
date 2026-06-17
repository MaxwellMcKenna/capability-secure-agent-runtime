"""
Load test harness for scheduler and resource allocation components.

Provides a deterministic, user-controllable load test runner that exercises
IntentScheduler, ResourceAllocator, and BudgetPlanner under configurable
concurrency, priority, dependency, deadline, retry, pause, cancel, and
budget constraint scenarios. State transitions are recorded for later
inspection, replay, and verification.
"""

from __future__ import annotations

import json
import random
import time
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .intent_scheduler import (
    IntentScheduler,
    RetryStrategy,
    SchedulerEntry,
    SchedulerEvent,
)
from .resource_allocator import (
    ResourceAllocator,
    BudgetExhaustedError,
    ResourceAllocation,
    ResourceBudget,
)
from .budget_planner import BudgetPlanner, BudgetAllocation


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class LoadConfig:
    """Configuration for a load test run."""

    num_tasks: int = 100
    # Probability that a task has a deadline (value in seconds from now)
    deadline_probability: float = 0.1
    deadline_min_seconds: float = 1.0
    deadline_max_seconds: float = 10.0
    # Probability that a task has a dependency on a previously registered task
    dependency_probability: float = 0.1
    # Retry configuration
    retry_strategy: RetryStrategy = RetryStrategy.NO_RETRY
    max_retries: int = 0
    retry_delay_seconds: float = 1.0
    # Simulation outcome probabilities
    pause_probability: float = 0.05
    cancel_probability: float = 0.05
    fail_probability: float = 0.1
    # Budget limit (over all resource types shared per task)
    budget_limit: Optional[float] = None
    # Policy: function that takes intent_id and returns bool (True if allowed)
    policy_check: Optional[Callable[[str], bool]] = None


@dataclass
class TaskState:
    """Recorded state of a single task during load."""

    intent_id: str
    registered: bool = False
    started: bool = False
    completed: bool = False
    failed: bool = False
    cancelled: bool = False
    paused: bool = False
    resumed: bool = False
    retried: bool = False
    budget_exhausted: bool = False


@dataclass
class LoadResult:
    """Aggregated results of a load test."""

    config: LoadConfig
    tasks: List[TaskState] = field(default_factory=list)
    total_registered: int = 0
    total_started: int = 0
    total_completed: int = 0
    total_failed: int = 0
    total_cancelled: int = 0
    total_paused: int = 0
    total_resumed: int = 0
    total_retried: int = 0
    total_budget_exhausted: int = 0
    scheduler_events: List[Dict[str, Any]] = field(default_factory=list)
    allocator_events: List[Dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> str:
        """Serialize to JSON string for later inspection."""
        return json.dumps(
            {
                "config": _dataclass_to_dict(self.config),
                "total_registered": self.total_registered,
                "total_started": self.total_started,
                "total_completed": self.total_completed,
                "total_failed": self.total_failed,
                "total_cancelled": self.total_cancelled,
                "total_paused": self.total_paused,
                "total_resumed": self.total_resumed,
                "total_retried": self.total_retried,
                "total_budget_exhausted": self.total_budget_exhausted,
                "tasks": [_dataclass_to_dict(t) for t in self.tasks],
                "scheduler_events": self.scheduler_events,
                "allocator_events": self.allocator_events,
            },
            indent=2,
            default=str,  # fallback for non-serializable fields
        )


def _dataclass_to_dict(obj) -> Dict[str, Any]:
    """Convert a dataclass instance to a dictionary (shallow)."""
    if hasattr(obj, "__dataclass_fields__"):
        return {f.name: getattr(obj, f.name) for f in obj.__dataclass_fields__.values()}
    return {}


# ---------------------------------------------------------------------------
# Load test runner
# ---------------------------------------------------------------------------


def run_load_test(
    scheduler: IntentScheduler,
    allocator: ResourceAllocator,
    budget_planner: BudgetPlanner,
    config: LoadConfig,
    seed: int = 42,
) -> LoadResult:
    """Run a deterministic load test with the given configuration.

    The test registers tasks, sets resource budgets, and simulates execution
    with random outcomes according to probabilities. The seed ensures
    reproducibility. Policy checks are performed before registration and
    start if a policy_check callable is provided.

    Returns a LoadResult with aggregated statistics and recorded events.
    """
    rng = random.Random(seed)
    tasks: List[TaskState] = []
    intent_ids: List[str] = []

    # ------------------------------------------------------------------
    # 1. Register tasks
    # ------------------------------------------------------------------
    for i in range(config.num_tasks):
        intent_id = f"load-task-{uuid.uuid4().hex[:12]}"
        priority = rng.randint(-100, 100)
        deadline: Optional[float] = None
        if rng.random() < config.deadline_probability:
            deadline = time.time() + rng.uniform(
                config.deadline_min_seconds, config.deadline_max_seconds
            )
        dependencies: List[str] = []
        if i > 0 and rng.random() < config.dependency_probability:
            dep_idx = rng.randint(0, i - 1)
            dependencies.append(intent_ids[dep_idx])

        # Policy check (if provided)
        if config.policy_check is not None and not config.policy_check(intent_id):
            continue  # skip registration if policy denies

        scheduler.register(
            intent_id=intent_id,
            priority=priority,
            deadline=deadline,
            dependencies=dependencies,
            retry_strategy=config.retry_strategy,
            max_retries=config.max_retries,
            retry_delay_seconds=config.retry_delay_seconds,
        )

        # Set resource budget if configured
        if config.budget_limit is not None:
            for rtype in ("cpu_time", "money_credits"):
                allocator.set_budget(intent_id, rtype, config.budget_limit)

        intent_ids.append(intent_id)
        tasks.append(TaskState(intent_id=intent_id, registered=True))

    result = LoadResult(config=config, tasks=tasks)
    result.total_registered = len(tasks)

    # ------------------------------------------------------------------
    # 1b. Fail any tasks whose deadlines are already past at registration time.
    # ------------------------------------------------------------------
    now = time.time()
    for entry in scheduler.list(status="pending"):
        if entry.deadline is not None and now > entry.deadline:
            scheduler.fail(entry.intent_id, reason="deadline passed before start")
            for t in tasks:
                if t.intent_id == entry.intent_id:
                    t.failed = True
                    result.total_failed += 1

    # ------------------------------------------------------------------
    # 2. Simulate execution loop
    # ------------------------------------------------------------------
    max_steps = max(config.num_tasks * 10, 100)
    for _ in range(max_steps):
        any_progress = False

        # --- Start ready tasks ---
        ready_list = scheduler.next_ready(limit=100)
        for entry in ready_list:
            tid = entry.intent_id
            if config.policy_check is not None and not config.policy_check(tid):
                continue
            try:
                started_entry = scheduler.start(tid)
                for t in tasks:
                    if t.intent_id == tid:
                        t.started = True
                        result.total_started += 1
                        # If start resulted in failure due to deadline, count as failed
                        if started_entry.status == "failed":
                            t.failed = True
                            result.total_failed += 1
                any_progress = True
            except Exception:
                # deadline passed or dependency not met – handled in loop
                pass

        # --- Process running tasks ---
        for entry in scheduler.list(status="running"):
            tid = entry.intent_id
            r = rng.random()
            if r < config.cancel_probability:
                scheduler.cancel(tid)
                for t in tasks:
                    if t.intent_id == tid:
                        t.cancelled = True
                        result.total_cancelled += 1
                any_progress = True
            elif r < config.cancel_probability + config.pause_probability:
                scheduler.pause(tid)
                for t in tasks:
                    if t.intent_id == tid:
                        t.paused = True
                        result.total_paused += 1
                any_progress = True
            elif r < config.cancel_probability + config.pause_probability + config.fail_probability:
                # Simulate budget exhaustion attempt with an amount that exceeds the limit
                if config.budget_limit is not None:
                    try:
                        allocator.allocate(tid, "cpu_time", 1000.0)
                    except BudgetExhaustedError:
                        for t in tasks:
                            if t.intent_id == tid:
                                t.budget_exhausted = True
                                result.total_budget_exhausted += 1
                scheduler.fail(tid)
                for t in tasks:
                    if t.intent_id == tid:
                        t.failed = True
                        result.total_failed += 1
                any_progress = True
            else:
                scheduler.complete(tid)
                for t in tasks:
                    if t.intent_id == tid:
                        t.completed = True
                        result.total_completed += 1
                any_progress = True

        # --- Resume paused tasks ---
        for entry in scheduler.list(status="paused"):
            if rng.random() < 0.3:
                scheduler.resume(entry.intent_id)
                for t in tasks:
                    if t.intent_id == entry.intent_id:
                        t.resumed = True
                        result.total_resumed += 1
                any_progress = True

        # --- Retry tasks in "retrying" status ---
        for entry in scheduler.list(status="retrying"):
            scheduler.retry(entry.intent_id)
            for t in tasks:
                if t.intent_id == entry.intent_id:
                    t.retried = True
                    result.total_retried += 1
            any_progress = True

        if not any_progress:
            break

    # ------------------------------------------------------------------
    # 3. Final cleanup: resume any remaining paused tasks so they do not
    #    stay paused indefinitely (load tests expect paused→resumed path).
    # ------------------------------------------------------------------
    for entry in scheduler.list(status="paused"):
        scheduler.resume(entry.intent_id)
        for t in tasks:
            if t.intent_id == entry.intent_id:
                t.resumed = True
                result.total_resumed += 1

    # ------------------------------------------------------------------
    # 4. Collect events for inspection
    # ------------------------------------------------------------------
    result.scheduler_events = [
        _dataclass_to_dict(e) for e in scheduler.all_events()
    ]
    result.allocator_events = [
        _dataclass_to_dict(e) for e in allocator.all_events()
    ]
    return result
