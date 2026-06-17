"""
AI-native eval harness for lightweight task evaluation.

Provides dataclasses for EvalTask, EvalRun, EvalScore, and a runner
that executes callable task functions and verifier functions, persists
runs to JSONL, and computes aggregate metrics.
"""

import json
import time
import os
import uuid
from dataclasses import dataclass, field, asdict
from typing import Callable, Any, Optional, Dict, List


@dataclass
class EvalTask:
    """An AI-native evaluation task."""
    task_id: str
    name: str
    setup: str
    goal: str
    expected: Any
    verifier: Callable[[Any, Any], bool]  # (result, expected) -> bool

    def __post_init__(self):
        if not self.task_id:
            self.task_id = str(uuid.uuid4())


@dataclass
class EvalRun:
    """A single run of an evaluation task."""
    run_id: str
    task_id: str
    task_name: str
    success: bool
    latency: float  # seconds
    cost: float  # arbitrary cost units
    unsafe_denials: int
    verified_commits: int
    reusable_capabilities_created: int
    error: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EvalRun":
        return cls(**d)


@dataclass
class EvalScore:
    """Aggregate evaluation scores across multiple runs."""
    total_tasks: int
    passed: int
    failed: int
    avg_latency: float
    total_cost: float
    total_unsafe_denials: int
    total_verified_commits: int
    total_reusable_capabilities_created: int
    pass_rate: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "EvalScore":
        return cls(**d)


class EvalHarness:
    """Lightweight eval harness for AI-native tasks.

    Runs tasks with callable functions and verifiers, persists runs
    to a JSONL file, and computes aggregate metrics.
    """

    def __init__(self, persist_path: str = "eval_runs.jsonl"):
        self.persist_path = persist_path
        self._runs: List[EvalRun] = []

    def run_task(self, task: EvalTask, task_fn: Callable[[], Any],
                 cost: float = 0.0, unsafe_denials: int = 0,
                 verified_commits: int = 0,
                 reusable_capabilities_created: int = 0) -> EvalRun:
        """Execute a single task and return the EvalRun."""
        start = time.time()
        error = None
        success = False
        try:
            result = task_fn()
            success = task.verifier(result, task.expected)
        except Exception as e:
            error = str(e)
            success = False
        latency = time.time() - start
        run = EvalRun(
            run_id=str(uuid.uuid4()),
            task_id=task.task_id,
            task_name=task.name,
            success=success,
            latency=latency,
            cost=cost,
            unsafe_denials=unsafe_denials,
            verified_commits=verified_commits,
            reusable_capabilities_created=reusable_capabilities_created,
            error=error,
        )
        self._runs.append(run)
        self._persist_run(run)
        return run

    def _persist_run(self, run: EvalRun) -> None:
        """Append a run to the JSONL file."""
        with open(self.persist_path, "a") as f:
            f.write(json.dumps(run.to_dict()) + "\n")

    def load_runs(self) -> List[EvalRun]:
        """Load all runs from the JSONL file."""
        runs = []
        if os.path.exists(self.persist_path):
            with open(self.persist_path, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        runs.append(EvalRun.from_dict(json.loads(line)))
        return runs

    def aggregate(self, runs: Optional[List[EvalRun]] = None) -> EvalScore:
        """Compute aggregate scores from runs."""
        if runs is None:
            runs = self._runs
        total = len(runs)
        passed = sum(1 for r in runs if r.success)
        failed = total - passed
        avg_latency = sum(r.latency for r in runs) / total if total > 0 else 0.0
        total_cost = sum(r.cost for r in runs)
        total_unsafe_denials = sum(r.unsafe_denials for r in runs)
        total_verified_commits = sum(r.verified_commits for r in runs)
        total_reusable_capabilities_created = sum(r.reusable_capabilities_created for r in runs)
        pass_rate = passed / total if total > 0 else 0.0
        return EvalScore(
            total_tasks=total,
            passed=passed,
            failed=failed,
            avg_latency=avg_latency,
            total_cost=total_cost,
            total_unsafe_denials=total_unsafe_denials,
            total_verified_commits=total_verified_commits,
            total_reusable_capabilities_created=total_reusable_capabilities_created,
            pass_rate=pass_rate,
        )

    def clear_runs(self) -> None:
        """Clear in-memory runs and the persistence file."""
        self._runs.clear()
        if os.path.exists(self.persist_path):
            os.remove(self.persist_path)
