"""
Supervisor: actor-style supervisor for local AI-native workers.

Provides:
- WorkerSpec: dataclass describing a worker (callable, name, metadata).
- WorkerRun: dataclass recording a single run (status, output, error, timestamp).
- RestartPolicy: dataclass with strategy, max_restarts, backoff_seconds.
- Supervisor: register workers, run_once, run_with_restart, query history.
"""

import dataclasses
import datetime
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple


@dataclasses.dataclass
class WorkerSpec:
    """Specification for a worker that can be run by the supervisor."""
    name: str
    fn: Callable[..., Any]
    metadata: Dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class WorkerRun:
    """Record of a single worker execution."""
    worker_name: str
    status: str  # "success", "failure", "restarting", "max_restarts_exceeded"
    output: Optional[Any] = None
    error: Optional[str] = None
    timestamp: float = dataclasses.field(default_factory=time.time)
    attempt: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "worker_name": self.worker_name,
            "status": self.status,
            "output": self.output,
            "error": self.error,
            "timestamp": self.timestamp,
            "attempt": self.attempt,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "WorkerRun":
        return cls(
            worker_name=d["worker_name"],
            status=d["status"],
            output=d.get("output"),
            error=d.get("error"),
            timestamp=d.get("timestamp", time.time()),
            attempt=d.get("attempt", 1),
        )


@dataclasses.dataclass
class RestartPolicy:
    """Policy for restarting workers on failure."""
    strategy: str = "one_for_one"  # "one_for_one" or "fail_fast"
    max_restarts: int = 3
    backoff_seconds: float = 1.0


class Supervisor:
    """Actor-style supervisor for local AI-native workers.

    Thread-safe. Supports in-memory run history and optional SQLite persistence.
    """

    def __init__(self, db_path: Optional[str] = None):
        self._lock = threading.Lock()
        self._workers: Dict[str, WorkerSpec] = {}
        self._history: List[WorkerRun] = []
        self._db_path = db_path
        if db_path is not None:
            self._init_db()

    def _init_db(self) -> None:
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS worker_runs ("
                "  id INTEGER PRIMARY KEY AUTOINCREMENT,"
                "  worker_name TEXT NOT NULL,"
                "  status TEXT NOT NULL,"
                "  output TEXT,"
                "  error TEXT,"
                "  timestamp REAL NOT NULL,"
                "  attempt INTEGER NOT NULL DEFAULT 1"
                ")"
            )
            conn.commit()
        finally:
            conn.close()

    def _persist_run(self, run: WorkerRun) -> None:
        if self._db_path is None:
            return
        conn = sqlite3.connect(self._db_path)
        try:
            conn.execute(
                "INSERT INTO worker_runs (worker_name, status, output, error, timestamp, attempt) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (run.worker_name, run.status, str(run.output) if run.output is not None else None,
                 run.error, run.timestamp, run.attempt),
            )
            conn.commit()
        finally:
            conn.close()

    def register_worker(self, spec: WorkerSpec) -> None:
        """Register a worker by its spec."""
        with self._lock:
            self._workers[spec.name] = spec

    def unregister_worker(self, name: str) -> None:
        """Remove a registered worker."""
        with self._lock:
            self._workers.pop(name, None)

    def get_worker(self, name: str) -> Optional[WorkerSpec]:
        """Retrieve a registered worker spec."""
        with self._lock:
            return self._workers.get(name)

    def list_workers(self) -> List[str]:
        """Return names of all registered workers."""
        with self._lock:
            return list(self._workers.keys())

    def run_once(self, worker_name: str, *args: Any, **kwargs: Any) -> WorkerRun:
        """Run a worker exactly once and record the result."""
        with self._lock:
            spec = self._workers.get(worker_name)
            if spec is None:
                run = WorkerRun(
                    worker_name=worker_name,
                    status="failure",
                    error=f"Worker '{worker_name}' not registered",
                )
                self._history.append(run)
                self._persist_run(run)
                return run
        try:
            output = spec.fn(*args, **kwargs)
            run = WorkerRun(
                worker_name=worker_name,
                status="success",
                output=output,
            )
        except Exception as e:
            run = WorkerRun(
                worker_name=worker_name,
                status="failure",
                error=str(e),
            )
        with self._lock:
            self._history.append(run)
            self._persist_run(run)
        return run

    def run_with_restart(
        self,
        worker_name: str,
        policy: Optional[RestartPolicy] = None,
        *args: Any,
        **kwargs: Any,
    ) -> WorkerRun:
        """Run a worker with restart policy. Returns the final run record."""
        if policy is None:
            policy = RestartPolicy()
        attempt = 0
        last_run: Optional[WorkerRun] = None
        while attempt < policy.max_restarts + 1:
            attempt += 1
            run = self.run_once(worker_name, *args, **kwargs)
            run.attempt = attempt
            # Update the run in history to reflect attempt number
            with self._lock:
                if self._history and self._history[-1] is run:
                    self._history[-1].attempt = attempt
                    self._persist_run(run)
            if run.status == "success":
                return run
            if policy.strategy == "fail_fast":
                # fail_fast: do not retry after first failure
                run.status = "failure"
                return run
            # one_for_one: retry with backoff
            if attempt <= policy.max_restarts:
                run.status = "restarting"
                with self._lock:
                    self._history.append(run)
                    self._persist_run(run)
                time.sleep(policy.backoff_seconds)
            last_run = run
        # Max restarts exceeded
        if last_run is not None:
            last_run.status = "max_restarts_exceeded"
            with self._lock:
                self._persist_run(last_run)
        return last_run if last_run else WorkerRun(
            worker_name=worker_name,
            status="max_restarts_exceeded",
            error="No run attempted",
        )

    def get_history(self, worker_name: Optional[str] = None) -> List[WorkerRun]:
        """Return run history, optionally filtered by worker name."""
        with self._lock:
            if worker_name is None:
                return list(self._history)
            return [r for r in self._history if r.worker_name == worker_name]

    def clear_history(self) -> None:
        """Clear in-memory history (does not clear persisted DB)."""
        with self._lock:
            self._history.clear()

    def get_persisted_runs(self, worker_name: Optional[str] = None) -> List[WorkerRun]:
        """Retrieve runs from SQLite database if configured."""
        if self._db_path is None:
            return []
        conn = sqlite3.connect(self._db_path)
        try:
            if worker_name is None:
                rows = conn.execute(
                    "SELECT worker_name, status, output, error, timestamp, attempt FROM worker_runs ORDER BY id"
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT worker_name, status, output, error, timestamp, attempt FROM worker_runs WHERE worker_name=? ORDER BY id",
                    (worker_name,),
                ).fetchall()
            return [
                WorkerRun(
                    worker_name=row[0],
                    status=row[1],
                    output=row[2],
                    error=row[3],
                    timestamp=row[4],
                    attempt=row[5],
                )
                for row in rows
            ]
        finally:
            conn.close()
