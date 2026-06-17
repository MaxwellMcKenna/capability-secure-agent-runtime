"""Tests for the Supervisor, WorkerSpec, WorkerRun, and RestartPolicy."""

import os
import tempfile
import time
from typing import Any

import pytest

from src.agent_environment_lab.ai_native.supervisor import (
    Supervisor,
    WorkerSpec,
    WorkerRun,
    RestartPolicy,
)


def test_worker_spec_defaults() -> None:
    """WorkerSpec should have default metadata."""
    spec = WorkerSpec(name="test", fn=lambda: 42)
    assert spec.name == "test"
    assert spec.metadata == {}


def test_worker_run_defaults() -> None:
    """WorkerRun should have default timestamp and attempt."""
    run = WorkerRun(worker_name="w", status="success")
    assert run.worker_name == "w"
    assert run.status == "success"
    assert run.output is None
    assert run.error is None
    assert isinstance(run.timestamp, float)
    assert run.attempt == 1


def test_worker_run_to_dict_from_dict() -> None:
    """WorkerRun to_dict and from_dict should be symmetric."""
    run = WorkerRun(
        worker_name="w",
        status="failure",
        output="out",
        error="err",
        timestamp=123.0,
        attempt=2,
    )
    d = run.to_dict()
    restored = WorkerRun.from_dict(d)
    assert restored.worker_name == "w"
    assert restored.status == "failure"
    assert restored.output == "out"
    assert restored.error == "err"
    assert restored.timestamp == 123.0
    assert restored.attempt == 2


def test_restart_policy_defaults() -> None:
    """RestartPolicy should have sensible defaults."""
    policy = RestartPolicy()
    assert policy.strategy == "one_for_one"
    assert policy.max_restarts == 3
    assert policy.backoff_seconds == 1.0


def test_register_and_run_once_success() -> None:
    """run_once should return success for a successful worker."""
    sup = Supervisor()
    sup.register_worker(WorkerSpec(name="ok", fn=lambda: "done"))
    run = sup.run_once("ok")
    assert run.status == "success"
    assert run.output == "done"
    assert run.error is None


def test_run_once_failure() -> None:
    """run_once should capture exceptions."""
    sup = Supervisor()

    def fail() -> None:
        raise ValueError("boom")

    sup.register_worker(WorkerSpec(name="fail", fn=fail))
    run = sup.run_once("fail")
    assert run.status == "failure"
    assert "boom" in run.error


def test_run_once_unregistered() -> None:
    """run_once on unregistered worker should record failure."""
    sup = Supervisor()
    run = sup.run_once("ghost")
    assert run.status == "failure"
    assert "not registered" in run.error


def test_run_with_restart_success_first_try() -> None:
    """run_with_restart should succeed on first try."""
    sup = Supervisor()
    sup.register_worker(WorkerSpec(name="fast", fn=lambda: "ok"))
    run = sup.run_with_restart("fast")
    assert run.status == "success"
    assert run.output == "ok"


def test_run_with_restart_retry_then_success() -> None:
    """run_with_restart should retry and eventually succeed."""
    sup = Supervisor()
    attempt_count: list[int] = [0]

    def flaky() -> str:
        attempt_count[0] += 1
        if attempt_count[0] < 3:
            raise RuntimeError("not yet")
        return "finally"

    sup.register_worker(WorkerSpec(name="flaky", fn=flaky))
    policy = RestartPolicy(max_restarts=5, backoff_seconds=0.01)
    run = sup.run_with_restart("flaky", policy)
    assert run.status == "success"
    assert run.output == "finally"
    assert attempt_count[0] == 3


def test_run_with_restart_max_restarts_exceeded() -> None:
    """run_with_restart should exceed max restarts and report."""
    sup = Supervisor()
    attempt_count: list[int] = [0]

    def always_fail() -> None:
        attempt_count[0] += 1
        raise ValueError("persistent")

    sup.register_worker(WorkerSpec(name="bad", fn=always_fail))
    policy = RestartPolicy(max_restarts=2, backoff_seconds=0.01)
    run = sup.run_with_restart("bad", policy)
    assert run.status == "max_restarts_exceeded"
    # 1 initial + 2 retries = 3 attempts
    assert attempt_count[0] == 3


def test_run_with_restart_fail_fast() -> None:
    """fail_fast strategy should not retry."""
    sup = Supervisor()
    attempt_count: list[int] = [0]

    def fail() -> None:
        attempt_count[0] += 1
        raise ValueError("fail")

    sup.register_worker(WorkerSpec(name="ff", fn=fail))
    policy = RestartPolicy(strategy="fail_fast", max_restarts=5, backoff_seconds=0.01)
    run = sup.run_with_restart("ff", policy)
    assert run.status == "failure"
    assert attempt_count[0] == 1


def test_get_history() -> None:
    """get_history should return recorded runs."""
    sup = Supervisor()
    sup.register_worker(WorkerSpec(name="a", fn=lambda: 1))
    sup.register_worker(WorkerSpec(name="b", fn=lambda: 2))
    sup.run_once("a")
    sup.run_once("b")
    sup.run_once("a")
    hist_all = sup.get_history()
    assert len(hist_all) == 3
    hist_a = sup.get_history("a")
    assert len(hist_a) == 2
    hist_b = sup.get_history("b")
    assert len(hist_b) == 1


def test_clear_history() -> None:
    """clear_history should empty in-memory history."""
    sup = Supervisor()
    sup.register_worker(WorkerSpec(name="x", fn=lambda: 0))
    sup.run_once("x")
    assert len(sup.get_history()) == 1
    sup.clear_history()
    assert len(sup.get_history()) == 0


def test_persisted_run_history() -> None:
    """Runs should be persisted to SQLite when db_path is set."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        sup = Supervisor(db_path=db_path)
        sup.register_worker(WorkerSpec(name="p", fn=lambda: "persist"))
        sup.run_once("p")
        sup.run_once("p")
        persisted = sup.get_persisted_runs()
        assert len(persisted) == 2
        for run in persisted:
            assert run.worker_name == "p"
            assert run.status == "success"
            assert run.output == "persist"
    finally:
        os.unlink(db_path)


def test_persisted_run_history_filtered() -> None:
    """get_persisted_runs should filter by worker name."""
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        db_path = f.name
    try:
        sup = Supervisor(db_path=db_path)
        sup.register_worker(WorkerSpec(name="a", fn=lambda: 1))
        sup.register_worker(WorkerSpec(name="b", fn=lambda: 2))
        sup.run_once("a")
        sup.run_once("b")
        sup.run_once("a")
        persisted_a = sup.get_persisted_runs("a")
        assert len(persisted_a) == 2
        persisted_b = sup.get_persisted_runs("b")
        assert len(persisted_b) == 1
    finally:
        os.unlink(db_path)


def test_list_workers() -> None:
    """list_workers should return registered worker names."""
    sup = Supervisor()
    sup.register_worker(WorkerSpec(name="x", fn=lambda: None))
    sup.register_worker(WorkerSpec(name="y", fn=lambda: None))
    names = sup.list_workers()
    assert "x" in names
    assert "y" in names


def test_unregister_worker() -> None:
    """unregister_worker should remove a worker."""
    sup = Supervisor()
    sup.register_worker(WorkerSpec(name="z", fn=lambda: None))
    assert "z" in sup.list_workers()
    sup.unregister_worker("z")
    assert "z" not in sup.list_workers()


def test_get_worker() -> None:
    """get_worker should return the spec or None."""
    sup = Supervisor()
    spec = WorkerSpec(name="g", fn=lambda: "got")
    sup.register_worker(spec)
    assert sup.get_worker("g") is spec
    assert sup.get_worker("missing") is None
