"""
Tests for VerifierMesh: registry, runner, persistence, and run history.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.verifier_mesh import (
    VerifierSpec,
    VerifierRun,
    VerifierMesh,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mesh() -> VerifierMesh:
    """Return an in-memory VerifierMesh with a simple callable registry."""
    def always_pass(input_data: str | None = None) -> str:
        return "ok"

    def always_fail(input_data: str | None = None) -> str:
        raise RuntimeError("intentional failure")

    registry = {
        "always_pass": always_pass,
        "always_fail": always_fail,
    }
    return VerifierMesh(db_path=":memory:", callable_registry=registry)


@pytest.fixture
def persistent_mesh() -> VerifierMesh:
    """Return a file-backed VerifierMesh for persistence tests."""
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()
    mesh = VerifierMesh(db_path=tmp.name)
    yield mesh
    os.unlink(tmp.name)


# ---------------------------------------------------------------------------
# Registration and listing
# ---------------------------------------------------------------------------

class TestRegistration:
    def test_register_command_verifier(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="echo_test", verifier_type="command", command=["echo", "hello"])
        registered = mesh.register(spec)
        assert registered.verifier_id == spec.verifier_id
        assert mesh.get(spec.verifier_id) is not None

    def test_register_empty_command_raises(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="bad", verifier_type="command", command=[])
        with pytest.raises(ValueError, match="non-empty command"):
            mesh.register(spec)

    def test_register_callable_verifier(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="call_test", verifier_type="python_callable_name", callable_name="always_pass")
        registered = mesh.register(spec)
        assert registered.verifier_id == spec.verifier_id

    def test_register_static_check(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="static_test", verifier_type="static_check", check_data="truthy")
        registered = mesh.register(spec)
        assert registered.verifier_id == spec.verifier_id

    def test_list_verifiers(self, mesh: VerifierMesh) -> None:
        spec1 = VerifierSpec(name="v1", verifier_type="static_check", check_data="a")
        spec2 = VerifierSpec(name="v2", verifier_type="static_check", check_data="b")
        mesh.register(spec1)
        mesh.register(spec2)
        all_specs = mesh.list()
        assert len(all_specs) == 2
        ids = [s.verifier_id for s in all_specs]
        assert spec1.verifier_id in ids
        assert spec2.verifier_id in ids

    def test_require_existing(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="req_test", verifier_type="static_check", check_data="x")
        mesh.register(spec)
        found = mesh.require(spec.verifier_id)
        assert found.verifier_id == spec.verifier_id

    def test_require_missing_raises(self, mesh: VerifierMesh) -> None:
        with pytest.raises(KeyError):
            mesh.require("nonexistent")


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

class TestPersistence:
    def test_persistence_across_instances(self, persistent_mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="persist_test", verifier_type="static_check", check_data="keep")
        persistent_mesh.register(spec)
        db_path = persistent_mesh._db_path
        persistent_mesh.close()

        mesh2 = VerifierMesh(db_path=db_path)
        found = mesh2.get(spec.verifier_id)
        assert found is not None
        assert found.name == "persist_test"
        assert found.check_data == "keep"
        mesh2.close()

    def test_list_persisted(self, persistent_mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="list_test", verifier_type="static_check", check_data="x")
        persistent_mesh.register(spec)
        db_path = persistent_mesh._db_path
        persistent_mesh.close()

        mesh2 = VerifierMesh(db_path=db_path)
        all_specs = mesh2.list()
        assert len(all_specs) == 1
        assert all_specs[0].verifier_id == spec.verifier_id
        mesh2.close()


# ---------------------------------------------------------------------------
# Running command verifiers
# ---------------------------------------------------------------------------

class TestCommandRun:
    def test_command_pass(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="true_cmd", verifier_type="command", command=["python3", "-c", "exit(0)"])
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.passed is True
        assert run.returncode == 0

    def test_command_fail(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="false_cmd", verifier_type="command", command=["python3", "-c", "exit(1)"])
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.passed is False
        assert run.returncode == 1

    def test_command_with_cwd(self, mesh: VerifierMesh) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            spec = VerifierSpec(
                name="cwd_test",
                verifier_type="command",
                command=["python3", "-c", "import os; print(os.getcwd())"],
            )
            mesh.register(spec)
            run = mesh.run(spec.verifier_id, cwd=tmpdir)
            assert run.passed is True
            assert os.path.samefile(run.stdout.strip(), tmpdir)

    def test_command_with_input(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(
            name="input_test",
            verifier_type="command",
            command=["python3", "-c", "import sys; print(sys.stdin.read().strip())"],
        )
        mesh.register(spec)
        run = mesh.run(spec.verifier_id, input_data="hello mesh")
        assert run.passed is True
        assert run.stdout.strip() == "hello mesh"

    def test_command_not_found(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(
            name="notfound",
            verifier_type="command",
            command=["/nonexistent/binary"],
        )
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.passed is False
        assert run.returncode == -1

    def test_command_empty_rejected_at_register(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="empty", verifier_type="command", command=[])
        with pytest.raises(ValueError):
            mesh.register(spec)


# ---------------------------------------------------------------------------
# Running callable verifiers
# ---------------------------------------------------------------------------

class TestCallableRun:
    def test_callable_pass(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(
            name="call_pass",
            verifier_type="python_callable_name",
            callable_name="always_pass",
        )
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.passed is True
        assert run.returncode == 0
        assert run.stdout == "ok"

    def test_callable_fail(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(
            name="call_fail",
            verifier_type="python_callable_name",
            callable_name="always_fail",
        )
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.passed is False
        assert run.returncode == -1
        assert "intentional failure" in run.stderr

    def test_callable_not_registered(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(
            name="missing_call",
            verifier_type="python_callable_name",
            callable_name="does_not_exist",
        )
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.passed is False
        assert "not found" in run.stderr

    def test_callable_with_input(self, mesh: VerifierMesh) -> None:
        def echo(input_data: str | None = None) -> str:
            return f"echo:{input_data}"

        registry = {"echo": echo}
        m = VerifierMesh(db_path=":memory:", callable_registry=registry)
        spec = VerifierSpec(name="echo_call", verifier_type="python_callable_name", callable_name="echo")
        m.register(spec)
        run = m.run(spec.verifier_id, input_data="test_input")
        assert run.passed is True
        assert run.stdout == "echo:test_input"


# ---------------------------------------------------------------------------
# Running static check verifiers
# ---------------------------------------------------------------------------

class TestStaticCheckRun:
    def test_static_check_pass(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="static_pass", verifier_type="static_check", check_data="truthy")
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.passed is True
        assert run.returncode == 0

    def test_static_check_fail(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="static_fail", verifier_type="static_check", check_data="")
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.passed is False
        assert run.returncode == 1


# ---------------------------------------------------------------------------
# Run history
# ---------------------------------------------------------------------------

class TestRunHistory:
    def test_run_history_records(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="hist_test", verifier_type="static_check", check_data="x")
        mesh.register(spec)
        run1 = mesh.run(spec.verifier_id)
        run2 = mesh.run(spec.verifier_id)
        history = mesh.get_run_history(spec.verifier_id)
        assert len(history) == 2
        run_ids = [r.run_id for r in history]
        assert run1.run_id in run_ids
        assert run2.run_id in run_ids

    def test_run_history_empty(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="no_runs", verifier_type="static_check", check_data="x")
        mesh.register(spec)
        history = mesh.get_run_history(spec.verifier_id)
        assert history == []

    def test_run_history_ordering(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="order_test", verifier_type="static_check", check_data="x")
        mesh.register(spec)
        run1 = mesh.run(spec.verifier_id)
        time.sleep(0.01)
        run2 = mesh.run(spec.verifier_id)
        history = mesh.get_run_history(spec.verifier_id)
        # Most recent first
        assert history[0].run_id == run2.run_id
        assert history[1].run_id == run1.run_id

    def test_run_history_persistence(self, persistent_mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="persist_hist", verifier_type="static_check", check_data="x")
        persistent_mesh.register(spec)
        run = persistent_mesh.run(spec.verifier_id)
        db_path = persistent_mesh._db_path
        persistent_mesh.close()

        mesh2 = VerifierMesh(db_path=db_path)
        history = mesh2.get_run_history(spec.verifier_id)
        assert len(history) == 1
        assert history[0].run_id == run.run_id
        assert history[0].passed == run.passed
        mesh2.close()


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_unknown_verifier_type(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="unknown", verifier_type="nonexistent")
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.passed is False
        assert "Unknown verifier type" in run.stderr

    def test_duration_positive(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="duration_test", verifier_type="static_check", check_data="x")
        mesh.register(spec)
        run = mesh.run(spec.verifier_id)
        assert run.duration >= 0.0

    def test_run_id_unique(self, mesh: VerifierMesh) -> None:
        spec = VerifierSpec(name="unique_test", verifier_type="static_check", check_data="x")
        mesh.register(spec)
        run1 = mesh.run(spec.verifier_id)
        run2 = mesh.run(spec.verifier_id)
        assert run1.run_id != run2.run_id
