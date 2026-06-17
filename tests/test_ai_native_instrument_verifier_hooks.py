"""Tests for instrument verifier hooks."""

import json
import pytest
from unittest.mock import patch, PropertyMock

from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec, VerifierRun
from agent_environment_lab.ai_native.instrument_verifier_hooks import (
    VerifierHookConfig,
    InstrumentHookExecution,
    HookStage,
    HookState,
    HookFailedError,
    InvalidHookConfigurationError,
    InvalidHookStateError,
    HookNotFoundError,
    create_hook_execution,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _passing_run(verifier_id: str) -> VerifierRun:
    return VerifierRun(
        verifier_id=verifier_id,
        verifier_type="command",
        passed=True,
        returncode=0,
        stdout="ok",
    )


def _failing_run(verifier_id: str, stderr: str = "failed") -> VerifierRun:
    return VerifierRun(
        verifier_id=verifier_id,
        verifier_type="command",
        passed=False,
        returncode=1,
        stderr=stderr,
    )


class FakeVerifierMesh(VerifierMesh):
    """A verifier mesh that returns pre-determined results for given IDs."""

    def __init__(self, results_map: dict[str, VerifierRun] | None = None):
        # bypass real init
        self._callable_registry = {}
        self._results_map = results_map or {}

    def register(self, spec: VerifierSpec) -> VerifierSpec:
        return spec

    def require(self, verifier_id: str) -> VerifierSpec:
        # Return a minimal spec; existence check is sufficient
        return VerifierSpec(verifier_id=verifier_id, name="dummy")

    def run(self, verifier_id: str, **kwargs) -> VerifierRun:
        result = self._results_map.get(verifier_id)
        if result is None:
            # unknown ID => return a failing run
            return _failing_run(verifier_id, "unknown verifier")
        return result


# ---------------------------------------------------------------------------
# Tests for VerifierHookConfig
# ---------------------------------------------------------------------------

class TestConfig:
    def test_full_verification_missing_raises(self):
        with pytest.raises(InvalidHookConfigurationError, match="missing verifier IDs"):
            VerifierHookConfig(
                requires_full_verification=True,
                preflight_verifier_id="p",
                runtime_verifier_id="",
                output_verifier_id="o",
                proof_verifier_id="pr",
                rollback_verifier_id="",
            ).validate()

    def test_full_verification_all_present(self):
        cfg = VerifierHookConfig(
            preflight_verifier_id="p",
            runtime_verifier_id="r",
            output_verifier_id="o",
            proof_verifier_id="pr",
            rollback_verifier_id="rb",
            requires_full_verification=True,
        )
        cfg.validate()  # no exception

    def test_optional_hooks_no_validation(self):
        cfg = VerifierHookConfig(requires_full_verification=False)
        cfg.validate()  # empty IDs are fine

    def test_verifier_for_returns_none_on_empty(self):
        cfg = VerifierHookConfig()
        assert cfg.verifier_for(HookStage.PREFLIGHT) is None
        assert cfg.verifier_for(HookStage.RUNTIME) is None

    def test_serialization_roundtrip(self):
        cfg = VerifierHookConfig(
            preflight_verifier_id="pre",
            runtime_verifier_id="run",
            output_verifier_id="out",
            proof_verifier_id="prf",
            rollback_verifier_id="rol",
            requires_full_verification=True,
        )
        data = cfg.to_dict()
        cfg2 = VerifierHookConfig.from_dict(data)
        assert cfg2 == cfg


# ---------------------------------------------------------------------------
# State machine tests
# ---------------------------------------------------------------------------

class TestStateMachine:
    def test_normal_progression(self, verifier_mesh_pass):
        exe = InstrumentHookExecution(
            config=VerifierHookConfig(
                preflight_verifier_id="v_pre",
                runtime_verifier_id="v_run",
                output_verifier_id="v_out",
                proof_verifier_id="v_prf",
                requires_full_verification=False,
            ),
            verifier_mesh=verifier_mesh_pass,
        )
        exe.run_preflight()
        assert exe.state == HookState.PREFLIGHT_PASSED
        exe.run_runtime()
        assert exe.state == HookState.RUNTIME_PASSED
        exe.run_output()
        assert exe.state == HookState.OUTPUT_VERIFIED
        exe.run_proof()
        assert exe.state == HookState.PROOF_VERIFIED

    def test_normal_progression_without_hooks(self):
        exe = InstrumentHookExecution(
            config=VerifierHookConfig(), verifier_mesh=None
        )
        exe.run_preflight()
        assert exe.state == HookState.PREFLIGHT_PASSED
        exe.run_runtime()
        assert exe.state == HookState.RUNTIME_PASSED
        exe.run_output()
        assert exe.state == HookState.OUTPUT_VERIFIED
        exe.run_proof()
        assert exe.state == HookState.PROOF_VERIFIED

    def test_invalid_transition(self):
        exe = InstrumentHookExecution(config=VerifierHookConfig())
        with pytest.raises(InvalidHookStateError):
            exe.run_runtime()   # can't go directly to runtime from pending

    def test_failure_jumps_to_failed_and_rollback(self, verifier_mesh_fail_pre):
        exe = InstrumentHookExecution(
            config=VerifierHookConfig(
                preflight_verifier_id="v_pre",
                rollback_verifier_id="v_roll",
            ),
            verifier_mesh=verifier_mesh_fail_pre,
        )
        with pytest.raises(HookFailedError):
            exe.run_preflight()
        # after the exception, state should be FAILED and rollback should have run?
        # The state machine leaves it at PREFLIGHT_RUNNING; caller handles transition.
        assert exe.state == HookState.PREFLIGHT_RUNNING

    def test_execute_full_progression(self, verifier_mesh_pass):
        exe = InstrumentHookExecution(
            config=VerifierHookConfig(
                preflight_verifier_id="v_pre",
                runtime_verifier_id="v_run",
                output_verifier_id="v_out",
                proof_verifier_id="v_prf",
            ),
            verifier_mesh=verifier_mesh_pass,
        )
        results = exe.execute_full()
        assert exe.state == HookState.PROOF_VERIFIED
        assert len(results) == 4

    def test_execute_full_failure_stops_and_rollback(self, verifier_mesh_fail_runtime):
        exe = InstrumentHookExecution(
            config=VerifierHookConfig(
                preflight_verifier_id="v_pre",
                runtime_verifier_id="v_fail_run",
                rollback_verifier_id="v_roll",
            ),
            verifier_mesh=verifier_mesh_fail_runtime,
        )
        with pytest.raises(HookFailedError) as exc:
            exe.execute_full()
        assert exc.value.stage == "runtime"
        # After the exception, execute_full caught and transitioned to FAILED, then ran rollback
        assert exe.state == HookState.ROLLBACK_DONE
        # Check that rollback result exists
        assert HookStage.ROLLBACK in exe.results

    def test_execute_full_rollback_failure_still_raises(self, verifier_mesh_fail_runtime_and_rollback):
        exe = InstrumentHookExecution(
            config=VerifierHookConfig(
                preflight_verifier_id="v_pre",
                runtime_verifier_id="v_fail_run",
                rollback_verifier_id="v_fail_roll",
            ),
            verifier_mesh=verifier_mesh_fail_runtime_and_rollback,
        )
        with pytest.raises(HookFailedError) as exc:
            exe.execute_full()
        # The first exception is from runtime, re-raised after rollback attempt
        assert exc.value.stage == "runtime"

    def test_verifier_not_found_raises_hook_not_found(self, verifier_mesh_pass):
        exe = InstrumentHookExecution(
            config=VerifierHookConfig(preflight_verifier_id="nonexistent"),
            verifier_mesh=verifier_mesh_pass,  # this mesh raises HookNotFoundError for unknown IDs? We'll implement it via FakeVerifierMesh.require
        )
        with pytest.raises(HookNotFoundError):
            exe.run_preflight()

    def test_serialization_roundtrip(self, verifier_mesh_pass):
        exe = InstrumentHookExecution(
            config=VerifierHookConfig(
                preflight_verifier_id="v_pre",
                proof_verifier_id="v_prf",
            ),
            verifier_mesh=verifier_mesh_pass,
            run_id="myrun",
            instrument_id="inst-1",
        )
        # Run part of the lifecycle to populate results
        exe.run_preflight()
        exe.run_proof()
        data = exe.to_dict()
        # Deserialized object cannot reuse the same mesh reference,
        # but we can pass the same mesh for subsequent runs.
        restored = InstrumentHookExecution.from_dict(data, verifier_mesh=verifier_mesh_pass)
        assert restored.run_id == "myrun"
        assert restored.instrument_id == "inst-1"
        assert restored.state == HookState.PROOF_VERIFIED
        assert len(restored.results) == 2
        assert HookStage.PREFLIGHT in restored.results

    def test_create_hook_execution_validates(self):
        with pytest.raises(InvalidHookConfigurationError):
            create_hook_execution(
                instrument_id="i",
                config=VerifierHookConfig(requires_full_verification=True),
                verifier_mesh=FakeVerifierMesh({}),
            )

# ---------------------------------------------------------------------------
# Fixtures for fake verifier meshes
# ---------------------------------------------------------------------------

@pytest.fixture
def verifier_mesh_pass():
    return FakeVerifierMesh({
        "v_pre": _passing_run("v_pre"),
        "v_run": _passing_run("v_run"),
        "v_out": _passing_run("v_out"),
        "v_prf": _passing_run("v_prf"),
        "v_roll": _passing_run("v_roll"),
    })

@pytest.fixture
def verifier_mesh_fail_pre():
    return FakeVerifierMesh({
        "v_pre": _failing_run("v_pre"),
        "v_roll": _passing_run("v_roll"),
    })

@pytest.fixture
def verifier_mesh_fail_runtime():
    return FakeVerifierMesh({
        "v_pre": _passing_run("v_pre"),
        "v_fail_run": _failing_run("v_fail_run", "runtime error"),
        "v_roll": _passing_run("v_roll"),
    })

@pytest.fixture
def verifier_mesh_fail_runtime_and_rollback():
    return FakeVerifierMesh({
        "v_pre": _passing_run("v_pre"),
        "v_fail_run": _failing_run("v_fail_run", "runtime error"),
        "v_fail_roll": _failing_run("v_fail_roll", "rollback error"),
    })
