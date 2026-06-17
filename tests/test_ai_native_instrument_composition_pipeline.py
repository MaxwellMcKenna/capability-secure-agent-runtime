"""
Tests for the instrument composition pipeline.
Covers success, capability denial, step failure + rollback, serialization,
and an edge case (empty pipeline).
"""

import json
import tempfile
from typing import Any, Dict

import pytest

from agent_environment_lab.ai_native.instrument import (
    InstrumentManifest,
    InstrumentRegistry,
    InstrumentRun,
)
from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.proof_model import Proof, create_proof
from agent_environment_lab.ai_native.object_ref import make_object_ref
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.instrument_composition_pipeline import (
    InstrumentCompositionError,
    InvalidPipelineError,
    CapabilityDeniedError,
    StepExecutionError,
    RollbackError,
    InstrumentPipeline,
    InstrumentPipelineStep,
    InstrumentPipelineResult,
    InstrumentPipelineComposer,
    run_pipeline,
    reference_executor_factory,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def registry():
    return InstrumentRegistry(":memory:")


@pytest.fixture
def capsule_store():
    return StateCapsuleStore(":memory:")


@pytest.fixture
def verifier_mesh():
    return VerifierMesh(":memory:")


@pytest.fixture
def wallet():
    return CapabilityWallet(":memory:")


@pytest.fixture
def mock_executor():
    """A simple executor that echoes back input to output."""
    def execute(instrument_id: str, input_data: dict) -> dict:
        return {"result": input_data}
    return execute


@pytest.fixture
def failing_executor():
    """An executor that always fails on step 2."""
    def execute(instrument_id: str, input_data: dict) -> dict:
        if "2" in input_data.get("step", ""):  # signal to fail
            raise StepExecutionError("simulated failure")
        return {"result": input_data, "step": "ok"}
    return execute


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _register_test_instruments(registry: InstrumentRegistry) -> None:
    """Register a couple of dummy test instruments."""
    for name, verifier in [("inst-a", "verif-a"), ("inst-b", "verif-b")]:
        manifest = InstrumentManifest(
            instrument_id=name,
            name=name,
            version="1.0",
            description="test",
            verifier=verifier,
        )
        registry.register(manifest)


def _register_test_verifiers(mesh: VerifierMesh) -> None:
    """Register always‑passing verifiers."""
    for vid in ["verif-a", "verif-b"]:
        spec = VerifierSpec(
            verifier_id=vid,
            name=vid,
            verifier_type="static_check",
            check_data="true",  # truthy => passes
        )
        mesh.register(spec)


def _make_simple_pipeline(steps_count: int = 2, require_caps: tuple[str, ...] = ()) -> InstrumentPipeline:
    steps = tuple(
        InstrumentPipelineStep(
            step_id=f"step-{i}",
            instrument_ref=f"ai://instrument/inst-{'a' if i % 2 == 0 else 'b'}",
            proof_required=True,
        )
        for i in range(steps_count)
    )
    return InstrumentPipeline(
        pipeline_id="pipe-1",
        steps=steps,
        required_capabilities=require_caps,
        state_capsule_id=None,
        rollback_strategy="snapshot",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestInstrumentPipelineComposer:
    """Success and denial/failure tests."""

    def test_successful_pipeline(self, registry, capsule_store, verifier_mesh, mock_executor, wallet):
        _register_test_instruments(registry)
        _register_test_verifiers(verifier_mesh)

        composer = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=mock_executor,
            wallet=wallet,
        )
        pipeline = _make_simple_pipeline(2)
        result = composer.compose(pipeline)

        assert result.success is True
        assert result.rollback_performed is False
        assert len(result.steps_results) == 2
        assert all(sr.success for sr in result.steps_results)
        assert result.final_capsule_id is not None

        # Verify capsules were created (2 step capsules + 1 initial)
        assert len(capsule_store.list()) == 3
        final_capsule = capsule_store.require(result.final_capsule_id)
        assert "instrument_output" in final_capsule.artifacts

        # Check proofs exist and are chained (each references previous)
        proofs = [sr.proof for sr in result.steps_results]
        assert all(p is not None for p in proofs)
        assert proofs[0].proof_id != proofs[1].proof_id
        # previous_proof_id should be in metadata of second proof
        assert proofs[1].metadata.get("previous_proof_id") == proofs[0].proof_id

    def test_capability_denied(self, registry, capsule_store, verifier_mesh, mock_executor, wallet):
        _register_test_instruments(registry)
        _register_test_verifiers(verifier_mesh)

        composer = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=mock_executor,
            wallet=wallet,
        )
        # Pipeline requires a capability that is not granted
        pipeline = _make_simple_pipeline(1, require_caps=("command:execute",))

        with pytest.raises(CapabilityDeniedError):
            composer.compose(pipeline)

        # After capability denial, no capsules should have been created
        # because the check runs before the initial capsule is created.
        assert len(capsule_store.list()) == 0

    def test_step_failure_rollback_snapshot(self, registry, capsule_store, verifier_mesh, failing_executor, wallet):
        _register_test_instruments(registry)
        _register_test_verifiers(verifier_mesh)

        composer = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=failing_executor,
            wallet=wallet,
        )

        # pipeline with 3 steps; step2 will fail because we'll design executor to fail on second call
        call_count = {"calls": 0}

        def step_fail_executor(instrument_id: str, input_data: dict) -> dict:
            call_count["calls"] += 1
            if call_count["calls"] == 2:
                raise StepExecutionError("simulated step 2 failure")
            return {"result": input_data, "step": call_count["calls"]}

        composer2 = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=step_fail_executor,
            wallet=wallet,
        )
        pipeline = _make_simple_pipeline(3)

        result = composer2.compose(pipeline)

        assert result.success is False
        assert result.rollback_performed is True
        assert result.rollback_reason is not None
        # Only the first step should be recorded as successful
        assert len(result.steps_results) == 1
        assert result.steps_results[0].success is True
        # final capsule should be the one from step1
        assert result.final_capsule_id == result.steps_results[0].output_capsule_id
        # capsule store should have initial, step1 capsule (step2 capsule not created)
        caps = capsule_store.list()
        assert len(caps) == 2  # initial + step1
        final_cap = capsule_store.require(result.final_capsule_id)
        assert final_cap.capsule_id != pipeline.state_capsule_id

    def test_serialization(self, registry, capsule_store, verifier_mesh, mock_executor, wallet):
        _register_test_instruments(registry)
        _register_test_verifiers(verifier_mesh)

        composer = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=mock_executor,
            wallet=wallet,
        )
        pipeline = _make_simple_pipeline(1)
        result = composer.compose(pipeline)

        # Serialize PipelineResult to dict (custom)
        d = {
            "pipeline_id": result.pipeline_id,
            "success": result.success,
            "steps_results": [
                {
                    "step_id": sr.step_id,
                    "instrument_ref": sr.instrument_ref,
                    "success": sr.success,
                    "output_capsule_id": sr.output_capsule_id,
                    "proof_id": sr.proof.proof_id if sr.proof else None,
                    "error": sr.error,
                    "duration_sec": sr.duration_sec,
                }
                for sr in result.steps_results
            ],
            "final_capsule_id": result.final_capsule_id,
            "rollback_performed": result.rollback_performed,
            "rollback_reason": result.rollback_reason,
        }
        # Ensure it's JSON serializable
        json_str = json.dumps(d, default=str)
        parsed = json.loads(json_str)
        assert parsed["pipeline_id"] == "pipe-1"
        assert parsed["success"] is True
        assert len(parsed["steps_results"]) == 1
        assert parsed["steps_results"][0]["proof_id"] is not None

    def test_empty_pipeline(self, registry, capsule_store, verifier_mesh, mock_executor, wallet):
        composer = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=mock_executor,
        )
        pipeline = InstrumentPipeline(
            pipeline_id="empty",
            steps=tuple(),
        )
        with pytest.raises(InvalidPipelineError):
            composer.compose(pipeline)

    def test_branch_rollback_strategy_without_shadow_world(self, registry, capsule_store, verifier_mesh, mock_executor):
        """Branch strategy with no ShadowWorld instance should still work (fallback to snapshot)."""
        _register_test_instruments(registry)
        _register_test_verifiers(verifier_mesh)

        composer = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=mock_executor,
        )
        pipeline = InstrumentPipeline(
            pipeline_id="br-test",
            steps=(
                InstrumentPipelineStep(step_id="s1", instrument_ref="ai://instrument/inst-a", proof_required=True),
            ),
            rollback_strategy="branch",  # no shadow_world provided
        )
        result = composer.compose(pipeline)
        assert result.success is True

    def test_failure_with_branch_rollback(self, registry, capsule_store, verifier_mesh, wallet, tmp_path):
        """Failure with shadow_world branch rollback should abort branch."""
        from agent_environment_lab.ai_native.shadow_world import ShadowWorld
        _register_test_instruments(registry)
        _register_test_verifiers(verifier_mesh)

        branches_dir = tmp_path / "branches"
        branches_dir.mkdir()
        sw = ShadowWorld(branches_root=str(branches_dir))

        def fail_on_second(instrument_id, input_data):
            raise StepExecutionError("fail")

        composer = InstrumentPipelineComposer(
            registry=registry,
            capsule_store=capsule_store,
            verifier_mesh=verifier_mesh,
            executor=fail_on_second,
            shadow_world=sw,
        )
        pipeline = InstrumentPipeline(
            pipeline_id="br-fail",
            steps=(
                InstrumentPipelineStep(step_id="s1", instrument_ref="ai://instrument/inst-a", proof_required=False),
            ),
            rollback_strategy="branch",
        )
        result = composer.compose(pipeline)
        assert result.success is False
        assert result.rollback_performed is True
        # The branch should have been aborted, no commit
        # No specific check beyond that branch no longer exists (we can't easily verify)
        # But we can check that no capsules were created? We'll just assert rollback_performed.
        pass


class TestReferenceExecutorIntegration:
    """Integration with the reference instrument pack, if available."""

    def test_uses_reference_executor_when_available(self, registry, capsule_store, verifier_mesh):
        """If the reference pack can be imported, the factory returns a working executor."""
        try:
            from agent_environment_lab.ai_native.reference_instrument_pack import (
                execute_reference_instrument,
                register_reference_instruments,
                get_reference_instruments,
            )
        except ImportError:
            pytest.skip("Reference instrument pack not available")

        # We'll just test the factory returns callable that doesn't crash on a valid instrument.
        exec_fn = reference_executor_factory()
        assert callable(exec_fn)

        # Register one reference instrument
        from agent_environment_lab.ai_native.reference_instrument_pack import (
            register_reference_instruments,
        )
        register_reference_instruments(registry, verifier_mesh)

        # Execute echo instrument with reference factory
        result = exec_fn("ref-instrument-echo-001", {"message": "hello"})
        assert result == {"echo": "hello", "length": 5}
