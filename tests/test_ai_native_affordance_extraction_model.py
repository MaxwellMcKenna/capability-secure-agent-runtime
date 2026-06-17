"""
Tests for affordance extraction model (DS-351).
"""

from __future__ import annotations

import json
import tempfile
import os
import unittest.mock as mock
from pathlib import Path

from agent_environment_lab.ai_native.affordance_extraction_model import (
    AffordanceExtractionError,
    InvalidAffordanceSpecError,
    AffordanceRunError,
    InvalidStateTransitionError,
    AffordanceRunNotFoundError,
    AffordanceRunState,
    AffordanceInput,
    AffordanceOutput,
    AffordanceAuthority,
    AffordanceSideEffect,
    AffordanceProof,
    AffordanceRollback,
    AffordanceSpec,
    AffordanceRun,
    AffordanceExtractionModel,
)


# ---------------------------------------------------------------------------
# Tests for AffordanceSpec
# ---------------------------------------------------------------------------

def test_affordance_spec_creation_and_serialization():
    """AffordanceSpec can be created and serialized/deserialized."""
    spec = AffordanceSpec(
        spec_id="test-1",
        name="Test Spec",
        kind="test_kind",
        input_spec=AffordanceInput(schema={"x": "int"}),
        output_spec=AffordanceOutput(schema={"y": "str"}),
        authority=AffordanceAuthority(required_capabilities=[{"kind": "test", "action": "read"}]),
        side_effects=[AffordanceSideEffect(kind="test_effect", classification="read")],
        proofs=[AffordanceProof(verifier_id="v1", confidence_threshold=0.9)],
        rollback=AffordanceRollback(action_kind="reverse", idempotent=False),
    )
    spec.validate()

    # to_dict roundtrip
    d = spec.to_dict()
    assert d["spec_id"] == "test-1"
    spec2 = AffordanceSpec.from_dict(d)
    assert spec2.name == spec.name
    assert spec2.input_spec.schema == {"x": "int"}
    assert spec2.side_effects[0].kind == "test_effect"
    assert spec2.proofs[0].confidence_threshold == 0.9

    # JSON roundtrip
    json_str = spec.to_json()
    spec3 = AffordanceSpec.from_json(json_str)
    assert spec3.spec_id == spec.spec_id
    assert spec3.rollback.idempotent is False


def test_affordance_spec_validate_missing_name():
    """Validation fails if name is empty."""
    spec = AffordanceSpec(spec_id="t", name="", kind="k")
    with pytest.raises(InvalidAffordanceSpecError, match="name"):
        spec.validate()


def test_affordance_spec_validate_missing_kind():
    """Validation fails if kind is empty."""
    spec = AffordanceSpec(spec_id="t", name="n", kind="")
    with pytest.raises(InvalidAffordanceSpecError, match="kind"):
        spec.validate()


def test_affordance_spec_from_dict_partial():
    """from_dict fills missing fields with defaults."""
    data = {"spec_id": "partial", "name": "p", "kind": "pk"}
    spec = AffordanceSpec.from_dict(data)
    assert spec.spec_id == "partial"
    assert spec.input_spec.schema == {}
    assert spec.authority.required_capabilities == []
    assert spec.side_effects == []
    assert spec.proofs == []
    assert spec.rollback.idempotent is True
    assert spec.schema_version == "1.0.0"


# ---------------------------------------------------------------------------
# Tests for AffordanceRun
# ---------------------------------------------------------------------------

def test_affordance_run_state_transitions_success():
    """A run can go through PENDING -> EXECUTING -> COMPLETED."""
    run = AffordanceRun(spec_id="s1")
    assert run.state == AffordanceRunState.PENDING.value

    run.start()
    assert run.state == AffordanceRunState.EXECUTING.value
    assert run.started_at

    run.complete({"result": "ok"})
    assert run.state == AffordanceRunState.COMPLETED.value
    assert run.outputs == {"result": "ok"}
    assert run.finished_at


def test_affordance_run_failure():
    """A run can go through PENDING -> EXECUTING -> FAILED."""
    run = AffordanceRun(spec_id="s2")
    run.start()
    run.fail("something went wrong")
    assert run.state == AffordanceRunState.FAILED.value
    assert run.error == "something went wrong"


def test_affordance_run_rollback():
    """A completed run can be rolled back."""
    run = AffordanceRun(spec_id="s3")
    run.start()
    run.complete({"result": "ok"})
    assert run.state == AffordanceRunState.COMPLETED.value

    run.start_rollback()
    assert run.state == AffordanceRunState.ROLLING_BACK.value

    run.complete_rollback()
    assert run.state == AffordanceRunState.ROLLED_BACK.value


def test_affordance_run_invalid_transition_double_start():
    """Cannot start a run twice."""
    run = AffordanceRun(spec_id="s4")
    run.start()
    with pytest.raises(InvalidStateTransitionError):
        run.start()


def test_affordance_run_invalid_transition_complete_from_pending():
    """Cannot complete without starting."""
    run = AffordanceRun(spec_id="s5")
    with pytest.raises(InvalidStateTransitionError):
        run.complete({"x": 1})


def test_affordance_run_invalid_transition_fail_from_pending():
    run = AffordanceRun(spec_id="s6")
    with pytest.raises(InvalidStateTransitionError):
        run.fail("err")


def test_affordance_run_invalid_transition_rollback_before_complete():
    """Cannot rollback from executing."""
    run = AffordanceRun(spec_id="s7")
    run.start()
    with pytest.raises(InvalidStateTransitionError):
        run.start_rollback()


def test_affordance_run_serialization():
    """AffordanceRun can be serialized and deserialized."""
    run = AffordanceRun(spec_id="s8")
    run.start()
    run.complete({"data": "yes"})
    d = run.to_dict()
    run2 = AffordanceRun.from_dict(d)
    assert run2.run_id == run.run_id
    assert run2.outputs == {"data": "yes"}
    assert run2.state == AffordanceRunState.COMPLETED.value

    json_str = run.to_json()
    run3 = AffordanceRun.from_json(json_str)
    assert run3.started_at == run.started_at


# ---------------------------------------------------------------------------
# Tests for AffordanceExtractionModel
# ---------------------------------------------------------------------------

def test_extract_from_filesystem():
    """Extraction from OldworldFilesystem yields expected affordance specs."""
    from agent_environment_lab.ai_native.oldworld_filesystem import (
        OldworldFilesystem,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        adapter = OldworldFilesystem(tmpdir)
        model = AffordanceExtractionModel()
        specs = model.extract(adapter)
        assert len(specs) == 3
        kinds = {s.kind for s in specs}
        assert "filesystem_read" in kinds
        assert "filesystem_list" in kinds
        assert "filesystem_stat" in kinds

        # Validate each spec
        for s in specs:
            s.validate()


def test_extract_from_filesystem_mock():
    """Extraction from a mock object resembling OldworldFilesystem."""
    mock_adapter = mock.MagicMock()
    from agent_environment_lab.ai_native.oldworld_filesystem import (
        OldworldFilesystem,
    )
    # Make isinstance check pass by patching the class destination
    with mock.patch.object(
        __import__("agent_environment_lab.ai_native.affordance_extraction_model", fromlist=["AffordanceExtractionModel"]),
        "OldworldFilesystem",
        OldworldFilesystem,
    ):
        # Simulate the adapter is an instance of OldworldFilesystem
        mock_adapter.__class__ = OldworldFilesystem
        model = AffordanceExtractionModel()
        specs = model.extract(mock_adapter)
        assert len(specs) == 3


def test_extract_from_git_mock():
    """Extraction from a mock OldworldGit."""
    from agent_environment_lab.ai_native.oldworld_git import OldworldGit
    mock_adapter = mock.MagicMock()
    mock_adapter.__class__ = OldworldGit
    model = AffordanceExtractionModel()
    specs = model.extract(mock_adapter)
    assert len(specs) == 4
    kinds = {s.kind for s in specs}
    assert "git_status" in kinds
    assert "git_log" in kinds
    assert "git_diff" in kinds
    assert "git_run_readonly" in kinds


def test_extract_from_command_sandbox_mock():
    """Extraction from a mock CommandSandbox."""
    from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
    mock_adapter = mock.MagicMock()
    mock_adapter.__class__ = CommandSandbox
    model = AffordanceExtractionModel()
    specs = model.extract(mock_adapter)
    assert len(specs) == 2
    kinds = {s.kind for s in specs}
    assert "command_execute" in kinds
    assert "command_check" in kinds


def test_extract_unsupported_adapter_raises():
    """Extracting from an unknown adapter raises AffordanceExtractionError."""
    model = AffordanceExtractionModel()
    with pytest.raises(AffordanceExtractionError, match="Unsupported adapter"):
        model.extract(object())


def test_extract_command_side_effect_classification():
    """Command execute affordance has correct side effect classification."""
    from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
    from agent_environment_lab.ai_native.affordance_extraction_model import (
        AffordanceExtractionModel,
    )
    mock_adapter = mock.MagicMock()
    mock_adapter.__class__ = CommandSandbox
    model = AffordanceExtractionModel()
    specs = model.extract(mock_adapter)
    exec_spec = next(s for s in specs if s.kind == "command_execute")
    assert exec_spec.side_effects
    assert exec_spec.side_effects[0].classification == "compute"


# ---------------------------------------------------------------------------
# Edge cases: authority and proof
# ---------------------------------------------------------------------------

def test_affordance_spec_authority_default():
    """Default authority has empty capabilities and grant_ref_required."""
    spec = AffordanceSpec(spec_id="a", name="a", kind="a")
    assert spec.authority.required_capabilities == []
    assert spec.authority.grant_ref_required is True


def test_affordance_run_with_proofs():
    """Proofs_results can be recorded on a run."""
    run = AffordanceRun(spec_id="s9")
    run.proofs_results.append({"verifier_id": "v1", "passed": True, "confidence": 0.95})
    d = run.to_dict()
    assert d["proofs_results"][0]["passed"] is True
    run2 = AffordanceRun.from_dict(d)
    assert run2.proofs_results[0]["verifier_id"] == "v1"


# ---------------------------------------------------------------------------
# pytest fixture missing import workaround
# ---------------------------------------------------------------------------

import pytest
_pytest = pytest
