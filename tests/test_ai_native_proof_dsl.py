"""Tests for the proof_dsl module."""

import json
import os
import tempfile
import uuid

import pytest

from agent_environment_lab.ai_native.proof_dsl import (
    ProofDSLError,
    InvalidSpecError,
    PolicyRequiredError,
    EvidenceError,
    VerifierExecutionError,
    ProofExecutionState,
    ClaimSpec,
    VerifierRef,
    EvidenceSpec,
    HashSpec,
    AcceptanceRule,
    ProofSpec,
    ProofSpecResult,
    ProofSpecRunner,
    spec_to_dict,
    spec_from_dict,
    spec_to_json,
    spec_from_json,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.proof_model import Proof, ProofState


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def verifier_mesh():
    """Creates an in-memory VerifierMesh with a simple pass and fail verifier."""
    mesh = VerifierMesh()
    # Pass verifier: simple command that exits 0
    mesh.register(VerifierSpec(
        name="always_pass",
        verifier_type="command",
        command=["true"],
    ))
    # Fail verifier: command that exits 1
    mesh.register(VerifierSpec(
        name="always_fail",
        verifier_type="command",
        command=["false"],
    ))
    # A python callable verifier: not registered by default, we can add later
    return mesh


def mock_evidence_provider(ev_spec: EvidenceSpec, proof_inputs):
    """Mock evidence provider that returns fake data."""
    return {
        "type": ev_spec.type,
        "source": ev_spec.source,
        "content": "mock content",
        "hash": "mock_hash",
        "description": "Mock evidence",
    }


# ---------------------------------------------------------------------------
# Tests: ProofSpec creation and serialization
# ---------------------------------------------------------------------------

def test_spec_creation_defaults():
    spec = ProofSpec()
    assert spec.spec_id
    assert spec.name == ""
    assert spec.claims == []
    assert spec.evidence_specs == []
    assert spec.verifier_refs == []
    assert spec.acceptance_rules == []
    assert spec.hash_specs == []
    assert spec.required_policies == []
    assert spec.schema_version == "1.0.0"


def test_spec_dict_roundtrip():
    spec = ProofSpec(
        name="TestProof",
        claims=[ClaimSpec(claim="Work completed", confidence=0.9)],
        verifier_refs=[VerifierRef(verifier_id="v1")],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
        required_policies=["capability:read_file"],
    )
    data = spec_to_dict(spec)
    spec2 = spec_from_dict(data)
    assert spec2.name == spec.name
    assert len(spec2.claims) == 1
    assert spec2.claims[0].claim == "Work completed"
    assert spec2.required_policies == ["capability:read_file"]


def test_spec_json_roundtrip():
    spec = ProofSpec(
        name="JsonProof",
        claims=[ClaimSpec(claim="Basic")],
        verifier_refs=[VerifierRef(inline_spec={"type": "command", "command": ["true"]})],
    )
    json_str = spec_to_json(spec)
    spec2 = spec_from_json(json_str)
    assert spec2.name == "JsonProof"
    assert len(spec2.verifier_refs) == 1
    assert spec2.verifier_refs[0].inline_spec == {"type": "command", "command": ["true"]}
    assert spec2.verifier_refs[0].verifier_id is None


# ---------------------------------------------------------------------------
# Tests: VerifierRef resolve
# ---------------------------------------------------------------------------

def test_verifier_ref_resolve_id():
    ref = VerifierRef(verifier_id="abc123")
    assert ref.resolve_verifier_id() == "abc123"


def test_verifier_ref_resolve_inline():
    ref = VerifierRef(inline_spec={"type": "command", "command": ["true"]})
    resolved = ref.resolve_verifier_id()
    assert resolved.startswith("inline_")


def test_verifier_ref_no_ref_raises():
    ref = VerifierRef()
    with pytest.raises(ProofDSLError):
        ref.resolve_verifier_id()


# ---------------------------------------------------------------------------
# Tests: AcceptanceRule evaluation
# ---------------------------------------------------------------------------

def make_verifier_result(verifier_id, passed, confidence=1.0):
    from agent_environment_lab.ai_native.proof_model import VerifierResult as VR
    return VR(verifier_id=verifier_id, passed=passed, confidence=confidence)

def test_rule_all_pass():
    rule = AcceptanceRule(type="all_verifiers_pass")
    results = [make_verifier_result("v1", True), make_verifier_result("v2", True)]
    assert rule.evaluate(results, [], {}) is True
    results.append(make_verifier_result("v3", False))
    assert rule.evaluate(results, [], {}) is False

def test_rule_any_pass():
    rule = AcceptanceRule(type="any_verifier_pass")
    results = [make_verifier_result("v1", False), make_verifier_result("v2", True)]
    assert rule.evaluate(results, [], {}) is True
    results = [make_verifier_result("v1", False)]
    assert rule.evaluate(results, [], {}) is False

def test_rule_threshold_confidence():
    rule = AcceptanceRule(type="threshold_confidence", params={"threshold": 0.75})
    results = [
        make_verifier_result("v1", True, 0.9),
        make_verifier_result("v2", True, 0.8),
    ]
    assert rule.evaluate(results, [], {}) is True
    results.append(make_verifier_result("v3", False, 0.0))  # failed but still contributes average?
    # average = (0.9+0.8+0.0)/3 = 0.566... < 0.75 => false
    assert rule.evaluate(results, [], {}) is False

def test_rule_all_evidence_present():
    rule = AcceptanceRule(type="all_evidence_present", params={"count": 2})
    assert rule.evaluate([], [{"a":1}, {"b":2}], {}) is True
    assert rule.evaluate([], [{"a":1}], {}) is False

def test_rule_hash_match(monkeypatch):
    rule = AcceptanceRule(type="hash_match")
    hash_checks = {"ev1": True, "ev2": True}
    assert rule.evaluate([], [], hash_checks) is True
    hash_checks = {"ev1": False}
    assert rule.evaluate([], [], hash_checks) is False

def test_rule_custom():
    def custom_handler(rule, results, evidence, hashes):
        return True
    rule = AcceptanceRule(type="custom")
    assert rule.evaluate([], [], {}, custom_handler=custom_handler) is True


# ---------------------------------------------------------------------------
# Tests: ProofSpecRunner - basic execution
# ---------------------------------------------------------------------------

def test_runner_basic_success(verifier_mesh):
    runner = ProofSpecRunner(verifier_mesh, evidence_provider=mock_evidence_provider)
    spec = ProofSpec(
        name="SuccessProof",
        claims=[ClaimSpec(claim="Test claim")],
        verifier_refs=[VerifierRef(verifier_id=verifier_mesh.list()[0].verifier_id)],  # always_pass
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    result = runner.run(spec)
    assert result.state == ProofExecutionState.ACCEPTED.value
    assert result.proof is not None
    assert result.proof.state == ProofState.PASSED.value
    assert len(result.verifier_runs) == 1
    assert result.verifier_runs[0].passed is True


def test_runner_verifier_fail(verifier_mesh):
    runner = ProofSpecRunner(verifier_mesh, evidence_provider=mock_evidence_provider)
    # Get the fail verifier ID
    fail_spec = verifier_mesh.list()  # both registered; the second is false
    verifier_mesh.register(VerifierSpec(name="fail", verifier_type="command", command=["false"]))
    fail_id = [v for v in verifier_mesh.list() if v.name == "fail"][0].verifier_id
    spec = ProofSpec(
        name="FailProof",
        claims=[ClaimSpec(claim="Fail claim")],
        verifier_refs=[VerifierRef(verifier_id=fail_id)],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    result = runner.run(spec)
    assert result.state == ProofExecutionState.REJECTED.value
    assert result.proof.state == ProofState.FAILED.value


def test_runner_missing_required_policy(verifier_mesh):
    runner = ProofSpecRunner(verifier_mesh, evidence_provider=mock_evidence_provider)
    spec = ProofSpec(
        name="PolicyProof",
        required_policies=["capability_read_file"],
        verifier_refs=[VerifierRef(verifier_id=verifier_mesh.list()[0].verifier_id)],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    result = runner.run(spec, proof_inputs={})  # no policy
    assert result.state == ProofExecutionState.ERROR.value
    assert "Missing required policy" in result.errors[0]


def test_runner_evidence_collection_error(verifier_mesh):
    # Runner with default evidence_provider (None) will try real file access; we'll catch error
    runner = ProofSpecRunner(verifier_mesh)  # no mock provider
    spec = ProofSpec(
        name="EvidenceProof",
        evidence_specs=[EvidenceSpec(type="file", source="/nonexistent_file.txt")],
        required_policies=["capability_read_file"],  # need capability
        verifier_refs=[VerifierRef(verifier_id=verifier_mesh.list()[0].verifier_id)],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    # Without providing capability, it should error
    result = runner.run(spec, proof_inputs={"capability_read_file": "token"})
    assert result.state == ProofExecutionState.ERROR.value
    # The error is about missing file, not capability
    assert any("not found" in e.lower() for e in result.errors) or any("No such file" in e for e in result.errors)


def test_runner_with_file_evidence_and_capability(verifier_mesh, tmp_path):
    # Write a temp file, provide capability
    runner = ProofSpecRunner(verifier_mesh)
    file_path = tmp_path / "evidence.txt"
    file_path.write_text("hello evidence")
    spec = ProofSpec(
        name="FileEvidenceProof",
        evidence_specs=[EvidenceSpec(type="file", source=str(file_path))],
        required_policies=[f"read_file_{file_path}"],
        verifier_refs=[VerifierRef(verifier_id=verifier_mesh.list()[0].verifier_id)],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    result = runner.run(spec, proof_inputs={f"read_file_{file_path}": "token"})
    assert result.state == ProofExecutionState.ACCEPTED.value
    assert len(result.evidence_collected) == 1
    assert result.evidence_collected[0]["hash"] is not None


def test_runner_inline_verifier_success(verifier_mesh):
    runner = ProofSpecRunner(verifier_mesh)
    spec = ProofSpec(
        name="InlineProof",
        claims=[ClaimSpec(claim="Inline")],
        verifier_refs=[VerifierRef(inline_spec={"type": "command", "command": ["true"], "name": "inline_true"})],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    result = runner.run(spec)
    assert result.state == ProofExecutionState.ACCEPTED.value


def test_runner_hash_spec_check(verifier_mesh):
    runner = ProofSpecRunner(verifier_mesh, evidence_provider=mock_evidence_provider)
    # Include an evidence_spec that will be collected first, then check its hash
    spec = ProofSpec(
        name="HashCheck",
        claims=[ClaimSpec(claim="Hash")],
        evidence_specs=[
            EvidenceSpec(type="inline", source="test_data")  # inline evidence will be collected
        ],
        verifier_refs=[VerifierRef(verifier_id=verifier_mesh.list()[0].verifier_id)],
        acceptance_rules=[AcceptanceRule(type="hash_match")],
        hash_specs=[
            HashSpec(source_ref="evidence.0.hash", expected="mock_hash")  # from mock provider
        ],
    )
    result = runner.run(spec)
    # The mock provider returns hash "mock_hash", so hash check should pass
    assert result.state == ProofExecutionState.ACCEPTED.value


def test_runner_state_transitions_recorded(verifier_mesh):
    runner = ProofSpecRunner(verifier_mesh, evidence_provider=mock_evidence_provider)
    spec = ProofSpec(
        name="TransitionProof",
        verifier_refs=[VerifierRef(verifier_id=verifier_mesh.list()[0].verifier_id)],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    result = runner.run(spec)
    assert len(result.transitions) >= 4  # loaded -> validate -> evidence -> verifier -> eval -> accepted
    states = [t["to"] for t in result.transitions]
    assert ProofExecutionState.SPEC_LOADED.value in states
    assert ProofExecutionState.ACCEPTED.value in states


def test_runner_error_if_verifier_mesh_missing():
    # Runner without verifier_mesh should raise soon
    with pytest.raises(TypeError):
        runner = ProofSpecRunner(None)  # verifier_mesh required


def test_proof_from_spec_result(verifier_mesh):
    runner = ProofSpecRunner(verifier_mesh)
    spec = ProofSpec(
        name="FinalProof",
        claims=[
            ClaimSpec(claim="Claim A", confidence=0.9),
            ClaimSpec(claim="Claim B", confidence=0.8),
        ],
        verifier_refs=[VerifierRef(verifier_id=verifier_mesh.list()[0].verifier_id)],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    result = runner.run(spec)
    proof = result.proof
    assert proof is not None
    # Check that evidence and verifier results were added
    assert len(proof.verifier_results) == 1
    assert proof.state == ProofState.PASSED.value
    assert "Claim A" in proof.claim
    assert "Claim B" in proof.claim


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_runner_unknown_verifier_id(verifier_mesh):
    runner = ProofSpecRunner(verifier_mesh)
    spec = ProofSpec(
        name="UnknownVerifier",
        verifier_refs=[VerifierRef(verifier_id="nonexistent")],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    result = runner.run(spec)
    # Should fail because verifier not found; state should be REJECTED (or ERROR)
    # Our runner catches KeyError from verifier_mesh.require and sets result to REJECTED (since verifier run fails)
    assert result.state == ProofExecutionState.REJECTED.value
    assert not result.verifier_runs[0].passed


def test_runner_without_required_capability_for_evidence():
    runner = ProofSpecRunner(verifier_mesh, evidence_provider=mock_evidence_provider)
    spec = ProofSpec(
        name="CapCheck",
        evidence_specs=[EvidenceSpec(type="file", source="secret.txt")],
        required_policies=[],  # doesn't require general policy, but evidence collection requires capability
        verifier_refs=[VerifierRef(verifier_id=verifier_mesh.list()[0].verifier_id)],
        acceptance_rules=[AcceptanceRule(type="all_verifiers_pass")],
    )
    # Without capability, evidence collection will raise EvidenceError
    result = runner.run(spec, proof_inputs={})
    assert result.state == ProofExecutionState.ERROR.value
    assert any("Missing capability" in e for e in result.errors)
