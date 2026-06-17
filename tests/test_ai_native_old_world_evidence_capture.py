"""
Tests for old_world_evidence_capture module.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    CapabilityDeniedError,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierRun
from agent_environment_lab.ai_native.old_world_evidence_capture import OldWorldEvidenceCapture


# ---------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------

@pytest.fixture
def mock_gateway():
    gateway = MagicMock(spec=SideEffectGateway)
    gateway.execute.return_value = SideEffectResult(
        success=True,
        kind="filesystem",
        action="read",
        data={"content": "hello world"},
        event_id="evt-1",
        duration_ms=5.0,
    )
    return gateway


@pytest.fixture
def mock_verifier_mesh():
    mesh = MagicMock(spec=VerifierMesh)
    mesh.run.return_value = VerifierRun(
        verifier_id="v1",
        verifier_type="command",
        stdout="ok",
        stderr="",
        returncode=0,
        passed=True,
        duration=0.05,
        started_at="2025-01-01T00:00:00Z",
        finished_at="2025-01-01T00:00:01Z",
    )
    return mesh


@pytest.fixture
def capturer(mock_gateway, mock_verifier_mesh):
    return OldWorldEvidenceCapture(gateway=mock_gateway, verifier_mesh=mock_verifier_mesh)


# ---------------------------------------------------------------------
# File hash capture tests
# ---------------------------------------------------------------------

def test_capture_file_hash_success(capturer, mock_gateway):
    proof = capturer.capture_file_hash(
        path="/tmp/test.txt",
        grant_id="grant-1",
        intent_id="intent-1",
        actor_id="actor-1",
    )
    assert proof.state == ProofState.PENDING.value
    assert "File hash capture: /tmp/test.txt" in proof.claim
    assert len(proof.evidence) == 1
    ev = proof.evidence[0]
    assert ev["data"]["algorithm"] == "sha256"
    assert ev["data"]["hash"] == "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"  # sha256 of "hello world"
    assert ev["source"] == "/tmp/test.txt"
    mock_gateway.execute.assert_called_once()


def test_capture_file_hash_gateway_failure(capturer, mock_gateway):
    mock_gateway.execute.return_value = SideEffectResult(
        success=False,
        kind="filesystem",
        action="read",
        error="access denied",
    )
    proof = capturer.capture_file_hash(
        path="/tmp/secret.txt",
        grant_id="grant-2",
    )
    assert proof.state == ProofState.FAILED.value
    assert "File hash capture" in proof.claim
    assert "access denied" in proof.evidence[0]["data"]["error"]


def test_capture_file_hash_invalid_algorithm(capturer, mock_gateway):
    # Provide valid content but unknown algorithm
    mock_gateway.execute.return_value = SideEffectResult(
        success=True,
        kind="filesystem",
        action="read",
        data={"content": "data"},
        event_id="evt-2",
    )
    proof = capturer.capture_file_hash(
        path="/tmp/test.txt",
        grant_id="g",
        algorithm="unknown",
    )
    assert proof.state == ProofState.FAILED.value
    assert "unknown" in proof.evidence[0]["data"]["error"]

# ---------------------------------------------------------------------
# Git status capture
# ---------------------------------------------------------------------

def test_capture_git_status_success(capturer, mock_gateway):
    mock_gateway.execute.return_value = SideEffectResult(
        success=True,
        kind="git",
        action="status",
        data={"staged": [], "unstaged": [], "untracked": []},
    )
    proof = capturer.capture_git_status(grant_id="grant-3")
    assert proof.state == ProofState.PENDING.value
    assert "Git status capture" in proof.claim
    assert proof.evidence[0]["data"] == {"staged": [], "unstaged": [], "untracked": []}


def test_capture_git_status_failure(capturer, mock_gateway):
    mock_gateway.execute.return_value = SideEffectResult(
        success=False,
        kind="git",
        action="status",
        error="not a git repository",
    )
    proof = capturer.capture_git_status(grant_id="g")
    assert proof.state == ProofState.FAILED.value
    assert "not a git repository" in proof.evidence[0]["data"]["error"]

# ---------------------------------------------------------------------
# Device snapshot
# ---------------------------------------------------------------------

def test_capture_device_snapshot_success(capturer, mock_gateway):
    mock_gateway.execute.return_value = SideEffectResult(
        success=True,
        kind="device",
        action="snapshot",
        data={"cpu_count": 4},
    )
    proof = capturer.capture_device_snapshot(grant_id="g")
    assert proof.state == ProofState.PENDING.value
    assert proof.evidence[0]["data"] == {"cpu_count": 4}

# ---------------------------------------------------------------------
# API response
# ---------------------------------------------------------------------

def test_capture_api_response_get_success(capturer, mock_gateway):
    mock_gateway.execute.return_value = SideEffectResult(
        success=True,
        kind="network",
        action="http_get",
        data={"status": 200, "content": "ok"},
    )
    proof = capturer.capture_api_response(
        url="http://example.com",
        grant_id="g",
        method="GET",
    )
    assert proof.state == ProofState.PENDING.value
    assert proof.evidence[0]["data"]["status"] == 200

def test_capture_api_response_post_success(capturer, mock_gateway):
    mock_gateway.execute.return_value = SideEffectResult(
        success=True,
        kind="network",
        action="http_post",
        data={"status": 201},
    )
    proof = capturer.capture_api_response(
        url="http://example.com/api",
        grant_id="g",
        method="POST",
    )
    assert proof.state == ProofState.PENDING.value

def test_capture_api_response_unsupported_method(capturer):
    with pytest.raises(ValueError, match="Only GET and POST"):
        capturer.capture_api_response(url="http://x", method="DELETE", grant_id="g")

# ---------------------------------------------------------------------
# Command capture
# ---------------------------------------------------------------------

def test_capture_command_success(capturer, mock_gateway):
    mock_gateway.execute.return_value = SideEffectResult(
        success=True,
        kind="command",
        action="execute",
        data={"returncode": 0, "stdout": "hello", "stderr": ""},
    )
    proof = capturer.capture_command(
        argv=["echo", "hello"],
        grant_id="g",
    )
    assert proof.state == ProofState.PENDING.value
    assert proof.evidence[0]["data"]["stdout"] == "hello"

def test_capture_command_timeout(capturer, mock_gateway):
    mock_gateway.execute.return_value = SideEffectResult(
        success=False,
        kind="command",
        action="execute",
        error="timed out",
    )
    proof = capturer.capture_command(
        argv=["sleep", "10"],
        grant_id="g",
        timeout=1,
    )
    assert proof.state == ProofState.FAILED.value
    assert "timed out" in proof.evidence[0]["data"]["error"]

# ---------------------------------------------------------------------
# Generic side effect capture
# ---------------------------------------------------------------------

def test_capture_side_effect_success(capturer, mock_gateway):
    mock_gateway.execute.return_value = SideEffectResult(
        success=True,
        kind="network",
        action="http_get",
        data={"response": "ok"},
    )
    proof = capturer.capture_side_effect(
        kind="network",
        action="http_get",
        params={"url": "http://example.com"},
        grant_id="g",
    )
    assert proof.state == ProofState.PENDING.value
    assert proof.claim == "Side-effect capture: network.http_get"

# ---------------------------------------------------------------------
# Serialization roundtrip
# ---------------------------------------------------------------------

def test_proof_serialization_roundtrip(capturer, mock_gateway):
    proof = capturer.capture_file_hash(path="/tmp/x", grant_id="g")
    json_str = proof.to_json()
    loaded = Proof.from_json(json_str)
    assert loaded.claim == proof.claim
    assert loaded.evidence == proof.evidence
    assert loaded.state == proof.state

# ---------------------------------------------------------------------
# Verification tests
# ---------------------------------------------------------------------

def test_verify_proof_success(capturer, mock_verifier_mesh):
    proof = Proof(claim="test", state=ProofState.PENDING.value)
    proof.evidence = [{"description": "some evidence"}]

    verified = capturer.verify_proof(proof, verifier_id="v-1")
    assert verified.state == ProofState.PASSED.value
    assert len(verified.verifier_results) == 1
    assert verified.verifier_results[0]["passed"] is True
    mock_verifier_mesh.run.assert_called_once_with("v-1", input_data=json.dumps(proof.evidence, default=str, sort_keys=True))


def test_verify_proof_failure(mock_gateway, mock_verifier_mesh):
    capturer = OldWorldEvidenceCapture(gateway=mock_gateway, verifier_mesh=mock_verifier_mesh)
    mock_verifier_mesh.run.return_value = VerifierRun(
        verifier_id="v-1",
        passed=False,
        stdout="",
        stderr="error",
        returncode=1,
    )
    proof = Proof(claim="test", state=ProofState.PENDING.value)
    verified = capturer.verify_proof(proof, verifier_id="v-1")
    assert verified.state == ProofState.FAILED.value
    assert verified.verifier_results[0]["passed"] is False


def test_verify_proof_missing_verifier_mesh():
    capturer = OldWorldEvidenceCapture(gateway=MagicMock())
    proof = Proof(claim="x")
    with pytest.raises(ValueError, match="No VerifierMesh"):
        capturer.verify_proof(proof, verifier_id="v-1")


def test_verify_proof_empty_verifier_id(capturer):
    proof = Proof(claim="x")
    with pytest.raises(ValueError, match="verifier_id is required"):
        capturer.verify_proof(proof, verifier_id="")


def test_verify_proof_invalid_state(capturer):
    proof = Proof(claim="test", state=ProofState.FAILED.value)
    with pytest.raises(Exception):  # InvalidStateTransitionError
        capturer.verify_proof(proof, verifier_id="v-1")

# ---------------------------------------------------------------------
# Edge case: capture requires gateway (wallet) and grant_id missing
# ---------------------------------------------------------------------

def test_capture_file_hash_missing_grant_id_direct_call():
    # If grant_id is empty string, gateway will still try to authorize
    # but it depends on Gateway implementation. We'll just verify that
    # capture_file_hash passes an empty grant to gateway.
    gateway = MagicMock()
    gateway.execute.return_value = SideEffectResult(
        success=False, kind="filesystem", action="read", error="no grant"
    )
    capturer = OldWorldEvidenceCapture(gateway=gateway)
    proof = capturer.capture_file_hash(path="/tmp/x", grant_id="")
    assert proof.state == ProofState.FAILED.value
    assert "no grant" in proof.evidence[0]["data"]["error"]
