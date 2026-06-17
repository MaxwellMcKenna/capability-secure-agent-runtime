"""Tests for DS-330: Proof fabric Ralph review – proof as native commit mechanism.

Exercises success, denial, failure, and an edge case to demonstrate that
proof is the native commit mechanism.
"""
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.commit_protocol import CommitProtocol
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.proof_model import Proof


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def verifier_mesh():
    """VerifierMesh with a pass and a fail verifier."""
    mesh = VerifierMesh()
    mesh.register(VerifierSpec(verifier_type="command", name="pass", command=["true"]))
    mesh.register(VerifierSpec(verifier_type="command", name="fail", command=["false"]))
    return mesh


@pytest.fixture
def shadow_world(tmp_path):
    """ShadowWorld rooted in a temporary directory."""
    return ShadowWorld(root=tmp_path / "shadow")


# ---------------------------------------------------------------------------
# Success: commit with a passing verifier works
# ---------------------------------------------------------------------------

def test_commit_succeeds_with_passing_verifier(verifier_mesh, shadow_world, tmp_path):
    branch = shadow_world.create_branch(name="feature", source_dir=tmp_path)
    (Path(branch.root) / "test.txt").write_text("hello")
    # ShadowWorld must have passed a verify before commit
    shadow_world.verify(branch.branch_id, ["true"])

    cp = CommitProtocol(verifier_mesh=verifier_mesh, shadow_world=shadow_world)
    pass_verifier_id = next(
        v.verifier_id for v in verifier_mesh.list() if v.name == "pass"
    )
    proposal = cp.propose(
        intent_id="intent1",
        branch_id=branch.branch_id,
        destination=str(tmp_path / "dest"),
        summary="test commit",
        required_verifiers=[pass_verifier_id],
    )
    decision = cp.evaluate(proposal.proposal_id)
    assert decision.allowed

    record = cp.commit(proposal.proposal_id)
    assert record.destination == str(tmp_path / "dest")
    assert (Path(record.destination) / "test.txt").read_text() == "hello"


# ---------------------------------------------------------------------------
# Denial: commit fails with a failing verifier
# ---------------------------------------------------------------------------

def test_commit_fails_with_failing_verifier(verifier_mesh, shadow_world, tmp_path):
    branch = shadow_world.create_branch(name="buggy", source_dir=tmp_path)
    (Path(branch.root) / "data.txt").write_text("bad")
    # ShadowWorld verify must pass (unrelated to verifier under test)
    shadow_world.verify(branch.branch_id, ["true"])

    cp = CommitProtocol(verifier_mesh=verifier_mesh, shadow_world=shadow_world)
    fail_verifier_id = next(
        v.verifier_id for v in verifier_mesh.list() if v.name == "fail"
    )
    proposal = cp.propose(
        intent_id="intent2",
        branch_id=branch.branch_id,
        destination=str(tmp_path / "dest_fail"),
        summary="should be rejected",
        required_verifiers=[fail_verifier_id],
    )
    decision = cp.evaluate(proposal.proposal_id)
    assert not decision.allowed

    with pytest.raises(ValueError, match="evaluation failed"):
        cp.commit(proposal.proposal_id)


# ---------------------------------------------------------------------------
# Failure: shadow world commit without prior verify raises
# ---------------------------------------------------------------------------

def test_shadow_world_commit_without_verify_raises(shadow_world, tmp_path):
    branch = shadow_world.create_branch(name="unverified", source_dir=tmp_path)
    (Path(branch.root) / "file.txt").write_text("secret")
    # No verify call – the commit must fail
    with pytest.raises(ValueError, match="latest verify did not pass"):
        shadow_world.commit(branch.branch_id, str(tmp_path / "dest"))


# ---------------------------------------------------------------------------
# Edge case: commit with no required verifiers still needs shadow verify
# ---------------------------------------------------------------------------

def test_commit_with_no_verifiers_still_requires_shadow_verify(
    verifier_mesh, shadow_world, tmp_path
):
    branch = shadow_world.create_branch(name="no-verifiers", source_dir=tmp_path)
    (Path(branch.root) / "x").write_text("x")
    shadow_world.verify(branch.branch_id, ["true"])

    cp = CommitProtocol(verifier_mesh=verifier_mesh, shadow_world=shadow_world)
    proposal = cp.propose(
        intent_id="intent3",
        branch_id=branch.branch_id,
        destination=str(tmp_path / "dest_no_req"),
        summary="no verifier required",
    )
    decision = cp.evaluate(proposal.proposal_id)
    assert decision.allowed
    cp.commit(proposal.proposal_id)
    assert (Path(tmp_path / "dest_no_req" / "x")).exists()


# ---------------------------------------------------------------------------
# Serialization: proof model round‑trip
# ---------------------------------------------------------------------------

def test_proof_model_serialization_roundtrip():
    proof = Proof(claim="commit safe", confidence=0.98)
    proof.start_verification()
    proof.mark_passed()

    ser = proof.to_dict()
    proof2 = Proof.from_dict(ser)
    assert proof2.claim == "commit safe"
    assert proof2.state == "passed"
    assert proof2.confidence == pytest.approx(0.98)
