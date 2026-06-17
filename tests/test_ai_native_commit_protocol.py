"""
Tests for the CommitProtocol (DS-023).
"""

import json
import os
import tempfile
import uuid
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.commit_protocol import (
    CommitProposal,
    CommitDecision,
    CommitRecord,
    CommitProtocol,
)
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.constraint_field import ConstraintField


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Return a temporary database path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def protocol(db_path: str) -> CommitProtocol:
    """Return a CommitProtocol with in-memory storage."""
    return CommitProtocol(db_path=db_path)


@pytest.fixture
def shadow_world() -> ShadowWorld:
    """Return a ShadowWorld with a temporary root."""
    return ShadowWorld()


@pytest.fixture
def verifier_mesh(db_path: str) -> VerifierMesh:
    """Return a VerifierMesh with a temporary database."""
    return VerifierMesh(db_path=db_path)


@pytest.fixture
def constraint_field(db_path: str) -> ConstraintField:
    """Return a ConstraintField with a temporary database."""
    return ConstraintField(db_path=db_path)


@pytest.fixture
def protocol_with_sw(protocol: CommitProtocol, shadow_world: ShadowWorld) -> CommitProtocol:
    """Return a CommitProtocol with ShadowWorld attached."""
    protocol._shadow_world = shadow_world
    return protocol


@pytest.fixture
def protocol_with_vm(protocol: CommitProtocol, verifier_mesh: VerifierMesh) -> CommitProtocol:
    """Return a CommitProtocol with VerifierMesh attached."""
    protocol._verifier_mesh = verifier_mesh
    return protocol


@pytest.fixture
def protocol_with_cf(protocol: CommitProtocol, constraint_field: ConstraintField) -> CommitProtocol:
    """Return a CommitProtocol with ConstraintField attached."""
    protocol._constraint_field = constraint_field
    return protocol


# ---------------------------------------------------------------------------
# Tests: propose
# ---------------------------------------------------------------------------


class TestPropose:
    def test_propose_creates_proposal(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose(
            intent_id="intent-1",
            branch_id="branch-1",
            destination="/tmp/dest",
            summary="Test commit",
        )
        assert proposal.proposal_id
        assert proposal.intent_id == "intent-1"
        assert proposal.branch_id == "branch-1"
        assert proposal.destination == "/tmp/dest"
        assert proposal.summary == "Test commit"
        assert proposal.status == "pending"
        assert proposal.created_at
        assert proposal.updated_at == proposal.created_at

    def test_propose_with_verifiers(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose(
            intent_id="intent-2",
            branch_id="branch-2",
            destination="/tmp/dest2",
            summary="With verifiers",
            required_verifiers=["verifier-1", "verifier-2"],
        )
        assert proposal.required_verifiers == ["verifier-1", "verifier-2"]

    def test_propose_with_metadata(self, protocol: CommitProtocol) -> None:
        meta = {"key": "value", "num": 42}
        proposal = protocol.propose(
            intent_id="intent-3",
            branch_id="branch-3",
            destination="/tmp/dest3",
            summary="With metadata",
            metadata=meta,
        )
        assert proposal.metadata == meta

    def test_get_proposal(self, protocol: CommitProtocol) -> None:
        created = protocol.propose(
            intent_id="intent-4",
            branch_id="branch-4",
            destination="/tmp/dest4",
            summary="Get me",
        )
        retrieved = protocol.get_proposal(created.proposal_id)
        assert retrieved is not None
        assert retrieved.proposal_id == created.proposal_id
        assert retrieved.summary == "Get me"

    def test_get_proposal_not_found(self, protocol: CommitProtocol) -> None:
        assert protocol.get_proposal("nonexistent") is None

    def test_list_proposals(self, protocol: CommitProtocol) -> None:
        p1 = protocol.propose("i1", "b1", "/d1", "first")
        p2 = protocol.propose("i2", "b2", "/d2", "second")
        all_proposals = protocol.list_proposals()
        assert len(all_proposals) >= 2
        ids = [p.proposal_id for p in all_proposals]
        assert p1.proposal_id in ids
        assert p2.proposal_id in ids

    def test_list_proposals_filtered(self, protocol: CommitProtocol) -> None:
        p1 = protocol.propose("i1", "b1", "/d1", "first")
        p2 = protocol.propose("i2", "b2", "/d2", "second")
        filtered = protocol.list_proposals(intent_id="i1")
        assert len(filtered) == 1
        assert filtered[0].proposal_id == p1.proposal_id


# ---------------------------------------------------------------------------
# Tests: evaluate
# ---------------------------------------------------------------------------


class TestEvaluate:
    def test_evaluate_no_verifiers_no_constraints(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/d1", "test")
        decision = protocol.evaluate(proposal.proposal_id)
        assert decision.allowed is True
        assert decision.reason == "all checks passed"
        assert decision.verifier_results == {}
        assert decision.constraint_decisions == []

    def test_evaluate_updates_status(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/d1", "test")
        protocol.evaluate(proposal.proposal_id)
        updated = protocol.get_proposal(proposal.proposal_id)
        assert updated is not None
        assert updated.status == "approved"

    def test_evaluate_with_verifier_pass(self, protocol_with_vm: CommitProtocol, verifier_mesh: VerifierMesh) -> None:
        # Register a static_check verifier that always passes
        spec = VerifierSpec(
            name="always_pass",
            verifier_type="static_check",
            check_data="truthy",
        )
        verifier_mesh.register(spec)

        proposal = protocol_with_vm.propose(
            "i1", "b1", "/d1", "test",
            required_verifiers=[spec.verifier_id],
        )
        decision = protocol_with_vm.evaluate(proposal.proposal_id)
        assert decision.allowed is True
        assert decision.verifier_results.get(spec.verifier_id) is True

    def test_evaluate_with_verifier_fail(self, protocol_with_vm: CommitProtocol, verifier_mesh: VerifierMesh) -> None:
        # Register a static_check verifier that always fails
        spec = VerifierSpec(
            name="always_fail",
            verifier_type="static_check",
            check_data="",
        )
        verifier_mesh.register(spec)

        proposal = protocol_with_vm.propose(
            "i1", "b1", "/d1", "test",
            required_verifiers=[spec.verifier_id],
        )
        decision = protocol_with_vm.evaluate(proposal.proposal_id)
        assert decision.allowed is False
        assert decision.verifier_results.get(spec.verifier_id) is False

    def test_evaluate_with_constraint_pass(self, protocol_with_cf: CommitProtocol, constraint_field: ConstraintField) -> None:
        # Add a constraint that should pass
        constraint_field.add_rule(
            "max_cost",
            {"max_cost": 100.0},
            description="Cost must be <= 100",
        )

        proposal = protocol_with_cf.propose("i1", "b1", "/d1", "test")
        decision = protocol_with_cf.evaluate(proposal.proposal_id)
        assert decision.allowed is True

    def test_evaluate_with_constraint_fail(self, protocol_with_cf: CommitProtocol, constraint_field: ConstraintField) -> None:
        # Add a constraint that should fail (metadata_equals)
        constraint_field.add_rule(
            "metadata_equals",
            {"key": "env", "value": "production"},
            description="Must be production",
        )

        proposal = protocol_with_cf.propose(
            "i1", "b1", "/d1", "test",
            metadata={"env": "staging"},
        )
        decision = protocol_with_cf.evaluate(proposal.proposal_id)
        assert decision.allowed is False

    def test_evaluate_nonexistent_proposal(self, protocol: CommitProtocol) -> None:
        with pytest.raises(ValueError, match="not found"):
            protocol.evaluate("nonexistent")


# ---------------------------------------------------------------------------
# Tests: commit
# ---------------------------------------------------------------------------


class TestCommit:
    def test_commit_without_verifier_pass_raises(self, protocol_with_sw: CommitProtocol, shadow_world: ShadowWorld) -> None:
        # Create a branch but don't verify it
        branch = shadow_world.create_branch("test-branch")
        proposal = protocol_with_sw.propose(
            "i1", branch.branch_id, "/tmp/commit_dest", "test",
        )
        with pytest.raises(ValueError, match="latest verify did not pass"):
            protocol_with_sw.commit(proposal.proposal_id)

    def test_commit_successful(self, protocol_with_sw: CommitProtocol, shadow_world: ShadowWorld) -> None:
        # Create branch, verify it, then commit
        branch = shadow_world.create_branch("success-branch")
        # Write a file to the branch
        branch_root = Path(branch.root)
        (branch_root / "test.txt").write_text("hello")

        # Verify with a simple command that passes
        shadow_world.verify(branch.branch_id, ["true"])

        proposal = protocol_with_sw.propose(
            "i1", branch.branch_id, "/tmp/commit_success", "success",
        )
        record = protocol_with_sw.commit(proposal.proposal_id)
        assert record.proposal_id == proposal.proposal_id
        assert record.branch_id == branch.branch_id
        assert record.destination == "/tmp/commit_success"
        assert record.summary == "success"
        assert record.committed_at

        # Check that files were copied
        dest = Path("/tmp/commit_success")
        assert (dest / "test.txt").exists()
        assert (dest / "test.txt").read_text() == "hello"

        # Cleanup
        import shutil
        if dest.exists():
            shutil.rmtree(dest)

    def test_commit_rejected_path(self, protocol_with_sw: CommitProtocol, shadow_world: ShadowWorld) -> None:
        # Create branch but fail verification
        branch = shadow_world.create_branch("reject-branch")
        (Path(branch.root) / "data.txt").write_text("data")

        shadow_world.verify(branch.branch_id, ["false"])

        proposal = protocol_with_sw.propose(
            "i1", branch.branch_id, "/tmp/commit_reject", "reject",
        )
        with pytest.raises(ValueError, match="latest verify did not pass"):
            protocol_with_sw.commit(proposal.proposal_id)

    def test_commit_persistence(self, protocol: CommitProtocol) -> None:
        # Test that commit records persist
        proposal = protocol.propose("i1", "b1", "/tmp/persist", "persist")
        # Manually approve and commit (no shadow world)
        protocol._update_status(proposal.proposal_id, "approved")
        record = protocol.commit(proposal.proposal_id)
        assert record.record_id

        # Retrieve records
        records = protocol.get_records()
        assert len(records) >= 1
        assert records[0].proposal_id == proposal.proposal_id

        # Cleanup
        dest = Path("/tmp/persist")
        if dest.exists():
            import shutil
            shutil.rmtree(dest)

    def test_commit_updates_status(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/tmp/status_test", "status")
        protocol._update_status(proposal.proposal_id, "approved")
        protocol.commit(proposal.proposal_id)
        updated = protocol.get_proposal(proposal.proposal_id)
        assert updated is not None
        assert updated.status == "committed"

        # Cleanup
        dest = Path("/tmp/status_test")
        if dest.exists():
            import shutil
            shutil.rmtree(dest)


# ---------------------------------------------------------------------------
# Tests: reject
# ---------------------------------------------------------------------------


class TestReject:
    def test_reject_proposal(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/d1", "reject me")
        protocol.reject(proposal.proposal_id, "Not ready yet")
        updated = protocol.get_proposal(proposal.proposal_id)
        assert updated is not None
        assert updated.status == "rejected"

    def test_reject_creates_decision(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/d1", "reject with decision")
        protocol.reject(proposal.proposal_id, "Manual rejection")
        decisions = protocol.get_decisions(proposal.proposal_id)
        assert len(decisions) == 1
        assert decisions[0].allowed is False
        assert decisions[0].reason == "Manual rejection"

    def test_reject_committed_proposal_raises(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/tmp/reject_committed", "test")
        protocol._update_status(proposal.proposal_id, "approved")
        protocol.commit(proposal.proposal_id)
        with pytest.raises(ValueError, match="Cannot reject"):
            protocol.reject(proposal.proposal_id, "too late")

        # Cleanup
        dest = Path("/tmp/reject_committed")
        if dest.exists():
            import shutil
            shutil.rmtree(dest)

    def test_reject_nonexistent(self, protocol: CommitProtocol) -> None:
        with pytest.raises(ValueError, match="not found"):
            protocol.reject("nonexistent", "reason")


# ---------------------------------------------------------------------------
# Tests: list / get / events
# ---------------------------------------------------------------------------


class TestListGetEvents:
    def test_get_decisions(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/d1", "test")
        protocol.evaluate(proposal.proposal_id)
        decisions = protocol.get_decisions(proposal.proposal_id)
        assert len(decisions) == 1
        assert decisions[0].proposal_id == proposal.proposal_id

    def test_get_records(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/tmp/rec_test", "test")
        protocol._update_status(proposal.proposal_id, "approved")
        protocol.commit(proposal.proposal_id)
        records = protocol.get_records()
        assert len(records) >= 1
        assert records[0].proposal_id == proposal.proposal_id

        # Cleanup
        dest = Path("/tmp/rec_test")
        if dest.exists():
            import shutil
            shutil.rmtree(dest)

    def test_get_records_filtered(self, protocol: CommitProtocol) -> None:
        p1 = protocol.propose("i1", "b1", "/tmp/rec_f1", "first")
        p2 = protocol.propose("i2", "b2", "/tmp/rec_f2", "second")
        protocol._update_status(p1.proposal_id, "approved")
        protocol._update_status(p2.proposal_id, "approved")
        protocol.commit(p1.proposal_id)
        protocol.commit(p2.proposal_id)

        records_i1 = protocol.get_records(intent_id="i1")
        assert len(records_i1) == 1
        assert records_i1[0].proposal_id == p1.proposal_id

        records_b2 = protocol.get_records(branch_id="b2")
        assert len(records_b2) == 1
        assert records_b2[0].proposal_id == p2.proposal_id

        # Cleanup
        for d in ["/tmp/rec_f1", "/tmp/rec_f2"]:
            p = Path(d)
            if p.exists():
                import shutil
                shutil.rmtree(p)

    def test_events(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/d1", "test")
        protocol.evaluate(proposal.proposal_id)
        events = protocol.events(proposal.proposal_id)
        assert len(events) >= 1
        assert events[0]["type"] == "decision"
        assert events[0]["proposal_id"] == proposal.proposal_id

    def test_events_with_commit(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/tmp/evt_test", "test")
        protocol._update_status(proposal.proposal_id, "approved")
        protocol.commit(proposal.proposal_id)
        events = protocol.events(proposal.proposal_id)
        assert len(events) >= 2
        types = [e["type"] for e in events]
        assert "decision" in types
        assert "commit" in types

        # Cleanup
        dest = Path("/tmp/evt_test")
        if dest.exists():
            import shutil
            shutil.rmtree(dest)


# ---------------------------------------------------------------------------
# Tests: integration with full pipeline
# ---------------------------------------------------------------------------


class TestFullPipeline:
    def test_full_commit_pipeline(self, protocol_with_sw: CommitProtocol, shadow_world: ShadowWorld) -> None:
        # Create branch
        branch = shadow_world.create_branch("pipeline-branch")
        (Path(branch.root) / "pipeline.txt").write_text("pipeline data")

        # Verify
        shadow_world.verify(branch.branch_id, ["true"])

        # Propose
        proposal = protocol_with_sw.propose(
            "intent-pipeline",
            branch.branch_id,
            "/tmp/pipeline_dest",
            "Pipeline test",
        )

        # Evaluate
        decision = protocol_with_sw.evaluate(proposal.proposal_id)
        assert decision.allowed is True

        # Commit
        record = protocol_with_sw.commit(proposal.proposal_id)
        assert record.summary == "Pipeline test"

        # Verify files copied
        dest = Path("/tmp/pipeline_dest")
        assert (dest / "pipeline.txt").exists()
        assert (dest / "pipeline.txt").read_text() == "pipeline data"

        # Cleanup
        import shutil
        if dest.exists():
            shutil.rmtree(dest)

    def test_full_pipeline_with_verifier(self, protocol_with_sw: CommitProtocol, shadow_world: ShadowWorld, verifier_mesh: VerifierMesh) -> None:
        protocol_with_sw._verifier_mesh = verifier_mesh

        # Register a verifier
        spec = VerifierSpec(
            name="check_file_exists",
            verifier_type="static_check",
            check_data="present",
        )
        verifier_mesh.register(spec)

        # Create branch
        branch = shadow_world.create_branch("verifier-branch")
        (Path(branch.root) / "important.txt").write_text("important")

        # Verify via shadow world
        shadow_world.verify(branch.branch_id, ["true"])

        # Propose with required verifier
        proposal = protocol_with_sw.propose(
            "intent-verifier",
            branch.branch_id,
            "/tmp/verifier_dest",
            "Verifier test",
            required_verifiers=[spec.verifier_id],
        )

        # Evaluate (should pass because verifier passes)
        decision = protocol_with_sw.evaluate(proposal.proposal_id)
        assert decision.allowed is True

        # Commit
        record = protocol_with_sw.commit(proposal.proposal_id)
        assert record.summary == "Verifier test"

        # Verify files
        dest = Path("/tmp/verifier_dest")
        assert (dest / "important.txt").exists()

        # Cleanup
        import shutil
        if dest.exists():
            shutil.rmtree(dest)

    def test_full_pipeline_verifier_fails(self, protocol_with_sw: CommitProtocol, shadow_world: ShadowWorld, verifier_mesh: VerifierMesh) -> None:
        protocol_with_sw._verifier_mesh = verifier_mesh

        # Register a verifier that fails
        spec = VerifierSpec(
            name="always_fail",
            verifier_type="static_check",
            check_data="",
        )
        verifier_mesh.register(spec)

        # Create branch
        branch = shadow_world.create_branch("fail-branch")
        (Path(branch.root) / "data.txt").write_text("data")

        # Verify via shadow world
        shadow_world.verify(branch.branch_id, ["true"])

        # Propose with failing verifier
        proposal = protocol_with_sw.propose(
            "intent-fail",
            branch.branch_id,
            "/tmp/fail_dest",
            "Fail test",
            required_verifiers=[spec.verifier_id],
        )

        # Evaluate should fail
        decision = protocol_with_sw.evaluate(proposal.proposal_id)
        assert decision.allowed is False

        # Commit should raise
        with pytest.raises(ValueError, match="evaluation failed"):
            protocol_with_sw.commit(proposal.proposal_id)

    def test_rejection_path(self, protocol: CommitProtocol) -> None:
        proposal = protocol.propose("i1", "b1", "/d1", "rejection path")
        protocol.reject(proposal.proposal_id, "Not approved by human")
        updated = protocol.get_proposal(proposal.proposal_id)
        assert updated is not None
        assert updated.status == "rejected"

        # Cannot commit rejected
        with pytest.raises(ValueError, match="Cannot commit"):
            protocol.commit(proposal.proposal_id)

    def test_persistence_across_instances(self, db_path: str) -> None:
        # Create first instance and add data
        p1 = CommitProtocol(db_path=db_path)
        proposal = p1.propose("i1", "b1", "/d1", "persist test")
        p1.close()

        # Create second instance and verify data persists
        p2 = CommitProtocol(db_path=db_path)
        retrieved = p2.get_proposal(proposal.proposal_id)
        assert retrieved is not None
        assert retrieved.summary == "persist test"
        p2.close()
