import os
import tempfile
import subprocess
import json
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.git_change_instrument import (
    GitChangeInstrument,
    GitChangeRecord,
    GitChangeError,
    GitChangeCapabilityDeniedError,
    GitChangeStateError,
    GitChangeNotFoundError,
    CHANGE_STATE_TRANSITIONS,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.constraint_field import ConstraintField, ConstraintRule
from agent_environment_lab.models import Action

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_git_repo():
    """Create a temporary git repository with one committed file."""
    with tempfile.TemporaryDirectory() as tmpdir:
        subprocess.run(["git", "init"], cwd=tmpdir, check=True)
        fname = os.path.join(tmpdir, "hello.txt")
        with open(fname, "w") as f:
            f.write("hello world")
        subprocess.run(["git", "add", "hello.txt"], cwd=tmpdir, check=True)
        subprocess.run(["git", "commit", "-m", "initial"], cwd=tmpdir, check=True)
        yield tmpdir

@pytest.fixture
def wallet():
    w = CapabilityWallet(":memory:")
    return w

@pytest.fixture
def sandbox():
    return CommandSandbox(CommandPolicy())

@pytest.fixture
def commit_protocol():
    return CommitProtocol(":memory:")

@pytest.fixture
def verifier_mesh():
    vm = VerifierMesh(":memory:")
    # Register a static verifier that always passes
    vm.register(VerifierSpec(
        verifier_id="always_pass",
        name="Always Pass",
        verifier_type="static_check",
        check_data="yes",
    ))
    return vm

@pytest.fixture
def constraint_field():
    cf = ConstraintField()
    # Register a simple allow-all rule
    cf.register(ConstraintRule(
        rule_id="allow_all",
        description="allow all",
        rule={"allow": True},
        severity="low",
    ))
    return cf

@pytest.fixture
def instrument(wallet, sandbox, commit_protocol, verifier_mesh, constraint_field):
    return GitChangeInstrument(
        wallet=wallet,
        command_sandbox=sandbox,
        commit_protocol=commit_protocol,
        verifier_mesh=verifier_mesh,
        constraint_field=constraint_field,
        db_path=":memory:",
    )

@pytest.fixture
def active_grant(wallet):
    """Issue a grant that allows all git change actions."""
    grant = wallet.issue_for_intent(
        intent_id="test_intent",
        subject="test_user",
        adapter="git_change_instrument",
        allowed_actions=["git:diff", "git:branch", "git:propose", "git:commit", "git:rollback"],
        ttl_seconds=3600,
    )
    return grant.grant_id

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestGitChangeInstrument:
    def test_full_lifecycle(self, temp_git_repo, instrument, active_grant):
        """Success: open → diff → propose → verify → commit → rollback."""
        # Open change
        record = instrument.open_change(temp_git_repo, active_grant)
        assert record.state == "PENDING"
        assert record.repo_path == temp_git_repo

        # Diff
        diff = instrument.diff(record.change_id)
        assert diff["files_changed"] == 1
        assert record.state == "DIFFED"
        # Reread record
        record = instrument.get_record(record.change_id)
        assert record.state == "DIFFED"

        # Propose
        prop_id = instrument.propose_commit(
            change_id=record.change_id,
            summary="test commit",
            required_verifiers=["always_pass"],
        )
        assert prop_id
        record = instrument.get_record(record.change_id)
        assert record.state == "PROPOSED"
        assert record.proposal_id == prop_id

        # Verify
        result = instrument.verify_proposal(record.change_id)
        assert result["allowed"] is True
        record = instrument.get_record(record.change_id)
        assert record.state == "PROVEN"
        assert record.proof_id

        # Commit
        commit_hash = instrument.commit(record.change_id)
        assert commit_hash
        record = instrument.get_record(record.change_id)
        assert record.state == "COMMITTED"
        assert record.commit_hash == commit_hash

        # Rollback
        rollback_hash = instrument.rollback(record.change_id)
        assert rollback_hash
        record = instrument.get_record(record.change_id)
        assert record.state == "ROLLED_BACK"

    def test_capability_denied_missing_action(self, temp_git_repo, wallet, sandbox, commit_protocol, verifier_mesh, constraint_field):
        """Grant without git:commit -> commit should be denied."""
        grant_id = wallet.issue_for_intent(
            intent_id="test_intent",
            subject="test_user",
            allowed_actions=["git:diff", "git:propose"],  # missing commit
            ttl_seconds=3600,
        ).grant_id

        inst = GitChangeInstrument(
            wallet=wallet,
            command_sandbox=sandbox,
            commit_protocol=commit_protocol,
            verifier_mesh=verifier_mesh,
            constraint_field=constraint_field,
            db_path=":memory:",
        )
        record = inst.open_change(temp_git_repo, grant_id)
        inst.diff(record.change_id)
        prop_id = inst.propose_commit(
            change_id=record.change_id,
            summary="test",
            required_verifiers=["always_pass"],
        )
        inst.verify_proposal(record.change_id)

        with pytest.raises(GitChangeCapabilityDeniedError, match="denied action 'git:commit'"):
            inst.commit(record.change_id)

    def test_commit_requires_proven_state(self, temp_git_repo, instrument, active_grant):
        """Cannot commit from non‑PROVEN state."""
        record = instrument.open_change(temp_git_repo, active_grant)
        with pytest.raises(GitChangeStateError, match="PROVEN before commit"):
            instrument.commit(record.change_id)

    def test_failed_verification_blocks_commit(self, temp_git_repo, wallet, sandbox, commit_protocol, verifier_mesh, constraint_field):
        """Register a verifier that always fails -> PROVEN never reached."""
        # Create a new verifier mesh with a failing verifier
        vm = VerifierMesh(":memory:")
        vm.register(VerifierSpec(
            verifier_id="always_fail",
            name="Always Fail",
            verifier_type="static_check",
            check_data="",   # falsy → fails
        ))
        inst = GitChangeInstrument(
            wallet=wallet,
            command_sandbox=sandbox,
            commit_protocol=commit_protocol,
            verifier_mesh=vm,
            constraint_field=constraint_field,
            db_path=":memory:",
        )
        grant_id = wallet.issue_for_intent(
            intent_id="test",
            subject="tester",
            allowed_actions=["git:diff", "git:branch", "git:propose", "git:commit"],
            ttl_seconds=3600,
        ).grant_id
        record = inst.open_change(temp_git_repo, grant_id)
        inst.propose_commit(
            change_id=record.change_id,
            summary="fail me",
            required_verifiers=["always_fail"],
        )
        result = inst.verify_proposal(record.change_id)
        assert result["allowed"] is False
        record = inst.get_record(record.change_id)
        assert record.state == "FAILED"

        with pytest.raises(GitChangeStateError, match="PROVEN before commit"):
            inst.commit(record.change_id)

    def test_rollback_on_non_committed(self, temp_git_repo, instrument, active_grant):
        """Rollback must fail unless COMMITTED."""
        record = instrument.open_change(temp_git_repo, active_grant)
        with pytest.raises(GitChangeStateError, match="COMMITTED before rollback"):
            instrument.rollback(record.change_id)

    def test_serialization_roundtrip(self, instrument, active_grant):
        """to_dict/from_dict should preserve all fields."""
        record = instrument.open_change("/tmp/fake_repo", active_grant)
        data = record.to_dict()
        # Clear store and reload
        instrument._conn.execute("DELETE FROM git_changes")
        instrument._conn.commit()
        new_record = instrument.record_from_dict(data)
        assert new_record.change_id == record.change_id
        assert new_record.state == record.state
        assert new_record.grant_id == record.grant_id
        assert new_record.repo_path == record.repo_path

    def test_replay_transitions(self, instrument, temp_git_repo, active_grant):
        """Replay should return ordered state transitions."""
        record = instrument.open_change(temp_git_repo, active_grant)
        inst.diff(record.change_id)
        record = instrument.get_record(record.change_id)
        instrument.propose_commit(
            change_id=record.change_id,
            summary="test",
            required_verifiers=["always_pass"],
        )
        instrument.verify_proposal(record.change_id)
        instrument.commit(record.change_id)
        instrument.rollback(record.change_id)

        repl = instrument.replay(record.change_id)
        states = [e["to_state"] for e in repl]
        assert states == ["DIFFED", "PROPOSED", "PROVEN", "COMMITTED", "ROLLED_BACK"]
