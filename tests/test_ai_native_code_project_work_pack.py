"""
Unit tests for CodeProjectWorkPack.
"""

import tempfile
import os
import subprocess
import json
import unittest
from pathlib import Path
from unittest.mock import patch, MagicMock

from agent_environment_lab.ai_native.code_project_work_pack import (
    CodeProjectWorkPack,
    WorkPackContext,
    WorkPackState,
    WorkPackError,
    InvalidStateTransitionError,
    MissingContextServiceError,
)
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.causal_memory_graph import CausalMemoryGraph
from agent_environment_lab.ai_native.git_change_instrument import GitChangeInstrument
from agent_environment_lab.ai_native.test_runner_verifier_instrument import (
    TestRunnerVerifierInstrument,
    TestExecutionSpec,
)
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.constraint_field import ConstraintField
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox


class TestCodeProjectWorkPack(unittest.TestCase):
    """Test suite for CodeProjectWorkPack."""

    def setUp(self):
        # Create temporary directory tree
        self.tmpdir = tempfile.TemporaryDirectory()
        self.repo_path = Path(self.tmpdir.name) / "repo"
        self.repo_path.mkdir()
        # Initialize a git repo
        subprocess.run(["git", "-C", str(self.repo_path), "init"], check=True, capture_output=True)
        # Configure git identity before committing
        subprocess.run(["git", "-C", str(self.repo_path), "config", "user.name", "Test User"], check=True)
        subprocess.run(["git", "-C", str(self.repo_path), "config", "user.email", "test@test.com"], check=True)
        # Create a sample file
        (self.repo_path / "README.md").write_text("# Test Repo\n")
        subprocess.run(["git", "-C", str(self.repo_path), "add", "-A"], check=True, capture_output=True)
        subprocess.run(["git", "-C", str(self.repo_path), "commit", "-m", "initial"], check=True, capture_output=True)

        # Build minimal context
        self.shadow_world = ShadowWorld()
        self.ledger = CausalLedger(db_path=":memory:")
        self.memory_graph = CausalMemoryGraph()
        self.verifier_mesh = VerifierMesh()
        self.commit_protocol = CommitProtocol()
        self.constraint_field = ConstraintField(db_path=":memory:")

        # Use a mock wallet to avoid needing create_grant
        self.wallet = MagicMock()
        # By default, authorize_action returns allowed=True
        self.wallet.authorize_action.return_value = MagicMock(allowed=True)
        self.wallet.require.return_value = MagicMock(status="active", allowed_actions=["*"])

        self.sandbox = CommandSandbox()
        self.git_instrument = GitChangeInstrument(
            wallet=self.wallet,
            command_sandbox=self.sandbox,
            commit_protocol=self.commit_protocol,
            verifier_mesh=self.verifier_mesh,
            constraint_field=self.constraint_field,
        )

        # Mock allocator to bypass resource budget checks
        self.allocator_mock = MagicMock()
        usage_mock = MagicMock()
        usage_mock.budget_limit = 0
        usage_mock.total_used = 0
        self.allocator_mock.get_usage.return_value = usage_mock

        self.test_runner = TestRunnerVerifierInstrument(
            intent_store=MagicMock(),
            capsule_store=MagicMock(),
            ledger=self.ledger,
            allocator=self.allocator_mock,
            sandbox=self.sandbox,
            verifier_mesh=self.verifier_mesh,
        )

        self.context = WorkPackContext(
            shadow_world=self.shadow_world,
            git_instrument=self.git_instrument,
            test_runner=self.test_runner,
            commit_protocol=self.commit_protocol,
            verifier_mesh=self.verifier_mesh,
            constraint_field=self.constraint_field,
            causal_ledger=self.ledger,
            causal_memory_graph=self.memory_graph,
            wallet=self.wallet,
        )

        self.wp = CodeProjectWorkPack(context=self.context)
        self.grant_id = "test_grant"

    def tearDown(self):
        self.tmpdir.cleanup()
        self.commit_protocol.close()

    def test_initial_state(self):
        """Work pack starts in INIT state."""
        self.assertEqual(self.wp.state, WorkPackState.INIT)

    def test_create_branch_success(self):
        """Creating a branch succeeds and transitions to BRANCH_CREATED."""
        branch = self.wp.create_branch(
            repo_path=str(self.repo_path),
            grant_id=self.grant_id,
        )
        self.assertIsNotNone(branch)
        self.assertEqual(self.wp.state, WorkPackState.BRANCH_CREATED)
        self.assertEqual(branch.root, self.shadow_world._get_branch_root(branch.branch_id).__str__())

    def test_create_branch_denied(self):
        """Branch creation fails when the grant is denied."""
        self.wallet.authorize_action.return_value = MagicMock(allowed=False, reason="no permission")
        with self.assertRaises(WorkPackError):
            self.wp.create_branch(str(self.repo_path), self.grant_id)

    def test_run_tests_requires_branch(self):
        """run_tests without a branch raises error."""
        spec = TestExecutionSpec(
            intent_id="test_intent",
            command=["echo", "hello"],
        )
        with self.assertRaises(WorkPackError):
            self.wp.run_tests(spec, grant_id=self.grant_id)

    def test_run_tests_success(self):
        """Run tests after branch creation and verify state transitions."""
        self.wp.create_branch(str(self.repo_path), self.grant_id)
        spec = TestExecutionSpec(
            intent_id="test_intent",
            command=["echo", "hello"],
        )
        result = self.wp.run_tests(spec, grant_id=self.grant_id)
        self.assertTrue(result.passed)
        self.assertEqual(self.wp.state, WorkPackState.TESTS_RUN)

    def test_run_tests_denied(self):
        """Test execution fails when the grant is denied."""
        self.wp.create_branch(str(self.repo_path), self.grant_id)
        self.wallet.authorize_action.return_value = MagicMock(allowed=False, reason="test permission denied")
        spec = TestExecutionSpec(intent_id="ti", command=["echo", "ok"])
        with self.assertRaises(WorkPackError):
            self.wp.run_tests(spec, grant_id=self.grant_id)

    def test_review_approved(self):
        """Review with verdict True transitions to REVIEWED."""
        self.wp.create_branch(str(self.repo_path), self.grant_id)
        spec = TestExecutionSpec(intent_id="ti", command=["echo", "ok"])
        self.wp.run_tests(spec, self.grant_id)
        self.wp.review("reviewer1", True, self.grant_id)
        self.assertEqual(self.wp.state, WorkPackState.REVIEWED)

    def test_review_rejected(self):
        """Review with verdict False transitions to FAILED."""
        self.wp.create_branch(str(self.repo_path), self.grant_id)
        spec = TestExecutionSpec(intent_id="ti", command=["echo", "fail"])
        self.wp.run_tests(spec, self.grant_id)
        with self.assertRaises(WorkPackError):
            self.wp.review("reviewer1", False, self.grant_id, "bad code")
        self.assertEqual(self.wp.state, WorkPackState.FAILED)

    def test_review_denied(self):
        """Review fails when grant is denied."""
        self.wp.create_branch(str(self.repo_path), self.grant_id)
        spec = TestExecutionSpec(intent_id="ti", command=["echo", "ok"])
        self.wp.run_tests(spec, self.grant_id)
        self.wallet.authorize_action.return_value = MagicMock(allowed=False, reason="review not allowed")
        with self.assertRaises(WorkPackError):
            self.wp.review("rev", True, self.grant_id)

    def test_propose_commit_transition(self):
        """Propose commit after review transitions to PROPOSED."""
        self.wp.create_branch(str(self.repo_path), self.grant_id)
        spec = TestExecutionSpec(intent_id="ti", command=["echo", "ok"])
        self.wp.run_tests(spec, self.grant_id)
        self.wp.review("rev", True, self.grant_id)
        prop_id = self.wp.propose_commit(
            summary="test commit",
            required_verifiers=[],
            grant_id=self.grant_id,
        )
        self.assertIsNotNone(prop_id)
        self.assertEqual(self.wp.state, WorkPackState.PROPOSED)

    def test_invalid_transition_direct_commit_from_init(self):
        """Cannot commit directly from INIT."""
        with self.assertRaises(InvalidStateTransitionError):
            self.wp._transition(WorkPackState.COMMITTED, reason="jump")

    def test_serialization_and_reconstitution(self):
        """to_dict / from_dict round-trip preserves essential state."""
        self.wp.create_branch(str(self.repo_path), self.grant_id)
        data = self.wp.to_dict()
        # Reconstitute with the same context
        new_wp = CodeProjectWorkPack.from_dict(data, self.context)
        self.assertEqual(new_wp.state, WorkPackState.BRANCH_CREATED)
        self.assertEqual(new_wp.work_pack_id, self.wp.work_pack_id)

    def test_rollback_after_commit(self):
        """Commit and then rollback transitions to ROLLED_BACK."""
        self.wp.create_branch(str(self.repo_path), self.grant_id)
        # Create a file change in the shadow branch so there is something to commit.
        branch_root = Path(self.wp.branch.root)
        (branch_root / "new_file.txt").write_text("hello")
        spec = TestExecutionSpec(intent_id="ti", command=["echo", "ok"])
        self.wp.run_tests(spec, self.grant_id)
        self.wp.review("rev", True, self.grant_id)
        self.wp.propose_commit("test commit", [], self.grant_id)
        # commit
        commit_hash = self.wp.commit(self.grant_id)
        self.assertEqual(self.wp.state, WorkPackState.COMMITTED)
        # rollback
        rollback_hash = self.wp.rollback(self.grant_id)
        self.assertEqual(self.wp.state, WorkPackState.ROLLED_BACK)

    def test_record_memory(self):
        """Record memory after a successful flow adds insights to memory graph."""
        self.wp.create_branch(str(self.repo_path), self.grant_id)
        # Create a file change in the shadow branch so there is something to commit.
        branch_root = Path(self.wp.branch.root)
        (branch_root / "new_file.txt").write_text("hello")
        spec = TestExecutionSpec(intent_id="ti", command=["echo", "ok"])
        self.wp.run_tests(spec, self.grant_id)
        self.wp.review("rev", True, self.grant_id)
        self.wp.propose_commit("tc", [], self.grant_id)
        self.wp.commit(self.grant_id)
        self.wp.record_memory(self.grant_id)
        self.assertEqual(self.wp.state, WorkPackState.MEMORY_RECORDED)
        # Memory graph should contain at least one node (best instrument insight)
        self.assertGreater(self.memory_graph.node_count(), 0)

    def test_missing_required_service(self):
        """Work pack raises MissingContextServiceError when a required service is missing."""
        # Create a context without test_runner
        incomplete_context = WorkPackContext(
            shadow_world=self.shadow_world,
            git_instrument=self.git_instrument,
            test_runner=None,  # missing
            commit_protocol=self.commit_protocol,
            verifier_mesh=self.verifier_mesh,
            constraint_field=self.constraint_field,
            causal_ledger=self.ledger,
            causal_memory_graph=self.memory_graph,
            wallet=self.wallet,
        )
        wp = CodeProjectWorkPack(context=incomplete_context)
        wp.create_branch(str(self.repo_path), self.grant_id)
        spec = TestExecutionSpec(intent_id="ti", command=["echo", "hi"])
        with self.assertRaises(MissingContextServiceError):
            wp.run_tests(spec, grant_id=self.grant_id)


if __name__ == "__main__":
    unittest.main()
