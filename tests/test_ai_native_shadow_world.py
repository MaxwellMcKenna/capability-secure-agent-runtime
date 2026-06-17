"""
Tests for the Shadow World runtime module.
"""

import os
import tempfile
import unittest
from pathlib import Path

from agent_environment_lab.ai_native.shadow_world import ShadowWorld


class TestShadowWorld(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp()
        self.world = ShadowWorld(root=os.path.join(self.tmpdir, "shadow_root"))

    def tearDown(self):
        # Clean up all branches
        for branch_id in list(self.world._branches.keys()):
            try:
                self.world.abort(branch_id)
            except Exception:
                pass

    def test_create_branch(self):
        branch = self.world.create_branch(name="test-branch")
        self.assertEqual(branch.branch_id, "test-branch")
        self.assertTrue(os.path.isdir(branch.root))
        events = self.world.events("test-branch")
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].event_type, "create")

    def test_create_branch_from_source(self):
        source_dir = os.path.join(self.tmpdir, "source")
        os.makedirs(source_dir)
        test_file = os.path.join(source_dir, "hello.txt")
        with open(test_file, "w") as f:
            f.write("world")

        branch = self.world.create_branch(
            name="source-branch",
            source_dir=source_dir,
        )
        copied_file = os.path.join(branch.root, "hello.txt")
        self.assertTrue(os.path.isfile(copied_file))
        with open(copied_file) as f:
            self.assertEqual(f.read(), "world")

    def test_run_command_creates_file(self):
        branch = self.world.create_branch(name="run-test")
        result = self.world.run(
            "run-test",
            command=["touch", "created.txt"],
        )
        self.assertEqual(result.returncode, 0)
        self.assertTrue(os.path.isfile(os.path.join(branch.root, "created.txt")))

    def test_commit_before_verify_raises(self):
        branch = self.world.create_branch(name="commit-test")
        dest = os.path.join(self.tmpdir, "dest")
        with self.assertRaises(ValueError):
            self.world.commit("commit-test", dest)

    def test_verify_pass_allows_commit(self):
        branch = self.world.create_branch(name="verify-pass")
        # Create a file
        self.world.run("verify-pass", command=["touch", "test.txt"])
        # Verify with a command that succeeds
        verify_result = self.world.verify(
            "verify-pass",
            command=["test", "-f", "test.txt"],
        )
        self.assertEqual(verify_result.returncode, 0)

        dest = os.path.join(self.tmpdir, "committed")
        self.world.commit("verify-pass", dest)
        self.assertTrue(os.path.isfile(os.path.join(dest, "test.txt")))

    def test_verify_fail_prevents_commit(self):
        branch = self.world.create_branch(name="verify-fail")
        self.world.run("verify-fail", command=["touch", "test.txt"])
        # Verify with a command that fails
        verify_result = self.world.verify(
            "verify-fail",
            command=["test", "-f", "nonexistent.txt"],
        )
        self.assertNotEqual(verify_result.returncode, 0)

        dest = os.path.join(self.tmpdir, "no-commit")
        with self.assertRaises(ValueError):
            self.world.commit("verify-fail", dest)

    def test_abort_records_event(self):
        branch = self.world.create_branch(name="abort-test")
        self.world.abort("abort-test")
        events = self.world.events("abort-test")
        self.assertEqual(len(events), 2)  # create + abort
        self.assertEqual(events[1].event_type, "abort")
        self.assertNotIn("abort-test", self.world._branches)

    def test_events_list(self):
        branch = self.world.create_branch(name="events-test")
        self.world.run("events-test", command=["echo", "hello"])
        self.world.verify("events-test", command=["true"])
        events = self.world.events("events-test")
        self.assertEqual(len(events), 3)
        event_types = [e.event_type for e in events]
        self.assertEqual(event_types, ["create", "run", "verify"])

    def test_run_timeout(self):
        branch = self.world.create_branch(name="timeout-test")
        result = self.world.run(
            "timeout-test",
            command=["sleep", "10"],
            timeout=1,
        )
        self.assertTrue(result.timed_out)
        self.assertEqual(result.returncode, -1)


if __name__ == "__main__":
    unittest.main()
