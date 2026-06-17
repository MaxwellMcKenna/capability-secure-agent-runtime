"""
Tests for the OldworldGit adapter.

Creates a temporary git repository for testing if git is available;
otherwise skips via unittest.skipIf.
"""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from src.agent_environment_lab.ai_native.oldworld_git import (
    OldworldGit,
    GitStatus,
    GitDiffSummary,
)

# Determine if git is available
_GIT_AVAILABLE: bool = shutil.which("git") is not None


def _git_available() -> bool:
    return _GIT_AVAILABLE


def _init_temp_repo() -> str:
    """Create a temporary directory with an initialized git repository.

    Returns:
        Path to the temporary repository.
    """
    tmpdir = tempfile.mkdtemp()
    subprocess.run(
        ["git", "init"],
        cwd=tmpdir,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@test.com"],
        cwd=tmpdir,
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test User"],
        cwd=tmpdir,
        capture_output=True,
        check=True,
    )
    return tmpdir


@unittest.skipIf(not _git_available(), "git not available on this system")
class TestOldworldGit(unittest.TestCase):
    """Test suite for OldworldGit."""

    def setUp(self) -> None:
        self._tmpdir = _init_temp_repo()
        self.adapter = OldworldGit(self._tmpdir)

    def tearDown(self) -> None:
        shutil.rmtree(self._tmpdir, ignore_errors=True)

    def _run_git(self, args):
        """Run a git command in the temp repo."""
        subprocess.run(
            ["git"] + args,
            cwd=self._tmpdir,
            capture_output=True,
            check=True,
        )

    def _write_file(self, path: str, content: str = "hello") -> str:
        """Write a file in the temp repo and return its full path."""
        full_path = os.path.join(self._tmpdir, path)
        os.makedirs(os.path.dirname(full_path), exist_ok=True)
        with open(full_path, "w") as f:
            f.write(content)
        return full_path

    # --- is_repo ---

    def test_is_repo_true(self):
        self.assertTrue(self.adapter.is_repo())

    def test_is_repo_false(self):
        not_a_repo = tempfile.mkdtemp()
        try:
            adapter = OldworldGit(not_a_repo)
            self.assertFalse(adapter.is_repo())
        finally:
            shutil.rmtree(not_a_repo, ignore_errors=True)

    # --- status ---

    def test_status_clean(self):
        status = self.adapter.status()
        self.assertEqual(status, GitStatus(staged=[], unstaged=[], untracked=[]))

    def test_status_untracked(self):
        self._write_file("new_file.txt")
        status = self.adapter.status()
        self.assertIn("new_file.txt", status.untracked)

    def test_status_staged(self):
        self._write_file("staged.txt")
        self._run_git(["add", "staged.txt"])
        status = self.adapter.status()
        self.assertIn("staged.txt", status.staged)

    def test_status_unstaged(self):
        self._write_file("tracked.txt")
        self._run_git(["add", "tracked.txt"])
        self._run_git(["commit", "-m", "initial"])
        self._write_file("tracked.txt", content="modified")
        status = self.adapter.status()
        self.assertIn("tracked.txt", status.unstaged)

    # --- diff_stat ---

    def test_diff_stat_no_changes(self):
        summary = self.adapter.diff_stat()
        self.assertEqual(summary, GitDiffSummary(files_changed=0, insertions=0, deletions=0))

    def test_diff_stat_with_changes(self):
        self._write_file("file_a.txt", "line1\nline2\n")
        self._run_git(["add", "file_a.txt"])
        self._run_git(["commit", "-m", "add file_a"])
        self._write_file("file_a.txt", "line1\nline2\nline3\n")
        summary = self.adapter.diff_stat()
        self.assertGreater(summary.files_changed, 0)
        self.assertGreater(summary.insertions, 0)

    # --- current_branch ---

    def test_current_branch_default(self):
        branch = self.adapter.current_branch()
        self.assertEqual(branch, "master")

    def test_current_branch_after_checkout(self):
        self._run_git(["checkout", "-b", "feature"])
        branch = self.adapter.current_branch()
        self.assertEqual(branch, "feature")

    def test_current_branch_detached(self):
        self._write_file("a.txt")
        self._run_git(["add", "a.txt"])
        self._run_git(["commit", "-m", "first"])
        self._run_git(["checkout", "HEAD~0"])  # still on HEAD, but detached
        # Actually, HEAD~0 is same as HEAD, so we need a different approach:
        # Create a commit and checkout its hash
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=self._tmpdir,
            capture_output=True,
            text=True,
            check=True,
        )
        hash_val = result.stdout.strip()
        self._run_git(["checkout", hash_val])
        branch = self.adapter.current_branch()
        self.assertIsNone(branch)

    # --- log ---

    def test_log_empty_repo(self):
        logs = self.adapter.log(limit=5)
        self.assertEqual(logs, [])

    def test_log_with_commits(self):
        self._write_file("f1.txt")
        self._run_git(["add", "f1.txt"])
        self._run_git(["commit", "-m", "first commit"])
        self._write_file("f2.txt")
        self._run_git(["add", "f2.txt"])
        self._run_git(["commit", "-m", "second commit"])
        logs = self.adapter.log(limit=10)
        self.assertEqual(len(logs), 2)
        self.assertIn("first commit", logs[1])
        self.assertIn("second commit", logs[0])

    def test_log_limit(self):
        for i in range(5):
            self._write_file(f"f{i}.txt")
            self._run_git(["add", f"f{i}.txt"])
            self._run_git(["commit", "-m", f"commit {i}"])
        logs = self.adapter.log(limit=3)
        self.assertEqual(len(logs), 3)

    # --- run_readonly ---

    def test_run_readonly_allowed(self):
        result = self.adapter.run_readonly(["rev-parse", "--git-dir"])
        self.assertEqual(result.returncode, 0)
        self.assertTrue(result.stdout.strip())

    def test_run_readonly_rejects_mutating(self):
        with self.assertRaises(ValueError):
            self.adapter.run_readonly(["commit", "-m", "bad"])

    def test_run_readonly_rejects_add(self):
        with self.assertRaises(ValueError):
            self.adapter.run_readonly(["add", "."])

    def test_run_readonly_empty_args(self):
        with self.assertRaises(ValueError):
            self.adapter.run_readonly([])

    # --- repo_path property ---

    def test_repo_path(self):
        self.assertEqual(self.adapter.repo_path, os.path.abspath(self._tmpdir))


if __name__ == "__main__":
    unittest.main()
