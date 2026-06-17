"""
Oldworld git adapter: read-only git repository affordance.

Provides AI-native dataclasses and an adapter class for querying
git repository state without mutation. All subprocess calls use
argv lists and shell=False.
"""

from __future__ import annotations

import dataclasses
import os
import subprocess
from typing import List, Optional, Sequence


@dataclasses.dataclass(frozen=True)
class GitStatus:
    """Summary of working tree status."""

    staged: List[str]  # paths staged for commit
    unstaged: List[str]  # paths modified but not staged
    untracked: List[str]  # paths not tracked by git


@dataclasses.dataclass(frozen=True)
class GitDiffSummary:
    """Summary of a diff (number of insertions/deletions/changed files)."""

    files_changed: int
    insertions: int
    deletions: int


class OldworldGit:
    """Read-only git repository adapter.

    Root-scoped: instantiate with a repo path and all operations
    are relative to that repository.
    """

    # Commands that are considered mutating and will be rejected
    # by run_readonly.
    MUTATING_COMMANDS = frozenset({
        "add", "branch", "checkout", "cherry-pick", "clean",
        "clone", "commit", "config", "fetch", "init", "merge",
        "mv", "pull", "push", "rebase", "reset", "restore",
        "revert", "rm", "stash", "submodule", "switch", "tag",
        "update-ref", "worktree",
    })

    def __init__(self, repo_path: str) -> None:
        """Initialize adapter for the given repository path.

        Args:
            repo_path: Absolute or relative path to a git repository.
        """
        self._repo_path = os.path.abspath(repo_path)

    @property
    def repo_path(self) -> str:
        """Return the absolute repository path."""
        return self._repo_path

    def _git(self, args: Sequence[str]) -> subprocess.CompletedProcess:
        """Run a git command in the repository directory.

        Args:
            args: Git subcommand and arguments (e.g., ["status", "--porcelain"]).

        Returns:
            CompletedProcess instance.

        Raises:
            subprocess.CalledProcessError: If git exits non-zero.
        """
        cmd = ["git"] + list(args)
        return subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            cwd=self._repo_path,
            check=True,
        )

    def is_repo(self) -> bool:
        """Check whether the path is a valid git repository.

        Returns:
            True if 'git rev-parse --git-dir' succeeds.
        """
        try:
            self._git(["rev-parse", "--git-dir"])
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False

    def status(self) -> GitStatus:
        """Return the working tree status.

        Returns:
            GitStatus with staged, unstaged, and untracked file lists.
        """
        staged: List[str] = []
        unstaged: List[str] = []
        untracked: List[str] = []

        try:
            result = self._git(["status", "--porcelain"])
        except subprocess.CalledProcessError:
            return GitStatus(staged=[], unstaged=[], untracked=[])

        for line in result.stdout.splitlines():
            if len(line) < 3:
                continue
            xy = line[:2]
            path = line[3:].strip()
            # Staged: first character not space and not '?'
            if xy[0] not in (" ", "?"):
                staged.append(path)
            # Unstaged: second character not space and not '?'
            if xy[1] not in (" ", "?"):
                unstaged.append(path)
            # Untracked: both characters '?'
            if xy == "??":
                untracked.append(path)

        return GitStatus(staged=staged, unstaged=unstaged, untracked=untracked)

    def diff_stat(self, base: str = "HEAD") -> GitDiffSummary:
        """Return a diff summary against a base ref.

        Args:
            base: Base reference (default "HEAD").

        Returns:
            GitDiffSummary with files_changed, insertions, deletions.
        """
        try:
            result = self._git(["diff", "--stat", base])
        except subprocess.CalledProcessError:
            return GitDiffSummary(files_changed=0, insertions=0, deletions=0)

        stdout = result.stdout.strip()
        if not stdout:
            return GitDiffSummary(files_changed=0, insertions=0, deletions=0)

        # Parse the last summary line, e.g.:
        # " 1 file changed, 2 insertions(+), 1 deletion(-)"
        lines = stdout.splitlines()
        summary_line = lines[-1] if lines else ""
        files_changed = 0
        insertions = 0
        deletions = 0

        import re

        # Match "N file(s) changed"
        m = re.search(r"(\d+)\s+file", summary_line)
        if m:
            files_changed = int(m.group(1))

        # Match "N insertion(s)"
        m = re.search(r"(\d+)\s+insertion", summary_line)
        if m:
            insertions = int(m.group(1))

        # Match "N deletion(s)"
        m = re.search(r"(\d+)\s+deletion", summary_line)
        if m:
            deletions = int(m.group(1))

        return GitDiffSummary(
            files_changed=files_changed,
            insertions=insertions,
            deletions=deletions,
        )

    def current_branch(self) -> Optional[str]:
        """Return the current branch name, or None if detached HEAD.

        Returns:
            Branch name string, or None.
        """
        try:
            result = self._git(["branch", "--show-current"])
            branch = result.stdout.strip()
            if branch:
                return branch
        except subprocess.CalledProcessError:
            pass

        try:
            result = self._git(["rev-parse", "--abbrev-ref", "HEAD"])
        except subprocess.CalledProcessError:
            result = None
        if result is not None:
            branch = result.stdout.strip()
            if branch and branch != "HEAD":
                return branch

        try:
            git_dir_result = self._git(["rev-parse", "--git-dir"])
            git_dir = git_dir_result.stdout.strip()
            if not os.path.isabs(git_dir):
                git_dir = os.path.join(self._repo_path, git_dir)
            with open(os.path.join(git_dir, "HEAD"), "r", encoding="utf-8") as head_file:
                head = head_file.read().strip()
        except (OSError, subprocess.CalledProcessError):
            return None

        if head.startswith("ref: refs/heads/"):
            return head.removeprefix("ref: refs/heads/")
        return None

    def log(self, limit: int = 10) -> List[str]:
        """Return recent commit log entries.

        Each entry is a single line with abbreviated hash, author,
        date, and subject.

        Args:
            limit: Maximum number of commits to return (default 10).

        Returns:
            List of formatted log lines.
        """
        try:
            result = self._git([
                "log",
                f"--max-count={limit}",
                "--format=%h %an %ai %s",
            ])
        except subprocess.CalledProcessError:
            return []
        return [line for line in result.stdout.splitlines() if line.strip()]

    def run_readonly(self, args: Sequence[str]) -> subprocess.CompletedProcess:
        """Run a git command, rejecting mutating operations.

        Args:
            args: Git subcommand and arguments (e.g., ["log", "--oneline"]).

        Returns:
            CompletedProcess instance.

        Raises:
            ValueError: If the command is considered mutating.
            subprocess.CalledProcessError: If git exits non-zero.
        """
        if not args:
            raise ValueError("No git arguments provided.")
        command = args[0]
        if command in self.MUTATING_COMMANDS:
            raise ValueError(
                f"Mutating git command '{command}' is not allowed in read-only mode."
            )
        return self._git(args)
