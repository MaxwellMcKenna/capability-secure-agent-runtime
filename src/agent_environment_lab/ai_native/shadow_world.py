"""
Shadow World runtime for branch-before-commit execution.

Provides ShadowBranch, ShadowRunResult, and ShadowWorld for
creating isolated branch environments, running commands, verifying
results, and committing only after successful verification.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class ShadowBranch:
    """Represents an isolated branch directory."""
    branch_id: str
    root: str
    created_at: str


@dataclass
class ShadowRunResult:
    """Result of a command execution in a shadow branch."""
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False


@dataclass
class BranchEvent:
    """Record of an event in a branch's lifecycle."""
    event_id: str
    branch_id: str
    event_type: str
    details: str
    created_at: str


class ShadowWorld:
    """
    Manages isolated branch environments for safe execution.

    Branches are directories under a root. Commands run in branches,
    and commits only proceed if the latest verify passed.
    """

    def __init__(self, root: str | Path | None = None) -> None:
        if root is None:
            root = tempfile.mkdtemp(prefix="shadow_world_")
        self._root = Path(root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._branches: dict[str, ShadowBranch] = {}
        self._events: list[BranchEvent] = []
        self._latest_verify_passed: dict[str, bool] = {}

    def create_branch(
        self,
        name: str | None = None,
        source_dir: str | Path | None = None,
    ) -> ShadowBranch:
        """Create a new branch directory, optionally copying from source_dir."""
        branch_id = name or _generate_id()
        branch_root = self._root / branch_id
        if branch_root.exists():
            raise ValueError(f"Branch '{branch_id}' already exists")
        branch_root.mkdir(parents=True)

        if source_dir is not None:
            src = Path(source_dir).resolve()
            if not src.is_dir():
                raise ValueError(f"Source directory '{source_dir}' does not exist")
            for item in src.iterdir():
                dest = branch_root / item.name
                if item.is_dir():
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)

        branch = ShadowBranch(
            branch_id=branch_id,
            root=str(branch_root),
            created_at=_now_iso(),
        )
        self._branches[branch_id] = branch
        self._record_event(branch_id, "create", f"Branch created at {branch.root}")
        return branch

    def _get_branch_root(self, branch_id: str) -> Path:
        if branch_id not in self._branches:
            raise KeyError(f"Branch '{branch_id}' not found")
        return Path(self._branches[branch_id].root)

    def run(
        self,
        branch_id: str,
        command: list[str],
        timeout: int = 60,
    ) -> ShadowRunResult:
        """Run a command in the branch directory."""
        branch_root = self._get_branch_root(branch_id)
        try:
            proc = subprocess.run(
                command,
                cwd=str(branch_root),
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
            )
            result = ShadowRunResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired as e:
            result = ShadowRunResult(
                returncode=-1,
                stdout=e.stdout or "",
                stderr=e.stderr or "",
                timed_out=True,
            )
        self._record_event(
            branch_id,
            "run",
            json.dumps({
                "command": command,
                "returncode": result.returncode,
                "timed_out": result.timed_out,
            }),
        )
        return result

    def verify(
        self,
        branch_id: str,
        command: list[str],
        timeout: int = 60,
    ) -> ShadowRunResult:
        """Run a verification command in the branch. Records pass/fail."""
        branch_root = self._get_branch_root(branch_id)
        try:
            proc = subprocess.run(
                command,
                cwd=str(branch_root),
                capture_output=True,
                text=True,
                timeout=timeout,
                shell=False,
            )
            result = ShadowRunResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
            )
        except subprocess.TimeoutExpired as e:
            result = ShadowRunResult(
                returncode=-1,
                stdout=e.stdout or "",
                stderr=e.stderr or "",
                timed_out=True,
            )
        passed = result.returncode == 0 and not result.timed_out
        self._latest_verify_passed[branch_id] = passed
        self._record_event(
            branch_id,
            "verify",
            json.dumps({
                "command": command,
                "returncode": result.returncode,
                "passed": passed,
            }),
        )
        return result

    def commit(self, branch_id: str, destination_dir: str | Path) -> None:
        """
        Commit branch contents to destination_dir.
        Raises ValueError if latest verify did not pass.
        """
        if not self._latest_verify_passed.get(branch_id, False):
            raise ValueError(
                f"Cannot commit branch '{branch_id}': latest verify did not pass"
            )
        branch_root = self._get_branch_root(branch_id)
        dest = Path(destination_dir).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        for item in branch_root.iterdir():
            dest_item = dest / item.name
            if item.is_dir():
                if dest_item.exists():
                    shutil.rmtree(dest_item)
                shutil.copytree(item, dest_item)
            else:
                shutil.copy2(item, dest_item)
        self._record_event(branch_id, "commit", f"Committed to {dest}")

    def abort(self, branch_id: str) -> None:
        """Abort a branch, removing its directory and cleaning up."""
        if branch_id not in self._branches:
            raise KeyError(f"Branch '{branch_id}' not found")
        branch_root = Path(self._branches[branch_id].root)
        if branch_root.exists():
            shutil.rmtree(branch_root)
        self._record_event(branch_id, "abort", "Branch aborted and removed")
        del self._branches[branch_id]
        self._latest_verify_passed.pop(branch_id, None)

    def events(self, branch_id: str) -> list[BranchEvent]:
        """Return all events for a given branch."""
        return [e for e in self._events if e.branch_id == branch_id]

    def _record_event(
        self,
        branch_id: str,
        event_type: str,
        details: str,
    ) -> None:
        event = BranchEvent(
            event_id=_generate_id(),
            branch_id=branch_id,
            event_type=event_type,
            details=details,
            created_at=_now_iso(),
        )
        self._events.append(event)
