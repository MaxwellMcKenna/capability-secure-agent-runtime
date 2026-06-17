#!/usr/bin/env python3
"""
DS-040: Oldworld adapter demo.

Demonstrates converting old-world resources (filesystem, git, device)
into AI-native affordances and state using StateCapsule.

Creates temp files and a temp git repo (if git available), then uses:
- OldworldFilesystem adapter
- OldworldGit adapter
- DeviceBus snapshot
- CommandSandbox

Prints PASS lines and a summary.
"""

import os
import sys
import tempfile
import shutil
import subprocess
import textwrap

# Ensure the package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from agent_environment_lab.ai_native.state_capsule import StateCapsule
from agent_environment_lab.ai_native.oldworld_filesystem import OldworldFilesystem
from agent_environment_lab.ai_native.oldworld_git import OldworldGit
from agent_environment_lab.ai_native.device_bus import snapshot_resources
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy


def _add_artifact(
    capsule: StateCapsule,
    key: str,
    value: str,
    media_type: str,
    provenance: str,
) -> None:
    capsule.artifacts[key] = {
        "value": value,
        "media_type": media_type,
        "provenance": provenance,
    }


def _check_git_available() -> bool:
    """Return True if git is available on PATH."""
    try:
        subprocess.run(["git", "--version"], capture_output=True, check=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def _create_temp_git_repo(tmpdir: str) -> str:
    """Create a temporary git repo with some files and commits.

    Returns the path to the repo.
    """
    repo_dir = os.path.join(tmpdir, "demo_repo")
    os.makedirs(repo_dir, exist_ok=True)

    # Init repo
    subprocess.run(["git", "init"], cwd=repo_dir, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.email", "demo@test.local"], cwd=repo_dir, capture_output=True, check=True)
    subprocess.run(["git", "config", "user.name", "Demo User"], cwd=repo_dir, capture_output=True, check=True)

    # Create initial file and commit
    readme_path = os.path.join(repo_dir, "README.md")
    with open(readme_path, "w") as f:
        f.write("# Demo Repo\n\nThis is a demo repository for DS-040.\n")
    subprocess.run(["git", "add", "README.md"], cwd=repo_dir, capture_output=True, check=True)
    subprocess.run(["git", "commit", "-m", "Initial commit: add README.md"], cwd=repo_dir, capture_output=True, check=True)

    # Create a second file and commit
    code_path = os.path.join(repo_dir, "hello.py")
    with open(code_path, "w") as f:
        f.write('print("Hello from oldworld demo!")\n')
    subprocess.run(["git", "add", "hello.py"], cwd=repo_dir, capture_output=True, check=True)
    subprocess.run(["git", "commit", "-m", "Add hello.py"], cwd=repo_dir, capture_output=True, check=True)

    # Create an untracked file
    untracked_path = os.path.join(repo_dir, "untracked.txt")
    with open(untracked_path, "w") as f:
        f.write("This file is untracked.\n")

    return repo_dir


def _create_temp_files(tmpdir: str) -> str:
    """Create a temp directory with sample files.

    Returns the path to the directory.
    """
    data_dir = os.path.join(tmpdir, "demo_data")
    os.makedirs(data_dir, exist_ok=True)

    # Create a text file
    with open(os.path.join(data_dir, "notes.txt"), "w") as f:
        f.write("Oldworld notes for AI-native conversion.\n")

    # Create a subdirectory with a file
    sub_dir = os.path.join(data_dir, "sub")
    os.makedirs(sub_dir, exist_ok=True)
    with open(os.path.join(sub_dir, "config.json"), "w") as f:
        f.write('{"version": 1, "purpose": "demo"}\n')

    return data_dir


def main() -> int:
    """Run the oldworld adapter demo.

    Returns 0 on success, 1 on failure.
    """
    passed = 0
    failed = 0
    summary_lines: list[str] = []

    print("=" * 60)
    print("DS-040: Oldworld Adapter Demo")
    print("=" * 60)

    # Create temp workspace
    tmpdir = tempfile.mkdtemp(prefix="ds040_demo_")
    print(f"\n[INFO] Temp workspace: {tmpdir}")

    try:
        # --- Part 1: Filesystem Adapter ---
        print("\n--- Part 1: OldworldFilesystem Adapter ---")
        data_dir = _create_temp_files(tmpdir)
        fs_adapter = OldworldFilesystem(data_dir)

        # Scan files
        scan_result = fs_adapter.scan("**/*")
        print(f"  Scanned {scan_result.total} files/dirs")
        if scan_result.total >= 2:
            print("  PASS: Found expected files")
            passed += 1
            summary_lines.append("Filesystem scan: PASS")
        else:
            print("  FAIL: Expected at least 2 entries")
            failed += 1
            summary_lines.append("Filesystem scan: FAIL")

        # Read a file
        try:
            content = fs_adapter.read_text("notes.txt")
            if "Oldworld notes" in content:
                print("  PASS: Read notes.txt successfully")
                passed += 1
                summary_lines.append("Filesystem read: PASS")
            else:
                print("  FAIL: notes.txt content mismatch")
                failed += 1
                summary_lines.append("Filesystem read: FAIL")
        except Exception as e:
            print(f"  FAIL: Could not read notes.txt: {e}")
            failed += 1
            summary_lines.append("Filesystem read: FAIL")

        # Hash a file
        try:
            file_hash = fs_adapter.hash_file("sub/config.json")
            if len(file_hash) == 64:
                print(f"  PASS: Hash computed ({file_hash[:16]}...)")
                passed += 1
                summary_lines.append("Filesystem hash: PASS")
            else:
                print("  FAIL: Unexpected hash length")
                failed += 1
                summary_lines.append("Filesystem hash: FAIL")
        except Exception as e:
            print(f"  FAIL: Could not hash file: {e}")
            failed += 1
            summary_lines.append("Filesystem hash: FAIL")

        # Artifact dict
        try:
            artifact = fs_adapter.to_artifact_dict("notes.txt")
            if "value" in artifact and "media_type" in artifact:
                print("  PASS: Artifact dict created")
                passed += 1
                summary_lines.append("Filesystem artifact: PASS")
            else:
                print("  FAIL: Artifact dict missing keys")
                failed += 1
                summary_lines.append("Filesystem artifact: FAIL")
        except Exception as e:
            print(f"  FAIL: Could not create artifact: {e}")
            failed += 1
            summary_lines.append("Filesystem artifact: FAIL")

        # --- Part 2: Git Adapter ---
        print("\n--- Part 2: OldworldGit Adapter ---")
        git_available = _check_git_available()
        if git_available:
            repo_dir = _create_temp_git_repo(tmpdir)
            git_adapter = OldworldGit(repo_dir)

            # Check repo
            if git_adapter.is_repo():
                print("  PASS: Valid git repo detected")
                passed += 1
                summary_lines.append("Git repo check: PASS")
            else:
                print("  FAIL: Repo not detected")
                failed += 1
                summary_lines.append("Git repo check: FAIL")

            # Status
            status = git_adapter.status()
            if len(status.untracked) > 0:
                print(f"  PASS: Status shows {len(status.untracked)} untracked file(s)")
                passed += 1
                summary_lines.append("Git status: PASS")
            else:
                print("  FAIL: Expected untracked files")
                failed += 1
                summary_lines.append("Git status: FAIL")

            # Diff stat
            diff = git_adapter.diff_stat()
            if diff.files_changed >= 0:
                print(f"  PASS: Diff stat computed ({diff.files_changed} files changed)")
                passed += 1
                summary_lines.append("Git diff stat: PASS")
            else:
                print("  FAIL: Diff stat failed")
                failed += 1
                summary_lines.append("Git diff stat: FAIL")

            # Log
            log_entries = git_adapter.log(limit=5)
            if len(log_entries) >= 2:
                print(f"  PASS: Log has {len(log_entries)} entries")
                passed += 1
                summary_lines.append("Git log: PASS")
            else:
                print("  FAIL: Expected at least 2 log entries")
                failed += 1
                summary_lines.append("Git log: FAIL")

            # Current branch
            branch = git_adapter.current_branch()
            if branch:
                print(f"  PASS: Current branch is '{branch}'")
                passed += 1
                summary_lines.append("Git branch: PASS")
            else:
                print("  FAIL: Could not determine branch")
                failed += 1
                summary_lines.append("Git branch: FAIL")

            # Read-only guard
            try:
                git_adapter.run_readonly(["commit", "-m", "test"])
                print("  FAIL: Mutating command was not rejected")
                failed += 1
                summary_lines.append("Git read-only guard: FAIL")
            except ValueError:
                print("  PASS: Mutating command correctly rejected")
                passed += 1
                summary_lines.append("Git read-only guard: PASS")
        else:
            print("  SKIP: Git not available")
            summary_lines.append("Git tests: SKIPPED (no git)")

        # --- Part 3: Device Bus ---
        print("\n--- Part 3: Device Bus Snapshot ---")
        try:
            snapshot = snapshot_resources()
            if snapshot.cpu_count > 0:
                print(f"  PASS: CPU count = {snapshot.cpu_count}")
                passed += 1
                summary_lines.append("Device CPU: PASS")
            else:
                print("  FAIL: CPU count is 0")
                failed += 1
                summary_lines.append("Device CPU: FAIL")

            if snapshot.hostname:
                print(f"  PASS: Hostname = {snapshot.hostname}")
                passed += 1
                summary_lines.append("Device hostname: PASS")
            else:
                print("  FAIL: No hostname")
                failed += 1
                summary_lines.append("Device hostname: FAIL")

            if len(snapshot.affordances) >= 3:
                print(f"  PASS: {len(snapshot.affordances)} affordances discovered")
                passed += 1
                summary_lines.append("Device affordances: PASS")
            else:
                print("  FAIL: Expected at least 3 affordances")
                failed += 1
                summary_lines.append("Device affordances: FAIL")
        except Exception as e:
            print(f"  FAIL: Device snapshot error: {e}")
            failed += 1
            summary_lines.append("Device snapshot: FAIL")

        # --- Part 4: Command Sandbox ---
        print("\n--- Part 4: CommandSandbox ---")
        sandbox = CommandSandbox()
        result = sandbox.run(["echo", "hello from sandbox"])
        if result.returncode == 0 and "hello from sandbox" in result.stdout:
            print("  PASS: Command executed successfully")
            passed += 1
            summary_lines.append("Sandbox execute: PASS")
        else:
            print(f"  FAIL: Command failed (rc={result.returncode})")
            failed += 1
            summary_lines.append("Sandbox execute: FAIL")

        # Blocked command
        result_blocked = sandbox.run(["rm", "test.txt"])
        if result_blocked.blocked:
            print("  PASS: Blocked command correctly rejected")
            passed += 1
            summary_lines.append("Sandbox block: PASS")
        else:
            print("  FAIL: Blocked command was not rejected")
            failed += 1
            summary_lines.append("Sandbox block: FAIL")

        # --- Part 5: StateCapsule with scanned artifacts ---
        print("\n--- Part 5: StateCapsule with Artifacts ---")
        capsule = StateCapsule(
            capsule_id="demo-capsule-001",
            owner="oldworld-demo",
            title="Oldworld Demo Artifacts",
        )

        # Add filesystem artifacts
        try:
            artifact_dict = fs_adapter.to_artifact_dict("notes.txt")
            _add_artifact(
                capsule,
                key="notes.txt",
                value=artifact_dict["value"],
                media_type=artifact_dict["media_type"],
                provenance="filesystem:demo_data/notes.txt",
            )
            print("  PASS: Added filesystem artifact to capsule")
            passed += 1
            summary_lines.append("Capsule filesystem artifact: PASS")
        except Exception as e:
            print(f"  FAIL: Could not add filesystem artifact: {e}")
            failed += 1
            summary_lines.append("Capsule filesystem artifact: FAIL")

        # Add device snapshot as artifact
        try:
            snapshot = snapshot_resources()
            import json
            snapshot_json = json.dumps({
                "cpu_count": snapshot.cpu_count,
                "hostname": snapshot.hostname,
                "platform": snapshot.platform_info,
                "affordances": [a.name for a in snapshot.affordances],
            })
            _add_artifact(
                capsule,
                key="device_snapshot",
                value=snapshot_json,
                media_type="application/json",
                provenance="device_bus:snapshot_resources",
            )
            print("  PASS: Added device snapshot artifact to capsule")
            passed += 1
            summary_lines.append("Capsule device artifact: PASS")
        except Exception as e:
            print(f"  FAIL: Could not add device artifact: {e}")
            failed += 1
            summary_lines.append("Capsule device artifact: FAIL")

        # Verify capsule contents
        artifacts = capsule.artifacts
        if len(artifacts) >= 2:
            print(f"  PASS: Capsule contains {len(artifacts)} artifacts")
            passed += 1
            summary_lines.append("Capsule contents: PASS")
        else:
            print(f"  FAIL: Expected at least 2 artifacts, got {len(artifacts)}")
            failed += 1
            summary_lines.append("Capsule contents: FAIL")

        # --- Summary ---
        print("\n" + "=" * 60)
        print("SUMMARY")
        print("=" * 60)
        for line in summary_lines:
            print(f"  {line}")
        print(f"\n  Total: {passed} passed, {failed} failed")
        if failed == 0:
            print("  RESULT: ALL PASSED")
        else:
            print("  RESULT: SOME FAILED")

    finally:
        # Cleanup temp workspace
        shutil.rmtree(tmpdir, ignore_errors=True)
        print(f"\n[INFO] Cleaned up temp workspace: {tmpdir}")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
