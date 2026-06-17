"""
Tests for the unified AI-native CLI entrypoint.
"""

from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.cli import main


def _run_main(argv: list[str]) -> tuple[int, str]:
    """Run main with given argv and capture stdout."""
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        exit_code = main(argv)
        output = sys.stdout.getvalue()
    finally:
        sys.stdout = old_stdout
    return exit_code, output


def test_doctor(tmp_path: Path) -> None:
    """Test doctor command."""
    exit_code, output = _run_main(["doctor", "--root", str(tmp_path)])
    assert exit_code == 0
    result = json.loads(output)
    assert "root" in result
    assert "checks" in result
    assert "data_dir" in result["checks"]
    assert "python" in result["checks"]
    assert "namespace" in result["checks"]
    assert "ledger" in result["checks"]


def test_doctor_default_root(tmp_path: Path) -> None:
    """Test doctor command with default root."""
    # Change to tmp_path so default root is inside it
    old_cwd = Path.cwd()
    try:
        Path.chdir(tmp_path)
        exit_code, output = _run_main(["doctor"])
        assert exit_code == 0
        result = json.loads(output)
        assert result["root"] == str((tmp_path / "aid_data").resolve())
    finally:
        Path.chdir(old_cwd)


def test_demo_list() -> None:
    """Test demo list command."""
    exit_code, output = _run_main(["demo", "list"])
    assert exit_code == 0
    result = json.loads(output)
    assert "demos" in result
    assert "count" in result
    assert result["count"] > 0
    # Check that some expected demos are present
    demo_names = {d["name"] for d in result["demos"]}
    assert "intent_cell" in demo_names
    assert "state_capsule" in demo_names
    assert "daemon" in demo_names


def test_scorecard() -> None:
    """Test scorecard command."""
    exit_code, output = _run_main(["scorecard"])
    assert exit_code == 0
    result = json.loads(output)
    assert "modules" in result
    assert "summary" in result
    assert result["summary"]["total"] > 0
    # At least some modules should be available
    assert result["summary"]["available"] > 0


def test_scorecard_json_flag() -> None:
    """Test scorecard command with --json flag."""
    exit_code, output = _run_main(["scorecard", "--json"])
    assert exit_code == 0
    result = json.loads(output)
    assert "modules" in result
    assert "summary" in result


def test_governance_forwards_to_governance_cli(tmp_path: Path) -> None:
    """Test governance command forwards to governance_cli.main."""
    # Use init command which is simple
    exit_code, output = _run_main(
        ["governance", "init", "--root", str(tmp_path / "gov_test")]
    )
    assert exit_code == 0
    result = json.loads(output)
    assert result.get("status") == "ok"
    assert "root" in result


def test_governance_unknown_command(tmp_path: Path) -> None:
    """Test governance command with unknown subcommand."""
    exit_code, output = _run_main(
        ["governance", "nonexistent", "--root", str(tmp_path)]
    )
    assert exit_code == 1
    result = json.loads(output)
    assert "error" in result


def test_unknown_command() -> None:
    """Test unknown top-level command."""
    exit_code, output = _run_main(["unknown_command"])
    assert exit_code == 1
    result = json.loads(output)
    assert "error" in result


def test_demo_unknown_subcommand() -> None:
    """Test demo with unknown subcommand."""
    exit_code, output = _run_main(["demo", "unknown"])
    assert exit_code == 1
    result = json.loads(output)
    assert "error" in result


def test_main_no_args() -> None:
    """Test main with no arguments (should fail)."""
    exit_code, output = _run_main([])
    assert exit_code == 2  # argparse error
    # Output should be empty or contain usage info
    assert "usage:" in output.lower() or output == ""


def test_doctor_checks_structure(tmp_path: Path) -> None:
    """Test that doctor checks have expected structure."""
    exit_code, output = _run_main(["doctor", "--root", str(tmp_path)])
    assert exit_code == 0
    result = json.loads(output)

    # Check data_dir check
    data_dir_check = result["checks"]["data_dir"]
    assert "exists" in data_dir_check
    assert "path" in data_dir_check

    # Check python check
    python_check = result["checks"]["python"]
    assert "version" in python_check
    assert "executable" in python_check

    # Check namespace check
    ns_check = result["checks"]["namespace"]
    assert "ok" in ns_check

    # Check ledger check
    ledger_check = result["checks"]["ledger"]
    assert "ok" in ledger_check


def test_scorecard_summary(tmp_path: Path) -> None:
    """Test scorecard summary fields."""
    exit_code, output = _run_main(["scorecard"])
    assert exit_code == 0
    result = json.loads(output)
    summary = result["summary"]
    assert "available" in summary
    assert "total" in summary
    assert "percentage" in summary
    assert summary["total"] > 0
    assert 0 <= summary["percentage"] <= 100
