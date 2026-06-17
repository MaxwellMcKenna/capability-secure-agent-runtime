"""
Tests for the governance CLI.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path

from agent_environment_lab.ai_native.governance_cli import main


def _run_cli(argv: list[str]) -> dict:
    """Run the CLI with given argv and return parsed JSON output."""
    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        exit_code = main(argv)
        output = sys.stdout.getvalue()
    finally:
        sys.stdout = old_stdout

    assert exit_code == 0, f"CLI failed with exit code {exit_code}. Output: {output}"
    return json.loads(output)


class TestGovernanceCLI(unittest.TestCase):
    def test_init_and_status(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Init
            result = _run_cli(["init", "--root", tmpdir])
            assert result["status"] == "ok"
            assert result["root"] == str(Path(tmpdir).resolve())

            # Status
            result = _run_cli(["status", "--root", tmpdir])
            assert result["started"] is True
            assert "stores" in result

    def test_intent_create_and_list(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create intent
            result = _run_cli([
                "intent", "create",
                "--root", tmpdir,
                "--owner", "test_owner",
                "--goal", "test goal",
                "--budget", "50.0",
            ])
            assert result["owner"] == "test_owner"
            assert result["goal"] == "test goal"
            assert result["budget"] == 50.0
            intent_id = result["intent_id"]

            # List intents
            result = _run_cli(["intent", "list", "--root", tmpdir])
            assert result["count"] == 1
            assert result["intents"][0]["intent_id"] == intent_id

    def test_capsule_create(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create an intent first
            intent_result = _run_cli([
                "intent", "create",
                "--root", tmpdir,
                "--owner", "owner1",
                "--goal", "goal1",
            ])
            intent_id = intent_result["intent_id"]

            # Create capsule
            result = _run_cli([
                "capsule", "create",
                "--root", tmpdir,
                "--owner", "owner1",
                "--title", "test capsule",
                "--intent-id", intent_id,
            ])
            assert result["owner"] == "owner1"
            assert result["title"] == "test capsule"
            assert result["intent_id"] == intent_id

    def test_grant_issue(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create an intent first
            intent_result = _run_cli([
                "intent", "create",
                "--root", tmpdir,
                "--owner", "owner1",
                "--goal", "goal1",
            ])
            intent_id = intent_result["intent_id"]

            # Issue grant
            result = _run_cli([
                "grant", "issue",
                "--root", tmpdir,
                "--intent-id", intent_id,
                "--subject", "subject1",
                "--adapter", "test_adapter",
                "--action", "read",
            ])
            assert result["intent_id"] == intent_id
            assert result["subject"] == "subject1"
            assert result["adapter"] == "test_adapter"
            assert result["allowed_actions"] == ["read"]

    def test_affordances_discover(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            result = _run_cli([
                "affordances", "discover",
                "--root", tmpdir,
            ])
            assert "affordances" in result
            assert result["count"] >= 0

    def test_tick(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create an intent
            _run_cli([
                "intent", "create",
                "--root", tmpdir,
                "--owner", "owner1",
                "--goal", "goal1",
            ])

            # Tick
            result = _run_cli(["tick", "--root", tmpdir])
            assert result["active_intent_count"] == 1
            assert result["event_count"] >= 1

    def test_tick_with_intent_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create an intent
            intent_result = _run_cli([
                "intent", "create",
                "--root", tmpdir,
                "--owner", "owner1",
                "--goal", "goal1",
            ])
            intent_id = intent_result["intent_id"]

            # Tick with intent_id
            result = _run_cli([
                "tick",
                "--root", tmpdir,
                "--intent-id", intent_id,
            ])
            assert result["active_intent_count"] == 1
            assert result["intent"] is not None
            assert result["intent"]["intent_id"] == intent_id
