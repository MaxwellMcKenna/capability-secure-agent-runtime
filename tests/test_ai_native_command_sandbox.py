"""
Tests for the capability-gated command sandbox wrapper.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.command_sandbox import (
    CommandSandbox,
    CommandPolicy,
    CommandResult,
    DEFAULT_BLOCKED_COMMANDS,
)


class TestCommandResult:
    """Test CommandResult dataclass."""

    def test_defaults(self) -> None:
        result = CommandResult(returncode=0, stdout="hello", stderr="")
        assert result.returncode == 0
        assert result.stdout == "hello"
        assert result.stderr == ""
        assert result.timed_out is False
        assert result.blocked is False
        assert result.reason == ""

    def test_frozen(self) -> None:
        result = CommandResult(returncode=0, stdout="", stderr="")
        with pytest.raises(AttributeError):
            result.returncode = 1  # type: ignore


class TestCommandPolicy:
    """Test CommandPolicy dataclass."""

    def test_defaults(self) -> None:
        policy = CommandPolicy()
        assert policy.shell is False
        assert DEFAULT_BLOCKED_COMMANDS.issubset(policy.blocked_commands)
        assert "rm" in policy.blocked_commands
        assert "shutdown" in policy.blocked_commands
        assert "reboot" in policy.blocked_commands
        assert "curl" in policy.blocked_commands
        assert "wget" in policy.blocked_commands
        assert policy.timeout_seconds == 60.0
        assert policy.env_allowlist == frozenset()
        assert policy.env_overrides == {}
        assert policy.allowed_actions == frozenset({"execute"})

    def test_custom_blocked(self) -> None:
        policy = CommandPolicy(blocked_commands=frozenset({"dangerous_cmd"}))
        assert "dangerous_cmd" in policy.blocked_commands
        assert "rm" not in policy.blocked_commands


class TestCommandSandbox:
    """Test CommandSandbox execution and policy enforcement."""

    def test_allowed_echo(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.run(["echo", "hello world"])
        assert result.returncode == 0
        assert "hello world" in result.stdout
        assert result.blocked is False
        assert result.timed_out is False

    def test_allowed_python(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.run([sys.executable, "-c", "print('hello from python')"])
        assert result.returncode == 0
        assert "hello from python" in result.stdout
        assert result.blocked is False

    def test_blocked_rm(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.run(["rm", "-rf", "/tmp/test"])
        assert result.blocked is True
        assert "rm" in result.reason
        assert result.returncode == -1

    def test_blocked_shutdown(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.run(["shutdown", "-h", "now"])
        assert result.blocked is True
        assert "shutdown" in result.reason

    def test_blocked_reboot(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.run(["reboot"])
        assert result.blocked is True
        assert "reboot" in result.reason

    def test_blocked_curl(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.run(["curl", "http://example.com"])
        assert result.blocked is True
        assert "curl" in result.reason

    def test_blocked_wget(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.run(["wget", "http://example.com"])
        assert result.blocked is True
        assert "wget" in result.reason

    def test_timeout(self) -> None:
        sandbox = CommandSandbox(CommandPolicy(timeout_seconds=0.1))
        result = sandbox.run([sys.executable, "-c", "import time; time.sleep(10)"])
        assert result.timed_out is True
        assert result.returncode != 0  # killed

    def test_timeout_override(self) -> None:
        sandbox = CommandSandbox(CommandPolicy(timeout_seconds=10.0))
        result = sandbox.run(
            [sys.executable, "-c", "import time; time.sleep(0.1)"],
            timeout=0.05,
        )
        assert result.timed_out is True

    def test_no_timeout(self) -> None:
        sandbox = CommandSandbox(CommandPolicy(timeout_seconds=None))
        result = sandbox.run(["echo", "no timeout"])
        assert result.returncode == 0
        assert result.timed_out is False

    def test_env_allowlist(self) -> None:
        # Set a test env var
        os.environ["SANDBOX_TEST_VAR"] = "test_value"
        os.environ["SANDBOX_OTHER_VAR"] = "other_value"

        policy = CommandPolicy(
            env_allowlist=frozenset({"SANDBOX_TEST_VAR"}),
        )
        sandbox = CommandSandbox(policy)
        result = sandbox.run([
            sys.executable, "-c",
            "import os; print(os.environ.get('SANDBOX_TEST_VAR', 'missing')); print(os.environ.get('SANDBOX_OTHER_VAR', 'missing'))",
        ])
        assert result.returncode == 0
        lines = result.stdout.strip().splitlines()
        assert "test_value" in lines[0]
        assert "missing" in lines[1]  # SANDBOX_OTHER_VAR should not be present

    def test_env_overrides(self) -> None:
        policy = CommandPolicy(
            env_overrides={"CUSTOM_PATH": "/custom/path"},
        )
        sandbox = CommandSandbox(policy)
        result = sandbox.run([
            sys.executable, "-c",
            "import os; print(os.environ.get('CUSTOM_PATH', 'missing'))",
        ])
        assert result.returncode == 0
        assert "/custom/path" in result.stdout

    def test_working_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            policy = CommandPolicy(working_dir=tmpdir)
            sandbox = CommandSandbox(policy)
            result = sandbox.run([
                sys.executable, "-c",
                "import os; print(os.getcwd())",
            ])
            assert result.returncode == 0
            assert tmpdir in result.stdout

    def test_check_allowed(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.check(["echo", "test"])
        assert result.blocked is False
        assert result.reason == "allowed"

    def test_check_blocked(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.check(["rm", "file"])
        assert result.blocked is True
        assert "rm" in result.reason

    def test_command_not_found(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.run(["nonexistent_command_xyz123"])
        assert result.returncode == -1
        assert "not found" in result.reason

    def test_empty_argv(self) -> None:
        sandbox = CommandSandbox()
        result = sandbox.run([])
        assert result.blocked is True
        assert "empty" in result.reason

    def test_custom_blocked_commands(self) -> None:
        policy = CommandPolicy(blocked_commands=frozenset({"myblockedcmd"}))
        sandbox = CommandSandbox(policy)
        result = sandbox.run(["myblockedcmd", "arg"])
        assert result.blocked is True
        assert "myblockedcmd" in result.reason

        # rm should now be allowed
        result2 = sandbox.run(["rm", "file"])
        assert result2.blocked is False

    def test_shell_false_by_default(self) -> None:
        sandbox = CommandSandbox()
        # shell=False means we need full path for some commands
        result = sandbox.run(["echo", "test"])
        assert result.returncode == 0

    def test_policy_property(self) -> None:
        policy = CommandPolicy(timeout_seconds=30.0)
        sandbox = CommandSandbox(policy)
        assert sandbox.policy is policy
        assert sandbox.policy.timeout_seconds == 30.0
