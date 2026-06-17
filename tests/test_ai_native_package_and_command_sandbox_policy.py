"""
Tests for package_and_command_sandbox_policy module.
"""

import os
import sys
import pytest
from agent_environment_lab.ai_native.package_and_command_sandbox_policy import (
    PackageAndCommandSandboxPolicy,
    PackageManagerPolicy,
)
from agent_environment_lab.ai_native.command_sandbox import (
    CommandSandbox,
    CommandPolicy,
    DEFAULT_BLOCKED_COMMANDS,
)


class TestPackageAndCommandSandboxPolicy:
    """Tests for the central policy object."""

    def test_is_command_allowed_when_allowed_set(self):
        policy = PackageAndCommandSandboxPolicy(
            allowed_commands=frozenset({"echo", "ls"})
        )
        assert policy.is_command_allowed("echo") is True
        assert policy.is_command_allowed("ls") is True
        assert policy.is_command_allowed("rm") is False
        assert policy.is_command_allowed("pip") is False

    def test_is_command_allowed_without_allowed_set(self):
        policy = PackageAndCommandSandboxPolicy(
            denied_commands=frozenset({"rm", "shutdown"})
        )
        assert policy.is_command_allowed("echo") is True
        assert policy.is_command_allowed("rm") is False
        assert policy.is_command_allowed("shutdown") is False

    def test_default_denied_commands(self):
        policy = PackageAndCommandSandboxPolicy()
        for cmd in DEFAULT_BLOCKED_COMMANDS:
            assert policy.is_command_allowed(cmd) is False
        assert policy.is_command_allowed("echo") is True

    def test_environment_params(self):
        policy = PackageAndCommandSandboxPolicy(
            env_allowlist=frozenset({"PATH", "HOME"}),
            env_overrides={"MY_VAR": "val"},
        )
        allowlist, overrides = policy.get_environment_params()
        assert allowlist == frozenset({"PATH", "HOME"})
        assert overrides == {"MY_VAR": "val"}

    def test_to_command_policy_basic(self):
        policy = PackageAndCommandSandboxPolicy(
            denied_commands=frozenset({"badcmd"}),
            env_allowlist=frozenset({"PATH"}),
            env_overrides={"KEY": "val"},
            default_timeout_seconds=30.0,
        )
        cp = policy.to_command_policy(working_dir="/tmp")
        assert cp.working_dir == "/tmp"
        assert not cp.shell
        assert cp.blocked_commands == frozenset({"badcmd"})
        assert cp.timeout_seconds == 30.0
        assert cp.env_allowlist == frozenset({"PATH"})
        assert cp.env_overrides == {"KEY": "val"}

    def test_to_command_policy_with_allowed_commands(self):
        # When allowed_commands is set, the CommandPolicy derived will still have
        # denied_commands as blocked; callers should combine with is_command_allowed.
        policy = PackageAndCommandSandboxPolicy(
            allowed_commands=frozenset({"ls"}),
            denied_commands=frozenset({"rm"})
        )
        cp = policy.to_command_policy()
        assert cp.blocked_commands == frozenset({"rm"})

    def test_default_policy(self):
        dp = PackageAndCommandSandboxPolicy.default_policy()
        # Should deny dangerous commands
        assert dp.is_command_allowed("rm") is False
        # Should allow common commands
        assert dp.is_command_allowed("echo") is True
        # Should have package manager policies
        assert "pip" in dp.package_manager_policies
        assert "npm" in dp.package_manager_policies
        pip_policy = dp.package_manager_policies["pip"]
        assert pip_policy.allow_install is True
        assert pip_policy.allow_remove is False
        # Network hosts
        assert "pypi.org" in dp.network_allowed_hosts

    def test_package_manager_command_install_allowed(self):
        pip_policy = PackageManagerPolicy(
            manager_name="pip",
            allow_install=True,
            allow_update=False,
            allow_remove=False,
        )
        policy = PackageAndCommandSandboxPolicy(
            package_manager_policies={"pip": pip_policy}
        )
        allowed, reason = policy.is_package_manager_command_allowed(
            "pip", ["install", "requests"]
        )
        assert allowed is True
        assert "operation allowed" in reason

    def test_package_manager_command_install_denied(self):
        pip_policy = PackageManagerPolicy(
            manager_name="pip",
            allow_install=False,
            allow_update=False,
            allow_remove=False,
        )
        policy = PackageAndCommandSandboxPolicy(
            package_manager_policies={"pip": pip_policy}
        )
        allowed, reason = policy.is_package_manager_command_allowed(
            "pip", ["install", "requests"]
        )
        assert allowed is False
        assert "install operation not allowed" in reason

    def test_package_manager_command_update_allowed(self):
        pip_policy = PackageManagerPolicy(
            manager_name="pip",
            allow_update=True,
            allow_install=False,
            allow_remove=False,
        )
        policy = PackageAndCommandSandboxPolicy(
            package_manager_policies={"pip": pip_policy}
        )
        allowed, reason = policy.is_package_manager_command_allowed(
            "pip", ["update"]
        )
        assert allowed is True

    def test_package_manager_command_remove_denied(self):
        pip_policy = PackageManagerPolicy(
            manager_name="pip",
            allow_remove=False,
        )
        policy = PackageAndCommandSandboxPolicy(
            package_manager_policies={"pip": pip_policy}
        )
        allowed, reason = policy.is_package_manager_command_allowed(
            "pip", ["uninstall", "requests"]
        )
        assert allowed is False
        assert "remove operation not allowed" in reason

    def test_package_manager_no_policy_falls_back_to_command_allowed(self):
        policy = PackageAndCommandSandboxPolicy()
        # pip not in denied_commands, so allowed
        allowed, _ = policy.is_package_manager_command_allowed("pip", ["install", "x"])
        assert allowed is True

    def test_package_manager_no_policy_and_command_denied(self):
        policy = PackageAndCommandSandboxPolicy(denied_commands=frozenset({"pip"}))
        allowed, reason = policy.is_package_manager_command_allowed("pip", ["install", "x"])
        assert allowed is False
        assert "command 'pip' is denied" in reason

    def test_package_manager_argument_allowlist(self):
        pip_policy = PackageManagerPolicy(
            manager_name="pip",
            allow_install=True,
            allowed_args=frozenset({"-r", "--upgrade"}),
        )
        policy = PackageAndCommandSandboxPolicy(
            package_manager_policies={"pip": pip_policy}
        )
        # All args allowed beyond operation
        allowed, reason = policy.is_package_manager_command_allowed(
            "pip", ["install", "-r", "requirements.txt"]
        )
        assert allowed is True

        # Disallowed argument
        allowed, reason = policy.is_package_manager_command_allowed(
            "pip", ["install", "--user", "requests"]
        )
        assert allowed is False
        assert "arguments not allowed" in reason
        assert "--user" in reason

    def test_network_host_for_package_manager(self):
        pip_policy = PackageManagerPolicy(
            manager_name="pip",
            network_hosts=frozenset({"pypi.org"}),
        )
        policy = PackageAndCommandSandboxPolicy(
            package_manager_policies={"pip": pip_policy},
            network_allowed_hosts=frozenset({"other.org"}),
        )
        # pip uses its own hosts
        assert policy.is_network_host_allowed_for_package_manager("pip", "pypi.org") is True
        assert policy.is_network_host_allowed_for_package_manager("pip", "bad.org") is False

    def test_network_host_fallback_to_global(self):
        policy = PackageAndCommandSandboxPolicy(
            package_manager_policies={},  # no specific policy
            network_allowed_hosts=frozenset({"pypi.org"}),
        )
        # For unknown package manager, fall back to global hosts
        assert policy.is_network_host_allowed_for_package_manager("pip", "pypi.org") is True
        assert policy.is_network_host_allowed_for_package_manager("pip", "evil.com") is False

    def test_network_host_no_policy_no_global_denied(self):
        policy = PackageAndCommandSandboxPolicy()
        assert policy.is_network_host_allowed_for_package_manager("pip", "anyhost") is False

    def test_require_grant_flag(self):
        policy = PackageAndCommandSandboxPolicy(require_grant=True)
        assert policy.require_grant is True

    def test_immutability(self):
        policy = PackageAndCommandSandboxPolicy()
        with pytest.raises(AttributeError):
            policy.denied_commands = frozenset()  # type: ignore


class TestIntegrationWithCommandSandbox:
    """Verify that policy can be used with existing CommandSandbox."""

    def test_basic_command_blocked_by_policy(self):
        policy = PackageAndCommandSandboxPolicy(
            denied_commands=frozenset({"shutdown", "reboot"})
        )
        cmd_policy = policy.to_command_policy()
        sandbox = CommandSandbox(policy=cmd_policy)
        result = sandbox.check(["shutdown", "-h", "now"])
        assert result.blocked is True
        assert "blocked" in result.reason

    def test_allowed_command_runs(self):
        policy = PackageAndCommandSandboxPolicy()
        cmd_policy = policy.to_command_policy()
        sandbox = CommandSandbox(policy=cmd_policy)
        result = sandbox.run(["echo", "hello"])
        assert result.blocked is False
        assert result.stdout.strip() == "hello"

    def test_environment_allowlist_propagation(self):
        # Set custom env vars to test
        os.environ["TEST_VAR"] = "test_value"
        try:
            policy = PackageAndCommandSandboxPolicy(
                env_allowlist=frozenset({"TEST_VAR"}),
                env_overrides={"OVERRIDE": "override_val"},
            )
            cmd_policy = policy.to_command_policy()
            sandbox = CommandSandbox(policy=cmd_policy)
            result = sandbox.run(
                [sys.executable, "-c", "import os; print(os.environ.get('TEST_VAR', 'MISSING'), os.environ.get('OVERRIDE', 'MISSING'))"]
            )
            stdout = result.stdout.strip()
            assert "test_value" in stdout
            assert "override_val" in stdout
        finally:
            del os.environ["TEST_VAR"]
