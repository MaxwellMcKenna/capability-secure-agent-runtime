"""
Tests for the service management module.

Covers:
- State machine transitions (success, denial/failure, edge cases)
- Unit file generation (launchd and systemd)
- ServiceManager lifecycle commands (via CommandSandbox)
- Capability gating
- Serialization round-trip
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pytest

from agent_environment_lab.ai_native.command_sandbox import (
    CommandSandbox,
    CommandPolicy,
    CommandResult,
)
from agent_environment_lab.ai_native.service_management import (
    # Constants
    SERVICE_MANAGEMENT_VERSION,
    VALID_SERVICE_STATES,
    VALID_LIFECYCLE_ACTIONS,
    SUPPORTED_MANAGERS,

    # Exceptions
    ServiceManagementError,
    UnknownServiceError,
    InvalidStateTransitionError,
    InvalidActionError,
    UnsupportedManagerError,
    CapabilityDeniedError,

    # State machine
    allowed_transition,
    valid_transition,

    # Dataclasses
    ServiceDefinition,
    ServiceState,
    LifecycleCommand,
    ServiceManagementPolicy,

    # Unit file generators
    generate_launchd_plist,
    generate_systemd_unit,
    generate_unit_file,

    # Service manager
    ServiceManager,

    # Example generators
    generate_example_launchd_plist,
    generate_example_systemd_unit,
)


# ======================================================================
# Helpers
# ======================================================================


class FakeCommandSandbox(CommandSandbox):
    """A CommandSandbox that records commands and returns fake results."""

    def __init__(
        self,
        *,
        fail_commands: Optional[set[str]] = None,
        block_commands: Optional[set[str]] = None,
    ) -> None:
        super().__init__(policy=CommandPolicy(blocked_commands=frozenset(block_commands or set())))
        self._fail_commands = fail_commands or set()
        self._block_commands = block_commands or set()
        self.executed_commands: List[Sequence[str]] = []

    def run(
        self,
        argv: Sequence[str],
        *,
        timeout: Optional[float] = None,
        grant_id: Optional[str] = None,
    ) -> CommandResult:
        self.executed_commands.append(list(argv))
        cmd_key = " ".join(argv)

        if cmd_key in self._block_commands:
            return CommandResult(
                returncode=-1,
                stdout="",
                stderr="",
                blocked=True,
                reason="blocked by test",
            )

        if cmd_key in self._fail_commands:
            return CommandResult(
                returncode=1,
                stdout="",
                stderr="command failed",
            )

        # Simulate success
        return CommandResult(
            returncode=0,
            stdout="active (running)",
            stderr="",
        )

    def check(self, argv: Sequence[str]) -> CommandResult:
        cmd_key = " ".join(argv)
        if cmd_key in self._block_commands:
            return CommandResult(
                returncode=0,
                stdout="",
                stderr="",
                blocked=True,
                reason="blocked by test",
            )
        return CommandResult(
            returncode=0,
            stdout="",
            stderr="",
            blocked=False,
            reason="allowed",
        )


class FakeWallet:
    """A fake CapabilityWallet for testing."""

    def __init__(self, *, deny_actions: Optional[set[str]] = None) -> None:
        self._deny_actions = deny_actions or set()

    def authorize_action(
        self,
        grant_id: str,
        action: Any,
        adapter_name: str,
    ) -> Any:
        from types import SimpleNamespace
        action_kind = action.kind if hasattr(action, "kind") else str(action)
        if action_kind in self._deny_actions:
            return SimpleNamespace(allowed=False, reason="denied by test")
        return SimpleNamespace(allowed=True, reason="allowed")


# ======================================================================
# Tests: State machine
# ======================================================================


class TestStateMachine:
    """Test state transition rules."""

    def test_valid_transitions(self) -> None:
        """Test that valid transitions return the correct target state."""
        assert allowed_transition("stopped", "start") == "starting"
        assert allowed_transition("running", "stop") == "stopping"
        assert allowed_transition("running", "restart") == "restarting"
        assert allowed_transition("failed", "start") == "starting"
        assert allowed_transition("enabled", "disable") == "disabled"
        assert allowed_transition("disabled", "enable") == "enabled"

    def test_invalid_transition_raises(self) -> None:
        """Test that invalid transitions raise InvalidStateTransitionError."""
        with pytest.raises(InvalidStateTransitionError):
            allowed_transition("stopped", "restart")
        with pytest.raises(InvalidStateTransitionError):
            allowed_transition("running", "enable")
        with pytest.raises(InvalidStateTransitionError):
            allowed_transition("unknown", "start")

    def test_valid_transition_function(self) -> None:
        """Test the valid_transition helper."""
        assert valid_transition("stopped", "start") is True
        assert valid_transition("stopped", "restart") is False
        assert valid_transition("unknown", "status") is True

    def test_all_states_covered(self) -> None:
        """Test that all valid states have at least one transition defined."""
        for state in VALID_SERVICE_STATES:
            has_transition = any(
                valid_transition(state, action)
                for action in VALID_LIFECYCLE_ACTIONS
            )
            # 'unknown' has transitions for status/enable/disable
            # 'starting' has transitions for status/stop
            # 'stopping' has transitions for status/start
            # 'restarting' has transitions for status
            assert has_transition, f"State {state!r} has no valid transitions"


# ======================================================================
# Tests: Unit file generation
# ======================================================================


class TestUnitFileGeneration:
    """Test launchd and systemd unit file generation."""

    def test_generate_launchd_plist_basic(self) -> None:
        """Test basic launchd plist generation."""
        service = ServiceDefinition(
            name="test-service",
            description="Test service",
            executable="/usr/bin/test",
            args=["--flag", "value"],
            service_manager="launchd",
        )
        plist = generate_launchd_plist(service)
        assert "<plist" in plist
        assert "<key>Label</key>" in plist
        assert "<string>test_service</string>" in plist
        assert "/usr/bin/test" in plist
        assert "--flag" in plist
        assert "value" in plist

    def test_generate_launchd_plist_with_all_fields(self) -> None:
        """Test launchd plist with all optional fields."""
        service = ServiceDefinition(
            name="ai-native-daemon",
            description="AI-native daemon",
            executable="/usr/local/bin/daemon",
            args=["--config", "/etc/config.yaml"],
            working_directory="/var/lib/ai-native",
            environment={"KEY": "value"},
            user="ai-native",
            keep_alive=True,
            run_at_load=True,
            restart_on_failure=True,
            watch_paths=["/var/spool/ai-native"],
            queue_directories=["/var/queue/ai-native"],
            standard_out_path="/var/log/daemon.log",
            standard_error_path="/var/log/daemon.err",
            service_manager="launchd",
        )
        plist = generate_launchd_plist(service)
        assert "<key>KeepAlive</key>" in plist
        assert "<key>RunAtLoad</key>" in plist
        assert "<key>WorkingDirectory</key>" in plist
        assert "<key>EnvironmentVariables</key>" in plist
        assert "<key>WatchPaths</key>" in plist
        assert "<key>QueueDirectories</key>" in plist
        assert "<key>StandardOutPath</key>" in plist
        assert "<key>StandardErrorPath</key>" in plist
        assert "<key>UserName</key>" in plist

    def test_generate_launchd_plist_missing_executable(self) -> None:
        """Test that missing executable raises error."""
        service = ServiceDefinition(
            name="test",
            executable="",
            service_manager="launchd",
        )
        with pytest.raises(ServiceManagementError, match="executable is required"):
            generate_launchd_plist(service)

    def test_generate_systemd_unit_basic(self) -> None:
        """Test basic systemd unit generation."""
        service = ServiceDefinition(
            name="test-service",
            description="Test service",
            executable="/usr/bin/test",
            args=["--flag", "value"],
            service_manager="systemd",
        )
        unit = generate_systemd_unit(service)
        assert "[Unit]" in unit
        assert "[Service]" in unit
        assert "[Install]" in unit
        assert "Description=Test service" in unit
        assert "/usr/bin/test" in unit
        assert "--flag" in unit
        assert "WantedBy=multi-user.target" in unit

    def test_generate_systemd_unit_with_all_fields(self) -> None:
        """Test systemd unit with all optional fields."""
        service = ServiceDefinition(
            name="ai-native-daemon",
            description="AI-native daemon",
            executable="/usr/local/bin/daemon",
            args=["--config", "/etc/config.yaml"],
            working_directory="/var/lib/ai-native",
            environment={"KEY": "value"},
            user="ai-native",
            group="ai-native",
            restart_on_failure=True,
            standard_out_path="/var/log/daemon.log",
            standard_error_path="/var/log/daemon.err",
            service_manager="systemd",
        )
        unit = generate_systemd_unit(service)
        assert "User=ai-native" in unit
        assert "Group=ai-native" in unit
        assert "WorkingDirectory=/var/lib/ai-native" in unit
        assert "Environment=KEY=value" in unit
        assert "Restart=on-failure" in unit
        assert "StandardOutput=append:/var/log/daemon.log" in unit
        assert "StandardError=append:/var/log/daemon.err" in unit

    def test_generate_systemd_unit_missing_executable(self) -> None:
        """Test that missing executable raises error."""
        service = ServiceDefinition(
            name="test",
            executable="",
            service_manager="systemd",
        )
        with pytest.raises(ServiceManagementError, match="executable is required"):
            generate_systemd_unit(service)

    def test_generate_unit_file_auto_select(self) -> None:
        """Test that generate_unit_file selects the right format."""
        launchd_service = ServiceDefinition(
            name="test",
            executable="/usr/bin/test",
            service_manager="launchd",
        )
        systemd_service = ServiceDefinition(
            name="test",
            executable="/usr/bin/test",
            service_manager="systemd",
        )
        plist = generate_unit_file(launchd_service)
        unit = generate_unit_file(systemd_service)
        assert "<plist" in plist
        assert "[Unit]" in unit

    def test_generate_unit_file_unsupported_manager(self) -> None:
        """Test that unsupported manager raises error."""
        service = ServiceDefinition(
            name="test",
            executable="/usr/bin/test",
            service_manager="unknown",
        )
        with pytest.raises(UnsupportedManagerError, match="unknown"):
            generate_unit_file(service)

    def test_generate_example_launchd_plist(self) -> None:
        """Test example launchd plist generation."""
        plist = generate_example_launchd_plist()
        assert "<plist" in plist
        assert "ai-native-daemon" in plist

    def test_generate_example_systemd_unit(self) -> None:
        """Test example systemd unit generation."""
        unit = generate_example_systemd_unit()
        assert "[Unit]" in unit
        assert "ai-native-daemon" in unit


# ======================================================================
# Tests: ServiceManager
# ======================================================================


class TestServiceManager:
    """Test ServiceManager lifecycle commands."""

    def test_init_detects_manager(self) -> None:
        """Test that ServiceManager initializes with a detected manager."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox)
        assert manager.service_manager in SUPPORTED_MANAGERS

    def test_init_with_explicit_manager(self) -> None:
        """Test that ServiceManager accepts an explicit manager."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        assert manager.service_manager == "systemd"

    def test_init_with_unsupported_manager(self) -> None:
        """Test that unsupported manager raises error."""
        sandbox = FakeCommandSandbox()
        with pytest.raises(UnsupportedManagerError, match="unsupported"):
            ServiceManager(sandbox, service_manager="unknown")

    def test_get_state_unknown(self) -> None:
        """Test that unknown services return 'unknown' state."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox)
        state = manager.get_state("nonexistent")
        assert state.state == "unknown"
        assert state.name == "nonexistent"

    def test_execute_start_success(self) -> None:
        """Test successful start command."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        cmd = manager.execute("start", "test-service")
        assert cmd.success is True
        assert cmd.action == "start"
        assert cmd.service_name == "test-service"
        assert cmd.state_before == "unknown"
        assert cmd.state_after == "starting"
        assert len(sandbox.executed_commands) == 1

    def test_execute_stop_success(self) -> None:
        """Test successful stop command."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        # First set state to running
        manager.set_state(ServiceState(name="test-service", state="running"))
        cmd = manager.execute("stop", "test-service")
        assert cmd.success is True
        assert cmd.action == "stop"
        assert cmd.state_before == "running"
        assert cmd.state_after == "stopping"

    def test_execute_restart_success(self) -> None:
        """Test successful restart command."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        manager.set_state(ServiceState(name="test-service", state="running"))
        cmd = manager.execute("restart", "test-service")
        assert cmd.success is True
        assert cmd.action == "restart"
        assert cmd.state_before == "running"
        assert cmd.state_after == "restarting"

    def test_execute_status_success(self) -> None:
        """Test successful status command."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        cmd = manager.execute("status", "test-service")
        assert cmd.success is True
        assert cmd.action == "status"

    def test_execute_enable_success(self) -> None:
        """Test successful enable command."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        cmd = manager.execute("enable", "test-service")
        assert cmd.success is True
        assert cmd.action == "enable"
        assert cmd.state_after == "enabled"

    def test_execute_disable_success(self) -> None:
        """Test successful disable command."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        manager.set_state(ServiceState(name="test-service", state="enabled"))
        cmd = manager.execute("disable", "test-service")
        assert cmd.success is True
        assert cmd.action == "disable"
        assert cmd.state_after == "disabled"

    def test_execute_command_failure(self) -> None:
        """Test that command failure sets state to 'failed'."""
        sandbox = FakeCommandSandbox(fail_commands={
            "systemctl start test-service.service",
        })
        manager = ServiceManager(sandbox, service_manager="systemd")
        cmd = manager.execute("start", "test-service")
        assert cmd.success is False
        assert cmd.state_after == "failed"

    def test_execute_blocked_command(self) -> None:
        """Test that blocked commands are rejected."""
        sandbox = FakeCommandSandbox(block_commands={
            "systemctl start test-service.service",
        })
        manager = ServiceManager(sandbox, service_manager="systemd")
        cmd = manager.execute("start", "test-service")
        assert cmd.success is False
        assert cmd.state_after == "failed"

    def test_execute_invalid_action(self) -> None:
        """Test that invalid action raises error."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        with pytest.raises(InvalidActionError):
            manager.execute("invalid_action", "test-service")

    def test_convenience_methods(self) -> None:
        """Test convenience methods (start, stop, restart, etc.)."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        cmd = manager.start("test-service")
        assert cmd.action == "start"
        assert cmd.success is True

        manager.set_state(ServiceState(name="test-service", state="running"))
        cmd = manager.stop("test-service")
        assert cmd.action == "stop"
        assert cmd.success is True

        cmd = manager.restart("test-service")
        assert cmd.action == "restart"
        assert cmd.success is True

        cmd = manager.status("test-service")
        assert cmd.action == "status"
        assert cmd.success is True

        cmd = manager.enable("test-service")
        assert cmd.action == "enable"
        assert cmd.success is True

        manager.set_state(ServiceState(name="test-service", state="enabled"))
        cmd = manager.disable("test-service")
        assert cmd.action == "disable"
        assert cmd.success is True

    def test_history_tracking(self) -> None:
        """Test that lifecycle commands are recorded in history."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        assert len(manager.history) == 0
        manager.execute("start", "test-service")
        assert len(manager.history) == 1
        manager.execute("status", "test-service")
        assert len(manager.history) == 2

        cmd = manager.history[0]
        assert cmd.action == "start"
        assert cmd.service_name == "test-service"


# ======================================================================
# Tests: Capability gating
# ======================================================================


class TestCapabilityGating:
    """Test capability checking in ServiceManager."""

    def test_capability_denied_by_policy(self) -> None:
        """Test that policy can deny actions."""
        sandbox = FakeCommandSandbox()
        policy = ServiceManagementPolicy(
            allowed_actions=frozenset({"status"}),  # only status allowed
        )
        manager = ServiceManager(sandbox, policy=policy, service_manager="systemd")

        with pytest.raises(CapabilityDeniedError, match="not in allowed_actions"):
            manager.execute("start", "test-service")

        # status should work
        cmd = manager.execute("status", "test-service")
        assert cmd.success is True

    def test_capability_denied_by_wallet(self) -> None:
        """Test that wallet can deny actions."""
        sandbox = FakeCommandSandbox()
        wallet = FakeWallet(deny_actions={"service_management:start"})
        policy = ServiceManagementPolicy(require_capability=True)
        manager = ServiceManager(
            sandbox,
            policy=policy,
            service_manager="systemd",
            wallet=wallet,
        )

        with pytest.raises(CapabilityDeniedError, match="denied by test"):
            manager.execute("start", "test-service", grant_id="test-grant")

    def test_capability_requires_grant_id(self) -> None:
        """Test that grant_id is required when wallet is configured."""
        sandbox = FakeCommandSandbox()
        wallet = FakeWallet()
        policy = ServiceManagementPolicy(require_capability=True)
        manager = ServiceManager(
            sandbox,
            policy=policy,
            service_manager="systemd",
            wallet=wallet,
        )

        with pytest.raises(CapabilityDeniedError, match="grant_id is required"):
            manager.execute("start", "test-service")

    def test_capability_allowed_by_wallet(self) -> None:
        """Test that wallet can allow actions."""
        sandbox = FakeCommandSandbox()
        wallet = FakeWallet()
        policy = ServiceManagementPolicy(require_capability=True)
        manager = ServiceManager(
            sandbox,
            policy=policy,
            service_manager="systemd",
            wallet=wallet,
        )

        cmd = manager.execute("start", "test-service", grant_id="test-grant")
        assert cmd.success is True

    def test_check_method(self) -> None:
        """Test the check method for pre-flight capability checks."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        # Allowed
        result = manager.check("status", "test-service")
        assert result.success is True

        # Denied by policy
        policy = ServiceManagementPolicy(allowed_actions=frozenset({"status"}))
        manager2 = ServiceManager(sandbox, policy=policy, service_manager="systemd")
        result = manager2.check("start", "test-service")
        assert result.success is False
        assert "not in allowed_actions" in result.error


# ======================================================================
# Tests: Serialization
# ======================================================================


class TestSerialization:
    """Test serialization and deserialization of ServiceManager."""

    def test_to_dict_and_from_dict(self) -> None:
        """Test round-trip serialization."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        # Execute some commands
        manager.execute("start", "test-service")
        manager.execute("status", "test-service")

        # Serialize
        data = manager.to_dict()
        assert data["service_manager"] == "systemd"
        assert "test-service" in data["states"]
        assert len(data["history"]) == 2

        # Deserialize
        sandbox2 = FakeCommandSandbox()
        manager2 = ServiceManager.from_dict(data, sandbox2)

        assert manager2.service_manager == "systemd"
        assert manager2.get_state("test-service").state == "starting"
        assert len(manager2.history) == 2

    def test_to_dict_empty(self) -> None:
        """Test serialization of empty manager."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        data = manager.to_dict()
        assert data["states"] == {}
        assert data["history"] == []


# ======================================================================
# Tests: Edge cases
# ======================================================================


class TestEdgeCases:
    """Test edge cases for service management."""

    def test_sanitize_service_name(self) -> None:
        """Test that service names are sanitized correctly."""
        from agent_environment_lab.ai_native.service_management import _sanitize_service_name
        assert _sanitize_service_name("test-service") == "test-service"
        assert _sanitize_service_name("test service") == "test_service"
        assert _sanitize_service_name("test.service") == "test.service"
        assert _sanitize_service_name("..test..") == "test"
        assert _sanitize_service_name("") == "service"

    def test_launchd_command_building(self) -> None:
        """Test that launchd commands are built correctly."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="launchd")

        # We can't easily test the command building directly, but we can
        # verify that the sandbox receives the expected command
        cmd = manager.execute("start", "test-service")
        assert cmd.success is True
        assert len(sandbox.executed_commands) == 1
        executed = sandbox.executed_commands[0]
        assert "launchctl" in executed
        assert "load" in executed

    def test_systemd_command_building(self) -> None:
        """Test that systemd commands are built correctly."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        cmd = manager.execute("start", "test-service")
        assert cmd.success is True
        executed = sandbox.executed_commands[0]
        assert "systemctl" in executed
        assert "start" in executed
        assert "test-service.service" in executed

    def test_multiple_services_independent_states(self) -> None:
        """Test that multiple services have independent states."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        manager.execute("start", "service-a")
        manager.execute("start", "service-b")

        state_a = manager.get_state("service-a")
        state_b = manager.get_state("service-b")

        assert state_a.state == "starting"
        assert state_b.state == "starting"

    def test_state_persistence_across_commands(self) -> None:
        """Test that state persists across multiple commands."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")

        manager.execute("start", "test-service")
        assert manager.get_state("test-service").state == "starting"

        # Simulate that the service is now running (in real life, status would update)
        manager.set_state(ServiceState(name="test-service", state="running"))
        assert manager.get_state("test-service").state == "running"

        manager.execute("stop", "test-service")
        assert manager.get_state("test-service").state == "stopping"

    def test_unknown_action_raises(self) -> None:
        """Test that unknown actions raise InvalidActionError."""
        sandbox = FakeCommandSandbox()
        manager = ServiceManager(sandbox, service_manager="systemd")
        with pytest.raises(InvalidActionError):
            manager.execute("unknown", "test-service")

    def test_service_definition_defaults(self) -> None:
        """Test that ServiceDefinition has sensible defaults."""
        service = ServiceDefinition(name="test")
        assert service.description == ""
        assert service.executable == ""
        assert service.args == []
        assert service.working_directory == ""
        assert service.environment == {}
        assert service.user == ""
        assert service.group == ""
        assert service.restart_on_failure is True
        assert service.keep_alive is True
        assert service.run_at_load is True
        assert service.watch_paths == []
        assert service.queue_directories == []
        assert service.standard_out_path == ""
        assert service.standard_error_path == ""
        assert service.service_manager == "systemd"

    def test_service_state_defaults(self) -> None:
        """Test that ServiceState has sensible defaults."""
        state = ServiceState(name="test", state="unknown")
        assert state.pid is None
        assert state.uptime_seconds is None
        assert state.last_exit_code is None
        assert state.last_error is None
        assert state.enabled is None
        assert state.metadata == {}

    def test_lifecycle_command_defaults(self) -> None:
        """Test that LifecycleCommand has sensible defaults."""
        cmd = LifecycleCommand(
            action="start",
            service_name="test",
            state_before="unknown",
            state_after="starting",
            success=True,
        )
        assert cmd.output == ""
        assert cmd.error == ""
        assert cmd.command_line == ""
        assert cmd.exit_code == 0
        assert cmd.timestamp != ""

    def test_service_management_policy_defaults(self) -> None:
        """Test that ServiceManagementPolicy has sensible defaults."""
        policy = ServiceManagementPolicy()
        assert policy.allowed_actions == frozenset(VALID_LIFECYCLE_ACTIONS)
        assert policy.allowed_managers == frozenset(SUPPORTED_MANAGERS)
        assert policy.require_capability is True
        assert "start" in policy.sudo_required_actions
        assert "stop" in policy.sudo_required_actions
