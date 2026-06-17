"""
Daemon service management: launchd/systemd lifecycle commands and state transitions.

Provides a narrow module for modeling service lifecycle states, generating
launchd and systemd unit file examples, and executing lifecycle commands
(start, stop, restart, status, enable, disable) via the CommandSandbox.

State transitions are explicitly modeled so that later waves can inspect,
replay, or verify them. Where authority, side effects, or cross-peer
communication appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import shlex
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy, CommandResult


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SERVICE_MANAGEMENT_VERSION = "1.0.0"

# Valid service states (explicit state machine)
VALID_SERVICE_STATES = frozenset({
    "unknown",
    "stopped",
    "running",
    "starting",
    "stopping",
    "restarting",
    "failed",
    "enabled",
    "disabled",
})

# Valid lifecycle actions
VALID_LIFECYCLE_ACTIONS = frozenset({
    "start",
    "stop",
    "restart",
    "status",
    "enable",
    "disable",
    "reload",
})

# Supported service managers
SUPPORTED_MANAGERS = frozenset({"launchd", "systemd"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ServiceManagementError(Exception):
    """Base exception for service management errors."""
    pass


class UnknownServiceError(ServiceManagementError):
    """Raised when a service is not known to the manager."""
    def __init__(self, service_name: str) -> None:
        self.service_name = service_name
        super().__init__(f"Unknown service: {service_name!r}")


class InvalidStateTransitionError(ServiceManagementError):
    """Raised when a state transition is not allowed."""
    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(f"Invalid state transition: {current!r} -> {target!r}")


class InvalidActionError(ServiceManagementError):
    """Raised when an action is not valid for the current state."""
    def __init__(self, action: str, state: str) -> None:
        self.action = action
        self.state = state
        super().__init__(f"Action {action!r} not valid in state {state!r}")


class UnsupportedManagerError(ServiceManagementError):
    """Raised when an unsupported service manager is requested."""
    def __init__(self, manager: str) -> None:
        self.manager = manager
        super().__init__(f"Unsupported service manager: {manager!r}")


class CapabilityDeniedError(ServiceManagementError):
    """Raised when a capability check fails."""
    def __init__(self, action: str, reason: str) -> None:
        self.action = action
        self.reason = reason
        super().__init__(f"Capability denied for action {action!r}: {reason}")


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------

# Allowed transitions: (current_state, action) -> target_state
_STATE_TRANSITIONS: Dict[Tuple[str, str], str] = {
    ("unknown", "status"): "unknown",
    ("unknown", "enable"): "enabled",
    ("unknown", "disable"): "disabled",

    ("stopped", "start"): "starting",
    ("stopped", "status"): "stopped",
    ("stopped", "enable"): "enabled",
    ("stopped", "disable"): "disabled",

    ("running", "stop"): "stopping",
    ("running", "restart"): "restarting",
    ("running", "status"): "running",
    ("running", "reload"): "running",
    ("running", "enable"): "enabled",
    ("running", "disable"): "disabled",

    ("starting", "status"): "starting",
    ("starting", "stop"): "stopping",

    ("stopping", "status"): "stopping",
    ("stopping", "start"): "starting",

    ("restarting", "status"): "restarting",

    ("failed", "start"): "starting",
    ("failed", "stop"): "stopped",
    ("failed", "status"): "failed",
    ("failed", "enable"): "enabled",
    ("failed", "disable"): "disabled",

    ("enabled", "start"): "starting",
    ("enabled", "stop"): "stopped",
    ("enabled", "status"): "enabled",
    ("enabled", "disable"): "disabled",

    ("disabled", "start"): "starting",
    ("disabled", "status"): "disabled",
    ("disabled", "enable"): "enabled",
}


def allowed_transition(current_state: str, action: str) -> str:
    """Return the target state for a transition, or raise InvalidStateTransitionError."""
    key = (current_state, action)
    if key not in _STATE_TRANSITIONS:
        raise InvalidStateTransitionError(current_state, action)
    return _STATE_TRANSITIONS[key]


def valid_transition(current_state: str, action: str) -> bool:
    """Return True if the transition is valid."""
    try:
        allowed_transition(current_state, action)
        return True
    except InvalidStateTransitionError:
        return False


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ServiceDefinition:
    """Definition of a managed service."""
    name: str
    description: str = ""
    executable: str = ""
    args: List[str] = field(default_factory=list)
    working_directory: str = ""
    environment: Dict[str, str] = field(default_factory=dict)
    user: str = ""
    group: str = ""
    restart_on_failure: bool = True
    keep_alive: bool = True
    run_at_load: bool = True
    watch_paths: List[str] = field(default_factory=list)
    queue_directories: List[str] = field(default_factory=list)
    standard_out_path: str = ""
    standard_error_path: str = ""
    service_manager: str = "systemd"  # 'launchd' or 'systemd'


@dataclass(frozen=True)
class ServiceState:
    """Current state of a managed service."""
    name: str
    state: str  # one of VALID_SERVICE_STATES
    pid: Optional[int] = None
    uptime_seconds: Optional[float] = None
    last_exit_code: Optional[int] = None
    last_error: Optional[str] = None
    enabled: Optional[bool] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LifecycleCommand:
    """A lifecycle command that was executed."""
    action: str
    service_name: str
    state_before: str
    state_after: str
    success: bool
    output: str = ""
    error: str = ""
    command_line: str = ""
    exit_code: int = 0
    timestamp: str = ""


@dataclass(frozen=True)
class ServiceManagementPolicy:
    """Policy configuration for service management."""
    allowed_actions: frozenset[str] = field(default_factory=lambda: frozenset(VALID_LIFECYCLE_ACTIONS))
    allowed_managers: frozenset[str] = field(default_factory=lambda: frozenset(SUPPORTED_MANAGERS))
    require_capability: bool = True
    sudo_required_actions: frozenset[str] = field(default_factory=lambda: frozenset({
        "start", "stop", "restart", "enable", "disable",
    }))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _detect_service_manager() -> str:
    """Detect the available service manager on the current system."""
    if sys.platform == "darwin":
        return "launchd"
    # Check for systemd
    try:
        import subprocess
        result = subprocess.run(
            ["which", "systemctl"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0 and result.stdout.strip():
            return "systemd"
    except Exception:
        pass
    # Fallback to systemd (most Linux systems)
    return "systemd"


def _sanitize_service_name(name: str) -> str:
    """Sanitize a service name for use in file paths and commands."""
    # Replace non-alphanumeric characters with underscores
    sanitized = re.sub(r'[^a-zA-Z0-9_.-]', '_', name)
    # Ensure it doesn't start with a dot or hyphen
    sanitized = re.sub(r'^[._-]+', '', sanitized)
    if not sanitized:
        sanitized = "service"
    return sanitized


# ---------------------------------------------------------------------------
# Unit file generators
# ---------------------------------------------------------------------------


def generate_launchd_plist(service: ServiceDefinition) -> str:
    """Generate a launchd plist XML string for the given service definition.

    Args:
        service: ServiceDefinition describing the service.

    Returns:
        A string containing the plist XML.

    Raises:
        ServiceManagementError: If the service definition is incomplete.
    """
    if not service.executable:
        raise ServiceManagementError("executable is required for launchd plist generation")

    label = _sanitize_service_name(service.name)
    executable = service.executable
    args_list = [executable] + service.args

    lines: List[str] = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append('<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">')
    lines.append('<plist version="1.0">')
    lines.append('<dict>')
    lines.append(f'    <key>Label</key>')
    lines.append(f'    <string>{label}</string>')
    lines.append(f'    <key>ProgramArguments</key>')
    lines.append('    <array>')
    for arg in args_list:
        lines.append(f'        <string>{arg}</string>')
    lines.append('    </array>')

    if service.keep_alive:
        lines.append('    <key>KeepAlive</key>')
        lines.append('    <true/>')

    if service.run_at_load:
        lines.append('    <key>RunAtLoad</key>')
        lines.append('    <true/>')

    if service.restart_on_failure:
        lines.append('    <key>ThrottleInterval</key>')
        lines.append('    <integer>5</integer>')

    if service.working_directory:
        lines.append('    <key>WorkingDirectory</key>')
        lines.append(f'    <string>{service.working_directory}</string>')

    if service.environment:
        lines.append('    <key>EnvironmentVariables</key>')
        lines.append('    <dict>')
        for key, value in service.environment.items():
            lines.append(f'        <key>{key}</key>')
            lines.append(f'        <string>{value}</string>')
        lines.append('    </dict>')

    if service.user:
        lines.append('    <key>UserName</key>')
        lines.append(f'    <string>{service.user}</string>')

    if service.watch_paths:
        lines.append('    <key>WatchPaths</key>')
        lines.append('    <array>')
        for path in service.watch_paths:
            lines.append(f'        <string>{path}</string>')
        lines.append('    </array>')

    if service.queue_directories:
        lines.append('    <key>QueueDirectories</key>')
        lines.append('    <array>')
        for path in service.queue_directories:
            lines.append(f'        <string>{path}</string>')
        lines.append('    </array>')

    if service.standard_out_path:
        lines.append('    <key>StandardOutPath</key>')
        lines.append(f'    <string>{service.standard_out_path}</string>')

    if service.standard_error_path:
        lines.append('    <key>StandardErrorPath</key>')
        lines.append(f'    <string>{service.standard_error_path}</string>')

    lines.append('</dict>')
    lines.append('</plist>')
    return '\n'.join(lines)


def generate_systemd_unit(service: ServiceDefinition) -> str:
    """Generate a systemd unit file string for the given service definition.

    Args:
        service: ServiceDefinition describing the service.

    Returns:
        A string containing the unit file.

    Raises:
        ServiceManagementError: If the service definition is incomplete.
    """
    if not service.executable:
        raise ServiceManagementError("executable is required for systemd unit generation")

    label = _sanitize_service_name(service.name)
    executable = service.executable
    args_list = [executable] + service.args

    lines: List[str] = []
    lines.append("[Unit]")
    if service.description:
        lines.append(f"Description={service.description}")
    lines.append(f"After=network.target")
    lines.append("")

    lines.append("[Service]")
    lines.append(f"ExecStart={' '.join(shlex.quote(a) for a in args_list)}")
    lines.append(f"Type=simple")

    if service.restart_on_failure:
        lines.append("Restart=on-failure")
        lines.append("RestartSec=5")

    if service.user:
        lines.append(f"User={service.user}")

    if service.group:
        lines.append(f"Group={service.group}")

    if service.working_directory:
        lines.append(f"WorkingDirectory={service.working_directory}")

    if service.environment:
        for key, value in service.environment.items():
            lines.append(f"Environment={key}={value}")

    if service.standard_out_path:
        lines.append(f"StandardOutput=append:{service.standard_out_path}")
    else:
        lines.append("StandardOutput=journal")

    if service.standard_error_path:
        lines.append(f"StandardError=append:{service.standard_error_path}")
    else:
        lines.append("StandardError=journal")

    lines.append("")
    lines.append("[Install]")
    lines.append("WantedBy=multi-user.target")

    return '\n'.join(lines)


def generate_unit_file(service: ServiceDefinition) -> str:
    """Generate a unit file string for the given service definition.

    Automatically selects launchd or systemd format based on
    service.service_manager.

    Args:
        service: ServiceDefinition describing the service.

    Returns:
        A string containing the unit file.

    Raises:
        UnsupportedManagerError: If the service manager is not supported.
        ServiceManagementError: If the service definition is incomplete.
    """
    if service.service_manager == "launchd":
        return generate_launchd_plist(service)
    elif service.service_manager == "systemd":
        return generate_systemd_unit(service)
    else:
        raise UnsupportedManagerError(service.service_manager)


# ---------------------------------------------------------------------------
# ServiceManager
# ---------------------------------------------------------------------------


class ServiceManager:
    """
    Manages service lifecycle using launchd or systemd commands.

    Provides lifecycle commands (start, stop, restart, status, enable, disable)
    via the CommandSandbox, with explicit state tracking and capability gating.
    """

    def __init__(
        self,
        sandbox: CommandSandbox,
        *,
        policy: Optional[ServiceManagementPolicy] = None,
        service_manager: Optional[str] = None,
        wallet: Optional[Any] = None,
    ) -> None:
        """
        Initialize the service manager.

        Args:
            sandbox: CommandSandbox instance for executing commands.
            policy: Optional ServiceManagementPolicy. Uses defaults if None.
            service_manager: 'launchd' or 'systemd'. Auto-detected if None.
            wallet: Optional CapabilityWallet instance for grant checking.
        """
        self._sandbox = sandbox
        self._policy = policy or ServiceManagementPolicy()
        self._wallet = wallet

        if service_manager is not None:
            if service_manager not in SUPPORTED_MANAGERS:
                raise UnsupportedManagerError(service_manager)
            self._service_manager = service_manager
        else:
            self._service_manager = _detect_service_manager()

        # Track service states (in-memory; for persistence, use a store)
        self._states: Dict[str, ServiceState] = {}
        self._history: List[LifecycleCommand] = []

    @property
    def service_manager(self) -> str:
        """Return the detected or configured service manager."""
        return self._service_manager

    @property
    def policy(self) -> ServiceManagementPolicy:
        return self._policy

    @property
    def history(self) -> List[LifecycleCommand]:
        """Return the history of lifecycle commands."""
        return list(self._history)

    # ------------------------------------------------------------------
    # State management
    # ------------------------------------------------------------------

    def get_state(self, service_name: str) -> ServiceState:
        """Return the current tracked state for a service.

        If the service is not tracked, returns a default 'unknown' state.
        """
        return self._states.get(
            service_name,
            ServiceState(name=service_name, state="unknown"),
        )

    def set_state(self, state: ServiceState) -> None:
        """Update the tracked state for a service."""
        self._states[state.name] = state

    def _transition_state(
        self,
        service_name: str,
        action: str,
        success: bool,
        output: str = "",
        error: str = "",
        command_line: str = "",
        exit_code: int = 0,
    ) -> LifecycleCommand:
        """Apply a state transition and record the lifecycle command.

        Args:
            service_name: Name of the service.
            action: The lifecycle action performed.
            success: Whether the action succeeded.
            output: Command stdout.
            error: Command stderr.
            command_line: The full command line executed.
            exit_code: The exit code of the command.

        Returns:
            The LifecycleCommand record.

        Raises:
            InvalidActionError: If the action is not valid for the current state.
        """
        current_state = self.get_state(service_name)

        if action not in VALID_LIFECYCLE_ACTIONS:
            raise InvalidActionError(action, current_state.state)

        # Determine target state based on transition rules
        try:
            target_state_name = allowed_transition(current_state.state, action)
        except InvalidStateTransitionError:
            # If transition is not defined, keep current state
            target_state_name = current_state.state

        # If the action failed, set state to 'failed' (unless it was status)
        if not success and action != "status":
            target_state_name = "failed"

        # Build new state
        new_state = ServiceState(
            name=service_name,
            state=target_state_name,
            pid=current_state.pid,
            uptime_seconds=current_state.uptime_seconds,
            last_exit_code=exit_code if exit_code != 0 else current_state.last_exit_code,
            last_error=error if error else current_state.last_error,
            enabled=current_state.enabled,
            metadata=current_state.metadata,
        )
        self.set_state(new_state)

        # Record lifecycle command
        cmd = LifecycleCommand(
            action=action,
            service_name=service_name,
            state_before=current_state.state,
            state_after=new_state.state,
            success=success,
            output=output,
            error=error,
            command_line=command_line,
            exit_code=exit_code,
            timestamp=_now_iso(),
        )
        self._history.append(cmd)
        return cmd

    # ------------------------------------------------------------------
    # Capability checking
    # ------------------------------------------------------------------

    def _check_capability(self, action: str, grant_id: Optional[str] = None) -> None:
        """Check that the action is allowed by policy and optional wallet.

        Args:
            action: The lifecycle action to check.
            grant_id: Optional grant ID for wallet authorization.

        Raises:
            CapabilityDeniedError: If the action is not allowed.
        """
        # Check policy
        if action not in self._policy.allowed_actions:
            raise CapabilityDeniedError(
                action,
                f"action '{action}' is not in allowed_actions {self._policy.allowed_actions}"
            )

        # Check wallet if configured and required
        if self._policy.require_capability and self._wallet is not None:
            if grant_id is None:
                raise CapabilityDeniedError(
                    action,
                    "grant_id is required when capability checking is enabled"
                )

            # Build a synthetic action for wallet authorization
            from agent_environment_lab.models import Action as WalletAction
            wallet_action = WalletAction(
                kind=f"service_management:{action}",
                target_id="service_manager",
                params={"action": action, "service_manager": self._service_manager},
            )

            try:
                decision = self._wallet.authorize_action(
                    grant_id=grant_id,
                    action=wallet_action,
                    adapter_name="service_management",
                )
                if not decision.allowed:
                    raise CapabilityDeniedError(action, decision.reason)
            except CapabilityDeniedError:
                raise
            except Exception as e:
                raise CapabilityDeniedError(action, f"wallet error: {e}")

    # ------------------------------------------------------------------
    # Lifecycle commands
    # ------------------------------------------------------------------

    def _build_command(self, action: str, service_name: str) -> List[str]:
        """Build the command line for a lifecycle action.

        Args:
            action: The lifecycle action (start, stop, restart, status, enable, disable).
            service_name: The name of the service.

        Returns:
            A list of command arguments.

        Raises:
            UnsupportedManagerError: If the service manager is not supported.
        """
        sanitized = _sanitize_service_name(service_name)

        if self._service_manager == "launchd":
            plist_label = sanitized
            if action == "start":
                return ["launchctl", "load", f"/Library/LaunchDaemons/{sanitized}.plist"]
            elif action == "stop":
                return ["launchctl", "unload", f"/Library/LaunchDaemons/{sanitized}.plist"]
            elif action == "restart":
                return [
                    "launchctl", "unload", f"/Library/LaunchDaemons/{sanitized}.plist",
                    "&&",
                    "launchctl", "load", f"/Library/LaunchDaemons/{sanitized}.plist",
                ]
            elif action == "status":
                return ["launchctl", "list", plist_label]
            elif action == "enable":
                return ["launchctl", "load", "-w", f"/Library/LaunchDaemons/{sanitized}.plist"]
            elif action == "disable":
                return ["launchctl", "unload", "-w", f"/Library/LaunchDaemons/{sanitized}.plist"]
            else:
                raise InvalidActionError(action, "unknown")

        elif self._service_manager == "systemd":
            unit_name = f"{sanitized}.service"
            if action == "start":
                return ["systemctl", "start", unit_name]
            elif action == "stop":
                return ["systemctl", "stop", unit_name]
            elif action == "restart":
                return ["systemctl", "restart", unit_name]
            elif action == "status":
                return ["systemctl", "status", unit_name]
            elif action == "enable":
                return ["systemctl", "enable", unit_name]
            elif action == "disable":
                return ["systemctl", "disable", unit_name]
            else:
                raise InvalidActionError(action, "unknown")

        else:
            raise UnsupportedManagerError(self._service_manager)

    def execute(
        self,
        action: str,
        service_name: str,
        *,
        grant_id: Optional[str] = None,
        timeout: Optional[float] = 30.0,
    ) -> LifecycleCommand:
        """Execute a lifecycle action on a service.

        Args:
            action: The lifecycle action (start, stop, restart, status, enable, disable).
            service_name: The name of the service.
            grant_id: Optional grant ID for wallet authorization.
            timeout: Command timeout in seconds.

        Returns:
            A LifecycleCommand record with the result.

        Raises:
            InvalidActionError: If the action is not valid.
            CapabilityDeniedError: If capability check fails.
            UnsupportedManagerError: If the service manager is not supported.
        """
        # 1. Check capability
        self._check_capability(action, grant_id=grant_id)

        # 2. Build command
        command = self._build_command(action, service_name)

        # 3. Execute via sandbox
        result = self._sandbox.run(command, timeout=timeout)

        # 4. Record state transition
        return self._transition_state(
            service_name=service_name,
            action=action,
            success=result.returncode == 0 and not result.blocked,
            output=result.stdout,
            error=result.stderr or result.reason,
            command_line=' '.join(shlex.quote(a) for a in command),
            exit_code=result.returncode,
        )

    def check(
        self,
        action: str,
        service_name: str,
        *,
        grant_id: Optional[str] = None,
    ) -> LifecycleCommand:
        """Check if a lifecycle action would be allowed without executing it.

        Args:
            action: The lifecycle action to check.
            service_name: The name of the service.
            grant_id: Optional grant ID for wallet authorization.

        Returns:
            A LifecycleCommand record indicating whether the action is allowed.
        """
        try:
            self._check_capability(action, grant_id=grant_id)
            # Also check via sandbox (without executing)
            command = self._build_command(action, service_name)
            check_result = self._sandbox.check(command)
            if check_result.blocked:
                return LifecycleCommand(
                    action=action,
                    service_name=service_name,
                    state_before=self.get_state(service_name).state,
                    state_after=self.get_state(service_name).state,
                    success=False,
                    error=check_result.reason,
                    timestamp=_now_iso(),
                )
            return LifecycleCommand(
                action=action,
                service_name=service_name,
                state_before=self.get_state(service_name).state,
                state_after=self.get_state(service_name).state,
                success=True,
                output="allowed",
                timestamp=_now_iso(),
            )
        except (CapabilityDeniedError, InvalidActionError, UnsupportedManagerError) as e:
            return LifecycleCommand(
                action=action,
                service_name=service_name,
                state_before=self.get_state(service_name).state,
                state_after=self.get_state(service_name).state,
                success=False,
                error=str(e),
                timestamp=_now_iso(),
            )

    # ------------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------------

    def start(self, service_name: str, *, grant_id: Optional[str] = None) -> LifecycleCommand:
        """Start a service."""
        return self.execute("start", service_name, grant_id=grant_id)

    def stop(self, service_name: str, *, grant_id: Optional[str] = None) -> LifecycleCommand:
        """Stop a service."""
        return self.execute("stop", service_name, grant_id=grant_id)

    def restart(self, service_name: str, *, grant_id: Optional[str] = None) -> LifecycleCommand:
        """Restart a service."""
        return self.execute("restart", service_name, grant_id=grant_id)

    def status(self, service_name: str, *, grant_id: Optional[str] = None) -> LifecycleCommand:
        """Get the status of a service."""
        return self.execute("status", service_name, grant_id=grant_id)

    def enable(self, service_name: str, *, grant_id: Optional[str] = None) -> LifecycleCommand:
        """Enable a service to start at boot."""
        return self.execute("enable", service_name, grant_id=grant_id)

    def disable(self, service_name: str, *, grant_id: Optional[str] = None) -> LifecycleCommand:
        """Disable a service from starting at boot."""
        return self.execute("disable", service_name, grant_id=grant_id)

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the manager state to a dict."""
        return {
            "service_manager": self._service_manager,
            "states": {
                name: dataclasses.asdict(state)
                for name, state in self._states.items()
            },
            "history": [dataclasses.asdict(cmd) for cmd in self._history],
            "policy": dataclasses.asdict(self._policy),
        }

    @classmethod
    def from_dict(
        cls,
        data: Dict[str, Any],
        sandbox: CommandSandbox,
        *,
        wallet: Optional[Any] = None,
    ) -> ServiceManager:
        """Create a ServiceManager from a dict (as produced by to_dict)."""
        policy_data = data.get("policy", {})
        policy = ServiceManagementPolicy(
            allowed_actions=frozenset(policy_data.get("allowed_actions", VALID_LIFECYCLE_ACTIONS)),
            allowed_managers=frozenset(policy_data.get("allowed_managers", SUPPORTED_MANAGERS)),
            require_capability=policy_data.get("require_capability", True),
            sudo_required_actions=frozenset(policy_data.get("sudo_required_actions", [])),
        )

        manager = cls(
            sandbox=sandbox,
            policy=policy,
            service_manager=data.get("service_manager"),
            wallet=wallet,
        )

        # Restore states
        for name, state_data in data.get("states", {}).items():
            manager._states[name] = ServiceState(**state_data)

        # Restore history
        for cmd_data in data.get("history", []):
            manager._history.append(LifecycleCommand(**cmd_data))

        return manager


# ---------------------------------------------------------------------------
# Convenience: generate example unit files
# ---------------------------------------------------------------------------


def generate_example_launchd_plist() -> str:
    """Generate an example launchd plist for the AI-native daemon."""
    service = ServiceDefinition(
        name="ai-native-daemon",
        description="AI-native substrate daemon",
        executable="/usr/local/bin/ai-native-daemon",
        args=["--config", "/etc/ai-native/config.yaml"],
        working_directory="/var/lib/ai-native",
        environment={
            "AI_NATIVE_HOME": "/var/lib/ai-native",
            "AI_NATIVE_LOG_LEVEL": "info",
        },
        user="ai-native",
        group="ai-native",
        keep_alive=True,
        run_at_load=True,
        restart_on_failure=True,
        standard_out_path="/var/log/ai-native/daemon.log",
        standard_error_path="/var/log/ai-native/daemon.err",
        service_manager="launchd",
    )
    return generate_launchd_plist(service)


def generate_example_systemd_unit() -> str:
    """Generate an example systemd unit file for the AI-native daemon."""
    service = ServiceDefinition(
        name="ai-native-daemon",
        description="AI-native substrate daemon",
        executable="/usr/local/bin/ai-native-daemon",
        args=["--config", "/etc/ai-native/config.yaml"],
        working_directory="/var/lib/ai-native",
        environment={
            "AI_NATIVE_HOME": "/var/lib/ai-native",
            "AI_NATIVE_LOG_LEVEL": "info",
        },
        user="ai-native",
        group="ai-native",
        restart_on_failure=True,
        standard_out_path="/var/log/ai-native/daemon.log",
        standard_error_path="/var/log/ai-native/daemon.err",
        service_manager="systemd",
    )
    return generate_systemd_unit(service)


# ---------------------------------------------------------------------------
# Public API exports
# ---------------------------------------------------------------------------

__all__ = [
    # Constants
    "SERVICE_MANAGEMENT_VERSION",
    "VALID_SERVICE_STATES",
    "VALID_LIFECYCLE_ACTIONS",
    "SUPPORTED_MANAGERS",

    # Exceptions
    "ServiceManagementError",
    "UnknownServiceError",
    "InvalidStateTransitionError",
    "InvalidActionError",
    "UnsupportedManagerError",
    "CapabilityDeniedError",

    # State machine
    "allowed_transition",
    "valid_transition",

    # Dataclasses
    "ServiceDefinition",
    "ServiceState",
    "LifecycleCommand",
    "ServiceManagementPolicy",

    # Unit file generators
    "generate_launchd_plist",
    "generate_systemd_unit",
    "generate_unit_file",

    # Service manager
    "ServiceManager",

    # Example generators
    "generate_example_launchd_plist",
    "generate_example_systemd_unit",
]

