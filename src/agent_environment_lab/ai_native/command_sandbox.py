"""
Capability-gated command sandbox wrapper.

Provides a safe environment for executing shell commands with policy controls,
timeout support, environment allowlisting, and optional CapabilityWallet integration.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from agent_environment_lab.models import Action


# Default set of blocked commands
DEFAULT_BLOCKED_COMMANDS: frozenset[str] = frozenset({
    "rm", "shutdown", "reboot", "curl", "wget",
})


@dataclass(frozen=True)
class CommandResult:
    """Result of a command execution."""
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    blocked: bool = False
    reason: str = ""


@dataclass
class CommandPolicy:
    """Policy configuration for command execution."""
    working_dir: str | Path = field(default_factory=lambda: Path.cwd())
    shell: bool = False
    blocked_commands: frozenset[str] = field(default_factory=lambda: DEFAULT_BLOCKED_COMMANDS)
    timeout_seconds: float | None = 60.0
    env_allowlist: frozenset[str] = field(default_factory=frozenset)
    env_overrides: dict[str, str] = field(default_factory=dict)
    allowed_actions: frozenset[str] = field(default_factory=lambda: frozenset({"execute"}))


class CommandSandbox:
    """
    Capability-gated command sandbox wrapper.

    Executes commands with policy controls including:
    - Blocked command detection
    - Timeout enforcement
    - Environment variable allowlisting
    - Optional CapabilityWallet grant check
    """

    def __init__(
        self,
        policy: CommandPolicy | None = None,
        wallet: Any | None = None,
    ) -> None:
        """
        Initialize the sandbox.

        Args:
            policy: CommandPolicy instance. If None, uses defaults.
            wallet: Optional CapabilityWallet instance for grant checking.
        """
        self._policy = policy or CommandPolicy()
        self._wallet = wallet

    @property
    def policy(self) -> CommandPolicy:
        return self._policy

    def _check_blocked(self, argv: Sequence[str]) -> str | None:
        """Check if the command is blocked. Returns reason string or None."""
        if not argv:
            return "empty command"
        cmd = Path(argv[0]).name
        if cmd in self._policy.blocked_commands:
            return f"command '{cmd}' is blocked by policy"
        return None

    def _build_env(self) -> dict[str, str]:
        """Build environment dict based on allowlist and overrides."""
        env = {}
        if self._policy.env_allowlist:
            for key in self._policy.env_allowlist:
                if key in os.environ:
                    env[key] = os.environ[key]
        else:
            # If no allowlist, inherit all (but still apply overrides)
            env = dict(os.environ)

        env.update(self._policy.env_overrides)
        return env

    def _check_wallet(self, argv: Sequence[str]) -> str | None:
        """Check CapabilityWallet grant if configured. Returns reason string or None."""
        if self._wallet is None:
            return None

        # Build a synthetic Action for the wallet check
        action = Action(
            kind="execute",
            target_id="command",
            payload={"argv": list(argv)},
        )

        # We need a grant_id to check; this should be provided externally
        # For now, we check if the wallet has any active grant for "execute"
        # This is a simplified check; real usage would pass a specific grant_id
        try:
            grants = self._wallet.list(status="active")
            for grant in grants:
                if "execute" in grant.allowed_actions:
                    decision = self._wallet.authorize_action(
                        grant_id=grant.grant_id,
                        action=action,
                        adapter_name="command_sandbox",
                    )
                    if decision.allowed:
                        return None
            return "no active grant allows 'execute' action"
        except Exception as e:
            return f"wallet check failed: {e}"

    def run(
        self,
        argv: Sequence[str],
        *,
        timeout: float | None = None,
        grant_id: str | None = None,
    ) -> CommandResult:
        """
        Execute a command with sandbox policy enforcement.

        Args:
            argv: Command as argument list (e.g., ["echo", "hello"]).
            timeout: Override policy timeout in seconds. None means no timeout.
            grant_id: Optional grant ID for wallet authorization.

        Returns:
            CommandResult with execution details.
        """
        # Check blocked commands
        block_reason = self._check_blocked(argv)
        if block_reason:
            return CommandResult(
                returncode=-1,
                stdout="",
                stderr="",
                blocked=True,
                reason=block_reason,
            )

        # Check wallet if grant_id provided
        if grant_id is not None and self._wallet is not None:
            action = Action(
                kind="execute",
                target_id="command",
                payload={"argv": list(argv)},
            )
            try:
                decision = self._wallet.authorize_action(
                    grant_id=grant_id,
                    action=action,
                    adapter_name="command_sandbox",
                )
                if not decision.allowed:
                    return CommandResult(
                        returncode=-1,
                        stdout="",
                        stderr="",
                        blocked=True,
                        reason=f"wallet denied: {decision.reason}",
                    )
            except Exception as e:
                return CommandResult(
                    returncode=-1,
                    stdout="",
                    stderr="",
                    blocked=True,
                    reason=f"wallet error: {e}",
                )
        elif self._wallet is not None:
            # Wallet exists but no grant_id provided; do generic check
            wallet_reason = self._check_wallet(argv)
            if wallet_reason:
                return CommandResult(
                    returncode=-1,
                    stdout="",
                    stderr="",
                    blocked=True,
                    reason=wallet_reason,
                )

        # Determine timeout
        effective_timeout = timeout if timeout is not None else self._policy.timeout_seconds

        # Build environment
        env = self._build_env()

        # Prepare working directory
        work_dir = str(self._policy.working_dir)

        # Execute command
        try:
            proc = subprocess.Popen(
                argv,
                cwd=work_dir,
                shell=self._policy.shell,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                preexec_fn=None if sys.platform == "win32" else lambda: signal.signal(signal.SIGPIPE, signal.SIG_DFL),
            )
        except FileNotFoundError as e:
            return CommandResult(
                returncode=-1,
                stdout="",
                stderr=str(e),
                reason="command not found",
            )
        except PermissionError as e:
            return CommandResult(
                returncode=-1,
                stdout="",
                stderr=str(e),
                reason="permission denied",
            )
        except OSError as e:
            return CommandResult(
                returncode=-1,
                stdout="",
                stderr=str(e),
                reason=f"OS error: {e}",
            )

        # Handle timeout
        timed_out = False
        if effective_timeout is not None and effective_timeout > 0:
            timer = threading.Timer(effective_timeout, proc.kill)
            timer.daemon = True
            timer.start()
            try:
                stdout, stderr = proc.communicate()
            finally:
                timer.cancel()
                timed_out = not timer.is_alive()
        else:
            stdout, stderr = proc.communicate()

        returncode = proc.returncode

        return CommandResult(
            returncode=returncode,
            stdout=stdout,
            stderr=stderr,
            timed_out=timed_out,
            reason="timed out" if timed_out else "",
        )

    def check(self, argv: Sequence[str]) -> CommandResult:
        """
        Check if a command would be allowed without executing it.

        Args:
            argv: Command as argument list.

        Returns:
            CommandResult with blocked/reason set appropriately.
        """
        block_reason = self._check_blocked(argv)
        if block_reason:
            return CommandResult(
                returncode=0,
                stdout="",
                stderr="",
                blocked=True,
                reason=block_reason,
            )

        wallet_reason = self._check_wallet(argv)
        if wallet_reason:
            return CommandResult(
                returncode=0,
                stdout="",
                stderr="",
                blocked=True,
                reason=wallet_reason,
            )

        return CommandResult(
            returncode=0,
            stdout="",
            stderr="",
            blocked=False,
            reason="allowed",
        )
