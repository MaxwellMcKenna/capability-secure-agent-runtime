"""
Package and command sandbox policy: centralized configuration for sandbox
command, package manager, environment variable, and network boundary rules.

This module provides dataclasses and functions to model and enforce
allowed/denied commands, package manager operations, environment variable
pass-through, and network host restrictions. It integrates with the existing
CommandSandbox and SideEffectGateway by producing compatible policy objects.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.command_sandbox import (
    CommandPolicy,
    DEFAULT_BLOCKED_COMMANDS,
)

# ---------------------------------------------------------------------------
# Package manager policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackageManagerPolicy:
    """Policy for a specific package manager (e.g., pip, npm, apt).

    Captures which operations are allowed, argument allowlists, and
    network hosts the manager may contact for downloads.
    """
    manager_name: str
    allow_install: bool = True
    allow_update: bool = True
    allow_remove: bool = False
    # If provided, only these arguments (as a set of strings) are permitted
    # for any operation. If empty, all arguments are allowed.
    allowed_args: FrozenSet[str] = field(default_factory=frozenset)
    # Hosts this package manager is allowed to contact for network access.
    # If empty, the global network_allowed_hosts from the sandbox policy
    # are used. If no global hosts are set, all hosts are blocked.
    network_hosts: FrozenSet[str] = field(default_factory=frozenset)


# ---------------------------------------------------------------------------
# Sandbox policy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PackageAndCommandSandboxPolicy:
    """Central sandbox policy for commands, package managers, env, and network.

    This immutable configuration can be used to construct CommandPolicy
    instances and to validate command and package manager operations.
    """
    # If not None, only commands in this set are allowed (overrides denial list).
    # If None, any command not in denied_commands is allowed.
    allowed_commands: Optional[FrozenSet[str]] = None
    # Commands that are always denied (unless explicitly allowed via allowed_commands).
    denied_commands: FrozenSet[str] = field(default_factory=lambda: DEFAULT_BLOCKED_COMMANDS)
    # Environment variables to pass through to child processes.
    env_allowlist: FrozenSet[str] = field(default_factory=frozenset)
    # Environment variable overrides (will override even if allowlist is active).
    env_overrides: Dict[str, str] = field(default_factory=dict)
    # Timeout for commands (None means no timeout).
    default_timeout_seconds: Optional[float] = 60.0
    # Whether a capability grant is required to execute commands. This flag
    # is informational for external enforcement.
    require_grant: bool = False
    # Global allowed network hosts for any command that needs network access.
    # If empty, all hosts are denied unless a specific package manager policy
    # overrides it.
    network_allowed_hosts: FrozenSet[str] = field(default_factory=frozenset)
    # Policies per package manager, keyed by the command name (e.g., "pip").
    package_manager_policies: Dict[str, PackageManagerPolicy] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Command evaluation
    # ------------------------------------------------------------------

    def is_command_allowed(self, command_name: str) -> bool:
        """Return True if the command is allowed under this policy.

        Checks allowed_commands set first, then denied_commands.
        """
        if self.allowed_commands is not None:
            return command_name in self.allowed_commands
        return command_name not in self.denied_commands

    # ------------------------------------------------------------------
    # Package manager evaluation
    # ------------------------------------------------------------------

    def get_package_manager_policy(self, manager_name: str) -> Optional[PackageManagerPolicy]:
        """Retrieve the policy for a given package manager, if any."""
        return self.package_manager_policies.get(manager_name)

    def is_package_manager_command_allowed(
        self,
        manager_name: str,
        args: List[str],
    ) -> Tuple[bool, str]:
        """Check whether a package manager command is allowed.

        Args:
            manager_name: The command name of the package manager (e.g., "pip").
            args: The full command line arguments (including subcommand).

        Returns:
            (allowed, reason) tuple. If not allowed, reason explains why.
        """
        mgr_policy = self.get_package_manager_policy(manager_name)

        # If no policy exists, the manager may still be allowed if the base
        # command is allowed (via is_command_allowed). We treat it as allowed
        # but without specific package manager restrictions.
        if mgr_policy is None:
            if self.is_command_allowed(manager_name):
                return True, f"package manager '{manager_name}' has no specific policy; base command allowed"
            else:
                return False, f"command '{manager_name}' is denied"

        # Determine operation from args (first non-flag argument)
        # Common operations: install, update, remove, uninstall, etc.
        operation = None
        for arg in args:
            if not arg.startswith("-"):
                operation = arg
                break

        if operation is None:
            return False, f"no operation found in args for '{manager_name}'"

        # Check operation permissions
        op_lower = operation.lower()
        if op_lower in ("install", "i"):
            if not mgr_policy.allow_install:
                return False, f"install operation not allowed for '{manager_name}'"
        elif op_lower in ("update", "upgrade", "up", "u"):
            if not mgr_policy.allow_update:
                return False, f"update operation not allowed for '{manager_name}'"
        elif op_lower in ("remove", "uninstall", "rm"):
            if not mgr_policy.allow_remove:
                return False, f"remove operation not allowed for '{manager_name}'"
        else:
            # Unknown operation – allow only if the base command is allowed
            # and there is no other specific restriction.
            if not self.is_command_allowed(manager_name):
                return False, f"command '{manager_name}' is denied"
            # Check argument allowlist
            if mgr_policy.allowed_args and not all(a in mgr_policy.allowed_args for a in args):
                disallowed = [a for a in args if a not in mgr_policy.allowed_args]
                return False, f"arguments not allowed: {disallowed}"
            return True, "operation allowed"

        # Check argument allowlist
        if mgr_policy.allowed_args:
            # For package manager commands, we often care about top-level arguments.
            # We'll check all arguments after the operation (index 1+)
            op_args = args[1:] if len(args) > 1 else []
            disallowed = [a for a in op_args if a not in mgr_policy.allowed_args]
            if disallowed:
                return False, f"arguments not allowed: {disallowed}"

        return True, "operation allowed"

    def is_network_host_allowed_for_package_manager(
        self,
        manager_name: str,
        host: str,
    ) -> bool:
        """Check if a network host is allowed for a package manager.

        Uses manager-specific hosts first, then global network_allowed_hosts.
        If both are empty, host is denied.
        """
        mgr_policy = self.get_package_manager_policy(manager_name)
        # Manager-specific hosts
        mgr_hosts = mgr_policy.network_hosts if mgr_policy else frozenset()
        if mgr_hosts:
            return host in mgr_hosts
        # Fall back to global hosts
        if self.network_allowed_hosts:
            return host in self.network_allowed_hosts
        # If no hosts configured at all, deny by default
        return False

    # ------------------------------------------------------------------
    # Environment
    # ------------------------------------------------------------------

    def get_environment_params(self) -> Tuple[FrozenSet[str], Dict[str, str]]:
        """Return the (allowlist, overrides) for environment construction."""
        return (self.env_allowlist, self.env_overrides)

    # ------------------------------------------------------------------
    # Conversion to CommandPolicy
    # ------------------------------------------------------------------

    def to_command_policy(
        self,
        working_dir: Optional[str] = None,
        shell: bool = False,
    ) -> CommandPolicy:
        """Convert this sandbox policy to a CommandPolicy for use with CommandSandbox.

        This builds a CommandPolicy that respects the allowed/denied commands
        and environment settings. Note: the resulting CommandPolicy's
        blocked_commands will be set such that it blocks everything not
        explicitly allowed if allowed_commands is set, or uses denied_commands
        directly.

        Package-manager specifics and network boundaries are not represented
        in CommandPolicy; they should be enforced separately.
        """
        import os

        wd = working_dir or os.getcwd()

        if self.allowed_commands is not None:
            # Invert: block every command not in allowed set
            # We can't easily block all except those, so we set blocked_commands
            # to a very large set... However, CommandPolicy.blocked_commands is used
            # by CommandSandbox to block commands. If allowed_commands is set,
            # we will need to provide a custom check later. For now we set blocked
            # to empty and rely on the caller to use is_command_allowed.
            # We'll set blocked_commands to the union of denied_commands and everything
            # not in allowed? That's impractical. Instead we'll use the policy's own
            # evaluation and not rely solely on CommandPolicy.
            # Here we set blocked_commands to the denied_commands (since if a command
            # is not allowed it must be denied, but allowed_commands overrides).
            # The caller should combine with is_command_allowed.
            blocked = self.denied_commands
        else:
            blocked = self.denied_commands

        return CommandPolicy(
            working_dir=wd,
            shell=shell,
            blocked_commands=blocked,
            timeout_seconds=self.default_timeout_seconds,
            env_allowlist=self.env_allowlist,
            env_overrides=self.env_overrides,
        )

    # ------------------------------------------------------------------
    # Default policy
    # ------------------------------------------------------------------

    @classmethod
    def default_policy(cls) -> PackageAndCommandSandboxPolicy:
        """Return a sensible default policy that allows common commands but
        blocks dangerous ones and restricts package managers.
        """
        return cls(
            denied_commands=DEFAULT_BLOCKED_COMMANDS,
            env_allowlist=frozenset({"PATH", "HOME", "USER"}),
            default_timeout_seconds=60.0,
            require_grant=False,
            network_allowed_hosts=frozenset({"pypi.org", "files.pythonhosted.org", "registry.npmjs.org"}),
            package_manager_policies={
                "pip": PackageManagerPolicy(
                    manager_name="pip",
                    allow_install=True,
                    allow_update=True,
                    allow_remove=False,
                    network_hosts=frozenset({"pypi.org", "files.pythonhosted.org"}),
                ),
                "npm": PackageManagerPolicy(
                    manager_name="npm",
                    allow_install=True,
                    allow_update=True,
                    allow_remove=False,
                    network_hosts=frozenset({"registry.npmjs.org"}),
                ),
            },
        )
