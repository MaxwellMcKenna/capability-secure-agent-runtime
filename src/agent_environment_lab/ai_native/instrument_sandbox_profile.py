"""
Instrument sandbox profile: typed boundaries for instrument execution.

Defines InstrumentSandboxProfile with command, filesystem, network,
package, environment, and device boundaries; an enforcer that validates
actions against a profile; and serialization helpers.

Used by the instrument runtime to restrict what an instrument may do
during execution.
"""

from __future__ import annotations

import fnmatch
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class InstrumentSandboxError(Exception):
    """Base exception for instrument sandbox profile errors."""
    pass


class SandboxPolicyViolation(InstrumentSandboxError):
    """Raised when a requested action violates the sandbox profile."""
    def __init__(self, action_kind: str, detail: str) -> None:
        self.action_kind = action_kind
        self.detail = detail
        super().__init__(f"Sandbox policy violation on {action_kind}: {detail}")


class InvalidProfileError(InstrumentSandboxError):
    """Raised when a profile configuration is invalid."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class InstrumentSandboxProfile:
    """Boundaries attached to an instrument for execution.

    All denied by default. If an allowed list is non-empty, only those
    entries are permitted unless explicitly blocked. An exact match of
    \"*\" in an allowed list means everything is allowed (subject to
    the blocked list).

    Blocked entries always take precedence over allowed entries.
    """

    profile_id: str
    allowed_commands: List[str] = field(default_factory=list)
    blocked_commands: List[str] = field(default_factory=list)
    filesystem_read_paths: List[str] = field(default_factory=list)
    filesystem_write_paths: List[str] = field(default_factory=list)
    filesystem_delete_paths: List[str] = field(default_factory=list)
    network_allowed_hosts: List[str] = field(default_factory=list)
    network_blocked_hosts: List[str] = field(default_factory=list)
    allowed_packages: List[str] = field(default_factory=list)
    environment_allowlist: List[str] = field(default_factory=list)
    device_allowed_affordances: List[str] = field(default_factory=list)
    timeout_seconds: Optional[float] = None
    max_memory_bytes: Optional[int] = None
    max_processes: Optional[int] = None
    allow_shell: bool = False

    def validate(self) -> None:
        """Validate profile fields; raises InvalidProfileError on failure."""
        if not self.profile_id.strip():
            raise InvalidProfileError("profile_id must be non-empty")

        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise InvalidProfileError("timeout_seconds must be positive if set")

        if self.max_memory_bytes is not None and self.max_memory_bytes <= 0:
            raise InvalidProfileError("max_memory_bytes must be positive if set")

        if self.max_processes is not None and self.max_processes <= 0:
            raise InvalidProfileError("max_processes must be positive if set")

        # Validate pattern lists (no nested ".." etc., but we keep simple)
        for attr_name in [
            "allowed_commands", "blocked_commands",
            "filesystem_read_paths", "filesystem_write_paths", "filesystem_delete_paths",
            "network_allowed_hosts", "network_blocked_hosts",
            "allowed_packages", "environment_allowlist", "device_allowed_affordances",
        ]:
            lst = getattr(self, attr_name)
            if not isinstance(lst, list):
                raise InvalidProfileError(f"{attr_name} must be a list")
            for item in lst:
                if not isinstance(item, str) or not item.strip():
                    raise InvalidProfileError(f"Items in {attr_name} must be non-empty strings")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize the profile to a dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "InstrumentSandboxProfile":
        """Create a profile from a dictionary."""
        # Ensure lists are correctly typed
        result = cls(
            profile_id=data["profile_id"],
            allowed_commands=list(data.get("allowed_commands", [])),
            blocked_commands=list(data.get("blocked_commands", [])),
            filesystem_read_paths=list(data.get("filesystem_read_paths", [])),
            filesystem_write_paths=list(data.get("filesystem_write_paths", [])),
            filesystem_delete_paths=list(data.get("filesystem_delete_paths", [])),
            network_allowed_hosts=list(data.get("network_allowed_hosts", [])),
            network_blocked_hosts=list(data.get("network_blocked_hosts", [])),
            allowed_packages=list(data.get("allowed_packages", [])),
            environment_allowlist=list(data.get("environment_allowlist", [])),
            device_allowed_affordances=list(data.get("device_allowed_affordances", [])),
            timeout_seconds=data.get("timeout_seconds"),
            max_memory_bytes=data.get("max_memory_bytes"),
            max_processes=data.get("max_processes"),
            allow_shell=data.get("allow_shell", False),
        )
        result.validate()
        return result


# ---------------------------------------------------------------------------
# Enforcer
# ---------------------------------------------------------------------------

class InstrumentSandboxEnforcer:
    """Enforces a sandbox profile against requested actions.

    Supports commands, filesystem (read/write/delete), network hosts,
    packages, environment variables, and device affordances.
    """

    def __init__(self, profile: InstrumentSandboxProfile) -> None:
        self._profile = profile
        profile.validate()

    @property
    def profile(self) -> InstrumentSandboxProfile:
        return self._profile

    # ---- Command ----

    def check_command(self, argv: List[str]) -> Tuple[bool, str]:
        """Check if a command (argv[0]) is allowed.

        Returns (allowed, reason).
        """
        if not argv:
            return False, "empty command"
        cmd = argv[0]
        # Blocked commands always deny
        if _matches_any(cmd, self._profile.blocked_commands, exact=False):
            return False, f"command '{cmd}' is blocked"
        # If allowed list is empty, deny all unless wildcard present
        if not self._profile.allowed_commands:
            return False, f"no allowed commands; '{cmd}' denied"
        # If wildcard is present in allowed list, allow (unless blocked)
        if "*" in self._profile.allowed_commands:
            return True, "allowed by wildcard"
        if _matches_any(cmd, self._profile.allowed_commands, exact=False):
            return True, "allowed"
        return False, f"command '{cmd}' not in allowed list"

    # ---- Filesystem ----

    def check_filesystem_read(self, path: str) -> Tuple[bool, str]:
        """Check if reading from a path is allowed."""
        return self._check_path(path, self._profile.filesystem_read_paths, "read")

    def check_filesystem_write(self, path: str) -> Tuple[bool, str]:
        """Check if writing to a path is allowed."""
        return self._check_path(path, self._profile.filesystem_write_paths, "write")

    def check_filesystem_delete(self, path: str) -> Tuple[bool, str]:
        """Check if deleting a path is allowed."""
        return self._check_path(path, self._profile.filesystem_delete_paths, "delete")

    def _check_path(
        self,
        path: str,
        allowed_prefixes: List[str],
        action: str,
    ) -> Tuple[bool, str]:
        """Generic filesystem path check.

        If allowed_prefixes is empty, deny all.
        If it contains \"*\", allow all.
        Otherwise, path must start with one of the prefixes.
        """
        if not allowed_prefixes:
            return False, f"no {action} paths allowed; '{path}' denied"
        if "*" in allowed_prefixes:
            return True, "allowed by wildcard"
        # Simple prefix matching (avoids path traversal bypass by normalizing? we keep simple)
        for prefix in allowed_prefixes:
            if path.startswith(prefix):
                return True, f"allowed under prefix '{prefix}'"
        return False, f"'{path}' not allowed for {action}"

    # ---- Network ----

    def check_network_host(self, host: str) -> Tuple[bool, str]:
        """Check if network access to *host* is allowed."""
        # Blocked hosts always deny
        if _matches_any(host, self._profile.network_blocked_hosts, exact=True):
            return False, f"host '{host}' is blocked"
        if not self._profile.network_allowed_hosts:
            return False, f"no network hosts allowed; '{host}' denied"
        if "*" in self._profile.network_allowed_hosts:
            return True, "allowed by wildcard"
        if _matches_any(host, self._profile.network_allowed_hosts, exact=True):
            return True, "allowed"
        return False, f"host '{host}' not in allowed list"

    # ---- Packages ----

    def check_package(self, package: str) -> Tuple[bool, str]:
        """Check if importing a Python package is allowed."""
        if not self._profile.allowed_packages:
            return False, f"no packages allowed; '{package}' denied"
        if "*" in self._profile.allowed_packages:
            return True, "allowed by wildcard"
        if _matches_any(package, self._profile.allowed_packages, exact=False):
            return True, "allowed"
        return False, f"package '{package}' not in allowed list"

    # ---- Environment ----

    def check_environment_var(self, name: str) -> Tuple[bool, str]:
        """Check if an environment variable name is allowed to be accessed/set."""
        if not self._profile.environment_allowlist:
            return False, f"no environment variables allowed; '{name}' denied"
        if "*" in self._profile.environment_allowlist:
            return True, "allowed by wildcard"
        if _matches_any(name, self._profile.environment_allowlist, exact=True):
            return True, "allowed"
        return False, f"environment variable '{name}' not in allowlist"

    # ---- Device ----

    def check_device_affordance(self, affordance: str) -> Tuple[bool, str]:
        """Check if a device affordance is allowed."""
        if not self._profile.device_allowed_affordances:
            return False, f"no device affordances allowed; '{affordance}' denied"
        if "*" in self._profile.device_allowed_affordances:
            return True, "allowed by wildcard"
        if _matches_any(affordance, self._profile.device_allowed_affordances, exact=True):
            return True, "allowed"
        return False, f"device affordance '{affordance}' not in allowed list"

    # ---- Generic enforcement ----

    def enforce(self, action_kind: str, action: str, params: Dict[str, Any]) -> None:
        """Enforce the profile against an action; raises SandboxPolicyViolation.

        action_kind: one of 'command', 'filesystem', 'network', 'package',
                     'environment', 'device'.
        """
        if action_kind == "command":
            argv = params.get("argv", [])
            ok, reason = self.check_command(argv)
        elif action_kind == "filesystem":
            fs_action = action
            path = params.get("path", "")
            if fs_action == "read":
                ok, reason = self.check_filesystem_read(path)
            elif fs_action == "write":
                ok, reason = self.check_filesystem_write(path)
            elif fs_action == "delete":
                ok, reason = self.check_filesystem_delete(path)
            else:
                raise InstrumentSandboxError(f"Unknown filesystem action: {fs_action}")
        elif action_kind == "network":
            host = params.get("host", "")
            ok, reason = self.check_network_host(host)
        elif action_kind == "package":
            pkg = params.get("package", "")
            ok, reason = self.check_package(pkg)
        elif action_kind == "environment":
            name = params.get("name", "")
            ok, reason = self.check_environment_var(name)
        elif action_kind == "device":
            affordance = params.get("affordance", "")
            ok, reason = self.check_device_affordance(affordance)
        else:
            raise InstrumentSandboxError(f"Unknown action kind: {action_kind}")

        if not ok:
            raise SandboxPolicyViolation(action_kind, reason)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _matches_any(value: str, patterns: List[str], exact: bool = True) -> bool:
    """Return True if value matches any pattern in the list.

    If exact is True, uses equality; otherwise uses fnmatch (glob style).
    """
    if exact:
        return value in set(patterns)
    return any(fnmatch.fnmatchcase(value, pattern) for pattern in patterns)
