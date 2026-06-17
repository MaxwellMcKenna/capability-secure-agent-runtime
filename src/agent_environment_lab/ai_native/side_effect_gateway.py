"""
Side-effect gateway: capability-checked routing for filesystem, command, git,
network, browser, and device actions.

All side-effect operations are routed through this gateway, which enforces
capability checks via a CapabilityWallet grant before allowing execution.
Every action is recorded as a causal event in the CausalLedger.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from agent_environment_lab.models import Action
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy, CommandResult
from agent_environment_lab.ai_native.oldworld_filesystem import OldworldFilesystem, FileObject, FileScanResult
from agent_environment_lab.ai_native.oldworld_git import OldworldGit, GitStatus, GitDiffSummary
from agent_environment_lab.ai_native.device_bus import DeviceAffordance, ResourceSnapshot, snapshot_resources


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SIDE_EFFECT_KINDS = frozenset({
    "filesystem",
    "command",
    "git",
    "network",
    "browser",
    "device",
})

# Default blocked network hosts (fail-safe)
DEFAULT_BLOCKED_NETWORK_HOSTS: frozenset[str] = frozenset({
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "::1",
})

# Default blocked browser URIs
DEFAULT_BLOCKED_BROWSER_URIS: frozenset[str] = frozenset({
    "file://",
    "about:",
    "chrome://",
    "edge://",
    "data:",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SideEffectGatewayError(Exception):
    """Base exception for side-effect gateway errors."""
    pass


class CapabilityDeniedError(SideEffectGatewayError):
    """Raised when a capability check fails."""
    def __init__(self, kind: str, action: str, reason: str) -> None:
        self.kind = kind
        self.action = action
        self.reason = reason
        super().__init__(f"Capability denied for {kind}.{action}: {reason}")


class UnknownSideEffectKindError(SideEffectGatewayError):
    """Raised when an unknown side-effect kind is requested."""
    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(f"Unknown side-effect kind: {kind!r}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SideEffectRequest:
    """A request to perform a side effect."""
    kind: str
    action: str
    params: Dict[str, Any] = field(default_factory=dict)
    grant_id: Optional[str] = None
    intent_id: Optional[str] = None
    actor_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SideEffectResult:
    """Result of a side-effect operation."""
    success: bool
    kind: str
    action: str
    data: Optional[Any] = None
    error: Optional[str] = None
    event_id: Optional[str] = None
    duration_ms: float = 0.0


# ---------------------------------------------------------------------------
# Side-effect gateway
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class SideEffectGateway:
    """
    Capability-checked gateway for all side-effect operations.

    Routes filesystem, command, git, network, browser, and device actions
    through a unified interface that enforces capability checks via a
    CapabilityWallet grant and records all actions as causal events.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        *,
        command_sandbox: Optional[CommandSandbox] = None,
        oldworld_filesystem: Optional[OldworldFilesystem] = None,
        oldworld_git: Optional[OldworldGit] = None,
        blocked_network_hosts: Optional[frozenset[str]] = None,
        blocked_browser_uris: Optional[frozenset[str]] = None,
        allowed_network_hosts: Optional[frozenset[str]] = None,
        allowed_browser_uris: Optional[frozenset[str]] = None,
    ) -> None:
        """
        Initialize the side-effect gateway.

        Args:
            wallet: CapabilityWallet instance for grant checking.
            ledger: CausalLedger instance for event recording.
            command_sandbox: Optional CommandSandbox instance. If None, creates a default one.
            oldworld_filesystem: Optional OldworldFilesystem instance. If None, creates a default one rooted at the current directory.
            oldworld_git: Optional OldworldGit instance. If None, creates a default one.
            blocked_network_hosts: Set of blocked network hosts. Defaults to localhost addresses.
            blocked_browser_uris: Set of blocked browser URI prefixes. Defaults to dangerous schemes.
            allowed_network_hosts: Set of explicitly allowed network hosts (overrides blocked list).
            allowed_browser_uris: Set of explicitly allowed browser URI prefixes (overrides blocked list).
        """
        self._wallet = wallet
        self._ledger = ledger
        self._command_sandbox = command_sandbox or CommandSandbox()
        self._oldworld_filesystem = oldworld_filesystem or OldworldFilesystem(".")
        self._oldworld_git = oldworld_git
        self._blocked_network_hosts = blocked_network_hosts or DEFAULT_BLOCKED_NETWORK_HOSTS
        self._blocked_browser_uris = blocked_browser_uris or DEFAULT_BLOCKED_BROWSER_URIS
        self._allowed_network_hosts = allowed_network_hosts or frozenset()
        self._allowed_browser_uris = allowed_browser_uris or frozenset()
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def execute(self, request: SideEffectRequest) -> SideEffectResult:
        """
        Execute a side-effect operation with capability checking and event recording.

        Args:
            request: SideEffectRequest describing the operation.

        Returns:
            SideEffectResult with success/failure and optional data.

        Raises:
            UnknownSideEffectKindError: If the kind is not recognized.
        """
        if request.kind not in SIDE_EFFECT_KINDS:
            raise UnknownSideEffectKindError(request.kind)

        start_time = time.time()

        # 1. Capability check.  Side effects must never execute with ambient
        # authority; even read-like probes require an explicit grant.
        try:
            self._check_capability(request)
        except CapabilityDeniedError as e:
            duration_ms = (time.time() - start_time) * 1000
            self._record_event(request, success=False, error=str(e), duration_ms=duration_ms)
            return SideEffectResult(
                success=False,
                kind=request.kind,
                action=request.action,
                error=str(e),
                duration_ms=duration_ms,
            )

        # 2. Execute the operation
        try:
            result = self._dispatch(request)
            duration_ms = (time.time() - start_time) * 1000
            event_id = self._record_event(request, success=True, data=result, duration_ms=duration_ms)
            return SideEffectResult(
                success=True,
                kind=request.kind,
                action=request.action,
                data=result,
                event_id=event_id,
                duration_ms=duration_ms,
            )
        except Exception as e:
            duration_ms = (time.time() - start_time) * 1000
            self._record_event(request, success=False, error=str(e), duration_ms=duration_ms)
            return SideEffectResult(
                success=False,
                kind=request.kind,
                action=request.action,
                error=str(e),
                duration_ms=duration_ms,
            )

    def check(self, request: SideEffectRequest) -> SideEffectResult:
        """
        Check if a side-effect operation would be allowed without executing it.

        Args:
            request: SideEffectRequest describing the operation.

        Returns:
            SideEffectResult with success=True if allowed, success=False with error if denied.
        """
        if request.kind not in SIDE_EFFECT_KINDS:
            raise UnknownSideEffectKindError(request.kind)

        try:
            self._check_capability(request)
        except CapabilityDeniedError as e:
            return SideEffectResult(
                success=False,
                kind=request.kind,
                action=request.action,
                error=str(e),
            )

        # For command sandbox, also check without executing
        if request.kind == "command":
            argv = request.params.get("argv", [])
            check_result = self._command_sandbox.check(argv)
            if check_result.blocked:
                return SideEffectResult(
                    success=False,
                    kind=request.kind,
                    action=request.action,
                    error=check_result.reason,
                )

        return SideEffectResult(
            success=True,
            kind=request.kind,
            action=request.action,
            data={"allowed": True},
        )

    # ------------------------------------------------------------------
    # Capability checking
    # ------------------------------------------------------------------

    def _check_capability(self, request: SideEffectRequest) -> None:
        """Check that the grant allows the requested side-effect action."""
        if not isinstance(request.grant_id, str) or not request.grant_id.strip():
            raise CapabilityDeniedError(
                request.kind,
                request.action,
                "grant_id is required for all side-effect operations",
            )

        try:
            grant = self._wallet.require(request.grant_id)
        except KeyError as e:
            raise CapabilityDeniedError(
                request.kind, request.action,
                f"Capability denied: {e}"
            )

        # Check grant status
        if grant.status != "active":
            raise CapabilityDeniedError(
                request.kind, request.action,
                f"grant status is '{grant.status}', not 'active'"
            )

        # Check that the grant allows this side-effect kind
        action_kind = f"{request.kind}:{request.action}"
        if "*" not in grant.allowed_actions and action_kind not in grant.allowed_actions:
            raise CapabilityDeniedError(
                request.kind, request.action,
                f"action '{action_kind}' not in allowed_actions {grant.allowed_actions}"
            )

        # Build a synthetic Action for the wallet's authorize_action
        action = Action(
            kind=action_kind,
            target_id=request.params.get("target_id", ""),
            params=request.params,
        )

        decision = self._wallet.authorize_action(
            grant_id=request.grant_id,
            action=action,
            adapter_name="side_effect_gateway",
        )

        if not decision.allowed:
            raise CapabilityDeniedError(
                request.kind, request.action,
                decision.reason
            )

    # ------------------------------------------------------------------
    # Dispatch
    # ------------------------------------------------------------------

    def _dispatch(self, request: SideEffectRequest) -> Any:
        """Dispatch a side-effect request to the appropriate handler."""
        dispatchers: Dict[str, Callable[[SideEffectRequest], Any]] = {
            "filesystem": self._handle_filesystem,
            "command": self._handle_command,
            "git": self._handle_git,
            "network": self._handle_network,
            "browser": self._handle_browser,
            "device": self._handle_device,
        }
        handler = dispatchers.get(request.kind)
        if handler is None:
            raise SideEffectGatewayError(f"No handler for kind: {request.kind}")
        return handler(request)

    # ------------------------------------------------------------------
    # Filesystem handler
    # ------------------------------------------------------------------

    def _handle_filesystem(self, request: SideEffectRequest) -> Any:
        """Handle filesystem operations."""
        action = request.action
        params = request.params

        if action == "read":
            path = params.get("path", "")
            if not path:
                raise ValueError("path is required for filesystem read")
            return self._oldworld_filesystem.read_file(path)

        elif action == "write":
            path = params.get("path", "")
            content = params.get("content", "")
            if not path:
                raise ValueError("path is required for filesystem write")
            # Write is allowed only if the grant explicitly permits it
            # (checked in _check_capability)
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write(content)
            return {"path": path, "bytes_written": len(content.encode("utf-8"))}

        elif action == "delete":
            path = params.get("path", "")
            if not path:
                raise ValueError("path is required for filesystem delete")
            if os.path.isdir(path):
                import shutil
                shutil.rmtree(path)
            else:
                os.remove(path)
            return {"path": path, "deleted": True}

        elif action == "list":
            path = params.get("path", ".")
            return self._oldworld_filesystem.scan(path)

        elif action == "exists":
            path = params.get("path", "")
            return {"exists": os.path.exists(path)}

        elif action == "stat":
            path = params.get("path", "")
            if not os.path.exists(path):
                raise FileNotFoundError(f"Path not found: {path}")
            stat = os.stat(path)
            return {
                "path": path,
                "size": stat.st_size,
                "is_dir": os.path.isdir(path),
                "is_file": os.path.isfile(path),
                "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }

        else:
            raise ValueError(f"Unknown filesystem action: {action}")

    # ------------------------------------------------------------------
    # Command handler
    # ------------------------------------------------------------------

    def _handle_command(self, request: SideEffectRequest) -> Any:
        """Handle command execution."""
        action = request.action
        params = request.params

        if action == "execute":
            argv = params.get("argv", [])
            timeout = params.get("timeout")
            grant_id = request.grant_id

            result = self._command_sandbox.run(
                argv,
                timeout=timeout,
                grant_id=grant_id,
            )
            return {
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
                "timed_out": result.timed_out,
                "blocked": result.blocked,
                "reason": result.reason,
            }

        elif action == "check":
            argv = params.get("argv", [])
            result = self._command_sandbox.check(argv)
            return {
                "blocked": result.blocked,
                "reason": result.reason,
            }

        else:
            raise ValueError(f"Unknown command action: {action}")

    # ------------------------------------------------------------------
    # Git handler
    # ------------------------------------------------------------------

    def _handle_git(self, request: SideEffectRequest) -> Any:
        """Handle git operations."""
        action = request.action
        params = request.params

        if self._oldworld_git is None:
            raise SideEffectGatewayError("Git adapter not configured")

        if action == "status":
            return dataclasses.asdict(self._oldworld_git.status())

        elif action == "diff_stat":
            base = params.get("base", "HEAD")
            return dataclasses.asdict(self._oldworld_git.diff_stat(base))

        elif action == "current_branch":
            return {"branch": self._oldworld_git.current_branch()}

        elif action == "log":
            limit = params.get("limit", 10)
            return {"log": self._oldworld_git.log(limit)}

        elif action == "is_repo":
            return {"is_repo": self._oldworld_git.is_repo()}

        elif action == "run_readonly":
            args = params.get("args", [])
            result = self._oldworld_git.run_readonly(args)
            return {
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }

        else:
            raise ValueError(f"Unknown git action: {action}")

    # ------------------------------------------------------------------
    # Network handler
    # ------------------------------------------------------------------

    def _handle_network(self, request: SideEffectRequest) -> Any:
        """Handle network operations."""
        action = request.action
        params = request.params

        if action == "http_get":
            url = params.get("url", "")
            if not url:
                raise ValueError("url is required for network http_get")
            self._validate_network_host(url)
            import urllib.request
            try:
                with urllib.request.urlopen(url, timeout=params.get("timeout", 30)) as response:
                    content = response.read().decode("utf-8", errors="replace")
                    return {
                        "status": response.status,
                        "headers": dict(response.headers),
                        "content": content,
                    }
            except Exception as e:
                raise SideEffectGatewayError(f"HTTP GET failed: {e}")

        elif action == "http_post":
            url = params.get("url", "")
            data = params.get("data", {})
            if not url:
                raise ValueError("url is required for network http_post")
            self._validate_network_host(url)
            import urllib.request
            import urllib.parse
            try:
                data_bytes = json.dumps(data).encode("utf-8")
                req = urllib.request.Request(
                    url,
                    data=data_bytes,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=params.get("timeout", 30)) as response:
                    content = response.read().decode("utf-8", errors="replace")
                    return {
                        "status": response.status,
                        "headers": dict(response.headers),
                        "content": content,
                    }
            except Exception as e:
                raise SideEffectGatewayError(f"HTTP POST failed: {e}")

        elif action == "resolve_host":
            host = params.get("host", "")
            if not host:
                raise ValueError("host is required for network resolve_host")
            import socket
            try:
                ips = socket.getaddrinfo(host, None)
                addresses = list(set(addr[4][0] for addr in ips))
                return {"host": host, "addresses": addresses}
            except Exception as e:
                raise SideEffectGatewayError(f"Host resolution failed: {e}")

        else:
            raise ValueError(f"Unknown network action: {action}")

    def _validate_network_host(self, url: str) -> None:
        """Validate that the network host is allowed."""
        from urllib.parse import urlparse
        parsed = urlparse(url)
        host = parsed.hostname or ""

        # Check if host is explicitly allowed
        if host in self._allowed_network_hosts:
            return

        # Check if host is blocked
        if host in self._blocked_network_hosts:
            raise CapabilityDeniedError(
                "network", "http_get",
                f"host '{host}' is blocked by policy"
            )

    # ------------------------------------------------------------------
    # Browser handler
    # ------------------------------------------------------------------

    def _handle_browser(self, request: SideEffectRequest) -> Any:
        """Handle browser operations."""
        action = request.action
        params = request.params

        if action == "open":
            uri = params.get("uri", "")
            if not uri:
                raise ValueError("uri is required for browser open")
            self._validate_browser_uri(uri)
            import webbrowser
            try:
                webbrowser.open(uri)
                return {"uri": uri, "opened": True}
            except Exception as e:
                raise SideEffectGatewayError(f"Browser open failed: {e}")

        elif action == "open_new_tab":
            uri = params.get("uri", "")
            if not uri:
                raise ValueError("uri is required for browser open_new_tab")
            self._validate_browser_uri(uri)
            import webbrowser
            try:
                webbrowser.open_new_tab(uri)
                return {"uri": uri, "opened": True}
            except Exception as e:
                raise SideEffectGatewayError(f"Browser open_new_tab failed: {e}")

        else:
            raise ValueError(f"Unknown browser action: {action}")

    def _validate_browser_uri(self, uri: str) -> None:
        """Validate that the browser URI is allowed."""
        # Check if URI is explicitly allowed
        for allowed_prefix in self._allowed_browser_uris:
            if uri.startswith(allowed_prefix):
                return

        # Check if URI is blocked
        for blocked_prefix in self._blocked_browser_uris:
            if uri.startswith(blocked_prefix):
                raise CapabilityDeniedError(
                    "browser", "open",
                    f"URI scheme '{blocked_prefix}' is blocked by policy"
                )

    # ------------------------------------------------------------------
    # Device handler
    # ------------------------------------------------------------------

    def _handle_device(self, request: SideEffectRequest) -> Any:
        """Handle device operations."""
        action = request.action
        params = request.params

        if action == "snapshot":
            return dataclasses.asdict(snapshot_resources())

        elif action == "list_affordances":
            return [dataclasses.asdict(a) for a in DeviceAffordance.list_all()]

        elif action == "get_affordance":
            name = params.get("name", "")
            if not name:
                raise ValueError("name is required for device get_affordance")
            affordance = DeviceAffordance.get(name)
            if affordance is None:
                raise SideEffectGatewayError(f"Device affordance not found: {name}")
            return dataclasses.asdict(affordance)

        else:
            raise ValueError(f"Unknown device action: {action}")

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_event(
        self,
        request: SideEffectRequest,
        success: bool,
        data: Any = None,
        error: Optional[str] = None,
        duration_ms: float = 0.0,
    ) -> Optional[str]:
        """Record a causal event for the side-effect operation."""
        try:
            event = self._ledger.append(
                event_type=f"side_effect.{request.kind}.{request.action}",
                actor_id=request.actor_id or "unknown",
                intent_id=request.intent_id or "unknown",
                object_ref=f"ai://side_effect/{request.kind}",
                authority_ref=f"ai://grant/{request.grant_id}" if request.grant_id else "ai://grant/none",
                evidence={
                    "params": request.params,
                    "metadata": request.metadata,
                    "success": success,
                    "duration_ms": duration_ms,
                },
                after_state={"result": data} if success else {"error": error},
                metadata={
                    "side_effect_kind": request.kind,
                    "side_effect_action": request.action,
                    "grant_id": request.grant_id,
                },
            )
            return event.event_id
        except Exception:
            # Event recording should not fail the operation
            return None

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def wallet(self) -> CapabilityWallet:
        return self._wallet

    @property
    def ledger(self) -> CausalLedger:
        return self._ledger

    @property
    def command_sandbox(self) -> CommandSandbox:
        return self._command_sandbox

    @property
    def oldworld_filesystem(self) -> OldworldFilesystem:
        return self._oldworld_filesystem

    @property
    def oldworld_git(self) -> Optional[OldworldGit]:
        return self._oldworld_git
