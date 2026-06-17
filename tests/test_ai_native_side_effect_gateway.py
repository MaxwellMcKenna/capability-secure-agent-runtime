"""
Tests for the side-effect gateway module.

Exercises success, denial/failure, serialization, and edge cases.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Generator, Optional

import pytest

from agent_environment_lab.ai_native.side_effect_gateway import (
    SIDE_EFFECT_KINDS,
    CapabilityDeniedError,
    SideEffectGateway,
    SideEffectGatewayError,
    SideEffectRequest,
    SideEffectResult,
    UnknownSideEffectKindError,
    DEFAULT_BLOCKED_NETWORK_HOSTS,
    DEFAULT_BLOCKED_BROWSER_URIS,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy, DEFAULT_BLOCKED_COMMANDS
from agent_environment_lab.ai_native.oldworld_filesystem import OldworldFilesystem
from agent_environment_lab.ai_native.oldworld_git import OldworldGit
from agent_environment_lab.ai_native.device_bus import DeviceAffordance, ResourceSnapshot, snapshot_resources


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_db_path() -> Generator[str, None, None]:
    """Create a temporary database path."""
    path = f"/tmp/test_side_effect_gateway_{uuid.uuid4().hex}.db"
    yield path
    if os.path.exists(path):
        os.remove(path)


@pytest.fixture
def wallet(temp_db_path: str) -> CapabilityWallet:
    """Create a CapabilityWallet for testing."""
    return CapabilityWallet(db_path=temp_db_path, signing_key=b"test-key-32-bytes-long!!")


@pytest.fixture
def ledger(temp_db_path: str) -> CausalLedger:
    """Create a CausalLedger for testing."""
    ledger_path = temp_db_path.replace(".db", "_ledger.db")
    return CausalLedger(db_path=ledger_path)


@pytest.fixture
def gateway(wallet: CapabilityWallet, ledger: CausalLedger) -> SideEffectGateway:
    """Create a SideEffectGateway for testing."""
    return SideEffectGateway(
        wallet=wallet,
        ledger=ledger,
    )


@pytest.fixture
def active_grant(wallet: CapabilityWallet) -> str:
    """Create an active grant for testing."""
    intent_id = f"intent_{uuid.uuid4().hex[:8]}"
    grant = wallet.issue_for_intent(
        intent_id=intent_id,
        subject="test_agent",
        adapter="side_effect_gateway",
        allowed_actions=["*"],
        granted_capabilities=["*"],
        ttl_seconds=3600,
    )
    return grant.grant_id


@pytest.fixture
def temp_dir() -> Generator[str, None, None]:
    """Create a temporary directory for filesystem tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


# ---------------------------------------------------------------------------
# Tests: Constants and basic structure
# ---------------------------------------------------------------------------


class TestConstants:
    """Test module-level constants."""

    def test_side_effect_kinds(self) -> None:
        """SIDE_EFFECT_KINDS should contain all expected kinds."""
        assert "filesystem" in SIDE_EFFECT_KINDS
        assert "command" in SIDE_EFFECT_KINDS
        assert "git" in SIDE_EFFECT_KINDS
        assert "network" in SIDE_EFFECT_KINDS
        assert "browser" in SIDE_EFFECT_KINDS
        assert "device" in SIDE_EFFECT_KINDS
        assert len(SIDE_EFFECT_KINDS) == 6

    def test_default_blocked_network_hosts(self) -> None:
        """DEFAULT_BLOCKED_NETWORK_HOSTS should include localhost addresses."""
        assert "localhost" in DEFAULT_BLOCKED_NETWORK_HOSTS
        assert "127.0.0.1" in DEFAULT_BLOCKED_NETWORK_HOSTS

    def test_default_blocked_browser_uris(self) -> None:
        """DEFAULT_BLOCKED_BROWSER_URIS should include dangerous schemes."""
        assert "file://" in DEFAULT_BLOCKED_BROWSER_URIS
        assert "about:" in DEFAULT_BLOCKED_BROWSER_URIS


# ---------------------------------------------------------------------------
# Tests: SideEffectRequest and SideEffectResult
# ---------------------------------------------------------------------------


class TestSideEffectRequest:
    """Test SideEffectRequest dataclass."""

    def test_create_request(self) -> None:
        """Should create a request with all fields."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "/tmp/test.txt"},
            grant_id="grant_123",
            intent_id="intent_456",
            actor_id="agent_789",
            metadata={"source": "test"},
        )
        assert request.kind == "filesystem"
        assert request.action == "read"
        assert request.params == {"path": "/tmp/test.txt"}
        assert request.grant_id == "grant_123"
        assert request.intent_id == "intent_456"
        assert request.actor_id == "agent_789"
        assert request.metadata == {"source": "test"}

    def test_create_request_defaults(self) -> None:
        """Should create a request with default values."""
        request = SideEffectRequest(kind="command", action="execute")
        assert request.params == {}
        assert request.grant_id is None
        assert request.intent_id is None
        assert request.actor_id is None
        assert request.metadata == {}


class TestSideEffectResult:
    """Test SideEffectResult dataclass."""

    def test_create_result_success(self) -> None:
        """Should create a success result."""
        result = SideEffectResult(
            success=True,
            kind="filesystem",
            action="read",
            data={"content": "hello"},
            event_id="evt_123",
            duration_ms=10.5,
        )
        assert result.success is True
        assert result.kind == "filesystem"
        assert result.action == "read"
        assert result.data == {"content": "hello"}
        assert result.event_id == "evt_123"
        assert result.duration_ms == 10.5
        assert result.error is None

    def test_create_result_failure(self) -> None:
        """Should create a failure result."""
        result = SideEffectResult(
            success=False,
            kind="command",
            action="execute",
            error="command not found",
        )
        assert result.success is False
        assert result.error == "command not found"
        assert result.data is None
        assert result.event_id is None
        assert result.duration_ms == 0.0


# ---------------------------------------------------------------------------
# Tests: Unknown side-effect kind
# ---------------------------------------------------------------------------


class TestUnknownKind:
    """Test handling of unknown side-effect kinds."""

    def test_execute_unknown_kind(self, gateway: SideEffectGateway) -> None:
        """Should raise UnknownSideEffectKindError for unknown kind."""
        request = SideEffectRequest(kind="unknown", action="test")
        with pytest.raises(UnknownSideEffectKindError) as exc_info:
            gateway.execute(request)
        assert "unknown" in str(exc_info.value)

    def test_check_unknown_kind(self, gateway: SideEffectGateway) -> None:
        """Should raise UnknownSideEffectKindError for unknown kind in check."""
        request = SideEffectRequest(kind="unknown", action="test")
        with pytest.raises(UnknownSideEffectKindError) as exc_info:
            gateway.check(request)
        assert "unknown" in str(exc_info.value)


# ---------------------------------------------------------------------------
# Tests: Capability denial
# ---------------------------------------------------------------------------


class TestCapabilityDenial:
    """Test capability denial scenarios."""

    def test_deny_missing_grant_id(self, gateway: SideEffectGateway) -> None:
        """Should deny every side-effect request without an explicit grant."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "/tmp/test.txt"},
            grant_id=None,
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "grant_id is required" in (result.error or "").lower()

    def test_deny_blank_grant_id(self, gateway: SideEffectGateway) -> None:
        """Should deny blank grant identifiers before any adapter dispatch."""
        request = SideEffectRequest(
            kind="command",
            action="check",
            params={"argv": ["echo", "hello"]},
            grant_id=" ",
        )
        result = gateway.check(request)
        assert result.success is False
        assert "grant_id is required" in (result.error or "").lower()

    def test_deny_no_grant(self, gateway: SideEffectGateway) -> None:
        """Should deny when grant_id is provided but grant does not exist."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            grant_id="nonexistent_grant",
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "not found" in (result.error or "").lower()

    def test_deny_revoked_grant(self, wallet: CapabilityWallet, gateway: SideEffectGateway) -> None:
        """Should deny when grant is revoked."""
        intent_id = f"intent_{uuid.uuid4().hex[:8]}"
        grant = wallet.issue_for_intent(
            intent_id=intent_id,
            subject="test_agent",
            allowed_actions=["filesystem:read"],
            ttl_seconds=3600,
        )
        wallet.revoke(grant.grant_id, reason="test revocation")

        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            grant_id=grant.grant_id,
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "revoked" in (result.error or "").lower()

    def test_deny_action_not_allowed(self, wallet: CapabilityWallet, gateway: SideEffectGateway) -> None:
        """Should deny when action is not in allowed_actions."""
        intent_id = f"intent_{uuid.uuid4().hex[:8]}"
        grant = wallet.issue_for_intent(
            intent_id=intent_id,
            subject="test_agent",
            allowed_actions=["filesystem:read"],  # only read, not write
            ttl_seconds=3600,
        )

        request = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": "/tmp/test.txt", "content": "test"},
            grant_id=grant.grant_id,
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "not in allowed_actions" in (result.error or "").lower()

    def test_deny_expired_grant(self, wallet: CapabilityWallet, gateway: SideEffectGateway) -> None:
        """Should deny when grant is expired."""
        intent_id = f"intent_{uuid.uuid4().hex[:8]}"
        grant = wallet.issue_for_intent(
            intent_id=intent_id,
            subject="test_agent",
            allowed_actions=["*"],
            ttl_seconds=0,  # expired immediately
        )

        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            grant_id=grant.grant_id,
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "expired" in (result.error or "").lower()


# ---------------------------------------------------------------------------
# Tests: Filesystem operations
# ---------------------------------------------------------------------------


class TestFilesystem:
    """Test filesystem side-effect operations."""

    def test_read_file_success(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should successfully read a file."""
        test_file = os.path.join(temp_dir, "test.txt")
        with open(test_file, "w") as f:
            f.write("hello world")

        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": test_file},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.data is not None
        # OldworldFilesystem.read_file returns a FileObject or dict
        if hasattr(result.data, "content"):
            assert result.data.content == "hello world"
        elif isinstance(result.data, dict):
            assert "content" in result.data or "text" in result.data

    def test_write_file_success(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should successfully write a file."""
        test_file = os.path.join(temp_dir, "written.txt")
        request = SideEffectRequest(
            kind="filesystem",
            action="write",
            params={"path": test_file, "content": "test content"},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert os.path.exists(test_file)
        with open(test_file) as f:
            assert f.read() == "test content"

    def test_delete_file_success(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should successfully delete a file."""
        test_file = os.path.join(temp_dir, "delete_me.txt")
        with open(test_file, "w") as f:
            f.write("delete me")

        request = SideEffectRequest(
            kind="filesystem",
            action="delete",
            params={"path": test_file},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert not os.path.exists(test_file)

    def test_list_directory(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should list directory contents."""
        # Create some files
        for i in range(3):
            with open(os.path.join(temp_dir, f"file_{i}.txt"), "w") as f:
                f.write(f"content {i}")

        request = SideEffectRequest(
            kind="filesystem",
            action="list",
            params={"path": temp_dir},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.data is not None

    def test_exists(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should check file existence."""
        test_file = os.path.join(temp_dir, "exists.txt")
        with open(test_file, "w") as f:
            f.write("exists")

        request = SideEffectRequest(
            kind="filesystem",
            action="exists",
            params={"path": test_file},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.data is not None
        assert result.data.get("exists") is True

    def test_stat(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should stat a file."""
        test_file = os.path.join(temp_dir, "stat.txt")
        with open(test_file, "w") as f:
            f.write("stat me")

        request = SideEffectRequest(
            kind="filesystem",
            action="stat",
            params={"path": test_file},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.data is not None
        assert result.data.get("is_file") is True
        assert result.data.get("size") == 7

    def test_read_nonexistent_file(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should fail when reading a nonexistent file."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "/nonexistent/path/file.txt"},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False

    def test_unknown_filesystem_action(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should fail for unknown filesystem action."""
        request = SideEffectRequest(
            kind="filesystem",
            action="unknown_action",
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False


# ---------------------------------------------------------------------------
# Tests: Command operations
# ---------------------------------------------------------------------------


class TestCommand:
    """Test command side-effect operations."""

    def test_execute_success(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should successfully execute a command."""
        request = SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["echo", "hello"]},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.data is not None
        assert result.data.get("returncode") == 0
        assert "hello" in result.data.get("stdout", "")

    def test_execute_blocked_command(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should block execution of dangerous commands."""
        request = SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["rm", "-rf", "/"]},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True  # The command is blocked, not failed
        assert result.data is not None
        assert result.data.get("blocked") is True
        assert "blocked" in result.data.get("reason", "").lower()

    def test_execute_nonexistent_command(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should handle nonexistent command gracefully."""
        request = SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["nonexistent_command_xyz"]},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True  # The sandbox returns a result even for failures
        assert result.data is not None
        # The command may return non-zero or be blocked
        assert result.data.get("returncode") != 0 or result.data.get("blocked") is True

    def test_check_command(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should check if a command would be allowed."""
        request = SideEffectRequest(
            kind="command",
            action="check",
            params={"argv": ["echo", "hello"]},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.data is not None
        assert result.data.get("blocked") is False

    def test_check_blocked_command(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should detect blocked commands in check."""
        request = SideEffectRequest(
            kind="command",
            action="check",
            params={"argv": ["rm", "-rf", "/"]},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.data is not None
        assert result.data.get("blocked") is True

    def test_unknown_command_action(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should fail for unknown command action."""
        request = SideEffectRequest(
            kind="command",
            action="unknown",
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False


# ---------------------------------------------------------------------------
# Tests: Git operations
# ---------------------------------------------------------------------------


class TestGit:
    """Test git side-effect operations."""

    def test_git_not_configured(self, wallet: CapabilityWallet, ledger: CausalLedger) -> None:
        """Should fail gracefully when git adapter is not configured."""
        gateway = SideEffectGateway(wallet=wallet, ledger=ledger)
        request = SideEffectRequest(
            kind="git",
            action="status",
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "not configured" in (result.error or "").lower()

    def test_git_operations_with_repo(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should perform git operations on a real repo."""
        # Initialize a git repo
        subprocess.run(["git", "init"], cwd=temp_dir, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@test.com"], cwd=temp_dir, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=temp_dir, capture_output=True)

        # Create a file and commit
        test_file = os.path.join(temp_dir, "test.txt")
        with open(test_file, "w") as f:
            f.write("hello")
        subprocess.run(["git", "add", "."], cwd=temp_dir, capture_output=True)
        subprocess.run(["git", "commit", "-m", "initial"], cwd=temp_dir, capture_output=True)

        # Create a gateway with git adapter
        git_adapter = OldworldGit(repo_path=temp_dir)
        gateway_with_git = SideEffectGateway(
            wallet=gateway.wallet,
            ledger=gateway.ledger,
            oldworld_git=git_adapter,
        )

        # Test is_repo
        request = SideEffectRequest(
            kind="git",
            action="is_repo",
            grant_id=active_grant,
        )
        result = gateway_with_git.execute(request)
        assert result.success is True
        assert result.data is not None
        assert result.data.get("is_repo") is True

        # Test status
        request = SideEffectRequest(
            kind="git",
            action="status",
            grant_id=active_grant,
        )
        result = gateway_with_git.execute(request)
        assert result.success is True

        # Test current_branch
        request = SideEffectRequest(
            kind="git",
            action="current_branch",
            grant_id=active_grant,
        )
        result = gateway_with_git.execute(request)
        assert result.success is True
        assert result.data is not None
        assert result.data.get("branch") is not None

        # Test log
        request = SideEffectRequest(
            kind="git",
            action="log",
            params={"limit": 5},
            grant_id=active_grant,
        )
        result = gateway_with_git.execute(request)
        assert result.success is True
        assert result.data is not None
        assert len(result.data.get("log", [])) >= 1

    def test_unknown_git_action(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should fail for unknown git action."""
        request = SideEffectRequest(
            kind="git",
            action="unknown",
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False


# ---------------------------------------------------------------------------
# Tests: Network operations
# ---------------------------------------------------------------------------


class TestNetwork:
    """Test network side-effect operations."""

    def test_blocked_localhost(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should block network requests to localhost."""
        request = SideEffectRequest(
            kind="network",
            action="http_get",
            params={"url": "http://localhost:8080/test"},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "blocked" in (result.error or "").lower()

    def test_blocked_127_0_0_1(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should block network requests to 127.0.0.1."""
        request = SideEffectRequest(
            kind="network",
            action="http_get",
            params={"url": "http://127.0.0.1:8080/test"},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "blocked" in (result.error or "").lower()

    def test_unknown_network_action(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should fail for unknown network action."""
        request = SideEffectRequest(
            kind="network",
            action="unknown",
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False


# ---------------------------------------------------------------------------
# Tests: Browser operations
# ---------------------------------------------------------------------------


class TestBrowser:
    """Test browser side-effect operations."""

    def test_blocked_file_uri(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should block browser open for file:// URIs."""
        request = SideEffectRequest(
            kind="browser",
            action="open",
            params={"uri": "file:///etc/passwd"},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "blocked" in (result.error or "").lower()

    def test_blocked_about_uri(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should block browser open for about: URIs."""
        request = SideEffectRequest(
            kind="browser",
            action="open",
            params={"uri": "about:blank"},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False
        assert "blocked" in (result.error or "").lower()

    def test_unknown_browser_action(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should fail for unknown browser action."""
        request = SideEffectRequest(
            kind="browser",
            action="unknown",
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False


# ---------------------------------------------------------------------------
# Tests: Device operations
# ---------------------------------------------------------------------------


class TestDevice:
    """Test device side-effect operations."""

    def test_snapshot(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should successfully take a device snapshot."""
        request = SideEffectRequest(
            kind="device",
            action="snapshot",
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.data is not None

    def test_list_affordances(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should list device affordances."""
        request = SideEffectRequest(
            kind="device",
            action="list_affordances",
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.data is not None
        assert isinstance(result.data, list)

    def test_unknown_device_action(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should fail for unknown device action."""
        request = SideEffectRequest(
            kind="device",
            action="unknown",
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False


# ---------------------------------------------------------------------------
# Tests: Check method
# ---------------------------------------------------------------------------


class TestCheck:
    """Test the check method."""

    def test_check_allowed(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should return allowed for a permitted action."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "/tmp/test.txt"},
            grant_id=active_grant,
        )
        result = gateway.check(request)
        assert result.success is True
        assert result.data is not None
        assert result.data.get("allowed") is True

    def test_check_denied_no_grant(self, gateway: SideEffectGateway) -> None:
        """Should return denied for a nonexistent grant."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            grant_id="nonexistent",
        )
        result = gateway.check(request)
        assert result.success is False

    def test_check_blocked_command(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should detect blocked commands in check."""
        request = SideEffectRequest(
            kind="command",
            action="check",
            params={"argv": ["rm", "-rf", "/"]},
            grant_id=active_grant,
        )
        result = gateway.check(request)
        assert result.success is True
        assert result.data is not None
        assert result.data.get("blocked") is True


# ---------------------------------------------------------------------------
# Tests: Event recording
# ---------------------------------------------------------------------------


class TestEventRecording:
    """Test that events are recorded in the causal ledger."""

    def test_event_recorded_on_success(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should record a causal event on successful operation."""
        test_file = os.path.join(temp_dir, "event_test.txt")
        with open(test_file, "w") as f:
            f.write("test")

        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": test_file},
            grant_id=active_grant,
            intent_id="test_intent",
            actor_id="test_actor",
        )
        result = gateway.execute(request)
        assert result.success is True
        assert result.event_id is not None

        # Verify the event was recorded
        event = gateway.ledger.get(result.event_id)
        assert event is not None
        assert event.event_type == "side_effect.filesystem.read"
        assert event.actor_id == "test_actor"
        assert event.intent_id == "test_intent"

    def test_event_recorded_on_failure(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should record a causal event on failed operation."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "/nonexistent"},
            grant_id=active_grant,
            intent_id="test_intent",
            actor_id="test_actor",
        )
        result = gateway.execute(request)
        assert result.success is False

        # Events are recorded even for failures (via _record_event)
        # The event_id may be None if recording failed, but the ledger should have the event
        events = gateway.ledger.list(event_type="side_effect.filesystem.read")
        assert len(events) >= 1


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases for the side-effect gateway."""

    def test_empty_params(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should handle empty params gracefully."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False  # Missing path

    def test_empty_argv(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should handle empty argv gracefully."""
        request = SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": []},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True  # Sandbox returns blocked for empty command
        assert result.data is not None
        assert result.data.get("blocked") is True

    def test_very_long_path(self, gateway: SideEffectGateway, active_grant: str) -> None:
        """Should handle very long paths gracefully."""
        long_path = "/" + "a" * 500 + "/test.txt"
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": long_path},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is False  # Path too long or nonexistent

    def test_special_characters_in_path(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should handle special characters in file paths."""
        special_path = os.path.join(temp_dir, "test file with spaces!.txt")
        with open(special_path, "w") as f:
            f.write("special")

        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": special_path},
            grant_id=active_grant,
        )
        result = gateway.execute(request)
        assert result.success is True

    def test_concurrent_requests(self, gateway: SideEffectGateway, active_grant: str, temp_dir: str) -> None:
        """Should handle concurrent requests."""
        import threading

        results: list = []
        errors: list = []

        def worker(worker_id: int) -> None:
            try:
                test_file = os.path.join(temp_dir, f"concurrent_{worker_id}.txt")
                with open(test_file, "w") as f:
                    f.write(f"worker {worker_id}")

                request = SideEffectRequest(
                    kind="filesystem",
                    action="read",
                    params={"path": test_file},
                    grant_id=active_grant,
                )
                result = gateway.execute(request)
                results.append(result)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        assert len(results) == 10
        assert all(r.success for r in results)

    def test_serialization_roundtrip(self) -> None:
        """SideEffectRequest and SideEffectResult should be JSON-serializable."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "/tmp/test.txt"},
            grant_id="grant_123",
            intent_id="intent_456",
            actor_id="agent_789",
            metadata={"source": "test"},
        )
        request_dict = {
            "kind": request.kind,
            "action": request.action,
            "params": request.params,
            "grant_id": request.grant_id,
            "intent_id": request.intent_id,
            "actor_id": request.actor_id,
            "metadata": request.metadata,
        }
        json_str = json.dumps(request_dict)
        restored = json.loads(json_str)
        assert restored["kind"] == "filesystem"
        assert restored["action"] == "read"
        assert restored["params"]["path"] == "/tmp/test.txt"

        result = SideEffectResult(
            success=True,
            kind="filesystem",
            action="read",
            data={"content": "hello"},
            event_id="evt_123",
            duration_ms=10.5,
        )
        result_dict = {
            "success": result.success,
            "kind": result.kind,
            "action": result.action,
            "data": result.data,
            "error": result.error,
            "event_id": result.event_id,
            "duration_ms": result.duration_ms,
        }
        json_str = json.dumps(result_dict)
        restored = json.loads(json_str)
        assert restored["success"] is True
        assert restored["data"]["content"] == "hello"
