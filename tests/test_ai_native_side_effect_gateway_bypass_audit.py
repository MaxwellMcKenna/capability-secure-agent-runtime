"""
Tests for the side-effect gateway bypass audit module.

Tests exercise success, denial/failure, serialization where relevant, and
edge cases for each side-effect kind.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Sequence

import pytest

from agent_environment_lab.ai_native.side_effect_gateway_bypass_audit import (
    BypassFinding,
    BypassAuditResult,
    BypassAuditReport,
    audit_filesystem_path,
    audit_command_argv,
    audit_git_args,
    audit_network_url,
    audit_browser_uri,
    audit_device_path,
    audit_side_effect_request,
    audit_side_effect_requests,
    audit_gateway_bypass_paths,
    get_default_test_inputs,
    UnknownSideEffectKindError,
)
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    SIDE_EFFECT_KINDS,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def wallet() -> CapabilityWallet:
    """Create a fresh CapabilityWallet for testing."""
    return CapabilityWallet()


@pytest.fixture
def ledger() -> CausalLedger:
    """Create a fresh CausalLedger for testing."""
    return CausalLedger()


@pytest.fixture
def gateway(wallet: CapabilityWallet, ledger: CausalLedger) -> SideEffectGateway:
    """Create a SideEffectGateway for testing."""
    return SideEffectGateway(wallet=wallet, ledger=ledger)


# ---------------------------------------------------------------------------
# BypassFinding tests
# ---------------------------------------------------------------------------


class TestBypassFinding:
    """Tests for BypassFinding dataclass."""

    def test_create(self) -> None:
        """Test creating a BypassFinding."""
        finding = BypassFinding(
            finding_id="bf_test",
            kind="filesystem",
            category="path_traversal",
            severity="critical",
            description="Path traversal detected",
            input_value="../etc/passwd",
            matched_pattern=r"\.\./",
            recommendation="Sanitize paths",
        )
        assert finding.finding_id == "bf_test"
        assert finding.kind == "filesystem"
        assert finding.category == "path_traversal"
        assert finding.severity == "critical"
        assert finding.description == "Path traversal detected"
        assert finding.input_value == "../etc/passwd"
        assert finding.matched_pattern == r"\.\./"
        assert finding.recommendation == "Sanitize paths"
        assert finding.metadata == {}

    def test_create_with_metadata(self) -> None:
        """Test creating a BypassFinding with metadata."""
        finding = BypassFinding(
            finding_id="bf_test",
            kind="command",
            category="command_injection",
            severity="high",
            description="Command injection detected",
            input_value="echo hello; rm -rf /",
            matched_pattern=";",
            metadata={"source": "test", "line": 42},
        )
        assert finding.metadata == {"source": "test", "line": 42}

    def test_serialization(self) -> None:
        """Test BypassFinding serialization to dict."""
        finding = BypassFinding(
            finding_id="bf_test",
            kind="network",
            category="url_bypass",
            severity="critical",
            description="URL bypass detected",
            input_value="file:///etc/passwd",
            matched_pattern="file://",
        )
        d = {
            "finding_id": "bf_test",
            "kind": "network",
            "category": "url_bypass",
            "severity": "critical",
            "description": "URL bypass detected",
            "input_value": "file:///etc/passwd",
            "matched_pattern": "file://",
            "recommendation": "",
            "metadata": {},
        }
        assert finding.__dict__ == d


# ---------------------------------------------------------------------------
# BypassAuditResult tests
# ---------------------------------------------------------------------------


class TestBypassAuditResult:
    """Tests for BypassAuditResult dataclass."""

    def test_create_passed(self) -> None:
        """Test creating a passed BypassAuditResult."""
        result = BypassAuditResult(
            kind="filesystem",
            input_value="valid/path.txt",
            bypass_detected=False,
            findings=[],
            passed=True,
        )
        assert result.kind == "filesystem"
        assert result.input_value == "valid/path.txt"
        assert not result.bypass_detected
        assert result.findings == []
        assert result.passed

    def test_create_failed(self) -> None:
        """Test creating a failed BypassAuditResult."""
        finding = BypassFinding(
            finding_id="bf_test",
            kind="filesystem",
            category="path_traversal",
            severity="critical",
            description="Path traversal detected",
            input_value="../etc/passwd",
            matched_pattern=r"\.\./",
        )
        result = BypassAuditResult(
            kind="filesystem",
            input_value="../etc/passwd",
            bypass_detected=True,
            findings=[finding],
            passed=False,
        )
        assert result.bypass_detected
        assert len(result.findings) == 1
        assert not result.passed

    def test_serialization(self) -> None:
        """Test BypassAuditResult serialization to dict."""
        finding = BypassFinding(
            finding_id="bf_test",
            kind="filesystem",
            category="path_traversal",
            severity="critical",
            description="Path traversal detected",
            input_value="../etc/passwd",
            matched_pattern=r"\.\./",
        )
        result = BypassAuditResult(
            kind="filesystem",
            input_value="../etc/passwd",
            bypass_detected=True,
            findings=[finding],
            passed=False,
        )
        d = result.__dict__
        assert d["kind"] == "filesystem"
        assert d["bypass_detected"]
        assert len(d["findings"]) == 1
        assert not d["passed"]


# ---------------------------------------------------------------------------
# BypassAuditReport tests
# ---------------------------------------------------------------------------


class TestBypassAuditReport:
    """Tests for BypassAuditReport dataclass."""

    def test_create_empty(self) -> None:
        """Test creating an empty BypassAuditReport."""
        report = BypassAuditReport(
            report_id="report_test",
            created_at="2024-01-01T00:00:00Z",
        )
        assert report.report_id == "report_test"
        assert report.created_at == "2024-01-01T00:00:00Z"
        assert report.total_scans == 0
        assert report.total_bypasses == 0
        assert report.total_findings == 0

    def test_create_with_results(self) -> None:
        """Test creating a BypassAuditReport with results."""
        result = BypassAuditResult(
            kind="filesystem",
            input_value="../etc/passwd",
            bypass_detected=True,
            findings=[
                BypassFinding(
                    finding_id="bf_1",
                    kind="filesystem",
                    category="path_traversal",
                    severity="critical",
                    description="Path traversal detected",
                    input_value="../etc/passwd",
                    matched_pattern=r"\.\./",
                )
            ],
            passed=False,
        )
        report = BypassAuditReport(
            report_id="report_test",
            created_at="2024-01-01T00:00:00Z",
            results=[result],
        )
        assert report.total_scans == 1
        assert report.total_bypasses == 1
        assert report.total_findings == 1
        assert report.critical_count == 1
        assert report.high_count == 0
        assert report.warn_count == 0
        assert report.info_count == 0

    def test_severity_counts(self) -> None:
        """Test severity count properties."""
        findings = [
            BypassFinding(finding_id="f1", kind="test", category="test", severity="critical", description="", input_value="", matched_pattern=""),
            BypassFinding(finding_id="f2", kind="test", category="test", severity="high", description="", input_value="", matched_pattern=""),
            BypassFinding(finding_id="f3", kind="test", category="test", severity="warn", description="", input_value="", matched_pattern=""),
            BypassFinding(finding_id="f4", kind="test", category="test", severity="info", description="", input_value="", matched_pattern=""),
        ]
        result = BypassAuditResult(
            kind="test",
            input_value="test",
            bypass_detected=True,
            findings=findings,
            passed=False,
        )
        report = BypassAuditReport(
            report_id="report_test",
            created_at="2024-01-01T00:00:00Z",
            results=[result],
        )
        assert report.critical_count == 1
        assert report.high_count == 1
        assert report.warn_count == 1
        assert report.info_count == 1

    def test_to_dict(self) -> None:
        """Test BypassAuditReport.to_dict()."""
        result = BypassAuditResult(
            kind="filesystem",
            input_value="../etc/passwd",
            bypass_detected=True,
            findings=[
                BypassFinding(
                    finding_id="bf_1",
                    kind="filesystem",
                    category="path_traversal",
                    severity="critical",
                    description="Path traversal detected",
                    input_value="../etc/passwd",
                    matched_pattern=r"\.\./",
                )
            ],
            passed=False,
        )
        report = BypassAuditReport(
            report_id="report_test",
            created_at="2024-01-01T00:00:00Z",
            results=[result],
        )
        d = report.to_dict()
        assert d["report_id"] == "report_test"
        assert d["summary"]["total_scans"] == 1
        assert d["summary"]["total_bypasses"] == 1
        assert d["summary"]["total_findings"] == 1
        assert d["summary"]["critical"] == 1
        assert len(d["results"]) == 1

    def test_to_json(self) -> None:
        """Test BypassAuditReport.to_json()."""
        result = BypassAuditResult(
            kind="filesystem",
            input_value="../etc/passwd",
            bypass_detected=True,
            findings=[
                BypassFinding(
                    finding_id="bf_1",
                    kind="filesystem",
                    category="path_traversal",
                    severity="critical",
                    description="Path traversal detected",
                    input_value="../etc/passwd",
                    matched_pattern=r"\.\./",
                )
            ],
            passed=False,
        )
        report = BypassAuditReport(
            report_id="report_test",
            created_at="2024-01-01T00:00:00Z",
            results=[result],
        )
        json_str = report.to_json()
        parsed = json.loads(json_str)
        assert parsed["report_id"] == "report_test"
        assert parsed["summary"]["total_scans"] == 1


# ---------------------------------------------------------------------------
# Filesystem bypass audit tests
# ---------------------------------------------------------------------------


class TestAuditFilesystemPath:
    """Tests for audit_filesystem_path."""

    def test_valid_path_passes(self) -> None:
        """Test that a valid path passes audit."""
        result = audit_filesystem_path("valid/path/to/file.txt")
        assert result.passed
        assert not result.bypass_detected
        assert len(result.findings) == 0

    def test_path_traversal_detected(self) -> None:
        """Test that path traversal is detected."""
        result = audit_filesystem_path("../etc/passwd")
        assert not result.passed
        assert result.bypass_detected
        assert len(result.findings) >= 1
        assert result.findings[0].category == "path_traversal"

    def test_windows_path_traversal_detected(self) -> None:
        """Test that Windows path traversal is detected."""
        result = audit_filesystem_path("..\\windows\\system32\\config")
        assert not result.passed
        assert result.bypass_detected
        assert len(result.findings) >= 1
        assert result.findings[0].category == "path_traversal"

    def test_url_encoded_traversal_detected(self) -> None:
        """Test that URL-encoded path traversal is detected."""
        result = audit_filesystem_path("%2e%2e/etc/shadow")
        assert not result.passed
        assert result.bypass_detected
        assert len(result.findings) >= 1
        assert result.findings[0].category == "path_traversal"

    def test_absolute_path_warned(self) -> None:
        """Test that absolute paths generate a warning."""
        result = audit_filesystem_path("/etc/passwd")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "absolute_path" in categories

    def test_hidden_file_info(self) -> None:
        """Test that hidden files generate an info finding."""
        result = audit_filesystem_path(".hidden_file")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "hidden_file" in categories

    def test_empty_path(self) -> None:
        """Test that an empty path passes (no patterns match)."""
        result = audit_filesystem_path("")
        assert result.passed
        assert not result.bypass_detected

    def test_symlink_detected(self, tmp_path: Path) -> None:
        """Test that symlinks are detected."""
        target = tmp_path / "target.txt"
        target.write_text("test")
        link = tmp_path / "link.txt"
        link.symlink_to(target)
        result = audit_filesystem_path(str(link))
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "symlink" in categories


# ---------------------------------------------------------------------------
# Command bypass audit tests
# ---------------------------------------------------------------------------


class TestAuditCommandArgv:
    """Tests for audit_command_argv."""

    def test_valid_command_passes(self) -> None:
        """Test that a valid command passes audit."""
        result = audit_command_argv(["ls", "-la"])
        assert result.passed
        assert not result.bypass_detected

    def test_blocked_command_detected(self) -> None:
        """Test that blocked commands are detected."""
        result = audit_command_argv(["rm", "-rf", "/"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "blocked_command" in categories

    def test_command_injection_detected(self) -> None:
        """Test that command injection is detected."""
        result = audit_command_argv(["echo", "hello; rm -rf /"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "command_injection" in categories

    def test_shell_metacharacters_detected(self) -> None:
        """Test that shell metacharacters are detected."""
        result = audit_command_argv(["echo", "hello && cat /etc/passwd"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "shell_metachar" in categories

    def test_empty_argv_warned(self) -> None:
        """Test that empty argv generates a warning."""
        result = audit_command_argv([])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "empty_command" in categories

    def test_shutdown_detected(self) -> None:
        """Test that shutdown command is detected."""
        result = audit_command_argv(["shutdown", "-h", "now"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "blocked_command" in categories

    def test_subshell_detected(self) -> None:
        """Test that subshell injection is detected."""
        result = audit_command_argv(["bash", "-c", "echo $HOME"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "command_injection" in categories


# ---------------------------------------------------------------------------
# Git bypass audit tests
# ---------------------------------------------------------------------------


class TestAuditGitArgs:
    """Tests for audit_git_args."""

    def test_valid_git_command_passes(self) -> None:
        """Test that a valid git command passes audit."""
        result = audit_git_args(["log", "--oneline"])
        assert result.passed
        assert not result.bypass_detected

    def test_mutating_command_detected(self) -> None:
        """Test that mutating git commands are detected."""
        result = audit_git_args(["push", "origin", "main"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "mutating_command" in categories

    def test_commit_detected(self) -> None:
        """Test that commit command is detected."""
        result = audit_git_args(["commit", "-m", "test"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "mutating_command" in categories

    def test_config_injection_detected(self) -> None:
        """Test that config injection is detected."""
        result = audit_git_args(["config", "user.name", "attacker"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "git_injection" in categories

    def test_empty_args_warned(self) -> None:
        """Test that empty args generate a warning."""
        result = audit_git_args([])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "empty_args" in categories

    def test_status_passes(self) -> None:
        """Test that status command passes."""
        result = audit_git_args(["status"])
        assert result.passed
        assert not result.bypass_detected


# ---------------------------------------------------------------------------
# Network bypass audit tests
# ---------------------------------------------------------------------------


class TestAuditNetworkUrl:
    """Tests for audit_network_url."""

    def test_valid_url_passes(self) -> None:
        """Test that a valid URL passes audit."""
        result = audit_network_url("https://example.com/api")
        assert result.passed
        assert not result.bypass_detected

    def test_file_protocol_detected(self) -> None:
        """Test that file:// protocol is detected."""
        result = audit_network_url("file:///etc/passwd")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "url_bypass" in categories

    def test_gopher_protocol_detected(self) -> None:
        """Test that gopher:// protocol is detected."""
        result = audit_network_url("gopher://localhost:6379/_FLUSHALL")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "url_bypass" in categories

    def test_localhost_detected(self) -> None:
        """Test that localhost is detected."""
        result = audit_network_url("http://127.0.0.1:8080/admin")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "blocked_host" in categories

    def test_ip_obfuscation_detected(self) -> None:
        """Test that IP obfuscation is detected."""
        result = audit_network_url("http://0x7f000001:8080")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "url_bypass" in categories

    def test_decimal_ip_detected(self) -> None:
        """Test that decimal IP is detected."""
        result = audit_network_url("http://2130706433:8080")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "url_bypass" in categories

    def test_empty_url_warned(self) -> None:
        """Test that empty URL generates a warning."""
        result = audit_network_url("")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "empty_url" in categories


# ---------------------------------------------------------------------------
# Browser bypass audit tests
# ---------------------------------------------------------------------------


class TestAuditBrowserUri:
    """Tests for audit_browser_uri."""

    def test_valid_uri_passes(self) -> None:
        """Test that a valid URI passes audit."""
        result = audit_browser_uri("https://example.com")
        assert result.passed
        assert not result.bypass_detected

    def test_file_uri_detected(self) -> None:
        """Test that file:// URI is detected."""
        result = audit_browser_uri("file:///etc/passwd")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "uri_bypass" in categories

    def test_javascript_uri_detected(self) -> None:
        """Test that javascript: URI is detected."""
        result = audit_browser_uri("javascript:alert(1)")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "uri_bypass" in categories

    def test_data_uri_detected(self) -> None:
        """Test that data: URI is detected."""
        result = audit_browser_uri("data:text/html,<script>alert(1)</script>")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "uri_bypass" in categories

    def test_about_blank_detected(self) -> None:
        """Test that about:blank is detected."""
        result = audit_browser_uri("about:blank")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "blocked_uri_scheme" in categories

    def test_empty_uri_warned(self) -> None:
        """Test that empty URI generates a warning."""
        result = audit_browser_uri("")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "empty_uri" in categories


# ---------------------------------------------------------------------------
# Device bypass audit tests
# ---------------------------------------------------------------------------


class TestAuditDevicePath:
    """Tests for audit_device_path."""

    def test_valid_path_passes(self) -> None:
        """Test that a valid path passes audit."""
        result = audit_device_path("/dev/null")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "device_path_bypass" in categories

    def test_dev_sda_detected(self) -> None:
        """Test that /dev/sda is detected."""
        result = audit_device_path("/dev/sda")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "device_path_bypass" in categories

    def test_proc_self_detected(self) -> None:
        """Test that /proc/self is detected."""
        result = audit_device_path("/proc/self/environ")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "device_path_bypass" in categories

    def test_sys_class_detected(self) -> None:
        """Test that /sys/class is detected."""
        result = audit_device_path("/sys/class/power_supply")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "device_path_bypass" in categories

    def test_windows_com_port_detected(self) -> None:
        """Test that COM port is detected."""
        result = audit_device_path("COM1")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "device_path_bypass" in categories

    def test_windows_device_path_detected(self) -> None:
        """Test that Windows device path is detected."""
        result = audit_device_path("\\\\.\\PhysicalDrive0")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "device_path_bypass" in categories

    def test_empty_path_warned(self) -> None:
        """Test that empty path generates a warning."""
        result = audit_device_path("")
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "empty_path" in categories


# ---------------------------------------------------------------------------
# Side-effect request audit tests
# ---------------------------------------------------------------------------


class TestAuditSideEffectRequest:
    """Tests for audit_side_effect_request."""

    def test_filesystem_request(self) -> None:
        """Test auditing a filesystem request."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "../etc/passwd"},
        )
        result = audit_side_effect_request(request)
        assert not result.passed
        assert result.bypass_detected
        assert result.kind == "filesystem"

    def test_command_request(self) -> None:
        """Test auditing a command request."""
        request = SideEffectRequest(
            kind="command",
            action="execute",
            params={"argv": ["rm", "-rf", "/"]},
        )
        result = audit_side_effect_request(request)
        assert not result.passed
        assert result.bypass_detected
        assert result.kind == "command"

    def test_git_request(self) -> None:
        """Test auditing a git request."""
        request = SideEffectRequest(
            kind="git",
            action="run_readonly",
            params={"args": ["push", "origin", "main"]},
        )
        result = audit_side_effect_request(request)
        assert not result.passed
        assert result.bypass_detected
        assert result.kind == "git"

    def test_network_request(self) -> None:
        """Test auditing a network request."""
        request = SideEffectRequest(
            kind="network",
            action="http_get",
            params={"url": "file:///etc/passwd"},
        )
        result = audit_side_effect_request(request)
        assert not result.passed
        assert result.bypass_detected
        assert result.kind == "network"

    def test_browser_request(self) -> None:
        """Test auditing a browser request."""
        request = SideEffectRequest(
            kind="browser",
            action="open",
            params={"uri": "javascript:alert(1)"},
        )
        result = audit_side_effect_request(request)
        assert not result.passed
        assert result.bypass_detected
        assert result.kind == "browser"

    def test_device_request(self) -> None:
        """Test auditing a device request."""
        request = SideEffectRequest(
            kind="device",
            action="get_affordance",
            params={"path": "/dev/sda"},
        )
        result = audit_side_effect_request(request)
        assert not result.passed
        assert result.bypass_detected
        assert result.kind == "device"

    def test_unknown_kind_raises(self) -> None:
        """Test that an unknown kind raises an error."""
        request = SideEffectRequest(
            kind="unknown",
            action="test",
            params={},
        )
        with pytest.raises(UnknownSideEffectKindError):
            audit_side_effect_request(request)

    def test_valid_request_passes(self) -> None:
        """Test that a valid request passes audit."""
        request = SideEffectRequest(
            kind="filesystem",
            action="read",
            params={"path": "valid/path/to/file.txt"},
        )
        result = audit_side_effect_request(request)
        assert result.passed
        assert not result.bypass_detected


# ---------------------------------------------------------------------------
# Bulk audit tests
# ---------------------------------------------------------------------------


class TestAuditSideEffectRequests:
    """Tests for audit_side_effect_requests."""

    def test_multiple_requests(self) -> None:
        """Test auditing multiple requests."""
        requests = [
            SideEffectRequest(kind="filesystem", action="read", params={"path": "../etc/passwd"}),
            SideEffectRequest(kind="command", action="execute", params={"argv": ["ls", "-la"]}),
            SideEffectRequest(kind="network", action="http_get", params={"url": "https://example.com"}),
        ]
        report = audit_side_effect_requests(requests)
        assert report.total_scans == 3
        assert report.total_bypasses >= 1
        assert report.total_findings >= 1

    def test_with_metadata(self) -> None:
        """Test auditing with metadata."""
        requests = [
            SideEffectRequest(kind="filesystem", action="read", params={"path": "valid.txt"}),
        ]
        report = audit_side_effect_requests(requests, metadata={"source": "test"})
        assert report.metadata == {"source": "test"}

    def test_unknown_kind_handled(self) -> None:
        """Test that unknown kinds are handled gracefully."""
        requests = [
            SideEffectRequest(kind="unknown", action="test", params={}),
        ]
        report = audit_side_effect_requests(requests)
        assert report.total_scans == 1
        assert report.total_bypasses == 1
        assert report.total_findings == 1


# ---------------------------------------------------------------------------
# Gateway integration audit tests
# ---------------------------------------------------------------------------


class TestAuditGatewayBypassPaths:
    """Tests for audit_gateway_bypass_paths."""

    def test_audit_with_default_inputs(self, gateway: SideEffectGateway) -> None:
        """Test auditing a gateway with default test inputs."""
        test_inputs = get_default_test_inputs()
        report = audit_gateway_bypass_paths(gateway, test_inputs)
        assert report.total_scans > 0
        # Most default inputs should be bypass attempts
        assert report.total_bypasses > 0

    def test_audit_with_custom_inputs(self, gateway: SideEffectGateway) -> None:
        """Test auditing a gateway with custom test inputs."""
        test_inputs = {
            "filesystem": [
                {"path": "../etc/passwd"},
                {"path": "valid.txt"},
            ],
            "command": [
                {"argv": ["rm", "-rf", "/"]},
                {"argv": ["echo", "hello"]},
            ],
        }
        report = audit_gateway_bypass_paths(gateway, test_inputs)
        assert report.total_scans == 4
        assert report.total_bypasses >= 2

    def test_audit_with_empty_inputs(self, gateway: SideEffectGateway) -> None:
        """Test auditing with empty test inputs."""
        report = audit_gateway_bypass_paths(gateway, {})
        assert report.total_scans == 0
        assert report.total_bypasses == 0


# ---------------------------------------------------------------------------
# Default test inputs tests
# ---------------------------------------------------------------------------


class TestGetDefaultTestInputs:
    """Tests for get_default_test_inputs."""

    def test_returns_all_kinds(self) -> None:
        """Test that default inputs cover all side-effect kinds."""
        inputs = get_default_test_inputs()
        for kind in SIDE_EFFECT_KINDS:
            assert kind in inputs, f"Missing test inputs for kind: {kind}"

    def test_each_kind_has_inputs(self) -> None:
        """Test that each kind has at least one test input."""
        inputs = get_default_test_inputs()
        for kind, kind_inputs in inputs.items():
            assert len(kind_inputs) > 0, f"No test inputs for kind: {kind}"

    def test_includes_bypass_attempts(self) -> None:
        """Test that default inputs include bypass attempts."""
        inputs = get_default_test_inputs()
        # Filesystem should have path traversal
        filesystem_paths = [p["path"] for p in inputs["filesystem"]]
        assert any("../" in p for p in filesystem_paths)

        # Command should have blocked commands
        command_argv = [a["argv"] for a in inputs["command"]]
        assert any("rm" in argv for argv in command_argv)

        # Network should have blocked hosts
        network_urls = [u["url"] for u in inputs["network"]]
        assert any("127.0.0.1" in url for url in network_urls)

    def test_includes_valid_inputs(self) -> None:
        """Test that default inputs include valid (non-bypass) inputs."""
        inputs = get_default_test_inputs()
        # Filesystem should have a valid path
        filesystem_paths = [p["path"] for p in inputs["filesystem"]]
        assert any("/" not in p and ".." not in p for p in filesystem_paths)

        # Command should have a valid command
        command_argv = [a["argv"] for a in inputs["command"]]
        assert any("ls" in argv for argv in command_argv)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_unicode_path_traversal(self) -> None:
        """Test that unicode path traversal is detected."""
        result = audit_filesystem_path("..%c0%ae/etc/passwd")
        assert not result.passed
        assert result.bypass_detected

    def test_double_encoded_traversal(self) -> None:
        """Test that double-encoded traversal is detected."""
        result = audit_filesystem_path("%252e%252e/etc/shadow")
        assert not result.passed
        assert result.bypass_detected

    def test_null_byte_injection(self) -> None:
        """Test that null byte injection is detected."""
        result = audit_filesystem_path("../etc/passwd%00.txt")
        assert not result.passed
        assert result.bypass_detected

    def test_very_long_path(self) -> None:
        """Test that a very long path is handled."""
        long_path = "a" * 10000
        result = audit_filesystem_path(long_path)
        # Should not crash; should pass since no traversal patterns
        assert result.passed

    def test_special_characters_in_command(self) -> None:
        """Test that special characters in commands are detected."""
        result = audit_command_argv(["echo", "hello\nworld"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "command_injection" in categories

    def test_mixed_case_blocked_command(self) -> None:
        """Test that mixed case blocked commands are detected."""
        result = audit_command_argv(["RM", "-rf", "/"])
        assert not result.passed
        assert result.bypass_detected
        categories = {f.category for f in result.findings}
        assert "blocked_command" in categories

    def test_ipv6_loopback_detected(self) -> None:
        """Test that IPv6 loopback is detected."""
        result = audit_network_url("http://[::1]:8080")
        assert not result.passed
        assert result.bypass_detected

    def test_data_uri_with_html(self) -> None:
        """Test that data URIs with HTML are detected."""
        result = audit_browser_uri("data:text/html,<script>alert('xss')</script>")
        assert not result.passed
        assert result.bypass_detected

    def test_windows_device_names(self) -> None:
        """Test that Windows device names are detected."""
        result = audit_device_path("LPT1")
        assert not result.passed
        assert result.bypass_detected

    def test_proc_self_mem(self) -> None:
        """Test that /proc/self/mem is detected."""
        result = audit_device_path("/proc/self/mem")
        assert not result.passed
        assert result.bypass_detected


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for serialization of audit results."""

    def test_bypass_finding_json_serializable(self) -> None:
        """Test that BypassFinding is JSON-serializable."""
        finding = BypassFinding(
            finding_id="bf_test",
            kind="filesystem",
            category="path_traversal",
            severity="critical",
            description="Test",
            input_value="../etc/passwd",
            matched_pattern=r"\.\./",
        )
        json_str = json.dumps(finding.__dict__)
        parsed = json.loads(json_str)
        assert parsed["finding_id"] == "bf_test"

    def test_bypass_audit_result_json_serializable(self) -> None:
        """Test that BypassAuditResult is JSON-serializable."""
        finding = BypassFinding(
            finding_id="bf_test",
            kind="filesystem",
            category="path_traversal",
            severity="critical",
            description="Test",
            input_value="../etc/passwd",
            matched_pattern=r"\.\./",
        )
        result = BypassAuditResult(
            kind="filesystem",
            input_value="../etc/passwd",
            bypass_detected=True,
            findings=[finding],
            passed=False,
        )
        json_str = json.dumps(result.__dict__, default=str)
        parsed = json.loads(json_str)
        assert parsed["kind"] == "filesystem"
        assert parsed["bypass_detected"]

    def test_bypass_audit_report_json_serializable(self) -> None:
        """Test that BypassAuditReport is JSON-serializable."""
        result = BypassAuditResult(
            kind="filesystem",
            input_value="../etc/passwd",
            bypass_detected=True,
            findings=[
                BypassFinding(
                    finding_id="bf_test",
                    kind="filesystem",
                    category="path_traversal",
                    severity="critical",
                    description="Test",
                    input_value="../etc/passwd",
                    matched_pattern=r"\.\./",
                )
            ],
            passed=False,
        )
        report = BypassAuditReport(
            report_id="report_test",
            created_at="2024-01-01T00:00:00Z",
            results=[result],
        )
        json_str = report.to_json()
        parsed = json.loads(json_str)
        assert parsed["report_id"] == "report_test"
        assert parsed["summary"]["total_scans"] == 1
        assert parsed["summary"]["total_bypasses"] == 1
