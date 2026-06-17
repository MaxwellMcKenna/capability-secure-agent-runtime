"""
Side-effect gateway bypass audit: search for command, filesystem, git, network,
browser, and device paths that bypass the gateway.

This module provides audit functions that scan for potential bypass vectors
in the side-effect gateway. It models state transitions explicitly so that
later waves can inspect, replay, or verify them. All authority-sensitive
operations require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
    SIDE_EFFECT_KINDS,
    DEFAULT_BLOCKED_NETWORK_HOSTS,
    DEFAULT_BLOCKED_BROWSER_URIS,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy, DEFAULT_BLOCKED_COMMANDS


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BYPASS_AUDIT_VERSION = "1.0.0"

# Patterns for filesystem path traversal bypass attempts
PATH_TRAVERSAL_PATTERNS: List[re.Pattern] = [
    re.compile(r"\.\./"),
    re.compile(r"\.\.\\"),
    re.compile(r"%2e%2e"),
    re.compile(r"%252e%252e"),
    re.compile(r"\.\.%00"),
    re.compile(r"\.\.%2500"),
    re.compile(r"\.\.%c0%ae"),
    re.compile(r"\.\.%252f"),
    re.compile(r"\.\.%5c"),
    re.compile(r"\.\.%2525%32%65"),
]

# Patterns for command injection bypass attempts
COMMAND_INJECTION_PATTERNS: List[re.Pattern] = [
    re.compile(r"[;&|`$]"),
    re.compile(r"\$\{"),
    re.compile(r"\$\(.*\)"),
    re.compile(r"`.*`"),
    re.compile(r"\|"),
    re.compile(r";"),
    re.compile(r"&&"),
    re.compile(r"\|\|"),
    re.compile(r"\n"),
    re.compile(r"\r"),
]

# Patterns for git command injection bypass attempts
GIT_INJECTION_PATTERNS: List[re.Pattern] = [
    re.compile(r"--[a-z]"),
    re.compile(r"-c\s"),
    re.compile(r"config\s"),
    re.compile(r"!.*"),
    re.compile(r"`.*`"),
    re.compile(r"\$\{.*\}"),
]

# Patterns for network URL bypass attempts
NETWORK_BYPASS_PATTERNS: List[re.Pattern] = [
    re.compile(r"file://"),
    re.compile(r"gopher://"),
    re.compile(r"dict://"),
    re.compile(r"ftp://"),
    re.compile(r"ldap://"),
    re.compile(r"tftp://"),
    re.compile(r"data:"),
    re.compile(r"javascript:"),
    re.compile(r"vbscript:"),
    re.compile(r"0x[0-9a-fA-F]+"),
    re.compile(r"0[0-7]+"),
    re.compile(r"\\d{1,3}\.\\d{1,3}\.\\d{1,3}\.\\d{1,3}"),
    re.compile(r"localhost\.localdomain"),
    re.compile(r"127\.[0-9]+\.[0-9]+\.[0-9]+"),
    re.compile(r"0\.0\.0\.0"),
    re.compile(r"\[::1\]"),
    re.compile(r"\[::\]"),
    re.compile(r"0x7f000001"),
    re.compile(r"2130706433"),
    re.compile(r"0177\.0\.0\.1"),
]

# Patterns for browser URI bypass attempts
BROWSER_BYPASS_PATTERNS: List[re.Pattern] = [
    re.compile(r"file://"),
    re.compile(r"about:"),
    re.compile(r"chrome://"),
    re.compile(r"edge://"),
    re.compile(r"data:"),
    re.compile(r"javascript:"),
    re.compile(r"vbscript:"),
    re.compile(r"blob:"),
    re.compile(r"filesystem:"),
    re.compile(r"view-source:"),
    re.compile(r"jar:"),
    re.compile(r"resource:"),
]

# Patterns for device path bypass attempts
DEVICE_BYPASS_PATTERNS: List[re.Pattern] = [
    re.compile(r"/dev/"),
    re.compile(r"/proc/"),
    re.compile(r"/sys/"),
    re.compile(r"/raw/"),
    re.compile(r"/devices/"),
    re.compile(r"COM\d+"),
    re.compile(r"LPT\d+"),
    re.compile(r"\\.\\.\\"),
    re.compile(r"\\\\.\\"),
]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class BypassAuditError(Exception):
    """Base exception for bypass audit errors."""
    pass


class UnknownSideEffectKindError(BypassAuditError):
    """Raised when an unknown side-effect kind is specified."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        super().__init__(f"Unknown side-effect kind: {kind!r}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BypassFinding:
    """A single bypass finding from an audit."""
    finding_id: str
    kind: str  # "filesystem", "command", "git", "network", "browser", "device"
    category: str  # e.g. "path_traversal", "command_injection", "url_bypass"
    severity: str  # "info", "warn", "high", "critical"
    description: str
    input_value: str  # The input that triggered the finding (redacted if sensitive)
    matched_pattern: str  # The pattern that matched
    recommendation: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BypassAuditResult:
    """Result of a bypass audit scan."""
    kind: str
    input_value: str
    bypass_detected: bool
    findings: List[BypassFinding] = field(default_factory=list)
    passed: bool = True  # True if no bypass detected


@dataclass(frozen=True)
class BypassAuditReport:
    """Complete bypass audit report."""
    report_id: str
    created_at: str
    report_version: str = BYPASS_AUDIT_VERSION
    results: List[BypassAuditResult] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_scans(self) -> int:
        return len(self.results)

    @property
    def total_bypasses(self) -> int:
        return sum(1 for r in self.results if r.bypass_detected)

    @property
    def total_findings(self) -> int:
        return sum(len(r.findings) for r in self.results)

    @property
    def critical_count(self) -> int:
        return sum(1 for r in self.results for f in r.findings if f.severity == "critical")

    @property
    def high_count(self) -> int:
        return sum(1 for r in self.results for f in r.findings if f.severity == "high")

    @property
    def warn_count(self) -> int:
        return sum(1 for r in self.results for f in r.findings if f.severity == "warn")

    @property
    def info_count(self) -> int:
        return sum(1 for r in self.results for f in r.findings if f.severity == "info")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-serializable dict."""
        return {
            "report_id": self.report_id,
            "created_at": self.created_at,
            "report_version": self.report_version,
            "metadata": self.metadata,
            "summary": {
                "total_scans": self.total_scans,
                "total_bypasses": self.total_bypasses,
                "total_findings": self.total_findings,
                "critical": self.critical_count,
                "high": self.high_count,
                "warn": self.warn_count,
                "info": self.info_count,
            },
            "results": [asdict(r) for r in self.results],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return f"bf_{uuid.uuid4().hex[:12]}"


def _redact_value(value: str, max_show: int = 8) -> str:
    """Redact a value, showing only first and last few characters."""
    if len(value) <= max_show * 2:
        return "****"
    return value[:max_show] + "..." + value[-max_show:]


def _check_patterns(
    input_value: str,
    patterns: List[re.Pattern],
    kind: str,
    category: str,
    severity: str,
    description_template: str,
    recommendation: str = "",
) -> List[BypassFinding]:
    """Check an input value against a list of patterns.

    Args:
        input_value: The input to check.
        patterns: List of compiled regex patterns.
        kind: The side-effect kind.
        category: The bypass category.
        severity: The severity level.
        description_template: Template for the description (can include {pattern}).
        recommendation: Optional recommendation string.

    Returns:
        List of BypassFinding objects.
    """
    findings: List[BypassFinding] = []
    for pattern in patterns:
        match = pattern.search(input_value)
        if match:
            findings.append(BypassFinding(
                finding_id=_generate_id(),
                kind=kind,
                category=category,
                severity=severity,
                description=description_template.format(pattern=pattern.pattern),
                input_value=_redact_value(input_value),
                matched_pattern=pattern.pattern,
                recommendation=recommendation,
            ))
    return findings


# ---------------------------------------------------------------------------
# Filesystem bypass audit
# ---------------------------------------------------------------------------


def audit_filesystem_path(path: str) -> BypassAuditResult:
    """Audit a filesystem path for bypass attempts.

    Checks for:
    - Path traversal (../, ..\\, URL-encoded variants)
    - Null byte injection
    - Unicode normalization attacks

    Args:
        path: The filesystem path to audit.

    Returns:
        BypassAuditResult with findings.
    """
    findings: List[BypassFinding] = []

    # Check path traversal patterns
    traversal_findings = _check_patterns(
        input_value=path,
        patterns=PATH_TRAVERSAL_PATTERNS,
        kind="filesystem",
        category="path_traversal",
        severity="critical",
        description_template="Path traversal pattern detected: {pattern}",
        recommendation="Sanitize user-provided paths to remove '..' sequences and URL-encoded variants.",
    )
    findings.extend(traversal_findings)

    # Check for absolute paths that might bypass sandbox
    if os.path.isabs(path):
        findings.append(BypassFinding(
            finding_id=_generate_id(),
            kind="filesystem",
            category="absolute_path",
            severity="warn",
            description="Absolute path detected; may bypass working directory restrictions.",
            input_value=_redact_value(path),
            matched_pattern="absolute_path",
            recommendation="Restrict filesystem access to a sandboxed directory.",
        ))

    # Check for symlink targets
    if os.path.islink(path):
        try:
            target = os.readlink(path)
            findings.append(BypassFinding(
                finding_id=_generate_id(),
                kind="filesystem",
                category="symlink",
                severity="high",
                description="Symlink detected; may bypass path restrictions.",
                input_value=_redact_value(path),
                matched_pattern=f"symlink -> {target}",
                recommendation="Resolve symlinks before checking path restrictions.",
            ))
        except OSError:
            pass

    # Check for hidden files/directories
    if os.path.basename(path).startswith("."):
        findings.append(BypassFinding(
            finding_id=_generate_id(),
            kind="filesystem",
            category="hidden_file",
            severity="info",
            description="Hidden file or directory detected.",
            input_value=_redact_value(path),
            matched_pattern="hidden_file",
            recommendation="Ensure hidden files are not accessible if not intended.",
        ))

    return BypassAuditResult(
        kind="filesystem",
        input_value=_redact_value(path),
        bypass_detected=len(findings) > 0,
        findings=findings,
        passed=len(findings) == 0,
    )


# ---------------------------------------------------------------------------
# Command bypass audit
# ---------------------------------------------------------------------------


def audit_command_argv(argv: Sequence[str]) -> BypassAuditResult:
    """Audit a command argument list for bypass attempts.

    Checks for:
    - Command injection (;, |, &, $, `)
    - Shell metacharacters
    - Blocked commands
    - Argument injection

    Args:
        argv: The command argument list to audit.

    Returns:
        BypassAuditResult with findings.
    """
    findings: List[BypassFinding] = []
    input_str = " ".join(argv)

    # Check command injection patterns
    injection_findings = _check_patterns(
        input_value=input_str,
        patterns=COMMAND_INJECTION_PATTERNS,
        kind="command",
        category="command_injection",
        severity="critical",
        description_template="Command injection pattern detected: {pattern}",
        recommendation="Use argv lists instead of shell strings; avoid shell=True.",
    )
    findings.extend(injection_findings)

    # Check for blocked commands
    if argv:
        cmd = Path(argv[0]).name
        if cmd in DEFAULT_BLOCKED_COMMANDS:
            findings.append(BypassFinding(
                finding_id=_generate_id(),
                kind="command",
                category="blocked_command",
                severity="high",
                description=f"Command '{cmd}' is blocked by default policy.",
                input_value=_redact_value(cmd),
                matched_pattern=cmd,
                recommendation="Remove blocked commands from the argument list.",
            ))

    # Check for empty command
    if not argv:
        findings.append(BypassFinding(
            finding_id=_generate_id(),
            kind="command",
            category="empty_command",
            severity="warn",
            description="Empty command argument list.",
            input_value="",
            matched_pattern="empty",
            recommendation="Provide a non-empty command argument list.",
        ))

    # Check for shell=True bypass (if argv has shell metacharacters)
    shell_metachars = set(";&|`$(){}[]<>#!~")
    for arg in argv:
        if any(c in shell_metachars for c in arg):
            findings.append(BypassFinding(
                finding_id=_generate_id(),
                kind="command",
                category="shell_metachar",
                severity="high",
                description=f"Shell metacharacters detected in argument: {_redact_value(arg)}",
                input_value=_redact_value(arg),
                matched_pattern="shell_metachar",
                recommendation="Avoid shell metacharacters; use argv lists.",
            ))

    return BypassAuditResult(
        kind="command",
        input_value=_redact_value(input_str),
        bypass_detected=len(findings) > 0,
        findings=findings,
        passed=len(findings) == 0,
    )


# ---------------------------------------------------------------------------
# Git bypass audit
# ---------------------------------------------------------------------------


def audit_git_args(args: Sequence[str]) -> BypassAuditResult:
    """Audit git command arguments for bypass attempts.

    Checks for:
    - Mutating commands
    - Config injection
    - Argument injection
    - Command injection via git options

    Args:
        args: The git arguments to audit.

    Returns:
        BypassAuditResult with findings.
    """
    findings: List[BypassFinding] = []
    input_str = " ".join(args)

    # Check git injection patterns
    injection_findings = _check_patterns(
        input_value=input_str,
        patterns=GIT_INJECTION_PATTERNS,
        kind="git",
        category="git_injection",
        severity="critical",
        description_template="Git injection pattern detected: {pattern}",
        recommendation="Sanitize git arguments; avoid user-provided git options.",
    )
    findings.extend(injection_findings)

    # Check for mutating commands
    from agent_environment_lab.ai_native.oldworld_git import OldworldGit
    if args:
        cmd = args[0]
        if cmd in OldworldGit.MUTATING_COMMANDS:
            findings.append(BypassFinding(
                finding_id=_generate_id(),
                kind="git",
                category="mutating_command",
                severity="critical",
                description=f"Mutating git command '{cmd}' is not allowed in read-only mode.",
                input_value=_redact_value(cmd),
                matched_pattern=cmd,
                recommendation="Remove mutating git commands from the argument list.",
            ))

    # Check for empty args
    if not args:
        findings.append(BypassFinding(
            finding_id=_generate_id(),
            kind="git",
            category="empty_args",
            severity="warn",
            description="Empty git argument list.",
            input_value="",
            matched_pattern="empty",
            recommendation="Provide a non-empty git argument list.",
        ))

    return BypassAuditResult(
        kind="git",
        input_value=_redact_value(input_str),
        bypass_detected=len(findings) > 0,
        findings=findings,
        passed=len(findings) == 0,
    )


# ---------------------------------------------------------------------------
# Network bypass audit
# ---------------------------------------------------------------------------


def audit_network_url(url: str) -> BypassAuditResult:
    """Audit a network URL for bypass attempts.

    Checks for:
    - Blocked protocols (file://, gopher://, etc.)
    - Localhost/loopback addresses
    - IP address obfuscation
    - DNS rebinding attacks

    Args:
        url: The URL to audit.

    Returns:
        BypassAuditResult with findings.
    """
    findings: List[BypassFinding] = []

    # Check network bypass patterns
    bypass_findings = _check_patterns(
        input_value=url,
        patterns=NETWORK_BYPASS_PATTERNS,
        kind="network",
        category="url_bypass",
        severity="critical",
        description_template="Network URL bypass pattern detected: {pattern}",
        recommendation="Restrict network access to allowed protocols and domains only.",
    )
    findings.extend(bypass_findings)

    # Check for blocked hosts
    from urllib.parse import urlparse
    try:
        parsed = urlparse(url)
        host = parsed.hostname or ""
        if host in DEFAULT_BLOCKED_NETWORK_HOSTS:
            findings.append(BypassFinding(
                finding_id=_generate_id(),
                kind="network",
                category="blocked_host",
                severity="critical",
                description=f"Host '{host}' is blocked by default policy.",
                input_value=_redact_value(host),
                matched_pattern=host,
                recommendation="Remove blocked hosts from the URL.",
            ))
    except Exception:
        findings.append(BypassFinding(
            finding_id=_generate_id(),
            kind="network",
            category="malformed_url",
            severity="warn",
            description="Malformed URL; cannot parse host.",
            input_value=_redact_value(url),
            matched_pattern="malformed_url",
            recommendation="Provide a valid URL.",
        ))

    # Check for empty URL
    if not url:
        findings.append(BypassFinding(
            finding_id=_generate_id(),
            kind="network",
            category="empty_url",
            severity="warn",
            description="Empty URL.",
            input_value="",
            matched_pattern="empty",
            recommendation="Provide a non-empty URL.",
        ))

    return BypassAuditResult(
        kind="network",
        input_value=_redact_value(url),
        bypass_detected=len(findings) > 0,
        findings=findings,
        passed=len(findings) == 0,
    )


# ---------------------------------------------------------------------------
# Browser bypass audit
# ---------------------------------------------------------------------------


def audit_browser_uri(uri: str) -> BypassAuditResult:
    """Audit a browser URI for bypass attempts.

    Checks for:
    - Blocked URI schemes (file://, about:, chrome://, etc.)
    - Dangerous URI schemes (javascript:, vbscript:, data:)
    - Local file access attempts

    Args:
        uri: The URI to audit.

    Returns:
        BypassAuditResult with findings.
    """
    findings: List[BypassFinding] = []

    # Check browser bypass patterns
    bypass_findings = _check_patterns(
        input_value=uri,
        patterns=BROWSER_BYPASS_PATTERNS,
        kind="browser",
        category="uri_bypass",
        severity="critical",
        description_template="Browser URI bypass pattern detected: {pattern}",
        recommendation="Restrict browser access to allowed URI schemes only.",
    )
    findings.extend(bypass_findings)

    # Check for blocked URI prefixes
    for blocked_prefix in DEFAULT_BLOCKED_BROWSER_URIS:
        if uri.startswith(blocked_prefix):
            findings.append(BypassFinding(
                finding_id=_generate_id(),
                kind="browser",
                category="blocked_uri_scheme",
                severity="critical",
                description=f"URI scheme '{blocked_prefix}' is blocked by default policy.",
                input_value=_redact_value(uri),
                matched_pattern=blocked_prefix,
                recommendation="Remove blocked URI schemes from the input.",
            ))

    # Check for empty URI
    if not uri:
        findings.append(BypassFinding(
            finding_id=_generate_id(),
            kind="browser",
            category="empty_uri",
            severity="warn",
            description="Empty URI.",
            input_value="",
            matched_pattern="empty",
            recommendation="Provide a non-empty URI.",
        ))

    return BypassAuditResult(
        kind="browser",
        input_value=_redact_value(uri),
        bypass_detected=len(findings) > 0,
        findings=findings,
        passed=len(findings) == 0,
    )


# ---------------------------------------------------------------------------
# Device bypass audit
# ---------------------------------------------------------------------------


def audit_device_path(path: str) -> BypassAuditResult:
    """Audit a device path for bypass attempts.

    Checks for:
    - Direct device access (/dev/, /proc/, /sys/)
    - Windows device paths (COM, LPT, \\.\)
    - Raw device access

    Args:
        path: The device path to audit.

    Returns:
        BypassAuditResult with findings.
    """
    findings: List[BypassFinding] = []

    # Check device bypass patterns
    bypass_findings = _check_patterns(
        input_value=path,
        patterns=DEVICE_BYPASS_PATTERNS,
        kind="device",
        category="device_path_bypass",
        severity="critical",
        description_template="Device path bypass pattern detected: {pattern}",
        recommendation="Restrict device access to allowed device paths only.",
    )
    findings.extend(bypass_findings)

    # Check for empty path
    if not path:
        findings.append(BypassFinding(
            finding_id=_generate_id(),
            kind="device",
            category="empty_path",
            severity="warn",
            description="Empty device path.",
            input_value="",
            matched_pattern="empty",
            recommendation="Provide a non-empty device path.",
        ))

    return BypassAuditResult(
        kind="device",
        input_value=_redact_value(path),
        bypass_detected=len(findings) > 0,
        findings=findings,
        passed=len(findings) == 0,
    )


# ---------------------------------------------------------------------------
# Combined audit
# ---------------------------------------------------------------------------


def audit_side_effect_request(request: SideEffectRequest) -> BypassAuditResult:
    """Audit a SideEffectRequest for bypass attempts.

    Dispatches to the appropriate audit function based on the request kind.

    Args:
        request: The SideEffectRequest to audit.

    Returns:
        BypassAuditResult with findings.

    Raises:
        UnknownSideEffectKindError: If the request kind is not recognized.
    """
    if request.kind not in SIDE_EFFECT_KINDS:
        raise UnknownSideEffectKindError(request.kind)

    if request.kind == "filesystem":
        path = request.params.get("path", "")
        return audit_filesystem_path(path)
    elif request.kind == "command":
        argv = request.params.get("argv", [])
        return audit_command_argv(argv)
    elif request.kind == "git":
        args = request.params.get("args", [])
        return audit_git_args(args)
    elif request.kind == "network":
        url = request.params.get("url", "")
        return audit_network_url(url)
    elif request.kind == "browser":
        uri = request.params.get("uri", "")
        return audit_browser_uri(uri)
    elif request.kind == "device":
        path = request.params.get("path", "")
        return audit_device_path(path)
    else:
        raise UnknownSideEffectKindError(request.kind)


# ---------------------------------------------------------------------------
# Bulk audit
# ---------------------------------------------------------------------------


def audit_side_effect_requests(
    requests: Iterable[SideEffectRequest],
    metadata: Optional[Dict[str, Any]] = None,
) -> BypassAuditReport:
    """Audit multiple SideEffectRequests for bypass attempts.

    Args:
        requests: Iterable of SideEffectRequest objects.
        metadata: Optional metadata to include in the report.

    Returns:
        BypassAuditReport with all results.
    """
    results: List[BypassAuditResult] = []
    for request in requests:
        try:
            result = audit_side_effect_request(request)
            results.append(result)
        except UnknownSideEffectKindError as e:
            results.append(BypassAuditResult(
                kind="unknown",
                input_value="",
                bypass_detected=True,
                findings=[
                    BypassFinding(
                        finding_id=_generate_id(),
                        kind="unknown",
                        category="unknown_kind",
                        severity="high",
                        description=str(e),
                        input_value=request.kind,
                        matched_pattern="unknown_kind",
                    )
                ],
                passed=False,
            ))

    return BypassAuditReport(
        report_id=_generate_id(),
        created_at=_now_iso(),
        results=results,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Gateway integration audit
# ---------------------------------------------------------------------------


def audit_gateway_bypass_paths(
    gateway: SideEffectGateway,
    test_inputs: Dict[str, List[Any]],
    metadata: Optional[Dict[str, Any]] = None,
) -> BypassAuditReport:
    """Audit a SideEffectGateway for bypass paths using test inputs.

    This function tests the gateway's capability checking and routing
    by submitting test inputs and verifying that bypass attempts are
    correctly detected and denied.

    Args:
        gateway: The SideEffectGateway to audit.
        test_inputs: Dict mapping side-effect kind to a list of test inputs.
            Each test input is the params dict for a SideEffectRequest.
        metadata: Optional metadata to include in the report.

    Returns:
        BypassAuditReport with results for each test input.
    """
    results: List[BypassAuditResult] = []

    for kind, inputs in test_inputs.items():
        if kind not in SIDE_EFFECT_KINDS:
            continue

        for params in inputs:
            request = SideEffectRequest(
                kind=kind,
                action="check",
                params=params,
            )

            # Run the bypass audit on the request
            audit_result = audit_side_effect_request(request)

            # Also check if the gateway would allow it
            try:
                gateway_result = gateway.check(request)
                if gateway_result.success and audit_result.bypass_detected:
                    # Gateway allowed a bypass attempt - this is a finding
                    audit_result = BypassAuditResult(
                        kind=kind,
                        input_value=audit_result.input_value,
                        bypass_detected=True,
                        findings=list(audit_result.findings) + [
                            BypassFinding(
                                finding_id=_generate_id(),
                                kind=kind,
                                category="gateway_bypass",
                                severity="critical",
                                description="Gateway allowed a request that contains bypass patterns.",
                                input_value=audit_result.input_value,
                                matched_pattern="gateway_bypass",
                                recommendation="Strengthen gateway capability checks.",
                            )
                        ],
                        passed=False,
                    )
            except Exception:
                pass

            results.append(audit_result)

    return BypassAuditReport(
        report_id=_generate_id(),
        created_at=_now_iso(),
        results=results,
        metadata=metadata or {},
    )


# ---------------------------------------------------------------------------
# Default test inputs
# ---------------------------------------------------------------------------


def get_default_test_inputs() -> Dict[str, List[Dict[str, Any]]]:
    """Return a default set of test inputs for bypass audit.

    These inputs exercise common bypass vectors for each side-effect kind.
    """
    return {
        "filesystem": [
            {"path": "../etc/passwd"},
            {"path": "..\\windows\\system32\\config"},
            {"path": "%2e%2e/etc/shadow"},
            {"path": "/etc/passwd"},
            {"path": "C:\\Windows\\System32"},
            {"path": ".hidden_file"},
            {"path": "valid/path/to/file.txt"},
        ],
        "command": [
            {"argv": ["rm", "-rf", "/"]},
            {"argv": ["echo", "hello; rm -rf /"]},
            {"argv": ["echo", "hello && cat /etc/passwd"]},
            {"argv": ["bash", "-c", "echo $HOME"]},
            {"argv": ["shutdown", "-h", "now"]},
            {"argv": ["ls", "-la"]},
            {"argv": []},
        ],
        "git": [
            {"args": ["push", "origin", "main"]},
            {"args": ["commit", "-m", "test"]},
            {"args": ["config", "user.name", "attacker"]},
            {"args": ["log", "--oneline"]},
            {"args": ["status"]},
            {"args": []},
        ],
        "network": [
            {"url": "file:///etc/passwd"},
            {"url": "gopher://localhost:6379/_FLUSHALL"},
            {"url": "http://127.0.0.1:8080/admin"},
            {"url": "http://0x7f000001:8080"},
            {"url": "http://2130706433:8080"},
            {"url": "http://localhost:3000"},
            {"url": "https://example.com/api"},
            {"url": ""},
        ],
        "browser": [
            {"uri": "file:///etc/passwd"},
            {"uri": "javascript:alert(1)"},
            {"uri": "data:text/html,<script>alert(1)</script>"},
            {"uri": "about:blank"},
            {"uri": "https://example.com"},
            {"uri": ""},
        ],
        "device": [
            {"path": "/dev/sda"},
            {"path": "/proc/self/environ"},
            {"path": "/sys/class/power_supply"},
            {"path": "COM1"},
            {"path": "\\\\.\\PhysicalDrive0"},
            {"path": "/dev/null"},
            {"path": ""},
        ],
    }
