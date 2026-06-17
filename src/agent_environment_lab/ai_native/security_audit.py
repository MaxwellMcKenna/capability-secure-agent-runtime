"""
Security audit report generator for AI-native authority.

Produces machine-readable and human-readable authority audit reports
by scanning CapabilityWallet grants, text content, and files for
security issues, secret patterns, and policy violations.

This module extends the existing authority_audit module with richer
reporting formats (JSON, Markdown, summary) and additional audit checks.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Optional

from agent_environment_lab.ai_native.authority_audit import (
    AuditFinding,
    AuthorityAuditReport,
    audit_wallet,
    audit_text,
    audit_file,
    audit_files,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

REPORT_VERSION = "1.0.0"

# Severity levels in order of criticality
SEVERITY_ORDER = ["info", "warn", "high", "critical"]


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SecurityAuditError(Exception):
    """Base exception for security audit errors."""
    pass


class UnknownReportFormatError(SecurityAuditError):
    """Raised when an unknown report format is requested."""

    def __init__(self, fmt: str) -> None:
        self.fmt = fmt
        super().__init__(f"Unknown report format: {fmt!r}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class SecurityAuditReport:
    """
    A complete security audit report with machine-readable and human-readable
    representations.

    Wraps an AuthorityAuditReport and adds metadata, summary statistics,
    and serialization to multiple formats.
    """
    report_id: str
    created_at: str
    report_version: str = REPORT_VERSION
    authority_report: AuthorityAuditReport = field(default_factory=AuthorityAuditReport)
    metadata: dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Summary properties
    # ------------------------------------------------------------------

    @property
    def total_findings(self) -> int:
        return self.authority_report.total_findings

    @property
    def critical_count(self) -> int:
        return self.authority_report.critical_count

    @property
    def high_count(self) -> int:
        return self.authority_report.high_count

    @property
    def warn_count(self) -> int:
        return self.authority_report.warn_count

    @property
    def info_count(self) -> int:
        return self.authority_report.info_count

    @property
    def scanned_grants(self) -> int:
        return self.authority_report.scanned_grants

    @property
    def scanned_files(self) -> int:
        return self.authority_report.scanned_files

    @property
    def scanned_text_blocks(self) -> int:
        return self.authority_report.scanned_text_blocks

    # ------------------------------------------------------------------
    # Finding access
    # ------------------------------------------------------------------

    def findings_by_severity(self, severity: str) -> list[AuditFinding]:
        """Return all findings with the given severity."""
        return [f for f in self.authority_report.findings if f.severity == severity]

    def findings_by_category(self, category: str) -> list[AuditFinding]:
        """Return all findings with the given category."""
        return [f for f in self.authority_report.findings if f.category == category]

    def critical_findings(self) -> list[AuditFinding]:
        """Return all critical findings."""
        return self.findings_by_severity("critical")

    def high_findings(self) -> list[AuditFinding]:
        """Return all high-severity findings."""
        return self.findings_by_severity("high")

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable dict."""
        return {
            "report_id": self.report_id,
            "created_at": self.created_at,
            "report_version": self.report_version,
            "metadata": self.metadata,
            "summary": {
                "total_findings": self.total_findings,
                "critical": self.critical_count,
                "high": self.high_count,
                "warn": self.warn_count,
                "info": self.info_count,
                "scanned_grants": self.scanned_grants,
                "scanned_files": self.scanned_files,
                "scanned_text_blocks": self.scanned_text_blocks,
            },
            "findings": [asdict(f) for f in self.authority_report.findings],
        }

    def to_json(self, indent: int = 2) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    def to_markdown(self) -> str:
        """Serialize to a human-readable Markdown string."""
        lines: list[str] = []
        lines.append(f"# Security Audit Report: {self.report_id}")
        lines.append("")
        lines.append(f"- **Created at**: {self.created_at}")
        lines.append(f"- **Report version**: {self.report_version}")
        lines.append("")

        # Summary
        lines.append("## Summary")
        lines.append("")
        lines.append(f"| Metric | Count |")
        lines.append(f"|--------|-------|")
        lines.append(f"| Total findings | {self.total_findings} |")
        lines.append(f"| Critical | {self.critical_count} |")
        lines.append(f"| High | {self.high_count} |")
        lines.append(f"| Warn | {self.warn_count} |")
        lines.append(f"| Info | {self.info_count} |")
        lines.append(f"| Scanned grants | {self.scanned_grants} |")
        lines.append(f"| Scanned files | {self.scanned_files} |")
        lines.append(f"| Scanned text blocks | {self.scanned_text_blocks} |")
        lines.append("")

        # Metadata
        if self.metadata:
            lines.append("## Metadata")
            lines.append("")
            for key, value in self.metadata.items():
                lines.append(f"- **{key}**: {value}")
            lines.append("")

        # Findings by severity
        for severity in SEVERITY_ORDER:
            findings = self.findings_by_severity(severity)
            if not findings:
                continue
            lines.append(f"## {severity.capitalize()} Findings ({len(findings)})")
            lines.append("")
            for finding in findings:
                lines.append(f"### {finding.finding_id}")
                lines.append("")
                lines.append(f"- **Category**: {finding.category}")
                lines.append(f"- **Severity**: {finding.severity}")
                lines.append(f"- **Message**: {finding.message}")
                if finding.grant_id:
                    lines.append(f"- **Grant ID**: {finding.grant_id}")
                if finding.token_id:
                    lines.append(f"- **Token ID**: {finding.token_id}")
                if finding.intent_id:
                    lines.append(f"- **Intent ID**: {finding.intent_id}")
                if finding.detail:
                    lines.append(f"- **Detail**: {finding.detail}")
                lines.append("")

        if not self.authority_report.findings:
            lines.append("## No Findings")
            lines.append("")
            lines.append("No security issues were detected.")
            lines.append("")

        return "\n".join(lines)

    def to_text(self) -> str:
        """Serialize to a plain text summary."""
        lines: list[str] = []
        lines.append(f"Security Audit Report: {self.report_id}")
        lines.append(f"Created at: {self.created_at}")
        lines.append(f"Report version: {self.report_version}")
        lines.append("")
        lines.append(f"Summary:")
        lines.append(f"  Total findings: {self.total_findings}")
        lines.append(f"  Critical: {self.critical_count}")
        lines.append(f"  High: {self.high_count}")
        lines.append(f"  Warn: {self.warn_count}")
        lines.append(f"  Info: {self.info_count}")
        lines.append(f"  Scanned grants: {self.scanned_grants}")
        lines.append(f"  Scanned files: {self.scanned_files}")
        lines.append(f"  Scanned text blocks: {self.scanned_text_blocks}")
        lines.append("")

        if self.authority_report.findings:
            lines.append("Findings:")
            for finding in self.authority_report.findings:
                lines.append(f"  [{finding.severity.upper()}] {finding.finding_id}: {finding.message}")
                if finding.detail:
                    lines.append(f"    Detail: {finding.detail}")
        else:
            lines.append("No findings.")

        return "\n".join(lines)

    def format(self, fmt: str = "json") -> str:
        """Serialize to the specified format.

        Args:
            fmt: One of 'json', 'markdown', 'text', or 'dict'.

        Returns:
            A string in the requested format.

        Raises:
            UnknownReportFormatError: If the format is not recognized.
        """
        if fmt == "json":
            return self.to_json()
        elif fmt == "markdown":
            return self.to_markdown()
        elif fmt == "text":
            return self.to_text()
        elif fmt == "dict":
            return json.dumps(self.to_dict(), indent=2, sort_keys=True)
        else:
            raise UnknownReportFormatError(fmt)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return f"audit_{uuid.uuid4().hex[:12]}"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def run_security_audit(
    wallet: CapabilityWallet,
    *,
    text_blocks: Optional[Iterable[tuple[str, str]]] = None,
    file_paths: Optional[Iterable[str]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> SecurityAuditReport:
    """
    Run a comprehensive security audit.

    Combines wallet grant auditing with text and file secret scanning.

    Args:
        wallet: The CapabilityWallet to audit.
        text_blocks: Optional iterable of (source_label, text_content) pairs to scan.
        file_paths: Optional iterable of file paths to scan.
        metadata: Optional metadata to include in the report.

    Returns:
        A SecurityAuditReport with all findings.
    """
    report_id = _generate_id()
    created_at = _now_iso()

    # Run wallet audit
    authority_report = audit_wallet(wallet)

    # Scan text blocks
    if text_blocks:
        for source, text in text_blocks:
            text_report = audit_text(text, source=source)
            authority_report.scanned_text_blocks += text_report.scanned_text_blocks
            for finding in text_report.findings:
                authority_report.add_finding(finding)

    # Scan files
    if file_paths:
        file_report = audit_files(file_paths)
        authority_report.scanned_files += file_report.scanned_files
        for finding in file_report.findings:
            authority_report.add_finding(finding)

    return SecurityAuditReport(
        report_id=report_id,
        created_at=created_at,
        authority_report=authority_report,
        metadata=metadata or {},
    )


def audit_wallet_and_report(
    wallet: CapabilityWallet,
    fmt: str = "json",
    metadata: Optional[dict[str, Any]] = None,
) -> str:
    """
    Convenience function: audit a wallet and return a formatted report string.

    Args:
        wallet: The CapabilityWallet to audit.
        fmt: Output format ('json', 'markdown', 'text').
        metadata: Optional metadata to include.

    Returns:
        A formatted report string.
    """
    report = run_security_audit(wallet, metadata=metadata)
    return report.format(fmt)


def audit_text_and_report(
    text: str,
    source: str = "<text>",
    fmt: str = "json",
    metadata: Optional[dict[str, Any]] = None,
) -> str:
    """
    Convenience function: scan text for secrets and return a formatted report.

    Args:
        text: The text to scan.
        source: A human-readable source identifier.
        fmt: Output format ('json', 'markdown', 'text').
        metadata: Optional metadata to include.

    Returns:
        A formatted report string.
    """
    report_id = _generate_id()
    created_at = _now_iso()
    authority_report = audit_text(text, source=source)
    report = SecurityAuditReport(
        report_id=report_id,
        created_at=created_at,
        authority_report=authority_report,
        metadata=metadata or {},
    )
    return report.format(fmt)


def audit_file_and_report(
    filepath: str,
    fmt: str = "json",
    metadata: Optional[dict[str, Any]] = None,
) -> str:
    """
    Convenience function: scan a file for secrets and return a formatted report.

    Args:
        filepath: Path to the file to scan.
        fmt: Output format ('json', 'markdown', 'text').
        metadata: Optional metadata to include.

    Returns:
        A formatted report string.
    """
    report_id = _generate_id()
    created_at = _now_iso()
    authority_report = audit_file(filepath)
    report = SecurityAuditReport(
        report_id=report_id,
        created_at=created_at,
        authority_report=authority_report,
        metadata=metadata or {},
    )
    return report.format(fmt)


def audit_files_and_report(
    filepaths: Iterable[str],
    fmt: str = "json",
    metadata: Optional[dict[str, Any]] = None,
) -> str:
    """
    Convenience function: scan multiple files for secrets and return a formatted report.

    Args:
        filepaths: Iterable of file paths to scan.
        fmt: Output format ('json', 'markdown', 'text').
        metadata: Optional metadata to include.

    Returns:
        A formatted report string.
    """
    report_id = _generate_id()
    created_at = _now_iso()
    authority_report = audit_files(filepaths)
    report = SecurityAuditReport(
        report_id=report_id,
        created_at=created_at,
        authority_report=authority_report,
        metadata=metadata or {},
    )
    return report.format(fmt)


# ---------------------------------------------------------------------------
# Report comparison (for regression testing)
# ---------------------------------------------------------------------------


def compare_reports(
    before: SecurityAuditReport,
    after: SecurityAuditReport,
) -> dict[str, Any]:
    """
    Compare two security audit reports and return a diff.

    Useful for regression testing and change detection.

    Args:
        before: The earlier report.
        after: The later report.

    Returns:
        A dict with keys:
        - 'new_findings': findings in 'after' but not in 'before'
        - 'resolved_findings': findings in 'before' but not in 'after'
        - 'summary_before': summary dict for 'before'
        - 'summary_after': summary dict for 'after'
    """
    before_ids = {f.finding_id for f in before.authority_report.findings}
    after_ids = {f.finding_id for f in after.authority_report.findings}

    new_ids = after_ids - before_ids
    resolved_ids = before_ids - after_ids

    new_findings = [f for f in after.authority_report.findings if f.finding_id in new_ids]
    resolved_findings = [f for f in before.authority_report.findings if f.finding_id in resolved_ids]

    return {
        "new_findings": [asdict(f) for f in new_findings],
        "resolved_findings": [asdict(f) for f in resolved_findings],
        "summary_before": {
            "total_findings": before.total_findings,
            "critical": before.critical_count,
            "high": before.high_count,
            "warn": before.warn_count,
            "info": before.info_count,
        },
        "summary_after": {
            "total_findings": after.total_findings,
            "critical": after.critical_count,
            "high": after.high_count,
            "warn": after.warn_count,
            "info": after.info_count,
        },
    }
