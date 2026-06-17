"""
Lightweight authority auditor for AI-native userland.

Scans CapabilityWallet grants for security issues and scans text for
secret-like patterns without leaking secret values.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant


# High-risk action patterns that should be flagged
HIGH_RISK_ACTIONS = frozenset({
    "delete",
    "destroy",
    "purge",
    "shutdown",
    "exec",
    "eval",
    "spawn",
    "grant",
    "escalate",
    "impersonate",
})

# Broad wildcard patterns that are too permissive
BROAD_WILDCARD_PATTERNS = (
    re.compile(r"^\*$"),
    re.compile(r"^[a-z]+:\*$"),
    re.compile(r"^\*:[a-z]+$"),
)

# Secret-like patterns (keys/tokens/passwords) – never print the matched value
SECRET_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("sk-*", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("API_KEY", re.compile(r"\bAPI_KEY\s*=\s*['\"]?[A-Za-z0-9_\-]{8,}['\"]?", re.IGNORECASE)),
    ("token", re.compile(r"\btoken\s*=\s*['\"]?[A-Za-z0-9_\-\.]{8,}['\"]?", re.IGNORECASE)),
    ("PRIVATE KEY", re.compile(r"-{3,}BEGIN\s+(RSA\s+)?PRIVATE\s+KEY-{3,}", re.IGNORECASE)),
]


@dataclass
class AuditFinding:
    """A single audit finding."""
    finding_id: str
    category: str  # e.g. "expired_grant", "wildcard_grant", "high_risk_action", "revoked_referenced", "secret_pattern"
    severity: str  # "info", "warn", "high", "critical"
    message: str
    grant_id: str | None = None
    token_id: str | None = None
    intent_id: str | None = None
    detail: str | None = None


@dataclass
class AuthorityAuditReport:
    """Complete audit report."""
    findings: list[AuditFinding] = field(default_factory=list)
    scanned_grants: int = 0
    scanned_files: int = 0
    scanned_text_blocks: int = 0

    def add_finding(self, finding: AuditFinding) -> None:
        self.findings.append(finding)

    @property
    def total_findings(self) -> int:
        return len(self.findings)

    @property
    def critical_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "critical")

    @property
    def high_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "high")

    @property
    def warn_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "warn")

    @property
    def info_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == "info")


def _redact_value(value: str) -> str:
    """Redact a secret value, showing only first 4 and last 4 characters."""
    if len(value) <= 8:
        return "****"
    return value[:4] + "..." + value[-4:]


def _is_broad_wildcard(action: str) -> bool:
    """Check if an action string is a broad wildcard."""
    for pattern in BROAD_WILDCARD_PATTERNS:
        if pattern.fullmatch(action):
            return True
    return False


def _is_high_risk_action(action: str) -> bool:
    """Check if an action is high-risk."""
    action_lower = action.lower()
    for risk in HIGH_RISK_ACTIONS:
        if risk in action_lower:
            return True
    return False


def _check_expired_grants(wallet: CapabilityWallet) -> list[AuditFinding]:
    """Find grants that are expired but still marked active."""
    findings: list[AuditFinding] = []
    now = datetime.now(timezone.utc)
    active_grants = wallet.list(status="active")
    for grant in active_grants:
        try:
            expires = datetime.fromisoformat(grant.expires_at.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
        except (ValueError, AttributeError):
            findings.append(AuditFinding(
                finding_id=f"expired-{grant.grant_id}",
                category="expired_grant",
                severity="warn",
                message=f"Grant {grant.grant_id} has malformed expiry: {grant.expires_at}",
                grant_id=grant.grant_id,
                token_id=grant.token_id,
                intent_id=grant.intent_id,
                detail="Expiry date could not be parsed",
            ))
            continue
        if now > expires:
            findings.append(AuditFinding(
                finding_id=f"expired-{grant.grant_id}",
                category="expired_grant",
                severity="high",
                message=f"Grant {grant.grant_id} is expired (expired at {grant.expires_at}) but still active",
                grant_id=grant.grant_id,
                token_id=grant.token_id,
                intent_id=grant.intent_id,
                detail=f"Expired at {grant.expires_at}, now is {now.isoformat()}",
            ))
    return findings


def _check_broad_wildcard_grants(wallet: CapabilityWallet) -> list[AuditFinding]:
    """Find grants with overly broad wildcard actions."""
    findings: list[AuditFinding] = []
    all_grants = wallet.list()
    for grant in all_grants:
        for action in grant.allowed_actions:
            if _is_broad_wildcard(action):
                findings.append(AuditFinding(
                    finding_id=f"wildcard-{grant.grant_id}-{action}",
                    category="wildcard_grant",
                    severity="warn",
                    message=f"Grant {grant.grant_id} has broad wildcard action: {action}",
                    grant_id=grant.grant_id,
                    token_id=grant.token_id,
                    intent_id=grant.intent_id,
                    detail=f"Action '{action}' is a broad wildcard",
                ))
    return findings


def _check_high_risk_actions(wallet: CapabilityWallet) -> list[AuditFinding]:
    """Find grants that allow high-risk actions."""
    findings: list[AuditFinding] = []
    all_grants = wallet.list()
    for grant in all_grants:
        for action in grant.allowed_actions:
            if _is_high_risk_action(action):
                findings.append(AuditFinding(
                    finding_id=f"highrisk-{grant.grant_id}-{action}",
                    category="high_risk_action",
                    severity="high",
                    message=f"Grant {grant.grant_id} allows high-risk action: {action}",
                    grant_id=grant.grant_id,
                    token_id=grant.token_id,
                    intent_id=grant.intent_id,
                    detail=f"Action '{action}' is high-risk",
                ))
    return findings


def _check_revoked_grants_referenced(wallet: CapabilityWallet) -> list[AuditFinding]:
    """Find revoked grants that are still referenced as parent by active grants."""
    findings: list[AuditFinding] = []
    revoked_grants = wallet.list(status="revoked")
    revoked_ids = {g.grant_id for g in revoked_grants}
    active_grants = wallet.list(status="active")
    for grant in active_grants:
        if grant.parent_grant_id and grant.parent_grant_id in revoked_ids:
            findings.append(AuditFinding(
                finding_id=f"revoked-ref-{grant.grant_id}",
                category="revoked_referenced",
                severity="critical",
                message=f"Active grant {grant.grant_id} references revoked parent grant {grant.parent_grant_id}",
                grant_id=grant.grant_id,
                token_id=grant.token_id,
                intent_id=grant.intent_id,
                detail=f"Parent grant {grant.parent_grant_id} is revoked",
            ))
    return findings


def _check_secret_patterns_in_text(text: str, source: str) -> list[AuditFinding]:
    """Scan text for secret-like patterns, redacting values in findings."""
    findings: list[AuditFinding] = []
    for pattern_name, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            matched_text = match.group()
            redacted = _redact_value(matched_text)
            findings.append(AuditFinding(
                finding_id=f"secret-{pattern_name}-{source[:40]}",
                category="secret_pattern",
                severity="critical",
                message=f"Secret pattern '{pattern_name}' found in {source}",
                detail=f"Pattern: {pattern_name}, redacted value: {redacted}",
            ))
    return findings


def audit_wallet(wallet: CapabilityWallet) -> AuthorityAuditReport:
    """
    Run a full authority audit on a CapabilityWallet.

    Checks:
    - Expired active grants
    - Broad wildcard grants
    - High-risk actions
    - Revoked grants still referenced
    """
    report = AuthorityAuditReport()
    all_grants = wallet.list()
    report.scanned_grants = len(all_grants)

    for check in (
        _check_expired_grants,
        _check_broad_wildcard_grants,
        _check_high_risk_actions,
        _check_revoked_grants_referenced,
    ):
        findings = check(wallet)
        for finding in findings:
            report.add_finding(finding)

    return report


def audit_text(text: str, source: str = "<text>") -> AuthorityAuditReport:
    """
    Scan text for secret-like patterns.

    Args:
        text: The text to scan.
        source: A human-readable source identifier (e.g. filename).

    Returns:
        An AuthorityAuditReport with findings for any detected secrets.
    """
    report = AuthorityAuditReport()
    report.scanned_text_blocks = 1

    findings = _check_secret_patterns_in_text(text, source)
    for finding in findings:
        report.add_finding(finding)

    return report


def audit_file(filepath: str) -> AuthorityAuditReport:
    """
    Scan a file for secret-like patterns.

    Args:
        filepath: Path to the file to scan.

    Returns:
        An AuthorityAuditReport with findings for any detected secrets.
    """
    report = AuthorityAuditReport()
    report.scanned_files = 1

    try:
        with open(filepath, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    except (FileNotFoundError, PermissionError, IsADirectoryError) as e:
        report.add_finding(AuditFinding(
            finding_id=f"file-error-{filepath}",
            category="file_error",
            severity="warn",
            message=f"Cannot read file {filepath}: {e}",
            detail=str(e),
        ))
        return report

    findings = _check_secret_patterns_in_text(content, filepath)
    for finding in findings:
        report.add_finding(finding)

    return report


def audit_files(filepaths: Iterable[str]) -> AuthorityAuditReport:
    """
    Scan multiple files for secret-like patterns.

    Args:
        filepaths: Iterable of file paths to scan.

    Returns:
        An AuthorityAuditReport with aggregated findings.
    """
    report = AuthorityAuditReport()
    for filepath in filepaths:
        file_report = audit_file(filepath)
        report.scanned_files += file_report.scanned_files
        for finding in file_report.findings:
            report.add_finding(finding)
    return report
