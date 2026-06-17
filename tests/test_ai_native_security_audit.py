"""
Tests for the security audit report generator.

Exercises:
- SecurityAuditReport creation and properties
- run_security_audit with wallet, text, and file scanning
- Format serialization (json, markdown, text)
- Edge cases: empty wallet, no findings, malformed expiry
- compare_reports for regression testing
"""

import json
import os
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.security_audit import (
    SecurityAuditReport,
    UnknownReportFormatError,
    audit_file_and_report,
    audit_files_and_report,
    audit_text_and_report,
    audit_wallet_and_report,
    compare_reports,
    run_security_audit,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def wallet(tmp_path: Path) -> CapabilityWallet:
    """Create a fresh CapabilityWallet for testing."""
    db_path = tmp_path / "test_wallet.db"
    return CapabilityWallet(str(db_path), signing_key=b"test-key-32-bytes-long!!")


@pytest.fixture
def wallet_with_grants(wallet: CapabilityWallet) -> CapabilityWallet:
    """Create a wallet with various grants for testing."""
    # Active grant with broad wildcard
    wallet.issue_for_intent(
        intent_id="intent-001",
        subject="agent-alpha",
        adapter="*",
        allowed_actions=["*"],
        granted_capabilities=["read", "write"],
        ttl_seconds=3600,
    )

    # Active grant with high-risk action
    wallet.issue_for_intent(
        intent_id="intent-002",
        subject="agent-beta",
        adapter="filesystem",
        allowed_actions=["filesystem:delete", "filesystem:read"],
        granted_capabilities=["delete"],
        ttl_seconds=3600,
    )

    # Grant with specific actions (no wildcard)
    wallet.issue_for_intent(
        intent_id="intent-003",
        subject="agent-gamma",
        adapter="command",
        allowed_actions=["command:execute", "command:check"],
        granted_capabilities=["run"],
        ttl_seconds=3600,
    )

    return wallet


@pytest.fixture
def wallet_with_expired_grant(wallet: CapabilityWallet) -> CapabilityWallet:
    """Create a wallet with an expired grant."""
    # Issue a grant with a very short TTL
    grant = wallet.issue_for_intent(
        intent_id="intent-expired",
        subject="agent-expired",
        adapter="*",
        allowed_actions=["read"],
        ttl_seconds=0,  # expires immediately
    )
    return wallet


@pytest.fixture
def temp_file_with_secret(tmp_path: Path) -> str:
    """Create a temporary file containing a secret-like pattern."""
    filepath = tmp_path / "config.txt"
    content = (
        "DATABASE_URL=postgres://localhost:5432/mydb\n"
        "API_KEY = sk-abc123def456ghi789jkl012mno345pqr678stu\n"
        "SECRET_TOKEN=my-secret-token-here\n"
    )
    filepath.write_text(content)
    return str(filepath)


@pytest.fixture
def temp_file_clean(tmp_path: Path) -> str:
    """Create a temporary file with no secrets."""
    filepath = tmp_path / "clean.txt"
    content = (
        "DATABASE_URL=postgres://localhost:5432/mydb\n"
        "LOG_LEVEL=info\n"
    )
    filepath.write_text(content)
    return str(filepath)


# ---------------------------------------------------------------------------
# SecurityAuditReport tests
# ---------------------------------------------------------------------------


class TestSecurityAuditReport:
    """Tests for the SecurityAuditReport dataclass."""

    def test_create_empty_report(self) -> None:
        """Creating an empty report should succeed."""
        report = SecurityAuditReport(
            report_id="test-001",
            created_at="2025-01-01T00:00:00.000000Z",
        )
        assert report.report_id == "test-001"
        assert report.total_findings == 0
        assert report.critical_count == 0
        assert report.high_count == 0
        assert report.warn_count == 0
        assert report.info_count == 0
        assert report.scanned_grants == 0
        assert report.scanned_files == 0
        assert report.scanned_text_blocks == 0

    def test_report_with_findings(self) -> None:
        """Report should correctly count findings by severity."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="critical",
            message="Critical issue",
        ))
        authority_report.add_finding(AuditFinding(
            finding_id="f2", category="test", severity="high",
            message="High issue",
        ))
        authority_report.add_finding(AuditFinding(
            finding_id="f3", category="test", severity="warn",
            message="Warning",
        ))
        authority_report.add_finding(AuditFinding(
            finding_id="f4", category="test", severity="info",
            message="Info",
        ))
        authority_report.scanned_grants = 10
        authority_report.scanned_files = 5
        authority_report.scanned_text_blocks = 3

        report = SecurityAuditReport(
            report_id="test-002",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        assert report.total_findings == 4
        assert report.critical_count == 1
        assert report.high_count == 1
        assert report.warn_count == 1
        assert report.info_count == 1
        assert report.scanned_grants == 10
        assert report.scanned_files == 5
        assert report.scanned_text_blocks == 3

    def test_findings_by_severity(self) -> None:
        """findings_by_severity should filter correctly."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="critical",
            message="Critical",
        ))
        authority_report.add_finding(AuditFinding(
            finding_id="f2", category="test", severity="high",
            message="High",
        ))

        report = SecurityAuditReport(
            report_id="test-003",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        critical = report.findings_by_severity("critical")
        assert len(critical) == 1
        assert critical[0].finding_id == "f1"

        high = report.findings_by_severity("high")
        assert len(high) == 1
        assert high[0].finding_id == "f2"

        warn = report.findings_by_severity("warn")
        assert len(warn) == 0

    def test_findings_by_category(self) -> None:
        """findings_by_category should filter correctly."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="expired_grant", severity="high",
            message="Expired",
        ))
        authority_report.add_finding(AuditFinding(
            finding_id="f2", category="wildcard_grant", severity="warn",
            message="Wildcard",
        ))

        report = SecurityAuditReport(
            report_id="test-004",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        expired = report.findings_by_category("expired_grant")
        assert len(expired) == 1
        assert expired[0].finding_id == "f1"

        wildcard = report.findings_by_category("wildcard_grant")
        assert len(wildcard) == 1
        assert wildcard[0].finding_id == "f2"

    def test_critical_findings(self) -> None:
        """critical_findings should return only critical findings."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="critical",
            message="Critical",
        ))
        authority_report.add_finding(AuditFinding(
            finding_id="f2", category="test", severity="high",
            message="High",
        ))

        report = SecurityAuditReport(
            report_id="test-005",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        critical = report.critical_findings()
        assert len(critical) == 1
        assert critical[0].finding_id == "f1"

    def test_high_findings(self) -> None:
        """high_findings should return only high-severity findings."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="critical",
            message="Critical",
        ))
        authority_report.add_finding(AuditFinding(
            finding_id="f2", category="test", severity="high",
            message="High",
        ))

        report = SecurityAuditReport(
            report_id="test-006",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        high = report.high_findings()
        assert len(high) == 1
        assert high[0].finding_id == "f2"


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSecurityAuditReportSerialization:
    """Tests for SecurityAuditReport serialization."""

    def test_to_dict(self) -> None:
        """to_dict should produce a valid dict."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="critical",
            message="Critical issue",
            grant_id="grant-001",
            token_id="token-001",
            intent_id="intent-001",
            detail="Something bad",
        ))

        report = SecurityAuditReport(
            report_id="test-007",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
            metadata={"source": "test"},
        )

        d = report.to_dict()
        assert d["report_id"] == "test-007"
        assert d["created_at"] == "2025-01-01T00:00:00.000000Z"
        assert d["report_version"] == "1.0.0"
        assert d["metadata"] == {"source": "test"}
        assert d["summary"]["total_findings"] == 1
        assert d["summary"]["critical"] == 1
        assert len(d["findings"]) == 1
        assert d["findings"][0]["finding_id"] == "f1"
        assert d["findings"][0]["grant_id"] == "grant-001"
        assert d["findings"][0]["token_id"] == "token-001"
        assert d["findings"][0]["intent_id"] == "intent-001"

    def test_to_json(self) -> None:
        """to_json should produce valid JSON."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="info",
            message="Info message",
        ))

        report = SecurityAuditReport(
            report_id="test-008",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        json_str = report.to_json()
        parsed = json.loads(json_str)
        assert parsed["report_id"] == "test-008"
        assert parsed["summary"]["total_findings"] == 1

    def test_to_markdown(self) -> None:
        """to_markdown should produce a Markdown string."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="critical",
            message="Critical issue",
        ))

        report = SecurityAuditReport(
            report_id="test-009",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        md = report.to_markdown()
        assert "# Security Audit Report: test-009" in md
        assert "## Summary" in md
        assert "## Critical Findings (1)" in md
        assert "### f1" in md
        assert "Critical issue" in md

    def test_to_markdown_no_findings(self) -> None:
        """to_markdown should show 'No Findings' when empty."""
        report = SecurityAuditReport(
            report_id="test-010",
            created_at="2025-01-01T00:00:00.000000Z",
        )

        md = report.to_markdown()
        assert "## No Findings" in md
        assert "No security issues were detected." in md

    def test_to_text(self) -> None:
        """to_text should produce a plain text summary."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="high",
            message="High issue",
            detail="Some detail",
        ))

        report = SecurityAuditReport(
            report_id="test-011",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        text = report.to_text()
        assert "Security Audit Report: test-011" in text
        assert "[HIGH] f1: High issue" in text
        assert "Detail: Some detail" in text

    def test_to_text_no_findings(self) -> None:
        """to_text should show 'No findings' when empty."""
        report = SecurityAuditReport(
            report_id="test-012",
            created_at="2025-01-01T00:00:00.000000Z",
        )

        text = report.to_text()
        assert "No findings." in text

    def test_format_json(self) -> None:
        """format('json') should return JSON."""
        report = SecurityAuditReport(
            report_id="test-013",
            created_at="2025-01-01T00:00:00.000000Z",
        )
        result = report.format("json")
        parsed = json.loads(result)
        assert parsed["report_id"] == "test-013"

    def test_format_markdown(self) -> None:
        """format('markdown') should return Markdown."""
        report = SecurityAuditReport(
            report_id="test-014",
            created_at="2025-01-01T00:00:00.000000Z",
        )
        result = report.format("markdown")
        assert "# Security Audit Report: test-014" in result

    def test_format_text(self) -> None:
        """format('text') should return plain text."""
        report = SecurityAuditReport(
            report_id="test-015",
            created_at="2025-01-01T00:00:00.000000Z",
        )
        result = report.format("text")
        assert "Security Audit Report: test-015" in result

    def test_format_unknown(self) -> None:
        """format('unknown') should raise UnknownReportFormatError."""
        report = SecurityAuditReport(
            report_id="test-016",
            created_at="2025-01-01T00:00:00.000000Z",
        )
        with pytest.raises(UnknownReportFormatError):
            report.format("unknown")


# ---------------------------------------------------------------------------
# run_security_audit tests
# ---------------------------------------------------------------------------


class TestRunSecurityAudit:
    """Tests for run_security_audit."""

    def test_audit_empty_wallet(self, wallet: CapabilityWallet) -> None:
        """Auditing an empty wallet should produce no findings."""
        report = run_security_audit(wallet)
        assert report.total_findings == 0
        assert report.scanned_grants == 0

    def test_audit_wallet_with_grants(self, wallet_with_grants: CapabilityWallet) -> None:
        """Auditing a wallet with grants should find issues."""
        report = run_security_audit(wallet_with_grants)
        # Should find wildcard grant and high-risk action
        assert report.total_findings >= 2
        assert report.scanned_grants >= 3

    def test_audit_wallet_with_expired_grant(self, wallet_with_expired_grant: CapabilityWallet) -> None:
        """Auditing a wallet with an expired grant should find it."""
        report = run_security_audit(wallet_with_expired_grant)
        expired = report.findings_by_category("expired_grant")
        assert len(expired) >= 1

    def test_audit_with_text_blocks(self, wallet: CapabilityWallet) -> None:
        """Auditing with text blocks should scan for secrets."""
        text_blocks = [
            ("config.txt", "API_KEY = sk-abc123def456ghi789jkl012mno345pqr678stu"),
            ("clean.txt", "LOG_LEVEL=info"),
        ]
        report = run_security_audit(wallet, text_blocks=text_blocks)
        secrets = report.findings_by_category("secret_pattern")
        assert len(secrets) >= 1
        assert report.scanned_text_blocks >= 2

    def test_audit_with_files(self, wallet: CapabilityWallet, temp_file_with_secret: str, temp_file_clean: str) -> None:
        """Auditing with files should scan for secrets."""
        report = run_security_audit(wallet, file_paths=[temp_file_with_secret, temp_file_clean])
        secrets = report.findings_by_category("secret_pattern")
        assert len(secrets) >= 1
        assert report.scanned_files >= 2

    def test_audit_with_metadata(self, wallet: CapabilityWallet) -> None:
        """Auditing with metadata should include it in the report."""
        metadata = {"source": "ci-pipeline", "run_id": "12345"}
        report = run_security_audit(wallet, metadata=metadata)
        assert report.metadata == metadata

    def test_audit_wallet_and_report_json(self, wallet_with_grants: CapabilityWallet) -> None:
        """audit_wallet_and_report should return JSON by default."""
        result = audit_wallet_and_report(wallet_with_grants)
        parsed = json.loads(result)
        assert "report_id" in parsed
        assert "summary" in parsed
        assert "findings" in parsed

    def test_audit_wallet_and_report_markdown(self, wallet_with_grants: CapabilityWallet) -> None:
        """audit_wallet_and_report should return Markdown when requested."""
        result = audit_wallet_and_report(wallet_with_grants, fmt="markdown")
        assert "# Security Audit Report:" in result

    def test_audit_text_and_report(self) -> None:
        """audit_text_and_report should scan text and return a report."""
        text = "API_KEY = sk-abc123def456ghi789jkl012mno345pqr678stu"
        result = audit_text_and_report(text, source="test.txt")
        parsed = json.loads(result)
        assert parsed["summary"]["total_findings"] >= 1

    def test_audit_text_and_report_clean(self) -> None:
        """audit_text_and_report with clean text should have no findings."""
        text = "LOG_LEVEL=info\nDATABASE_URL=postgres://localhost:5432/mydb"
        result = audit_text_and_report(text, source="clean.txt")
        parsed = json.loads(result)
        assert parsed["summary"]["total_findings"] == 0

    def test_audit_file_and_report(self, temp_file_with_secret: str) -> None:
        """audit_file_and_report should scan a file and return a report."""
        result = audit_file_and_report(temp_file_with_secret)
        parsed = json.loads(result)
        assert parsed["summary"]["total_findings"] >= 1

    def test_audit_file_and_report_clean(self, temp_file_clean: str) -> None:
        """audit_file_and_report with a clean file should have no findings."""
        result = audit_file_and_report(temp_file_clean)
        parsed = json.loads(result)
        assert parsed["summary"]["total_findings"] == 0

    def test_audit_files_and_report(self, temp_file_with_secret: str, temp_file_clean: str) -> None:
        """audit_files_and_report should scan multiple files."""
        result = audit_files_and_report([temp_file_with_secret, temp_file_clean])
        parsed = json.loads(result)
        assert parsed["summary"]["scanned_files"] >= 2
        assert parsed["summary"]["total_findings"] >= 1


# ---------------------------------------------------------------------------
# compare_reports tests
# ---------------------------------------------------------------------------


class TestCompareReports:
    """Tests for compare_reports."""

    def test_compare_identical_reports(self) -> None:
        """Comparing identical reports should show no changes."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="high",
            message="Issue",
        ))

        report1 = SecurityAuditReport(
            report_id="r1",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )
        report2 = SecurityAuditReport(
            report_id="r2",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        diff = compare_reports(report1, report2)
        assert len(diff["new_findings"]) == 0
        assert len(diff["resolved_findings"]) == 0

    def test_compare_with_new_findings(self) -> None:
        """Comparing should detect new findings."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        before = AuthorityAuditReport()
        before.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="high",
            message="Issue",
        ))

        after = AuthorityAuditReport()
        after.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="high",
            message="Issue",
        ))
        after.add_finding(AuditFinding(
            finding_id="f2", category="test", severity="critical",
            message="New critical issue",
        ))

        report_before = SecurityAuditReport(
            report_id="r1",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=before,
        )
        report_after = SecurityAuditReport(
            report_id="r2",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=after,
        )

        diff = compare_reports(report_before, report_after)
        assert len(diff["new_findings"]) == 1
        assert diff["new_findings"][0]["finding_id"] == "f2"
        assert len(diff["resolved_findings"]) == 0

    def test_compare_with_resolved_findings(self) -> None:
        """Comparing should detect resolved findings."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        before = AuthorityAuditReport()
        before.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="high",
            message="Issue",
        ))
        before.add_finding(AuditFinding(
            finding_id="f2", category="test", severity="critical",
            message="Critical issue",
        ))

        after = AuthorityAuditReport()
        after.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="high",
            message="Issue",
        ))

        report_before = SecurityAuditReport(
            report_id="r1",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=before,
        )
        report_after = SecurityAuditReport(
            report_id="r2",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=after,
        )

        diff = compare_reports(report_before, report_after)
        assert len(diff["new_findings"]) == 0
        assert len(diff["resolved_findings"]) == 1
        assert diff["resolved_findings"][0]["finding_id"] == "f2"

    def test_compare_summary_counts(self) -> None:
        """Comparing should include summary counts."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        before = AuthorityAuditReport()
        before.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="high",
            message="Issue",
        ))

        after = AuthorityAuditReport()
        after.add_finding(AuditFinding(
            finding_id="f1", category="test", severity="high",
            message="Issue",
        ))
        after.add_finding(AuditFinding(
            finding_id="f2", category="test", severity="critical",
            message="Critical",
        ))

        report_before = SecurityAuditReport(
            report_id="r1",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=before,
        )
        report_after = SecurityAuditReport(
            report_id="r2",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=after,
        )

        diff = compare_reports(report_before, report_after)
        assert diff["summary_before"]["total_findings"] == 1
        assert diff["summary_after"]["total_findings"] == 2
        assert diff["summary_before"]["critical"] == 0
        assert diff["summary_after"]["critical"] == 1


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_wallet_no_findings(self, wallet: CapabilityWallet) -> None:
        """An empty wallet should produce no findings."""
        report = run_security_audit(wallet)
        assert report.total_findings == 0
        assert report.scanned_grants == 0

    def test_empty_text_blocks(self, wallet: CapabilityWallet) -> None:
        """Empty text blocks should not cause errors."""
        report = run_security_audit(wallet, text_blocks=[])
        assert report.total_findings == 0

    def test_empty_file_paths(self, wallet: CapabilityWallet) -> None:
        """Empty file paths should not cause errors."""
        report = run_security_audit(wallet, file_paths=[])
        assert report.total_findings == 0

    def test_none_text_blocks(self, wallet: CapabilityWallet) -> None:
        """None text blocks should not cause errors."""
        report = run_security_audit(wallet, text_blocks=None)
        assert report.total_findings == 0

    def test_none_file_paths(self, wallet: CapabilityWallet) -> None:
        """None file paths should not cause errors."""
        report = run_security_audit(wallet, file_paths=None)
        assert report.total_findings == 0

    def test_nonexistent_file(self, wallet: CapabilityWallet) -> None:
        """Auditing a nonexistent file should produce a file_error finding."""
        report = run_security_audit(wallet, file_paths=["/nonexistent/path/file.txt"])
        file_errors = report.findings_by_category("file_error")
        assert len(file_errors) >= 1

    def test_report_with_metadata(self) -> None:
        """Report should carry metadata."""
        report = SecurityAuditReport(
            report_id="test-edge-001",
            created_at="2025-01-01T00:00:00.000000Z",
            metadata={"env": "production", "version": "1.0"},
        )
        assert report.metadata["env"] == "production"
        assert report.metadata["version"] == "1.0"

    def test_report_version_constant(self) -> None:
        """Report version should be 1.0.0."""
        report = SecurityAuditReport(
            report_id="test-version",
            created_at="2025-01-01T00:00:00.000000Z",
        )
        assert report.report_version == "1.0.0"

    def test_finding_with_all_fields(self) -> None:
        """Finding with all optional fields should serialize correctly."""
        from agent_environment_lab.ai_native.authority_audit import AuditFinding, AuthorityAuditReport

        authority_report = AuthorityAuditReport()
        authority_report.add_finding(AuditFinding(
            finding_id="f-complete",
            category="expired_grant",
            severity="critical",
            message="Complete finding",
            grant_id="grant-999",
            token_id="token-999",
            intent_id="intent-999",
            detail="All fields present",
        ))

        report = SecurityAuditReport(
            report_id="test-complete",
            created_at="2025-01-01T00:00:00.000000Z",
            authority_report=authority_report,
        )

        d = report.to_dict()
        finding = d["findings"][0]
        assert finding["finding_id"] == "f-complete"
        assert finding["grant_id"] == "grant-999"
        assert finding["token_id"] == "token-999"
        assert finding["intent_id"] == "intent-999"
        assert finding["detail"] == "All fields present"
