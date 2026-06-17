"""
Tests for the authority audit and secret scanner module.
"""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from agent_environment_lab.ai_native.authority_audit import (
    AuditFinding,
    AuthorityAuditReport,
    audit_wallet,
    audit_text,
    audit_file,
    audit_files,
    _redact_value,
    _is_broad_wildcard,
    _is_high_risk_action,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_wallet(db_path: str | Path) -> CapabilityWallet:
    return CapabilityWallet(str(db_path))


def _future_iso(days: int = 1) -> str:
    return (datetime.now(timezone.utc) + timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


def _past_iso(days: int = 1) -> str:
    return (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Unit tests for helpers
# ---------------------------------------------------------------------------

class TestRedactValue:
    def test_short_value(self) -> None:
        assert _redact_value("short") == "****"

    def test_long_value(self) -> None:
        result = _redact_value("abcdefghijklmnop")
        assert result == "abcd...mnop"
        assert "abcdefghijklmnop" not in result

    def test_exact_eight(self) -> None:
        assert _redact_value("12345678") == "****"


class TestIsBroadWildcard:
    def test_star(self) -> None:
        assert _is_broad_wildcard("*") is True

    def test_adapter_star(self) -> None:
        assert _is_broad_wildcard("files:*") is True

    def test_star_action(self) -> None:
        assert _is_broad_wildcard("*:read") is True

    def test_specific(self) -> None:
        assert _is_broad_wildcard("files:read") is False

    def test_empty(self) -> None:
        assert _is_broad_wildcard("") is False


class TestIsHighRiskAction:
    def test_delete(self) -> None:
        assert _is_high_risk_action("delete") is True

    def test_destroy(self) -> None:
        assert _is_high_risk_action("destroy") is True

    def test_read(self) -> None:
        assert _is_high_risk_action("read") is False

    def test_exec(self) -> None:
        assert _is_high_risk_action("exec") is True

    def test_case_insensitive(self) -> None:
        assert _is_high_risk_action("DELETE") is True


# ---------------------------------------------------------------------------
# Tests for audit_wallet
# ---------------------------------------------------------------------------

class TestAuditWalletExpiredGrants:
    def test_no_expired(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            ttl_seconds=3600,
        )
        report = audit_wallet(wallet)
        expired = [f for f in report.findings if f.category == "expired_grant"]
        assert len(expired) == 0
        wallet.close()

    def test_expired_grant_detected(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        # Issue a grant with a past expiry
        grant = wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            ttl_seconds=1,
        )
        # Manually set expiry to past
        past = _past_iso(1)
        wallet._conn.execute(
            "UPDATE wallet_grants SET expires_at = ? WHERE grant_id = ?",
            (past, grant.grant_id),
        )
        wallet._conn.commit()
        report = audit_wallet(wallet)
        expired = [f for f in report.findings if f.category == "expired_grant"]
        assert len(expired) >= 1
        assert expired[0].severity == "high"
        wallet.close()

    def test_malformed_expiry(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        grant = wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            ttl_seconds=3600,
        )
        wallet._conn.execute(
            "UPDATE wallet_grants SET expires_at = 'not-a-date' WHERE grant_id = ?",
            (grant.grant_id,),
        )
        wallet._conn.commit()
        report = audit_wallet(wallet)
        malformed = [f for f in report.findings if f.category == "expired_grant"]
        assert len(malformed) >= 1
        assert malformed[0].severity == "warn"
        wallet.close()


class TestAuditWalletBroadWildcard:
    def test_no_wildcard(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            allowed_actions=["files:read", "files:write"],
            ttl_seconds=3600,
        )
        report = audit_wallet(wallet)
        wildcard = [f for f in report.findings if f.category == "wildcard_grant"]
        assert len(wildcard) == 0
        wallet.close()

    def test_star_wildcard(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            allowed_actions=["*"],
            ttl_seconds=3600,
        )
        report = audit_wallet(wallet)
        wildcard = [f for f in report.findings if f.category == "wildcard_grant"]
        assert len(wildcard) >= 1
        assert wildcard[0].severity == "warn"
        wallet.close()

    def test_adapter_wildcard(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            allowed_actions=["files:*"],
            ttl_seconds=3600,
        )
        report = audit_wallet(wallet)
        wildcard = [f for f in report.findings if f.category == "wildcard_grant"]
        assert len(wildcard) >= 1
        wallet.close()


class TestAuditWalletHighRisk:
    def test_no_high_risk(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            allowed_actions=["files:read"],
            ttl_seconds=3600,
        )
        report = audit_wallet(wallet)
        highrisk = [f for f in report.findings if f.category == "high_risk_action"]
        assert len(highrisk) == 0
        wallet.close()

    def test_delete_detected(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            allowed_actions=["delete"],
            ttl_seconds=3600,
        )
        report = audit_wallet(wallet)
        highrisk = [f for f in report.findings if f.category == "high_risk_action"]
        assert len(highrisk) >= 1
        assert highrisk[0].severity == "high"
        wallet.close()


class TestAuditWalletRevokedReferenced:
    def test_no_revoked_ref(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        parent = wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            ttl_seconds=3600,
        )
        wallet.attenuate(
            grant_id=parent.grant_id,
            allowed_actions=["files:read"],
        )
        report = audit_wallet(wallet)
        revoked_ref = [f for f in report.findings if f.category == "revoked_referenced"]
        assert len(revoked_ref) == 0
        wallet.close()

    def test_revoked_parent_referenced(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        parent = wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            ttl_seconds=3600,
        )
        child = wallet.attenuate(
            grant_id=parent.grant_id,
            allowed_actions=["files:read"],
        )
        wallet.revoke(parent.grant_id)
        report = audit_wallet(wallet)
        revoked_ref = [f for f in report.findings if f.category == "revoked_referenced"]
        assert len(revoked_ref) >= 1
        assert revoked_ref[0].severity == "critical"
        wallet.close()


# ---------------------------------------------------------------------------
# Tests for audit_text
# ---------------------------------------------------------------------------

class TestAuditText:
    def test_no_secrets(self) -> None:
        report = audit_text("Hello, this is a safe text.", source="test.txt")
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) == 0

    def test_sk_key_detected(self) -> None:
        text = "My API key is sk-abc123def456ghi789jkl012mno345pqr678stu901vwx234yz"
        report = audit_text(text, source="env.txt")
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) >= 1
        # Ensure the actual secret value is not in the finding message or detail
        for s in secrets:
            assert "sk-abc123def456ghi789jkl012mno345pqr678stu901vwx234yz" not in s.message
            assert s.detail is None or "sk-abc123def456ghi789jkl012mno345pqr678stu901vwx234yz" not in s.detail

    def test_api_key_detected(self) -> None:
        text = "export API_KEY=mysecretkey12345"
        report = audit_text(text, source="script.sh")
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) >= 1
        for s in secrets:
            assert "mysecretkey12345" not in s.message
            assert s.detail is None or "mysecretkey12345" not in s.detail

    def test_token_detected(self) -> None:
        text = "token=ghp_abcdefghijklmnopqrstuvwxyz1234567890"
        report = audit_text(text, source="config.txt")
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) >= 1
        for s in secrets:
            assert "ghp_abcdefghijklmnopqrstuvwxyz1234567890" not in s.message

    def test_private_key_detected(self) -> None:
        text = "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQDC\n-----END PRIVATE KEY-----"
        report = audit_text(text, source="key.pem")
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) >= 1
        for s in secrets:
            assert "MIIEvQIBADANBgkqhkiG9w0BAQEFAASCBKcwggSjAgEAAoIBAQDC" not in s.message

    def test_multiple_secrets(self) -> None:
        text = "sk-abc123def456ghi789jkl012mno345pqr678stu901vwx234yz and API_KEY=mykey123"
        report = audit_text(text, source="mixed.txt")
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) >= 2

    def test_redacted_in_detail(self) -> None:
        text = "token=abcdefghijklmnop"
        report = audit_text(text, source="test.txt")
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) >= 1
        # The detail should contain a redacted version, not the full value
        detail = secrets[0].detail or ""
        assert "abcdefghijklmnop" not in detail
        assert "abcd" in detail or "****" in detail


# ---------------------------------------------------------------------------
# Tests for audit_file
# ---------------------------------------------------------------------------

class TestAuditFile:
    def test_file_not_found(self) -> None:
        report = audit_file("/nonexistent/file.txt")
        errors = [f for f in report.findings if f.category == "file_error"]
        assert len(errors) >= 1
        assert errors[0].severity == "warn"

    def test_file_with_secret(self, tmp_path: Path) -> None:
        filepath = tmp_path / "secret.txt"
        filepath.write_text("API_KEY=supersecretvalue123")
        report = audit_file(str(filepath))
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) >= 1
        for s in secrets:
            assert "supersecretvalue123" not in s.message
            assert s.detail is None or "supersecretvalue123" not in s.detail

    def test_file_clean(self, tmp_path: Path) -> None:
        filepath = tmp_path / "clean.txt"
        filepath.write_text("Hello, world!")
        report = audit_file(str(filepath))
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) == 0


# ---------------------------------------------------------------------------
# Tests for audit_files
# ---------------------------------------------------------------------------

class TestAuditFiles:
    def test_multiple_files(self, tmp_path: Path) -> None:
        clean = tmp_path / "clean.txt"
        clean.write_text("safe content")
        secret = tmp_path / "secret.env"
        secret.write_text("API_KEY=mykey123")
        report = audit_files([str(clean), str(secret)])
        assert report.scanned_files == 2
        secrets = [f for f in report.findings if f.category == "secret_pattern"]
        assert len(secrets) >= 1

    def test_no_files(self) -> None:
        report = audit_files([])
        assert report.scanned_files == 0
        assert report.total_findings == 0


# ---------------------------------------------------------------------------
# Integration test: no secret values leak in any finding
# ---------------------------------------------------------------------------

class TestNoSecretLeak:
    def test_wallet_audit_no_leak(self, tmp_path: Path) -> None:
        db = tmp_path / "test.db"
        wallet = _make_wallet(db)
        wallet.issue_for_intent(
            intent_id="intent-1",
            subject="test-subject",
            allowed_actions=["*", "delete"],
            ttl_seconds=1,
        )
        report = audit_wallet(wallet)
        for finding in report.findings:
            # Ensure no finding contains a raw secret-like value
            assert "sk-" not in finding.message
            assert "API_KEY" not in finding.message
            assert "PRIVATE KEY" not in finding.message
            if finding.detail:
                assert "sk-" not in finding.detail
                assert "API_KEY" not in finding.detail
                assert "PRIVATE KEY" not in finding.detail
        wallet.close()

    def test_text_audit_no_leak(self) -> None:
        text = "sk-abc123def456ghi789jkl012mno345pqr678stu901vwx234yz"
        report = audit_text(text, source="test.txt")
        for finding in report.findings:
            assert "sk-abc123def456ghi789jkl012mno345pqr678stu901vwx234yz" not in finding.message
            if finding.detail:
                assert "sk-abc123def456ghi789jkl012mno345pqr678stu901vwx234yz" not in finding.detail
