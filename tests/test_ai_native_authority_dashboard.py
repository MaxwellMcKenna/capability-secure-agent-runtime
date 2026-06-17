"""
Tests for the authority dashboard data model.

Tests cover:
- Building a dashboard from a wallet with grants
- Grant summary computation (is_expired, is_revokable, revoke_ref)
- Intent authority summary
- Revokable grants filtering
- Serialization (dict, JSON, Markdown)
- Edge cases: empty wallet, expired grants, revoked grants, missing intent store
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.authority_dashboard import (
    AuthorityDashboard,
    GrantSummary,
    IntentAuthoritySummary,
    build_authority_dashboard,
    dashboard_to_dict,
    dashboard_to_json,
    dashboard_to_markdown,
    get_grant_detail,
    get_intent_authority,
    get_revokable_grants,
    GrantNotFoundError,
    IntentNotFoundError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.intent_cell import IntentCellStore, IntentCell


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_wallet(db_path: str | Path) -> CapabilityWallet:
    return CapabilityWallet(db_path)


def _make_intent_store(db_path: str | Path) -> IntentCellStore:
    return IntentCellStore(db_path)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _future_iso(seconds: int = 3600) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _past_iso(seconds: int = 3600) -> str:
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def wallet() -> CapabilityWallet:
    db_path = tempfile.mktemp(suffix=".db")
    w = _make_wallet(db_path)
    yield w
    w.close()
    if os.path.exists(db_path):
        os.unlink(db_path)


@pytest.fixture
def intent_store() -> IntentCellStore:
    db_path = tempfile.mktemp(suffix=".db")
    s = _make_intent_store(db_path)
    yield s
    s.close()
    if os.path.exists(db_path):
        os.unlink(db_path)


@pytest.fixture
def wallet_with_grants(wallet: CapabilityWallet) -> CapabilityWallet:
    """Wallet with a mix of active, revoked, and expired grants."""
    # Active grant
    wallet.issue_for_intent(
        intent_id="intent-001",
        subject="agent-alpha",
        adapter="filesystem",
        allowed_actions=["read", "write"],
        granted_capabilities=["file_access"],
        ttl_seconds=3600,
        metadata={"reason": "file read/write for data processing"},
    )

    # Another active grant for same intent
    wallet.issue_for_intent(
        intent_id="intent-001",
        subject="agent-alpha",
        adapter="network",
        allowed_actions=["https_get"],
        granted_capabilities=["network_access"],
        ttl_seconds=7200,
        metadata={"reason": "fetch external data"},
    )

    # Grant for a different intent
    wallet.issue_for_intent(
        intent_id="intent-002",
        subject="agent-beta",
        adapter="database",
        allowed_actions=["query"],
        granted_capabilities=["db_read"],
        ttl_seconds=3600,
        metadata={"reason": "read analytics data"},
    )

    # Revoked grant
    grant = wallet.issue_for_intent(
        intent_id="intent-003",
        subject="agent-gamma",
        adapter="admin",
        allowed_actions=["delete"],
        granted_capabilities=["admin_access"],
        ttl_seconds=3600,
        metadata={"reason": "cleanup task"},
    )
    wallet.revoke(grant.grant_id, reason="no longer needed")

    return wallet


# ---------------------------------------------------------------------------
# Tests: GrantSummary computation
# ---------------------------------------------------------------------------


class TestGrantSummary:
    def test_active_grant_summary(self, wallet: CapabilityWallet) -> None:
        grant = wallet.issue_for_intent(
            intent_id="intent-test",
            subject="agent-test",
            adapter="test",
            allowed_actions=["read"],
            granted_capabilities=["test_access"],
            ttl_seconds=3600,
            metadata={"reason": "test grant"},
        )
        summary = get_grant_detail(wallet, grant.grant_id)
        assert summary.grant_id == grant.grant_id
        assert summary.intent_id == "intent-test"
        assert summary.subject == "agent-test"
        assert summary.adapter == "test"
        assert summary.allowed_actions == ("read",)
        assert summary.granted_capabilities == ("test_access",)
        assert summary.status == "active"
        assert summary.is_expired is False
        assert summary.is_revokable is True
        assert summary.revoke_ref == f"ai://capability/{grant.grant_id}"
        assert summary.metadata.get("reason") == "test grant"

    def test_expired_grant_summary(self, wallet: CapabilityWallet) -> None:
        # Issue a grant with a very short TTL and wait for it to expire
        grant = wallet.issue_for_intent(
            intent_id="intent-expired",
            subject="agent-expired",
            adapter="test",
            allowed_actions=["read"],
            granted_capabilities=["test_access"],
            ttl_seconds=0,  # expires immediately
            metadata={"reason": "will expire"},
        )
        # Wait a tiny bit to ensure expiry
        time.sleep(0.01)
        summary = get_grant_detail(wallet, grant.grant_id)
        assert summary.status == "active"  # wallet doesn't auto-expire
        assert summary.is_expired is True
        assert summary.is_revokable is False  # expired grants are not revokable

    def test_revoked_grant_summary(self, wallet: CapabilityWallet) -> None:
        grant = wallet.issue_for_intent(
            intent_id="intent-revoked",
            subject="agent-revoked",
            adapter="test",
            allowed_actions=["delete"],
            granted_capabilities=["admin"],
            ttl_seconds=3600,
        )
        wallet.revoke(grant.grant_id, reason="test revocation")
        summary = get_grant_detail(wallet, grant.grant_id)
        assert summary.status == "revoked"
        assert summary.is_expired is False
        assert summary.is_revokable is False

    def test_grant_not_found(self, wallet: CapabilityWallet) -> None:
        with pytest.raises(GrantNotFoundError):
            get_grant_detail(wallet, "nonexistent-grant")


# ---------------------------------------------------------------------------
# Tests: build_authority_dashboard
# ---------------------------------------------------------------------------


class TestBuildAuthorityDashboard:
    def test_empty_wallet(self, wallet: CapabilityWallet) -> None:
        dashboard = build_authority_dashboard(wallet)
        assert dashboard.total_grants == 0
        assert dashboard.active_grants == 0
        assert dashboard.revoked_grants == 0
        assert dashboard.expired_grants == 0
        assert dashboard.total_intents == 0
        assert dashboard.intents == []
        assert dashboard.all_grants == []

    def test_dashboard_with_grants(self, wallet_with_grants: CapabilityWallet) -> None:
        dashboard = build_authority_dashboard(wallet_with_grants)
        assert dashboard.total_grants == 4  # 3 active + 1 revoked
        assert dashboard.active_grants == 3
        assert dashboard.revoked_grants == 1
        assert dashboard.total_intents == 3  # intent-001, intent-002, intent-003

    def test_dashboard_intent_summaries(self, wallet_with_grants: CapabilityWallet) -> None:
        dashboard = build_authority_dashboard(wallet_with_grants)
        # Find intent-001
        intent_summary = next(
            (i for i in dashboard.intents if i.intent_id == "intent-001"), None
        )
        assert intent_summary is not None
        assert intent_summary.active_grant_count == 2
        assert intent_summary.total_grant_count == 2
        assert len(intent_summary.grants) == 2

        # Find intent-002
        intent_summary2 = next(
            (i for i in dashboard.intents if i.intent_id == "intent-002"), None
        )
        assert intent_summary2 is not None
        assert intent_summary2.active_grant_count == 1
        assert intent_summary2.total_grant_count == 1

        # Find intent-003 (revoked)
        intent_summary3 = next(
            (i for i in dashboard.intents if i.intent_id == "intent-003"), None
        )
        assert intent_summary3 is not None
        assert intent_summary3.active_grant_count == 0
        assert intent_summary3.total_grant_count == 1

    def test_dashboard_with_intent_store(
        self, wallet_with_grants: CapabilityWallet, intent_store: IntentCellStore
    ) -> None:
        # Create an intent in the store
        intent = IntentCell(
            intent_id="intent-001",
            owner="test-owner",
            goal="process data files",
            state="running",
        )
        intent_store.save(intent)

        dashboard = build_authority_dashboard(wallet_with_grants, intent_store=intent_store)
        intent_summary = next(
            (i for i in dashboard.intents if i.intent_id == "intent-001"), None
        )
        assert intent_summary is not None
        assert intent_summary.intent_goal == "process data files"
        assert intent_summary.intent_state == "running"

    def test_dashboard_metadata(self, wallet: CapabilityWallet) -> None:
        dashboard = build_authority_dashboard(
            wallet, metadata={"source": "test", "version": "1.0"}
        )
        assert dashboard.metadata == {"source": "test", "version": "1.0"}

    def test_dashboard_all_grants_includes_all(
        self, wallet_with_grants: CapabilityWallet
    ) -> None:
        dashboard = build_authority_dashboard(wallet_with_grants)
        assert len(dashboard.all_grants) == 4
        statuses = {g.status for g in dashboard.all_grants}
        assert "active" in statuses
        assert "revoked" in statuses


# ---------------------------------------------------------------------------
# Tests: get_intent_authority
# ---------------------------------------------------------------------------


class TestGetIntentAuthority:
    def test_existing_intent(self, wallet_with_grants: CapabilityWallet) -> None:
        summary = get_intent_authority(wallet_with_grants, "intent-001")
        assert summary.intent_id == "intent-001"
        assert summary.active_grant_count == 2
        assert summary.total_grant_count == 2
        assert len(summary.grants) == 2

    def test_nonexistent_intent(self, wallet: CapabilityWallet) -> None:
        with pytest.raises(IntentNotFoundError):
            get_intent_authority(wallet, "nonexistent-intent")

    def test_intent_with_revoked_grants(self, wallet_with_grants: CapabilityWallet) -> None:
        summary = get_intent_authority(wallet_with_grants, "intent-003")
        assert summary.intent_id == "intent-003"
        assert summary.active_grant_count == 0
        assert summary.total_grant_count == 1
        assert summary.grants[0].status == "revoked"


# ---------------------------------------------------------------------------
# Tests: get_revokable_grants
# ---------------------------------------------------------------------------


class TestGetRevokableGrants:
    def test_all_revokable(self, wallet_with_grants: CapabilityWallet) -> None:
        revokable = get_revokable_grants(wallet_with_grants)
        # 3 active grants, none expired
        assert len(revokable) == 3
        for g in revokable:
            assert g.status == "active"
            assert g.is_revokable is True

    def test_revokable_by_intent(self, wallet_with_grants: CapabilityWallet) -> None:
        revokable = get_revokable_grants(wallet_with_grants, intent_id="intent-001")
        assert len(revokable) == 2
        for g in revokable:
            assert g.intent_id == "intent-001"

    def test_revokable_excludes_expired(self, wallet: CapabilityWallet) -> None:
        # Issue a grant that expires immediately
        wallet.issue_for_intent(
            intent_id="intent-exp",
            subject="agent-exp",
            adapter="test",
            allowed_actions=["read"],
            granted_capabilities=["test"],
            ttl_seconds=0,
        )
        time.sleep(0.01)
        revokable = get_revokable_grants(wallet)
        assert len(revokable) == 0

    def test_revokable_excludes_revoked(self, wallet_with_grants: CapabilityWallet) -> None:
        revokable = get_revokable_grants(wallet_with_grants)
        for g in revokable:
            assert g.status != "revoked"


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_dashboard_to_dict(self, wallet_with_grants: CapabilityWallet) -> None:
        dashboard = build_authority_dashboard(wallet_with_grants)
        d = dashboard_to_dict(dashboard)
        assert d["dashboard_id"] == dashboard.dashboard_id
        assert d["total_grants"] == 4
        assert d["active_grants"] == 3
        assert d["revoked_grants"] == 1
        assert d["total_intents"] == 3
        assert len(d["intents"]) == 3
        assert len(d["all_grants"]) == 4

    def test_dashboard_to_json(self, wallet_with_grants: CapabilityWallet) -> None:
        dashboard = build_authority_dashboard(wallet_with_grants)
        json_str = dashboard_to_json(dashboard)
        parsed = json.loads(json_str)
        assert parsed["dashboard_id"] == dashboard.dashboard_id
        assert parsed["total_grants"] == 4

    def test_dashboard_to_markdown(self, wallet_with_grants: CapabilityWallet) -> None:
        dashboard = build_authority_dashboard(wallet_with_grants)
        md = dashboard_to_markdown(dashboard)
        assert "# Authority Dashboard" in md
        assert "## Summary" in md
        assert "intent-001" in md
        assert "intent-002" in md
        assert "intent-003" in md
        assert "ai://capability/" in md

    def test_dashboard_to_markdown_empty(self, wallet: CapabilityWallet) -> None:
        dashboard = build_authority_dashboard(wallet)
        md = dashboard_to_markdown(dashboard)
        assert "## No Intents" in md

    def test_grant_summary_serialization(self, wallet_with_grants: CapabilityWallet) -> None:
        dashboard = build_authority_dashboard(wallet_with_grants)
        d = dashboard_to_dict(dashboard)
        # Check that all_grants entries have the expected fields
        for grant_dict in d["all_grants"]:
            assert "grant_id" in grant_dict
            assert "intent_id" in grant_dict
            assert "subject" in grant_dict
            assert "adapter" in grant_dict
            assert "allowed_actions" in grant_dict
            assert "granted_capabilities" in grant_dict
            assert "expires_at" in grant_dict
            assert "status" in grant_dict
            assert "is_expired" in grant_dict
            assert "is_revokable" in grant_dict
            assert "revoke_ref" in grant_dict


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_wallet_with_only_expired_grants(self, wallet: CapabilityWallet) -> None:
        # Issue a grant that expires immediately
        wallet.issue_for_intent(
            intent_id="intent-exp",
            subject="agent-exp",
            adapter="test",
            allowed_actions=["read"],
            granted_capabilities=["test"],
            ttl_seconds=0,
        )
        time.sleep(0.01)
        dashboard = build_authority_dashboard(wallet)
        assert dashboard.total_grants == 1
        assert dashboard.active_grants == 1  # wallet doesn't auto-expire
        assert dashboard.expired_grants >= 1  # time-expired detected

    def test_wallet_with_only_revoked_grants(self, wallet: CapabilityWallet) -> None:
        grant = wallet.issue_for_intent(
            intent_id="intent-rev",
            subject="agent-rev",
            adapter="test",
            allowed_actions=["delete"],
            granted_capabilities=["admin"],
            ttl_seconds=3600,
        )
        wallet.revoke(grant.grant_id, reason="test")
        dashboard = build_authority_dashboard(wallet)
        assert dashboard.total_grants == 1
        assert dashboard.active_grants == 0
        assert dashboard.revoked_grants == 1

    def test_multiple_grants_same_intent(self, wallet: CapabilityWallet) -> None:
        for i in range(5):
            wallet.issue_for_intent(
                intent_id="intent-multi",
                subject=f"agent-{i}",
                adapter="test",
                allowed_actions=["read"],
                granted_capabilities=["test"],
                ttl_seconds=3600,
            )
        dashboard = build_authority_dashboard(wallet)
        assert dashboard.total_grants == 5
        assert dashboard.total_intents == 1
        intent_summary = dashboard.intents[0]
        assert intent_summary.active_grant_count == 5
        assert intent_summary.total_grant_count == 5

    def test_dashboard_with_missing_intent_store(self, wallet_with_grants: CapabilityWallet) -> None:
        # Should not raise when intent_store is None
        dashboard = build_authority_dashboard(wallet_with_grants, intent_store=None)
        assert dashboard.total_grants == 4

    def test_grant_summary_with_caveats(self, wallet: CapabilityWallet) -> None:
        grant = wallet.issue_for_intent(
            intent_id="intent-caveat",
            subject="agent-caveat",
            adapter="test",
            allowed_actions=["read"],
            granted_capabilities=["test"],
            caveats=["max_size: 1MB", "rate_limit: 10/min"],
            ttl_seconds=3600,
        )
        summary = get_grant_detail(wallet, grant.grant_id)
        assert "max_size: 1MB" in summary.caveats
        assert "rate_limit: 10/min" in summary.caveats

    def test_grant_summary_with_target_ids(self, wallet: CapabilityWallet) -> None:
        grant = wallet.issue_for_intent(
            intent_id="intent-target",
            subject="agent-target",
            adapter="test",
            allowed_actions=["read"],
            granted_capabilities=["test"],
            target_ids=["file:///data/reports", "file:///data/analytics"],
            ttl_seconds=3600,
        )
        summary = get_grant_detail(wallet, grant.grant_id)
        assert summary.target_ids is not None
        assert "file:///data/reports" in summary.target_ids

    def test_revoke_ref_format(self, wallet: CapabilityWallet) -> None:
        grant = wallet.issue_for_intent(
            intent_id="intent-ref",
            subject="agent-ref",
            adapter="test",
            allowed_actions=["read"],
            granted_capabilities=["test"],
            ttl_seconds=3600,
        )
        summary = get_grant_detail(wallet, grant.grant_id)
        assert summary.revoke_ref == f"ai://capability/{grant.grant_id}"
        assert summary.revoke_ref.startswith("ai://capability/")
