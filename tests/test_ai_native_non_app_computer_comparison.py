"""Tests for the non-app computer comparison module."""

from __future__ import annotations

import pytest
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.non_app_computer_comparison import (
    NonAppComparisonAnalyzer,
    ComparisonEntry,
    ComparisonState,
    NON_APP_COMPARISONS,
    AuthorityDeniedError,
    InvalidProofError,
    Action,
    Decision,
)


# ---------------------------------------------------------------------------
# Test doubles
# ---------------------------------------------------------------------------


class MockWallet:
    """Mock capability wallet for testing authority checks."""

    def __init__(
        self,
        allow_all: bool = True,
        allowed_actions: Optional[Dict[str, bool]] = None,
    ) -> None:
        self.allow_all = allow_all
        self.allowed_actions = allowed_actions or {}

    def authorize_action(self, grant_id: str, action: Action, adapter_name: str) -> Decision:
        allowed = self.allow_all
        if self.allowed_actions:
            allowed = self.allowed_actions.get(action.kind, True)
        return Decision(allowed=allowed, reason="")


class MockLedger:
    """Mock causal ledger that records events."""

    def __init__(self) -> None:
        self.events: List[Dict[str, Any]] = []

    def append(self, **kwargs: Any) -> None:
        self.events.append(kwargs)


# ---------------------------------------------------------------------------
# Tests: listing comparisons
# ---------------------------------------------------------------------------


def test_list_comparisons_default():
    analyzer = NonAppComparisonAnalyzer()
    comps = analyzer.list_comparisons()
    assert len(comps) == len(NON_APP_COMPARISONS)
    assert comps[0].substrate_primitive == "IntentCell"
    # All should start unverified
    assert all(c.state == ComparisonState.UNVERIFIED.value for c in comps)


# ---------------------------------------------------------------------------
# Tests: assess coverage – authority requirements
# ---------------------------------------------------------------------------


def test_assess_coverage_no_wallet_raises():
    analyzer = NonAppComparisonAnalyzer()
    with pytest.raises(AuthorityDeniedError, match="No capability wallet"):
        analyzer.assess_coverage(grant_id="any")


def test_assess_coverage_wallet_denies():
    wallet = MockWallet(allow_all=False)
    analyzer = NonAppComparisonAnalyzer(wallet=wallet)
    with pytest.raises(AuthorityDeniedError):
        analyzer.assess_coverage(grant_id="grant-1")


def test_assess_coverage_wallet_missing_method():
    class BadWallet:
        pass
    analyzer = NonAppComparisonAnalyzer(wallet=BadWallet())
    with pytest.raises(AuthorityDeniedError, match="authorize_action"):
        analyzer.assess_coverage(grant_id="any")


# ---------------------------------------------------------------------------
# Tests: assess coverage – successful flow
# ---------------------------------------------------------------------------


def test_assess_coverage_without_ledger():
    wallet = MockWallet()
    analyzer = NonAppComparisonAnalyzer(wallet=wallet, ledger=None)
    result = analyzer.assess_coverage(grant_id="grant-coverage")
    assert result["total"] == len(NON_APP_COMPARISONS)
    assert result["verified"] == 0
    assert result["coverage"] == 0.0


def test_assess_coverage_with_ledger_records_event():
    wallet = MockWallet()
    ledger = MockLedger()
    analyzer = NonAppComparisonAnalyzer(wallet=wallet, ledger=ledger)
    result = analyzer.assess_coverage(grant_id="grant-coverage")
    assert result["coverage"] == 0.0
    # One event appended
    assert len(ledger.events) == 1
    ev = ledger.events[0]
    assert ev["event_type"] == "non_app_comparison.coverage_assessed"
    assert ev["authority_ref"] == "grant-coverage"
    assert ev["passed"] is True
    assert ev["after_state"]["total"] == len(NON_APP_COMPARISONS)


def test_assess_coverage_after_verification():
    wallet = MockWallet()
    ledger = MockLedger()
    analyzer = NonAppComparisonAnalyzer(wallet=wallet, ledger=ledger)

    # First verify one entry
    analyzer.verify_comparison("intent_cell_vs_app", "grant-1", "proof-1")
    result = analyzer.assess_coverage("grant-1")
    assert result["verified"] == 1
    assert result["coverage"] == 1.0 / len(NON_APP_COMPARISONS)


# ---------------------------------------------------------------------------
# Tests: verify comparison – success
# ---------------------------------------------------------------------------


def test_verify_comparison_success():
    wallet = MockWallet()
    ledger = MockLedger()
    analyzer = NonAppComparisonAnalyzer(wallet=wallet, ledger=ledger)
    entry = analyzer.verify_comparison("intent_cell_vs_app", "grant-verify", "proof-abc")
    assert entry.state == ComparisonState.VERIFIED.value
    assert entry.proof == "proof-abc"

    # Should be idempotent: re-verifying does not change state or record new event
    entry2 = analyzer.verify_comparison("intent_cell_vs_app", "grant-verify", "proof-diff")
    assert entry2.state == ComparisonState.VERIFIED.value
    assert entry2.proof == "proof-abc"  # unchanged
    assert len(ledger.events) == 1  # only the first transition created an event


def test_verify_comparison_idempotent_no_ledger_duplicate():
    wallet = MockWallet()
    analyzer = NonAppComparisonAnalyzer(wallet=wallet, ledger=None)
    entry = analyzer.verify_comparison("intent_cell_vs_app", "grant-x", "proof-x")
    assert entry.state == ComparisonState.VERIFIED.value
    # duplicate
    entry2 = analyzer.verify_comparison("intent_cell_vs_app", "grant-y", "proof-y")
    assert entry2.state == ComparisonState.VERIFIED.value
    assert entry2.proof == "proof-x"


# ---------------------------------------------------------------------------
# Tests: verify comparison – error cases
# ---------------------------------------------------------------------------


def test_verify_comparison_invalid_entry():
    analyzer = NonAppComparisonAnalyzer(wallet=MockWallet())
    with pytest.raises(ValueError, match="not found"):
        analyzer.verify_comparison("nonexistent", "grant-1", "proof")


def test_verify_comparison_empty_proof():
    analyzer = NonAppComparisonAnalyzer(wallet=MockWallet())
    with pytest.raises(InvalidProofError, match="non-empty"):
        analyzer.verify_comparison("intent_cell_vs_app", "grant-1", "")


def test_verify_comparison_whitespace_proof():
    analyzer = NonAppComparisonAnalyzer(wallet=MockWallet())
    with pytest.raises(InvalidProofError):
        analyzer.verify_comparison("intent_cell_vs_app", "grant-1", "   ")


def test_verify_comparison_authority_denied():
    wallet = MockWallet(allow_all=False)
    analyzer = NonAppComparisonAnalyzer(wallet=wallet)
    with pytest.raises(AuthorityDeniedError):
        analyzer.verify_comparison("intent_cell_vs_app", "grant-1", "proof")


# ---------------------------------------------------------------------------
# Tests: serialization of ComparisonEntry
# ---------------------------------------------------------------------------


def test_comparison_entry_to_from_dict():
    entry = ComparisonEntry(
        entry_id="test-id",
        substrate_primitive="TestPrim",
        traditional_equivalent="OldWorld",
        description="desc",
        state=ComparisonState.VERIFIED.value,
        proof="proof-xyz",
        evidence={"a": 1},
    )
    data = entry.to_dict()
    restored = ComparisonEntry.from_dict(data)
    assert restored.entry_id == "test-id"
    assert restored.state == ComparisonState.VERIFIED.value
    assert restored.proof == "proof-xyz"
    assert restored.evidence == {"a": 1}


def test_default_state_is_unverified():
    entry = ComparisonEntry(
        entry_id="x", substrate_primitive="a", traditional_equivalent="b", description="c"
    )
    assert entry.state == ComparisonState.UNVERIFIED.value
    assert entry.proof is None
