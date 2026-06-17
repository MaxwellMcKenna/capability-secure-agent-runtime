"""Tests for PlatformNeutralityScorecard."""

import pytest

from agent_environment_lab.ai_native.platform_neutrality_scorecard import (
    PlatformNeutralityScorecard,
    PlatformNeutralityScore,
    CATEGORIES,
    AuthorityDeniedError,
    InvalidDependenciesError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


def _issue_grant(wallet: CapabilityWallet, actions: list) -> str:
    """Helper: issue a grant and return its id."""
    wallet.issue_for_intent(
        intent_id="test_intent",
        subject="test_subject",
        allowed_actions=actions,
        ttl_seconds=3600,
    )
    grants = wallet.list()
    assert grants, "Expected at least one grant"
    return grants[0].grant_id


# ----------------------------------------------------------------------
# Success / normal operation
# ----------------------------------------------------------------------

def test_compute_success():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    grant_id = _issue_grant(wallet, ["platform_neutrality:compute"])
    sc = PlatformNeutralityScorecard(wallet, ledger)

    deps = {
        "llm": ["openai", "anthropic"],
        "cloud": ["aws", "gcp", "azure"],
        "app_store": [],
        "os": ["linux"],
        "browser": ["chromium"],
        "api_provider": ["stripe"],
        "payment_rail": [],
    }
    score = sc.compute(grant_id, deps)

    # Per-category scoring: (n-1)/n for n>1, else 1 if empty, 0 if n=1
    assert score.category_scores["llm"] == (2 - 1) / 2  # 0.5
    assert score.category_scores["cloud"] == (3 - 1) / 3  # approx 0.666...
    assert score.category_scores["app_store"] == 1.0
    assert score.category_scores["os"] == 0.0
    assert score.category_scores["browser"] == 0.0
    assert score.category_scores["api_provider"] == 0.0
    assert score.category_scores["payment_rail"] == 1.0

    expected_overall = sum(score.category_scores.values()) / len(CATEGORIES)
    assert score.overall_score == pytest.approx(expected_overall)

    # Confirm ledger event
    events = ledger.replay()
    matching = [e for e in events if e.event_type == "platform_neutrality.score_computed"]
    assert len(matching) == 1
    assert matching[0].authority_ref == grant_id


# ----------------------------------------------------------------------
# Denial / failure
# ----------------------------------------------------------------------

def test_authority_denied_missing_grant():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    sc = PlatformNeutralityScorecard(wallet, ledger)
    with pytest.raises(AuthorityDeniedError):
        sc.compute("nonexistent_grant", {"llm": ["openai"]})


def test_authority_denied_wrong_actions():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    grant_id = _issue_grant(wallet, ["some_other_action"])
    sc = PlatformNeutralityScorecard(wallet, ledger)
    with pytest.raises(AuthorityDeniedError):
        sc.compute(grant_id, {"llm": ["openai"]})


# ----------------------------------------------------------------------
# Invalid dependencies
# ----------------------------------------------------------------------

def test_invalid_dependencies_bad_category():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    grant_id = _issue_grant(wallet, ["platform_neutrality:compute"])
    sc = PlatformNeutralityScorecard(wallet, ledger)
    with pytest.raises(InvalidDependenciesError, match="Unknown category"):
        sc.compute(grant_id, {"not_a_real_category": ["a"]})


def test_invalid_dependencies_providers_not_list():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    grant_id = _issue_grant(wallet, ["platform_neutrality:compute"])
    sc = PlatformNeutralityScorecard(wallet, ledger)
    with pytest.raises(InvalidDependenciesError, match="must be a list"):
        sc.compute(grant_id, {"llm": "just a string"})


def test_invalid_dependencies_non_string_providers():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    grant_id = _issue_grant(wallet, ["platform_neutrality:compute"])
    sc = PlatformNeutralityScorecard(wallet, ledger)
    with pytest.raises(InvalidDependenciesError, match="must be strings"):
        sc.compute(grant_id, {"llm": [1, 2, 3]})


# ----------------------------------------------------------------------
# Edge case: empty dependencies
# ----------------------------------------------------------------------

def test_edge_empty_dependencies():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    grant_id = _issue_grant(wallet, ["platform_neutrality:compute"])
    sc = PlatformNeutralityScorecard(wallet, ledger)

    score = sc.compute(grant_id, {})
    for cat in CATEGORIES:
        assert score.category_scores[cat] == 1.0, f"{cat} should be 1.0 (no providers)"
    assert score.overall_score == 1.0


# ----------------------------------------------------------------------
# Serialization
# ----------------------------------------------------------------------

def test_score_to_dict_and_back():
    original = PlatformNeutralityScore(
        score_id="test-id",
        category_scores={"llm": 0.5, "cloud": 0.8},
        overall_score=0.65,
        computed_at="2025-01-01T00:00:00Z",
        metadata={"env": "test"},
    )
    data = original.to_dict()
    restored = PlatformNeutralityScore.from_dict(data)
    assert restored.score_id == original.score_id
    assert restored.category_scores == original.category_scores
    assert restored.overall_score == original.overall_score
    assert restored.computed_at == original.computed_at
    assert restored.metadata == original.metadata


# ----------------------------------------------------------------------
# Ledger replay
# ----------------------------------------------------------------------

def test_replay_from_ledger():
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    grant_id = _issue_grant(wallet, ["platform_neutrality:compute"])
    sc = PlatformNeutralityScorecard(wallet, ledger)

    deps = {"llm": ["openai"], "cloud": []}
    score = sc.compute(grant_id, deps)

    # Clear in-memory scores to force ledger replay
    sc._scores = []
    replayed = sc.replay_from_ledger()

    assert len(replayed) == 1
    replayed_score = replayed[0]
    assert replayed_score.score_id == score.score_id
    assert replayed_score.category_scores == score.category_scores
    assert replayed_score.overall_score == score.overall_score
    assert replayed_score.computed_at == score.computed_at
