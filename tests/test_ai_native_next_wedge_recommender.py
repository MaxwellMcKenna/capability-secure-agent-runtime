"""
Tests for next_wedge_recommender.

Covers:
- Success: highest leverage wedge selected, authority granted.
- Denial: insufficient grant raises AuthorityDeniedError.
- Serialization: WedgeRecommendation to/from dict.
- Edge case: empty wedge list raises NoWedgesError.
- Scoring: leverage formula is deterministic and correct.
- Gap report conversion produces expected options.
"""

import sqlite3
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.capability_wallet import (
    CapabilityWallet,
    WalletGrant,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.next_wedge_recommender import (
    NextWedgeRecommender,
    WedgeOption,
    WedgeRecommendation,
    NoWedgesError,
    AuthorityDeniedError,
    LEVERAGE_EPSILON,
)


def _create_wallet() -> CapabilityWallet:
    return CapabilityWallet(db_path=":memory:")


def _issue_grant(
    wallet: CapabilityWallet,
    actions: list[str],
    intent_id: str = "test-intent",
) -> WalletGrant:
    return wallet.issue_for_intent(
        intent_id=intent_id,
        subject="test-subject",
        allowed_actions=actions,
        ttl_seconds=3600,
    )


def _sample_wedge_option(
    wedge_id: str = "w1",
    proof: float = 0.5,
    usefulness: float = 0.5,
    moat: float = 0.5,
    difficulty: float = 0.5,
    cost: float = 0.5,
) -> WedgeOption:
    return WedgeOption(
        wedge_id=wedge_id,
        name=wedge_id,
        description="test wedge",
        proof_score=proof,
        usefulness_score=usefulness,
        moat_score=moat,
        difficulty_score=difficulty,
        cost_score=cost,
    )


class TestWedgeOption:
    def test_scores_clamped(self):
        opt = WedgeOption(
            proof_score=1.5,
            usefulness_score=-0.2,
            moat_score=2.0,
            difficulty_score=1.0,
            cost_score=0.0,
        )
        assert 0.0 <= opt.proof_score <= 1.0
        assert 0.0 <= opt.usefulness_score <= 1.0
        assert 0.0 <= opt.moat_score <= 1.0
        assert opt.difficulty_score == 1.0
        assert opt.cost_score == 0.0


class TestLeverageComputation:
    def test_leverage_formula(self):
        opt = WedgeOption(proof_score=1.0, usefulness_score=1.0, moat_score=1.0,
                         difficulty_score=0.0, cost_score=0.0)
        # numerator=3, denominator=0+0+epsilon => 3/LEVERAGE_EPSILON
        assert NextWedgeRecommender._compute_leverage(opt) == 3.0 / LEVERAGE_EPSILON

        opt2 = WedgeOption(proof_score=0.0, usefulness_score=0.0, moat_score=0.0,
                          difficulty_score=1.0, cost_score=1.0)
        assert NextWedgeRecommender._compute_leverage(opt2) == 0.0 / (2.0 + LEVERAGE_EPSILON)

    def test_higher_usefulness_gives_higher_leverage(self):
        low = _sample_wedge_option(usefulness=0.2)
        high = _sample_wedge_option(usefulness=0.8)
        assert NextWedgeRecommender._compute_leverage(high) > NextWedgeRecommender._compute_leverage(low)

    def test_lower_difficulty_gives_higher_leverage(self):
        hard = _sample_wedge_option(difficulty=0.9)
        easy = _sample_wedge_option(difficulty=0.1)
        assert NextWedgeRecommender._compute_leverage(easy) > NextWedgeRecommender._compute_leverage(hard)


class TestNextWedgeRecommenderSuccess:
    def test_highest_leverage_picked(self):
        wallet = _create_wallet()
        grant = _issue_grant(wallet, ["wedge_recommend:compute"])
        recommender = NextWedgeRecommender()

        options = [
            _sample_wedge_option("low", usefulness=0.2, moat=0.2),
            _sample_wedge_option("high", usefulness=0.99, moat=0.99),
            _sample_wedge_option("mid", usefulness=0.5, moat=0.5),
        ]
        result = recommender.evaluate(options, grant.grant_id, wallet)
        assert result.chosen_wedge_id == "high"

    def test_event_recorded_to_ledger(self):
        wallet = _create_wallet()
        grant = _issue_grant(wallet, ["wedge_recommend:compute"])
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        try:
            ledger = CausalLedger(db_path=db_path)
            recommender = NextWedgeRecommender(ledger=ledger)
            options = [_sample_wedge_option("w1")]
            result = recommender.evaluate(options, grant.grant_id, wallet)
            events = ledger.replay()
            recorded = [e for e in events if e.event_type == "next_wedge.recommended"]
            assert len(recorded) == 1
            assert recorded[0].after_state["chosen_wedge_id"] == "w1"
        finally:
            Path(db_path).unlink(missing_ok=True)

    def test_requires_exact_action(self):
        wallet = _create_wallet()
        grant = _issue_grant(wallet, ["some:other_action"])
        recommender = NextWedgeRecommender()
        with pytest.raises(AuthorityDeniedError):
            recommender.evaluate([_sample_wedge_option()], grant.grant_id, wallet)

    def test_grants_not_found_raises(self):
        wallet = _create_wallet()
        recommender = NextWedgeRecommender()
        with pytest.raises(AuthorityDeniedError):
            recommender.evaluate([_sample_wedge_option()], "nonexistent-grant", wallet)


class TestEdgeCases:
    def test_empty_wedges_raises_no_wedges(self):
        wallet = _create_wallet()
        grant = _issue_grant(wallet, ["wedge_recommend:compute"])
        recommender = NextWedgeRecommender()
        with pytest.raises(NoWedgesError):
            recommender.evaluate([], grant.grant_id, wallet)

    def test_wedge_with_zero_difficulty_and_cost(self):
        wallet = _create_wallet()
        grant = _issue_grant(wallet, ["wedge_recommend:compute"])
        recommender = NextWedgeRecommender()
        opt = WedgeOption(proof_score=1.0, usefulness_score=1.0, moat_score=1.0,
                         difficulty_score=0.0, cost_score=0.0)
        result = recommender.evaluate([opt], grant.grant_id, wallet)
        assert result.chosen_wedge_id == opt.wedge_id
        # leverage score won't be infinite because epsilon prevents division by zero


class TestSerialization:
    def test_recommendation_to_from_dict(self):
        rec = WedgeRecommendation(
            chosen_wedge_id="abc",
            reason="test reason",
            leverage_scores={"abc": 10.0},
            metadata={"key": "value"},
        )
        d = rec.to_dict()
        assert d["chosen_wedge_id"] == "abc"
        rec2 = WedgeRecommendation.from_dict(d)
        assert rec2.chosen_wedge_id == "abc"
        assert rec2.leverage_scores == {"abc": 10.0}


class TestGapReportConversion:
    def test_basic_conversion(self):
        # Simulate a minimal gap report with a single gap as a dict
        class FakeGapReport:
            gaps = [{"area": "test_area", "description": "desc", "severity": "high"}]

        options = NextWedgeRecommender.from_gap_report(FakeGapReport())
        assert len(options) == 1
        opt = options[0]
        assert opt.name == "test_area"
        assert opt.usefulness_score > 0.5  # high severity
        assert opt.moat_score > 0.5

    def test_overrides_applied(self):
        class FakeGapReport:
            gaps = [{"area": "area1", "description": "desc", "severity": "low"}]

        overrides = {"area1": {"proof_score": 0.8, "usefulness_score": 0.1}}
        options = NextWedgeRecommender.from_gap_report(FakeGapReport(), overrides)
        opt = options[0]
        assert opt.proof_score == 0.8
        assert opt.usefulness_score == 0.1

    def test_moat_keywords_boost(self):
        class FakeGapReport:
            gaps = [{"area": "real_model_inference", "description": "", "severity": "medium"}]

        options = NextWedgeRecommender.from_gap_report(FakeGapReport())
        opt = options[0]
        assert opt.moat_score >= 0.85

    def test_missing_area_skipped(self):
        class FakeGapReport:
            gaps = [{"description": "no area", "severity": "high"}]

        options = NextWedgeRecommender.from_gap_report(FakeGapReport())
        assert len(options) == 0
