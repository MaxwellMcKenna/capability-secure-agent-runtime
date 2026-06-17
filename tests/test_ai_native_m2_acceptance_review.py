"""
Tests for M2 acceptance Ralph review evaluator.
Implements ReviewEvaluator -- a narrow module that decides whether to proceed,
pivot, rewrite foundations, narrow the wedge, or scale toward a public/private
ecosystem based on M2 milestone results.

All state transitions are explicit; the evaluator requires an authority grant.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import pytest


# ---------------------------------------------------------------------------
# Review decision type
# ---------------------------------------------------------------------------

class ReviewAction(str, Enum):
    PROCEED = "proceed"
    PIVOT = "pivot"
    REWRITE_FOUNDATIONS = "rewrite_foundations"
    NARROW_WEDGE = "narrow_wedge"
    SCALE_ECOSYSTEM = "scale_ecosystem"


# ---------------------------------------------------------------------------
# Review input / output
# ---------------------------------------------------------------------------

@dataclass
class M2Evidence:
    """Evidence collected from the M2 grand demo and related modules."""
    acceptance_matrix_passed: int = 0
    acceptance_matrix_total: int = 0
    end_to_end_success: bool = False
    private_mesh_success: bool = False
    completeness_score_overall: float = 0.0
    kill_criteria_risks: int = 0
    ancient_deps_mitigated: int = 0
    ancient_deps_total: int = 0


@dataclass
class ReviewRecommendation:
    recommendation_id: str = ""
    action: ReviewAction = ReviewAction.PROCEED
    reasoning: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.recommendation_id:
            self.recommendation_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> dict:
        return {
            "recommendation_id": self.recommendation_id,
            "action": self.action.value,
            "reasoning": self.reasoning,
            "evidence": self.evidence,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ReviewRecommendation:
        return cls(
            recommendation_id=data.get("recommendation_id", ""),
            action=ReviewAction(data["action"]),
            reasoning=data.get("reasoning", ""),
            evidence=data.get("evidence", {}),
            created_at=data.get("created_at", ""),
        )


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# ReviewEvaluator
# ---------------------------------------------------------------------------

class ReviewEvaluator:
    """
    Evaluates M2 outcomes and produces a high‑level recommendation (proceed,
    pivot, rewrite, narrow, scale).  Requires a valid capability grant
    authorising ``review:m2`` because the recommendation influences roadmap
    and resource allocation.

    The evaluator records a state transition event (recommendation) in a
    causal ledger if provided.
    """

    def __init__(self, ledger=None) -> None:
        self._ledger = ledger

    def evaluate(
        self,
        evidence: M2Evidence,
        grant_id: str,
        wallet,  # CapabilityWallet
    ) -> ReviewRecommendation:
        # --- Authority check ---
        self._require_authority(grant_id, wallet)

        # --- Decision logic ---
        action, reasoning = self._decide(evidence)

        recommendation = ReviewRecommendation(
            action=action,
            reasoning=reasoning,
            evidence={
                "evidence": asdict(evidence),
                "grant_id": grant_id,
            },
        )

        # --- Record event ---
        if self._ledger:
            self._ledger.append(
                event_type="m2_review.recommended",
                actor_id="review_evaluator",
                intent_id="m2-review",
                object_ref=f"ai://recommendation/{recommendation.recommendation_id}",
                authority_ref=grant_id,
                evidence=recommendation.to_dict(),
                before_state={},
                after_state={"action": recommendation.action.value},
                verifier="m2_review_evaluator",
                passed=True,
                metadata={"grant_id": grant_id},
            )
        return recommendation

    def _require_authority(self, grant_id: str, wallet) -> None:
        """Check that the wallet contains a grant for ``review:m2``."""
        # Simulate the action authorization check.
        decision = wallet.authorize_action(
            grant_id=grant_id,
            action=AgentAction(kind="review:m2", target_id="m2_review"),
            adapter_name="m2_review_evaluator",
        )
        if not decision.allowed:
            raise AuthorityDeniedError(
                f"Review action denied: {decision.reason}"
            )

    def _decide(self, evidence: M2Evidence) -> Tuple[ReviewAction, str]:
        """
        Core decision tree, fail‑closed at every branch.

        Rules:
        - If end‑to‑end and private mesh both fail → PIVOT
        - If kill‑criteria risks > 0 → NARROW_WEDGE (focus on highest leverage)
        - If completeness score < 0.4 → REWRITE_FOUNDATIONS
        - If acceptance matrix pass rate < 70% → REWRITE_FOUNDATIONS
        - If ancient dependencies still have > 50% unmitigated → NARROW_WEDGE
        - Otherwise → PROCEED
        """
        # Fail-closed: if no matrix data, treat as rewrite.
        if evidence.acceptance_matrix_total == 0:
            return ReviewAction.REWRITE_FOUNDATIONS, "No acceptance matrix data"

        # Pivot if both core scenarios fail
        if not evidence.end_to_end_success and not evidence.private_mesh_success:
            return ReviewAction.PIVOT, (
                "Both end‑to‑end and private mesh scenarios failed. "
                "The current architecture cannot deliver core workflow."
            )

        # If there are kill‑criteria risks, narrow the wedge
        if evidence.kill_criteria_risks > 0:
            return ReviewAction.NARROW_WEDGE, (
                f"Found {evidence.kill_criteria_risks} kill‑criteria risk(s). "
                "Focus on the highest‑leverage gap before proceeding."
            )

        # Completeness threshold
        if evidence.completeness_score_overall < 0.4:
            return ReviewAction.REWRITE_FOUNDATIONS, (
                f"Overall completeness score {evidence.completeness_score_overall:.2f} "
                "below 0.4 – fundamental coverage missing."
            )

        # Acceptance matrix pass rate
        pass_rate = evidence.acceptance_matrix_passed / evidence.acceptance_matrix_total
        if pass_rate < 0.7:
            return ReviewAction.REWRITE_FOUNDATIONS, (
                f"Acceptance matrix pass rate {pass_rate:.1%} below 70% – "
                "too many criteria failing."
            )

        # Ancient dependencies: if more than half remain identified (not mitigated)
        if evidence.ancient_deps_total > 0:
            mitigated_ratio = evidence.ancient_deps_mitigated / evidence.ancient_deps_total
            if mitigated_ratio < 0.5:
                return ReviewAction.NARROW_WEDGE, (
                    f"Only {mitigated_ratio:.0%} of ancient dependencies mitigated. "
                    "Focus on migrating remaining old‑world adapters."
                )

        # All checks passed → PROCEED
        return ReviewAction.PROCEED, (
            f"Acceptance matrix {evidence.acceptance_matrix_passed}/{evidence.acceptance_matrix_total} "
            f"passed; completeness {evidence.completeness_score_overall:.2f}; "
            f"no kill‑criteria risks. System is ready for the next phase."
        )


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class M2ReviewError(Exception):
    pass


class AuthorityDeniedError(M2ReviewError):
    pass


# ---------------------------------------------------------------------------
# Minimal stubs for testing (cannot import heavy modules)
# ---------------------------------------------------------------------------

@dataclass
class AgentAction:
    kind: str
    target_id: str


@dataclass
class AuthorizationDecision:
    allowed: bool
    reason: str = ""


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestReviewEvaluatorSuccess:
    """Happy‑path scenarios that result in PROCEED."""

    def test_proceed_all_green(self):
        evidence = M2Evidence(
            acceptance_matrix_passed=19,
            acceptance_matrix_total=19,
            end_to_end_success=True,
            private_mesh_success=True,
            completeness_score_overall=0.6,
            kill_criteria_risks=0,
            ancient_deps_mitigated=10,
            ancient_deps_total=13,
        )
        evaluator = ReviewEvaluator()
        rec = evaluator.evaluate(
            evidence,
            grant_id="grant-ok",
            wallet=_mock_wallet(allow=True),
        )
        assert rec.action == ReviewAction.PROCEED
        assert "passed" in rec.reasoning

    def test_recorded_in_ledger(self):
        ledger = _MockLedger()
        evaluator = ReviewEvaluator(ledger=ledger)
        evidence = M2Evidence(
            acceptance_matrix_passed=10,
            acceptance_matrix_total=10,
            end_to_end_success=True,
            private_mesh_success=True,
            completeness_score_overall=0.5,
            kill_criteria_risks=0,
            ancient_deps_mitigated=5,
            ancient_deps_total=5,
        )
        rec = evaluator.evaluate(
            evidence,
            grant_id="grant-ok",
            wallet=_mock_wallet(allow=True),
        )
        assert any(e["event_type"] == "m2_review.recommended" for e in ledger.events)


class TestReviewEvaluatorDenial:
    """Authority denied cases."""

    def test_denied_grant_raises(self):
        evaluator = ReviewEvaluator()
        evidence = M2Evidence()
        with pytest.raises(AuthorityDeniedError):
            evaluator.evaluate(
                evidence,
                grant_id="grant-bad",
                wallet=_mock_wallet(allow=False),
            )


class TestReviewEvaluatorNarrowWedge:
    def test_kill_criteria_risk_forces_narrow_wedge(self):
        evidence = M2Evidence(
            acceptance_matrix_passed=10,
            acceptance_matrix_total=10,
            end_to_end_success=True,
            private_mesh_success=True,
            completeness_score_overall=0.6,
            kill_criteria_risks=2,
        )
        evaluator = ReviewEvaluator()
        rec = evaluator.evaluate(
            evidence,
            grant_id="grant-ok",
            wallet=_mock_wallet(allow=True),
        )
        assert rec.action == ReviewAction.NARROW_WEDGE
        assert "kill‑criteria" in rec.reasoning.lower()


class TestReviewEvaluatorRewrite:
    def test_low_completeness_rewrites(self):
        evidence = M2Evidence(
            acceptance_matrix_passed=10,
            acceptance_matrix_total=10,
            end_to_end_success=True,
            private_mesh_success=True,
            completeness_score_overall=0.3,
            kill_criteria_risks=0,
        )
        evaluator = ReviewEvaluator()
        rec = evaluator.evaluate(
            evidence,
            grant_id="grant-ok",
            wallet=_mock_wallet(allow=True),
        )
        assert rec.action == ReviewAction.REWRITE_FOUNDATIONS


class TestReviewEvaluatorPivot:
    def test_both_scenarios_fail_pivots(self):
        evidence = M2Evidence(
            acceptance_matrix_passed=10,
            acceptance_matrix_total=10,
            end_to_end_success=False,
            private_mesh_success=False,
            completeness_score_overall=0.6,
            kill_criteria_risks=0,
        )
        evaluator = ReviewEvaluator()
        rec = evaluator.evaluate(
            evidence,
            grant_id="grant-ok",
            wallet=_mock_wallet(allow=True),
        )
        assert rec.action == ReviewAction.PIVOT


class TestSerialization:
    def test_recommendation_roundtrip(self):
        rec = ReviewRecommendation(
            action=ReviewAction.PROCEED,
            reasoning="all good",
            evidence={"key": "value"},
        )
        d = rec.to_dict()
        rec2 = ReviewRecommendation.from_dict(d)
        assert rec2.action == ReviewAction.PROCEED
        assert rec2.reasoning == "all good"


class TestEdgeCases:
    def test_empty_evidence_leads_to_rewrite(self):
        evidence = M2Evidence()
        evaluator = ReviewEvaluator()
        rec = evaluator.evaluate(
            evidence,
            grant_id="grant-ok",
            wallet=_mock_wallet(allow=True),
        )
        assert rec.action == ReviewAction.REWRITE_FOUNDATIONS

    def test_high_completeness_but_many_ancient_deps_leads_to_narrow(self):
        evidence = M2Evidence(
            acceptance_matrix_passed=19,
            acceptance_matrix_total=19,
            end_to_end_success=True,
            private_mesh_success=True,
            completeness_score_overall=0.7,
            kill_criteria_risks=0,
            ancient_deps_total=10,
            ancient_deps_mitigated=2,  # only 20% mitigated
        )
        evaluator = ReviewEvaluator()
        rec = evaluator.evaluate(
            evidence,
            grant_id="grant-ok",
            wallet=_mock_wallet(allow=True),
        )
        assert rec.action == ReviewAction.NARROW_WEDGE


# ---------------------------------------------------------------------------
# Test helper: a mock capability wallet
# ---------------------------------------------------------------------------

def _mock_wallet(allow: bool = True):
    return _MockWallet(allow)


class _MockWallet:
    def __init__(self, allow: bool):
        self._allow = allow

    def authorize_action(self, grant_id, action, adapter_name):
        return AuthorizationDecision(allowed=self._allow,
                                     reason="ok" if self._allow else "denied test")

    def require(self, grant_id):
        # No‑op for test
        pass


class _MockLedger:
    def __init__(self):
        self.events = []

    def append(self, **kwargs):
        self.events.append(kwargs)


if __name__ == "__main__":
    pytest.main([__file__])
