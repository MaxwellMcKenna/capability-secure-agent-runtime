"""
Tests for competitive replication risk model.

Covers:
- Successful risk evaluation (low/high)
- Authority denial when grant missing or insufficient
- Assessment state machine transitions
- Serialization roundtrip
- Edge cases: empty ledger, no peers, missing reputation ledger
"""

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.competitive_replication_risk_model import (
    CompetitiveReplicationRiskModel,
    ReplicationRiskAssessment,
    AssessmentState,
    AuthorityDeniedError,
    InvalidAssessmentTransitionError,
)


@pytest.fixture
def wallet() -> CapabilityWallet:
    return CapabilityWallet(db_path=":memory:")


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def peer_registry() -> PeerRegistry:
    return PeerRegistry(db_path=":memory:")


@pytest.fixture
def reputation_ledger() -> ReputationLedger:
    return ReputationLedger(db_path=":memory:")


@pytest.fixture
def model(wallet, ledger, peer_registry, reputation_ledger) -> CompetitiveReplicationRiskModel:
    return CompetitiveReplicationRiskModel(
        wallet=wallet,
        ledger=ledger,
        peer_registry=peer_registry,
        reputation_ledger=reputation_ledger,
    )


@pytest.fixture
def valid_grant(wallet) -> str:
    g = wallet.issue_for_intent(
        intent_id="test",
        subject="tester",
        allowed_actions=["replication_risk:evaluate"],
        ttl_seconds=3600,
    )
    return g.grant_id


# -------------------------------------------------------------------
# Helper: seed events for capability
# -------------------------------------------------------------------

def _seed_events_for_capability(ledger, capability: str, count: int, with_verifier: bool = True, with_work_pack: bool = False):
    for i in range(count):
        meta = {"capability": capability}
        if with_work_pack:
            meta["work_pack_id"] = f"wp-{i}"
        ledger.append(
            event_type="test.event",
            actor_id="a",
            intent_id="i",
            object_ref=f"ai://intent/{i}",
            authority_ref="ai://cap/c",
            evidence={},
            before_state={},
            after_state={},
            verifier="v1" if with_verifier else "",
            passed=with_verifier,
            metadata=meta,
        )


# -------------------------------------------------------------------
# Tests
# -------------------------------------------------------------------

class TestEvaluationSuccess:
    def test_low_replication_difficulty(self, model, valid_grant):
        """Empty ecosystem -> easy to clone."""
        assessment = model.evaluate_replication_risk("new_cap", valid_grant)
        assert assessment.state == AssessmentState.SUCCEEDED.value
        assert assessment.difficulty_score == 0.0
        assert assessment.difficulty_category == "Easy"

    def test_high_replication_difficulty(self, model, valid_grant, ledger, peer_registry, reputation_ledger):
        """Rich history, adoption, reputation, work packs -> hard."""
        cap = "secret_sauce"
        # History: many verified events
        _seed_events_for_capability(ledger, cap, 10, with_verifier=True)
        # Adoption: several peers
        for i in range(5):
            card = create_card(f"agent{i}", f"Agent {i}", f"http://{i}", [cap])
            peer_registry.register(card)
            reputation_ledger.record(f"agent{i}", "work", score_delta=2.0, evidence="good")
        # Work packs
        _seed_events_for_capability(ledger, cap, 3, with_verifier=True, with_work_pack=True)

        assessment = model.evaluate_replication_risk(cap, valid_grant)
        assert assessment.state == AssessmentState.SUCCEEDED.value
        assert assessment.difficulty_score > 0.5
        assert assessment.difficulty_category in ("Hard", "Very Hard")
        assert assessment.factors_breakdown["history"] > 0.0
        assert assessment.factors_breakdown["adoption"] > 0.0

    def test_only_history_no_adoption(self, model, valid_grant, ledger):
        cap = "hist_only"
        _seed_events_for_capability(ledger, cap, 15, with_verifier=True)
        assessment = model.evaluate_replication_risk(cap, valid_grant)
        # Should be moderate/hard mainly from history
        assert assessment.difficulty_score > 0.3
        assert assessment.factors_breakdown["history"] >= 0.3 * 1.0  # 0.35 weight maxed

    def test_check_state_transitions(self, model, valid_grant):
        """Assessment goes through correct states."""
        a = ReplicationRiskAssessment(capability="test", state=AssessmentState.IDLE.value)
        a.transition_to(AssessmentState.IN_PROGRESS)
        a.transition_to(AssessmentState.SUCCEEDED)
        assert a.state == AssessmentState.SUCCEEDED.value


class TestDenialFailure:
    def test_missing_grant(self, model):
        with pytest.raises(AuthorityDeniedError, match="not found"):
            model.evaluate_replication_risk("cap", "nonexistent")

    def test_insufficient_action_grant(self, wallet, model):
        g = wallet.issue_for_intent(
            intent_id="t", subject="s",
            allowed_actions=["other:action"],
        )
        with pytest.raises(AuthorityDeniedError, match="denied"):
            model.evaluate_replication_risk("cap", g.grant_id)

    def test_assessment_denied_state_on_authority_denial(self, wallet, model):
        """When authority is denied, the returned assessment is in DENIED state."""
        g = wallet.issue_for_intent("t", "s", allowed_actions=["other"])
        assessment = model.evaluate_replication_risk("cap", g.grant_id)
        assert assessment.state == AssessmentState.DENIED.value
        assert "error" in assessment.evidence

    def test_invalid_transition_raises(self):
        a = ReplicationRiskAssessment(capability="c")
        with pytest.raises(InvalidAssessmentTransitionError):
            a.transition_to(AssessmentState.SUCCEEDED)  # skip in_progress

        a.transition_to(AssessmentState.IN_PROGRESS)
        with pytest.raises(InvalidAssessmentTransitionError):
            a.transition_to(AssessmentState.IDLE)


class TestSerialization:
    def test_roundtrip(self):
        assessment = ReplicationRiskAssessment(
            assessment_id="id1",
            capability="cap",
            difficulty_score=0.75,
            difficulty_category="Hard",
            factors_breakdown={"history": 0.3, "adoption": 0.2},
            evidence={"peers": 3},
            state=AssessmentState.SUCCEEDED.value,
        )
        d = assessment.to_dict()
        restored = ReplicationRiskAssessment.from_dict(d)
        assert restored.assessment_id == assessment.assessment_id
        assert restored.capability == assessment.capability
        assert restored.difficulty_score == assessment.difficulty_score
        assert restored.factors_breakdown == assessment.factors_breakdown
        assert restored.state == assessment.state


class TestEdgeCases:
    def test_no_reputation_ledger(self, wallet, ledger, peer_registry):
        """Model works when reputation_ledger is None."""
        model2 = CompetitiveReplicationRiskModel(wallet, ledger, peer_registry, reputation_ledger=None)
        g = wallet.issue_for_intent("t", "s", ["replication_risk:evaluate"])
        assessment = model2.evaluate_replication_risk("cap", g.grant_id)
        assert assessment.factors_breakdown["reputation"] == 0.0

    def test_capability_not_found_in_ledger(self, model, valid_grant):
        """Assessment still succeeds with low score."""
        assessment = model.evaluate_replication_risk("unknown_cap", valid_grant)
        assert assessment.state == AssessmentState.SUCCEEDED.value
        assert assessment.difficulty_score == 0.0

    def test_work_pack_count_capped(self, model, valid_grant, ledger):
        cap = "capped"
        # Add many work-pack events, check score is 1.0
        _seed_events_for_capability(ledger, cap, 10, with_verifier=False, with_work_pack=True)
        assessment = model.evaluate_replication_risk(cap, valid_grant)
        assert assessment.evidence["work_pack_count"] >= 10
        # work_packs sub-score should be 0.2*1.0 = 0.2
        assert assessment.factors_breakdown["work_packs"] == pytest.approx(0.2)

    def test_ledger_event_recorded(self, model, valid_grant, ledger):
        model.evaluate_replication_risk("test_event_cap", valid_grant)
        events = list(ledger.replay())
        risk_events = [e for e in events if e.event_type == "replication_risk.evaluated"]
        assert len(risk_events) == 1
        assert risk_events[0].object_ref.startswith("ai://assessment/")
