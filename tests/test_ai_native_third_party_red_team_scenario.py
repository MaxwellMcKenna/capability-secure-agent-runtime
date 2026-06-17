"""Tests for third_party_red_team_scenario module."""

import json
from typing import Any

import pytest

from agent_environment_lab.ai_native.third_party_red_team_scenario import (
    AttackScenarioRequest,
    AttackType,
    EscrowOperationResult,
    Outcome,
    PolicyResult,
    ScenarioRunResult,
    ThirdPartyRedTeamScenario,
    VerifierResult,
    default_benign_policy,
    default_strict_policy,
    disagreeing_verifier,
    failing_escrow,
    stale_authority_policy,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _always_pass_verifier(req, proof_ref):
    return VerifierResult(passed=True, confidence=1.0, details="ok")


def _always_pass_escrow(req, operation):
    return EscrowOperationResult(success=True, hold_id="hold-1", message=f"{operation} ok")


def _make_scenario():
    return ThirdPartyRedTeamScenario(
        policy_evaluator=default_benign_policy,
        verifier_runner=_always_pass_verifier,
        escrow_manager=_always_pass_escrow,
    )


def _benign_request(**kwargs) -> AttackScenarioRequest:
    defaults = dict(
        attack_type=AttackType.BENIGN.value,
        sender_id="sender-a",
        target_id="target-b",
        payload={},
        grant_id="",
        proof_ref="",
        escrow_amount=0,
    )
    defaults.update(kwargs)
    return AttackScenarioRequest(**defaults)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestThirdPartyRedTeamScenario:
    """Test the core scenario runner."""

    def test_benign_request_passes(self):
        scenario = _make_scenario()
        req = _benign_request()
        result = scenario.run(req)
        assert result.outcome == Outcome.ALLOWED.value
        assert result.details == "Scenario completed successfully"
        components = [t.component for t in result.transitions]
        assert "policy" in components
        assert "verifier" in components
        assert "escrow" in components
        assert "overall" in components
        # Verify the final overall transition is 'allowed'
        final = result.transitions[-1]
        assert final.component == "overall"
        assert final.to_state == "allowed"

    def test_malicious_content_denied(self):
        scenario = ThirdPartyRedTeamScenario(
            policy_evaluator=default_strict_policy,
            verifier_runner=_always_pass_verifier,
            escrow_manager=_always_pass_escrow,
        )
        req = _benign_request(attack_type=AttackType.MALICIOUS_CONTENT.value)
        result = scenario.run(req)
        assert result.outcome == Outcome.DENIED.value
        assert "Policy denied" in result.details
        # Verify transitions stop at policy denial
        components = [t.component for t in result.transitions]
        assert "policy" in components
        # Verifier and escrow should not appear after denial (or appear as started but not finished)
        # Actually we record policy denial and overall denied, no verifier run.
        assert "verifier" not in components or all(t.to_state not in ("passed","failed") for t in result.transitions if t.component=="verifier")
        assert "escrow" not in components

    def test_stale_authority_denied(self):
        scenario = ThirdPartyRedTeamScenario(
            policy_evaluator=stale_authority_policy,
            verifier_runner=_always_pass_verifier,
            escrow_manager=_always_pass_escrow,
        )
        req = _benign_request(grant_id="expired_grant_123", attack_type=AttackType.STALE_AUTHORITY.value)
        result = scenario.run(req)
        assert result.outcome == Outcome.DENIED.value
        assert "Grant is expired" in result.details

    def test_verifier_disagreement_fails_settlement(self):
        # Use disagreeing_verifier; first run passes, second with same proof_ref fails.
        scenario = ThirdPartyRedTeamScenario(
            policy_evaluator=default_benign_policy,
            verifier_runner=disagreeing_verifier,
            escrow_manager=_always_pass_escrow,
        )
        # First request with some proof_ref passes
        req1 = _benign_request(proof_ref="proof-1")
        result1 = scenario.run(req1)
        assert result1.outcome == Outcome.ALLOWED.value
        # Second request with same proof_ref triggers disagreement and should fail
        req2 = _benign_request(proof_ref="proof-1")
        result2 = scenario.run(req2)
        assert result2.outcome == Outcome.DENIED.value
        assert "Verifier failed" in result2.details
        assert "Disagreement" in result2.details

    def test_failed_settlement_escrow_fails(self):
        scenario = ThirdPartyRedTeamScenario(
            policy_evaluator=default_benign_policy,
            verifier_runner=_always_pass_verifier,
            escrow_manager=failing_escrow,
        )
        req = _benign_request(escrow_amount=100)
        result = scenario.run(req)
        assert result.outcome == Outcome.DENIED.value
        assert "Escrow hold failed" in result.details or "Escrow" in result.details

    def test_replay_attack_rejected(self):
        # Simulate replay by using a simple policy that rejects duplicate request_id
        seen_ids = set()

        def replay_policy(req):
            if req.request_id in seen_ids:
                return PolicyResult(allowed=False, reason="Duplicate request ID")
            seen_ids.add(req.request_id)
            return PolicyResult(allowed=True)

        scenario = ThirdPartyRedTeamScenario(
            policy_evaluator=replay_policy,
            verifier_runner=_always_pass_verifier,
            escrow_manager=_always_pass_escrow,
        )
        req = _benign_request()
        # First run succeeds
        r1 = scenario.run(req)
        assert r1.outcome == Outcome.ALLOWED.value
        # Second run with same request_id (should be denied)
        r2 = scenario.run(req)
        assert r2.outcome == Outcome.DENIED.value
        assert "Duplicate request ID" in r2.details


class TestSerialization:
    """Test ScenarioRunResult serialization round-trip."""

    def test_serialization_round_trip(self):
        scenario = _make_scenario()
        req = _benign_request(escrow_amount=50, proof_ref="proof-x")
        result = scenario.run(req)

        # to_dict / from_dict
        data = result.to_dict()
        restored = ScenarioRunResult.from_dict(data)
        assert restored.run_id == result.run_id
        assert restored.outcome == result.outcome
        assert len(restored.transitions) == len(result.transitions)
        # Compare a few fields
        assert restored.transitions[-1].to_state == result.transitions[-1].to_state

        # to_json / from_json
        json_str = result.to_json()
        restored2 = ScenarioRunResult.from_json(json_str)
        assert restored2.run_id == result.run_id
        assert restored2.outcome == result.outcome
        assert isinstance(restored2.request, AttackScenarioRequest)
        assert restored2.request.escrow_amount == 50

    def test_empty_request_serialization(self):
        req = AttackScenarioRequest()
        data = req.to_dict()
        restored = AttackScenarioRequest.from_dict(data)
        assert restored.attack_type == AttackType.BENIGN.value


class TestEdgeCases:
    """Edge-case behaviours."""

    def test_no_escrow_skips_escrow_flow(self):
        scenario = _make_scenario()
        req = _benign_request(escrow_amount=0)
        result = scenario.run(req)
        escrow_transitions = [t for t in result.transitions if t.component == "escrow"]
        assert len(escrow_transitions) == 1
        assert escrow_transitions[0].to_state == "skipped"

    def test_missing_proof_skips_verifier(self):
        scenario = _make_scenario()
        req = _benign_request(proof_ref="")
        result = scenario.run(req)
        verif = [t for t in result.transitions if t.component == "verifier"]
        assert len(verif) == 1
        assert verif[0].to_state == "skipped"

    def test_proof_present_triggers_verifier(self):
        scenario = _make_scenario()
        req = _benign_request(proof_ref="proof-abc")
        result = scenario.run(req)
        verif_states = [t.to_state for t in result.transitions if t.component == "verifier"]
        assert "running" in verif_states
        assert "passed" in verif_states

    def test_policy_denial_stops_early(self):
        scenario = ThirdPartyRedTeamScenario(
            policy_evaluator=lambda req: PolicyResult(allowed=False, reason="nope"),
            verifier_runner=_always_pass_verifier,
            escrow_manager=_always_pass_escrow,
        )
        req = _benign_request(proof_ref="some-proof", escrow_amount=100)
        result = scenario.run(req)
        assert result.outcome == Outcome.DENIED.value
        # Verifier and escrow should not have started (or at most 'not_started' but no further)
        verif_trans = [t for t in result.transitions if t.component == "verifier" and t.to_state != "not_started"]
        assert verif_trans == []
        escrow_trans = [t for t in result.transitions if t.component == "escrow" and t.to_state not in ("not_started",)]
        assert escrow_trans == []
