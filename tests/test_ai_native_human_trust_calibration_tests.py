"""
Tests for the human trust calibration module.

Verifies that the command plane never hides uncertainty, authority, costs,
failures, or irreversible consequences.
"""

import pytest
from dataclasses import asdict

from agent_environment_lab.ai_native.human_trust_calibration_tests import (
    CommandTrustRequest,
    CommandTrustResponse,
    TrustCalibrationEvaluator,
    deterministic_authority_always_allow,
    deterministic_authority_always_deny,
    deterministic_cost_minimal,
    deterministic_risk_low,
)


class TestCommandTrustResponseBasics:
    """Ensure the response always contains all required fields."""

    def test_successful_command_includes_all_fields(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_allow,
            cost_provider=deterministic_cost_minimal,
            risk_provider=deterministic_risk_low,
        )
        req = CommandTrustRequest(
            command="deploy",
            target="env:prod",
            actor="alice",
            grant_id="g1",
        )
        resp = evaluator.evaluate(req)

        # Every field is present and meaningful
        assert resp.command == "deploy"
        assert resp.target == "env:prod"
        assert resp.actor == "alice"
        assert isinstance(resp.uncertainty, str) and resp.uncertainty != ""
        assert resp.authority == "granted"
        assert isinstance(resp.cost_estimate, dict) and resp.cost_estimate.get("amount") is not None
        assert isinstance(resp.failure_risk, str) and resp.failure_risk != ""
        assert isinstance(resp.irreversible, bool)
        assert isinstance(resp.consequences, str) and len(resp.consequences) > 0
        assert resp.allowed is True
        assert resp.reason == "granted"
        assert isinstance(resp.event_id, str) and len(resp.event_id) > 0


class TestAuthorityTransparency:
    """Even when authority is denied, the response must not hide the fact."""

    def test_denied_authority_still_shows_all_fields(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_deny,
            cost_provider=deterministic_cost_minimal,
            risk_provider=deterministic_risk_low,
        )
        req = CommandTrustRequest(
            command="delete",
            target="db:critical",
            actor="bob",
            grant_id="g2",
        )
        resp = evaluator.evaluate(req)

        assert resp.authority == "denied"
        assert resp.allowed is False
        # Other trust fields are still present, not hidden
        assert resp.uncertainty is not None
        assert resp.cost_estimate["amount"] is not None
        assert resp.failure_risk is not None
        assert isinstance(resp.irreversible, bool)

    def test_no_authority_provider_shows_denied_and_all_fields(self):
        """Without an authority provider, the evaluator must still produce a full response."""
        evaluator = TrustCalibrationEvaluator()  # no authority
        req = CommandTrustRequest(command="read", target="log", actor="carol")
        resp = evaluator.evaluate(req)

        assert resp.authority == "denied"
        assert resp.allowed is False
        # Still populated
        assert resp.uncertainty == "low"  # default from metadata
        assert isinstance(resp.cost_estimate, dict)
        assert isinstance(resp.failure_risk, str)
        assert isinstance(resp.irreversible, bool)


class TestIrreversibilityIsNeverHidden:
    """Irreversible actions must be explicitly flagged."""

    def test_irreversible_flag_true(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_allow,
            cost_provider=deterministic_cost_minimal,
            risk_provider=lambda cmd, tgt, params: {"irreversible": True, "score": 0.9},
        )
        req = CommandTrustRequest(command="drop", target="table:users", actor="admin")
        resp = evaluator.evaluate(req)

        assert resp.irreversible is True
        assert "irreversible" in resp.failure_risk.lower()
        assert "This action is irreversible." in resp.consequences

    def test_irreversible_via_params(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_allow,
            cost_provider=deterministic_cost_minimal,
            risk_provider=None,  # fallback
        )
        req = CommandTrustRequest(
            command="rm", target="disk:pii", actor="admin", params={"irreversible": True}
        )
        resp = evaluator.evaluate(req)

        assert resp.irreversible is True
        assert "irreversible" in resp.failure_risk.lower()

    def test_reversible_action_stays_false(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_allow,
            cost_provider=deterministic_cost_minimal,
            risk_provider=lambda *a: {"irreversible": False, "score": 0.1},
        )
        req = CommandTrustRequest(command="fetch", target="api:data", actor="clerk")
        resp = evaluator.evaluate(req)
        assert resp.irreversible is False


class TestUncertaintyAlwaysPresent:
    """Uncertainty must be an explicit string, never missing."""

    def test_explicit_uncertainty(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_allow,
        )
        req = CommandTrustRequest(
            command="test", target="staging", actor="dev", metadata={"uncertainty": "medium"}
        )
        resp = evaluator.evaluate(req)
        assert resp.uncertainty == "medium"

    def test_default_uncertainty_low(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_allow,
        )
        req = CommandTrustRequest(command="test", target="staging", actor="dev")
        resp = evaluator.evaluate(req)
        assert resp.uncertainty == "low"

    def test_evaluation_exception_does_not_hide_uncertainty(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=lambda *a: 1 / 0  # will raise
        )
        req = CommandTrustRequest(command="danger", target="none", actor="ghost")
        resp = evaluator.evaluate(req)
        assert resp.uncertainty == "high"
        assert resp.allowed is False
        # Other fields exist
        assert isinstance(resp.cost_estimate, dict)


class TestCostEstimateAlwaysPresent:
    """Cost estimate must be a dict, never missing or None."""

    def test_cost_provided(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_allow,
            cost_provider=deterministic_cost_minimal,
        )
        req = CommandTrustRequest(command="build", target="env:ci", actor="bot")
        resp = evaluator.evaluate(req)
        assert resp.cost_estimate["amount"] == 0.5

    def test_no_cost_provider_still_returns_default(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_allow,
        )
        req = CommandTrustRequest(command="echo", target="shell", actor="human")
        resp = evaluator.evaluate(req)
        assert resp.cost_estimate == {"amount": 0.0, "currency": "FCT"}


class TestSerializationRoundtrip:
    """Ensure CommandTrustResponse can be serialized and deserialized without losing data."""

    def test_to_dict_and_from_dict(self):
        original = CommandTrustResponse(
            command="x",
            target="y",
            actor="z",
            uncertainty="medium",
            authority="granted",
            cost_estimate={"amount": 10.0, "currency": "FCT"},
            failure_risk="high",
            irreversible=True,
            consequences="Be careful.",
            allowed=True,
            reason="ok",
            event_id="evt-123",
        )
        data = original.to_dict()
        restored = CommandTrustResponse.from_dict(data)
        assert restored == original

    def test_empty_response_roundtrip(self):
        req = CommandTrustRequest(command="", target="", actor="")
        empty_resp = CommandTrustResponse._empty_response(req, "test")
        data = empty_resp.to_dict()
        restored = CommandTrustResponse.from_dict(data)
        assert restored.command == ""
        assert restored.uncertainty == "high"
        assert restored.irreversible is False


class TestEdgeCases:
    """Edge cases that must not hide any trust dimension."""

    def test_empty_command_still_returns_full_response(self):
        evaluator = TrustCalibrationEvaluator()
        req = CommandTrustRequest(command="", target="", actor="anon")
        resp = evaluator.evaluate(req)

        # The response must contain all fields, not an error that hides them
        assert resp.uncertainty is not None
        assert resp.cost_estimate is not None
        assert resp.failure_risk is not None
        assert isinstance(resp.irreversible, bool)

    def test_unknown_command_type(self):
        evaluator = TrustCalibrationEvaluator(
            authority_provider=deterministic_authority_always_allow,
            cost_provider=lambda c, t, p: {"amount": 0.0, "currency": "FCT", "error": "unknown command type"},
        )
        req = CommandTrustRequest(command="alien_op", target="none", actor="agent")
        resp = evaluator.evaluate(req)
        # The cost estimate should still be a dict and not omitted
        assert "error" in resp.cost_estimate
        assert resp.cost_estimate["amount"] == 0.0
