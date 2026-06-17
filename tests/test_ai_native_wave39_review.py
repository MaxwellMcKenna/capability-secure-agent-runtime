"""Confirm that the human command plane exhibits substrate commanding."""

import pytest

from agent_environment_lab.ai_native.command_plane_acceptance_suite import (
    CommandPlaneAcceptanceSuite,
    AcceptanceResult,
)
from agent_environment_lab.ai_native.human_trust_calibration_tests import (
    TrustCalibrationEvaluator,
    CommandTrustRequest,
)
from agent_environment_lab.ai_native.mission_command_api import MissionCommand


class TestSubstrateCommanding:
    """Verify that the acceptance suite represents commanding a substrate."""

    def test_acceptance_suite_demonstrates_commanding(self):
        """A full run of the acceptance suite succeeds without human operating app internals."""
        suite = CommandPlaneAcceptanceSuite()
        try:
            result = suite.run_acceptance()
            assert result.success, f"acceptance failed: {result.errors}"
            # mission completed without human operating workflow steps
            assert result.mission_status == "completed"
            # all high‑level artifacts exist
            assert result.goal_compiled
            assert result.approval_authorized
            assert result.briefing_compiled
            assert result.debrief_created
            assert result.policy_edit_applied
            assert result.errors == []
        finally:
            suite.close()

    def test_trust_calibration_never_hides_information(self):
        """CommandTrustResponse is always fully populated – no hidden uncertainty or authority."""
        evaluator = TrustCalibrationEvaluator()
        req = CommandTrustRequest(command="deploy", target="env:prod", actor="alice")
        resp = evaluator.evaluate(req)

        # Every trust dimension is explicit
        assert resp.uncertainty, "uncertainty is empty"
        assert resp.authority, "authority is empty"
        assert isinstance(resp.cost_estimate, dict) and "amount" in resp.cost_estimate
        assert resp.failure_risk, "failure_risk is empty"
        assert isinstance(resp.irreversible, bool)
        assert resp.consequences, "consequences is empty"
        assert isinstance(resp.allowed, bool)

    def test_authority_required_for_mission_transition(self):
        """Without a grant, mission transition is refused – not silently allowed."""
        mc = MissionCommand()
        mission = mc.define_mission("test", "desc", "owner")
        with pytest.raises(Exception) as exc_info:
            mc.start(mission.mission_id, grant_id=None)
        err_msg = str(exc_info.value).lower()
        assert "grant_id is required" in err_msg or "authority" in err_msg
