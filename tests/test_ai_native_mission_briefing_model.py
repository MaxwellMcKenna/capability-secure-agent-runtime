"""
Tests for the mission briefing model.
"""

import unittest
from unittest.mock import MagicMock, patch

from agent_environment_lab.ai_native.mission_briefing_model import (
    MissionBriefing,
    MissionBriefingService,
    compile_mission_briefing,
    AuthorityDeniedForBriefingError,
)
from agent_environment_lab.ai_native.mission_command_api import (
    Mission,
    MissionCommand,
    Goal,
    Constraint,
    ResourceNeeds,
    RiskTolerance,
    ApprovalPolicy,
    StopCondition,
    MissionStatus,
    MissionNotFoundError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant


class TestMissionBriefingModel(unittest.TestCase):
    def setUp(self):
        self.mission_cmd = MissionCommand()

    def _create_sample_mission(self) -> Mission:
        mission = self.mission_cmd.define_mission(
            name="Test mission",
            description="A test mission for briefing",
            owner="agent-1",
            goals=[
                Goal(goal_id="", description="goal1", priority="high"),
                Goal(goal_id="", description="goal2", priority="low"),
            ],
            constraints=[
                Constraint(constraint_id="", constraint_type="max_cost", config={"max_cost": 500}, enabled=True),
                Constraint(constraint_id="", constraint_type="require_capability", config={"capabilities": ["can_exec"]}, enabled=False),
            ],
            resources=[
                ResourceNeeds(resource_type="compute", amount=100, unit="cpu_s", is_hard_limit=True),
                ResourceNeeds(resource_type="memory", amount=200, unit="MB", is_hard_limit=False),
            ],
            risk_tolerance=RiskTolerance(max_overall_score=0.3, per_category_max={"fraud": 0.2}),
            approval_policy=ApprovalPolicy(require_approval_for_start=True, require_approval_for_cancel=False),
            stop_conditions=[
                StopCondition(stop_id="", stop_type="time_limit", target="elapsed_seconds", threshold=3600),
                StopCondition(stop_id="", stop_type="cost_limit", target="spent", threshold=1000),
            ],
            metadata={"priority": 1},
        )
        return mission

    # ----------------------------------------------------------------
    # Minimal briefing (no backends)
    # ----------------------------------------------------------------

    def test_brief_minimal(self):
        mission = self._create_sample_mission()
        service = MissionBriefingService(mission_command=self.mission_cmd)
        briefing = service.brief(mission.mission_id)

        self.assertEqual(briefing.mission_id, mission.mission_id)
        self.assertEqual(briefing.name, "Test mission")
        self.assertEqual(briefing.status, MissionStatus.DEFINED.value)
        self.assertEqual(briefing.owner, "agent-1")
        self.assertEqual(len(briefing.goals_summary), 2)
        self.assertIn("[high] goal1", briefing.goals_summary)
        self.assertIn("[low] goal2", briefing.goals_summary)
        self.assertEqual(len(briefing.constraints_summary), 2)
        self.assertEqual(len(briefing.resource_needs), 2)
        self.assertIsNotNone(briefing.risk_tolerance)
        self.assertIsNotNone(briefing.approval_policy)
        self.assertEqual(len(briefing.stop_conditions), 2)
        self.assertEqual(len(briefing.blockers), 0)
        self.assertIn("note", briefing.cost_estimate)
        self.assertIsNone(briefing.risk_assessment)  # no overall_risk passed
        self.assertIsNone(briefing.proofs_summary)
        self.assertEqual(len(briefing.decisions_summary), 0)
        self.assertEqual(len(briefing.suggested_interventions), 1)

    def test_brief_nonexistent_mission(self):
        service = MissionBriefingService(mission_command=self.mission_cmd)
        with self.assertRaises(MissionNotFoundError):
            service.brief("nonexistent")

    # ----------------------------------------------------------------
    # Blockers from runtime checks
    # ----------------------------------------------------------------

    def test_brief_blockers_constraints(self):
        mission = self._create_sample_mission()
        service = MissionBriefingService(mission_command=self.mission_cmd)
        # max_cost constraint: cost must be <=500.
        briefing = service.brief(
            mission.mission_id,
            constraint_context={"cost": 600},  # violates max_cost
        )
        self.assertTrue(any("Constraint violation" in b for b in briefing.blockers))
        self.assertTrue(any("Review" in s for s in briefing.suggested_interventions))

    def test_brief_blockers_resources(self):
        mission = self._create_sample_mission()
        service = MissionBriefingService(mission_command=self.mission_cmd)
        briefing = service.brief(
            mission.mission_id,
            available_resources={"compute": 50},  # needs 100
        )
        self.assertTrue(any("Resource shortfall" in b for b in briefing.blockers))

    def test_brief_blockers_stop_condition(self):
        mission = self._create_sample_mission()
        service = MissionBriefingService(mission_command=self.mission_cmd)
        briefing = service.brief(
            mission.mission_id,
            stop_metrics={"elapsed_seconds": 4000},  # triggers time_limit
        )
        self.assertTrue(any("Stop condition triggered" in b for b in briefing.blockers))

    def test_brief_risk_threshold(self):
        mission = self._create_sample_mission()
        service = MissionBriefingService(mission_command=self.mission_cmd)
        briefing = service.brief(
            mission.mission_id,
            overall_risk=0.5,  # exceeds max_overall_score 0.3
        )
        self.assertTrue(any("Risk threshold exceeded" in b for b in briefing.blockers))
        self.assertIsNotNone(briefing.risk_assessment)
        self.assertEqual(briefing.risk_assessment["overall_score"], 0.5)

    # ----------------------------------------------------------------
    # Serialization round-trip
    # ----------------------------------------------------------------

    def test_briefing_serialization(self):
        mission = self._create_sample_mission()
        service = MissionBriefingService(mission_command=self.mission_cmd)
        briefing = service.brief(mission.mission_id)
        d = briefing.to_dict()
        # Round-trip
        restored = MissionBriefing.from_dict(d)
        self.assertEqual(restored.mission_id, briefing.mission_id)
        self.assertEqual(restored.name, briefing.name)
        self.assertEqual(restored.blockers, briefing.blockers)
        self.assertEqual(restored.suggested_interventions, briefing.suggested_interventions)

    # ----------------------------------------------------------------
    # Authority check
    # ----------------------------------------------------------------

    def test_authority_denied_missing_wallet(self):
        mission = self._create_sample_mission()
        service = MissionBriefingService(mission_command=self.mission_cmd, wallet=None)
        with self.assertRaises(Exception):  # MissingBackendError or similar
            service.brief(mission.mission_id, grant_id="g1")

    def test_authority_denied_grant_not_active(self):
        mission = self._create_sample_mission()
        wallet = CapabilityWallet(db_path=":memory:")
        # No grants. Require will raise KeyError.
        service = MissionBriefingService(mission_command=self.mission_cmd, wallet=wallet)
        with self.assertRaises(AuthorityDeniedForBriefingError):
            service.brief(mission.mission_id, grant_id="nonexistent")

    def test_authority_allowed_valid_grant(self):
        mission = self._create_sample_mission()
        wallet = CapabilityWallet(db_path=":memory:")
        # Issue a grant that allows 'mission:brief'
        grant = wallet.issue_for_intent(
            intent_id=mission.mission_id,
            subject="human-operator",
            allowed_actions=["mission:brief"],
            ttl_seconds=3600,
        )
        submit_mission = self.mission_cmd.submit_for_approval(
            mission.mission_id, grant_id=grant.grant_id
        )
        service = MissionBriefingService(mission_command=self.mission_cmd, wallet=wallet)
        # Should succeed; brief is a read operation, we're just checking authority
        briefing = service.brief(mission.mission_id, grant_id=grant.grant_id)
        self.assertIsNotNone(briefing)

    # ----------------------------------------------------------------
    # Edge case: empty mission
    # ----------------------------------------------------------------

    def test_empty_mission(self):
        mission = self.mission_cmd.define_mission(
            name="Empty", description="", owner="nobody"
        )
        service = MissionBriefingService(mission_command=self.mission_cmd)
        briefing = service.brief(mission.mission_id)
        self.assertEqual(briefing.goals_summary, [])
        self.assertEqual(briefing.blockers, [])
        self.assertGreater(len(briefing.suggested_interventions), 0)

    # ----------------------------------------------------------------
    # Convenience function
    # ----------------------------------------------------------------

    def test_compile_mission_briefing_function(self):
        mission = self._create_sample_mission()
        briefing = compile_mission_briefing(mission)
        self.assertEqual(briefing.mission_id, mission.mission_id)
        self.assertIn("[high] goal1", briefing.goals_summary)


if __name__ == "__main__":
    unittest.main()
