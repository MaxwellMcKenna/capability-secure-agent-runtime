"""Unittest coverage for M2 runtime paths used by verify.sh."""

from __future__ import annotations

import unittest

from agent_environment_lab.ai_native.m2_grand_demo_and_gap_report import (
    DemoStatus,
    run_m2_grand_demo,
)
from agent_environment_lab.ai_native.private_mesh_customer_scenario import (
    MeshNodeState,
    PrivateMeshScenario,
)


class M2RuntimeUnittest(unittest.TestCase):
    def test_private_mesh_scenario_completes(self) -> None:
        result = PrivateMeshScenario().run(requester_id="alice", provider_id="bob")

        self.assertTrue(result.success, result.error)
        self.assertEqual(result.final_states["alice"], MeshNodeState.READY)
        self.assertEqual(result.final_states["bob"], MeshNodeState.READY)
        self.assertGreaterEqual(len(result.ledger_entries), 2)

    def test_m2_grand_demo_reaches_ready(self) -> None:
        result = run_m2_grand_demo()

        self.assertEqual(result.gap_report.overall_status, "ready")
        self.assertEqual(
            [stage.status for stage in result.stage_results],
            [DemoStatus.PASS.value] * len(result.stage_results),
        )


if __name__ == "__main__":
    unittest.main()
