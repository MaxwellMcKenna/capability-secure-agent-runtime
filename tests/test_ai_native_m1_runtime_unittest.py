"""Unittest coverage for the M1 grand-demo entrypoint used by audits."""

from __future__ import annotations

import unittest

from agent_environment_lab.ai_native.m1_grand_demo_and_failure_report import run_grand_demo


class M1RuntimeUnittest(unittest.TestCase):
    def test_m1_grand_demo_returns_gap_report(self) -> None:
        result = run_grand_demo()

        self.assertTrue(result.demo_id)
        self.assertEqual(len(result.stage_results), 9)
        self.assertIsNotNone(result.gap_report)
        self.assertEqual(result.gap_report.total_stages, 9)


if __name__ == "__main__":
    unittest.main()
