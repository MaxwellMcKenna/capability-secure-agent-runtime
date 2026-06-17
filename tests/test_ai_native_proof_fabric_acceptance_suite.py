"""Tests for the proof_fabric_acceptance_suite module."""

import unittest

from agent_environment_lab.ai_native.proof_fabric_acceptance_suite import (
    ProofFabricAcceptanceSuite,
    ProofFabricAcceptanceResult,
)


class TestProofFabricAcceptanceSuite(unittest.TestCase):
    """Test that the acceptance suite runs all subsystems and can report results."""

    def test_suite_runs_all_tests_and_passes(self):
        suite = ProofFabricAcceptanceSuite()
        result = suite.run()
        self.assertIsInstance(result, ProofFabricAcceptanceResult)
        # The included tests are designed to pass under normal circumstances.
        self.assertTrue(result.passed, f"Suite did not pass: {result.failures}")
        self.assertEqual(result.total_tests, 8)
        self.assertEqual(result.passed_tests, 8)
        expected_report = {
            "proof_dsl": {"passed": True},
            "scheduling": {"passed": True},
            "evidence_graph": {"passed": True},
            "reproducibility": {"passed": True},
            "quorum": {"passed": True},
            "fraud": {"passed": True},
            "challenges": {"passed": True},
            "cache_invalidation": {"passed": True},
        }
        for key, expected in expected_report.items():
            self.assertIn(key, result.report)
            self.assertEqual(
                result.report[key]["passed"],
                expected["passed"],
                f"Subsystem {key} expected passed={expected['passed']}",
            )

    def test_suite_run_idempotent(self):
        """Running twice should produce the same total_tests and still pass."""
        suite = ProofFabricAcceptanceSuite()
        r1 = suite.run()
        r2 = suite.run()
        self.assertEqual(r1.total_tests, r2.total_tests)
        self.assertTrue(r1.passed)
        self.assertTrue(r2.passed)

    def test_suite_result_to_dict_and_back(self):
        """Verify the result dataclass can be serialised and restored."""
        suite = ProofFabricAcceptanceSuite()
        original = suite.run()
        data = {
            "suite_name": original.suite_name,
            "passed": original.passed,
            "total_tests": original.total_tests,
            "passed_tests": original.passed_tests,
            "failures": original.failures,
            "report": original.report,
        }
        restored = ProofFabricAcceptanceResult(**data)
        self.assertEqual(original.suite_name, restored.suite_name)
        self.assertEqual(original.passed, restored.passed)
        self.assertEqual(original.total_tests, restored.total_tests)
        self.assertEqual(original.passed_tests, restored.passed_tests)
        self.assertEqual(original.failures, restored.failures)
        self.assertEqual(original.report, restored.report)

    def test_suite_reports_failure_when_test_fails(self):
        """Override one sub-test to simulate failure and verify exception handling."""
        class FaultySuite(ProofFabricAcceptanceSuite):
            def _test_proof_dsl(self):
                raise RuntimeError("deliberate failure for testing")

        suite = FaultySuite()
        result = suite.run()
        self.assertFalse(result.passed)
        self.assertIn("proof_dsl: deliberate failure for testing", result.failures)
        self.assertFalse(result.report["proof_dsl"]["passed"])
        self.assertTrue(result.report["scheduling"]["passed"])  # others still work

    def test_suite_report_structure(self):
        suite = ProofFabricAcceptanceSuite()
        result = suite.run()
        expected_keys = {
            "proof_dsl", "scheduling", "evidence_graph", "reproducibility",
            "quorum", "fraud", "challenges", "cache_invalidation",
        }
        self.assertEqual(set(result.report.keys()), expected_keys)
        for key in result.report:
            self.assertIn("passed", result.report[key])
            self.assertIn("message", result.report[key])


if __name__ == "__main__":
    unittest.main()
