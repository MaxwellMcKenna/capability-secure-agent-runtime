"""
Tests for the protocol ecosystem acceptance suite.
"""
import pytest

from agent_environment_lab.ai_native.protocol_ecosystem_acceptance_suite import (
    ProtocolEcosystemAcceptanceSuite,
    CheckResult,
)


class TestProtocolEcosystemAcceptanceSuite:
    """Test the acceptance suite itself."""

    def test_run_all_checks_pass(self):
        """The full suite must pass without errors."""
        suite = ProtocolEcosystemAcceptanceSuite()
        summary = suite.run()
        # Expect all checks passed
        assert summary["all_passed"], f"Some checks failed: {summary['results']}"
        assert summary["total"] == 8
        assert summary["passed"] == 8
        assert summary["failed"] == 0

    def test_individual_check_has_correct_name(self):
        """Each check result has a unique name."""
        suite = ProtocolEcosystemAcceptanceSuite()
        suite.run()
        names = {r.check_name for r in suite.results}
        expected_names = {
            "spec_generation",
            "schema_registry",
            "badges",
            "manifests",
            "bridges",
            "vectors",
            "verifier_adapters",
            "onboarding",
        }
        assert names == expected_names

    def test_failed_check_reported_correctly(self):
        """Inject a failure and verify the suite reports it."""
        suite = ProtocolEcosystemAcceptanceSuite()

        # Replace one check method with a failing version
        def failing_check() -> CheckResult:
            return CheckResult(
                check_name="spec_generation",
                passed=False,
                error="Forced failure",
            )
        suite.check_spec_generation = failing_check
        summary = suite.run()
        assert not summary["all_passed"]
        # The forced failure should appear
        failed = [r for r in summary["results"] if not r["passed"]]
        assert len(failed) >= 1
        assert any("Forced failure" in r["error"] for r in failed)

    def test_check_result_serialization(self):
        """CheckResult to_dict roundtrip works."""
        result = CheckResult(
            check_name="test",
            passed=True,
            details={"key": "value"},
            error="",
        )
        data = result.to_dict()
        assert data == {
            "check_name": "test",
            "passed": True,
            "details": {"key": "value"},
            "error": "",
        }

    def test_summary_contains_required_keys(self):
        """Run summary dict has expected keys."""
        suite = ProtocolEcosystemAcceptanceSuite()
        summary = suite.run()
        for key in ("total", "passed", "failed", "results", "all_passed"):
            assert key in summary

    def test_edge_case_empty_suite(self):
        """Suite with no checks returns empty summary (not used in normal flow)."""
        suite = ProtocolEcosystemAcceptanceSuite()
        # Bypass the checks list
        suite.results = []
        summary = suite.run()
        assert summary["total"] == 0
        assert summary["all_passed"] is False  # len(results) == 0 => False

    def test_conformance_onboarding_success(self):
        """Verify onboarding passes with valid policy."""
        suite = ProtocolEcosystemAcceptanceSuite()
        result = suite.check_onboarding()
        assert result.passed, f"Onboarding check failed: {result.error}"
        assert result.details["state"] == "reputation_earned"
