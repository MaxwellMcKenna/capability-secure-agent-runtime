"""
Tests for the security conformance suite module.

Verifies that the conformance suite itself is well-structured, that it
runs without errors, and that it produces correct pass/fail results.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.security_conformance import (
    SecurityConformanceSuite,
    SecurityConformanceError,
    ConformanceTestFailure,
    ConformanceTestResult,
    ConformanceSuiteResult,
    run_conformance_suite,
    run_conformance_suite_json,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def suite() -> SecurityConformanceSuite:
    """Create a fresh SecurityConformanceSuite for testing."""
    return SecurityConformanceSuite(suite_name="test_suite")


# ---------------------------------------------------------------------------
# ConformanceSuiteResult tests
# ---------------------------------------------------------------------------


class TestConformanceSuiteResult:
    """Tests for the ConformanceSuiteResult dataclass."""

    def test_all_passed(self) -> None:
        """Result with all passed should have passed=True."""
        result = ConformanceSuiteResult(
            suite_name="test",
            results=[
                ConformanceTestResult(test_name="t1", passed=True),
                ConformanceTestResult(test_name="t2", passed=True),
            ],
        )
        assert result.passed is True
        assert result.total == 2
        assert result.passed_count == 2
        assert result.failed_count == 0

    def test_some_failed(self) -> None:
        """Result with failures should have passed=False."""
        result = ConformanceSuiteResult(
            suite_name="test",
            results=[
                ConformanceTestResult(test_name="t1", passed=True),
                ConformanceTestResult(test_name="t2", passed=False, reason="failed"),
            ],
        )
        assert result.passed is False
        assert result.total == 2
        assert result.passed_count == 1
        assert result.failed_count == 1

    def test_to_dict(self) -> None:
        """to_dict should produce a valid dict."""
        result = ConformanceSuiteResult(
            suite_name="test",
            results=[
                ConformanceTestResult(
                    test_name="t1",
                    passed=True,
                    reason="ok",
                    details={"key": "value"},
                ),
            ],
            metadata={"env": "test"},
        )
        d = result.to_dict()
        assert d["suite_name"] == "test"
        assert d["passed"] is True
        assert d["total"] == 1
        assert d["passed_count"] == 1
        assert d["failed_count"] == 0
        assert len(d["results"]) == 1
        assert d["results"][0]["test_name"] == "t1"
        assert d["results"][0]["details"]["key"] == "value"
        assert d["metadata"]["env"] == "test"

    def test_to_json(self) -> None:
        """to_json should produce valid JSON."""
        result = ConformanceSuiteResult(
            suite_name="test",
            results=[
                ConformanceTestResult(test_name="t1", passed=True),
            ],
        )
        json_str = result.to_json()
        parsed = json.loads(json_str)
        assert parsed["suite_name"] == "test"
        assert parsed["passed"] is True


# ---------------------------------------------------------------------------
# SecurityConformanceSuite tests
# ---------------------------------------------------------------------------


class TestSecurityConformanceSuite:
    """Tests for the SecurityConformanceSuite class."""

    def test_run_all_succeeds(self) -> None:
        """Running the full suite should complete without errors."""
        suite = SecurityConformanceSuite(suite_name="full_test")
        result = suite.run_all()
        assert result.suite_name == "full_test"
        assert result.total > 0, "Suite should contain tests"
        # All tests should pass in a clean environment
        assert result.passed, f"All tests should pass: {result.failed_count} failed"

    def test_run_all_returns_results(self) -> None:
        """Running the suite should return results for all tests."""
        suite = SecurityConformanceSuite()
        result = suite.run_all()
        assert len(result.results) > 0, "Should have at least one result"
        for r in result.results:
            assert r.test_name != "", "Each result should have a test name"
            assert isinstance(r.passed, bool), "Each result should have a passed flag"

    def test_run_all_no_exceptions(self) -> None:
        """Running the suite should not raise exceptions."""
        suite = SecurityConformanceSuite()
        try:
            result = suite.run_all()
            assert result is not None
        except Exception as e:
            pytest.fail(f"run_all raised an exception: {e}")

    def test_convenience_function(self) -> None:
        """run_conformance_suite should work."""
        result = run_conformance_suite()
        assert result.total > 0
        assert result.passed

    def test_convenience_function_json(self) -> None:
        """run_conformance_suite_json should return valid JSON."""
        json_str = run_conformance_suite_json()
        parsed = json.loads(json_str)
        assert "suite_name" in parsed
        assert "results" in parsed
        assert parsed["passed"] is True


# ---------------------------------------------------------------------------
# Individual test category tests
# ---------------------------------------------------------------------------


class TestIndividualCategories:
    """Tests that individual test categories can be run."""

    def test_capability_token_tests(self) -> None:
        """Capability token tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_capability_token_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_capability_wallet_tests(self) -> None:
        """Capability wallet tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_capability_wallet_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_policy_engine_tests(self) -> None:
        """Policy engine tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_policy_engine_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_side_effect_gateway_tests(self) -> None:
        """Side-effect gateway tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_side_effect_gateway_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_delegation_ceremony_tests(self) -> None:
        """Delegation ceremony tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_delegation_ceremony_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_distributed_revocation_tests(self) -> None:
        """Distributed revocation tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_distributed_revocation_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_replay_protection_tests(self) -> None:
        """Replay protection tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_replay_protection_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_data_flow_label_tests(self) -> None:
        """Data-flow label tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_data_flow_label_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_privacy_policy_tests(self) -> None:
        """Privacy policy tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_privacy_policy_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_protocol_envelope_tests(self) -> None:
        """Protocol envelope tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_protocol_envelope_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_object_ref_tests(self) -> None:
        """Object ref tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_object_ref_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_schema_tests(self) -> None:
        """Schema tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_schema_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"

    def test_security_audit_tests(self) -> None:
        """Security audit tests should pass."""
        suite = SecurityConformanceSuite()
        suite._run_security_audit_tests()
        results = suite._results
        assert len(results) > 0
        for r in results:
            assert r.passed, f"Test '{r.test_name}' failed: {r.reason}"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases in the conformance suite."""

    def test_empty_suite(self) -> None:
        """An empty suite should have no results."""
        suite = SecurityConformanceSuite()
        result = ConformanceSuiteResult(
            suite_name="empty",
            results=[],
        )
        assert result.total == 0
        assert result.passed is True  # vacuously true

    def test_suite_with_all_failures(self) -> None:
        """A suite with all failures should have passed=False."""
        result = ConformanceSuiteResult(
            suite_name="all_fail",
            results=[
                ConformanceTestResult(test_name="t1", passed=False, reason="fail"),
                ConformanceTestResult(test_name="t2", passed=False, reason="fail"),
            ],
        )
        assert result.passed is False
        assert result.failed_count == 2

    def test_result_with_details(self) -> None:
        """Test result with details should serialize correctly."""
        result = ConformanceTestResult(
            test_name="detailed_test",
            passed=True,
            reason="All good",
            details={"metric": 42, "tags": ["a", "b"]},
        )
        assert result.test_name == "detailed_test"
        assert result.passed is True
        assert result.details["metric"] == 42

    def test_suite_metadata(self) -> None:
        """Suite metadata should be preserved."""
        suite = SecurityConformanceSuite(suite_name="meta_test")
        suite._metadata = {"version": "1.0", "environment": "ci"}
        result = suite.run_all()
        assert result.metadata["version"] == "1.0"
        assert result.metadata["environment"] == "ci"


# ---------------------------------------------------------------------------
# Integration test
# ---------------------------------------------------------------------------


class TestIntegration:
    """Integration tests for the conformance suite."""

    def test_full_suite_output(self) -> None:
        """The full suite should produce a complete output."""
        result = run_conformance_suite()
        json_str = result.to_json()
        parsed = json.loads(json_str)

        # Check structure
        assert "suite_name" in parsed
        assert "version" in parsed
        assert "passed" in parsed
        assert "total" in parsed
        assert "passed_count" in parsed
        assert "failed_count" in parsed
        assert "results" in parsed
        assert "metadata" in parsed

        # Check values
        assert parsed["version"] == "1.0.0"
        assert parsed["total"] > 0
        assert parsed["passed"] is True
        assert parsed["passed_count"] == parsed["total"]
        assert parsed["failed_count"] == 0

        # Check each result
        for r in parsed["results"]:
            assert "test_name" in r
            assert "passed" in r
            assert r["passed"] is True, f"Test '{r['test_name']}' failed: {r.get('reason', '')}"

    def test_conformance_version(self) -> None:
        """The conformance version should be 1.0.0."""
        from agent_environment_lab.ai_native.security_conformance import CONFORMANCE_VERSION
        assert CONFORMANCE_VERSION == "1.0.0"
