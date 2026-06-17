"""
Tests for real_work_pack_acceptance_suite module.
"""

import pytest

from agent_environment_lab.ai_native.real_work_pack_acceptance_suite import (
    RealWorkPackAcceptanceSuite,
    register_standard_scenarios,
    AcceptanceResult,
)


def test_all_standard_scenarios_pass():
    """All built-in acceptance scenarios should pass."""
    suite = RealWorkPackAcceptanceSuite()
    register_standard_scenarios(suite)
    results = suite.run_all()
    failed = [r for r in results if not r.passed]
    if failed:
        details = "\n".join(f"  {r.scenario_name}: {r.error}" for r in failed)
        pytest.fail(f"Acceptance scenarios failed:\n{details}")


def test_failure_detection():
    """The suite correctly reports failed scenarios."""
    suite = RealWorkPackAcceptanceSuite()

    def _failing_scenario() -> bool:
        raise RuntimeError("intentional failure")

    suite.add_scenario("fail_test", _failing_scenario)
    results = suite.run_all()
    assert len(results) == 1
    assert not results[0].passed
    assert "intentional failure" in results[0].error


def test_report_string():
    """The report() method produces a readable summary."""
    suite = RealWorkPackAcceptanceSuite()

    def _passing() -> bool:
        return True

    def _failing() -> bool:
        raise RuntimeError("bad")

    suite.add_scenario("pass", _passing)
    suite.add_scenario("fail", _failing)
    report = suite.report()
    assert "PASS: pass" in report
    assert "FAIL: fail" in report
    assert "Reason: bad" in report
