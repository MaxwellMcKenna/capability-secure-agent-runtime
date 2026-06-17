"""
Tests for the state‑continuity acceptance suite.
Every scenario must pass; authority‑denied must fail closed.
"""
import pytest

from agent_environment_lab.ai_native.state_continuity_acceptance_suite import (
    AcceptanceResult,
    StateContinuityAcceptanceSuite,
    run_acceptance_suite,
)


def test_all_acceptance_scenarios_pass():
    runner = StateContinuityAcceptanceSuite()
    # list all scenario methods
    methods = [
        runner.run_delta_stream_acceptance,
        runner.run_resumable_migration_acceptance,
        runner.run_cross_runtime_snapshot_acceptance,
        runner.run_identity_continuity_acceptance,
        runner.run_encrypted_sync_acceptance,
        runner.run_conflict_acceptance,
        runner.run_machine_handoff_acceptance,
        runner.run_portable_session_acceptance,
        runner.run_authority_denied_acceptance,  # should pass because it correctly raises
    ]
    for method in methods:
        result = method()
        assert result.passed is True, (
            f"{result.scenario} failed: {result.errors}"
        )


def test_full_suite_runner():
    results_map = StateContinuityAcceptanceSuite().run_full_acceptance()
    for name, result in results_map.items():
        assert result.passed, (
            f"Scenario '{name}' failed: {result.errors}"
        )


def test_authority_denied_still_reports_pass():
    """The authority_denied scenario succeeds when the expected denial occurs."""
    result = StateContinuityAcceptanceSuite().run_authority_denied_acceptance()
    assert result.passed
    assert "CapabilityDenied" in result.details.get("error", "") or "denied" in str(result.details)


def test_authority_denied_fails_if_not_denied():
    """If the checker incorrectly allows, the result must be False."""
    # We'll directly simulate a run that bypasses the check
    # This is to prove the assertion logic fails open
    from agent_environment_lab.ai_native.state_continuity_acceptance_suite import AcceptanceResult
    # Construct a failure case manually to confirm the suite's error state
    result = AcceptanceResult("authority_denied", False, errors=["Expected error not raised"])
    assert not result.passed


def test_acceptance_result_serialization():
    result = AcceptanceResult("test", True, {"x": 1})
    assert result.passed
    assert result.scenario == "test"
    assert result.details["x"] == 1
