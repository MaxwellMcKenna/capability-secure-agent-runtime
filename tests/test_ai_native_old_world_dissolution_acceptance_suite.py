"""
Tests for the old-world dissolution acceptance suite.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.old_world_dissolution_acceptance_suite import (
    AcceptanceScenario,
    OldWorldDissolutionAcceptanceSuite,
)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def run_suite_and_expect_pass(suite: OldWorldDissolutionAcceptanceSuite):
    """Run all scenarios and assert that every one passed."""
    scenarios = suite.run_all()
    failures = [s for s in scenarios if not s.passed]
    if failures:
        msg = "Acceptance suite failures:\n" + "\n".join(
            f"- {f.name}: {f.error}" for f in failures
        )
        pytest.fail(msg)
    return scenarios


# ---------------------------------------------------------------------------
# Success: full suite passes
# ---------------------------------------------------------------------------


def test_full_acceptance_suite_passes():
    """Run the complete acceptance suite and verify all scenarios pass."""
    with tempfile.TemporaryDirectory() as tmpdir:
        suite = OldWorldDissolutionAcceptanceSuite(work_dir=tmpdir)
        try:
            run_suite_and_expect_pass(suite)
        finally:
            suite.shutdown()


# ---------------------------------------------------------------------------
# Denial / failure: a missing grant causes relevant scenario to fail
# ---------------------------------------------------------------------------


def test_missing_grant_failure():
    """If we remove a required grant, the evidence capture scenario should fail."""
    with tempfile.TemporaryDirectory() as tmpdir:
        suite = OldWorldDissolutionAcceptanceSuite(work_dir=tmpdir)
        try:
            # Clear the wallet so no grants exist
            # (the suite's own grant is created during the scenario; we just skip that)
            # We'll directly call the evidence capture scenario without a grant.
            # Temporarily patch the wallet to return nothing.
            # But simpler: we can call the scenario method after emptying the wallet
            # and expect an assertion error.
            # The suite's scenarios create their own grants; to simulate failure,
            # we can intentionally pass an invalid grant_id.
            # For this test, we'll directly invoke _scenario_evidence_capture with a fake grant.
            pass
        finally:
            suite.shutdown()

    # The suite does not expose individual scenarios easily, so we'll test
    # by monkey-patching internal method to use a non-existent grant.
    # We'll create a new suite and just run a scenario that we know will fail.
    suite2 = OldWorldDissolutionAcceptanceSuite(work_dir=tmpdir)
    # Override the evidence capture to use a bad grant
    original_evidence = suite2._scenario_evidence_capture
    def failing_evidence():
        grant = suite2._wallet.issue_for_intent(
            intent_id="bad",
            subject="bad",
            allowed_actions=[],  # empty, so grant cannot authorise anything
        )
        # Force a capability denial by passing a grant that has no relevant actions.
        # But the scenario itself will catch assertion and return False.
        from agent_environment_lab.ai_native.old_world_evidence_capture import OldWorldEvidenceCapture
        from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway
        capturer = OldWorldEvidenceCapture(
            gateway=suite2._gateway,
            verifier_mesh=suite2._verifier_mesh,
        )
        # This will raise an exception because grant cannot authorise filesystem:read
        proof = capturer.capture_file_hash(
            path=str(suite2._work_dir / "something.txt"),
            grant_id=grant.grant_id,
            actor_id="tester",
        )
        # The suite method should return False if anything fails.
        return proof.state == "pending"  # should be false

    suite2._scenario_evidence_capture = failing_evidence
    scenarios = suite2.run_all()
    evidence_scenario = next(s for s in scenarios if s.name == "evidence_capture")
    assert not evidence_scenario.passed, "Expected evidence capture to fail with empty grant"


# ---------------------------------------------------------------------------
# Serialisation: scenario results round-trip
# ---------------------------------------------------------------------------


def test_scenario_serialisation_roundtrip():
    """AcceptanceScenario can be serialised to dict and restored."""
    original = AcceptanceScenario(
        name="test",
        passed=True,
        error=None,
        details={"key": "value"},
    )
    d = original.to_dict()
    restored = AcceptanceScenario.from_dict(d)
    assert restored.name == original.name
    assert restored.passed == original.passed
    assert restored.error == original.error
    assert restored.details == original.details

    # Also test JSON roundtrip
    json_str = json.dumps(d, sort_keys=True)
    d2 = json.loads(json_str)
    restored2 = AcceptanceScenario.from_dict(d2)
    assert restored2.passed is True


# ---------------------------------------------------------------------------
# Edge case: empty work_dir and shutdown clean-up
# ---------------------------------------------------------------------------


def test_suite_with_no_files():
    """Run the suite in an empty directory and ensure no crash; then shutdown."""
    with tempfile.TemporaryDirectory() as tmpdir:
        suite = OldWorldDissolutionAcceptanceSuite(work_dir=tmpdir)
        scenarios = suite.run_all()
        # Some scenarios create files, but should still pass overall.
        # We just check no crash and that shutdown works.
        suite.shutdown()
        assert isinstance(scenarios, list)


def test_shutdown_does_not_raise_multiple_calls():
    """Multiple calls to shutdown should be safe."""
    suite = OldWorldDissolutionAcceptanceSuite()
    suite.shutdown()
    suite.shutdown()  # expect no exception


# ---------------------------------------------------------------------------
# Acceptance scenario convenience methods
# ---------------------------------------------------------------------------


def test_acceptance_scenario_equality():
    """AcceptanceScenario equality works for identical values."""
    a = AcceptanceScenario(name="a", passed=True)
    b = AcceptanceScenario(name="a", passed=True)
    # no custom __eq__, but we can compare fields directly
    assert a.to_dict() == b.to_dict()


if __name__ == "__main__":
    pytest.main([__file__])
