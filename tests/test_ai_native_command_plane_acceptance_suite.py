"""
Tests for the command plane acceptance suite.

Verifies that the full acceptance flow succeeds, that authority
failures are surfaced explicitly, that serialization roundtrips,
and that edge cases are handled.
"""

import pytest
from dataclasses import asdict

from agent_environment_lab.ai_native.command_plane_acceptance_suite import (
    CommandPlaneAcceptanceSuite,
    AcceptanceResult,
    AcceptanceSuiteError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.mission_command_api import (
    MissionCommand,
    MissionNotFoundError,
)


@pytest.fixture
def suite():
    """Create a fresh acceptance suite for each test."""
    s = CommandPlaneAcceptanceSuite()
    yield s
    s.close()


class TestAcceptanceSuccess:
    """The full acceptance flow must complete without errors."""

    def test_run_acceptance_success(self, suite):
        result = suite.run_acceptance()
        assert result.success is True
        assert result.goal_compiled is True
        assert result.approval_authorized is True
        assert result.briefing_compiled is True
        assert result.debrief_created is True
        assert result.policy_edit_applied is True
        assert result.mission_status == "completed"
        assert result.errors == []


class TestAcceptanceFailureClosed:
    """Any missing authority must result in a failure, not a hidden default."""

    def test_missing_authority_prevents_simulation(self, suite):
        # If the wallet grant is never issued, simulation would normally
        # fail because the simulator requires an active grant. However,
        # in our suite we issue a grant for simulation. To test denial
        # we need a scenario where the grant is invalid. We'll create
        # a suite with a separate wallet and manipulate it.
        # Simpler: test that if we pass an invalid grant_id the flow
        # would fail – but the suite's internal logic always issues a
        # grant. Instead, we can test that the suite's result captures
        # denial when the grant is revoked after issue but before use.
        # For brevity, we rely on the acceptance suite's own error
        # handling. We can test that if the compiler is missing a wallet
        # (authority_check=True) it fails.
        # We'll test sub-components separately, but we also want to
        # exercise the suite's error propagation.
        # Let's construct a suite without a wallet and call the internal
        # methods to see error handling? Better: test with a scenario
        # where the receipt store rejects verification.

        # Actually the suite is a single monolithic method. We can test
        # by using a modified store that always fails.
        # We'll create a subclass or manually alter the store's verify.
        original_verify = suite._receipt_store.verify

        def deny_verify(self, receipt_id, action, params=None, dry_run=False):
            return False

        suite._receipt_store.verify = deny_verify.__get__(
            suite._receipt_store, suite._receipt_store.__class__
        )
        result = suite.run_acceptance()
        assert result.success is False
        assert "Receipt verification denied" in result.errors[0]

        # Restore
        suite._receipt_store.verify = original_verify


class TestSerializationRoundtrip:
    """AcceptanceResult must serialize/deserialize without loss."""

    def test_result_dict_roundtrip(self, suite):
        original = suite.run_acceptance()
        data = original.to_dict()
        restored = AcceptanceResult.from_dict(data)
        assert restored.success == original.success
        assert restored.mission_id == original.mission_id
        assert restored.goal_compiled == original.goal_compiled
        assert restored.policy_edit_applied == original.policy_edit_applied
        assert restored.errors == original.errors


class TestEdgeCases:
    """Edge cases must not hide information."""

    def test_empty_mission_name_still_works(self, suite):
        # The suite should be robust even with empty strings
        result = suite.run_acceptance(mission_name="")
        assert result.success is True
        # mission name empty does not break anything, status still completed

    def test_can_run_multiple_times(self, suite):
        r1 = suite.run_acceptance()
        r2 = suite.run_acceptance()
        assert r1.success and r2.success
        assert r1.mission_id != r2.mission_id  # each run creates new ids

    def test_no_unexpected_exceptions(self, suite):
        # Ensure that the suite does not leak internal exceptions
        try:
            suite.run_acceptance()
        except Exception as e:
            pytest.fail(f"Suite raised unexpected exception: {e}")
