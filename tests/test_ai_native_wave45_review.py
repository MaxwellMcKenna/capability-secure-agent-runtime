"""Tests for Wave 45 Ralph Review (DS‑410).

Validates the review conclusion that the substrate model remains intact under
scale by running the full scale acceptance suite with all required capability
proofs.
"""

import pytest

from agent_environment_lab.ai_native.scale_acceptance_suite import (
    ScaleAcceptanceSuite,
    _REQUIRED_PROOF_INDEX,
    _REQUIRED_PROOF_SEGMENT,
    _REQUIRED_PROOF_MEMORY_COMPACT,
    _REQUIRED_PROOF_LOAD_BALANCE,
    _REQUIRED_PROOF_BENCHMARK,
    _REQUIRED_PROOF_PROOF_SHARD,
    _REQUIRED_PROOF_PARALLEL,
    _REQUIRED_PROOF_ROUTE_CACHE,
)

# All capabilities required for the acceptance suite to pass.
_ALL_CAPS = {
    "capabilities": [
        _REQUIRED_PROOF_INDEX,
        _REQUIRED_PROOF_SEGMENT,
        _REQUIRED_PROOF_MEMORY_COMPACT,
        _REQUIRED_PROOF_LOAD_BALANCE,
        _REQUIRED_PROOF_BENCHMARK,
        _REQUIRED_PROOF_PROOF_SHARD,
        _REQUIRED_PROOF_PARALLEL,
        _REQUIRED_PROOF_ROUTE_CACHE,
    ]
}


class TestWave45Review:
    """Confirm the review findings: the substrate survives scale pressures."""

    def test_scale_acceptance_suite_passes_with_full_authority(self):
        """
        When all required capability proofs are present, the scale acceptance
        suite should pass every check, demonstrating that safety, proof, and
        portability hold at scale.
        """
        suite = ScaleAcceptanceSuite(capability_proofs=_ALL_CAPS, db_path=":memory:")
        try:
            run = suite.run_all()
            assert run.overall_passed, (
                f"Acceptance suite did NOT pass overall. "
                f"State: {run.state}. "
                f"Failing checks: {[r.check_name for r in run.results if not r.passed]}"
            )
            assert run.state == "passed"
            assert len(run.results) == 8  # all checks included
            for result in run.results:
                assert result.passed, f"Check '{result.check_name}' failed: {result.reason}"
        finally:
            suite.close()

    def test_scale_acceptance_fails_when_authority_denied(self):
        """
        Edge case: if authority is denied (e.g. a required capability is missing),
        the suite must report failures, proving that safety gates work.
        """
        incomplete_proofs = {"capabilities": [_REQUIRED_PROOF_PARALLEL]}  # missing most
        suite = ScaleAcceptanceSuite(capability_proofs=incomplete_proofs, db_path=":memory:")
        try:
            run = suite.run_all()
            assert not run.overall_passed, "Suite should have failed due to missing authority"
            # At least one check that requires proof must have failed.
            failed = [r for r in run.results if not r.passed]
            assert len(failed) > 0
        finally:
            suite.close()

    def test_suite_run_serialization_roundtrip(self):
        """The run result can be serialized/deserialized without data loss."""
        suite = ScaleAcceptanceSuite(capability_proofs=_ALL_CAPS, db_path=":memory:")
        try:
            run = suite.run_all()
            as_dict = run.to_dict()
            restored = suite.ScaleAcceptanceRun.from_dict(as_dict)
            assert restored.run_id == run.run_id
            assert restored.state == run.state
            assert restored.overall_passed == run.overall_passed
            assert len(restored.results) == len(run.results)
            assert all(
                r1.check_name == r2.check_name
                for r1, r2 in zip(run.results, restored.results)
            )
        finally:
            suite.close()
