"""Tests for the scale acceptance suite (DS-409)."""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.scale_acceptance_suite import (
    ScaleAcceptanceSuite,
    CheckResult,
    ScaleAcceptanceRun,
    SuiteAuthorizationError,
    InvalidStateTransitionError,
    _REQUIRED_PROOF_INDEX,
    _REQUIRED_PROOF_SEGMENT,
    _REQUIRED_PROOF_MEMORY_COMPACT,
    _REQUIRED_PROOF_LOAD_BALANCE,
    _REQUIRED_PROOF_BENCHMARK,
    _REQUIRED_PROOF_PROOF_SHARD,
    _REQUIRED_PROOF_PARALLEL,
    _REQUIRED_PROOF_ROUTE_CACHE,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

VALID_PROOFS_ALL = {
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


@pytest.fixture
def full_proofs():
    return VALID_PROOFS_ALL


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestScaleAcceptanceSuite:
    def test_all_checks_pass_with_valid_proofs(self, full_proofs):
        suite = ScaleAcceptanceSuite(capability_proofs=full_proofs, db_path=":memory:")
        run = suite.run_all()
        assert run.overall_passed
        assert run.state == "passed"
        assert len(run.results) == 8  # all checks included
        for result in run.results:
            assert result.passed, f"{result.check_name} should pass: {result.reason}"
        suite.close()

    def test_authorization_denied_causes_check_failure(self):
        # Provide proof that is missing one required capability (except maybe some checks don't require)
        # We'll drop the index planner proof and see the check fail.
        missing_index_proof = {
            "capabilities": [
                _REQUIRED_PROOF_SEGMENT,
                _REQUIRED_PROOF_MEMORY_COMPACT,
                _REQUIRED_PROOF_LOAD_BALANCE,
                _REQUIRED_PROOF_BENCHMARK,
                _REQUIRED_PROOF_PROOF_SHARD,
                _REQUIRED_PROOF_PARALLEL,
                _REQUIRED_PROOF_ROUTE_CACHE,
            ]
        }
        suite = ScaleAcceptanceSuite(capability_proofs=missing_index_proof, db_path=":memory:")
        run = suite.run_all()
        assert not run.overall_passed
        # Find the index planner result
        index_result = next((r for r in run.results if r.check_name == "object_store_indexes"), None)
        assert index_result is not None
        assert not index_result.passed
        assert "Missing required authority" in index_result.reason
        suite.close()

    def test_denied_proof_for_memory_compaction_fails_propose(self):
        # Provide proof with CAPABILITY_PROPOSE missing
        bad_mem_proof = {
            "capabilities": [
                _REQUIRED_PROOF_INDEX,
                _REQUIRED_PROOF_SEGMENT,
                _REQUIRED_PROOF_LOAD_BALANCE,
                _REQUIRED_PROOF_BENCHMARK,
                _REQUIRED_PROOF_PROOF_SHARD,
                _REQUIRED_PROOF_PARALLEL,
                _REQUIRED_PROOF_ROUTE_CACHE,
            ]
        }
        suite = ScaleAcceptanceSuite(capability_proofs=bad_mem_proof, db_path=":memory:")
        run = suite.run_all()
        assert not run.overall_passed
        mem_result = next((r for r in run.results if r.check_name == "memory_compaction"), None)
        assert mem_result is not None
        assert not mem_result.passed
        assert "Missing required authority" in mem_result.reason
        suite.close()

    def test_serialization_roundtrip(self, full_proofs):
        suite = ScaleAcceptanceSuite(capability_proofs=full_proofs, db_path=":memory:")
        run1 = suite.run_all()
        d = run1.to_dict()
        run2 = ScaleAcceptanceRun.from_dict(d)
        assert run2.run_id == run1.run_id
        assert run2.state == run1.state
        assert run2.overall_passed == run1.overall_passed
        assert len(run2.results) == len(run1.results)
        assert run2.results[0].check_name == run1.results[0].check_name
        suite.close()

    def test_persistence_of_run(self, full_proofs):
        suite = ScaleAcceptanceSuite(capability_proofs=full_proofs, db_path=":memory:")
        run = suite.run_all()
        retrieved = suite.get_run(run.run_id)
        assert retrieved is not None
        assert retrieved.overall_passed
        assert retrieved.state == "passed"
        assert len(retrieved.results) == len(run.results)
        suite.close()

    def test_state_transitions(self, full_proofs):
        suite = ScaleAcceptanceSuite(capability_proofs=full_proofs, db_path=":memory:")
        run = ScaleAcceptanceRun(run_id="manual-run", state="pending")
        suite._persist_run(run)
        # simulate valid transition
        suite._transition(run, "running")
        assert run.state == "running"
        suite._transition(run, "passed")
        assert run.state == "passed"
        with pytest.raises(InvalidStateTransitionError):
            suite._transition(run, "failed")
        suite.close()

    def test_edge_case_empty_proofs(self):
        # No proofs -> all authority-gated checks should fail
        suite = ScaleAcceptanceSuite(capability_proofs={}, db_path=":memory:")
        run = suite.run_all()
        assert not run.overall_passed
        # Every check that requires authority should have failed; parallel scheduling might pass without proof
        # But we need at least one failure.
        failed_checks = [r for r in run.results if not r.passed]
        assert len(failed_checks) > 0
        suite.close()

    def test_invalid_state_transition_raises(self):
        suite = ScaleAcceptanceSuite(capability_proofs=VALID_PROOFS_ALL, db_path=":memory:")
        run = ScaleAcceptanceRun(run_id="bad-run", state="passed")
        with pytest.raises(InvalidStateTransitionError):
            suite._transition(run, "running")
        suite.close()
