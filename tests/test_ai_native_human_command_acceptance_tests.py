"""Tests for human_command_acceptance_tests module.

Exercises success, denial/failure, serialization, and edge case (budget exhaustion).
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.human_command_acceptance_tests import (
    create_in_memory_command_model,
    HumanCommandAcceptanceTest,
    run_with_exhausted_budget,
    AcceptanceResult,
    AcceptanceTrace,
    serialize_acceptance_result,
    deserialize_acceptance_result,
)

GOAL = "Publish an AI-native blog post to the company website."


@pytest.fixture
def command_model():
    """Fixture that provides a fully wired in-memory CommandModel."""
    return create_in_memory_command_model()


@pytest.fixture
def acceptance_test(command_model):
    """Fixture that creates a HumanCommandAcceptanceTest instance."""
    return HumanCommandAcceptanceTest(command_model)


# ---------------------------------------------------------------------------
# Success scenario
# ---------------------------------------------------------------------------

def test_full_acceptance_pipeline_success(acceptance_test):
    """A human goal goes through governed work, proof, review, commit,
    memory, and audit state – success path."""
    result = acceptance_test.acceptance_test_pass(GOAL)
    assert result.success is True
    assert result.trace is not None
    assert len(result.trace.steps) > 5
    assert result.mission is not None
    assert result.proof is not None
    assert result.proof.state == "passed"
    assert result.commit_proposal is not None
    assert result.security_report is not None
    assert result.security_report.total_findings >= 0  # may be zero
    assert len(result.mined_insights) >= 0  # may be zero if no events

    # Verify specific trace steps exist
    step_names = [s.step for s in result.trace.steps]
    assert "mission_created" in step_names
    assert "grant_issued" in step_names
    assert "authority_check" in step_names
    assert "proof_created" in step_names
    assert "proof_verified" in step_names
    assert "commit_proposed" in step_names
    assert "commit_evaluated" in step_names
    assert "commit_executed" in step_names
    assert "memory_mined" in step_names
    assert "security_audit" in step_names
    assert "mission_completed" in step_names


# ---------------------------------------------------------------------------
# Failure: authority denied
# ---------------------------------------------------------------------------

def test_acceptance_fails_authority_denied(acceptance_test):
    """When the grant is revoked, the authority check fails and the test
    returns success=False."""
    result = acceptance_test.acceptance_test_fail_authority(GOAL)
    assert result.success is False
    # The trace should contain a step indicating authority denial
    step_names = [s.step for s in result.trace.steps]
    assert "authority_denied_scenario" in step_names


# ---------------------------------------------------------------------------
# Failure: proof fails
# ---------------------------------------------------------------------------

def test_acceptance_fails_proof(acceptance_test):
    """When the proof verification is forced to fail, the test returns
    success=False."""
    result = acceptance_test.acceptance_test_fail_proof(GOAL)
    assert result.success is False
    step_names = [s.step for s in result.trace.steps]
    assert "proof_verify" in step_names
    proof_step = next(s for s in result.trace.steps if s.step == "proof_verify")
    assert proof_step.status == "failed"


# ---------------------------------------------------------------------------
# Edge case: resource exhaustion
# ---------------------------------------------------------------------------

def test_acceptance_resource_exhaustion(command_model):
    """With a zero-compute budget, the resource allocation must fail."""
    result = run_with_exhausted_budget(command_model, GOAL)
    assert result.success is False
    # The summary should contain 'resource exhaustion' error
    assert "resource exhaustion" in result.summary.get("error", "")
    # The trace step 'resource_allocated' should be failed
    resource_step = next(
        (s for s in result.trace.steps if s.step == "resource_allocated"), None
    )
    assert resource_step is not None
    assert resource_step.status == "failed"


# ---------------------------------------------------------------------------
# Serialization round-trip
# ---------------------------------------------------------------------------

def test_acceptance_result_serialization(acceptance_test):
    """AcceptanceResult should serialize to JSON and back with key fields preserved."""
    result = acceptance_test.acceptance_test_pass(GOAL)
    assert result.success is True

    json_str = serialize_acceptance_result(result)
    assert isinstance(json_str, str)
    assert "success" in json_str
    assert "trace" in json_str

    deserialized = deserialize_acceptance_result(json_str)
    assert deserialized.success == result.success
    assert deserialized.summary["goal"] == result.summary["goal"]


# ---------------------------------------------------------------------------
# Trace completeness and deterministic
# ---------------------------------------------------------------------------

def test_acceptance_trace_structure(acceptance_test):
    """The trace should be well-structured and every step have required fields."""
    result = acceptance_test.acceptance_test_pass(GOAL)
    trace = result.trace
    assert isinstance(trace.trace_id, str)
    assert len(trace.trace_id) > 0
    for step in trace.steps:
        assert isinstance(step.step, str)
        assert isinstance(step.status, str)
        assert step.status in ("started", "completed", "failed", "skipped")
        assert isinstance(step.details, dict)
        assert isinstance(step.timestamp, str)
        assert len(step.timestamp) > 0


# ---------------------------------------------------------------------------
# Multiple runs are deterministic (no state leakage)
# ---------------------------------------------------------------------------

def test_multiple_runs_independent(acceptance_test):
    """Two consecutive runs should each succeed and produce distinct missions."""
    result1 = acceptance_test.acceptance_test_pass("Goal A")
    result2 = acceptance_test.acceptance_test_pass("Goal B")
    assert result1.success is True
    assert result2.success is True
    assert result1.mission.mission_id != result2.mission.mission_id


# ---------------------------------------------------------------------------
# Verify that audit report is produced
# ---------------------------------------------------------------------------

def test_security_audit_present(acceptance_test):
    """After a full run, the security audit report should exist."""
    result = acceptance_test.acceptance_test_pass(GOAL)
    assert result.security_report is not None
    report = result.security_report
    assert hasattr(report, "total_findings")


if __name__ == "__main__":
    pytest.main([__file__])
