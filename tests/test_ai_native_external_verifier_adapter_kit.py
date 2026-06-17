"""
Tests for external_verifier_adapter_kit.

Exercises the adapter contract, host registration/policy enforcement,
evidence reporting, run record state transitions, and serialisation.
"""

from typing import Any

import pytest

from agent_environment_lab.ai_native.external_verifier_adapter_kit import (
    AuthorizationError,
    DuplicateVerifierError,
    ExternalVerifier,
    ExternalVerifierSpec,
    PolicyInput,
    PolicyRequiredError,
    VerifierHost,
    VerifierNotRegisteredError,
    VerifierResult,
    VerificationRunRecord,
    VerificationRunState,
)
from agent_environment_lab.ai_native.proof_model import ProofState


# ---------------------------------------------------------------------------
# sample external verifier implementation for testing
# ---------------------------------------------------------------------------

class _SampleVerifier(ExternalVerifier):
    """A trivial verifier that passes/fails based on input key 'should_pass'."""

    def __init__(self, verifier_id: str = "sample-1", required_caps=()):
        self._spec = ExternalVerifierSpec(
            verifier_id=verifier_id,
            name="Sample Verifier",
            verifier_type="test",
            required_capabilities=required_caps,
        )

    def get_spec(self) -> ExternalVerifierSpec:
        return self._spec

    def verify(self, input_data: Any, policy: PolicyInput) -> VerifierResult:
        should_pass = bool(getattr(input_data, "get", lambda k, d: d)("should_pass", True))
        if should_pass:
            return VerifierResult(
                passed=True,
                evidence=[
                    {"claim": "test passed", "confidence": 0.99, "detail": "ok"}
                ],
                output={"checked": True},
            )
        else:
            return VerifierResult(
                passed=False,
                evidence=[
                    {"claim": "test failed", "confidence": 0.0, "detail": "expected failure"}
                ],
                error="simulated failure",
                output={"checked": False},
            )


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def host() -> VerifierHost:
    return VerifierHost()


@pytest.fixture
def reg_policy() -> PolicyInput:
    # policy with generic authority – sufficient for registration
    return PolicyInput(capabilities=("register-verifier",), authorities=("admin",))


@pytest.fixture
def sample_verifier():
    return _SampleVerifier()


# ---------------------------------------------------------------------------
# registration tests
# ---------------------------------------------------------------------------

def test_register_and_get_spec(host, sample_verifier, reg_policy):
    host.register_verifier(sample_verifier, reg_policy)
    spec = host.get_spec("sample-1")
    assert spec.name == "Sample Verifier"
    assert spec.verifier_type == "test"


def test_register_duplicate_raises(host, sample_verifier, reg_policy):
    host.register_verifier(sample_verifier, reg_policy)
    with pytest.raises(DuplicateVerifierError):
        host.register_verifier(sample_verifier, reg_policy)


def test_register_without_policy_raises(host, sample_verifier):
    with pytest.raises(PolicyRequiredError):
        host.register_verifier(sample_verifier, None)


# ---------------------------------------------------------------------------
# execution tests
# ---------------------------------------------------------------------------

def test_run_verifier_success(host, sample_verifier, reg_policy):
    host.register_verifier(sample_verifier, reg_policy)
    run_policy = PolicyInput(capabilities=("run-verifier",))
    record = host.run_verifier("sample-1", {"should_pass": True}, run_policy)
    assert record.state == VerificationRunState.COMPLETED.value
    assert record.result is not None
    assert record.result.passed is True
    assert len(record.proofs) == 1
    proof = record.proofs[0]
    assert proof.state == ProofState.PASSED.value
    assert proof.confidence > 0.9


def test_run_verifier_failure(host, sample_verifier, reg_policy):
    host.register_verifier(sample_verifier, reg_policy)
    run_policy = PolicyInput(capabilities=("run-verifier",))
    record = host.run_verifier("sample-1", {"should_pass": False}, run_policy)
    assert record.state == VerificationRunState.FAILED.value
    assert record.result is not None
    assert record.result.passed is False
    # evidence is still converted to a proof (marked FAILED)
    assert len(record.proofs) == 1
    proof = record.proofs[0]
    assert proof.state == ProofState.FAILED.value
    assert proof.confidence == 0.0


def test_run_verifier_missing_capability(host, sample_verifier, reg_policy):
    # verifier requires specific caps
    restricted = _SampleVerifier("restricted", required_caps=("admin", "read-sensitive"))
    host.register_verifier(restricted, reg_policy)
    # caller only has 'read-public'
    weak_policy = PolicyInput(capabilities=("read-public",))
    with pytest.raises(AuthorizationError, match="Missing required capabilities"):
        host.run_verifier("restricted", {}, weak_policy)


def test_run_verifier_no_policy(host, sample_verifier, reg_policy):
    host.register_verifier(sample_verifier, reg_policy)
    with pytest.raises(PolicyRequiredError):
        host.run_verifier("sample-1", {}, None)


def test_run_unregistered_verifier(host, reg_policy):
    with pytest.raises(VerifierNotRegisteredError):
        host.run_verifier("ghost", {}, reg_policy)


# ---------------------------------------------------------------------------
# history and serialisation
# ---------------------------------------------------------------------------

def test_run_history_ordering(host, sample_verifier, reg_policy):
    host.register_verifier(sample_verifier, reg_policy)
    pol = PolicyInput(capabilities=("run-verifier",))
    r1 = host.run_verifier("sample-1", {"should_pass": True}, pol)
    r2 = host.run_verifier("sample-1", {"should_pass": False}, pol)
    history = host.get_run_history("sample-1")
    assert len(history) == 2
    # newest first
    assert history[0].run_id == r2.run_id
    assert history[1].run_id == r1.run_id


def test_run_record_serialization_roundtrip(host, sample_verifier, reg_policy):
    host.register_verifier(sample_verifier, reg_policy)
    pol = PolicyInput(capabilities=("run-verifier",))
    record = host.run_verifier("sample-1", {"should_pass": True}, pol)
    d = record.to_dict()
    restored = VerificationRunRecord.from_dict(d)
    assert restored.run_id == record.run_id
    assert restored.state == record.state
    assert restored.result.to_dict() == record.result.to_dict()
    for orig, rest in zip(record.proofs, restored.proofs):
        assert orig.to_dict() == rest.to_dict()


def test_get_single_run(host, sample_verifier, reg_policy):
    host.register_verifier(sample_verifier, reg_policy)
    pol = PolicyInput(capabilities=("run-verifier",))
    record = host.run_verifier("sample-1", {"should_pass": True}, pol)
    fetched = host.get_run("sample-1", record.run_id)
    assert fetched.run_id == record.run_id


def test_get_run_unknown_raises(host, sample_verifier, reg_policy):
    host.register_verifier(sample_verifier, reg_policy)
    with pytest.raises(KeyError):
        host.get_run("sample-1", "nonexistent")


# ---------------------------------------------------------------------------
# edge case – verifier that raises an exception is treated as failure
# ---------------------------------------------------------------------------

class _BrokenVerifier(ExternalVerifier):
    def get_spec(self):
        return ExternalVerifierSpec(verifier_id="broken", name="B", verifier_type="test")

    def verify(self, input_data, policy):
        raise RuntimeError("simulated crash")


def test_broken_verifier_generates_failed_run(host, reg_policy):
    host.register_verifier(_BrokenVerifier(), reg_policy)
    pol = PolicyInput(capabilities=("run-verifier",))
    record = host.run_verifier("broken", {}, pol)
    assert record.state == VerificationRunState.FAILED.value
    assert record.result.passed is False
    assert "simulated crash" in record.result.error
    # no evidence, so no proofs generated
    assert len(record.proofs) == 0
