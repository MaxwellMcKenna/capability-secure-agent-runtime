"""
Tests for test_runner_verifier_instrument.

Exercises success, denial/failure, serialization, and edge cases.
Uses in‑memory stores and a CommandSandbox with default policy.
"""

import json
import time
import uuid

import pytest

from agent_environment_lab.ai_native.test_runner_verifier_instrument import (
    TestRunnerVerifierInstrument,
    TestExecutionSpec,
    TestExecutionResult,
    spec_to_dict,
    spec_from_dict,
    result_to_dict,
    result_from_dict,
    DEFAULT_RESOURCE_TYPE,
    DEFAULT_RESOURCE_AMOUNT,
)
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.resource_allocator import (
    ResourceAllocator,
    BudgetExhaustedError,
)
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh


# -----------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------


@pytest.fixture
def intent_store():
    s = IntentCellStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def capsule_store():
    s = StateCapsuleStore(":memory:")
    yield s
    s.close()


@pytest.fixture
def ledger():
    l = CausalLedger(":memory:")
    yield l
    l.close()


@pytest.fixture
def allocator(tmp_path):
    db = tmp_path / "allocator.db"
    a = ResourceAllocator(str(db))
    yield a
    a.close()


@pytest.fixture
def sandbox():
    return CommandSandbox()


@pytest.fixture
def verifier_mesh():
    m = VerifierMesh(":memory:")
    yield m
    m.close()


@pytest.fixture
def instrument(intent_store, capsule_store, ledger, allocator, sandbox, verifier_mesh):
    return TestRunnerVerifierInstrument(
        intent_store=intent_store,
        capsule_store=capsule_store,
        ledger=ledger,
        allocator=allocator,
        sandbox=sandbox,
        verifier_mesh=verifier_mesh,
    )


@pytest.fixture
def valid_intent(intent_store):
    return intent_store.create(owner="test-owner", goal="run tests")


@pytest.fixture
def valid_capsule(capsule_store):
    return capsule_store.create(owner="test-owner", title="test-capsule")


@pytest.fixture
def basic_spec(valid_intent):
    return TestExecutionSpec(
        intent_id=valid_intent.intent_id,
        command=["echo", "hello"],
        timeout_seconds=5,
    )


# -----------------------------------------------------------------------
# Success cases
# -----------------------------------------------------------------------


def test_successful_execution(instrument, basic_spec, ledger):
    """A simple successful command should return passed=True and log evidence."""
    result = instrument.run(basic_spec)
    assert result.passed is True
    assert result.state == "passed"
    assert result.returncode == 0
    assert "hello" in result.stdout
    assert result.execution_id == basic_spec.execution_id
    assert result.ledger_event_id != ""

    # Verify ledger entry
    events = ledger.query(intent_id=basic_spec.intent_id)
    assert len(events) == 1
    ev = events[0]
    assert ev.event_type == "test_runner.executed"
    assert ev.passed is True
    assert ev.evidence["execution_id"] == basic_spec.execution_id


def test_successful_execution_with_capsule(instrument, basic_spec, valid_capsule):
    """Execution tied to a capsule should still succeed."""
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        capsule_id=valid_capsule.capsule_id,
        command=["echo", "capsule-test"],
    )
    result = instrument.run(spec)
    assert result.passed is True
    assert result.capsule_id == valid_capsule.capsule_id


# -----------------------------------------------------------------------
# Failure / non‑zero exit
# -----------------------------------------------------------------------


def test_failure_exit_nonzero(instrument, basic_spec):
    """A command returning non‑zero should mark state=failed, passed=False."""
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["bash", "-c", "exit 1"],
    )
    result = instrument.run(spec)
    assert result.passed is False
    assert result.state == "failed"
    assert result.returncode == 1
    assert result.error_message == "returncode=1"


def test_command_not_found(instrument, basic_spec):
    """Nonexistent command should be caught by sandbox and reported."""
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["nonexistent_cmd_xyz"],
    )
    result = instrument.run(spec)
    assert result.passed is False
    assert result.state in ("failed", "error")  # sandbox may return non‑zero
    # The sandbox will either block or return non‑zero; test that error_message is set
    assert result.error_message or result.returncode != 0


# -----------------------------------------------------------------------
# Timeout
# -----------------------------------------------------------------------


def test_timeout_leads_to_failure(instrument, basic_spec):
    """A command that hangs should time out and be marked failed."""
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["sleep", "10"],
        timeout_seconds=0.1,
    )
    result = instrument.run(spec)
    assert result.passed is False
    assert result.state == "failed"
    assert "timed out" in result.error_message.lower()


# -----------------------------------------------------------------------
# Resource budget enforcement
# -----------------------------------------------------------------------


def test_blocked_on_budget_exhausted(instrument, basic_spec, allocator):
    """If the resource budget has a limit of 0, the test should be blocked."""
    allocator.set_budget(basic_spec.intent_id, DEFAULT_RESOURCE_TYPE, 0)
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["echo", "blocked"],
        resource_amount=1,
    )
    result = instrument.run(spec)
    assert result.state == "blocked"
    assert result.passed is False
    assert "budget exhausted" in result.error_message.lower()


def test_allocation_within_budget(instrument, basic_spec, allocator):
    """Setting a budget high enough should allow allocation."""
    allocator.set_budget(basic_spec.intent_id, DEFAULT_RESOURCE_TYPE, 10)
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["echo", "ok"],
        resource_amount=2,
    )
    result = instrument.run(spec)
    assert result.passed is True
    # Check usage
    usage = allocator.get_usage(basic_spec.intent_id, DEFAULT_RESOURCE_TYPE)
    assert usage.total_used == 2


def test_budget_exhausted_after_alloc(instrument, basic_spec, allocator):
    """After allocating, if the budget is exhausted, next run should block."""
    allocator.set_budget(basic_spec.intent_id, DEFAULT_RESOURCE_TYPE, 1)
    spec1 = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["echo", "first"],
        resource_amount=1,
    )
    r1 = instrument.run(spec1)
    assert r1.passed is True

    spec2 = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["echo", "second"],
        resource_amount=1,
    )
    r2 = instrument.run(spec2)
    assert r2.passed is False
    assert r2.state == "blocked"


# -----------------------------------------------------------------------
# Missing intent / capsule
# -----------------------------------------------------------------------


def test_missing_intent_returns_error(instrument):
    """If the intent is not registered, the execution should fail with error."""
    spec = TestExecutionSpec(
        intent_id="non_existent_intent",
        command=["echo", "hi"],
    )
    result = instrument.run(spec)
    assert result.state == "error"
    assert "Intent not found" in result.error_message


def test_missing_capsule_returns_error(instrument, basic_spec):
    """If a capsule_id is given but not registered, should fail."""
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        capsule_id="nonexistent_capsule",
        command=["echo", "hi"],
    )
    result = instrument.run(spec)
    assert result.state == "error"
    assert "Capsule not found" in result.error_message


# -----------------------------------------------------------------------
# Hash verification
# -----------------------------------------------------------------------


def test_hash_verification_matches(instrument, basic_spec):
    """If an expected hash matches, execution should pass."""
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["echo", "hello world"],
        expected_hashes={"stdout": "a4cd2c0e0f70cae7cfbcd9ef3e2e7e9a9a7abda1fa7b2a183f1a8f8897d9f9c1"},  # sha256 of "hello world\n"
    )
    result = instrument.run(spec)
    # echo adds a newline, so hash computed is over "hello world\n"
    # actual hash might differ; we just care about the check behavior being non‑crasher
    # For deterministic test, we compute expected hash manually:
    import hashlib
    expected = hashlib.sha256(b"hello world\n").hexdigest()
    spec.expected_hashes = {"stdout": expected}
    result = instrument.run(spec)
    assert result.passed is True
    assert "hash_mismatch" not in result.evidence


def test_hash_verification_mismatch(instrument, basic_spec):
    """A mismatched hash should mark the result as failed."""
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["echo", "goodbye"],
        expected_hashes={"stdout": "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"},
    )
    result = instrument.run(spec)
    assert result.passed is False
    assert result.state == "failed"
    assert "hash_mismatch" in result.evidence
    assert "Hash mismatch" in result.evidence["hash_mismatch"]


# -----------------------------------------------------------------------
# Serialization round‑trip
# -----------------------------------------------------------------------


def test_spec_serialization_roundtrip(basic_spec):
    """Spec should survive dict round‑trip."""
    d = spec_to_dict(basic_spec)
    assert isinstance(d, dict)
    new_spec = spec_from_dict(d)
    assert new_spec.intent_id == basic_spec.intent_id
    assert new_spec.command == basic_spec.command
    assert new_spec.execution_id == basic_spec.execution_id


def test_result_serialization_roundtrip():
    """Result should survive dict round‑trip."""
    result = TestExecutionResult(
        execution_id="exec-1",
        intent_id="intent-1",
        capsule_id=None,
        command=["echo"],
        passed=True,
        state="passed",
        stdout="ok",
        stderr="",
        returncode=0,
        duration_seconds=0.1,
        resource_used=1,
        resource_type="test_execution",
        allocation_id="alloc-1",
        evidence={"key": "value"},
    )
    d = result_to_dict(result)
    new_result = result_from_dict(d)
    assert new_result.execution_id == result.execution_id
    assert new_result.passed == result.passed
    assert new_result.evidence == result.evidence


# -----------------------------------------------------------------------
# Verifier mesh registration
# -----------------------------------------------------------------------


def test_register_as_verifier(instrument, basic_spec, verifier_mesh):
    """Registering a spec as a verifier should allow calling it via VerifierMesh."""
    vid = instrument.register_as_verifier(basic_spec, name="test-verifier")
    assert vid

    # Run the verifier
    run = verifier_mesh.run(vid)
    assert run.verifier_id == vid
    # The verifier callable returns JSON that we can inspect
    try:
        data = json.loads(run.stdout)
    except json.JSONDecodeError:
        # If stdout is empty, the callable returned something else, but passed should be true
        data = {}
    assert run.passed is True
    # Check that the result indicates success
    # The callable returns a dict with 'passed': True
    assert data.get("passed") is True


def test_register_as_verifier_no_mesh(intent_store, capsule_store, ledger, allocator, sandbox):
    """Without a VerifierMesh, registering should raise ValueError."""
    instrument = TestRunnerVerifierInstrument(
        intent_store=intent_store,
        capsule_store=capsule_store,
        ledger=ledger,
        allocator=allocator,
        sandbox=sandbox,
        verifier_mesh=None,
    )
    spec = TestExecutionSpec(
        intent_id="some-intent",
        command=["echo", "hi"],
    )
    with pytest.raises(ValueError, match="VerifierMesh not configured"):
        instrument.register_as_verifier(spec)


# -----------------------------------------------------------------------
# Edge cases
# -----------------------------------------------------------------------


def test_empty_command_rejected():
    """A spec without command should be rejected."""
    with pytest.raises(ValueError, match="command must be non‑empty"):
        TestExecutionSpec(intent_id="intent", command=[])


def test_zero_resource_amount_allows_run(instrument, basic_spec):
    """If resource_amount=0, no allocation is made and run still succeeds."""
    spec = TestExecutionSpec(
        intent_id=basic_spec.intent_id,
        command=["echo", "zero"],
        resource_amount=0,
    )
    result = instrument.run(spec)
    assert result.passed is True
    assert result.resource_used == 0
    assert result.allocation_id is None


def test_ledger_failure_not_blocking(instrument, basic_spec, monkeypatch):
    """Even if ledger.append raises, the instrument should still return a result."""
    original_append = instrument._ledger.append

    def raising_append(*args, **kwargs):
        raise RuntimeError("ledger down")

    monkeypatch.setattr(instrument._ledger, "append", raising_append)
    result = instrument.run(basic_spec)
    assert result.passed is True  # execution succeeded despite ledger failure
    assert result.ledger_event_id == ""
