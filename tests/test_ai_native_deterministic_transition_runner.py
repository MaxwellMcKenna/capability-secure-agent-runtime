"""
Tests for the deterministic transition runner.
"""
from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.deterministic_transition_runner import (
    DeterministicTransitionRunner,
    TransitionRequest,
    TransitionResult,
    RollbackMetadata,
    TransitionRecord,
    AuthorizationError,
    DuplicateTransitionError,
    TransitionNotFoundError,
    TransitionExecutionError,
    RollbackError,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState


# ---------------------------------------------------------------------------
# Test handlers
# ---------------------------------------------------------------------------

def increment_handler(input_state: dict, **kwargs) -> dict:
    """Pure handler: increment a counter."""
    new_state = dict(input_state)
    new_state["counter"] = new_state.get("counter", 0) + 1
    return new_state


def decrement_handler(input_state: dict, **kwargs) -> dict:
    """Reverse of increment."""
    new_state = dict(input_state)
    if new_state.get("counter", 0) > 0:
        new_state["counter"] -= 1
    return new_state


def bad_handler(input_state: dict, **kwargs) -> dict:
    raise RuntimeError("handler failure")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def runner():
    r = DeterministicTransitionRunner(db_path=":memory:")
    r.register_transition("increment", increment_handler)
    r.register_transition("rollback_increment", decrement_handler)
    r.register_transition("failing", bad_handler)
    return r


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestSuccessfulTransition:
    def test_basic_execution(self, runner):
        request = TransitionRequest(
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 0},
        )
        result = runner.run_transition(request)
        assert result.success is True
        assert result.output_state == {"counter": 1}
        assert len(result.events) == 1
        assert result.events[0]["output_state"] == {"counter": 1}
        assert len(result.proofs) == 1
        assert result.proofs[0].state == ProofState.PASSED.value
        assert result.rollback is not None
        assert result.rollback.reverse_transition_name == "rollback_increment"
        assert result.rollback.reverse_input_state == {"counter": 1}

    def test_determinism(self, runner):
        req = TransitionRequest(
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 5},
        )
        res1 = runner.run_transition(req)
        res2 = runner.run_transition(TransitionRequest(
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 5},
        ))
        assert res1.output_state == res2.output_state == {"counter": 6}

    def test_persistence(self, runner):
        request = TransitionRequest(
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 0},
        )
        runner.run_transition(request)
        records = runner.list_records(actor="agent-1")
        assert len(records) == 1
        rec = records[0]
        assert rec.transition_name == "increment"
        assert rec.success is True
        assert rec.output_state == {"counter": 1}

    def test_rollback_success(self, runner):
        request = TransitionRequest(
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 0},
        )
        result1 = runner.run_transition(request)
        roll = runner.run_rollback(result1.transition_id)
        assert roll.success is True
        assert roll.output_state == {"counter": 0}


class TestAuthorization:
    def test_verifier_denies(self):
        def denier(req: TransitionRequest) -> bool:
            return False
        r = DeterministicTransitionRunner(authority_verifier=denier)
        r.register_transition("increment", increment_handler)
        req = TransitionRequest(
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 0},
        )
        with pytest.raises(AuthorizationError):
            r.run_transition(req)

    def test_proof_must_be_passed(self, runner):
        bad_proof = Proof(
            claim="auth",
            state=ProofState.FAILED.value,
        )
        req = TransitionRequest(
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 0},
            authority_proofs=[bad_proof],
        )
        with pytest.raises(AuthorizationError):
            runner.run_transition(req)

    def test_proof_passes(self, runner):
        good_proof = Proof(
            claim="auth",
            state=ProofState.PASSED.value,
        )
        req = TransitionRequest(
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 0},
            authority_proofs=[good_proof],
        )
        result = runner.run_transition(req)
        assert result.success is True


class TestErrorCases:
    def test_handler_not_found(self, runner):
        req = TransitionRequest(
            transition_name="nonexistent",
            actor="agent-1",
            input_state={},
        )
        with pytest.raises(TransitionNotFoundError):
            runner.run_transition(req)

    def test_handler_raises(self, runner):
        req = TransitionRequest(
            transition_name="failing",
            actor="agent-1",
            input_state={"counter": 0},
        )
        with pytest.raises(TransitionExecutionError):
            runner.run_transition(req)
        # record should still be persisted
        records = runner.list_records(actor="agent-1")
        assert records[0].success is False

    def test_duplicate_transition_id(self, runner):
        req = TransitionRequest(
            transition_id="dup1",
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 0},
        )
        runner.run_transition(req)
        with pytest.raises(DuplicateTransitionError):
            runner.run_transition(req)

    def test_rollback_not_successful(self, runner):
        # failing transition leaves record with success=False
        req = TransitionRequest(
            transition_name="failing",
            actor="agent-1",
            input_state={},
        )
        with pytest.raises(TransitionExecutionError):
            runner.run_transition(req)
        records = runner.list_records(actor="agent-1")
        failed_id = records[0].transition_id
        with pytest.raises(RollbackError, match="not successful"):
            runner.run_rollback(failed_id)

    def test_rollback_missing_handler(self, runner):
        # transition without registered rollback handler
        runner.register_transition("no_rollback", increment_handler)
        req = TransitionRequest(
            transition_name="no_rollback",
            actor="agent-1",
            input_state={"counter": 0},
        )
        result = runner.run_transition(req)
        # unregister rollback handler
        runner.unregister_transition("rollback_no_rollback")
        with pytest.raises(RollbackError, match="No reverse handler"):
            runner.run_rollback(result.transition_id)


class TestSerialization:
    def test_request_roundtrip(self):
        proof = Proof(proof_id="p1", claim="auth", state=ProofState.PASSED.value)
        req = TransitionRequest(
            transition_id="t1",
            transition_name="increment",
            actor="agent-1",
            input_state={"counter": 0},
            authority_proofs=[proof],
        )
        d = req.to_dict()
        json_str = json.dumps(d)
        req2 = TransitionRequest.from_dict(json.loads(json_str))
        assert req2.transition_id == req.transition_id
        assert req2.input_state == {"counter": 0}
        assert len(req2.authority_proofs) == 1
        assert req2.authority_proofs[0].proof_id == "p1"

    def test_result_roundtrip(self):
        proof = Proof(proof_id="p1", claim="transition", state=ProofState.PASSED.value)
        rollback = RollbackMetadata(
            reverse_transition_name="rollback_test",
            reverse_input_state={"counter": 1},
        )
        res = TransitionResult(
            transition_id="t1",
            transition_name="test",
            actor="agent-1",
            success=True,
            output_state={"counter": 1},
            events=[{"type": "done"}],
            proofs=[proof],
            rollback=rollback,
        )
        d = res.to_dict()
        json_str = json.dumps(d)
        res2 = TransitionResult.from_dict(json.loads(json_str))
        assert res2.success is True
        assert res2.output_state == {"counter": 1}
        assert res2.rollback is not None
        assert res2.rollback.reverse_transition_name == "rollback_test"
