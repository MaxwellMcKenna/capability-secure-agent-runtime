"""
Tests for instrument_abi module.
"""
import json
import pytest
from agent_environment_lab.ai_native.instrument_abi import (
    InstrumentABI,
    SideEffectSpec,
    SideEffectKind,
    ProofRequirement,
    ProofKind,
    CostSpec,
    CostUnit,
    RollbackSpec,
    InstrumentCall,
    InstrumentExecution,
    ExecutionState,
    InvalidTransitionError,
    InvalidABIError,
    validate_execution_against_abi,
    SerializationError,
)


# ---------------------------------------------------------------------------
# Sample valid ABI components
# ---------------------------------------------------------------------------

def sample_side_effect() -> SideEffectSpec:
    return SideEffectSpec(
        kind=SideEffectKind.FILESYSTEM,
        action="read",
        description="Read a file",
        is_irreversible=False,
        requires_human_approval=False,
        requires_audit=False,
    )


def sample_proof_requirement() -> ProofRequirement:
    return ProofRequirement(
        proof_id="echo-verifier",
        claim="Output matches input",
        kind=ProofKind.VERIFICATION,
        verifier_ref="ref-verifier-echo-001",
        required=True,
        timeout_seconds=30.0,
    )


def sample_cost_spec() -> CostSpec:
    return CostSpec(
        unit=CostUnit.CREDITS,
        estimated_amount=1.0,
        max_budget=10.0,
        is_metred=True,
        details="flat fee",
    )


def sample_rollback_spec() -> RollbackSpec:
    return RollbackSpec(
        supported=True,
        strategy="undo_side_effects",
        max_rollback_time_seconds=5.0,
        requires_proof=False,
    )


def sample_abi() -> InstrumentABI:
    return InstrumentABI(
        name="echo",
        version="1.0.0",
        description="Echo instrument",
        input_schema={
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        },
        output_schema={
            "type": "object",
            "properties": {"echo": {"type": "string"}},
            "required": ["echo"],
        },
        required_capabilities=("filesystem:read",),
        side_effects=(sample_side_effect(),),
        proof_requirements=(sample_proof_requirement(),),
        cost_model=sample_cost_spec(),
        rollback=sample_rollback_spec(),
    )


# ---------------------------------------------------------------------------
# Basic ABI tests
# ---------------------------------------------------------------------------

class TestInstrumentABI:
    def test_valid_abi_creation(self):
        abi = sample_abi()
        assert abi.name == "echo"
        assert abi.version == "1.0.0"
        errors = abi.validate()
        assert len(errors) == 0, f"Unexpected errors: {errors}"

    def test_invalid_empty_name(self):
        with pytest.raises(InvalidABIError):
            InstrumentABI(
                name="  ",
                version="1.0.0",
                description="desc",
                input_schema={},
                output_schema={},
                required_capabilities=(),
                side_effects=(),
                proof_requirements=(),
                cost_model=sample_cost_spec(),
                rollback=sample_rollback_spec(),
            )

    def test_empty_verified_ref_on_proof(self):
        abi = InstrumentABI(
            name="test",
            version="1.0",
            description="d",
            input_schema={},
            output_schema={},
            required_capabilities=(),
            side_effects=(),
            proof_requirements=(
                ProofRequirement(
                    proof_id="p", claim="c", kind=ProofKind.VERIFICATION,
                    verifier_ref="",  # invalid
                ),
            ),
            cost_model=sample_cost_spec(),
            rollback=RollbackSpec(supported=False),
        )
        errors = abi.validate()
        assert any("empty verifier_ref" in e for e in errors)

    def test_cost_exceeds_budget(self):
        cost = CostSpec(unit=CostUnit.CREDITS, estimated_amount=15.0, max_budget=10.0)
        abi = InstrumentABI(
            name="t", version="1", description="d",
            input_schema={}, output_schema={},
            required_capabilities=(), side_effects=(),
            proof_requirements=(), cost_model=cost,
            rollback=RollbackSpec(supported=False),
        )
        errors = abi.validate()
        assert any("exceeds max_budget" in e for e in errors)

    def test_rollback_supported_no_strategy(self):
        rollback = RollbackSpec(supported=True, strategy="")
        abi = InstrumentABI(
            name="t", version="1", description="d",
            input_schema={}, output_schema={},
            required_capabilities=(), side_effects=(),
            proof_requirements=(), cost_model=sample_cost_spec(),
            rollback=rollback,
        )
        errors = abi.validate()
        assert any("strategy" in e for e in errors)


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------

class TestABISerialization:
    def test_roundtrip_json(self):
        abi = sample_abi()
        json_str = abi.to_json()
        abi2 = InstrumentABI.from_json(json_str)
        assert abi == abi2

    def test_roundtrip_dict(self):
        abi = sample_abi()
        data = abi.to_dict()
        abi2 = InstrumentABI.from_dict(data)
        assert abi == abi2

    def test_invalid_json_raises(self):
        with pytest.raises(SerializationError):
            InstrumentABI.from_json("{invalid json")


# ---------------------------------------------------------------------------
# Execution state machine tests
# ---------------------------------------------------------------------------

class TestInstrumentExecution:
    def test_normal_lifecycle(self):
        abi = sample_abi()
        execution = InstrumentExecution(abi_ref=f"{abi.name}/{abi.version}")
        call = InstrumentCall(
            instrument_name=abi.name,
            instrument_version=abi.version,
            inputs={"message": "hello"},
            authority_grants=["grant-123"],
            caller_ref="ai://principal/test",
        )
        # PENDING -> AUTHORITY_CHECK -> RUNNING -> COMPLETED -> ROLLED_BACK
        execution.set_call(call)
        execution.start()
        assert execution.state == ExecutionState.AUTHORITY_CHECK
        execution.authorize(True, "ok")
        assert execution.state == ExecutionState.RUNNING
        execution.record_side_effect({"kind": "filesystem", "action": "read", "detail": "opened file"})
        execution.record_proof({"proof_id": "echo-verifier", "passed": True})
        execution.complete({"echo": "hello"}, cost=1.0)
        assert execution.state == ExecutionState.COMPLETED
        # Rollback
        execution.rollback()
        assert execution.state == ExecutionState.ROLLED_BACK

    def test_unauthorized_transition(self):
        execution = InstrumentExecution()
        execution.set_call(InstrumentCall(instrument_name="echo", instrument_version="1.0.0"))
        execution.start()
        execution.authorize(False, "no permission")
        assert execution.state == ExecutionState.CANCELLED
        assert "Authority check failed" in execution.error_message

    def test_invalid_transition_raises(self):
        execution = InstrumentExecution()
        with pytest.raises(InvalidTransitionError):
            execution.complete({"x": 1})
        with pytest.raises(InvalidTransitionError):
            execution.start()
        # After starting normally
        execution.set_call(InstrumentCall())
        execution.start()
        execution.authorize(True)
        # Now try to go back to pending
        with pytest.raises(InvalidTransitionError):
            execution.transition(ExecutionState.PENDING)

    def test_failure_and_rollback(self):
        abi = sample_abi()
        execution = InstrumentExecution(abi_ref=f"{abi.name}/{abi.version}")
        execution.set_call(InstrumentCall(instrument_name=abi.name, instrument_version=abi.version, authority_grants=["g1"]))
        execution.start()
        execution.authorize(True)
        execution.fail("something went wrong", cost=0.5)
        assert execution.state == ExecutionState.FAILED
        execution.rollback()
        assert execution.state == ExecutionState.ROLLED_BACK

    def test_cancel_during_running(self):
        execution = InstrumentExecution()
        execution.set_call(InstrumentCall())
        execution.start()
        execution.authorize(True)
        execution.cancel("user request")
        assert execution.state == ExecutionState.CANCELLED


# ---------------------------------------------------------------------------
# Validation of execution against ABI
# ---------------------------------------------------------------------------

class TestExecutionABIValidation:
    def test_successful_execution_passes_validation(self):
        abi = sample_abi()
        execution = InstrumentExecution(abi_ref=f"{abi.name}/{abi.version}")
        call = InstrumentCall(
            instrument_name=abi.name,
            instrument_version=abi.version,
            inputs={"message": "hello"},
            authority_grants=["grant-1"],
        )
        execution.set_call(call)
        execution.start()
        execution.authorize(True)
        execution.record_side_effect({"kind": "filesystem", "action": "read"})
        execution.record_proof({"proof_id": "echo-verifier", "passed": True})
        execution.complete({"echo": "hello"}, cost=2.0)
        errors = validate_execution_against_abi(execution, abi)
        assert len(errors) == 0, f"Unexpected errors: {errors}"

    def test_missing_required_proof(self):
        abi = sample_abi()
        execution = InstrumentExecution(abi_ref=f"{abi.name}/{abi.version}")
        call = InstrumentCall(instrument_name=abi.name, instrument_version=abi.version, authority_grants=["g1"])
        execution.set_call(call)
        execution.start()
        execution.authorize(True)
        execution.complete({"echo": "ok"})
        errors = validate_execution_against_abi(execution, abi)
        assert any("proof 'echo-verifier'" in e for e in errors)

    def test_missing_authority_grants(self):
        abi = sample_abi()
        execution = InstrumentExecution(abi_ref=f"{abi.name}/{abi.version}")
        call = InstrumentCall(instrument_name=abi.name, instrument_version=abi.version)  # no grants
        execution.set_call(call)
        execution.start()
        execution.authorize(True)
        execution.record_proof({"proof_id": "echo-verifier", "passed": True})
        execution.complete({"echo": "hi"})
        errors = validate_execution_against_abi(execution, abi)
        assert any("authority grants" in e for e in errors)

    def test_undeclared_side_effect(self):
        abi = sample_abi()  # only allows filesystem:read
        execution = InstrumentExecution(abi_ref=f"{abi.name}/{abi.version}")
        call = InstrumentCall(instrument_name=abi.name, instrument_version=abi.version, authority_grants=["g1"])
        execution.set_call(call)
        execution.start()
        execution.authorize(True)
        execution.record_side_effect({"kind": "network", "action": "http_get"})  # not declared
        execution.record_proof({"proof_id": "echo-verifier", "passed": True})
        execution.complete({"echo": "ok"})
        errors = validate_execution_against_abi(execution, abi)
        assert any("undeclared side effect" in e for e in errors)

    def test_missing_output_property(self):
        abi = sample_abi()
        execution = InstrumentExecution(abi_ref=f"{abi.name}/{abi.version}")
        call = InstrumentCall(instrument_name=abi.name, instrument_version=abi.version, authority_grants=["g1"])
        execution.set_call(call)
        execution.start()
        execution.authorize(True)
        execution.record_proof({"proof_id": "echo-verifier", "passed": True})
        execution.complete({"wrong_key": "no echo"})  # missing 'echo'
        errors = validate_execution_against_abi(execution, abi)
        assert any("'echo'" in e for e in errors)


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

class TestInstrumentCallValidation:
    def test_call_mismatched_name(self):
        abi = sample_abi()
        call = InstrumentCall(instrument_name="wrong", instrument_version=abi.version)
        errors = call.validate_against_abi(abi)
        assert any("does not match ABI name" in e for e in errors)

    def test_call_no_grants_when_capabilities_required(self):
        abi = sample_abi()
        call = InstrumentCall(instrument_name=abi.name, instrument_version=abi.version)
        errors = call.validate_against_abi(abi)
        assert any("authority grants" in e for e in errors)
