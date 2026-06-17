"""
Tests for data transformation instrument.

Exercises success, denial/failure, serialization, reversibility, and file write
grant denial.
"""

import json
import uuid

import pytest

from agent_environment_lab.ai_native.data_flow_labels import DataFlowLabel, LabeledData, TRUSTED_CONTROL
from agent_environment_lab.ai_native.data_transformation_instrument import (
    DataTransformationInstrument,
    DataTransformationRequest,
    DataTransformationResult,
    FunctionTransformation,
    SchemaSpec,
    SchemaValidationError,
    TransformationSpec,
    TransformationState,
    InvalidStateTransitionError,
    ReversibilityError,
    TransformationError,
)
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


def _make_labeled(data: dict) -> LabeledData:
    return LabeledData(data=data, label=TRUSTED_CONTROL)


# ---------------------------------------------------------------------------
# Sample transformations
# ---------------------------------------------------------------------------

def multiply_transform(data: dict, params: dict) -> dict:
    factor = params.get("factor", 1)
    return {k: v * factor for k, v in data.items()}

def divide_transform(data: dict, params: dict) -> dict:
    factor = params.get("factor", 1)
    return {k: v / factor for k, v in data.items()}

# Register these transformations for the instrument
multiply_tx = FunctionTransformation(multiply_transform, "divide", {"factor": 1})
divide_tx = FunctionTransformation(divide_transform, "multiply", {"factor": 1})


@pytest.fixture
def instrument():
    inst = DataTransformationInstrument()
    inst.register_transformation("multiply", multiply_tx)
    inst.register_transformation("divide", divide_tx)
    return inst


# ---------------------------------------------------------------------------
# Success test
# ---------------------------------------------------------------------------

def test_successful_transformation(instrument):
    spec = TransformationSpec(
        spec_id="spec-1",
        name="Double numbers",
        operation="multiply",
        params={"factor": 2},
        reverse_operation="divide",
        reverse_params={"factor": 2},
        input_schema=SchemaSpec(kind="capsule", allow_unknown=True),
        output_schema=SchemaSpec(kind="capsule", allow_unknown=True),
    )
    input_data = {"capsule_id": "cap-1", "owner": "agent", "artifacts": {}, "value": 10}
    request = DataTransformationRequest(
        request_id="req-1",
        spec=spec,
        input_data=_make_labeled(input_data),
        intent_id="intent-1",
        actor_id="actor-1",
    )

    result = instrument.transform(request)

    assert result.state == TransformationState.COMPLETED
    assert result.error is None
    assert result.output_data.data["value"] == 20
    assert result.reverse_spec is not None
    assert result.reverse_spec["operation"] == "divide"
    assert result.reverse_spec["params"]["factor"] == 2
    assert len(result.provenance) > 0
    assert len(result.events) >= 4  # transitions through states


def test_revert_success(instrument):
    spec = TransformationSpec(
        spec_id="spec-1",
        name="Double numbers",
        operation="multiply",
        params={"factor": 2},
        reverse_operation="divide",
        reverse_params={"factor": 2},
    )
    input_data = {"capsule_id": "cap-1", "owner": "agent", "artifacts": {}, "value": 10}
    request = DataTransformationRequest(
        request_id="req-1",
        spec=spec,
        input_data=_make_labeled(input_data),
        intent_id="intent-1",
        actor_id="actor-1",
    )

    result = instrument.transform(request)
    reverted = instrument.revert(result)

    assert reverted.data == input_data
    assert result.state == TransformationState.REVERTED


# ---------------------------------------------------------------------------
# Denial / failure tests
# ---------------------------------------------------------------------------

def test_input_schema_validation_failure(instrument):
    spec = TransformationSpec(
        spec_id="spec-2",
        name="Invalid",
        operation="multiply",
        params={"factor": 2},
        input_schema=SchemaSpec(kind="capsule"),  # will fail if missing required fields
    )
    bad_input = {"not_capsule": True}
    request = DataTransformationRequest(
        request_id="req-2",
        spec=spec,
        input_data=_make_labeled(bad_input),
        intent_id="intent-1",
        actor_id="actor-1",
    )
    result = instrument.transform(request)
    assert result.state == TransformationState.FAILED
    assert "schema validation" in result.error.lower()


def test_output_schema_validation_failure(instrument):
    spec = TransformationSpec(
        spec_id="spec-3",
        name="Double then invalid output",
        operation="multiply",
        params={"factor": 2},
        output_schema=SchemaSpec(kind="capsule"),
    )
    # This transformation will produce output that is not a valid capsule
    input_data = {"capsule_id": "cap-x", "owner": "agent", "artifacts": {}, "value": 10}
    request = DataTransformationRequest(
        request_id="req-3",
        spec=spec,
        input_data=_make_labeled(input_data),
        intent_id="intent-1",
        actor_id="actor-1",
    )
    result = instrument.transform(request)
    assert result.state == TransformationState.FAILED
    assert "schema" in result.error.lower()


def test_unknown_operation(instrument):
    spec = TransformationSpec(
        spec_id="spec-4",
        name="unknown op",
        operation="nonexistent",
    )
    request = DataTransformationRequest(
        request_id="req-4",
        spec=spec,
        input_data=_make_labeled({"a": 1}),
        intent_id="intent-1",
        actor_id="actor-1",
    )
    result = instrument.transform(request)
    assert result.state == TransformationState.FAILED
    assert "unknown" in result.error.lower()


# ---------------------------------------------------------------------------
# Reversibility edge case
# ---------------------------------------------------------------------------

def test_revert_without_reverse_spec_raises(instrument):
    spec = TransformationSpec(
        spec_id="spec-no-rev",
        name="no reverse",
        operation="multiply",
        params={"factor": 2},
        # no reverse_operation, and the transformation's invert() requires manual override
    )
    # Temporarily register a transformation without invert capability
    class NoInvertTransform(FunctionTransformation):
        def invert(self):
            raise NotImplementedError

    no_rev_tx = NoInvertTransform(multiply_transform, "", {})
    instrument.register_transformation("no_rev", no_rev_tx)
    spec.operation = "no_rev"

    request = DataTransformationRequest(
        request_id="req-norev",
        spec=spec,
        input_data=_make_labeled({"a": 1}),
        intent_id="intent-1",
        actor_id="actor-1",
    )
    result = instrument.transform(request)
    assert result.state == TransformationState.COMPLETED
    assert result.reverse_spec is None

    with pytest.raises(ReversibilityError):
        instrument.revert(result)


# ---------------------------------------------------------------------------
# File write side effect with grant denial
# ---------------------------------------------------------------------------

@pytest.fixture
def gateway_with_wallet():
    # Create a wallet with an active grant for filesystem write
    wallet = CapabilityWallet()
    grant = WalletGrant(
        grant_id="grant-123",
        holder="agent",
        target="filesystem",
        allowed_actions={"filesystem:write"},
        issuer="admin",
        status="active",
    )
    wallet.grant(grant)
    ledger = CausalLedger(":memory:")
    gateway = SideEffectGateway(wallet=wallet, ledger=ledger)
    return gateway


def test_file_write_with_valid_grant(instrument, gateway_with_wallet, monkeypatch):
    # mock the execute method to avoid actual file I/O
    def mock_execute(self, request):
        return SideEffectResult(success=True, kind="filesystem", action="write",
                                data={"path": request.params["path"]})
    monkeypatch.setattr(SideEffectGateway, "execute", mock_execute)
    instrument._gateway = gateway_with_wallet

    spec = TransformationSpec(
        spec_id="spec-write",
        name="write",
        operation="multiply",
        params={"factor": 1},
    )
    request = DataTransformationRequest(
        request_id="req-write",
        spec=spec,
        input_data=_make_labeled({"key": "value"}),
        intent_id="intent-1",
        actor_id="actor-1",
        grant_id="grant-123",
        target_path="/tmp/test-output.json",
    )
    result = instrument.transform(request)
    assert result.state == TransformationState.COMPLETED


def test_file_write_without_grant(instrument, gateway_with_wallet, monkeypatch):
    def mock_execute(self, request):
        # simulate a denial
        return SideEffectResult(success=False, kind="filesystem", action="write",
                                error="capability denied")
    monkeypatch.setattr(SideEffectGateway, "execute", mock_execute)
    instrument._gateway = gateway_with_wallet

    spec = TransformationSpec(
        spec_id="spec-write-deny",
        name="write",
        operation="multiply",
        params={"factor": 1},
    )
    request = DataTransformationRequest(
        request_id="req-write-deny",
        spec=spec,
        input_data=_make_labeled({"key": "value"}),
        intent_id="intent-1",
        actor_id="actor-1",
        # no grant_id
        target_path="/tmp/test-output-deny.json",
    )
    result = instrument.transform(request)
    assert result.state == TransformationState.FAILED
    assert "denied" in result.error.lower()


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def test_result_serialization(instrument):
    spec = TransformationSpec(
        spec_id="spec-serial",
        name="serial",
        operation="multiply",
        params={"factor": 3},
        reverse_operation="divide",
        reverse_params={"factor": 3},
    )
    input_data = {"value": 5}
    request = DataTransformationRequest(
        request_id="req-serial",
        spec=spec,
        input_data=_make_labeled(input_data),
        intent_id="intent-1",
        actor_id="actor-1",
    )
    result = instrument.transform(request)

    d = instrument.result_to_dict(result)
    restored = instrument.result_from_dict(d)

    assert restored.state == result.state
    assert restored.request_id == result.request_id
    assert restored.output_data.data == result.output_data.data
    assert restored.reverse_spec == result.reverse_spec
    assert restored.error == result.error
    assert len(restored.provenance) == len(result.provenance)


# ---------------------------------------------------------------------------
# State machine enforcement
# ---------------------------------------------------------------------------

def test_invalid_state_transition_raises():
    inst = DataTransformationInstrument()
    result = DataTransformationResult(request_id="r", spec_id="s")
    # allowed transition
    inst._transition(result, TransformationState.SCHEMA_CHECKING)
    assert result.state == TransformationState.SCHEMA_CHECKING
    # illegal transition (cannot go back to CREATED)
    with pytest.raises(InvalidStateTransitionError):
        inst._transition(result, TransformationState.CREATED)
