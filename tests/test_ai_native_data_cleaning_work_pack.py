"""Tests for data_cleaning_work_pack module."""

from __future__ import annotations

import json
import time
import pytest
from typing import Any, Dict, List

from agent_environment_lab.ai_native.data_cleaning_work_pack import (
    DataCleaningWorkPack,
    CleaningPipelineRecord,
    PipelineState as PS,
    CleaningOperation,
    create_operation,
    infer_schema,
    validate_rows_against_schema,
    DataCleaningWorkPackError,
    InvalidStateError,
    AuthorityDeniedError,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore
from agent_environment_lab.ai_native.proof_model import ProofState

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_data() -> List[Dict[str, Any]]:
    return [
        {"name": " Alice ", "age": "30", "city": "NYC"},
        {"name": "Bob", "age": "25", "city": None},
        {"name": "  Charlie  ", "age": "35", "city": "LA"},
    ]


@pytest.fixture
def wallet() -> CapabilityWallet:
    return CapabilityWallet(db_path=":memory:")


@pytest.fixture
def active_grant_id(wallet: CapabilityWallet) -> str:
    """Create a grant that allows all data_cleaning actions."""
    grant = wallet.create_grant(
        issuer="test_admin",
        holder="test_actor",
        action="data_cleaning.*",
        caveats={},
        metadata={"intent_id": "test_intent"},
    )
    return grant.grant_id


@pytest.fixture
def invalid_grant_id(wallet: CapabilityWallet) -> str:
    """Create a grant that allows nothing."""
    grant = wallet.create_grant(
        issuer="test_admin",
        holder="test_actor",
        action="none",
        caveats={},
        metadata={},
    )
    return grant.grant_id


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def verifier_mesh() -> VerifierMesh:
    return VerifierMesh(db_path=":memory:")


@pytest.fixture
def attestation_store() -> VerifierAttestationStore:
    return VerifierAttestationStore(db_path=":memory:")


@pytest.fixture
def work_pack(
    ledger: CausalLedger,
    wallet: CapabilityWallet,
    verifier_mesh: VerifierMesh,
    attestation_store: VerifierAttestationStore,
) -> DataCleaningWorkPack:
    return DataCleaningWorkPack(
        ledger=ledger,
        wallet=wallet,
        verifier_mesh=verifier_mesh,
        attestation_store=attestation_store,
        attestation_secret=b"test_secret_key_32_bytes_long",
    )


# ---------------------------------------------------------------------------
# Schema inference tests
# ---------------------------------------------------------------------------


def test_infer_schema(sample_data):
    schema = infer_schema(sample_data)
    assert schema["name"] == "str"
    assert schema["age"] == "str"  # all strings because original data is str
    assert schema["city"] == "str"


def test_infer_schema_numeric():
    data = [{"id": 1}, {"id": 2.5}]
    schema = infer_schema(data)
    # int first then float -> schema should be float? But our code sets "str" on conflict.
    # Actually first row sets "int", second row "float" -> promotes to str.
    assert schema["id"] == "str"


def test_validate_rows_against_schema_pass(sample_data):
    schema = {"name": "str", "age": "str", "city": "str"}
    passed, errors = validate_rows_against_schema(sample_data, schema)
    assert passed
    assert len(errors) == 0


def test_validate_rows_against_schema_fail_type(sample_data):
    schema = {"name": "int"}
    passed, errors = validate_rows_against_schema(sample_data, schema)
    assert not passed
    assert any("name" in err for err in errors)


# ---------------------------------------------------------------------------
# Operation tests
# ---------------------------------------------------------------------------


def test_trim_whitespace(sample_data):
    op = create_operation("trim_whitespace", {"fields": ["name"]})
    result = op.apply(sample_data)
    assert result[0]["name"] == "Alice"
    assert result[2]["name"] == "Charlie"
    assert result[1]["name"] == "Bob"


def test_remove_duplicates():
    data = [{"id": 1, "val": "a"}, {"id": 1, "val": "b"}, {"id": 2, "val": "c"}]
    op = create_operation("remove_duplicates", {"key": "id"})
    result = op.apply(data)
    assert len(result) == 2
    assert result[0]["id"] == 1
    assert result[1]["id"] == 2


def test_fill_missing(sample_data):
    op = create_operation("fill_missing", {"value": "Unknown", "fields": ["city"]})
    result = op.apply(sample_data)
    assert result[1]["city"] == "Unknown"


# ---------------------------------------------------------------------------
# Pipeline workflow tests
# ---------------------------------------------------------------------------


def test_pipeline_happy_path(
    work_pack: DataCleaningWorkPack,
    active_grant_id: str,
    sample_data: List[Dict[str, Any]],
):
    # Create pipeline
    record = work_pack.create_pipeline(
        intent_id="intent_1",
        actor_id="actor_1",
        grant_id=active_grant_id,
        data=sample_data,
    )
    assert record.state == PS.CREATED.value

    # Infer schema
    schema = work_pack.infer_schema(record)
    assert record.state == PS.SCHEMA_INFERRED.value
    assert schema["name"] == "str"

    # Add operation
    work_pack.add_operation(record, create_operation("trim_whitespace", {"fields": ["name"]}))
    assert len(record.operations) == 1

    # Execute
    work_pack.execute(record)
    assert record.state == PS.EXECUTING.value
    assert record.data[0]["name"] == "Alice"

    # Validate
    passed, errors, _ = work_pack.validate(record)
    assert passed is True
    assert record.state == PS.COMPLETED.value

    # Produce proof
    proof, attestation = work_pack.produce_proof(record)
    assert proof.state == ProofState.PASSED.value
    assert attestation is not None
    assert attestation.passed


def test_rollback(
    work_pack: DataCleaningWorkPack,
    active_grant_id: str,
    sample_data: List[Dict[str, Any]],
):
    record = work_pack.create_pipeline(
        intent_id="intent_2",
        actor_id="actor_2",
        grant_id=active_grant_id,
        data=sample_data,
    )
    work_pack.infer_schema(record)
    # Trim whitespace is irreversible, so it creates a backup
    work_pack.add_operation(record, create_operation("trim_whitespace", {"fields": ["name"]}))
    work_pack.execute(record)
    assert record.data[0]["name"] == "Alice"
    work_pack.validate(record)
    assert record.state == PS.COMPLETED.value

    # Rollback
    rolled = work_pack.rollback(record)
    assert rolled.state == PS.ROLLED_BACK.value
    # Data should be restored to before trim operation (original)
    assert rolled.data[0]["name"] == " Alice "


def test_authority_denied(
    work_pack: DataCleaningWorkPack,
    invalid_grant_id: str,
    sample_data: List[Dict[str, Any]],
):
    with pytest.raises(AuthorityDeniedError):
        work_pack.create_pipeline(
            intent_id="intent_3",
            actor_id="actor_3",
            grant_id=invalid_grant_id,
            data=sample_data,
        )


def test_invalid_state_transition(
    work_pack: DataCleaningWorkPack,
    active_grant_id: str,
    sample_data: List[Dict[str, Any]],
):
    record = work_pack.create_pipeline(
        intent_id="intent_4",
        actor_id="actor_4",
        grant_id=active_grant_id,
        data=sample_data,
    )
    # Try to execute without inferring schema
    with pytest.raises(InvalidStateError):
        work_pack.execute(record)


def test_serialization_roundtrip(sample_data: List[Dict[str, Any]]):
    record = CleaningPipelineRecord(
        intent_id="i1",
        actor_id="a1",
        grant_id="g1",
        data=sample_data,
    )
    d = record.to_dict()
    restored = CleaningPipelineRecord(**{k: v for k, v in d.items() if k != "backup_stack_length"})
    # Manually re-assign data
    restored.data = d["data"]
    restored.original_data = d["original_data"]
    # Check equality of fields
    assert restored.intent_id == record.intent_id
    assert restored.data == record.data
