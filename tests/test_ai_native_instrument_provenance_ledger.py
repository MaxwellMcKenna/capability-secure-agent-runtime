"""
Tests for the instrument provenance ledger.
"""

import json
import pytest

from agent_environment_lab.ai_native.instrument_provenance_ledger import (
    InstrumentProvenanceLedger,
    ProvenanceRecord,
    VerificationResult,
    ProvenanceRecordError,
    InvalidStateTransitionError,
    InvalidProvenanceDataError,
    ProvenanceRecordNotFoundError,
)
from agent_environment_lab.ai_native.object_ref import make_object_ref


@pytest.fixture
def ledger():
    """Provide an in-memory provenance ledger."""
    return InstrumentProvenanceLedger(":memory:")


@pytest.fixture
def sample_input():
    return {"text": "hello", "action": "echo"}


@pytest.fixture
def sample_output():
    return {"echo": "hello", "length": 5}


@pytest.fixture
def valid_authority_ref():
    return make_object_ref("principal", "test-authority")


@pytest.fixture
def valid_policy_ref():
    return make_object_ref("constraint", "test-policy")


class TestProvenanceRecord:
    def test_creation_defaults(self):
        rec = ProvenanceRecord(
            record_id="rec-1", instrument_id="inst-1", source="file", version="1.0",
            input_hash="abc", output_hash="def"
        )
        assert rec.record_id == "rec-1"
        assert rec.state == "created"

    def test_invalid_initial_state_raises(self):
        with pytest.raises(InvalidProvenanceDataError) as exc:
            ProvenanceRecord(record_id="rec-1", instrument_id="i", state="invalid")
        assert "Invalid initial state" in str(exc.value)

    def test_valid_transition(self):
        rec = ProvenanceRecord(record_id="rec-1", instrument_id="i")
        rec.transition_to("verified")
        assert rec.state == "verified"

    def test_invalid_transition_raises(self):
        rec = ProvenanceRecord(record_id="rec-1", instrument_id="i")
        rec.transition_to("verified")
        with pytest.raises(InvalidStateTransitionError) as exc:
            rec.transition_to("disputed")
        assert "Cannot transition" in str(exc.value)

    def test_serialization(self):
        rec = ProvenanceRecord(
            record_id="rec-1",
            instrument_id="inst-echo",
            source="forge",
            version="0.1.0",
            input_hash="aa",
            output_hash="bb",
            verifier_evidence={"v1": {"passed": True}},
            policy_ref="ai://constraint/pol",
            cost=0.02,
            authority_ref="ai://principal/auth",
            state="created",
            metadata={"note": "test"},
        )
        data = rec.to_dict()
        rec2 = ProvenanceRecord.from_dict(data)
        assert rec2.record_id == rec.record_id
        assert rec2.verifier_evidence == {"v1": {"passed": True}}


class TestInstrumentProvenanceLedger:
    def test_record_and_get(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec = ledger.record(
            instrument_id="inst-echo",
            input_data=sample_input,
            output_data=sample_output,
            source="reference-pack",
            version="1.0.0",
            verifier_evidence={"echo-verifier": {"passed": True, "confidence": 1.0}},
            policy_ref=valid_policy_ref,
            cost=0.0,
            authority_ref=valid_authority_ref,
        )
        fetched = ledger.get(rec.record_id)
        assert fetched.instrument_id == "inst-echo"
        assert fetched.input_hash == rec.input_hash
        assert fetched.output_hash == rec.output_hash
        assert fetched.state == "created"

    def test_record_rejects_invalid_authority_ref(self, ledger, sample_input, sample_output):
        with pytest.raises(InvalidProvenanceDataError) as exc:
            ledger.record(
                instrument_id="inst", input_data=sample_input, output_data=sample_output,
                authority_ref="invalid"
            )
        assert "authority_ref must be a valid object reference" in str(exc.value)

    def test_record_rejects_invalid_policy_ref(self, ledger, sample_input, sample_output):
        with pytest.raises(InvalidProvenanceDataError) as exc:
            ledger.record(
                instrument_id="inst", input_data=sample_input, output_data=sample_output,
                policy_ref="invalid"
            )
        assert "policy_ref must be a valid object reference" in str(exc.value)

    def test_list_records(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec1 = ledger.record(
            instrument_id="inst-1", input_data=sample_input, output_data=sample_output,
            authority_ref=valid_authority_ref, policy_ref=valid_policy_ref,
        )
        rec2 = ledger.record(
            instrument_id="inst-2", input_data=sample_input, output_data=sample_output,
            authority_ref=valid_authority_ref, policy_ref=valid_policy_ref,
        )
        all_records = ledger.list_records()
        assert len(all_records) == 2
        # Filter by instrument_id
        by_id = ledger.list_records(instrument_id="inst-1")
        assert len(by_id) == 1
        assert by_id[0].instrument_id == "inst-1"

    def test_list_by_state(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec = ledger.record(
            instrument_id="inst", input_data=sample_input, output_data=sample_output,
            authority_ref=valid_authority_ref, policy_ref=valid_policy_ref,
        )
        # Initially in "created"
        assert len(ledger.list_records(state="created")) == 1
        assert len(ledger.list_records(state="verified")) == 0

        # Verify to change state
        result = ledger.verify(rec.record_id, sample_input, sample_output)
        assert result.passed
        assert len(ledger.list_records(state="verified")) == 1

    def test_get_raises_not_found(self, ledger):
        with pytest.raises(ProvenanceRecordNotFoundError):
            ledger.get("nonexistent")

    def test_verify_pass_and_state_transition(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec = ledger.record(
            instrument_id="inst", input_data=sample_input, output_data=sample_output,
            verifier_evidence={},
            authority_ref=valid_authority_ref, policy_ref=valid_policy_ref,
        )
        result = ledger.verify(rec.record_id, sample_input, sample_output)
        assert result.passed is True
        assert result.reason == "All checks passed"
        # State should have transitioned to verified
        updated = ledger.get(rec.record_id)
        assert updated.state == "verified"

    def test_verify_hash_mismatch_fails(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec = ledger.record(
            instrument_id="inst", input_data=sample_input, output_data=sample_output,
            authority_ref=valid_authority_ref, policy_ref=valid_policy_ref,
        )
        # Tampered input
        tampered_input = {"text": "goodbye"}
        result = ledger.verify(rec.record_id, tampered_input, sample_output)
        assert result.passed is False
        assert "hash mismatch" in result.reason
        updated = ledger.get(rec.record_id)
        assert updated.state == "disputed"

    def test_verify_evidence_failure(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec = ledger.record(
            instrument_id="inst", input_data=sample_input, output_data=sample_output,
            verifier_evidence={"v1": {"passed": False}},
            authority_ref=valid_authority_ref, policy_ref=valid_policy_ref,
        )
        result = ledger.verify(rec.record_id, sample_input, sample_output)
        assert result.passed is False
        assert "Verifier evidence failed" in result.reason
        updated = ledger.get(rec.record_id)
        assert updated.state == "disputed"

    def test_verify_already_verified_noop(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec = ledger.record(
            instrument_id="inst", input_data=sample_input, output_data=sample_output,
            authority_ref=valid_authority_ref, policy_ref=valid_policy_ref,
        )
        # First verification
        ledger.verify(rec.record_id, sample_input, sample_output)
        # Second verification (should be no-op)
        result = ledger.verify(rec.record_id, sample_input, sample_output)
        assert result.passed is True
        assert "already in state 'verified'" in result.reason

    def test_verify_already_disputed_noop(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec = ledger.record(
            instrument_id="inst", input_data=sample_input, output_data=sample_output,
            authority_ref=valid_authority_ref, policy_ref=valid_policy_ref,
        )
        # First verification with bad data to make it disputed
        ledger.verify(rec.record_id, {"x": "y"}, sample_output)
        result = ledger.verify(rec.record_id, sample_input, sample_output)
        assert result.passed is False
        assert "already in state 'disputed'" in result.reason
        assert result.record_id == rec.record_id

    def test_record_with_empty_verifier_evidence(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec = ledger.record(
            instrument_id="inst", input_data=sample_input, output_data=sample_output,
            verifier_evidence={},
            authority_ref=valid_authority_ref, policy_ref=valid_policy_ref,
        )
        assert rec.verifier_evidence == {}
        result = ledger.verify(rec.record_id, sample_input, sample_output)
        assert result.passed

    def test_serialization_roundtrip(self, ledger, sample_input, sample_output, valid_authority_ref, valid_policy_ref):
        rec = ledger.record(
            instrument_id="inst", input_data=sample_input, output_data=sample_output,
            source="repo", version="1.2.3",
            verifier_evidence={"v1": {"passed": True}},
            policy_ref=valid_policy_ref,
            cost=0.05,
            authority_ref=valid_authority_ref,
        )
        rec_dict = rec.to_dict()
        rec2 = ProvenanceRecord.from_dict(rec_dict)
        assert rec2.record_id == rec.record_id
        assert rec2.verifier_evidence == {"v1": {"passed": True}}
        # Verify stored record matches
        stored = ledger.get(rec.record_id)
        assert stored.input_hash == rec.input_hash
        assert stored.output_hash == rec.output_hash
        assert stored.source == "repo"
        assert stored.version == "1.2.3"
        assert stored.policy_ref == valid_policy_ref
        assert stored.authority_ref == valid_authority_ref
        assert stored.cost == 0.05
