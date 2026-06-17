"""Tests for the partial result ledger module."""

import json
import pytest
from agent_environment_lab.ai_native.partial_result_ledger import (
    PartialResultLedger,
    PartialResultEntry,
    MissingProofError,
    InvalidStatusError,
    InvalidObjectRefError,
    DuplicateEntryError,
    EntryNotFoundError,
)

# A valid authority reference for tests
VALID_AUTHORITY_REF = "ai://intent/test-intent"


def test_record_and_retrieve():
    ledger = PartialResultLedger()
    entry = ledger.record(
        intent_id="intent-1",
        output={"final_result": "partial summary"},
        authority_ref=VALID_AUTHORITY_REF,
    )
    assert entry.status == "partial"
    assert entry.intent_id == "intent-1"

    retrieved = ledger.get(entry.entry_id)
    assert retrieved is not None
    assert retrieved.output == {"final_result": "partial summary"}
    assert retrieved.proof_refs == []
    assert retrieved.cost is None
    assert retrieved.open_risks == []

    # latest
    latest = ledger.get_latest("intent-1")
    assert latest.entry_id == entry.entry_id

    # by intent
    entries = ledger.get_by_intent("intent-1")
    assert len(entries) == 1
    assert entries[0].entry_id == entry.entry_id


def test_multiple_checkpoints():
    ledger = PartialResultLedger()
    e1 = ledger.record("intent-2", output={"step": 1}, cost=10.0, authority_ref=VALID_AUTHORITY_REF)
    e2 = ledger.record("intent-2", output={"step": 2}, cost=20.0, open_risks=["risk1"], authority_ref=VALID_AUTHORITY_REF)

    entries = ledger.get_by_intent("intent-2")
    assert len(entries) == 2
    assert entries[0].output["step"] == 1
    assert entries[1].output["step"] == 2
    assert entries[1].cost == 20.0
    assert entries[1].open_risks == ["risk1"]

    latest = ledger.get_latest("intent-2")
    assert latest.entry_id == e2.entry_id


def test_proof_required_for_final():
    ledger = PartialResultLedger()
    with pytest.raises(MissingProofError):
        ledger.record(
            intent_id="intent-3",
            output={"done": True},
            status="final",
            authority_ref=VALID_AUTHORITY_REF,
        )

    # Provide a proof ref, should succeed
    entry = ledger.record(
        intent_id="intent-3",
        output={"done": True},
        proof_refs=["ai://proof/proof1"],
        status="final",
        authority_ref=VALID_AUTHORITY_REF,
    )
    assert entry.status == "final"
    assert entry.proof_refs == ["ai://proof/proof1"]


def test_authority_ref_validation():
    ledger = PartialResultLedger()
    # Invalid ref should raise
    with pytest.raises(InvalidObjectRefError):
        ledger.record(
            intent_id="x",
            output={},
            authority_ref="not-a-ref",
        )
    # Empty authority is allowed (treated as no authority)
    entry = ledger.record(intent_id="x", output={})
    assert entry.authority_ref == ""


def test_invalid_status():
    ledger = PartialResultLedger()
    with pytest.raises(InvalidStatusError):
        ledger.record(
            intent_id="intent-4",
            output={},
            status="unknown",
            authority_ref=VALID_AUTHORITY_REF,
        )
    with pytest.raises(InvalidStatusError):
        PartialResultEntry(status="bad")


def test_serialization():
    original = PartialResultEntry(
        intent_id="intent-5",
        output={"result": 42},
        proof_refs=["ai://proof/p2"],
        cost=99.9,
        open_risks=["risk_a", "risk_b"],
        metadata={"env": "test"},
        authority_ref=VALID_AUTHORITY_REF,
    )
    data = original.to_dict()
    # Ensure JSON serializable
    json_str = json.dumps(data, default=str)
    recreated = PartialResultEntry.from_dict(data)
    assert recreated.entry_id == original.entry_id
    assert recreated.intent_id == original.intent_id
    assert recreated.status == original.status
    assert recreated.output == original.output
    assert recreated.proof_refs == original.proof_refs
    assert recreated.cost == original.cost
    assert recreated.open_risks == original.open_risks
    assert recreated.metadata == original.metadata
    assert recreated.authority_ref == original.authority_ref
    assert recreated.created_at == original.created_at


def test_update_status():
    ledger = PartialResultLedger()
    entry = ledger.record("intent-6", output={"partial": 1}, authority_ref=VALID_AUTHORITY_REF)
    assert entry.status == "partial"

    # Update to final requires proof_refs
    with pytest.raises(MissingProofError):
        ledger.update_status(entry.entry_id, "final")

    updated = ledger.update_status(entry.entry_id, "final", proof_refs=["ai://proof/proof1"])
    assert updated.status == "final"
    assert "ai://proof/proof1" in updated.proof_refs

    # Update to same status is no-op
    updated2 = ledger.update_status(entry.entry_id, "final")
    assert updated2.status == "final"


def test_get_not_found():
    ledger = PartialResultLedger()
    with pytest.raises(EntryNotFoundError):
        ledger.get("nonexistent-id")


def test_duplicate_entry_id():
    ledger = PartialResultLedger()
    entry = ledger.record("intent-7", output={}, authority_ref=VALID_AUTHORITY_REF)
    # Try to insert another entry with the same ID by monkey-patching _generate_id
    # We'll directly call the DB to simulate integrity error
    cur = ledger._conn.cursor()
    cur.execute(
        """INSERT INTO partial_results
           (entry_id, intent_id, status, output, proof_refs, cost, open_risks, metadata, authority_ref, created_at, updated_at)
           VALUES (?, ?, 'partial', '{}', '[]', NULL, '[]', '{}', '', ?, ?)""",
        (entry.entry_id, "intent-7", "2024-01-01T00:00:00Z", "2024-01-01T00:00:00Z"),
    )
    ledger._conn.commit()
    with pytest.raises(DuplicateEntryError):
        ledger.record("intent-7", output={}, authority_ref=VALID_AUTHORITY_REF)
