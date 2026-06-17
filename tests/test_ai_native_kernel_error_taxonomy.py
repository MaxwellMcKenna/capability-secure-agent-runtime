"""Tests for kernel error taxonomy."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from agent_environment_lab.ai_native.kernel_error_taxonomy import (
    InvalidStateTransitionError,
    KernelError,
    KernelErrorCategory,
    KernelErrorEvent,
    KernelErrorStore,
    KernelErrorTaxonomy,
    MissingRequiredProofError,
    UnclassifiableError,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _roundtrip_json(err: KernelError) -> KernelError:
    return KernelError.from_json(err.to_json())


# ---------------------------------------------------------------------------
# Classification tests
# ---------------------------------------------------------------------------


def test_classify_authority_permission_error():
    exc = PermissionError("access denied")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.AUTHORITY


def test_classify_policy_custom():
    class PolicyViolationError(Exception):
        pass

    exc = PolicyViolationError("plan violates policy")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.POLICY


def test_classify_proof_custom():
    class VerificationError(Exception):
        pass

    exc = VerificationError("signature mismatch")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.PROOF


def test_classify_schema_custom():
    class SchemaError(Exception):
        pass

    exc = SchemaError("invalid field")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.SCHEMA


def test_classify_route_connection_error():
    exc = ConnectionError("unreachable")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.ROUTE


def test_classify_resource_memory_error():
    exc = MemoryError("system memory exhausted")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.RESOURCE


def test_classify_resource_custom():
    class ResourceExhaustedError(Exception):
        pass

    exc = ResourceExhaustedError("cpu quota exceeded")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.RESOURCE


def test_classify_instrument_custom():
    class InstrumentError(Exception):
        pass

    exc = InstrumentError("instrument not found")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.INSTRUMENT


def test_classify_oldworld_custom():
    class OldWorldError(Exception):
        pass

    exc = OldWorldError("sandbox violation")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.OLDWORLD_ADAPTER


def test_classify_via_message_heuristic_authority():
    exc = RuntimeError("permission denied: no capability grant")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.AUTHORITY


def test_classify_via_message_heuristic_policy():
    exc = RuntimeError("policy violation: deny all")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.POLICY


def test_classify_via_message_heuristic_proof():
    exc = RuntimeError("verify failed: signature invalid")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.PROOF


def test_classify_via_message_heuristic_schema():
    exc = RuntimeError("serialization error in schema")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.SCHEMA


def test_classify_via_message_heuristic_route():
    exc = RuntimeError("timeout connecting to peer")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.ROUTE


def test_classify_via_message_heuristic_resource():
    exc = RuntimeError("allocation exhausted")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.RESOURCE


def test_classify_via_message_heuristic_memory():
    exc = RuntimeError("causal memory corruption in ledger")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.MEMORY


def test_classify_via_message_heuristic_instrument():
    exc = RuntimeError("instrument forge failed")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.INSTRUMENT


def test_classify_via_message_heuristic_oldworld():
    exc = RuntimeError("command sandbox blocked execution")
    cat = KernelErrorTaxonomy.classify(exc)
    assert cat == KernelErrorCategory.OLDWORLD_ADAPTER


def test_classify_unclassifiable_raises():
    exc = RuntimeError("xyzzy")
    with pytest.raises(UnclassifiableError):
        KernelErrorTaxonomy.classify(exc)


def test_to_kernel_error_auto_classify():
    exc = PermissionError("not allowed")
    err = KernelErrorTaxonomy.to_kernel_error(exc, capability_id="cap-123")
    assert err.category == KernelErrorCategory.AUTHORITY
    assert err.capability_id == "cap-123"


def test_to_kernel_error_explicit_category():
    exc = RuntimeError("some random error")
    err = KernelErrorTaxonomy.to_kernel_error(
        exc, category=KernelErrorCategory.PROOF, proof_id="proof-abc"
    )
    assert err.category == KernelErrorCategory.PROOF
    assert err.proof_id == "proof-abc"


# ---------------------------------------------------------------------------
# KernelError validation
# ---------------------------------------------------------------------------


def test_authority_error_requires_capability():
    with pytest.raises(MissingRequiredProofError):
        KernelError(
            error_id="e1",
            category=KernelErrorCategory.AUTHORITY,
            message="no access",
        )


def test_proof_error_requires_proof():
    with pytest.raises(MissingRequiredProofError):
        KernelError(
            error_id="e2",
            category=KernelErrorCategory.PROOF,
            message="invalid proof",
        )


def test_authority_error_with_capability_ok():
    err = KernelError(
        error_id="e1",
        category=KernelErrorCategory.AUTHORITY,
        message="access denied",
        capability_id="cap-1",
    )
    assert err.category == KernelErrorCategory.AUTHORITY


def test_policy_error_no_required_fields_ok():
    err = KernelError(
        category=KernelErrorCategory.POLICY, message="deny all"
    )
    assert err.category == KernelErrorCategory.POLICY


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------


def test_valid_state_transitions():
    err = KernelError(
        category=KernelErrorCategory.POLICY, message="test"
    )
    assert err.state == "raised"
    err.transition_to("caught")
    assert err.state == "caught"
    err.transition_to("handled")
    assert err.state == "handled"
    err.transition_to("resolved")
    assert err.state == "resolved"


def test_invalid_transition():
    err = KernelError(
        category=KernelErrorCategory.POLICY, message="test"
    )
    with pytest.raises(InvalidStateTransitionError):
        err.transition_to("resolved")  # cannot go directly from raised to resolved


def test_no_transition_from_resolved():
    err = KernelError(
        category=KernelErrorCategory.POLICY, message="test"
    )
    err.transition_to("caught")
    err.transition_to("handled")
    err.transition_to("resolved")
    with pytest.raises(InvalidStateTransitionError):
        err.transition_to("escalated")


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_kernel_error_json_roundtrip():
    err = KernelError(
        category=KernelErrorCategory.RESOURCE,
        message="out of memory",
        capability_id="cap-x",
        details={"limit": 100},
        state="raised",
    )
    err2 = _roundtrip_json(err)
    assert err2.error_id == err.error_id
    assert err2.category == err.category
    assert err2.message == err.message
    assert err2.capability_id == err.capability_id
    assert err2.details == err.details
    assert err2.state == err.state


def test_kernel_error_json_invalid():
    with pytest.raises(Exception):  # should wrap error
        KernelError.from_json("not json")


# ---------------------------------------------------------------------------
# KernelErrorStore persistence
# ---------------------------------------------------------------------------


def test_store_record_and_transition(tmp_path: Path):
    db = tmp_path / "errors.db"
    store = KernelErrorStore(str(db))

    err = KernelError(
        category=KernelErrorCategory.AUTHORITY,
        message="access denied",
        capability_id="cap-1",
    )
    store.record(err)

    fetched = store.get(err.error_id)
    assert fetched is not None
    assert fetched.category == KernelErrorCategory.AUTHORITY
    assert fetched.capability_id == "cap-1"
    assert fetched.state == "raised"

    store.transition(err.error_id, "caught", reason="caught by handler")
    fetched2 = store.get(err.error_id)
    assert fetched2.state == "caught"

    events = store.error_events(err.error_id)
    assert len(events) == 1
    assert events[0].from_state == "raised"
    assert events[0].to_state == "caught"
    assert events[0].reason == "caught by handler"

    # List by category
    results = store.list_errors(category=KernelErrorCategory.AUTHORITY)
    assert len(results) == 1
    assert results[0].error_id == err.error_id

    store.close()


def test_store_list_by_state(tmp_path: Path):
    db = tmp_path / "errors.db"
    store = KernelErrorStore(str(db))

    e1 = KernelError(category=KernelErrorCategory.POLICY, message="p1")
    store.record(e1)
    e2 = KernelError(category=KernelErrorCategory.ROUTE, message="r1")
    store.record(e2)

    store.transition(e1.error_id, "caught")
    raised = store.list_errors(state="raised")
    caught = store.list_errors(state="caught")
    assert len(raised) == 1
    assert len(caught) == 1

    store.close()


def test_store_unknown_error_id_transition(tmp_path: Path):
    db = tmp_path / "errors.db"
    store = KernelErrorStore(str(db))
    with pytest.raises(KeyError):
        store.transition("no-such-id", "caught")
    store.close()


# ---------------------------------------------------------------------------
# Edge case: empty message auto-classification
# ---------------------------------------------------------------------------


def test_to_kernel_error_empty_message_fallsback():
    exc = RuntimeError("")
    with pytest.raises(UnclassifiableError):
        KernelErrorTaxonomy.classify(exc)


def test_to_kernel_error_with_context_override():
    exc = RuntimeError("some message")
    err = KernelErrorTaxonomy.to_kernel_error(
        exc,
        category=KernelErrorCategory.MEMORY,  # override any auto
        proof_id="p1",
    )
    assert err.category == KernelErrorCategory.MEMORY
    # proof required only for PROOF category, so no error
    assert err.proof_id == "p1"


def test_to_kernel_error_enforces_authority_fields():
    exc = PermissionError("no access")
    with pytest.raises(MissingRequiredProofError):
        KernelErrorTaxonomy.to_kernel_error(exc)  # auto-classifies to AUTHORITY but no capability_id
