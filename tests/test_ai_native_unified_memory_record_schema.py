"""Tests for the unified memory record schema."""

import copy
import json
import pytest

from agent_environment_lab.ai_native.unified_memory_record_schema import (
    RecordType,
    RecordState,
    MemoryProvenance,
    TransitionAuthorization,
    UnifiedMemoryRecord,
    UnifiedMemoryRecordError,
    InvalidTransitionError,
    AuthorizationError,
    ValidationError,
    create_memory_record,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_provenance(source="test"):
    return MemoryProvenance(
        source=source,
        event_id="evt-1",
        actor_id="actor-1",
        authority_ref="auth-1",
    )


# ---------------------------------------------------------------------------
# Basic creation
# ---------------------------------------------------------------------------

def test_create_default():
    rec = UnifiedMemoryRecord()
    assert rec.record_id != ""
    assert rec.record_type == RecordType.MEMORY
    assert rec.state == RecordState.PENDING
    assert rec.confidence == 0.0
    assert rec.content == {}
    assert rec.provenance.source == "unknown"


def test_create_factory():
    rec = create_memory_record(
        RecordType.MEMORY,
        content={"key": "val"},
        source="cli",
        actor_id="alice",
        authority_ref="root",
        confidence=0.95,
    )
    assert rec.record_type == RecordType.MEMORY
    assert rec.content == {"key": "val"}
    assert rec.provenance.source == "cli"
    assert rec.provenance.actor_id == "alice"
    assert rec.provenance.authority_ref == "root"
    assert rec.confidence == 0.95
    assert rec.state == RecordState.PENDING


def test_confidence_bounds():
    # Should be OK
    UnifiedMemoryRecord(confidence=0.0)
    UnifiedMemoryRecord(confidence=1.0)
    UnifiedMemoryRecord(confidence=0.5)

    with pytest.raises(ValidationError):
        UnifiedMemoryRecord(confidence=-0.1)
    with pytest.raises(ValidationError):
        UnifiedMemoryRecord(confidence=1.1)


# ---------------------------------------------------------------------------
# State machine – valid transitions
# ---------------------------------------------------------------------------

def test_pending_to_verified():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(authority_ref="root")
    rec.transition_to(RecordState.VERIFIED, auth=auth)
    assert rec.state == RecordState.VERIFIED


def test_verified_to_active():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(authority_ref="root")
    rec.transition_to(RecordState.VERIFIED, auth=auth)
    rec.transition_to(RecordState.ACTIVE)  # ACTIVE does not need auth unless superseded from ->active? Wait, config: only PENDING->ACTIVE? Let's check. Actually config: from VERIFIED to ACTIVE is allowed and not in _ALWAYS_AUTH_TRANSITIONS? We'll check: In code we have _ALWAYS_AUTH_TRANSITIONS only for certain pairs; VERIFIED->ACTIVE not there, so should not require auth. But we'll have a test with auth for safety.
    assert rec.state == RecordState.ACTIVE

# Actually verify that VERIFIED->ACTIVE does not require auth: we'll test without auth
def test_verified_to_active_no_auth():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(authority_ref="root")
    rec.transition_to(RecordState.VERIFIED, auth=auth)
    # transition to ACTIVE should succeed without auth
    rec.transition_to(RecordState.ACTIVE)
    assert rec.state == RecordState.ACTIVE


def test_active_to_superseded():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(authority_ref="root")
    rec.transition_to(RecordState.VERIFIED, auth=auth)
    rec.transition_to(RecordState.ACTIVE)
    # ACTIVE -> SUPERSEDED needs auth? Check: in _ALWAYS_AUTH_TRANSITIONS we added SUPERSEDED if from_state in ...? Actually we added unconditional for SUPERSEDED: we added a block "if _to in {RecordState.SUPERSEDED}: _ALWAYS_AUTH_TRANSITIONS.add((_from, _to))" for all sources. So yes, ACTIVE -> SUPERSEDED requires auth.
    rec.transition_to(RecordState.SUPERSEDED, auth=auth)
    assert rec.state == RecordState.SUPERSEDED


def test_superseded_can_return_to_pending_with_auth():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(authority_ref="root")
    rec.transition_to(RecordState.VERIFIED, auth=auth)
    rec.transition_to(RecordState.ACTIVE)
    rec.transition_to(RecordState.SUPERSEDED, auth=auth)
    rec.transition_to(RecordState.PENDING, auth=auth)  # this should work
    assert rec.state == RecordState.PENDING


# ---------------------------------------------------------------------------
# State machine – invalid transitions
# ---------------------------------------------------------------------------

def test_invalid_transition():
    rec = create_memory_record(RecordType.MEMORY, {})
    with pytest.raises(InvalidTransitionError):
        rec.transition_to(RecordState.SUPERSEDED)  # from PENDING to SUPERSEDED not allowed


def test_invalid_from_active():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(authority_ref="root")
    rec.transition_to(RecordState.VERIFIED, auth=auth)
    rec.transition_to(RecordState.ACTIVE)
    with pytest.raises(InvalidTransitionError):
        rec.transition_to(RecordState.PENDING)  # not allowed from ACTIVE


# ---------------------------------------------------------------------------
# Authorization required for sensitive transitions
# ---------------------------------------------------------------------------

def test_verified_to_active_no_auth_but_needed():  # This one actually does not need auth based on our config, but we'll test a case where auth is required: PENDING->VERIFIED needs auth, so missing auth should raise.
    rec = create_memory_record(RecordType.MEMORY, {})
    with pytest.raises(AuthorizationError):
        rec.transition_to(RecordState.VERIFIED)  # no auth


def test_pending_to_verified_with_auth_but_bad_token():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(
        authority_ref="root",
        capability_token="not-ai-ref",  # should fail because not starting with ai://
    )
    with pytest.raises(AuthorizationError):
        rec.transition_to(RecordState.VERIFIED, auth=auth)


def test_pending_to_verified_auth_with_good_token():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(
        authority_ref="root",
        capability_token="ai://capability/token",
    )
    rec.transition_to(RecordState.VERIFIED, auth=auth)
    assert rec.state == RecordState.VERIFIED


def test_rejected_to_pending_requires_auth():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(authority_ref="root")
    rec.transition_to(RecordState.REJECTED, auth=auth)
    # REJECTED -> PENDING needs auth
    with pytest.raises(AuthorizationError):
        rec.transition_to(RecordState.PENDING)
    rec.transition_to(RecordState.PENDING, auth=auth)
    assert rec.state == RecordState.PENDING


# ---------------------------------------------------------------------------
# Serialization / deserialization
# ---------------------------------------------------------------------------

def test_roundtrip():
    rec = create_memory_record(
        RecordType.PREFERENCE,
        content={"theme": "dark"},
        source="user",
        actor_id="alice",
        authority_ref="root",
        confidence=0.8,
        metadata={"ttl": 3600},
    )
    rec.transition_to(RecordState.VERIFIED, auth=TransitionAuthorization(authority_ref="root"))
    rec.transition_to(RecordState.ACTIVE)

    d = rec.to_dict()
    assert d["record_type"] == "preference"
    assert d["content"] == {"theme": "dark"}
    assert d["state"] == "active"

    restored = UnifiedMemoryRecord.from_dict(d)
    assert restored.record_id == rec.record_id
    assert restored.record_type == rec.record_type
    assert restored.content == rec.content
    assert restored.provenance == rec.provenance
    assert restored.confidence == rec.confidence
    assert restored.state == rec.state
    assert restored.policy_refs == rec.policy_refs
    assert restored.created_at == rec.created_at
    assert restored.updated_at == rec.updated_at


def test_serialization_json():
    rec = create_memory_record(RecordType.MEMORY, {"key": 42})
    d = rec.to_dict()
    json_str = json.dumps(d, sort_keys=True, default=str)
    d2 = json.loads(json_str)
    restored = UnifiedMemoryRecord.from_dict(d2)
    assert restored.record_id == rec.record_id


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_missing_authority_ref_in_auth():
    rec = create_memory_record(RecordType.MEMORY, {})
    auth = TransitionAuthorization(authority_ref="")  # empty
    with pytest.raises(AuthorizationError, match="non-empty authority_ref"):
        rec.transition_to(RecordState.VERIFIED, auth=auth)


def test_same_state_transition_is_invalid():
    rec = create_memory_record(RecordType.MEMORY, {})
    with pytest.raises(InvalidTransitionError):
        rec.transition_to(RecordState.PENDING)


def test_metadata_preserved_through_roundtrip():
    meta = {"experiment": "alpha", "score": 0.99}
    rec = create_memory_record(RecordType.MEMORY, {}, metadata=meta)
    d = rec.to_dict()
    restored = UnifiedMemoryRecord.from_dict(d)
    assert restored.metadata == meta


def test_provenance_deepcopy():
    prov = MemoryProvenance(source="s", event_id="e", actor_id="a", authority_ref="ar")
    rec = UnifiedMemoryRecord(provenance=prov)
    d = rec.to_dict()
    restored = UnifiedMemoryRecord.from_dict(d)
    assert restored.provenance == prov


# ---------------------------------------------------------------------------
# All record types
# ---------------------------------------------------------------------------

def test_every_record_type():
    for rt in RecordType:
        rec = create_memory_record(rt, {})
        assert rec.record_type == rt
        d = rec.to_dict()
        restored = UnifiedMemoryRecord.from_dict(d)
        assert restored.record_type == rt


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def test_summary():
    rec = create_memory_record(RecordType.MEMORY, {})
    s = rec.summary()
    assert s["record_id"] == rec.record_id
    assert s["state"] == "pending"
    assert s["confidence"] == 1.0
