"""
Tests for teleport_conflict_policy module.
"""
import json
import pytest

from agent_environment_lab.ai_native.teleport_conflict_policy import (
    TeleportConflict,
    ResolutionDecision,
    ResolutionState,
    ResolutionStrategy,
    TeleportConflictResolver,
    ConflictResolutionError,
    InsufficientAuthorityError,
    create_conflict,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_simple_conflict():
    return create_conflict(
        capsule_id="capsule-1",
        existing_version="v1",
        incoming_version="v2",
        existing_data={"a": 1, "b": 2},
        incoming_data={"b": 3, "c": 4},
        metadata={"strategy": "last_writer_wins"},
    )


# ---------------------------------------------------------------------------
# Success cases
# ---------------------------------------------------------------------------

def test_resolve_last_writer_wins():
    resolver = TeleportConflictResolver()
    conflict = make_simple_conflict()
    decision = resolver.resolve(conflict)
    assert decision.outcome == ResolutionState.RESOLVED.value
    assert decision.strategy == ResolutionStrategy.LAST_WRITER_WINS.value
    assert decision.resolved_data == conflict.incoming_data
    assert decision.capability_check_passed


def test_resolve_merge():
    resolver = TeleportConflictResolver()
    conflict = create_conflict(
        capsule_id="c1",
        existing_version="v1",
        incoming_version="v2",
        existing_data={"a": 1},
        incoming_data={"b": 2},
        metadata={"strategy": "merge"},
    )
    decision = resolver.resolve(conflict)
    assert decision.outcome == ResolutionState.RESOLVED.value
    assert decision.strategy == ResolutionStrategy.MERGE.value
    assert decision.resolved_data == {"a": 1, "b": 2}


def test_resolve_deny_if_conflict():
    resolver = TeleportConflictResolver()
    conflict = create_conflict(
        capsule_id="c1",
        existing_version="v1",
        incoming_version="v2",
        existing_data={"a": 1},
        incoming_data={"a": 2},
        metadata={"strategy": "deny_if_conflict"},
    )
    decision = resolver.resolve(conflict)
    assert decision.outcome == ResolutionState.REJECTED.value
    assert decision.strategy == ResolutionStrategy.DENY_IF_CONFLICT.value


def test_resolve_with_capability_check_success():
    def cap_check(actor, action, ctx):
        return True
    resolver = TeleportConflictResolver(capability_checker=cap_check)
    conflict = make_simple_conflict()
    decision = resolver.resolve(conflict, required_capabilities=["capsule:resolve"])
    assert decision.outcome == ResolutionState.RESOLVED.value


def test_resolve_with_verifier_success():
    def verifier(vid, data):
        return True
    resolver = TeleportConflictResolver(verifier_runner=verifier)
    conflict = make_simple_conflict()
    decision = resolver.resolve(conflict, required_verifiers=["v1"])
    assert decision.outcome == ResolutionState.RESOLVED.value


# ---------------------------------------------------------------------------
# Denial / failure cases
# ---------------------------------------------------------------------------

def test_insufficient_authority_missing_capability():
    def cap_check(actor, action, ctx):
        return False
    resolver = TeleportConflictResolver(capability_checker=cap_check)
    conflict = make_simple_conflict()
    with pytest.raises(InsufficientAuthorityError):
        resolver.resolve(conflict, required_capabilities=["capsule:resolve"])


def test_insufficient_authority_verifier_fails():
    def verifier(vid, data):
        return False
    resolver = TeleportConflictResolver(verifier_runner=verifier)
    conflict = make_simple_conflict()
    with pytest.raises(InsufficientAuthorityError):
        resolver.resolve(conflict, required_verifiers=["v2"])


def test_human_approval_required_denied():
    def approve():
        return False
    resolver = TeleportConflictResolver(human_approval_provider=approve)
    conflict = create_conflict(
        capsule_id="c1",
        existing_version="v1",
        incoming_version="v2",
        existing_data={"a": 1},
        incoming_data={"a": 2},
        metadata={"strategy": "require_human_approval"},
    )
    decision = resolver.resolve(conflict)
    assert decision.outcome == ResolutionState.REJECTED.value
    assert not decision.human_approval_granted


def test_human_approval_granted_succeeds():
    def approve():
        return True
    resolver = TeleportConflictResolver(human_approval_provider=approve)
    conflict = create_conflict(
        capsule_id="c1",
        existing_version="v1",
        incoming_version="v2",
        existing_data={"a": 1},
        incoming_data={"a": 2},
        metadata={"strategy": "require_human_approval"},
    )
    decision = resolver.resolve(conflict)
    assert decision.outcome == ResolutionState.RESOLVED.value
    assert decision.human_approval_granted


def test_custom_resolution_fn_overrides_metadata():
    def custom_fn(conflict, ctx):
        return ResolutionDecision(
            conflict_id=conflict.conflict_id,
            strategy="custom",
            outcome=ResolutionState.RESOLVED.value,
            reason="custom handled",
            resolved_data={"merged": True},
        )
    resolver = TeleportConflictResolver(resolution_fn=custom_fn)
    conflict = make_simple_conflict()  # metadata says last_writer_wins, but custom fn wins
    decision = resolver.resolve(conflict)
    assert decision.strategy == "custom"
    assert decision.resolved_data == {"merged": True}


# ---------------------------------------------------------------------------
# Serialization roundtrip
# ---------------------------------------------------------------------------

def test_conflict_to_dict_roundtrip():
    conflict = make_simple_conflict()
    as_dict = {
        "conflict_id": conflict.conflict_id,
        "capsule_id": conflict.capsule_id,
        "memory_ids": conflict.memory_ids,
        "proof_ids": conflict.proof_ids,
        "artifact_keys": conflict.artifact_keys,
        "existing_version": conflict.existing_version,
        "incoming_version": conflict.incoming_version,
        "existing_data": conflict.existing_data,
        "incoming_data": conflict.incoming_data,
        "detected_at": conflict.detected_at,
        "metadata": conflict.metadata,
    }
    recreated = TeleportConflict(**as_dict)
    assert recreated == conflict


def test_resolver_history_serialization():
    resolver = TeleportConflictResolver()
    conflict = make_simple_conflict()
    resolver.resolve(conflict)
    d = resolver.to_dict()
    assert len(d["records"]) == 1
    rec = d["records"][0]
    assert rec["conflict_id"] == conflict.conflict_id
    # Rehydrate
    resolver2 = TeleportConflictResolver.from_dict(d)
    assert len(resolver2.history()) == 1
    rdec = resolver2.history()[0].decision
    assert rdec.conflict_id == conflict.conflict_id
    assert rdec.strategy == ResolutionStrategy.LAST_WRITER_WINS.value


# ---------------------------------------------------------------------------
# Edge case: no incoming data (empty handoff)
# ---------------------------------------------------------------------------

def test_empty_incoming_still_resolves():
    resolver = TeleportConflictResolver()
    conflict = create_conflict(
        capsule_id="c1",
        existing_version="v1",
        incoming_version="v1",
        existing_data={"a": 1},
        incoming_data={},
        metadata={"strategy": "last_writer_wins"},
    )
    decision = resolver.resolve(conflict)
    # Incoming is empty, but last_writer_wins chooses incoming; resolved_data is empty dict
    assert decision.resolved_data == {}
