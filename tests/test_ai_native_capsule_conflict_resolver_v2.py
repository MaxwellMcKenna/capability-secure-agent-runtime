"""
Tests for CapsuleConflictResolver v2.
"""

import pytest
from datetime import datetime, timezone, timedelta
from agent_environment_lab.ai_native.capsule_conflict_resolver_v2 import (
    CapsuleConflictResolver,
    CapsuleEditConflict,
    MergePolicy,
    ConflictState,
    ConflictResolutionResult,
)
from agent_environment_lab.ai_native.state_capsule import StateCapsule
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


@pytest.fixture
def causal_ledger():
    ledger = CausalLedger(":memory:")
    return ledger


@pytest.fixture
def resolver(causal_ledger):
    return CapsuleConflictResolver(causal_ledger)


def _capsule(cid: str, updated_at: str = None) -> StateCapsule:
    if updated_at is None:
        updated_at = datetime.now(timezone.utc).isoformat()
    return StateCapsule(
        capsule_id=cid,
        owner="alice",
        title="test",
        created_at=datetime.now(timezone.utc).isoformat(),
        updated_at=updated_at,
    )


class TestCapsuleConflictResolver:
    def test_last_write_wins_local_newer(self, resolver):
        local = _capsule("c1", "2025-01-01T10:00:00Z")
        remote = _capsule("c1", "2025-01-01T09:00:00Z")
        conflict = CapsuleEditConflict(
            conflict_id="conf-1",
            capsule_id="c1",
            local_capsule=local,
            remote_capsule=remote,
            local_authority_ref="auth-local",
            remote_authority_ref="auth-remote",
        )
        result = resolver.resolve(conflict, MergePolicy.LAST_WRITE_WINS)
        assert result.state == ConflictState.RESOLVED
        assert result.merged_capsule.capsule_id == "c1"
        assert result.merged_capsule.updated_at == "2025-01-01T10:00:00Z"

    def test_last_write_wins_remote_newer(self, resolver):
        local = _capsule("c1", "2025-01-01T09:00:00Z")
        remote = _capsule("c1", "2025-01-01T10:00:00Z")
        conflict = CapsuleEditConflict(
            conflict_id="conf-2",
            capsule_id="c1",
            local_capsule=local,
            remote_capsule=remote,
            local_authority_ref="auth-local",
            remote_authority_ref="auth-remote",
        )
        result = resolver.resolve(conflict, MergePolicy.LAST_WRITE_WINS)
        assert result.state == ConflictState.RESOLVED
        assert result.merged_capsule.updated_at == "2025-01-01T10:00:00Z"

    def test_human_approval_required(self, resolver):
        local = _capsule("c1")
        remote = _capsule("c1")
        conflict = CapsuleEditConflict(
            conflict_id="conf-3",
            capsule_id="c1",
            local_capsule=local,
            remote_capsule=remote,
            local_authority_ref="auth-local",
            remote_authority_ref="auth-remote",
        )
        result = resolver.resolve(conflict, MergePolicy.HUMAN_APPROVAL_REQUIRED)
        assert result.state == ConflictState.HUMAN_APPROVAL_REQUIRED
        assert result.human_approval_required
        assert result.merged_capsule is None

    def test_capability_gated_insufficient(self, causal_ledger):
        def checker(auth, caps):
            return False  # deny all
        resolver = CapsuleConflictResolver(causal_ledger, capability_checker=checker)
        local = _capsule("c1")
        remote = _capsule("c1")
        conflict = CapsuleEditConflict(
            conflict_id="conf-4",
            capsule_id="c1",
            local_capsule=local,
            remote_capsule=remote,
            local_authority_ref="auth-local",
            remote_authority_ref="auth-remote",
        )
        result = resolver.resolve(
            conflict, MergePolicy.CAPABILITY_GATED, required_capabilities={"edit"}
        )
        assert result.state == ConflictState.REJECTED
        assert "Insufficient capabilities" in result.reason

    def test_capability_gated_sufficient_fallbacks_to_causal(self, causal_ledger):
        def checker(auth, caps):
            return True
        resolver = CapsuleConflictResolver(causal_ledger, capability_checker=checker)
        # Create two capsules with different timestamps to cause causal merge
        local = _capsule("c1", "2025-01-01T12:00:00Z")
        remote = _capsule("c1", "2025-01-01T11:00:00Z")
        # Add events for both authorities to simulate causal ordering
        ledger = causal_ledger
        # We need to add events for the capsule object
        obj_ref = "capsule:c1"
        ledger.append(
            event_type="capsule.edit",
            actor_id="alice",
            intent_id="intent-1",
            object_ref=obj_ref,
            authority_ref="auth-local",
            evidence={"key": "value"},
            created_at="2025-01-01T12:00:00Z",
        )
        ledger.append(
            event_type="capsule.edit",
            actor_id="bob",
            intent_id="intent-1",
            object_ref=obj_ref,
            authority_ref="auth-remote",
            evidence={"key": "value"},
            created_at="2025-01-01T11:00:00Z",
        )
        conflict = CapsuleEditConflict(
            conflict_id="conf-5",
            capsule_id="c1",
            local_capsule=local,
            remote_capsule=remote,
            local_authority_ref="auth-local",
            remote_authority_ref="auth-remote",
        )
        result = resolver.resolve(
            conflict, MergePolicy.CAPABILITY_GATED, required_capabilities={"edit"}
        )
        # Local has a later event, so it should resolve to local
        assert result.state in (ConflictState.RESOLVED, ConflictState.MERGED)
        assert result.merged_capsule is not None

    def test_causal_merge_union_no_conflict(self, resolver):
        local = _capsule("c1", "2025-01-01T10:00:00Z")
        local.artifacts["x"] = 1
        remote = _capsule("c1", "2025-01-01T10:00:00Z")
        remote.artifacts["y"] = 2
        conflict = CapsuleEditConflict(
            conflict_id="conf-6",
            capsule_id="c1",
            local_capsule=local,
            remote_capsule=remote,
            local_authority_ref="auth-local",
            remote_authority_ref="auth-remote",
        )
        result = resolver.resolve(conflict, MergePolicy.CAUSAL_MERGE)
        # No causal ordering events, so union merge should succeed
        assert result.state == ConflictState.MERGED
        assert result.merged_capsule.artifacts == {"x": 1, "y": 2}

    def test_causal_merge_conflict_same_key_equal_timestamp(self, resolver):
        local = _capsule("c1", "2025-01-01T10:00:00Z")
        local.artifacts["key"] = 10
        remote = _capsule("c1", "2025-01-01T10:00:00Z")
        remote.artifacts["key"] = 20
        conflict = CapsuleEditConflict(
            conflict_id="conf-7",
            capsule_id="c1",
            local_capsule=local,
            remote_capsule=remote,
            local_authority_ref="auth-local",
            remote_authority_ref="auth-remote",
        )
        result = resolver.resolve(conflict, MergePolicy.CAUSAL_MERGE)
        # Should reject due to equal timestamps and conflicting value
        assert result.state == ConflictState.REJECTED
        assert "conflicting" in result.reason.lower()

    def test_resolution_recording_and_replay(self, resolver):
        local = _capsule("c1", "2025-01-01T10:00:00Z")
        remote = _capsule("c1", "2025-01-01T09:00:00Z")
        conflict = CapsuleEditConflict(
            conflict_id="conf-8",
            capsule_id="c1",
            local_capsule=local,
            remote_capsule=remote,
            local_authority_ref="auth-local",
            remote_authority_ref="auth-remote",
        )
        result = resolver.resolve(conflict, MergePolicy.LAST_WRITE_WINS)
        assert result.resolution_id
        stored = resolver.get_resolution(result.resolution_id)
        assert stored is not None
        assert stored["state"] == "resolved"
        # Replay transitions
        transitions = resolver.replay_transitions(result.resolution_id)
        assert len(transitions) > 0
        assert transitions[0]["from_state"] == "unresolved"
        assert transitions[0]["to_state"] == "resolved"
