"""
Tests for privacy_and_forgetting_enforcement module.

Covers:
- Write enforcement (success and denial for cross-zone)
- Delete enforcement (soft, hard, denied cases)
- Redaction enforcement
- Purge after retention
- Cross-zone access checks
- Serialization round-trip
- Edge case: invalid state transitions
"""

import copy
import json
import pytest
from datetime import datetime, timedelta, timezone

from agent_environment_lab.ai_native.causal_ledger import CausalEvent, CausalLedger
from agent_environment_lab.ai_native.memory_write_policy import (
    MemoryWriteRequest,
    MemoryScope,
    RetentionPolicy,
    DeletionStrategy,
)
from agent_environment_lab.ai_native.privacy_and_forgetting_enforcement import (
    PrivacyAndForgettingEnforcement,
    PrivacyEnforcementError,
    InsufficientAuthorityError,
    CrossZoneViolationError,
    InvalidStateTransitionError,
    MemoryNotFoundError,
    EnforcementDecision,
    MemoryPrivacyState,
    PrivacyPolicy,
    Tombstone,
    VALID_TRANSITIONS,
)


@pytest.fixture
def ledger():
    return CausalLedger()


@pytest.fixture
def enforcement(ledger):
    return PrivacyAndForgettingEnforcement(ledger)


def _make_request(memory_id="mem-1", content=None, scope="persistent"):
    if content is None:
        content = {"key": "value"}
    return MemoryWriteRequest(
        memory_id=memory_id,
        scope=MemoryScope(scope),
        confidence=0.9,
        source="test",
        retention=RetentionPolicy.NORMAL,
        deletion=DeletionStrategy.SOFT_DELETE,
        content=content,
        actor_id="test-actor",
        authority_ref="zone-a",
    )


class TestWriteEnforcement:
    def test_write_same_zone_allowed(self, enforcement):
        request = _make_request(memory_id="mem-1")
        result = enforcement.enforce_write(
            request,
            trust_zone="zone-a",
            actor_id="test-actor",
            authority_ref="zone-a",
        )
        assert result.allowed
        assert result.memory_id == "mem-1"
        assert enforcement.get_state("mem-1") == MemoryPrivacyState.ACTIVE
        assert enforcement.get_content("mem-1") == {"key": "value"}

    def test_write_cross_zone_denied_without_capability(self, enforcement):
        enforcement._policy.require_cross_zone_capability = True
        request = _make_request(memory_id="mem-cross")
        result = enforcement.enforce_write(
            request,
            trust_zone="zone-b",
            actor_id="test-actor",
            authority_ref="zone-a",
        )
        assert not result.allowed
        assert "cross-zone" in result.reason.lower()

    def test_write_cross_zone_allowed_with_capability(self, enforcement):
        enforcement._policy.require_cross_zone_capability = True
        request = _make_request(memory_id="mem-cross-cap")
        result = enforcement.enforce_write(
            request,
            trust_zone="zone-b",
            actor_id="test-actor",
            authority_ref="zone-a",
            capability={"grant": "cross-zone-write"},
        )
        assert result.allowed
        assert enforcement.get_state("mem-cross-cap") == MemoryPrivacyState.ACTIVE

    def test_write_cross_zone_allowed_by_policy_whitelist(self, enforcement):
        enforcement._policy.trust_zone_policies = {
            "zone-b": {"allowed_writers": ["test-actor"]},
        }
        request = _make_request(memory_id="mem-whitelist")
        result = enforcement.enforce_write(
            request,
            trust_zone="zone-b",
            actor_id="test-actor",
            authority_ref="zone-a",
        )
        assert result.allowed

    def test_duplicate_write_overwrites(self, enforcement):
        enforcement.set_initial_state("mem-1", {"old": "data"}, "zone-a")
        request = _make_request(memory_id="mem-1", content={"new": "data"})
        result = enforcement.enforce_write(request, trust_zone="zone-a", actor_id="x", authority_ref="zone-a")
        assert result.allowed
        assert enforcement.get_content("mem-1") == {"new": "data"}


class TestDeleteEnforcement:
    def test_soft_delete_success(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        result = enforcement.enforce_delete(
            memory_id="mem-1",
            reason="test",
            authority_ref="zone-a",
        )
        assert result.allowed
        assert result.state_transition == (MemoryPrivacyState.ACTIVE, MemoryPrivacyState.SOFT_DELETED)
        assert result.tombstone is not None
        assert enforcement.get_state("mem-1") == MemoryPrivacyState.SOFT_DELETED
        # Content preserved for audit until hard delete
        assert enforcement.get_content("mem-1") == {"x": 1}

    def test_hard_delete_success(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        result = enforcement.enforce_delete(
            memory_id="mem-1",
            deletion_strategy=DeletionStrategy.HARD_DELETE,
            authority_ref="zone-a",
        )
        assert result.allowed
        assert result.state_transition[1] == MemoryPrivacyState.HARD_DELETED
        assert enforcement.get_state("mem-1") == MemoryPrivacyState.HARD_DELETED
        assert enforcement.get_content("mem-1") is None

    def test_delete_denied_unknown_memory(self, enforcement):
        with pytest.raises(MemoryNotFoundError):
            enforcement.enforce_delete(memory_id="nonexistent", authority_ref="x")

    def test_delete_denied_already_hard_deleted(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        enforcement.enforce_delete("mem-1", DeletionStrategy.HARD_DELETE, authority_ref="zone-a")
        result = enforcement.enforce_delete("mem-1", authority_ref="zone-a")
        assert not result.allowed
        assert "already hard_deleted" in result.reason

    def test_cross_zone_delete_denied(self, enforcement):
        enforcement._policy.require_cross_zone_capability = True
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-b")
        result = enforcement.enforce_delete(
            memory_id="mem-1",
            authority_ref="zone-a",
        )
        assert not result.allowed
        assert "cross-zone" in result.reason.lower()

    def test_cross_zone_delete_allowed_with_capability(self, enforcement):
        enforcement._policy.require_cross_zone_capability = True
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-b")
        result = enforcement.enforce_delete(
            memory_id="mem-1",
            authority_ref="zone-a",
            capability={"allow": True},
        )
        assert result.allowed

    def test_force_hard_delete_overrides_strategy(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        result = enforcement.enforce_delete(
            memory_id="mem-1",
            deletion_strategy=DeletionStrategy.SOFT_DELETE,
            authority_ref="zone-a",
            force_hard_delete=True,
        )
        assert result.allowed
        assert result.state_transition[1] == MemoryPrivacyState.HARD_DELETED


class TestRedaction:
    def test_redact_success(self, enforcement):
        enforcement.set_initial_state("mem-1", {"a": "secret", "b": "public"}, "zone-a")
        result = enforcement.enforce_redact(
            memory_id="mem-1",
            redaction_keys={"a"},
            authority_ref="zone-a",
        )
        assert result.allowed
        content = enforcement.get_content("mem-1")
        assert content["a"] == "[REDACTED]"
        assert content["b"] == "public"
        assert enforcement.get_state("mem-1") == MemoryPrivacyState.REDACTED

    def test_redact_denied_missing_memory(self, enforcement):
        with pytest.raises(MemoryNotFoundError):
            enforcement.enforce_redact("mem-1", redaction_keys={"x"})

    def test_redact_denied_on_hard_deleted(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        enforcement.enforce_delete("mem-1", DeletionStrategy.HARD_DELETE, authority_ref="zone-a")
        result = enforcement.enforce_redact("mem-1", redaction_keys={"x"}, authority_ref="zone-a")
        assert not result.allowed

    def test_redact_cross_zone_denied_no_capability(self, enforcement):
        enforcement._policy.require_cross_zone_capability = True
        enforcement.set_initial_state("mem-1", {"a": 1}, "zone-b")
        result = enforcement.enforce_redact("mem-1", {"a"}, authority_ref="zone-a")
        assert not result.allowed

    def test_redact_cross_zone_allowed_with_capability(self, enforcement):
        enforcement._policy.require_cross_zone_capability = True
        enforcement.set_initial_state("mem-1", {"a": 1}, "zone-b")
        result = enforcement.enforce_redact("mem-1", {"a"}, authority_ref="zone-a", capability={"ok": True})
        assert result.allowed


class TestPurge:
    def test_purge_after_retention(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        enforcement.enforce_delete("mem-1", authority_ref="zone-a")
        # Simulate time travel by lowering retention period to 0
        enforcement._policy.retention_period_seconds = 0
        result = enforcement.enforce_purge("mem-1")
        assert result.allowed
        assert enforcement.get_state("mem-1") == MemoryPrivacyState.PURGED
        assert enforcement.get_content("mem-1") is None

    def test_purge_denied_before_retention(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        enforcement.enforce_delete("mem-1", authority_ref="zone-a")
        enforcement._policy.retention_period_seconds = 999999
        result = enforcement.enforce_purge("mem-1")
        assert not result.allowed
        assert "retention period not yet elapsed" in result.reason.lower()

    def test_purge_denied_not_soft_deleted(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        result = enforcement.enforce_purge("mem-1")
        assert not result.allowed


class TestCrossZoneAccess:
    def test_same_zone_allowed(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        result = enforcement.enforce_cross_zone_access(
            memory_id="mem-1",
            accessing_authority="zone-a",
            access_type="read",
            actor_id="actor-1",
        )
        assert result.allowed

    def test_cross_zone_denied_no_capability(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-b")
        result = enforcement.enforce_cross_zone_access(
            memory_id="mem-1",
            accessing_authority="zone-a",
            access_type="read",
            actor_id="actor-1",
        )
        assert not result.allowed

    def test_cross_zone_allowed_with_policy_and_capability(self, enforcement):
        enforcement._policy.trust_zone_policies = {
            "zone-b": {"allowed_readers": ["actor-1"]},
        }
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-b")
        result = enforcement.enforce_cross_zone_access(
            "mem-1",
            "zone-a",
            "read",
            "actor-1",
            capability={"allow": True},
        )
        assert result.allowed

    def test_cross_zone_write_denied_not_in_writers(self, enforcement):
        enforcement._policy.trust_zone_policies = {
            "zone-b": {"allowed_writers": ["actor-2"]},
        }
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-b")
        result = enforcement.enforce_cross_zone_access(
            "mem-1",
            "zone-a",
            "write",
            "actor-1",
            capability={"allow": True},
        )
        assert not result.allowed


class TestInvalidTransitions:
    def test_transition_from_terminal_states(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        enforcement._states["mem-1"] = MemoryPrivacyState.PURGED
        with pytest.raises(InvalidStateTransitionError):
            enforcement._validate_transition(MemoryPrivacyState.PURGED, MemoryPrivacyState.ACTIVE, "mem-1")

    def test_direct_transition_active_to_purged_fails(self, enforcement):
        enforcement.set_initial_state("mem-1", {"x": 1}, "zone-a")
        with pytest.raises(InvalidStateTransitionError):
            enforcement._transition_state("mem-1", MemoryPrivacyState.PURGED, "test", "zone-a")

    def test_valid_transition_map_consistency(self):
        # Ensure defined transitions are symmetric and no loops from terminal
        for current, next_states in VALID_TRANSITIONS.items():
            for next_state in next_states:
                assert next_state != current
                if current in (MemoryPrivacyState.PURGED, MemoryPrivacyState.HARD_DELETED):
                    assert len(next_states) == 0


class TestSerialization:
    def test_policy_roundtrip(self):
        policy = PrivacyPolicy(
            retention_period_seconds=123,
            redactable_keys={"a", "b"},
            trust_zone_policies={"z1": {"allowed_readers": ["x"]}},
            require_cross_zone_capability=False,
            default_deletion_strategy=DeletionStrategy.HARD_DELETE,
        )
        d = policy.to_dict()
        restored = PrivacyPolicy.from_dict(d)
        assert restored.retention_period_seconds == 123
        assert restored.redactable_keys == {"a", "b"}
        assert restored.trust_zone_policies == policy.trust_zone_policies
        assert restored.require_cross_zone_capability == False
        assert restored.default_deletion_strategy == DeletionStrategy.HARD_DELETE

    def test_enforcement_decision_roundtrip(self):
        decision = EnforcementDecision(
            allowed=True,
            reason="test",
            memory_id="mem-1",
            state_transition=(MemoryPrivacyState.ACTIVE, MemoryPrivacyState.SOFT_DELETED),
            tombstone=Tombstone(
                memory_id="mem-1",
                deleted_at="2025-01-01T00:00:00Z",
                reason="test",
                authority_ref="zone-a",
            ),
            evidence={"k": "v"},
        )
        d = decision.to_dict()
        restored = EnforcementDecision.from_dict(d)
        assert restored.allowed == decision.allowed
        assert restored.reason == decision.reason
        assert restored.state_transition[0] == MemoryPrivacyState.ACTIVE
        assert restored.state_transition[1] == MemoryPrivacyState.SOFT_DELETED
        assert restored.tombstone.memory_id == "mem-1"
        assert restored.evidence == {"k": "v"}

    def test_full_enforcement_snapshot_roundtrip(self, ledger):
        enforcer = PrivacyAndForgettingEnforcement(ledger)
        enforcer.set_initial_state("mem-a", {"a": 1}, "zone-a")
        enforcer.enforce_delete("mem-a", authority_ref="zone-a")
        snapshot = enforcer.to_dict()
        restored = PrivacyAndForgettingEnforcement.from_dict(snapshot, ledger)
        assert restored.get_state("mem-a") == MemoryPrivacyState.SOFT_DELETED
        assert restored.get_tombstone("mem-a") is not None
        assert restored.get_content("mem-a") == {"a": 1}

    def test_snapshot_excludes_purged_data(self, ledger):
        enforcer = PrivacyAndForgettingEnforcement(ledger)
        enforcer.set_initial_state("mem-x", {"b": 2}, "zone-a")
        enforcer.enforce_delete("mem-x", authority_ref="zone-a")
        enforcer._policy.retention_period_seconds = 0
        enforcer.enforce_purge("mem-x")
        snap = enforcer.to_dict()
        assert "mem-x" not in snap["memory_data"]

class TestEdgeCases:
    def test_redact_then_soft_delete(self, enforcement):
        enforcement.set_initial_state("mem-1", {"a": "s"}, "zone-a")
        enforcement.enforce_redact("mem-1", {"a"}, authority_ref="zone-a")
        result = enforcement.enforce_delete("mem-1", authority_ref="zone-a")
        assert result.allowed
        assert result.state_transition[0] == MemoryPrivacyState.REDACTED
        assert result.state_transition[1] == MemoryPrivacyState.SOFT_DELETED

    def test_redact_on_soft_deleted_memory(self, enforcement):
        enforcement.set_initial_state("mem-1", {"a": "s"}, "zone-a")
        enforcement.enforce_delete("mem-1", authority_ref="zone-a")
        result = enforcement.enforce_redact("mem-1", {"a"}, authority_ref="zone-a")
        # redact is allowed on soft_deleted memory
        assert result.allowed
        assert enforcement.get_state("mem-1") == MemoryPrivacyState.REDACTED
        assert enforcement.get_content("mem-1")["a"] == "[REDACTED]"

    def test_causal_ledger_records_events(self, enforcement):
        enforcement.set_initial_state("mem-ledger", {"d": 1}, "zone-a")
        result = enforcement.enforce_delete("mem-ledger", authority_ref="zone-a")
        events = enforcement._ledger.replay()
        event_types = [e.event_type for e in events]
        assert "privacy_memory_created" in event_types
        assert "privacy_state_transition_soft_deleted" in event_types

    def test_wildcard_trust_zone_policy(self, enforcement):
        enforcement._policy.trust_zone_policies = {
            "zone-b": {"allowed_writers": ["*"]},
        }
        request = _make_request(memory_id="mem-wild")
        result = enforcement.enforce_write(
            request,
            trust_zone="zone-b",
            actor_id="any",
            authority_ref="zone-a",
        )
        assert result.allowed
