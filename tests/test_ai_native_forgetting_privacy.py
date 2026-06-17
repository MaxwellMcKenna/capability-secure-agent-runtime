"""
Tests for the forgetting and privacy module.

Covers retention, deletion, redaction, memory tombstone semantics,
state transitions, serialization, and authority enforcement.
"""

from __future__ import annotations

import json
import time
import pytest

from agent_environment_lab.ai_native.forgetting_privacy import (
    AuthorityRequired,
    DeletionError,
    ForgettingPrivacyManager,
    MemoryRecord,
    MemoryState,
    MemoryTombstone,
    RedactionError,
    RedactionLevel,
    RedactionSpec,
    RetentionPolicy,
    RetentionPolicyType,
    StateTransition,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def manager() -> ForgettingPrivacyManager:
    return ForgettingPrivacyManager()


@pytest.fixture
def sample_record(manager: ForgettingPrivacyManager) -> MemoryRecord:
    return manager.create_record(
        record_id="rec-001",
        content={"name": "Alice", "email": "alice@example.com", "score": 42},
        owner="user-1",
    )


@pytest.fixture
def policy_duration() -> RetentionPolicy:
    return RetentionPolicy(
        policy_id="pol-duration",
        policy_type=RetentionPolicyType.DURATION,
        duration_seconds=0.1,  # 100ms for testing
    )


@pytest.fixture
def policy_indefinite() -> RetentionPolicy:
    return RetentionPolicy(
        policy_id="pol-indefinite",
        policy_type=RetentionPolicyType.INDEFINITE,
    )


@pytest.fixture
def policy_none() -> RetentionPolicy:
    return RetentionPolicy(
        policy_id="pol-none",
        policy_type=RetentionPolicyType.NONE,
    )


# ---------------------------------------------------------------------------
# Test: Record creation
# ---------------------------------------------------------------------------


class TestRecordCreation:
    def test_create_record(self, manager: ForgettingPrivacyManager) -> None:
        record = manager.create_record(
            record_id="rec-001",
            content={"key": "value"},
            owner="user-1",
        )
        assert record.record_id == "rec-001"
        assert record.content == {"key": "value"}
        assert record.owner == "user-1"
        assert record.state == MemoryState.ACTIVE
        assert record.created_at
        assert record.updated_at == record.created_at

    def test_create_record_duplicate_id(self, manager: ForgettingPrivacyManager) -> None:
        manager.create_record(record_id="rec-001", content={}, owner="user-1")
        with pytest.raises(ValueError, match="already exists"):
            manager.create_record(record_id="rec-001", content={}, owner="user-1")

    def test_create_record_with_retention_policy(
        self, manager: ForgettingPrivacyManager, policy_duration: RetentionPolicy
    ) -> None:
        manager.register_policy(policy_duration)
        record = manager.create_record(
            record_id="rec-002",
            content={"data": "test"},
            owner="user-1",
            retention_policy_id="pol-duration",
        )
        assert record.retention_policy is not None
        assert record.retention_policy.policy_id == "pol-duration"

    def test_create_record_missing_policy(self, manager: ForgettingPrivacyManager) -> None:
        with pytest.raises(Exception):
            manager.create_record(
                record_id="rec-003",
                content={},
                owner="user-1",
                retention_policy_id="nonexistent",
            )

    def test_create_record_empty_owner(self, manager: ForgettingPrivacyManager) -> None:
        with pytest.raises(ValueError, match="owner"):
            manager.create_record(record_id="rec-004", content={}, owner="")


# ---------------------------------------------------------------------------
# Test: Retention policies
# ---------------------------------------------------------------------------


class TestRetentionPolicies:
    def test_register_policy(self, manager: ForgettingPrivacyManager) -> None:
        policy = RetentionPolicy(
            policy_id="pol-1",
            policy_type=RetentionPolicyType.DURATION,
            duration_seconds=3600,
        )
        manager.register_policy(policy)
        assert manager.get_policy("pol-1") is policy

    def test_register_duplicate_policy(self, manager: ForgettingPrivacyManager) -> None:
        policy = RetentionPolicy(
            policy_id="pol-1",
            policy_type=RetentionPolicyType.INDEFINITE,
        )
        manager.register_policy(policy)
        with pytest.raises(ValueError, match="already exists"):
            manager.register_policy(policy)

    def test_list_policies(self, manager: ForgettingPrivacyManager) -> None:
        p1 = RetentionPolicy(policy_id="p1", policy_type=RetentionPolicyType.INDEFINITE)
        p2 = RetentionPolicy(policy_id="p2", policy_type=RetentionPolicyType.NONE)
        manager.register_policy(p1)
        manager.register_policy(p2)
        policies = manager.list_policies()
        assert len(policies) == 2
        assert p1 in policies
        assert p2 in policies

    def test_policy_duration_validation(self) -> None:
        with pytest.raises(ValueError, match="duration_seconds"):
            RetentionPolicy(
                policy_id="bad",
                policy_type=RetentionPolicyType.DURATION,
                duration_seconds=None,
            )

    def test_policy_duration_positive(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            RetentionPolicy(
                policy_id="bad",
                policy_type=RetentionPolicyType.DURATION,
                duration_seconds=-1,
            )


# ---------------------------------------------------------------------------
# Test: Retention enforcement
# ---------------------------------------------------------------------------


class TestRetentionEnforcement:
    def test_enforce_retention_expired(
        self, manager: ForgettingPrivacyManager, policy_duration: RetentionPolicy
    ) -> None:
        manager.register_policy(policy_duration)
        record = manager.create_record(
            record_id="rec-001",
            content={},
            owner="user-1",
            retention_policy_id="pol-duration",
        )
        # Wait for policy to expire
        time.sleep(0.15)
        result = manager.enforce_retention("rec-001", actor="system", authority_ref="auth/system")
        assert result is True
        updated = manager._require_record_internal("rec-001")
        assert updated.state == MemoryState.PENDING_DELETION

    def test_enforce_retention_not_expired(
        self, manager: ForgettingPrivacyManager, policy_duration: RetentionPolicy
    ) -> None:
        manager.register_policy(policy_duration)
        manager.create_record(
            record_id="rec-001",
            content={},
            owner="user-1",
            retention_policy_id="pol-duration",
        )
        # Enforce immediately (not expired)
        result = manager.enforce_retention("rec-001", actor="system", authority_ref="auth/system")
        assert result is False
        record = manager._require_record_internal("rec-001")
        assert record.state == MemoryState.ACTIVE

    def test_enforce_retention_indefinite(
        self, manager: ForgettingPrivacyManager, policy_indefinite: RetentionPolicy
    ) -> None:
        manager.register_policy(policy_indefinite)
        manager.create_record(
            record_id="rec-001",
            content={},
            owner="user-1",
            retention_policy_id="pol-indefinite",
        )
        result = manager.enforce_retention("rec-001", actor="system", authority_ref="auth/system")
        assert result is False

    def test_enforce_retention_none(
        self, manager: ForgettingPrivacyManager, policy_none: RetentionPolicy
    ) -> None:
        manager.register_policy(policy_none)
        manager.create_record(
            record_id="rec-001",
            content={},
            owner="user-1",
            retention_policy_id="pol-none",
        )
        result = manager.enforce_retention("rec-001", actor="system", authority_ref="auth/system")
        assert result is False

    def test_enforce_retention_no_policy(self, manager: ForgettingPrivacyManager) -> None:
        manager.create_record(record_id="rec-001", content={}, owner="user-1")
        result = manager.enforce_retention("rec-001", actor="system", authority_ref="auth/system")
        assert result is False

    def test_enforce_retention_missing_authority(
        self, manager: ForgettingPrivacyManager
    ) -> None:
        manager.create_record(record_id="rec-001", content={}, owner="user-1")
        with pytest.raises(AuthorityRequired):
            manager.enforce_retention("rec-001", actor="system", authority_ref="")

    def test_enforce_all_retention(
        self, manager: ForgettingPrivacyManager, policy_duration: RetentionPolicy
    ) -> None:
        manager.register_policy(policy_duration)
        manager.create_record(
            record_id="rec-001",
            content={},
            owner="user-1",
            retention_policy_id="pol-duration",
        )
        manager.create_record(record_id="rec-002", content={}, owner="user-1")
        time.sleep(0.15)
        count = manager.enforce_all_retention(actor="system", authority_ref="auth/system")
        assert count == 1


# ---------------------------------------------------------------------------
# Test: Deletion
# ---------------------------------------------------------------------------


class TestDeletion:
    def test_delete_record(self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord) -> None:
        tombstone = manager.delete_record(
            "rec-001", actor="user-1", authority_ref="auth/user-1", reason="User request"
        )
        assert tombstone is not None
        assert tombstone.original_id == "rec-001"
        assert tombstone.state == MemoryState.DELETED
        assert tombstone.deleted_by == "user-1"
        assert tombstone.authority_ref == "auth/user-1"
        assert tombstone.reason == "User request"

        # Record should not be accessible via get_record
        assert manager.get_record("rec-001") is None

    def test_delete_record_no_tombstone(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        tombstone = manager.delete_record(
            "rec-001", actor="user-1", authority_ref="auth/user-1", create_tombstone=False
        )
        assert tombstone is None

    def test_delete_nonexistent_record(self, manager: ForgettingPrivacyManager) -> None:
        with pytest.raises(KeyError):
            manager.delete_record("nonexistent", actor="user-1", authority_ref="auth/user-1")

    def test_delete_missing_authority(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        with pytest.raises(AuthorityRequired):
            manager.delete_record("rec-001", actor="user-1", authority_ref="")

    def test_delete_retention_locked(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        # Manually set retention-locked state
        record = manager._require_record_internal("rec-001")
        record.state = MemoryState.RETENTION_LOCKED
        with pytest.raises(DeletionError, match="retention-locked"):
            manager.delete_record("rec-001", actor="user-1", authority_ref="auth/user-1")

    def test_delete_already_deleted(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        manager.delete_record("rec-001", actor="user-1", authority_ref="auth/user-1")
        with pytest.raises(DeletionError, match="already deleted"):
            manager.delete_record("rec-001", actor="user-1", authority_ref="auth/user-1")

    def test_hard_delete_record(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        manager.hard_delete_record("rec-001", actor="admin", authority_ref="auth/admin", reason="Cleanup")
        # Record should be completely gone
        with pytest.raises(KeyError):
            manager._require_record_internal("rec-001")

    def test_hard_delete_missing_authority(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        with pytest.raises(AuthorityRequired):
            manager.hard_delete_record("rec-001", actor="admin", authority_ref="")


# ---------------------------------------------------------------------------
# Test: Redaction
# ---------------------------------------------------------------------------


class TestRedaction:
    def test_full_redaction(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        spec = RedactionSpec(
            redaction_id="red-001",
            level=RedactionLevel.FULL,
            reason="Privacy request",
        )
        redacted = manager.redact_record(
            "rec-001", spec, actor="user-1", authority_ref="auth/user-1"
        )
        assert redacted.state == MemoryState.REDACTED
        assert redacted.content.get("_redacted") is True
        assert redacted.content.get("_replacement") == "[REDACTED]"

    def test_partial_redaction(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        spec = RedactionSpec(
            redaction_id="red-002",
            level=RedactionLevel.PARTIAL,
            fields_to_redact=["email"],
            reason="Email redaction",
        )
        redacted = manager.redact_record(
            "rec-001", spec, actor="user-1", authority_ref="auth/user-1"
        )
        assert redacted.state == MemoryState.REDACTED
        assert redacted.content["name"] == "Alice"
        assert redacted.content["email"] == "[REDACTED]"
        assert redacted.content["score"] == 42

    def test_metadata_only_redaction(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        spec = RedactionSpec(
            redaction_id="red-003",
            level=RedactionLevel.METADATA_ONLY,
            reason="Metadata redaction",
        )
        redacted = manager.redact_record(
            "rec-001", spec, actor="user-1", authority_ref="auth/user-1"
        )
        assert redacted.state == MemoryState.REDACTED
        assert redacted.content["name"] == "Alice"  # Content preserved
        assert redacted.metadata.get("_redacted") is True

    def test_redaction_creates_tombstone(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        spec = RedactionSpec(
            redaction_id="red-004",
            level=RedactionLevel.FULL,
            reason="Test",
        )
        manager.redact_record("rec-001", spec, actor="user-1", authority_ref="auth/user-1")
        tombstones = manager.list_tombstones(original_id="rec-001")
        assert len(tombstones) == 1
        assert tombstones[0].state == MemoryState.REDACTED
        assert tombstones[0].redaction_spec is not None

    def test_redaction_missing_authority(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        spec = RedactionSpec(redaction_id="red-005", level=RedactionLevel.FULL)
        with pytest.raises(AuthorityRequired):
            manager.redact_record("rec-001", spec, actor="user-1", authority_ref="")

    def test_redaction_already_deleted(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        manager.delete_record("rec-001", actor="user-1", authority_ref="auth/user-1")
        spec = RedactionSpec(redaction_id="red-006", level=RedactionLevel.FULL)
        with pytest.raises(RedactionError, match="already deleted"):
            manager.redact_record("rec-001", spec, actor="user-1", authority_ref="auth/user-1")

    def test_partial_redaction_no_fields(self) -> None:
        with pytest.raises(ValueError, match="fields_to_redact"):
            RedactionSpec(
                redaction_id="bad",
                level=RedactionLevel.PARTIAL,
                fields_to_redact=[],
            )


# ---------------------------------------------------------------------------
# Test: Tombstone management
# ---------------------------------------------------------------------------


class TestTombstoneManagement:
    def test_get_tombstone(self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord) -> None:
        tombstone = manager.delete_record(
            "rec-001", actor="user-1", authority_ref="auth/user-1"
        )
        assert tombstone is not None
        retrieved = manager.get_tombstone(tombstone.tombstone_id)
        assert retrieved is not None
        assert retrieved.tombstone_id == tombstone.tombstone_id

    def test_list_tombstones(self, manager: ForgettingPrivacyManager) -> None:
        r1 = manager.create_record(record_id="r1", content={}, owner="u1")
        r2 = manager.create_record(record_id="r2", content={}, owner="u1")
        manager.delete_record("r1", actor="u1", authority_ref="auth/u1")
        manager.delete_record("r2", actor="u1", authority_ref="auth/u1")
        tombstones = manager.list_tombstones()
        assert len(tombstones) == 2

    def test_list_tombstones_by_original_id(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        manager.delete_record("rec-001", actor="u1", authority_ref="auth/u1")
        tombstones = manager.list_tombstones(original_id="rec-001")
        assert len(tombstones) == 1

    def test_tombstone_count(self, manager: ForgettingPrivacyManager) -> None:
        assert manager.tombstone_count() == 0
        r1 = manager.create_record(record_id="r1", content={}, owner="u1")
        manager.delete_record("r1", actor="u1", authority_ref="auth/u1")
        assert manager.tombstone_count() == 1


# ---------------------------------------------------------------------------
# Test: State transitions
# ---------------------------------------------------------------------------


class TestStateTransitions:
    def test_transition_recorded_on_delete(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        manager.delete_record("rec-001", actor="user-1", authority_ref="auth/user-1", reason="Test")
        transitions = manager.get_transitions(record_id="rec-001")
        assert len(transitions) == 1
        t = transitions[0]
        assert t.from_state == MemoryState.ACTIVE
        assert t.to_state == MemoryState.DELETED
        assert t.actor == "user-1"
        assert t.authority_ref == "auth/user-1"
        assert t.reason == "Test"

    def test_transition_recorded_on_redaction(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        spec = RedactionSpec(redaction_id="red-001", level=RedactionLevel.FULL, reason="Privacy")
        manager.redact_record("rec-001", spec, actor="user-1", authority_ref="auth/user-1")
        transitions = manager.get_transitions(record_id="rec-001")
        assert len(transitions) == 1
        t = transitions[0]
        assert t.from_state == MemoryState.ACTIVE
        assert t.to_state == MemoryState.REDACTED

    def test_transition_recorded_on_retention_enforcement(
        self, manager: ForgettingPrivacyManager, policy_duration: RetentionPolicy
    ) -> None:
        manager.register_policy(policy_duration)
        manager.create_record(
            record_id="rec-001",
            content={},
            owner="user-1",
            retention_policy_id="pol-duration",
        )
        time.sleep(0.15)
        manager.enforce_retention("rec-001", actor="system", authority_ref="auth/system")
        transitions = manager.get_transitions(record_id="rec-001")
        assert len(transitions) == 1
        t = transitions[0]
        assert t.from_state == MemoryState.ACTIVE
        assert t.to_state == MemoryState.PENDING_DELETION

    def test_replay_transitions(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        manager.delete_record("rec-001", actor="user-1", authority_ref="auth/user-1")
        transitions = manager.replay_transitions("rec-001")
        assert len(transitions) == 1

    def test_get_all_transitions(
        self, manager: ForgettingPrivacyManager
    ) -> None:
        r1 = manager.create_record(record_id="r1", content={}, owner="u1")
        r2 = manager.create_record(record_id="r2", content={}, owner="u1")
        manager.delete_record("r1", actor="u1", authority_ref="auth/u1")
        manager.delete_record("r2", actor="u1", authority_ref="auth/u1")
        all_transitions = manager.get_transitions()
        assert len(all_transitions) == 2


# ---------------------------------------------------------------------------
# Test: Listing records
# ---------------------------------------------------------------------------


class TestListRecords:
    def test_list_records(self, manager: ForgettingPrivacyManager) -> None:
        manager.create_record(record_id="r1", content={}, owner="u1")
        manager.create_record(record_id="r2", content={}, owner="u2")
        records = manager.list_records()
        assert len(records) == 2

    def test_list_records_by_owner(self, manager: ForgettingPrivacyManager) -> None:
        manager.create_record(record_id="r1", content={}, owner="u1")
        manager.create_record(record_id="r2", content={}, owner="u2")
        records = manager.list_records(owner="u1")
        assert len(records) == 1
        assert records[0].record_id == "r1"

    def test_list_records_excludes_deleted(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        manager.delete_record("rec-001", actor="u1", authority_ref="auth/u1")
        records = manager.list_records()
        assert len(records) == 0

    def test_list_records_by_state(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        spec = RedactionSpec(redaction_id="red-001", level=RedactionLevel.FULL)
        manager.redact_record("rec-001", spec, actor="u1", authority_ref="auth/u1")
        records = manager.list_records(state=MemoryState.REDACTED)
        assert len(records) == 1


# ---------------------------------------------------------------------------
# Test: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_dict_and_from_dict(self, manager: ForgettingPrivacyManager) -> None:
        # Setup
        policy = RetentionPolicy(
            policy_id="pol-1",
            policy_type=RetentionPolicyType.DURATION,
            duration_seconds=3600,
        )
        manager.register_policy(policy)
        manager.create_record(
            record_id="rec-001",
            content={"data": "test"},
            owner="user-1",
            retention_policy_id="pol-1",
        )
        manager.create_record(record_id="rec-002", content={}, owner="user-2")

        # Serialize
        data = manager.to_dict()

        # Deserialize
        restored = ForgettingPrivacyManager.from_dict(data)

        # Verify
        assert restored.get_record("rec-001") is not None
        assert restored.get_record("rec-002") is not None
        assert restored.get_policy("pol-1") is not None
        assert restored.list_policies() == 1

    def test_to_dict_with_tombstones(self, manager: ForgettingPrivacyManager) -> None:
        manager.create_record(record_id="rec-001", content={}, owner="u1")
        manager.delete_record("rec-001", actor="u1", authority_ref="auth/u1")
        data = manager.to_dict()
        assert "tombstones" in data
        assert len(data["tombstones"]) == 1

    def test_to_dict_with_transitions(self, manager: ForgettingPrivacyManager) -> None:
        manager.create_record(record_id="rec-001", content={}, owner="u1")
        manager.delete_record("rec-001", actor="u1", authority_ref="auth/u1")
        data = manager.to_dict()
        assert "transitions" in data
        assert len(data["transitions"]) == 1

    def test_json_roundtrip(self, manager: ForgettingPrivacyManager) -> None:
        manager.create_record(record_id="rec-001", content={"x": 1}, owner="u1")
        data = manager.to_dict()
        json_str = json.dumps(data, sort_keys=True)
        restored_data = json.loads(json_str)
        restored = ForgettingPrivacyManager.from_dict(restored_data)
        assert restored.get_record("rec-001") is not None
        assert restored.get_record("rec-001").content == {"x": 1}


# ---------------------------------------------------------------------------
# Test: Inspection
# ---------------------------------------------------------------------------


class TestInspection:
    def test_inspect_empty(self, manager: ForgettingPrivacyManager) -> None:
        info = manager.inspect()
        assert info["total_records"] == 0
        assert info["total_tombstones"] == 0
        assert info["total_transitions"] == 0
        assert info["total_policies"] == 0

    def test_inspect_with_data(self, manager: ForgettingPrivacyManager) -> None:
        manager.create_record(record_id="r1", content={}, owner="u1")
        manager.create_record(record_id="r2", content={}, owner="u1")
        info = manager.inspect()
        assert info["total_records"] == 2
        assert info["state_distribution"]["active"] == 2


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_get_nonexistent_record(self, manager: ForgettingPrivacyManager) -> None:
        assert manager.get_record("nonexistent") is None

    def test_require_nonexistent_record(self, manager: ForgettingPrivacyManager) -> None:
        with pytest.raises(KeyError):
            manager.require_record("nonexistent")

    def test_get_nonexistent_tombstone(self, manager: ForgettingPrivacyManager) -> None:
        assert manager.get_tombstone("nonexistent") is None

    def test_delete_twice(self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord) -> None:
        manager.delete_record("rec-001", actor="u1", authority_ref="auth/u1")
        with pytest.raises(DeletionError):
            manager.delete_record("rec-001", actor="u1", authority_ref="auth/u1")

    def test_redact_then_delete(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        spec = RedactionSpec(redaction_id="red-001", level=RedactionLevel.FULL)
        manager.redact_record("rec-001", spec, actor="u1", authority_ref="auth/u1")
        # Should be able to delete a redacted record
        manager.delete_record("rec-001", actor="u1", authority_ref="auth/u1")
        assert manager.get_record("rec-001") is None

    def test_multiple_tombstones_same_original(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        # Redact creates a tombstone
        spec = RedactionSpec(redaction_id="red-001", level=RedactionLevel.FULL)
        manager.redact_record("rec-001", spec, actor="u1", authority_ref="auth/u1")
        # Delete creates another tombstone
        manager.delete_record("rec-001", actor="u1", authority_ref="auth/u1")
        tombstones = manager.list_tombstones(original_id="rec-001")
        assert len(tombstones) == 2

    def test_hard_delete_removes_tombstones(
        self, manager: ForgettingPrivacyManager, sample_record: MemoryRecord
    ) -> None:
        manager.delete_record("rec-001", actor="u1", authority_ref="auth/u1")
        assert manager.tombstone_count() == 1
        manager.hard_delete_record("rec-001", actor="admin", authority_ref="auth/admin")
        assert manager.tombstone_count() == 0
