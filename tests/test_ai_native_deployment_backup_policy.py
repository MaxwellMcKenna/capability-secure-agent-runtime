"""
Tests for deployment_backup_policy module.
"""

from __future__ import annotations

import copy
import datetime as _dt
import json
from typing import Any, Dict, List

import pytest

from agent_environment_lab.ai_native.deployment_backup_policy import (
    AuditEvidenceRequirement,
    BackupComplianceResult,
    BackupEncryptionPolicy,
    BackupPolicy,
    BackupRecord,
    BackupRetentionPolicy,
    BackupSchedule,
    BackupScopeDefinition,
    DeploymentBackupPolicyEnforcer,
    KeyDependency,
    PolicyViolationError,
    UnknownScopeError,
)
from agent_environment_lab.ai_native.key_management import KeyManagementStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def sample_policy() -> BackupPolicy:
    return BackupPolicy(
        name="production-policy",
        description="Daily backup with encryption and restore tests",
        schedule=BackupSchedule(
            interval=_dt.timedelta(days=1),
            start_at=_dt.datetime(2023, 1, 1, tzinfo=_dt.timezone.utc),
        ),
        scope=BackupScopeDefinition(name="all"),
        retention=BackupRetentionPolicy(
            max_age=_dt.timedelta(days=90),
            max_count=30,
        ),
        encryption=BackupEncryptionPolicy(required=True, algorithm="HMAC-SHA256"),
        restore_test_schedule=BackupSchedule(
            interval=_dt.timedelta(days=7),
            start_at=_dt.datetime(2023, 1, 1, tzinfo=_dt.timezone.utc),
        ),
        key_dependencies=[
            KeyDependency(key_id="backup_key_1", purpose="backup_encryption"),
        ],
        audit_evidence=AuditEvidenceRequirement(enabled=True),
    )


@pytest.fixture
def key_store_with_keys() -> KeyManagementStore:
    store = KeyManagementStore()
    store.create_key(
        owner="deploy",
        purpose="backup_encryption",
        key_id="backup_key_1",
    )
    return store


# ---------------------------------------------------------------------------
# BackupSchedule tests
# ---------------------------------------------------------------------------


def test_schedule_next_run_basic() -> None:
    start = _dt.datetime(2023, 1, 1, 0, 0, tzinfo=_dt.timezone.utc)
    schedule = BackupSchedule(interval=_dt.timedelta(hours=6), start_at=start)

    after = _dt.datetime(2023, 1, 2, 1, 0, tzinfo=_dt.timezone.utc)
    next_time = schedule.next_run(after=after)
    # 2023-01-01 00:00 + 5*6h = 2023-01-02 06:00 (since after is 01:00, periods= (25h)//6h=4, so next is +5*6h from start)
    expected = start + 5 * _dt.timedelta(hours=6)
    assert next_time == expected


def test_schedule_next_run_just_after_start() -> None:
    start = _dt.datetime(2023, 1, 1, 0, 0, tzinfo=_dt.timezone.utc)
    schedule = BackupSchedule(interval=_dt.timedelta(hours=6), start_at=start)
    after = _dt.datetime(2023, 1, 1, 0, 1, tzinfo=_dt.timezone.utc)
    next_time = schedule.next_run(after=after)
    expected = start + _dt.timedelta(hours=6)
    assert next_time == expected


def test_schedule_serialization() -> None:
    start = _dt.datetime(2023, 1, 1, tzinfo=_dt.timezone.utc)
    schedule = BackupSchedule(interval=_dt.timedelta(days=1), start_at=start)
    data = schedule.to_dict()
    restored = BackupSchedule.from_dict(data)
    assert restored.interval == schedule.interval
    assert restored.start_at == schedule.start_at


# ---------------------------------------------------------------------------
# BackupRetentionPolicy tests
# ---------------------------------------------------------------------------


def make_record(
    backup_id: str,
    created_at: _dt.datetime,
    stores: List[str] | None = None,
) -> BackupRecord:
    return BackupRecord(backup_id=backup_id, created_at=created_at, store_names=stores or [])


def test_retention_prune_by_age() -> None:
    now = _dt.datetime.now(tz=_dt.timezone.utc)
    backups = [
        make_record("b1", now - _dt.timedelta(days=100)),
        make_record("b2", now - _dt.timedelta(days=80)),
        make_record("b3", now - _dt.timedelta(days=10)),
    ]
    policy = BackupRetentionPolicy(max_age=_dt.timedelta(days=90))
    kept = policy.prune_backups(backups)
    ids = {b.backup_id for b in kept}
    assert ids == {"b2", "b3"}


def test_retention_prune_by_count() -> None:
    now = _dt.datetime.now(tz=_dt.timezone.utc)
    backups = [
        make_record("b1", now - _dt.timedelta(days=5)),
        make_record("b2", now - _dt.timedelta(days=4)),
        make_record("b3", now - _dt.timedelta(days=3)),
    ]
    policy = BackupRetentionPolicy(max_count=2)
    kept = policy.prune_backups(backups)
    ids = {b.backup_id for b in kept}
    assert ids == {"b2", "b3"}


def test_retention_prune_by_age_and_count() -> None:
    now = _dt.datetime.now(tz=_dt.timezone.utc)
    backups = [
        make_record("b1", now - _dt.timedelta(days=100)),
        make_record("b2", now - _dt.timedelta(days=80)),
        make_record("b3", now - _dt.timedelta(days=10)),
        make_record("b4", now - _dt.timedelta(days=5)),
    ]
    policy = BackupRetentionPolicy(
        max_age=_dt.timedelta(days=90),
        max_count=2,
    )
    kept = policy.prune_backups(backups)
    ids = {b.backup_id for b in kept}
    # After age filter: b2, b3, b4. Then max_count=2 => b3,b4
    assert ids == {"b3", "b4"}


def test_retention_empty() -> None:
    policy = BackupRetentionPolicy(max_age=_dt.timedelta(days=30))
    assert policy.prune_backups([]) == []


def test_retention_max_count_zero() -> None:
    now = _dt.datetime.now(tz=_dt.timezone.utc)
    backups = [make_record("b1", now)]
    policy = BackupRetentionPolicy(max_count=0)  # no limit
    kept = policy.prune_backups(backups)
    assert kept == backups


# ---------------------------------------------------------------------------
# BackupPolicy serialization
# ---------------------------------------------------------------------------


def test_policy_roundtrip(sample_policy: BackupPolicy) -> None:
    data = sample_policy.to_dict()
    restored = BackupPolicy.from_dict(data)
    assert restored.name == sample_policy.name
    assert restored.schedule is not None
    assert restored.schedule.interval == sample_policy.schedule.interval
    assert restored.scope is not None
    assert restored.scope.name == sample_policy.scope.name
    assert restored.encryption is not None
    assert restored.encryption.required == sample_policy.encryption.required
    assert restored.encryption.algorithm == sample_policy.encryption.algorithm
    assert restored.retention is not None
    assert restored.retention.max_age == sample_policy.retention.max_age
    assert restored.retention.max_count == sample_policy.retention.max_count
    assert restored.restore_test_schedule is not None
    assert restored.restore_test_schedule.interval == sample_policy.restore_test_schedule.interval
    assert len(restored.key_dependencies) == len(sample_policy.key_dependencies)
    assert restored.key_dependencies[0].key_id == sample_policy.key_dependencies[0].key_id
    assert restored.audit_evidence is not None
    assert restored.audit_evidence.enabled == sample_policy.audit_evidence.enabled


# ---------------------------------------------------------------------------
# DeploymentBackupPolicyEnforcer tests
# ---------------------------------------------------------------------------


def test_enforcer_valid_backup(sample_policy: BackupPolicy, key_store_with_keys: KeyManagementStore) -> None:
    enforcer = DeploymentBackupPolicyEnforcer(sample_policy, key_store=key_store_with_keys)
    result = enforcer.validate_backup_request(
        requested_scope="all",
        encryption_enabled=True,
        encryption_algorithm="HMAC-SHA256",
    )
    assert result.allowed is True


def test_enforcer_invalid_scope(sample_policy: BackupPolicy, key_store_with_keys: KeyManagementStore) -> None:
    enforcer = DeploymentBackupPolicyEnforcer(sample_policy, key_store=key_store_with_keys)
    result = enforcer.validate_backup_request(requested_scope="intents")  # "intents" is subset of "all", should be allowed
    assert result.allowed is True

    # But a scope that is not in the policy's allowed stores? In this case,
    # policy scope is "all", so any valid scope is allowed.
    result2 = enforcer.validate_backup_request(requested_scope="capsules")
    assert result2.allowed is True

    # Unknown scope
    with pytest.raises(UnknownScopeError):
        enforcer.validate_backup_request(requested_scope="nonexistent")


def test_enforcer_missing_encryption(sample_policy: BackupPolicy, key_store_with_keys: KeyManagementStore) -> None:
    enforcer = DeploymentBackupPolicyEnforcer(sample_policy, key_store=key_store_with_keys)
    result = enforcer.validate_backup_request(
        requested_scope="all",
        encryption_enabled=False,
    )
    assert result.allowed is False
    assert "Encryption is required" in result.reason


def test_enforcer_encryption_algorithm_mismatch(sample_policy: BackupPolicy, key_store_with_keys: KeyManagementStore) -> None:
    enforcer = DeploymentBackupPolicyEnforcer(sample_policy, key_store=key_store_with_keys)
    result = enforcer.validate_backup_request(
        requested_scope="all",
        encryption_enabled=True,
        encryption_algorithm="AES-256-GCM",
    )
    assert result.allowed is False
    assert "algorithm mismatch" in result.reason.lower()


def test_enforcer_missing_key_dependency(
    sample_policy: BackupPolicy,
    key_store_with_keys: KeyManagementStore,
) -> None:
    # Add a dependency on a key that does not exist
    policy = copy.deepcopy(sample_policy)
    policy.key_dependencies.append(KeyDependency(key_id="missing_key", purpose="signing"))
    enforcer = DeploymentBackupPolicyEnforcer(policy, key_store=key_store_with_keys)
    result = enforcer.validate_backup_request(
        requested_scope="all",
        encryption_enabled=True,
        encryption_algorithm="HMAC-SHA256",
    )
    assert result.allowed is False
    assert "missing_keys" in result.details
    assert "missing_key" in result.details["missing_keys"]


def test_enforcer_no_key_store(sample_policy: BackupPolicy) -> None:
    # Without a key store, it should not fail on key dependencies (just warn)
    enforcer = DeploymentBackupPolicyEnforcer(sample_policy, key_store=None)
    result = enforcer.validate_backup_request(
        requested_scope="all",
        encryption_enabled=True,
        encryption_algorithm="HMAC-SHA256",
    )
    assert result.allowed is True


def test_enforcer_restore_test_due(sample_policy: BackupPolicy) -> None:
    enforcer = DeploymentBackupPolicyEnforcer(sample_policy)
    now = _dt.datetime.now(tz=_dt.timezone.utc)
    # Set restore_test_schedule start to now - 10 days, interval 7 days
    policy = copy.deepcopy(sample_policy)
    policy.restore_test_schedule = BackupSchedule(
        interval=_dt.timedelta(days=7),
        start_at=now - _dt.timedelta(days=10),
    )
    enforcer = DeploymentBackupPolicyEnforcer(policy)
    is_due, next_time = enforcer.check_restore_test_due(after=now)
    # After 1 day from start, first run is at start+7 days = now - 3 days, which is in past, so due
    assert is_due is True


def test_enforcer_restore_test_not_due(sample_policy: BackupPolicy) -> None:
    now = _dt.datetime.now(tz=_dt.timezone.utc)
    policy = copy.deepcopy(sample_policy)
    policy.restore_test_schedule = BackupSchedule(
        interval=_dt.timedelta(days=7),
        start_at=now + _dt.timedelta(days=1),  # start in future
    )
    enforcer = DeploymentBackupPolicyEnforcer(policy)
    is_due, next_time = enforcer.check_restore_test_due(after=now)
    assert is_due is False
    assert next_time is not None
    assert next_time > now


def test_enforcer_no_restore_schedule(sample_policy: BackupPolicy) -> None:
    policy = copy.deepcopy(sample_policy)
    policy.restore_test_schedule = None
    enforcer = DeploymentBackupPolicyEnforcer(policy)
    is_due, next_time = enforcer.check_restore_test_due()
    assert is_due is False
    assert next_time is None


# ---------------------------------------------------------------------------
# Edge case: policy with no scope defined
# ---------------------------------------------------------------------------


def test_policy_no_scope_allows_any() -> None:
    policy = BackupPolicy(
        name="flexible",
        scope=None,
        encryption=None,
    )
    enforcer = DeploymentBackupPolicyEnforcer(policy, key_store=None)
    result = enforcer.validate_backup_request(requested_scope="all")
    assert result.allowed is True
    result2 = enforcer.validate_backup_request(requested_scope="intents")
    assert result2.allowed is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
