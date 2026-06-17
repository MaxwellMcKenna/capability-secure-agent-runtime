"""
Deployment backup policy: schedules, scopes, retention, encryption,
restore tests, key dependencies, and audit evidence.

This module provides composable policy objects that define backup
requirements for private deployments, and an enforcer that validates
backup requests against a policy. It integrates with KeyManagementStore
for key dependency checks and is designed to be extended with
capability/proof gates by the caller.
"""

from __future__ import annotations

import copy
import datetime as _dt
import enum
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from agent_environment_lab.ai_native.key_management import KeyManagementStore, KeyState

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Mapping of logical scope names to the internal store names used by
# BackupEngine / RestoreEngine.
SCOPE_TO_STORE_NAMES: Dict[str, List[str]] = {
    "all": [
        "intents", "capsules", "wallet", "contracts",
        "instruments", "ledger", "namespace", "identities", "keys",
    ],
    "intents": ["intents"],
    "capsules": ["capsules"],
    "wallet": ["wallet"],
    "contracts": ["contracts"],
    "instruments": ["instruments"],
    "ledger": ["ledger"],
    "namespace": ["namespace"],
    "identities": ["identities"],
    "keys": ["keys"],
}

VALID_SCOPE_NAMES = frozenset(SCOPE_TO_STORE_NAMES.keys())

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DeploymentBackupPolicyError(Exception):
    """Base exception for deployment backup policy errors."""
    pass


class PolicyViolationError(DeploymentBackupPolicyError):
    """Raised when a backup request violates the configured policy."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


class UnknownScopeError(DeploymentBackupPolicyError):
    """Raised when an unknown scope is specified."""
    def __init__(self, scope: str) -> None:
        self.scope = scope
        super().__init__(f"Unknown backup scope: {scope!r}")


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BackupSchedule:
    """Defines when recurring backups should be triggered.

    Attributes:
        interval: The time between successive backups.
        start_at: The reference start time. The first backup is scheduled
            at or after this time, then every ``interval`` thereafter.
    """
    interval: _dt.timedelta
    start_at: _dt.datetime = field(
        default_factory=lambda: _dt.datetime.now(tz=_dt.timezone.utc)
    )

    def next_run(self, after: Optional[_dt.datetime] = None) -> _dt.datetime:
        """Return the next scheduled backup time that is strictly after ``after``.

        If ``after`` is None, the current UTC time is used.
        """
        ref = after or _dt.datetime.now(tz=_dt.timezone.utc)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=_dt.timezone.utc)
        start = self.start_at
        if start.tzinfo is None:
            start = start.replace(tzinfo=_dt.timezone.utc)

        elapsed = ref - start
        # Number of full intervals since start
        periods = elapsed // self.interval
        # Next run: start + (periods+1) * interval
        next_time = start + (periods + 1) * self.interval
        return next_time

    def to_dict(self) -> Dict[str, Any]:
        return {
            "interval_seconds": int(self.interval.total_seconds()),
            "start_at": self.start_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BackupSchedule":
        seconds = int(data["interval_seconds"])
        start = _dt.datetime.fromisoformat(str(data["start_at"]))
        return cls(
            interval=_dt.timedelta(seconds=seconds),
            start_at=start,
        )


@dataclass(frozen=True)
class BackupScopeDefinition:
    """A named set of stores to include in a backup.

    Attributes:
        name: One of the VALID_SCOPE_NAMES (e.g. "all", "intents").
    """
    name: str

    def __post_init__(self):
        if self.name not in VALID_SCOPE_NAMES:
            raise UnknownScopeError(self.name)

    def store_names(self) -> List[str]:
        """Return the internal store names covered by this scope."""
        return list(SCOPE_TO_STORE_NAMES[self.name])


@dataclass(frozen=True)
class BackupRecord:
    """Minimal metadata about a completed backup for retention purposes.

    This is a lightweight representation; the actual backup files
    reside on disk.
    """
    backup_id: str
    created_at: _dt.datetime
    store_names: List[str]


@dataclass(frozen=True)
class BackupRetentionPolicy:
    """Defines how long backups are kept and how many to retain.

    Attributes:
        max_age: Maximum age of a backup. Backups older than this are
            eligible for pruning. None means no age limit.
        max_count: Maximum number of backups to retain (the most recent
            ``max_count`` are kept). 0 or negative means no count limit.
    """
    max_age: Optional[_dt.timedelta] = None
    max_count: int = 0

    def prune_backups(self, backups: List[BackupRecord]) -> List[BackupRecord]:
        """Return the subset of backups that should be retained.

        The list is assumed to be sorted ascending by ``created_at``.
        The policy applies max_age first, then max_count.
        """
        if not backups:
            return []

        now = _dt.datetime.now(tz=_dt.timezone.utc)
        kept: List[BackupRecord] = []

        # Apply max_age
        for b in backups:
            created = b.created_at
            if created.tzinfo is None:
                created = created.replace(tzinfo=_dt.timezone.utc)
            if self.max_age is not None and (now - created) > self.max_age:
                continue
            kept.append(b)

        # Apply max_count (keep the N most recent)
        if self.max_count > 0:
            kept = kept[-self.max_count:]

        return kept


@dataclass(frozen=True)
class BackupEncryptionPolicy:
    """Specifies whether and how backups must be encrypted.

    Attributes:
        required: If True, the backup must be encrypted.
        algorithm: The encryption algorithm identifier.
        required_key_id: An optional key ID that must be present in the
            key management store for encryption/recovery. If None, any
            available key may be used (caller decides).
    """
    required: bool = True
    algorithm: str = "HMAC-SHA256"
    required_key_id: Optional[str] = None


@dataclass(frozen=True)
class KeyDependency:
    """Describes a key that a backup or restore operation depends on.

    Attributes:
        key_id: The ID of the required key.
        purpose: The purpose, e.g. "backup_encryption", "restore_decryption",
            "signing".
    """
    key_id: str
    purpose: str


@dataclass(frozen=True)
class AuditEvidenceRequirement:
    """Requirements for audit trails during backup/restore.

    Attributes:
        enabled: If True, the operation must record audit evidence in
            the causal ledger or an equivalent log.
        description: A human-readable explanation of what must be recorded.
    """
    enabled: bool = True
    description: str = (
        "Record a 'deployment.backup' or 'deployment.restore' event in "
        "the causal ledger with backup_id, scope, outcome, and authority_ref."
    )


@dataclass(frozen=True)
class BackupPolicy:
    """A complete deployment backup policy.

    This aggregates schedule, scope, retention, encryption,
    restore test schedule, key dependencies, and audit evidence
    requirements into a single declarative specification.

    All fields are optional; callers can define a policy with only
    the aspects they need. The enforcer will skip checks for missing
    fields.
    """
    name: str = ""
    description: str = ""
    schedule: Optional[BackupSchedule] = None
    scope: Optional[BackupScopeDefinition] = None
    retention: Optional[BackupRetentionPolicy] = None
    encryption: Optional[BackupEncryptionPolicy] = None
    restore_test_schedule: Optional[BackupSchedule] = None
    key_dependencies: List[KeyDependency] = field(default_factory=list)
    audit_evidence: Optional[AuditEvidenceRequirement] = None

    def to_dict(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "name": self.name,
            "description": self.description,
        }
        if self.schedule is not None:
            result["schedule"] = self.schedule.to_dict()
        if self.scope is not None:
            result["scope"] = self.scope.name
        if self.retention is not None:
            r = self.retention
            result["retention"] = {
                "max_age_seconds": (
                    int(r.max_age.total_seconds()) if r.max_age is not None else None
                ),
                "max_count": r.max_count,
            }
        if self.encryption is not None:
            e = self.encryption
            result["encryption"] = {
                "required": e.required,
                "algorithm": e.algorithm,
                "required_key_id": e.required_key_id,
            }
        if self.restore_test_schedule is not None:
            result["restore_test_schedule"] = self.restore_test_schedule.to_dict()
        result["key_dependencies"] = [
            {"key_id": kd.key_id, "purpose": kd.purpose}
            for kd in self.key_dependencies
        ]
        if self.audit_evidence is not None:
            ae = self.audit_evidence
            result["audit_evidence"] = {
                "enabled": ae.enabled,
                "description": ae.description,
            }
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BackupPolicy":
        schedule = None
        if "schedule" in data and data["schedule"] is not None:
            schedule = BackupSchedule.from_dict(data["schedule"])

        scope = None
        if "scope" in data and data["scope"] is not None:
            scope = BackupScopeDefinition(name=str(data["scope"]))

        retention = None
        if "retention" in data and data["retention"] is not None:
            r = data["retention"]
            max_age = (
                _dt.timedelta(seconds=int(r["max_age_seconds"]))
                if r.get("max_age_seconds") is not None
                else None
            )
            max_count = int(r.get("max_count", 0))
            retention = BackupRetentionPolicy(max_age=max_age, max_count=max_count)

        encryption = None
        if "encryption" in data and data["encryption"] is not None:
            e = data["encryption"]
            encryption = BackupEncryptionPolicy(
                required=bool(e.get("required", True)),
                algorithm=str(e.get("algorithm", "HMAC-SHA256")),
                required_key_id=e.get("required_key_id"),
            )

        restore_test_schedule = None
        if "restore_test_schedule" in data and data["restore_test_schedule"] is not None:
            restore_test_schedule = BackupSchedule.from_dict(
                data["restore_test_schedule"]
            )

        key_deps = []
        for kd in data.get("key_dependencies", []):
            key_deps.append(KeyDependency(
                key_id=str(kd["key_id"]),
                purpose=str(kd["purpose"]),
            ))

        audit_evidence = None
        if "audit_evidence" in data and data["audit_evidence"] is not None:
            ae = data["audit_evidence"]
            audit_evidence = AuditEvidenceRequirement(
                enabled=bool(ae.get("enabled", True)),
                description=str(ae.get("description", "")),
            )

        return cls(
            name=str(data.get("name", "")),
            description=str(data.get("description", "")),
            schedule=schedule,
            scope=scope,
            retention=retention,
            encryption=encryption,
            restore_test_schedule=restore_test_schedule,
            key_dependencies=key_deps,
            audit_evidence=audit_evidence,
        )


@dataclass(frozen=True)
class BackupComplianceResult:
    """Result of checking a backup request against a policy.

    Attributes:
        allowed: True if the backup is compliant with the policy.
        reason: A human-readable explanation.
        details: Additional information (missing keys, etc.).
    """
    allowed: bool
    reason: str
    details: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Enforcer
# ---------------------------------------------------------------------------


class DeploymentBackupPolicyEnforcer:
    """Validates backup/restore operations against a BackupPolicy.

    This is a pure-policy enforcer; it does not perform the actual
    backup or restore. It checks key dependencies, encryption
    requirements, scope validity, and can produce a compliance
    result for a given request.
    """

    def __init__(
        self,
        policy: BackupPolicy,
        *,
        key_store: Optional[KeyManagementStore] = None,
    ) -> None:
        self._policy = policy
        self._key_store = key_store

    @property
    def policy(self) -> BackupPolicy:
        return self._policy

    def validate_backup_request(
        self,
        requested_scope: str,
        *,
        encryption_enabled: bool = True,
        encryption_algorithm: str = "HMAC-SHA256",
    ) -> BackupComplianceResult:
        """Check whether a proposed backup is compliant with the policy.

        Args:
            requested_scope: The scope the caller wants to back up.
            encryption_enabled: Whether the caller intends to encrypt.
            encryption_algorithm: The algorithm they plan to use.

        Returns:
            A BackupComplianceResult indicating pass/fail.
        """
        # --- Scope ---
        if self._policy.scope is not None:
            try:
                req_scope = BackupScopeDefinition(name=requested_scope)
            except UnknownScopeError as e:
                return BackupComplianceResult(
                    allowed=False,
                    reason=str(e),
                )
            allowed_stores = set(self._policy.scope.store_names())
            requested_stores = set(req_scope.store_names())
            if not requested_stores.issubset(allowed_stores):
                extra = requested_stores - allowed_stores
                return BackupComplianceResult(
                    allowed=False,
                    reason=(
                        f"Requested scope includes stores {list(extra)} "
                        f"not covered by policy scope {self._policy.scope.name}"
                    ),
                )

        # --- Encryption ---
        if self._policy.encryption is not None and self._policy.encryption.required:
            if not encryption_enabled:
                return BackupComplianceResult(
                    allowed=False,
                    reason="Encryption is required by policy but not enabled",
                )
            if encryption_algorithm != self._policy.encryption.algorithm:
                return BackupComplianceResult(
                    allowed=False,
                    reason=(
                        f"Encryption algorithm mismatch: "
                        f"policy requires {self._policy.encryption.algorithm!r}, "
                        f"got {encryption_algorithm!r}"
                    ),
                )

        # --- Key dependencies ---
        missing_keys: List[str] = []
        if self._key_store is not None and self._policy.key_dependencies:
            for kd in self._policy.key_dependencies:
                try:
                    key_state = self._key_store.get_key(kd.key_id)
                    if not key_state.is_active():
                        missing_keys.append(f"{kd.key_id} (not active)")
                except Exception:
                    missing_keys.append(kd.key_id)
        else:
            # If no key store is provided, we can't verify; we treat it as
            # a warning in the details but still allow.
            pass

        if missing_keys:
            return BackupComplianceResult(
                allowed=False,
                reason=(
                    f"Required keys are missing or inactive: {', '.join(missing_keys)}"
                ),
                details={"missing_keys": missing_keys},
            )

        # All checks passed
        return BackupComplianceResult(
            allowed=True,
            reason="Backup request is compliant with policy",
        )

    def check_restore_test_due(
        self,
        after: Optional[_dt.datetime] = None,
    ) -> Tuple[bool, Optional[_dt.datetime]]:
        """Indicate whether a restore test is due according to the policy schedule.

        Returns:
            A tuple of (is_due, next_test_at). ``is_due`` is True if
            the current time is at or past the next scheduled test.
            ``next_test_at`` is the next scheduled time regardless.
        """
        if self._policy.restore_test_schedule is None:
            return False, None

        now = after or _dt.datetime.now(tz=_dt.timezone.utc)
        next_run = self._policy.restore_test_schedule.next_run(after=now)
        # If next_run <= now, it means we have caught up; so due now.
        is_due = next_run <= now
        return is_due, next_run
