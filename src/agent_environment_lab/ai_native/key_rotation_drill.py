"""
Key rotation drill: orchestrate rotation, revocation, recovery,
trust-domain update, and stale key rejection drills.

Uses the existing KeyManagementStore and SignedIdentityStore to run
drill scenarios and produce a DrillReport with state transitions.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.key_management import (
    BackupVerificationError,
    KeyExpiredError,
    KeyManagementError,
    KeyManagementStore,
    KeyMaterial,
    KeyNotFoundError,
    KeyPolicy,
    KeyRecoveryError,
    KeyRevocationRecord,
    KeyRevokedError,
    KeyRotationError,
    KeyRotationRecord,
    KeyState,
    PolicyDeniedError,
)
from agent_environment_lab.ai_native.signed_identity import (
    DuplicateAgentError,
    SignedIdentity,
    SignedIdentityError,
    SignedIdentityStore,
    UnknownAgentError,
)


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class DrillAction(str, Enum):
    ROTATE_KEY = "rotate_key"
    REVOKE_KEY = "revoke_key"
    BACKUP_KEY = "backup_key"
    RECOVER_KEY = "recover_key"
    VERIFY_SIGNATURE = "verify_signature"
    UPDATE_TRUST_DOMAIN = "update_trust_domain"
    CHECK_KEY_STATE = "check_key_state"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DrillStep:
    step_id: int
    action: DrillAction
    params: Dict[str, Any] = field(default_factory=dict)
    expected: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class DrillStepResult:
    step_id: int
    action: DrillAction
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass(frozen=True)
class DrillReport:
    drill_id: str
    steps: List[DrillStepResult] = field(default_factory=list)
    overall_success: bool = False
    errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "drill_id": self.drill_id,
            "steps": [asdict(step) for step in self.steps],
            "overall_success": self.overall_success,
            "errors": self.errors,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> DrillReport:
        steps = [
            DrillStepResult(
                step_id=s["step_id"],
                action=DrillAction(s["action"]),
                passed=s["passed"],
                details=s.get("details", {}),
                error=s.get("error"),
            )
            for s in raw.get("steps", [])
        ]
        return cls(
            drill_id=raw["drill_id"],
            steps=steps,
            overall_success=raw["overall_success"],
            errors=raw.get("errors", []),
        )


# ---------------------------------------------------------------------------
# KeyRotationDrill
# ---------------------------------------------------------------------------


class KeyRotationDrill:
    """Orchestrates key rotation, revocation, recovery, and trust-domain drills.

    Wraps KeyManagementStore and SignedIdentityStore and applies optional
    policy_check to sensitive operations.
    """

    def __init__(
        self,
        key_store: KeyManagementStore,
        identity_store: SignedIdentityStore,
        *,
        policy_check: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        drill_id: Optional[str] = None,
    ) -> None:
        self.key_store = key_store
        self.identity_store = identity_store
        self.policy_check = policy_check
        self.drill_id = drill_id or f"drill-{uuid.uuid4().hex[:8]}"
        self._steps: List[DrillStepResult] = []
        self._errors: List[str] = []

    # ---- Helpers ----

    def _add_result(self, step_id: int, action: DrillAction, passed: bool,
                    details: Optional[Dict] = None, error: Optional[str] = None) -> DrillStepResult:
        res = DrillStepResult(step_id=step_id, action=action, passed=passed,
                              details=details or {}, error=error)
        self._steps.append(res)
        if not passed and error:
            self._errors.append(error)
        return res

    def _next_id(self) -> int:
        return len(self._steps) + 1

    # ---- Drill methods ----

    def create_test_keys(self, owner: str = "drill_owner",
                         purpose: str = "drill") -> Tuple[KeyState, KeyState]:
        """Create two keys for drill purposes.

        Returns (key1, key2).  key1 is intended for rotation/recovery drills,
        key2 for revocation drills.
        """
        key1 = self.key_store.create_key(
            owner=owner, purpose=purpose, key_type="Ed25519",
            key_id="drill_key1", metadata={"drill": "rotation"},
        )
        key2 = self.key_store.create_key(
            owner=owner, purpose=purpose, key_type="Ed25519",
            key_id="drill_key2", metadata={"drill": "revocation"},
        )
        return key1, key2

    def rotate_key(self, key_id: str, *,
                   reason: str = "drill rotation",
                   new_seed: Optional[bytes] = None,
                   backup_recovery_key: Optional[bytes] = None,
                   ) -> DrillStepResult:
        step_id = self._next_id()
        params = {"key_id": key_id, "reason": reason}
        try:
            new_key, record = self.key_store.rotate_key(
                key_id,
                reason=reason,
                new_seed=new_seed,
                backup_recovery_key=backup_recovery_key,
                policy_check=self.policy_check,
            )
            details = {
                "new_key_id": new_key.key_id,
                "rotation_id": record.rotation_id,
                "old_key_state": "rotated",
            }
            return self._add_result(step_id, DrillAction.ROTATE_KEY, True, details)
        except (KeyNotFoundError, KeyRevokedError, KeyRotationError, PolicyDeniedError) as e:
            return self._add_result(step_id, DrillAction.ROTATE_KEY, False, error=str(e))

    def revoke_key(self, key_id: str, *,
                   reason: str = "drill revocation",
                   proof_ref: Optional[str] = None) -> DrillStepResult:
        step_id = self._next_id()
        try:
            record = self.key_store.revoke_key(
                key_id, reason=reason, proof_ref=proof_ref,
                policy_check=self.policy_check,
            )
            details = {"revocation_id": record.revocation_id}
            return self._add_result(step_id, DrillAction.REVOKE_KEY, True, details)
        except (KeyNotFoundError, KeyRevokedError, PolicyDeniedError, ValueError) as e:
            return self._add_result(step_id, DrillAction.REVOKE_KEY, False, error=str(e))

    def backup_key(self, key_id: str, recovery_key: bytes,
                   ttl_seconds: Optional[int] = None) -> DrillStepResult:
        step_id = self._next_id()
        try:
            envelope = self.key_store.backup_key(
                key_id, recovery_key,
                ttl_seconds=ttl_seconds,
                policy_check=self.policy_check,
            )
            details = {"envelope_id": envelope.envelope_id}
            return self._add_result(step_id, DrillAction.BACKUP_KEY, True, details)
        except (KeyNotFoundError, PolicyDeniedError, KeyManagementError) as e:
            return self._add_result(step_id, DrillAction.BACKUP_KEY, False, error=str(e))

    def recover_key(self, envelope_id: str, recovery_key: bytes) -> DrillStepResult:
        step_id = self._next_id()
        try:
            key_material = self.key_store.recover_key(
                envelope_id, recovery_key,
                policy_check=self.policy_check,
            )
            details = {"key_type": key_material.key_type, "public_key_hex": key_material.public_key.hex()}
            return self._add_result(step_id, DrillAction.RECOVER_KEY, True, details)
        except (KeyRecoveryError, BackupVerificationError, PolicyDeniedError) as e:
            return self._add_result(step_id, DrillAction.RECOVER_KEY, False, error=str(e))

    def verify_signature(self, key_id: str, payload: Any = "drill",
                         signature_hex: Optional[str] = None,
                         allow_rotated_keys: bool = True,
                         expect_valid: bool = True) -> DrillStepResult:
        """Verify a signature against the given key.

        If ``signature_hex`` is not provided, the key is used to sign the
        payload first (only works if the key is still available and active).
        """
        step_id = self._next_id()
        try:
            if signature_hex is None:
                # use key to sign
                signature_hex = self.key_store.sign(key_id, payload,
                                                  policy_check=self.policy_check)
            valid = self.key_store.verify(key_id, payload, signature_hex,
                                          allow_rotated_keys=allow_rotated_keys)
        except (KeyNotFoundError, KeyRevokedError, KeyExpiredError, PolicyDeniedError) as e:
            return self._add_result(step_id, DrillAction.VERIFY_SIGNATURE, False, error=str(e))
        if valid != expect_valid:
            return self._add_result(step_id, DrillAction.VERIFY_SIGNATURE, False,
                                    details={"valid": valid, "expected": expect_valid},
                                    error="verification result mismatch")
        return self._add_result(step_id, DrillAction.VERIFY_SIGNATURE, True, details={"valid": valid})

    def check_key_state(self, key_id: str, expected_state: str) -> DrillStepResult:
        step_id = self._next_id()
        try:
            key_state = self.key_store.get_key(key_id)
        except KeyNotFoundError as e:
            return self._add_result(step_id, DrillAction.CHECK_KEY_STATE, False, error=str(e))
        if key_state.state != expected_state:
            return self._add_result(step_id, DrillAction.CHECK_KEY_STATE, False,
                                    details={"state": key_state.state, "expected": expected_state},
                                    error="key state mismatch")
        return self._add_result(step_id, DrillAction.CHECK_KEY_STATE, True, details={"state": key_state.state})

    def update_trust_domain(self, old_agent_id: str, new_agent_id: str,
                            new_trust_domain: str,
                            display_name: str = "drill-agent") -> DrillStepResult:
        """Simulate moving an agent to a new trust domain.

        Creates a new identity in the new domain and removes the old one.
        """
        step_id = self._next_id()
        try:
            # ensure old exists
            old_identity = self.identity_store.get(old_agent_id)
            # create new identity
            new_identity = self.identity_store.create_identity(
                new_agent_id, display_name,
                trust_domain=new_trust_domain,
            )
            # delete old identity
            self.identity_store.delete_identity(old_agent_id)
            details = {"old_agent_id": old_agent_id, "new_agent_id": new_agent_id,
                       "new_trust_domain": new_identity.trust_domain}
            return self._add_result(step_id, DrillAction.UPDATE_TRUST_DOMAIN, True, details)
        except (UnknownAgentError, DuplicateAgentError, SignedIdentityError) as e:
            return self._add_result(step_id, DrillAction.UPDATE_TRUST_DOMAIN, False, error=str(e))

    # ---- Report ----

    def report(self) -> DrillReport:
        return DrillReport(
            drill_id=self.drill_id,
            steps=list(self._steps),
            overall_success=all(s.passed for s in self._steps),
            errors=list(self._errors),
        )


# ---- Convenience function ----

def run_standard_drill(
    key_store: KeyManagementStore,
    identity_store: SignedIdentityStore,
    policy_check: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    owner: str = "drill_owner",
    purpose: str = "drill",
    trust_domain: str = "local",
) -> DrillReport:
    """Run a full standard key rotation drill and return a report."""
    drill = KeyRotationDrill(key_store, identity_store,
                             policy_check=policy_check,
                             drill_id="drill-standard")

    # Create keys
    key1, key2 = drill.create_test_keys(owner, purpose)

    # Create an identity
    identity = identity_store.create_identity(
        "drill_agent", "Drill Agent", trust_domain=trust_domain,
    )

    # Capture a signature from key1 *before* rotation
    pre_signature = key_store.sign("drill_key1", "drill")

    # Step 1: Rotate key1
    drill.rotate_key("drill_key1")

    # Step 2: Verify key1 is now rotated
    drill.check_key_state("drill_key1", "rotated")

    # Step 3: Revoke key2
    drill.revoke_key("drill_key2", reason="drill revocation")

    # Step 4: Verify key2 is revoked
    drill.check_key_state("drill_key2", "revoked")

    # Step 5: Backup key1 with a recovery key (must be 32 bytes)
    recovery_key = b"drill-recovery-key-32bytes!!1"  # 32 bytes
    backup_res = drill.backup_key("drill_key1", recovery_key)
    if backup_res.passed:
        envelope_id = backup_res.details.get("envelope_id", "")

        # Step 6: Recover from backup
        if envelope_id:
            drill.recover_key(envelope_id, recovery_key)

    # Step 7: Verify the pre-rotation signature using the rotated key
    # still within its grace period.
    drill.verify_signature("drill_key1", signature_hex=pre_signature, expect_valid=True)

    # Step 8: Update trust domain
    drill.update_trust_domain("drill_agent", "drill_agent_prod", "production")

    return drill.report()
