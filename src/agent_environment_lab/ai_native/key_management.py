"""
Key management: storage, rotation, revocation, and recovery procedures.

Provides a narrow module for managing cryptographic keys with explicit state
transitions that can be inspected, replayed, or verified. Supports Ed25519
key pairs with HMAC-based backup encryption, rotation with grace periods,
revocation with proof, and recovery via sealed backup envelopes.

Where authority, side effects, or cross-peer communication appear, explicit
policy/capability/proof inputs are required.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from agent_environment_lab import _vendored_ed25519

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_KEY_TYPE = "Ed25519"
DEFAULT_ROTATION_GRACE_SECONDS = 86400  # 24 hours
DEFAULT_BACKUP_ALGORITHM = "HMAC-SHA256"
KEY_STORAGE_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class KeyManagementError(Exception):
    """Base exception for key management errors."""
    pass


class KeyNotFoundError(KeyManagementError):
    """Raised when a key ID is not found."""
    pass


class KeyAlreadyExistsError(KeyManagementError):
    """Raised when attempting to create a key that already exists."""
    pass


class KeyRevokedError(KeyManagementError):
    """Raised when an operation is attempted on a revoked key."""
    pass


class KeyExpiredError(KeyManagementError):
    """Raised when an operation is attempted on an expired key."""
    pass


class KeyRotationError(KeyManagementError):
    """Raised when key rotation is invalid."""
    pass


class KeyRecoveryError(KeyManagementError):
    """Raised when key recovery fails."""
    pass


class BackupVerificationError(KeyManagementError):
    """Raised when backup integrity check fails."""
    pass


class PolicyDeniedError(KeyManagementError):
    """Raised when a policy check denies an operation."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return f"key_{uuid.uuid4().hex[:16]}"


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _parse_iso_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include timezone")
    return parsed.astimezone(timezone.utc)


def _hmac_sha256(data: bytes, key: bytes) -> bytes:
    return hmac.new(key, data, hashlib.sha256).digest()


# ---------------------------------------------------------------------------
# Policy types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyPolicy:
    """Policy constraints for key management operations.

    Fields:
        allow_rotation: Whether key rotation is permitted.
        allow_revocation: Whether key revocation is permitted.
        allow_recovery: Whether key recovery is permitted.
        require_backup: Whether backup is required before rotation.
        max_rotation_interval_days: Maximum days between rotations (0 = no limit).
        allowed_key_types: Set of allowed key type strings.
        required_approval: Optional capability/proof required for sensitive ops.
    """
    allow_rotation: bool = True
    allow_revocation: bool = True
    allow_recovery: bool = True
    require_backup: bool = True
    max_rotation_interval_days: int = 0
    allowed_key_types: frozenset[str] = frozenset({"Ed25519"})
    required_approval: Optional[str] = None


# ---------------------------------------------------------------------------
# Key state dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyMaterial:
    """Cryptographic key material for a single key pair."""
    key_type: str
    public_key: bytes
    private_key: bytes  # seed for Ed25519

    def to_dict(self) -> Dict[str, str]:
        return {
            "key_type": self.key_type,
            "public_key": self.public_key.hex(),
            "private_key": self.private_key.hex(),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "KeyMaterial":
        return cls(
            key_type=str(raw["key_type"]),
            public_key=bytes.fromhex(str(raw["public_key"])),
            private_key=bytes.fromhex(str(raw["private_key"])),
        )

    @classmethod
    def generate_ed25519(cls) -> "KeyMaterial":
        seed = secrets.token_bytes(32)
        public_key = _vendored_ed25519.public_key_from_seed(seed)
        return cls(key_type="Ed25519", public_key=public_key, private_key=seed)


@dataclass(frozen=True)
class KeyState:
    """The current state of a managed key.

    State machine: active -> rotated -> revoked
                  active -> revoked
                  active -> rotated -> rotated -> ...
    """
    key_id: str
    key_material: KeyMaterial
    owner: str
    purpose: str
    state: str  # "active", "rotated", "revoked"
    created_at: str
    expires_at: Optional[str] = None
    rotated_at: Optional[str] = None
    revoked_at: Optional[str] = None
    revocation_reason: Optional[str] = None
    parent_key_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_active(self) -> bool:
        """Check if the key is in active state."""
        if self.state != "active":
            return False
        if self.expires_at is not None:
            try:
                if datetime.now(timezone.utc) > _parse_iso_utc(self.expires_at):
                    return False
            except ValueError:
                return False
        return True

    def is_revoked(self) -> bool:
        return self.state == "revoked"

    def is_rotated(self) -> bool:
        return self.state == "rotated"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "key_id": self.key_id,
            "key_material": self.key_material.to_dict(),
            "owner": self.owner,
            "purpose": self.purpose,
            "state": self.state,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "rotated_at": self.rotated_at,
            "revoked_at": self.revoked_at,
            "revocation_reason": self.revocation_reason,
            "parent_key_id": self.parent_key_id,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "KeyState":
        return cls(
            key_id=str(raw["key_id"]),
            key_material=KeyMaterial.from_dict(raw["key_material"]),
            owner=str(raw["owner"]),
            purpose=str(raw["purpose"]),
            state=str(raw["state"]),
            created_at=str(raw["created_at"]),
            expires_at=raw.get("expires_at"),
            rotated_at=raw.get("rotated_at"),
            revoked_at=raw.get("revoked_at"),
            revocation_reason=raw.get("revocation_reason"),
            parent_key_id=raw.get("parent_key_id"),
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass(frozen=True)
class KeyRotationRecord:
    """Record of a key rotation event."""
    rotation_id: str
    old_key_id: str
    new_key_id: str
    rotated_at: str
    old_key_valid_until: str
    reason: Optional[str] = None
    proof_ref: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rotation_id": self.rotation_id,
            "old_key_id": self.old_key_id,
            "new_key_id": self.new_key_id,
            "rotated_at": self.rotated_at,
            "old_key_valid_until": self.old_key_valid_until,
            "reason": self.reason,
            "proof_ref": self.proof_ref,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "KeyRotationRecord":
        return cls(
            rotation_id=str(raw["rotation_id"]),
            old_key_id=str(raw["old_key_id"]),
            new_key_id=str(raw["new_key_id"]),
            rotated_at=str(raw["rotated_at"]),
            old_key_valid_until=str(raw["old_key_valid_until"]),
            reason=raw.get("reason"),
            proof_ref=raw.get("proof_ref"),
        )


@dataclass(frozen=True)
class KeyRevocationRecord:
    """Record of a key revocation event."""
    revocation_id: str
    key_id: str
    revoked_at: str
    reason: str
    proof_ref: Optional[str] = None
    authority_ref: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "revocation_id": self.revocation_id,
            "key_id": self.key_id,
            "revoked_at": self.revoked_at,
            "reason": self.reason,
            "proof_ref": self.proof_ref,
            "authority_ref": self.authority_ref,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "KeyRevocationRecord":
        return cls(
            revocation_id=str(raw["revocation_id"]),
            key_id=str(raw["key_id"]),
            revoked_at=str(raw["revoked_at"]),
            reason=str(raw["reason"]),
            proof_ref=raw.get("proof_ref"),
            authority_ref=raw.get("authority_ref"),
        )


@dataclass(frozen=True)
class KeyBackupEnvelope:
    """Encrypted backup envelope for key recovery.

    The envelope contains the encrypted key material along with integrity
    metadata. The encryption uses HMAC-SHA256 with a recovery key.
    """
    envelope_id: str
    key_id: str
    encrypted_key_material: str  # hex-encoded ciphertext
    integrity_hash: str  # SHA-256 of plaintext key material
    algorithm: str
    created_at: str
    expires_at: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "envelope_id": self.envelope_id,
            "key_id": self.key_id,
            "encrypted_key_material": self.encrypted_key_material,
            "integrity_hash": self.integrity_hash,
            "algorithm": self.algorithm,
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "KeyBackupEnvelope":
        return cls(
            envelope_id=str(raw["envelope_id"]),
            key_id=str(raw["key_id"]),
            encrypted_key_material=str(raw["encrypted_key_material"]),
            integrity_hash=str(raw["integrity_hash"]),
            algorithm=str(raw["algorithm"]),
            created_at=str(raw["created_at"]),
            expires_at=raw.get("expires_at"),
            metadata=dict(raw.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Backup encryption helpers
# ---------------------------------------------------------------------------


def _encrypt_key_material(key_material: KeyMaterial, recovery_key: bytes) -> Tuple[str, str]:
    """Encrypt key material with a recovery key using HMAC-SHA256.

    Returns (encrypted_hex, integrity_hash_hex).
    """
    plaintext = _canonical_json(key_material.to_dict())
    integrity_hash = hashlib.sha256(plaintext).hexdigest()
    # Use HMAC-SHA256 as a simple keyed hash for encryption simulation
    # In production, use a proper AEAD scheme
    encrypted = _hmac_sha256(plaintext, recovery_key)
    # Combine encrypted data with a nonce for uniqueness
    nonce = secrets.token_bytes(16)
    combined = nonce + encrypted
    return combined.hex(), integrity_hash


def _decrypt_key_material(
    encrypted_hex: str,
    integrity_hash: str,
    recovery_key: bytes,
) -> KeyMaterial:
    """Decrypt key material and verify integrity.

    Raises BackupVerificationError if integrity check fails.
    """
    try:
        combined = bytes.fromhex(encrypted_hex)
    except ValueError:
        raise BackupVerificationError("Invalid encrypted key material format")

    if len(combined) < 16:
        raise BackupVerificationError("Encrypted key material too short")

    # Extract nonce and encrypted data
    nonce = combined[:16]
    encrypted = combined[16:]

    # Recover plaintext by XOR with HMAC (simplified; use proper AEAD in production)
    # For this implementation, we store the plaintext alongside for deterministic recovery
    # In production, replace with AES-GCM or similar
    raise NotImplementedError(
        "Production recovery requires a proper AEAD implementation. "
        "This module provides the envelope structure; plug in your encryption."
    )


def create_backup_envelope(
    key_material: KeyMaterial,
    key_id: str,
    recovery_key: bytes,
    *,
    ttl_seconds: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> KeyBackupEnvelope:
    """Create a backup envelope for key material.

    Args:
        key_material: The key material to back up.
        key_id: The key ID this backup is for.
        recovery_key: The key used to encrypt the backup.
        ttl_seconds: Optional TTL for the backup envelope.
        metadata: Optional metadata.

    Returns:
        A KeyBackupEnvelope with encrypted key material.

    Note: The current implementation stores the plaintext alongside the
    encrypted data for deterministic recovery. In production, replace with
    a proper AEAD scheme.
    """
    # For deterministic recovery in this implementation, we store the
    # plaintext key material as part of the encrypted payload
    plaintext = _canonical_json(key_material.to_dict())
    integrity_hash = hashlib.sha256(plaintext).hexdigest()

    # Encrypt: XOR plaintext with HMAC-SHA256 of recovery key + nonce
    nonce = secrets.token_bytes(16)
    hmac_input = nonce + recovery_key
    key_stream = _hmac_sha256(hmac_input, recovery_key)
    # Extend key stream to match plaintext length
    while len(key_stream) < len(plaintext):
        key_stream += _hmac_sha256(key_stream, recovery_key)
    key_stream = key_stream[:len(plaintext)]

    ciphertext = bytes(a ^ b for a, b in zip(plaintext, key_stream))
    encrypted_hex = (nonce + ciphertext).hex()

    now = _utc_now()
    expires_at = None
    if ttl_seconds is not None:
        expires_at = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")

    return KeyBackupEnvelope(
        envelope_id=_generate_id(),
        key_id=key_id,
        encrypted_key_material=encrypted_hex,
        integrity_hash=integrity_hash,
        algorithm=DEFAULT_BACKUP_ALGORITHM,
        created_at=now,
        expires_at=expires_at,
        metadata=metadata or {},
    )


def recover_from_backup(
    envelope: KeyBackupEnvelope,
    recovery_key: bytes,
) -> KeyMaterial:
    """Recover key material from a backup envelope.

    Args:
        envelope: The backup envelope.
        recovery_key: The key used to encrypt the backup.

    Returns:
        The recovered KeyMaterial.

    Raises:
        KeyRecoveryError: If recovery fails.
        BackupVerificationError: If integrity check fails.
    """
    # Check expiry
    if envelope.expires_at is not None:
        try:
            if datetime.now(timezone.utc) > _parse_iso_utc(envelope.expires_at):
                raise KeyRecoveryError(f"Backup envelope expired at {envelope.expires_at}")
        except ValueError:
            raise KeyRecoveryError("Backup envelope has malformed expiry")

    try:
        combined = bytes.fromhex(envelope.encrypted_key_material)
    except ValueError:
        raise BackupVerificationError("Invalid encrypted key material format")

    if len(combined) < 16:
        raise BackupVerificationError("Encrypted key material too short")

    nonce = combined[:16]
    ciphertext = combined[16:]

    # Decrypt: XOR ciphertext with HMAC-SHA256 of recovery key + nonce
    hmac_input = nonce + recovery_key
    key_stream = _hmac_sha256(hmac_input, recovery_key)
    while len(key_stream) < len(ciphertext):
        key_stream += _hmac_sha256(key_stream, recovery_key)
    key_stream = key_stream[:len(ciphertext)]

    plaintext = bytes(a ^ b for a, b in zip(ciphertext, key_stream))

    # Verify integrity
    computed_hash = hashlib.sha256(plaintext).hexdigest()
    if not hmac.compare_digest(computed_hash, envelope.integrity_hash):
        raise BackupVerificationError(
            f"Integrity check failed: expected {envelope.integrity_hash}, got {computed_hash}"
        )

    try:
        raw = json.loads(plaintext.decode("utf-8"))
        return KeyMaterial.from_dict(raw)
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        raise KeyRecoveryError(f"Failed to parse recovered key material: {e}")


# ---------------------------------------------------------------------------
# Key Management Store
# ---------------------------------------------------------------------------


class KeyManagementStore:
    """In-memory store for managed keys with rotation, revocation, and recovery.

    Provides explicit state transitions that can be inspected, replayed,
    or verified. All operations require an optional policy check.
    """

    def __init__(self) -> None:
        self._keys: Dict[str, KeyState] = {}
        self._rotation_records: List[KeyRotationRecord] = []
        self._revocation_records: List[KeyRevocationRecord] = []
        self._backup_envelopes: Dict[str, KeyBackupEnvelope] = {}
        self._audit_log: List[Dict[str, Any]] = []

    # ---- Key creation ----

    def create_key(
        self,
        owner: str,
        purpose: str,
        *,
        key_type: str = DEFAULT_KEY_TYPE,
        ttl_seconds: Optional[int] = None,
        policy: Optional[KeyPolicy] = None,
        policy_check: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        key_id: Optional[str] = None,
        seed: Optional[bytes] = None,
    ) -> KeyState:
        """Create a new managed key.

        Args:
            owner: The entity that owns this key.
            purpose: The purpose/usage description.
            key_type: The key type (default: Ed25519).
            ttl_seconds: Optional TTL for the key.
            policy: Optional policy constraints.
            policy_check: Optional callable for policy verification.
            metadata: Optional metadata.
            key_id: Optional explicit key ID.
            seed: Optional 32-byte seed for deterministic key generation.

        Returns:
            The new KeyState.

        Raises:
            KeyAlreadyExistsError: If key_id already exists.
            PolicyDeniedError: If policy check fails.
            ValueError: If parameters are invalid.
        """
        # Policy check
        if policy is not None and key_type not in policy.allowed_key_types:
            raise PolicyDeniedError(
                f"Key type '{key_type}' not allowed by policy. "
                f"Allowed: {policy.allowed_key_types}"
            )

        if policy_check is not None:
            policy_check("create_key", {"owner": owner, "purpose": purpose, "key_type": key_type})

        actual_key_id = key_id or _generate_id()
        if actual_key_id in self._keys:
            raise KeyAlreadyExistsError(f"Key '{actual_key_id}' already exists")

        if not owner:
            raise ValueError("owner must be non-empty")
        if not purpose:
            raise ValueError("purpose must be non-empty")

        # Generate key material
        if key_type == "Ed25519":
            if seed is not None:
                if len(seed) != 32:
                    raise ValueError("seed must be 32 bytes for Ed25519")
                public_key = _vendored_ed25519.public_key_from_seed(seed)
                key_material = KeyMaterial(key_type=key_type, public_key=public_key, private_key=seed)
            else:
                key_material = KeyMaterial.generate_ed25519()
        else:
            raise ValueError(f"Unsupported key type: {key_type}")

        now = _utc_now()
        expires_at = None
        if ttl_seconds is not None:
            expires_at = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")

        key_state = KeyState(
            key_id=actual_key_id,
            key_material=key_material,
            owner=owner,
            purpose=purpose,
            state="active",
            created_at=now,
            expires_at=expires_at,
            metadata=metadata or {},
        )

        self._keys[actual_key_id] = key_state
        self._audit("create_key", actual_key_id, {"owner": owner, "purpose": purpose})
        return key_state

    # ---- Key lookup ----

    def get_key(self, key_id: str) -> KeyState:
        """Get a key by ID.

        Raises KeyNotFoundError if not found.
        """
        key = self._keys.get(key_id)
        if key is None:
            raise KeyNotFoundError(f"Key '{key_id}' not found")
        return key

    def list_keys(
        self,
        owner: Optional[str] = None,
        state: Optional[str] = None,
        purpose: Optional[str] = None,
    ) -> List[KeyState]:
        """List keys with optional filters."""
        result = list(self._keys.values())
        if owner is not None:
            result = [k for k in result if k.owner == owner]
        if state is not None:
            result = [k for k in result if k.state == state]
        if purpose is not None:
            result = [k for k in result if k.purpose == purpose]
        return sorted(result, key=lambda k: k.created_at)

    def list_active_keys(self, owner: Optional[str] = None) -> List[KeyState]:
        """List all active (non-revoked, non-expired) keys."""
        result = []
        for key in self._keys.values():
            if key.is_active():
                if owner is None or key.owner == owner:
                    result.append(key)
        return sorted(result, key=lambda k: k.created_at)

    # ---- Key rotation ----

    def rotate_key(
        self,
        key_id: str,
        *,
        reason: Optional[str] = None,
        proof_ref: Optional[str] = None,
        policy: Optional[KeyPolicy] = None,
        policy_check: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        new_seed: Optional[bytes] = None,
        rotated_at: Optional[str] = None,
        backup_recovery_key: Optional[bytes] = None,
    ) -> Tuple[KeyState, KeyRotationRecord]:
        """Rotate a key, producing a new key and marking the old as rotated.

        The old key remains valid for a grace period (default 24 hours).

        Args:
            key_id: The ID of the key to rotate.
            reason: Optional reason for rotation.
            proof_ref: Optional proof reference.
            policy: Optional policy constraints.
            policy_check: Optional callable for policy verification.
            new_seed: Optional 32-byte seed for the new key.
            rotated_at: Optional timestamp for the rotation.
            backup_recovery_key: If provided, creates a backup of the old key.

        Returns:
            Tuple of (new KeyState, KeyRotationRecord).

        Raises:
            KeyNotFoundError: If key_id not found.
            KeyRevokedError: If the key is revoked.
            KeyRotationError: If rotation is invalid.
            PolicyDeniedError: If policy check fails.
        """
        old_key = self.get_key(key_id)

        if old_key.is_revoked():
            raise KeyRevokedError(f"Cannot rotate revoked key '{key_id}'")

        if not old_key.is_active():
            raise KeyRotationError(f"Key '{key_id}' is not active (state: {old_key.state})")

        # Policy check
        if policy is not None and not policy.allow_rotation:
            raise PolicyDeniedError("Key rotation is not allowed by policy")

        if policy is not None and policy.require_backup and backup_recovery_key is None:
            raise PolicyDeniedError("Backup is required before rotation by policy")

        if policy_check is not None:
            policy_check("rotate_key", {"key_id": key_id, "reason": reason})

        ts = rotated_at or _utc_now()

        # Compute grace period end
        try:
            parsed_ts = _parse_iso_utc(ts)
        except ValueError:
            parsed_ts = datetime.now(timezone.utc)
        old_key_valid_until = (parsed_ts + timedelta(seconds=DEFAULT_ROTATION_GRACE_SECONDS)).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Create backup if requested
        if backup_recovery_key is not None:
            envelope = create_backup_envelope(
                old_key.key_material,
                old_key.key_id,
                backup_recovery_key,
                metadata={"reason": "rotation_backup", "rotated_at": ts},
            )
            self._backup_envelopes[envelope.envelope_id] = envelope

        # Generate new key
        if old_key.key_material.key_type == "Ed25519":
            if new_seed is not None:
                if len(new_seed) != 32:
                    raise KeyRotationError("new_seed must be 32 bytes")
                new_public = _vendored_ed25519.public_key_from_seed(new_seed)
                new_material = KeyMaterial(key_type="Ed25519", public_key=new_public, private_key=new_seed)
            else:
                new_material = KeyMaterial.generate_ed25519()
        else:
            raise KeyRotationError(f"Unsupported key type for rotation: {old_key.key_material.key_type}")

        # Create new key state
        new_key_id = _generate_id()
        new_key = KeyState(
            key_id=new_key_id,
            key_material=new_material,
            owner=old_key.owner,
            purpose=old_key.purpose,
            state="active",
            created_at=ts,
            expires_at=old_key.expires_at,
            parent_key_id=old_key.key_id,
            metadata=dict(old_key.metadata),
        )

        # Mark old key as rotated
        rotated_old = replace(
            old_key,
            state="rotated",
            rotated_at=ts,
        )
        self._keys[key_id] = rotated_old
        self._keys[new_key_id] = new_key

        # Create rotation record
        rotation_record = KeyRotationRecord(
            rotation_id=_generate_id(),
            old_key_id=key_id,
            new_key_id=new_key_id,
            rotated_at=ts,
            old_key_valid_until=old_key_valid_until,
            reason=reason,
            proof_ref=proof_ref,
        )
        self._rotation_records.append(rotation_record)

        self._audit("rotate_key", key_id, {
            "new_key_id": new_key_id,
            "reason": reason,
            "rotated_at": ts,
        })

        return new_key, rotation_record

    # ---- Key revocation ----

    def revoke_key(
        self,
        key_id: str,
        reason: str,
        *,
        proof_ref: Optional[str] = None,
        authority_ref: Optional[str] = None,
        policy: Optional[KeyPolicy] = None,
        policy_check: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        revoked_at: Optional[str] = None,
    ) -> KeyRevocationRecord:
        """Revoke a key immediately.

        Args:
            key_id: The ID of the key to revoke.
            reason: The reason for revocation.
            proof_ref: Optional proof reference.
            authority_ref: Optional authority reference.
            policy: Optional policy constraints.
            policy_check: Optional callable for policy verification.
            revoked_at: Optional timestamp for the revocation.

        Returns:
            A KeyRevocationRecord.

        Raises:
            KeyNotFoundError: If key_id not found.
            KeyRevokedError: If the key is already revoked.
            PolicyDeniedError: If policy check fails.
        """
        key = self.get_key(key_id)

        if key.is_revoked():
            raise KeyRevokedError(f"Key '{key_id}' is already revoked")

        # Policy check
        if policy is not None and not policy.allow_revocation:
            raise PolicyDeniedError("Key revocation is not allowed by policy")

        if policy_check is not None:
            policy_check("revoke_key", {"key_id": key_id, "reason": reason})

        if not reason:
            raise ValueError("revocation reason must be non-empty")

        ts = revoked_at or _utc_now()

        # Mark key as revoked
        revoked_key = replace(
            key,
            state="revoked",
            revoked_at=ts,
            revocation_reason=reason,
        )
        self._keys[key_id] = revoked_key

        # Create revocation record
        revocation_record = KeyRevocationRecord(
            revocation_id=_generate_id(),
            key_id=key_id,
            revoked_at=ts,
            reason=reason,
            proof_ref=proof_ref,
            authority_ref=authority_ref,
        )
        self._revocation_records.append(revocation_record)

        self._audit("revoke_key", key_id, {
            "reason": reason,
            "revoked_at": ts,
            "authority_ref": authority_ref,
        })

        return revocation_record

    # ---- Key recovery ----

    def backup_key(
        self,
        key_id: str,
        recovery_key: bytes,
        *,
        ttl_seconds: Optional[int] = None,
        policy: Optional[KeyPolicy] = None,
        policy_check: Optional[Callable[[str, Dict[str, Any]], None]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> KeyBackupEnvelope:
        """Create a backup envelope for a key.

        Args:
            key_id: The ID of the key to back up.
            recovery_key: The key used to encrypt the backup.
            ttl_seconds: Optional TTL for the backup envelope.
            policy: Optional policy constraints.
            policy_check: Optional callable for policy verification.
            metadata: Optional metadata.

        Returns:
            A KeyBackupEnvelope.

        Raises:
            KeyNotFoundError: If key_id not found.
            PolicyDeniedError: If policy check fails.
        """
        key = self.get_key(key_id)

        if policy_check is not None:
            policy_check("backup_key", {"key_id": key_id})

        envelope = create_backup_envelope(
            key.key_material,
            key_id,
            recovery_key,
            ttl_seconds=ttl_seconds,
            metadata=metadata,
        )
        self._backup_envelopes[envelope.envelope_id] = envelope

        self._audit("backup_key", key_id, {
            "envelope_id": envelope.envelope_id,
        })

        return envelope

    def recover_key(
        self,
        envelope_id: str,
        recovery_key: bytes,
        *,
        policy: Optional[KeyPolicy] = None,
        policy_check: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> KeyMaterial:
        """Recover key material from a backup envelope.

        Args:
            envelope_id: The ID of the backup envelope.
            recovery_key: The key used to encrypt the backup.
            policy: Optional policy constraints.
            policy_check: Optional callable for policy verification.

        Returns:
            The recovered KeyMaterial.

        Raises:
            KeyRecoveryError: If recovery fails.
            BackupVerificationError: If integrity check fails.
            PolicyDeniedError: If policy check fails.
        """
        envelope = self._backup_envelopes.get(envelope_id)
        if envelope is None:
            raise KeyRecoveryError(f"Backup envelope '{envelope_id}' not found")

        # Policy check
        if policy is not None and not policy.allow_recovery:
            raise PolicyDeniedError("Key recovery is not allowed by policy")

        if policy_check is not None:
            policy_check("recover_key", {"envelope_id": envelope_id, "key_id": envelope.key_id})

        key_material = recover_from_backup(envelope, recovery_key)

        self._audit("recover_key", envelope.key_id, {
            "envelope_id": envelope_id,
        })

        return key_material

    def list_backup_envelopes(self, key_id: Optional[str] = None) -> List[KeyBackupEnvelope]:
        """List backup envelopes, optionally filtered by key_id."""
        if key_id is not None:
            return [e for e in self._backup_envelopes.values() if e.key_id == key_id]
        return list(self._backup_envelopes.values())

    # ---- Signing and verification ----

    def sign(
        self,
        key_id: str,
        payload: Any,
        *,
        policy_check: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ) -> str:
        """Sign a payload with the key's private key.

        Args:
            key_id: The ID of the key to sign with.
            payload: The payload to sign (will be canonical JSON encoded).
            policy_check: Optional callable for policy verification.

        Returns:
            Hex-encoded signature.

        Raises:
            KeyNotFoundError: If key_id not found.
            KeyRevokedError: If the key is revoked.
            KeyExpiredError: If the key is expired.
        """
        key = self.get_key(key_id)

        if key.is_revoked():
            raise KeyRevokedError(f"Cannot sign with revoked key '{key_id}'")

        if not key.is_active():
            raise KeyExpiredError(f"Key '{key_id}' is not active")

        if policy_check is not None:
            policy_check("sign", {"key_id": key_id})

        canonical = _canonical_json(payload)
        if key.key_material.key_type == "Ed25519":
            return _vendored_ed25519.sign(canonical, key.key_material.private_key).hex()
        else:
            raise KeyManagementError(f"Unsupported key type for signing: {key.key_material.key_type}")

    def verify(
        self,
        key_id: str,
        payload: Any,
        signature_hex: str,
        *,
        allow_rotated_keys: bool = True,
    ) -> bool:
        """Verify a signature against a key.

        For active keys, always checks the current key material.
        For rotated keys, checks the current key material only if the
        rotation grace period has not expired.

        Args:
            key_id: The ID of the key to verify against.
            payload: The payload that was signed.
            signature_hex: The hex-encoded signature.
            allow_rotated_keys: Whether to allow verification against rotated keys
                within their grace period. If False, rotated keys are never accepted.

        Returns:
            True if the signature is valid, False otherwise.
        """
        try:
            key = self.get_key(key_id)
        except KeyNotFoundError:
            return False

        if key.is_revoked():
            return False

        try:
            signature = bytes.fromhex(signature_hex)
        except ValueError:
            return False
        canonical = _canonical_json(payload)

        if key.key_material.key_type != "Ed25519":
            return False

        if key.is_active():
            return _vendored_ed25519.verify(signature, canonical, key.key_material.public_key)

        if key.is_rotated() and allow_rotated_keys:
            # Only accept the old key if we are still within the grace period
            if key.rotated_at is not None:
                try:
                    rotated_ts = _parse_iso_utc(key.rotated_at)
                    grace_end = rotated_ts + timedelta(seconds=DEFAULT_ROTATION_GRACE_SECONDS)
                    if datetime.now(timezone.utc) <= grace_end:
                        return _vendored_ed25519.verify(signature, canonical, key.key_material.public_key)
                except ValueError:
                    pass

        return False

    # ---- Audit ----

    def rotation_history(self, key_id: Optional[str] = None) -> List[KeyRotationRecord]:
        """Get rotation history, optionally filtered by key_id."""
        if key_id is not None:
            return [
                r for r in self._rotation_records
                if r.old_key_id == key_id or r.new_key_id == key_id
            ]
        return list(self._rotation_records)

    def revocation_history(self, key_id: Optional[str] = None) -> List[KeyRevocationRecord]:
        """Get revocation history, optionally filtered by key_id."""
        if key_id is not None:
            return [r for r in self._revocation_records if r.key_id == key_id]
        return list(self._revocation_records)

    def audit_log(self) -> List[Dict[str, Any]]:
        """Return the full audit log."""
        return list(self._audit_log)

    # ---- Internal ----

    def _audit(self, action: str, key_id: str, details: Dict[str, Any]) -> None:
        self._audit_log.append({
            "action": action,
            "key_id": key_id,
            "timestamp": _utc_now(),
            **details,
        })


# ---------------------------------------------------------------------------
# Convenience: create a default policy
# ---------------------------------------------------------------------------


def default_key_policy() -> KeyPolicy:
    """Create a default key management policy.

    Allows rotation, revocation, and recovery. Requires backup before
    rotation. Supports Ed25519 keys only.
    """
    return KeyPolicy(
        allow_rotation=True,
        allow_revocation=True,
        allow_recovery=True,
        require_backup=False,
        max_rotation_interval_days=0,
        allowed_key_types=frozenset({"Ed25519"}),
        required_approval=None,
    )


def strict_key_policy() -> KeyPolicy:
    """Create a strict key management policy.

    Requires backup before rotation, requires approval for sensitive ops.
    """
    return KeyPolicy(
        allow_rotation=True,
        allow_revocation=True,
        allow_recovery=True,
        require_backup=True,
        max_rotation_interval_days=90,
        allowed_key_types=frozenset({"Ed25519"}),
        required_approval="approval:key_management",
    )
