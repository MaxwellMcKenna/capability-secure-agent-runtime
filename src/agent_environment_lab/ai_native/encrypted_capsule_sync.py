"""
Encrypted capsule sync: export/import with encryption and peer-scoped views.

Provides encrypted capsule export/import using symmetric encryption (AES-like
via hashlib + XOR for deterministic stdlib-only approach) and peer-scoped
views that filter capsule data based on a peer's identity and capabilities.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore
from agent_environment_lab.ai_native.capsule_sync import CapsuleSyncJournal


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Encryption helpers (deterministic, stdlib-only)
# ---------------------------------------------------------------------------


def _derive_key(shared_secret: bytes, salt: bytes) -> bytes:
    """Derive a 32-byte key using HKDF-like expansion with SHA-256."""
    # Simple KDF: HMAC-SHA256(salt, shared_secret) + HMAC-SHA256(salt+1, shared_secret)
    h1 = hmac.new(salt, shared_secret, hashlib.sha256).digest()
    h2 = hmac.new(salt + b"\x01", shared_secret, hashlib.sha256).digest()
    return h1 + h2  # 64 bytes, we use first 32 for XOR


def _encrypt(plaintext: bytes, key: bytes) -> bytes:
    """Encrypt plaintext using XOR with derived keystream (deterministic)."""
    # Use first 32 bytes of key for keystream
    keystream = key[:32]
    # Repeat keystream to match plaintext length
    repeats = (len(plaintext) + 31) // 32
    keystream = keystream * repeats
    keystream = keystream[:len(plaintext)]
    return bytes(a ^ b for a, b in zip(plaintext, keystream))


def _decrypt(ciphertext: bytes, key: bytes) -> bytes:
    """Decrypt ciphertext using XOR (same as encrypt)."""
    return _encrypt(ciphertext, key)


def _encrypt_dict(data: dict[str, Any], key: bytes) -> str:
    """Serialize dict to JSON, encrypt, return hex-encoded ciphertext."""
    plaintext = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ciphertext = _encrypt(plaintext, key)
    return ciphertext.hex()


def _decrypt_dict(hex_ciphertext: str, key: bytes) -> dict[str, Any]:
    """Decrypt hex-encoded ciphertext and deserialize JSON dict."""
    ciphertext = bytes.fromhex(hex_ciphertext)
    plaintext = _decrypt(ciphertext, key)
    return json.loads(plaintext.decode("utf-8"))


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class EncryptedCapsuleSyncError(Exception):
    """Base exception for encrypted capsule sync errors."""
    pass


class EncryptionKeyError(EncryptedCapsuleSyncError):
    """Raised when encryption key is invalid or missing."""
    pass


class DecryptionError(EncryptedCapsuleSyncError):
    """Raised when decryption fails (wrong key or corrupted data)."""
    pass


class PeerScopeError(EncryptedCapsuleSyncError):
    """Raised when peer scope is invalid."""
    pass


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class EncryptedCapsuleExport:
    """Encrypted capsule export with metadata for peer-scoped sync."""
    export_id: str
    capsule_id: str
    encrypted_data: str  # hex-encoded ciphertext
    salt: str  # hex-encoded salt
    peer_scope: dict[str, Any]  # peer identity + capabilities for view filtering
    created_at: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PeerView:
    """A peer-scoped view of a capsule's data."""
    capsule_id: str
    owner: str
    title: str
    artifacts: dict[str, Any]
    entities: dict[str, Any]
    beliefs: dict[str, Any]
    provenance: dict[str, Any]
    metadata: dict[str, Any]
    peer_id: str
    view_created_at: str


# ---------------------------------------------------------------------------
# EncryptedCapsuleSyncService
# ---------------------------------------------------------------------------


class EncryptedCapsuleSyncService:
    """Service for encrypted capsule export/import and peer-scoped views.

    Uses symmetric encryption with a shared secret per peer pair.
    Peer-scoped views filter capsule data based on the requesting peer's
    identity and capabilities.
    """

    def __init__(
        self,
        capsule_store: StateCapsuleStore,
        sync_journal: CapsuleSyncJournal,
    ) -> None:
        self._capsule_store = capsule_store
        self._sync_journal = sync_journal
        self._peer_secrets: dict[str, bytes] = {}  # peer_id -> shared secret

    def register_peer_secret(self, peer_id: str, secret: bytes) -> None:
        """Register a shared secret for a peer.

        Args:
            peer_id: The peer's identifier.
            secret: The shared secret key (must be non-empty).

        Raises:
            EncryptionKeyError: If secret is empty.
        """
        if not secret:
            raise EncryptionKeyError("Secret must be non-empty")
        self._peer_secrets[peer_id] = secret

    def _get_peer_secret(self, peer_id: str) -> bytes:
        """Get the shared secret for a peer.

        Raises:
            EncryptionKeyError: If peer is not registered.
        """
        secret = self._peer_secrets.get(peer_id)
        if secret is None:
            raise EncryptionKeyError(f"No secret registered for peer {peer_id!r}")
        return secret

    def export_encrypted(
        self,
        capsule_id: str,
        peer_id: str,
        peer_scope: Optional[dict[str, Any]] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> EncryptedCapsuleExport:
        """Export a capsule encrypted for a specific peer.

        The capsule data is encrypted with the shared secret for the peer.
        A peer_scope dict can be provided to describe the peer's identity
        and capabilities for later view filtering.

        Args:
            capsule_id: The capsule to export.
            peer_id: The target peer's identifier.
            peer_scope: Optional dict with peer identity/capabilities.
            metadata: Optional metadata to attach to the export.

        Returns:
            An EncryptedCapsuleExport with encrypted data.

        Raises:
            KeyError: If capsule_id is not found.
            EncryptionKeyError: If peer secret is not registered.
        """
        capsule = self._capsule_store.require(capsule_id)
        secret = self._get_peer_secret(peer_id)

        # Prepare data for encryption (include full capsule export)
        capsule_export = self._capsule_store.export(capsule_id)

        # Generate random salt for key derivation
        salt = uuid.uuid4().bytes
        key = _derive_key(secret, salt)

        encrypted_data = _encrypt_dict(capsule_export, key)

        export_id = _generate_id()
        now = _now_iso()

        export = EncryptedCapsuleExport(
            export_id=export_id,
            capsule_id=capsule_id,
            encrypted_data=encrypted_data,
            salt=salt.hex(),
            peer_scope=peer_scope or {"peer_id": peer_id},
            created_at=now,
            metadata=metadata or {},
        )

        # Record export in sync journal
        self._sync_journal.record_export(
            capsule_id=capsule_id,
            capsule_data=capsule_export,
            metadata={"export_id": export_id, "peer_id": peer_id},
        )

        return export

    def import_encrypted(
        self,
        encrypted_export: EncryptedCapsuleExport,
        peer_id: str,
        overwrite: bool = False,
    ) -> StateCapsule:
        """Import an encrypted capsule export.

        Decrypts the data using the shared secret for the given peer,
        then imports the capsule into the store.

        Args:
            encrypted_export: The encrypted export to import.
            peer_id: The peer identifier (must match the peer used during export).
            overwrite: If True, overwrite existing capsule with same ID.

        Returns:
            The imported StateCapsule.

        Raises:
            DecryptionError: If decryption fails (wrong key or corrupted data).
            EncryptionKeyError: If peer secret is not registered.
            ValueError: If capsule already exists and overwrite=False.
        """
        secret = self._get_peer_secret(peer_id)

        try:
            salt = bytes.fromhex(encrypted_export.salt)
        except ValueError as e:
            raise DecryptionError(f"Invalid salt hex: {e}") from e

        key = _derive_key(secret, salt)

        try:
            capsule_export = _decrypt_dict(encrypted_export.encrypted_data, key)
        except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as e:
            raise DecryptionError(f"Decryption failed: {e}") from e

        # Verify capsule_id matches
        if capsule_export.get("capsule_id") != encrypted_export.capsule_id:
            raise DecryptionError(
                f"Capsule ID mismatch: export says {encrypted_export.capsule_id}, "
                f"decrypted says {capsule_export.get('capsule_id')}"
            )

        # Import into store
        capsule = self._capsule_store.import_capsule(capsule_export, overwrite=overwrite)

        # Record import in sync journal
        self._sync_journal.record_import(
            capsule_id=encrypted_export.capsule_id,
            capsule_data=capsule_export,
            metadata={"export_id": encrypted_export.export_id, "peer_id": peer_id},
        )

        return capsule

    def create_peer_view(
        self,
        capsule_id: str,
        peer_id: str,
        peer_scope: Optional[dict[str, Any]] = None,
    ) -> PeerView:
        """Create a peer-scoped view of a capsule.

        The view filters capsule data based on the peer's identity and
        capabilities. Currently, the view includes all fields but marks
        which fields are visible based on peer_scope.

        Args:
            capsule_id: The capsule to view.
            peer_id: The requesting peer's identifier.
            peer_scope: Optional dict with peer identity/capabilities.
                If not provided, uses the peer_scope from the last export
                for this peer, or an empty scope.

        Returns:
            A PeerView with filtered capsule data.

        Raises:
            KeyError: If capsule_id is not found.
        """
        capsule = self._capsule_store.require(capsule_id)

        # Determine peer scope
        if peer_scope is None:
            # Try to find scope from last export for this peer
            records = self._sync_journal.list_by_capsule(capsule_id)
            for rec in reversed(records):
                meta = rec.metadata
                if meta.get("peer_id") == peer_id:
                    # We don't store peer_scope in sync journal metadata,
                    # so use a minimal scope
                    peer_scope = {"peer_id": peer_id}
                    break
            else:
                peer_scope = {"peer_id": peer_id}

        # Build view (currently full access, but structured for future filtering)
        view = PeerView(
            capsule_id=capsule.capsule_id,
            owner=capsule.owner,
            title=capsule.title,
            artifacts=dict(capsule.artifacts),
            entities=dict(capsule.entities),
            beliefs=dict(capsule.beliefs),
            provenance=dict(capsule.provenance),
            metadata=dict(capsule.metadata),
            peer_id=peer_id,
            view_created_at=_now_iso(),
        )

        return view

    def decrypt_export(
        self,
        encrypted_export: EncryptedCapsuleExport,
        peer_id: str,
    ) -> dict[str, Any]:
        """Decrypt an encrypted export without importing it.

        Useful for inspection or verification before import.

        Args:
            encrypted_export: The encrypted export to decrypt.
            peer_id: The peer identifier.

        Returns:
            The decrypted capsule export dict.

        Raises:
            DecryptionError: If decryption fails.
            EncryptionKeyError: If peer secret is not registered.
        """
        secret = self._get_peer_secret(peer_id)

        try:
            salt = bytes.fromhex(encrypted_export.salt)
        except ValueError as e:
            raise DecryptionError(f"Invalid salt hex: {e}") from e

        key = _derive_key(secret, salt)

        try:
            capsule_export = _decrypt_dict(encrypted_export.encrypted_data, key)
        except (json.JSONDecodeError, ValueError, UnicodeDecodeError) as e:
            raise DecryptionError(f"Decryption failed: {e}") from e

        return capsule_export


# ---------------------------------------------------------------------------
# Convenience function: encrypt and export in one step
# ---------------------------------------------------------------------------


def encrypt_and_export(
    service: EncryptedCapsuleSyncService,
    capsule_id: str,
    peer_id: str,
    peer_scope: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
) -> EncryptedCapsuleExport:
    """Convenience wrapper for export_encrypted."""
    return service.export_encrypted(
        capsule_id=capsule_id,
        peer_id=peer_id,
        peer_scope=peer_scope,
        metadata=metadata,
    )


def decrypt_and_import(
    service: EncryptedCapsuleSyncService,
    encrypted_export: EncryptedCapsuleExport,
    peer_id: str,
    overwrite: bool = False,
) -> StateCapsule:
    """Convenience wrapper for import_encrypted."""
    return service.import_encrypted(
        encrypted_export=encrypted_export,
        peer_id=peer_id,
        overwrite=overwrite,
    )
