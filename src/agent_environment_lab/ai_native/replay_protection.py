"""
Replay protection: nonce store and replay denial for agent messages and capabilities.

Provides a deterministic, stdlib-only nonce store that tracks used nonces
for signed envelopes and capability tokens, preventing replay attacks.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from agent_environment_lab.ai_native.protocol_envelope import ProtocolEnvelope
from agent_environment_lab.ai_native.capability_wallet import WalletGrant


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_NONCE_TTL_SECONDS = 86400  # 24 hours
DEFAULT_CLEANUP_INTERVAL_SECONDS = 3600  # 1 hour


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReplayProtectionError(Exception):
    """Base exception for replay protection errors."""
    pass


class NonceAlreadyUsedError(ReplayProtectionError):
    """Raised when a nonce has already been used."""

    def __init__(self, nonce: str, source: str) -> None:
        self.nonce = nonce
        self.source = source
        super().__init__(f"Nonce {nonce!r} already used for {source}")


class NonceExpiredError(ReplayProtectionError):
    """Raised when a nonce has expired."""

    def __init__(self, nonce: str, source: str) -> None:
        self.nonce = nonce
        self.source = source
        super().__init__(f"Nonce {nonce!r} expired for {source}")


# ---------------------------------------------------------------------------
# NonceRecord dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NonceRecord:
    """A record of a used nonce."""
    nonce: str
    source: str  # e.g. "envelope", "capability"
    source_id: str  # e.g. envelope_id, token_id
    created_at: float  # unix timestamp
    expires_at: float  # unix timestamp
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# NonceStore
# ---------------------------------------------------------------------------


class NonceStore:
    """
    SQLite-backed nonce store for replay protection.

    Tracks used nonces with TTL-based expiration and automatic cleanup.
    Thread-safe for concurrent access.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        nonce_ttl_seconds: int = DEFAULT_NONCE_TTL_SECONDS,
        cleanup_interval_seconds: int = DEFAULT_CLEANUP_INTERVAL_SECONDS,
    ) -> None:
        self._db_path = str(db_path)
        self._nonce_ttl_seconds = nonce_ttl_seconds
        self._cleanup_interval_seconds = cleanup_interval_seconds
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()
        self._last_cleanup = time.time()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS nonce_store (
                nonce TEXT NOT NULL,
                source TEXT NOT NULL,
                source_id TEXT NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (nonce, source)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_nonce_store_expires_at
            ON nonce_store(expires_at)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_nonce_store_source
            ON nonce_store(source)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def check_and_register(
        self,
        nonce: str,
        source: str,
        source_id: str,
        *,
        metadata: Optional[dict[str, Any]] = None,
        ttl_seconds: Optional[int] = None,
    ) -> NonceRecord:
        """
        Check if a nonce has been used, and register it if not.

        Args:
            nonce: The nonce string to check.
            source: The source type (e.g. "envelope", "capability").
            source_id: The ID of the source object.
            metadata: Optional metadata to store with the nonce.
            ttl_seconds: Optional TTL override for this nonce.

        Returns:
            A NonceRecord for the registered nonce.

        Raises:
            NonceAlreadyUsedError: If the nonce has already been used for this source.
        """
        with self._lock:
            self._maybe_cleanup()

            # Check if nonce already exists for this source
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM nonce_store WHERE nonce = ? AND source = ?",
                (nonce, source),
            )
            row = cur.fetchone()
            if row is not None:
                raise NonceAlreadyUsedError(nonce, source)

            # Register the nonce
            now = time.time()
            ttl = ttl_seconds if ttl_seconds is not None else self._nonce_ttl_seconds
            expires_at = now + ttl
            meta_json = "{}" if metadata is None else __import__("json").dumps(metadata, sort_keys=True)

            cur.execute(
                """INSERT INTO nonce_store (nonce, source, source_id, created_at, expires_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (nonce, source, source_id, now, expires_at, meta_json),
            )
            self._conn.commit()

            return NonceRecord(
                nonce=nonce,
                source=source,
                source_id=source_id,
                created_at=now,
                expires_at=expires_at,
                metadata=metadata or {},
            )

    def check(self, nonce: str, source: str) -> bool:
        """
        Check if a nonce has been used for a given source, without registering.

        Args:
            nonce: The nonce string to check.
            source: The source type.

        Returns:
            True if the nonce has been used, False otherwise.
        """
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM nonce_store WHERE nonce = ? AND source = ?",
                (nonce, source),
            )
            return cur.fetchone() is not None

    def get_record(self, nonce: str, source: str) -> Optional[NonceRecord]:
        """Retrieve a nonce record."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT * FROM nonce_store WHERE nonce = ? AND source = ?",
                (nonce, source),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return NonceRecord(
                nonce=row["nonce"],
                source=row["source"],
                source_id=row["source_id"],
                created_at=row["created_at"],
                expires_at=row["expires_at"],
                metadata=__import__("json").loads(row["metadata"]),
            )

    def remove(self, nonce: str, source: str) -> bool:
        """Remove a nonce record. Returns True if removed."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "DELETE FROM nonce_store WHERE nonce = ? AND source = ?",
                (nonce, source),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def cleanup(self) -> int:
        """Remove expired nonces. Returns the number of removed records."""
        with self._lock:
            now = time.time()
            cur = self._conn.cursor()
            cur.execute("DELETE FROM nonce_store WHERE expires_at < ?", (now,))
            self._conn.commit()
            self._last_cleanup = now
            return cur.rowcount

    def count(self) -> int:
        """Return the total number of nonce records (including expired)."""
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT COUNT(*) FROM nonce_store")
            return cur.fetchone()[0]

    def _maybe_cleanup(self) -> None:
        """Run cleanup if enough time has passed since last cleanup."""
        if time.time() - self._last_cleanup > self._cleanup_interval_seconds:
            self.cleanup()

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# ReplayProtector
# ---------------------------------------------------------------------------


class ReplayProtector:
    """
    High-level replay protector that integrates with ProtocolEnvelope and WalletGrant.

    Provides convenience methods for checking and registering nonces from
    envelopes and capability grants.
    """

    def __init__(self, nonce_store: NonceStore) -> None:
        self._nonce_store = nonce_store

    # ------------------------------------------------------------------
    # Envelope replay protection
    # ------------------------------------------------------------------

    def check_envelope(self, envelope: ProtocolEnvelope) -> NonceRecord:
        """
        Check and register the nonce from a ProtocolEnvelope.

        Args:
            envelope: The envelope to check.

        Returns:
            A NonceRecord for the registered nonce.

        Raises:
            NonceAlreadyUsedError: If the envelope's nonce has already been used.
        """
        if not envelope.nonce:
            raise ReplayProtectionError("Envelope has no nonce")

        return self._nonce_store.check_and_register(
            nonce=envelope.nonce,
            source="envelope",
            source_id=envelope.envelope_id,
            metadata={
                "protocol": envelope.protocol,
                "message_type": envelope.message_type,
                "sender_ref": envelope.sender_ref,
                "recipient_ref": envelope.recipient_ref,
            },
        )

    def check_envelope_optional(self, envelope: ProtocolEnvelope) -> Optional[NonceRecord]:
        """
        Check and register the nonce from a ProtocolEnvelope if present.

        If the envelope has no nonce, returns None without error.

        Args:
            envelope: The envelope to check.

        Returns:
            A NonceRecord if a nonce was present and registered, None otherwise.
        """
        if not envelope.nonce:
            return None
        return self.check_envelope(envelope)

    # ------------------------------------------------------------------
    # Capability grant replay protection
    # ------------------------------------------------------------------

    def check_grant(self, grant: WalletGrant) -> NonceRecord:
        """
        Check and register the nonce from a WalletGrant.

        Uses the grant_id as the nonce for replay protection.

        Args:
            grant: The grant to check.

        Returns:
            A NonceRecord for the registered nonce.

        Raises:
            NonceAlreadyUsedError: If the grant's ID has already been used.
        """
        return self._nonce_store.check_and_register(
            nonce=grant.grant_id,
            source="capability",
            source_id=grant.token_id,
            metadata={
                "intent_id": grant.intent_id,
                "subject": grant.subject,
                "adapter": grant.adapter,
            },
        )

    def check_grant_by_token_id(self, token_id: str) -> bool:
        """
        Check if a token ID has been used as a nonce (for capability replay).

        Args:
            token_id: The token ID to check.

        Returns:
            True if the token ID has been used, False otherwise.
        """
        return self._nonce_store.check(nonce=token_id, source="capability")

    # ------------------------------------------------------------------
    # Generic nonce management
    # ------------------------------------------------------------------

    def check_nonce(
        self,
        nonce: str,
        source: str,
        source_id: str,
        *,
        metadata: Optional[dict[str, Any]] = None,
    ) -> NonceRecord:
        """
        Check and register an arbitrary nonce.

        Args:
            nonce: The nonce string.
            source: The source type.
            source_id: The ID of the source object.
            metadata: Optional metadata.

        Returns:
            A NonceRecord for the registered nonce.

        Raises:
            NonceAlreadyUsedError: If the nonce has already been used.
        """
        return self._nonce_store.check_and_register(
            nonce=nonce,
            source=source,
            source_id=source_id,
            metadata=metadata,
        )

    @property
    def nonce_store(self) -> NonceStore:
        return self._nonce_store
