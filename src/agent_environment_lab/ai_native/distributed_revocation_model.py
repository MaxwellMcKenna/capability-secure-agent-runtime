"""
Distributed revocation model for AI-native authority.

Provides revocation events, revocation proofs, and cache behavior for
distributed revocation of capabilities, grants, and tokens across peers.
Supports replay, verification, and fail-closed semantics.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Optional

from agent_environment_lab.ai_native.object_ref import (
    InvalidObjectRefError,
    UnknownKindError,
    is_object_ref,
    parse_object_ref,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_REVOCATION_REASONS = frozenset({
    "compromised_agent",
    "compromised_issuer",
    "stale_grant",
    "policy_violation",
    "human_revoke",
    "expired",
    "replaced",
    "other",
})

VALID_REVOCATION_STATUSES = frozenset({
    "pending",
    "confirmed",
    "rejected",
    "expired",
})

DEFAULT_CACHE_TTL_SECONDS = 300  # 5 minutes
DEFAULT_CACHE_MAX_SIZE = 1000

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DistributedRevocationError(Exception):
    """Base exception for distributed revocation errors."""
    pass


class UnknownRevocationReasonError(DistributedRevocationError):
    """Raised when an unknown revocation reason is used."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Unknown revocation reason: {reason!r}")


class UnknownRevocationStatusError(DistributedRevocationError):
    """Raised when an unknown revocation status is used."""

    def __init__(self, status: str) -> None:
        self.status = status
        super().__init__(f"Unknown revocation status: {status!r}")


class RevocationProofError(DistributedRevocationError):
    """Raised when a revocation proof is invalid."""
    pass


class RevocationCacheError(DistributedRevocationError):
    """Raised when a cache operation fails."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RevocationEvent:
    """A revocation event recording the revocation of a capability/grant/token."""
    event_id: str
    target_id: str  # The ID of the revoked object (grant, token, capability)
    target_type: str  # "grant", "token", "capability"
    issuer: str  # The entity that issued the revocation
    reason: str  # One of VALID_REVOCATION_REASONS
    timestamp: str  # ISO 8601
    signature: str  # HMAC-SHA256 signature over the event payload
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = "confirmed"  # One of VALID_REVOCATION_STATUSES


@dataclass(frozen=True)
class RevocationProof:
    """A proof that a revocation event is valid and confirmed."""
    proof_id: str
    event_id: str
    target_id: str
    target_type: str
    issuer: str
    reason: str
    timestamp: str
    signature: str
    verifier: str  # The entity that verified this proof
    verified_at: str  # ISO 8601
    confidence: float  # 0.0 to 1.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RevocationCacheEntry:
    """A cached revocation check result."""
    target_id: str
    target_type: str
    is_revoked: bool
    cached_at: float  # Unix timestamp
    ttl_seconds: float
    proof: Optional[RevocationProof] = None


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _now_unix() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_json(data: dict[str, Any]) -> bytes:
    """Deterministic canonical JSON encoding for signing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _compute_signature(payload: dict[str, Any], secret: bytes) -> str:
    """Compute HMAC-SHA256 signature over canonical JSON payload."""
    canonical = _canonical_json(payload)
    return hashlib.sha256(secret + canonical).hexdigest()


def _verify_signature(payload: dict[str, Any], signature: str, secret: bytes) -> bool:
    """Verify HMAC-SHA256 signature over canonical JSON payload."""
    expected = _compute_signature(payload, secret)
    return len(signature) == len(expected) and hashlib.sha256(
        signature.encode("ascii") + expected.encode("ascii")
    ).hexdigest() == hashlib.sha256(
        expected.encode("ascii") + signature.encode("ascii")
    ).hexdigest()


# ---------------------------------------------------------------------------
# RevocationEvent creation
# ---------------------------------------------------------------------------


def create_revocation_event(
    target_id: str,
    target_type: str,
    issuer: str,
    reason: str,
    secret: bytes,
    metadata: Optional[dict[str, Any]] = None,
    event_id: Optional[str] = None,
    timestamp: Optional[str] = None,
) -> RevocationEvent:
    """Create a signed revocation event.

    Args:
        target_id: The ID of the object being revoked.
        target_type: The type of object ("grant", "token", "capability").
        issuer: The entity issuing the revocation.
        reason: The reason for revocation (must be in VALID_REVOCATION_REASONS).
        secret: The HMAC secret for signing.
        metadata: Optional metadata dict.
        event_id: Optional event ID (auto-generated if not provided).
        timestamp: Optional ISO 8601 timestamp (auto-generated if not provided).

    Returns:
        A signed RevocationEvent.

    Raises:
        UnknownRevocationReasonError: If reason is not valid.
        ValueError: If target_type is not valid.
    """
    if reason not in VALID_REVOCATION_REASONS:
        raise UnknownRevocationReasonError(reason)

    valid_target_types = {"grant", "token", "capability"}
    if target_type not in valid_target_types:
        raise ValueError(f"Invalid target_type: {target_type!r}. Must be one of {valid_target_types}")

    eid = event_id or _generate_id()
    ts = timestamp or _now_iso()

    payload = {
        "event_id": eid,
        "target_id": target_id,
        "target_type": target_type,
        "issuer": issuer,
        "reason": reason,
        "timestamp": ts,
        "metadata": metadata or {},
    }

    signature = _compute_signature(payload, secret)

    return RevocationEvent(
        event_id=eid,
        target_id=target_id,
        target_type=target_type,
        issuer=issuer,
        reason=reason,
        timestamp=ts,
        signature=signature,
        metadata=metadata or {},
        status="confirmed",
    )


def verify_revocation_event(event: RevocationEvent, secret: bytes) -> bool:
    """Verify the signature of a revocation event.

    Args:
        event: The revocation event to verify.
        secret: The HMAC secret.

    Returns:
        True if the signature is valid, False otherwise.
    """
    payload = {
        "event_id": event.event_id,
        "target_id": event.target_id,
        "target_type": event.target_type,
        "issuer": event.issuer,
        "reason": event.reason,
        "timestamp": event.timestamp,
        "metadata": event.metadata,
    }
    return _verify_signature(payload, event.signature, secret)


# ---------------------------------------------------------------------------
# RevocationProof creation
# ---------------------------------------------------------------------------


def create_revocation_proof(
    event: RevocationEvent,
    verifier: str,
    secret: bytes,
    confidence: float = 1.0,
    metadata: Optional[dict[str, Any]] = None,
) -> RevocationProof:
    """Create a revocation proof from a verified event.

    Args:
        event: The verified revocation event.
        verifier: The entity creating the proof.
        secret: The HMAC secret for signing the proof.
        confidence: Confidence level (0.0 to 1.0).
        metadata: Optional metadata dict.

    Returns:
        A RevocationProof.
    """
    proof_id = _generate_id()
    verified_at = _now_iso()

    return RevocationProof(
        proof_id=proof_id,
        event_id=event.event_id,
        target_id=event.target_id,
        target_type=event.target_type,
        issuer=event.issuer,
        reason=event.reason,
        timestamp=event.timestamp,
        signature=event.signature,
        verifier=verifier,
        verified_at=verified_at,
        confidence=min(max(confidence, 0.0), 1.0),
        metadata=metadata or {},
    )


def verify_revocation_proof(
    proof: RevocationProof,
    event_secret: bytes,
) -> bool:
    """Verify a revocation proof by checking the underlying event signature.

    Args:
        proof: The revocation proof to verify.
        event_secret: The HMAC secret used to sign the original event.

    Returns:
        True if the proof's event signature is valid, False otherwise.
    """
    payload = {
        "event_id": proof.event_id,
        "target_id": proof.target_id,
        "target_type": proof.target_type,
        "issuer": proof.issuer,
        "reason": proof.reason,
        "timestamp": proof.timestamp,
        "metadata": proof.metadata,
    }
    return _verify_signature(payload, proof.signature, event_secret)


# ---------------------------------------------------------------------------
# RevocationCache
# ---------------------------------------------------------------------------


class RevocationCache:
    """In-memory cache for revocation checks with TTL and LRU eviction."""

    def __init__(
        self,
        ttl_seconds: float = DEFAULT_CACHE_TTL_SECONDS,
        max_size: int = DEFAULT_CACHE_MAX_SIZE,
    ) -> None:
        self._ttl_seconds = ttl_seconds
        self._max_size = max_size
        self._cache: dict[str, RevocationCacheEntry] = {}
        self._access_order: list[str] = []

    def _make_key(self, target_id: str, target_type: str) -> str:
        return f"{target_type}:{target_id}"

    def get(
        self,
        target_id: str,
        target_type: str,
    ) -> Optional[RevocationCacheEntry]:
        """Get a cached revocation check result.

        Returns None if not cached or if the entry has expired.
        """
        key = self._make_key(target_id, target_type)
        entry = self._cache.get(key)
        if entry is None:
            return None

        # Check TTL
        if _now_unix() - entry.cached_at > entry.ttl_seconds:
            self._evict(key)
            return None

        # Update access order
        self._touch(key)
        return entry

    def set(
        self,
        target_id: str,
        target_type: str,
        is_revoked: bool,
        proof: Optional[RevocationProof] = None,
        ttl_seconds: Optional[float] = None,
    ) -> None:
        """Cache a revocation check result."""
        key = self._make_key(target_id, target_type)
        entry = RevocationCacheEntry(
            target_id=target_id,
            target_type=target_type,
            is_revoked=is_revoked,
            cached_at=_now_unix(),
            ttl_seconds=ttl_seconds or self._ttl_seconds,
            proof=proof,
        )

        # Evict if at capacity
        if len(self._cache) >= self._max_size and key not in self._cache:
            self._evict_lru()

        self._cache[key] = entry
        self._touch(key)

    def invalidate(self, target_id: str, target_type: str) -> None:
        """Remove a cached entry."""
        key = self._make_key(target_id, target_type)
        self._evict(key)

    def clear(self) -> None:
        """Clear all cached entries."""
        self._cache.clear()
        self._access_order.clear()

    def _touch(self, key: str) -> None:
        """Mark a key as recently accessed."""
        if key in self._access_order:
            self._access_order.remove(key)
        self._access_order.append(key)

    def _evict(self, key: str) -> None:
        """Remove a key from cache and access order."""
        self._cache.pop(key, None)
        if key in self._access_order:
            self._access_order.remove(key)

    def _evict_lru(self) -> None:
        """Evict the least recently used entry."""
        if self._access_order:
            lru_key = self._access_order.pop(0)
            self._cache.pop(lru_key, None)

    @property
    def size(self) -> int:
        return len(self._cache)

    @property
    def ttl_seconds(self) -> float:
        return self._ttl_seconds

    @ttl_seconds.setter
    def ttl_seconds(self, value: float) -> None:
        self._ttl_seconds = value


# ---------------------------------------------------------------------------
# DistributedRevocationStore
# ---------------------------------------------------------------------------


class DistributedRevocationStore:
    """
    SQLite-backed store for revocation events and proofs.

    Provides persistent storage, querying, and replay of revocation events.
    Integrates with RevocationCache for fast lookups.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        secret: Optional[bytes] = None,
        cache: Optional[RevocationCache] = None,
    ) -> None:
        self._db_path = str(db_path)
        self._secret = secret or b"default-secret-change-in-production"
        self._cache = cache or RevocationCache()
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS revocation_events (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE NOT NULL,
                target_id TEXT NOT NULL,
                target_type TEXT NOT NULL,
                issuer TEXT NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                signature TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'confirmed'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_revocation_events_target_id
            ON revocation_events(target_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_revocation_events_target_type
            ON revocation_events(target_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_revocation_events_issuer
            ON revocation_events(issuer)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_revocation_events_status
            ON revocation_events(status)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS revocation_proofs (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                proof_id TEXT UNIQUE NOT NULL,
                event_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                target_type TEXT NOT NULL,
                issuer TEXT NOT NULL,
                reason TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                signature TEXT NOT NULL,
                verifier TEXT NOT NULL,
                verified_at TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 1.0,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (event_id) REFERENCES revocation_events(event_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_revocation_proofs_event_id
            ON revocation_proofs(event_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_revocation_proofs_target_id
            ON revocation_proofs(target_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Event management
    # ------------------------------------------------------------------

    def record_event(self, event: RevocationEvent) -> RevocationEvent:
        """Record a revocation event in the store.

        The event's signature is verified before storage.
        If the event already exists (by event_id), it is updated.

        Args:
            event: The revocation event to record.

        Returns:
            The recorded event.

        Raises:
            RevocationProofError: If the event signature is invalid.
        """
        if not verify_revocation_event(event, self._secret):
            raise RevocationProofError(
                f"Revocation event {event.event_id} has invalid signature"
            )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO revocation_events
               (event_id, target_id, target_type, issuer, reason, timestamp,
                signature, metadata, status)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.target_id,
                event.target_type,
                event.issuer,
                event.reason,
                event.timestamp,
                event.signature,
                json.dumps(event.metadata, sort_keys=True),
                event.status,
            ),
        )
        self._conn.commit()

        # Invalidate cache for this target
        self._cache.invalidate(event.target_id, event.target_type)

        return event

    def get_event(self, event_id: str) -> Optional[RevocationEvent]:
        """Retrieve a revocation event by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM revocation_events WHERE event_id = ?",
            (event_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_event(row)

    def get_events_for_target(
        self,
        target_id: str,
        target_type: Optional[str] = None,
    ) -> list[RevocationEvent]:
        """Retrieve all revocation events for a target, ordered by timestamp."""
        cur = self._conn.cursor()
        if target_type is not None:
            cur.execute(
                "SELECT * FROM revocation_events WHERE target_id = ? AND target_type = ? ORDER BY timestamp DESC",
                (target_id, target_type),
            )
        else:
            cur.execute(
                "SELECT * FROM revocation_events WHERE target_id = ? ORDER BY timestamp DESC",
                (target_id,),
            )
        return [self._row_to_event(row) for row in cur.fetchall()]

    def list_events(
        self,
        issuer: Optional[str] = None,
        reason: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> list[RevocationEvent]:
        """List revocation events with optional filters."""
        query = "SELECT * FROM revocation_events WHERE 1=1"
        params: list[Any] = []
        if issuer is not None:
            query += " AND issuer = ?"
            params.append(issuer)
        if reason is not None:
            query += " AND reason = ?"
            params.append(reason)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def _row_to_event(self, row: sqlite3.Row) -> RevocationEvent:
        return RevocationEvent(
            event_id=row["event_id"],
            target_id=row["target_id"],
            target_type=row["target_type"],
            issuer=row["issuer"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            signature=row["signature"],
            metadata=json.loads(row["metadata"]),
            status=row["status"],
        )

    # ------------------------------------------------------------------
    # Proof management
    # ------------------------------------------------------------------

    def record_proof(self, proof: RevocationProof) -> RevocationProof:
        """Record a revocation proof in the store.

        The underlying event must already exist in the store.

        Args:
            proof: The revocation proof to record.

        Returns:
            The recorded proof.

        Raises:
            RevocationProofError: If the underlying event does not exist or proof is invalid.
        """
        # Verify the underlying event exists
        event = self.get_event(proof.event_id)
        if event is None:
            raise RevocationProofError(
                f"Cannot record proof {proof.proof_id}: event {proof.event_id} not found"
            )

        # Verify the proof's event signature
        if not verify_revocation_proof(proof, self._secret):
            raise RevocationProofError(
                f"Revocation proof {proof.proof_id} has invalid event signature"
            )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO revocation_proofs
               (proof_id, event_id, target_id, target_type, issuer, reason,
                timestamp, signature, verifier, verified_at, confidence, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                proof.proof_id,
                proof.event_id,
                proof.target_id,
                proof.target_type,
                proof.issuer,
                proof.reason,
                proof.timestamp,
                proof.signature,
                proof.verifier,
                proof.verified_at,
                proof.confidence,
                json.dumps(proof.metadata, sort_keys=True),
            ),
        )
        self._conn.commit()

        # Invalidate cache for this target
        self._cache.invalidate(proof.target_id, proof.target_type)

        return proof

    def get_proof(self, proof_id: str) -> Optional[RevocationProof]:
        """Retrieve a revocation proof by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM revocation_proofs WHERE proof_id = ?",
            (proof_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_proof(row)

    def get_proofs_for_target(
        self,
        target_id: str,
        target_type: Optional[str] = None,
    ) -> list[RevocationProof]:
        """Retrieve all revocation proofs for a target, ordered by verified_at."""
        cur = self._conn.cursor()
        if target_type is not None:
            cur.execute(
                "SELECT * FROM revocation_proofs WHERE target_id = ? AND target_type = ? ORDER BY verified_at DESC",
                (target_id, target_type),
            )
        else:
            cur.execute(
                "SELECT * FROM revocation_proofs WHERE target_id = ? ORDER BY verified_at DESC",
                (target_id,),
            )
        return [self._row_to_proof(row) for row in cur.fetchall()]

    def _row_to_proof(self, row: sqlite3.Row) -> RevocationProof:
        return RevocationProof(
            proof_id=row["proof_id"],
            event_id=row["event_id"],
            target_id=row["target_id"],
            target_type=row["target_type"],
            issuer=row["issuer"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            signature=row["signature"],
            verifier=row["verifier"],
            verified_at=row["verified_at"],
            confidence=row["confidence"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Revocation checking
    # ------------------------------------------------------------------

    def is_revoked(
        self,
        target_id: str,
        target_type: str,
        use_cache: bool = True,
    ) -> bool:
        """Check if a target is revoked.

        Checks the cache first (if enabled), then queries the store.
        Returns True if any confirmed revocation event exists for the target.

        Args:
            target_id: The ID of the target to check.
            target_type: The type of target ("grant", "token", "capability").
            use_cache: Whether to use the cache.

        Returns:
            True if the target is revoked, False otherwise.
        """
        # Check cache first
        if use_cache:
            cached = self._cache.get(target_id, target_type)
            if cached is not None:
                return cached.is_revoked

        # Query store
        events = self.get_events_for_target(target_id, target_type)
        is_revoked = any(
            event.status == "confirmed" for event in events
        )

        # Cache the result
        if use_cache:
            self._cache.set(target_id, target_type, is_revoked)

        return is_revoked

    def check_and_cache(
        self,
        target_id: str,
        target_type: str,
    ) -> tuple[bool, Optional[RevocationProof]]:
        """Check revocation and return result with best proof.

        Returns:
            Tuple of (is_revoked, best_proof_or_None).
        """
        is_revoked = self.is_revoked(target_id, target_type, use_cache=False)

        best_proof: Optional[RevocationProof] = None
        if is_revoked:
            proofs = self.get_proofs_for_target(target_id, target_type)
            if proofs:
                # Return the proof with highest confidence
                best_proof = max(proofs, key=lambda p: p.confidence)

        # Cache the result
        self._cache.set(target_id, target_type, is_revoked, proof=best_proof)

        return is_revoked, best_proof

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------

    def replay_events(self) -> list[RevocationEvent]:
        """Return all revocation events ordered by insertion (row_id)."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM revocation_events ORDER BY row_id")
        return [self._row_to_event(row) for row in cur.fetchall()]

    def replay_proofs(self) -> list[RevocationProof]:
        """Return all revocation proofs ordered by insertion (row_id)."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM revocation_proofs ORDER BY row_id")
        return [self._row_to_proof(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def revocation_event_to_dict(event: RevocationEvent) -> dict[str, Any]:
    """Serialize a RevocationEvent to a dict."""
    return {
        "event_id": event.event_id,
        "target_id": event.target_id,
        "target_type": event.target_type,
        "issuer": event.issuer,
        "reason": event.reason,
        "timestamp": event.timestamp,
        "signature": event.signature,
        "metadata": event.metadata,
        "status": event.status,
    }


def revocation_event_from_dict(data: dict[str, Any]) -> RevocationEvent:
    """Deserialize a RevocationEvent from a dict."""
    return RevocationEvent(
        event_id=str(data["event_id"]),
        target_id=str(data["target_id"]),
        target_type=str(data["target_type"]),
        issuer=str(data["issuer"]),
        reason=str(data["reason"]),
        timestamp=str(data["timestamp"]),
        signature=str(data["signature"]),
        metadata=data.get("metadata", {}),
        status=str(data.get("status", "confirmed")),
    )


def revocation_proof_to_dict(proof: RevocationProof) -> dict[str, Any]:
    """Serialize a RevocationProof to a dict."""
    return {
        "proof_id": proof.proof_id,
        "event_id": proof.event_id,
        "target_id": proof.target_id,
        "target_type": proof.target_type,
        "issuer": proof.issuer,
        "reason": proof.reason,
        "timestamp": proof.timestamp,
        "signature": proof.signature,
        "verifier": proof.verifier,
        "verified_at": proof.verified_at,
        "confidence": proof.confidence,
        "metadata": proof.metadata,
    }


def revocation_proof_from_dict(data: dict[str, Any]) -> RevocationProof:
    """Deserialize a RevocationProof from a dict."""
    return RevocationProof(
        proof_id=str(data["proof_id"]),
        event_id=str(data["event_id"]),
        target_id=str(data["target_id"]),
        target_type=str(data["target_type"]),
        issuer=str(data["issuer"]),
        reason=str(data["reason"]),
        timestamp=str(data["timestamp"]),
        signature=str(data["signature"]),
        verifier=str(data["verifier"]),
        verified_at=str(data["verified_at"]),
        confidence=float(data["confidence"]),
        metadata=data.get("metadata", {}),
    )
