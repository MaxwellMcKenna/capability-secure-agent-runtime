"""
Proof cache with invalidation rules.

Caches proof results by inputs, policy, environment, verifier version,
and dependency hashes. Explicit invalidation triggers allow downstream
consumers to eject stale entries when any constituent input changes.

State transitions are modelled explicitly so that later waves can
inspect, replay, or verify them.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

from agent_environment_lab.ai_native.proof_model import Proof


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProofCacheError(Exception):
    """Base exception for proof cache errors."""
    pass


class AuthorizationError(ProofCacheError):
    """Raised when an operation is attempted without sufficient authority."""
    pass


class CacheEntryNotFoundError(ProofCacheError):
    """Raised when a cache entry is not found."""
    pass


class InvalidCacheStateError(ProofCacheError):
    """Raised when an invalid state transition is attempted."""
    pass


class CacheAlreadyExistsError(ProofCacheError):
    """Raised when attempting to create a duplicate entry."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CacheEntryState(Enum):
    """Valid states for a proof cache entry."""
    VALID = "valid"          # entry is current and may be served
    INVALIDATED = "invalidated"  # entry has been deliberately evicted
    EXPIRED = "expired"      # entry timed out


# ---------------------------------------------------------------------------
# State transitions
# ---------------------------------------------------------------------------

_VALID_ENTRY_TRANSITIONS: dict[CacheEntryState, frozenset[CacheEntryState]] = {
    CacheEntryState.VALID: frozenset({CacheEntryState.INVALIDATED, CacheEntryState.EXPIRED}),
    CacheEntryState.INVALIDATED: frozenset(),
    CacheEntryState.EXPIRED: frozenset(),
}


def _validate_transition(current: CacheEntryState, new_state: CacheEntryState) -> None:
    if new_state not in _VALID_ENTRY_TRANSITIONS.get(current, frozenset()):
        raise InvalidCacheStateError(
            f"Cannot transition from {current.value} to {new_state.value}"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _sha256(data: str) -> str:
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _canonical_json(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# ProofInputs – the cache key components
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ProofInputs:
    """The inputs that determine a proof's outcome and therefore identity."""
    claim: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    verifier_ids: list[str] = field(default_factory=list)
    verifier_versions: dict[str, str] = field(default_factory=dict)
    policy_hash: str = ""
    environment_hash: str = ""
    dependency_hashes: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def input_hash(self) -> str:
        """Deterministic SHA-256 hash of the canonicalised inputs."""
        data = {
            "claim": self.claim,
            "evidence": self.evidence,
            "verifier_ids": sorted(self.verifier_ids),
            "verifier_versions": dict(sorted(self.verifier_versions.items())),
            "policy_hash": self.policy_hash,
            "environment_hash": self.environment_hash,
            "dependency_hashes": dict(sorted(self.dependency_hashes.items())),
            "metadata": self.metadata,
        }
        return _sha256(self.to_json(data))

    @staticmethod
    def to_json(data: dict[str, Any]) -> str:
        """Canonical JSON representation used for hashing."""
        return _canonical_json(data).decode("utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProofInputs:
        return cls(
            claim=data.get("claim", ""),
            evidence=data.get("evidence", {}),
            verifier_ids=data.get("verifier_ids", []),
            verifier_versions=data.get("verifier_versions", {}),
            policy_hash=data.get("policy_hash", ""),
            environment_hash=data.get("environment_hash", ""),
            dependency_hashes=data.get("dependency_hashes", {}),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# ProofCacheEntry
# ---------------------------------------------------------------------------


@dataclass
class ProofCacheEntry:
    """A single entry in the proof cache."""
    entry_id: str = ""
    input_hash: str = ""
    inputs: ProofInputs = field(default_factory=ProofInputs)
    result: dict[str, Any] = field(default_factory=dict)  # serialized Proof
    state: str = CacheEntryState.VALID.value
    created_at: str = ""
    updated_at: str = ""
    expires_at: str = ""

    def __post_init__(self) -> None:
        if not self.entry_id:
            self.entry_id = _generate_id()
        now = _now_iso()
        if not self.created_at:
            self.created_at = now
        if not self.updated_at:
            self.updated_at = now

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ProofCacheEntry:
        result_data = data.get("result", {})
        return cls(
            entry_id=data.get("entry_id", ""),
            input_hash=data.get("input_hash", ""),
            inputs=ProofInputs.from_dict(data.get("inputs", {})),
            result=result_data,
            state=data.get("state", CacheEntryState.VALID.value),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            expires_at=data.get("expires_at", ""),
        )


# ---------------------------------------------------------------------------
# ProofCache
# ---------------------------------------------------------------------------


class ProofCache:
    """
    SQLite-backed proof cache with invalidation rules.

    Each entry records the exact inputs that produced a proof result.
    Retrieval re-computes the current input hash and only serves an entry
    when it matches exactly.  Manual invalidation methods allow upstream
    changes (verifier version, policy hash, environment hash) to eject
    related entries.

    Authority is required for any mutation (put, invalidate, clear).
    Authority is modelled as a simple opaque token; real deployments
    should upgrade this to a capability proof.
    """

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        *,
        authority_token: str = "",
        ttl_seconds: Optional[float] = None,
    ) -> None:
        self._authority_token = authority_token
        self._ttl_seconds = ttl_seconds
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS proof_cache (
                entry_id TEXT PRIMARY KEY,
                input_hash TEXT NOT NULL,
                inputs TEXT NOT NULL,
                result TEXT NOT NULL,
                state TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                expires_at TEXT NOT NULL DEFAULT ''
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_cache_input_hash
            ON proof_cache(input_hash)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_cache_state
            ON proof_cache(state)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Authority
    # ------------------------------------------------------------------

    def _require_authority(self, token: str, operation: str) -> None:
        if not self._authority_token:
            return   # no token configured, allow all
        if token != self._authority_token:
            raise AuthorizationError(
                f"Token required for {operation}"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def put(
        self,
        inputs: ProofInputs,
        proof: Proof,
        *,
        authority: str = "",
        ttl_seconds: Optional[float] = None,
    ) -> ProofCacheEntry:
        """Store a proof result keyed by its inputs.

        Raises AuthorizationError if the caller cannot write.
        """
        self._require_authority(authority, "cache.put")

        input_hash = inputs.input_hash()

        # Prevent duplicate entries – caller should invalidate first if needed.
        existing = self._get_by_input_hash(input_hash)
        if existing is not None and existing.state == CacheEntryState.VALID.value:
            raise CacheAlreadyExistsError(
                f"Cache entry for hash {input_hash} already exists"
            )

        ttl = ttl_seconds if ttl_seconds is not None else self._ttl_seconds
        expires_at = ""
        if ttl is not None:
            expires_at = _now_iso()  # approximate; stored as timestamp at creation time
            # We'll compare on retrieval.

        entry = ProofCacheEntry(
            input_hash=input_hash,
            inputs=inputs,
            result=proof.to_dict(),
            state=CacheEntryState.VALID.value,
            created_at=_now_iso(),
            updated_at=_now_iso(),
            expires_at=expires_at,
        )

        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO proof_cache
               (entry_id, input_hash, inputs, result, state, created_at, updated_at, expires_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry.entry_id,
                entry.input_hash,
                json.dumps(entry.inputs.to_dict(), sort_keys=True),
                json.dumps(entry.result, sort_keys=True),
                entry.state,
                entry.created_at,
                entry.updated_at,
                entry.expires_at,
            ),
        )
        self._conn.commit()
        return entry

    def get(self, inputs: ProofInputs) -> Optional[Proof]:
        """Return the cached proof for the given inputs, if still valid.

        The entry is automatically invalidated if its hash does not match
        or it has expired.  No authority token is needed for reads.
        """
        input_hash = inputs.input_hash()
        entry = self._get_by_input_hash(input_hash)
        if entry is None:
            return None

        if entry.state != CacheEntryState.VALID.value:
            return None

        # Check TTL
        if entry.expires_at and _now_iso() >= entry.expires_at:
            self._set_entry_state(entry.entry_id, CacheEntryState.EXPIRED)
            return None

        # Verify hash consistency (should always match, but guard against db corruption)
        if entry.input_hash != input_hash:
            self._set_entry_state(entry.entry_id, CacheEntryState.INVALIDATED)
            return None

        return Proof.from_dict(entry.result)

    def invalidate(
        self,
        entry_id: str,
        *,
        authority: str = "",
    ) -> bool:
        """Manually invalidate a specific cache entry."""
        self._require_authority(authority, "cache.invalidate")
        entry = self._get_by_id(entry_id)
        if entry is None:
            return False
        self._set_entry_state(entry_id, CacheEntryState.INVALIDATED)
        return True

    def invalidate_by_verifier(
        self,
        verifier_id: str,
        *,
        authority: str = "",
    ) -> int:
        """Invalidate all entries that reference a given verifier."""
        self._require_authority(authority, "cache.invalidate_by_verifier")
        count = 0
        for entry in self._list_valid():
            if verifier_id in entry.inputs.verifier_ids:
                self._set_entry_state(entry.entry_id, CacheEntryState.INVALIDATED)
                count += 1
        return count

    def invalidate_by_policy_hash(
        self,
        policy_hash: str,
        *,
        authority: str = "",
    ) -> int:
        """Invalidate all entries whose policy hash differs."""
        self._require_authority(authority, "cache.invalidate_by_policy_hash")
        count = 0
        for entry in self._list_valid():
            if entry.inputs.policy_hash != policy_hash:
                self._set_entry_state(entry.entry_id, CacheEntryState.INVALIDATED)
                count += 1
        return count

    def invalidate_by_environment_hash(
        self,
        environment_hash: str,
        *,
        authority: str = "",
    ) -> int:
        """Invalidate all entries whose environment hash differs."""
        self._require_authority(authority, "cache.invalidate_by_environment_hash")
        count = 0
        for entry in self._list_valid():
            if entry.inputs.environment_hash != environment_hash:
                self._set_entry_state(entry.entry_id, CacheEntryState.INVALIDATED)
                count += 1
        return count

    def invalidate_by_dependency(
        self,
        dep_name: str,
        dep_hash: str,
        *,
        authority: str = "",
    ) -> int:
        """Invalidate entries where the named dependency hash differs."""
        self._require_authority(authority, "cache.invalidate_by_dependency")
        count = 0
        for entry in self._list_valid():
            stored_hash = entry.inputs.dependency_hashes.get(dep_name)
            if stored_hash is not None and stored_hash != dep_hash:
                self._set_entry_state(entry.entry_id, CacheEntryState.INVALIDATED)
                count += 1
        return count

    def clear(self, *, authority: str = "") -> int:
        """Remove all entries; return count of removed rows."""
        self._require_authority(authority, "cache.clear")
        cur = self._conn.cursor()
        cur.execute("SELECT COUNT(*) FROM proof_cache")
        count = cur.fetchone()[0]
        cur.execute("DELETE FROM proof_cache")
        self._conn.commit()
        return count

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_by_input_hash(self, input_hash: str) -> Optional[ProofCacheEntry]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM proof_cache WHERE input_hash = ? ORDER BY created_at DESC LIMIT 1",
            (input_hash,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def _get_by_id(self, entry_id: str) -> Optional[ProofCacheEntry]:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM proof_cache WHERE entry_id = ?", (entry_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def _list_valid(self) -> list[ProofCacheEntry]:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM proof_cache WHERE state = ?", (CacheEntryState.VALID.value,))
        return [self._row_to_entry(row) for row in cur.fetchall()]

    def _row_to_entry(self, row: sqlite3.Row) -> ProofCacheEntry:
        inputs_data = json.loads(row["inputs"])
        result_data = json.loads(row["result"])
        return ProofCacheEntry(
            entry_id=row["entry_id"],
            input_hash=row["input_hash"],
            inputs=ProofInputs.from_dict(inputs_data),
            result=result_data,
            state=row["state"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
        )

    def _set_entry_state(self, entry_id: str, new_state: CacheEntryState) -> None:
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE proof_cache SET state = ?, updated_at = ? WHERE entry_id = ?",
            (new_state.value, _now_iso(), entry_id),
        )
        self._conn.commit()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
