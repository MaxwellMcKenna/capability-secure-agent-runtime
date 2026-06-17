"""
Reproducibility metadata: record environment, command, dependency, input, seed,
time, version, and hash metadata for repeatable verification.

Provides a narrow module with typed dataclasses, deterministic content hashing,
HMAC signing, and a SQLite-backed store with state transitions that require
explicit authority inputs for sensitive operations.

Each ReproducibilityMetadata record can be inspected, replayed, or verified
by later waves.

Status transitions:
  - drafted → finalized (requires authority_token)
  - finalized → verified  (requires authority_token)
  - drafted → revoked   (requires authority_token)
  - finalized → revoked (requires authority_token)
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_STATUSES = frozenset({"drafted", "finalized", "verified", "revoked"})

# Transitions that require authority
_TRANSITIONS_REQUIRING_AUTHORITY: dict[str, frozenset[str]] = {
    "drafted": frozenset({"finalized", "revoked"}),
    "finalized": frozenset({"verified", "revoked"}),
    "verified": frozenset(),
    "revoked": frozenset(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReproducibilityMetadataError(Exception):
    """Base exception for reproducibility metadata errors."""
    pass


class InvalidStatusError(ReproducibilityMetadataError):
    """Raised when an unknown status is used."""
    def __init__(self, status: str) -> None:
        self.status = status
        super().__init__(f"Invalid status: {status!r}")


class InvalidStateTransitionError(ReproducibilityMetadataError):
    """Raised when an illegal status transition is attempted."""
    def __init__(self, from_status: str, to_status: str, reason: str = "") -> None:
        self.from_status = from_status
        self.to_status = to_status
        msg = f"Cannot transition from {from_status!r} to {to_status!r}"
        if reason:
            msg += f": {reason}"
        super().__init__(msg)


class AuthorityRequiredError(ReproducibilityMetadataError):
    """Raised when a sensitive operation is attempted without authority."""
    def __init__(self, operation: str) -> None:
        self.operation = operation
        super().__init__(f"Authority token required for '{operation}'")


class RecordNotFoundError(ReproducibilityMetadataError):
    """Raised when a metadata record is not found."""
    def __init__(self, record_id: str) -> None:
        self.record_id = record_id
        super().__init__(f"Reproducibility metadata record not found: {record_id!r}")


class VerificationError(ReproducibilityMetadataError):
    """Raised when a verification check fails."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class EnvironmentMetadata:
    """Environment details of the execution."""
    system: str = ""
    node: str = ""
    release: str = ""
    version: str = ""
    machine: str = ""
    python_version: str = ""
    env_vars_hash: str = ""
    cwd: str = ""


@dataclass
class DependencyMetadata:
    """Map of package names to versions."""
    packages: Dict[str, str] = field(default_factory=dict)

    def to_sorted_dict(self) -> Dict[str, str]:
        return dict(sorted(self.packages.items()))


@dataclass
class ReproducibilityMetadata:
    """
    A record of inputs, environment, and hashes for reproducible verification.

    Includes:
    - environment snapshot
    - command line
    - dependencies
    - input hash (SHA-256 of the actual input data)
    - random seed
    - timestamp
    - version string
    - content hash (computed over the above fields)
    - optional HMAC signature
    - status (drafted, finalized, verified, revoked)
    - optional proof reference (for verification)
    """
    record_id: str = ""
    environment: EnvironmentMetadata = field(default_factory=EnvironmentMetadata)
    command: List[str] = field(default_factory=list)
    dependencies: DependencyMetadata = field(default_factory=DependencyMetadata)
    input_hash: str = ""
    seed: int = 0
    timestamp: str = ""
    version: str = ""
    content_hash: str = ""
    signature: str = ""
    status: str = "drafted"
    proof_ref: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.record_id:
            self.record_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()
        if self.status not in VALID_STATUSES:
            raise InvalidStatusError(self.status)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_json(data: dict[str, Any]) -> bytes:
    """Deterministic canonical JSON for hashing/signing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Content hash computation
# ---------------------------------------------------------------------------


def compute_content_hash(record: ReproducibilityMetadata) -> str:
    """
    Compute the SHA-256 hash of the reproducibility metadata fields
    that affect repeatability (excludes signature, status, proof_ref,
    record_id, and metadata).

    Returns the hex digest string.
    """
    payload = {
        "environment": asdict(record.environment),
        "command": record.command,
        "dependencies": record.dependencies.to_sorted_dict(),
        "input_hash": record.input_hash,
        "seed": record.seed,
        "timestamp": record.timestamp,
        "version": record.version,
    }
    return _sha256(_canonical_json(payload))


def update_content_hash(record: ReproducibilityMetadata) -> ReproducibilityMetadata:
    """
    Recompute and set the content_hash field on the record.
    Returns the same record (mutated in place).
    """
    record.content_hash = compute_content_hash(record)
    return record


# ---------------------------------------------------------------------------
# Signing and verification
# ---------------------------------------------------------------------------


def sign_record(record: ReproducibilityMetadata, secret: bytes) -> ReproducibilityMetadata:
    """
    Sign the record using HMAC-SHA256. The signature covers the
    content_hash (which already covers all relevant fields).

    Modifies the record in place and returns it.
    """
    if not record.content_hash:
        update_content_hash(record)
    signature = hmac.new(secret, record.content_hash.encode("utf-8"), hashlib.sha256).hexdigest()
    record.signature = signature
    return record


def verify_record(
    record: ReproducibilityMetadata,
    secret: bytes,
    raise_on_invalid: bool = True,
) -> bool:
    """
    Verify the record's HMAC signature. Returns True if valid.

    Args:
        record: The metadata record.
        secret: The HMAC secret.
        raise_on_invalid: If True, raises VerificationError on failure.

    Raises:
        VerificationError: If the signature is missing or invalid (when raise_on_invalid=True).
    """
    if not record.signature:
        if raise_on_invalid:
            raise VerificationError("Record has no signature")
        return False

    if not record.content_hash:
        update_content_hash(record)

    expected = hmac.new(secret, record.content_hash.encode("utf-8"), hashlib.sha256).hexdigest()
    valid = hmac.compare_digest(expected, record.signature)

    if not valid and raise_on_invalid:
        raise VerificationError("Signature verification failed")
    return valid


# ---------------------------------------------------------------------------
# ReproducibilityMetadataStore (SQLite-backed)
# ---------------------------------------------------------------------------


class ReproducibilityMetadataStore:
    """
    Persistence layer for reproducibility metadata records.

    Supports create, get, list, finalize, verify, sign, and revocation
    with explicit authority token requirements for sensitive transitions.
    """

    def __init__(self, db_path: Union[str, Path] = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS reproducibility_metadata (
                record_id TEXT PRIMARY KEY,
                environment TEXT NOT NULL,
                command TEXT NOT NULL,
                dependencies TEXT NOT NULL,
                input_hash TEXT NOT NULL,
                seed INTEGER NOT NULL,
                timestamp TEXT NOT NULL,
                version TEXT NOT NULL,
                content_hash TEXT NOT NULL DEFAULT '',
                signature TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'drafted',
                proof_ref TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        self._conn.commit()

    def create(self, record: ReproducibilityMetadata) -> ReproducibilityMetadata:
        """Insert a new record into the store. Computes content_hash if missing."""
        if not record.content_hash:
            update_content_hash(record)

        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO reproducibility_metadata
               (record_id, environment, command, dependencies, input_hash, seed,
                timestamp, version, content_hash, signature, status, proof_ref, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                record.record_id,
                json.dumps(asdict(record.environment), sort_keys=True, default=str),
                json.dumps(record.command),
                json.dumps(record.dependencies.to_sorted_dict()),
                record.input_hash,
                record.seed,
                record.timestamp,
                record.version,
                record.content_hash,
                record.signature,
                record.status,
                record.proof_ref,
                json.dumps(record.metadata, sort_keys=True, default=str),
            ),
        )
        self._conn.commit()
        return record

    def get(self, record_id: str) -> Optional[ReproducibilityMetadata]:
        """Retrieve a record by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM reproducibility_metadata WHERE record_id = ?", (record_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def require(self, record_id: str) -> ReproducibilityMetadata:
        """Retrieve a record by ID or raise RecordNotFoundError."""
        record = self.get(record_id)
        if record is None:
            raise RecordNotFoundError(record_id)
        return record

    def list(
        self,
        status: Optional[str] = None,
        limit: int = 100,
    ) -> List[ReproducibilityMetadata]:
        """List records, optionally filtered by status."""
        cur = self._conn.cursor()
        query = "SELECT * FROM reproducibility_metadata"
        params: list[Any] = []
        if status is not None:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY timestamp DESC LIMIT ?"
        params.append(limit)
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(
        self,
        record_id: str,
        new_status: str,
        authority_token: Optional[str] = None,
    ) -> ReproducibilityMetadata:
        """Internal: apply status transition with authority check."""
        record = self.require(record_id)
        current = record.status

        if new_status not in VALID_STATUSES:
            raise InvalidStatusError(new_status)

        allowed_transitions = {
            "drafted": {"finalized", "revoked"},
            "finalized": {"verified", "revoked"},
            "verified": set(),
            "revoked": set(),
        }

        if new_status not in allowed_transitions.get(current, set()):
            raise InvalidStateTransitionError(current, new_status)

        # Authority required for certain transitions
        if (current in _TRANSITIONS_REQUIRING_AUTHORITY and
                new_status in _TRANSITIONS_REQUIRING_AUTHORITY[current]):
            if not authority_token:
                raise AuthorityRequiredError(
                    f"transition from '{current}' to '{new_status}'"
                )

        cur = self._conn.cursor()
        cur.execute(
            "UPDATE reproducibility_metadata SET status = ? WHERE record_id = ?",
            (new_status, record_id),
        )
        self._conn.commit()

        record.status = new_status
        return record

    def finalize(
        self, record_id: str, authority_token: str
    ) -> ReproducibilityMetadata:
        """Transition from drafted to finalized. Requires authority_token."""
        return self._transition(record_id, "finalized", authority_token=authority_token)

    def verify_status(
        self, record_id: str, authority_token: str
    ) -> ReproducibilityMetadata:
        """Transition from finalized to verified. Requires authority_token."""
        return self._transition(record_id, "verified", authority_token=authority_token)

    def revoke(
        self, record_id: str, authority_token: str
    ) -> ReproducibilityMetadata:
        """Revoke a record. Works from drafted or finalized. Requires authority_token."""
        return self._transition(record_id, "revoked", authority_token=authority_token)

    # ------------------------------------------------------------------
    # Signing within the store
    # ------------------------------------------------------------------

    def sign(
        self, record_id: str, secret: bytes, authority_token: str
    ) -> ReproducibilityMetadata:
        """
        Sign a record. Requires authority_token.
        Only allowed for records in 'finalized' status.
        """
        record = self.require(record_id)
        if record.status not in ("finalized",):
            raise InvalidStateTransitionError(
                record.status, "sign",
                reason="Record must be finalized before signing"
            )
        if not authority_token:
            raise AuthorityRequiredError("signing")
        sign_record(record, secret)
        # Persist signature
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE reproducibility_metadata SET signature = ? WHERE record_id = ?",
            (record.signature, record_id),
        )
        self._conn.commit()
        return record

    def verify(
        self, record_id: str, secret: bytes
    ) -> bool:
        """
        Verify the HMAC signature of a record.
        No authority token needed; this is read-only verification.
        """
        record = self.require(record_id)
        if not record.content_hash:
            update_content_hash(record)
        return verify_record(record, secret, raise_on_invalid=False)

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete(self, record_id: str, authority_token: str) -> bool:
        """
        Delete a record. Requires authority_token.
        Only allowed if status is 'revoked'.
        """
        record = self.require(record_id)
        if record.status != "revoked":
            raise InvalidStateTransitionError(
                record.status, "delete",
                reason="Record must be revoked before deletion"
            )
        if not authority_token:
            raise AuthorityRequiredError("delete")
        cur = self._conn.cursor()
        cur.execute("DELETE FROM reproducibility_metadata WHERE record_id = ?", (record_id,))
        self._conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Serialization helpers (row → record)
    # ------------------------------------------------------------------

    def _row_to_record(self, row: sqlite3.Row) -> ReproducibilityMetadata:
        return ReproducibilityMetadata(
            record_id=row["record_id"],
            environment=EnvironmentMetadata(
                **json.loads(row["environment"])
            ),
            command=json.loads(row["command"]),
            dependencies=DependencyMetadata(
                packages=json.loads(row["dependencies"])
            ),
            input_hash=row["input_hash"],
            seed=row["seed"],
            timestamp=row["timestamp"],
            version=row["version"],
            content_hash=row["content_hash"],
            signature=row["signature"],
            status=row["status"],
            proof_ref=row["proof_ref"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._conn.close()


# ---------------------------------------------------------------------------
# Utility: create a basic record from a command and input hash
# ---------------------------------------------------------------------------


def create_basic_record(
    command: List[str],
    input_hash: str,
    seed: int = 0,
    version: str = "1.0.0",
    proof_ref: str = "",
    metadata: Optional[Dict[str, Any]] = None,
    environment: Optional[EnvironmentMetadata] = None,
    dependencies: Optional[DependencyMetadata] = None,
) -> ReproducibilityMetadata:
    """
    Create a ReproducibilityMetadata record with sensible defaults
    for environment snapshot and dependencies (auto-captured).
    """
    import platform
    import sys
    import os
    import hashlib as hl

    if environment is None:
        # Build a snapshot but only hash env vars to avoid leaking secrets
        env_json = json.dumps(dict(sorted(os.environ.items())), default=str)
        env_hash = hl.sha256(env_json.encode("utf-8")).hexdigest()
        environment = EnvironmentMetadata(
            system=platform.system(),
            node=platform.node(),
            release=platform.release(),
            version=platform.version(),
            machine=platform.machine(),
            python_version=sys.version,
            env_vars_hash=env_hash,
            cwd=str(Path.cwd()),
        )

    if dependencies is None:
        # Minimal example: capture if setuptools/pkg_resources available,
        # otherwise empty.
        dependencies_dict: Dict[str, str] = {}
        try:
            import pkg_resources  # type: ignore
            for dist in pkg_resources.working_set:
                dependencies_dict[dist.key] = dist.version
        except Exception:
            # Fallback: empty
            pass
        dependencies = DependencyMetadata(packages=dependencies_dict)

    record = ReproducibilityMetadata(
        environment=environment,
        command=command,
        dependencies=dependencies,
        input_hash=input_hash,
        seed=seed,
        version=version,
        proof_ref=proof_ref,
        metadata=metadata or {},
    )

    update_content_hash(record)
    return record
