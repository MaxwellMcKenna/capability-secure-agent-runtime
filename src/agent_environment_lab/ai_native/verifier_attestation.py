"""
Verifier Attestation: sign verifier results and bind them to object refs and state hashes.

Provides VerifierAttestation dataclass and VerifierAttestationStore for creating,
signing, verifying, and persisting attestations that bind verifier results to
object references and state hashes. Supports HMAC-SHA256 signing over canonical JSON.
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
from typing import Any, Optional

from agent_environment_lab.ai_native.object_ref import (
    InvalidObjectRefError,
    UnknownKindError,
    is_object_ref,
    parse_object_ref,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
DEFAULT_HASH_ALGORITHM = "sha256"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VerifierAttestationError(Exception):
    """Base exception for verifier attestation errors."""
    pass


class InvalidAttestationError(VerifierAttestationError):
    """Raised when an attestation is malformed or invalid."""
    pass


class SignatureVerificationError(VerifierAttestationError):
    """Raised when signature verification fails."""
    pass


class AttestationNotFoundError(VerifierAttestationError):
    """Raised when an attestation is not found."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_json(data: dict[str, Any]) -> bytes:
    """Deterministic canonical JSON encoding for signing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _compute_hash(data: dict[str, Any], algorithm: str = DEFAULT_HASH_ALGORITHM) -> str:
    """Compute a hash of canonical JSON data."""
    canonical = _canonical_json(data)
    if algorithm == "sha256":
        return hashlib.sha256(canonical).hexdigest()
    elif algorithm == "sha512":
        return hashlib.sha512(canonical).hexdigest()
    else:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}")


def _validate_object_ref(ref: str, field_name: str) -> None:
    """Validate a single object reference string."""
    if not ref:
        raise InvalidAttestationError(f"{field_name} is empty")
    try:
        parse_object_ref(ref)
    except (InvalidObjectRefError, UnknownKindError) as e:
        raise InvalidAttestationError(f"Invalid {field_name} {ref!r}: {e}") from e


# ---------------------------------------------------------------------------
# VerifierAttestation dataclass
# ---------------------------------------------------------------------------


@dataclass
class VerifierAttestation:
    """A signed attestation binding a verifier result to an object ref and state hash.

    Fields:
        attestation_id: Unique identifier for this attestation.
        verifier_id: The verifier that produced the result.
        verifier_name: Human-readable name of the verifier.
        object_ref: The ai:// object reference the verifier was run against.
        state_hash: Hash of the state at the time of verification.
        passed: Whether the verifier passed.
        confidence: Confidence score (0.0 to 1.0).
        evidence: Arbitrary evidence dict from the verifier run.
        metadata: Additional metadata.
        signature: HMAC-SHA256 signature over canonical fields.
        schema_version: Version of the attestation schema.
        created_at: ISO timestamp of creation.
    """
    attestation_id: str = ""
    verifier_id: str = ""
    verifier_name: str = ""
    object_ref: str = ""
    state_hash: str = ""
    passed: bool = False
    confidence: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    signature: str = ""
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.attestation_id:
            self.attestation_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    # ------------------------------------------------------------------
    # Serialization helpers
    # ------------------------------------------------------------------

    def _signing_data(self) -> dict[str, Any]:
        """Return the canonical data used for signing (excludes signature)."""
        return {
            "attestation_id": self.attestation_id,
            "verifier_id": self.verifier_id,
            "verifier_name": self.verifier_name,
            "object_ref": self.object_ref,
            "state_hash": self.state_hash,
            "passed": self.passed,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "metadata": self.metadata,
            "schema_version": self.schema_version,
            "created_at": self.created_at,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VerifierAttestation:
        """Deserialize from a dict, filling missing fields with defaults."""
        return cls(
            attestation_id=data.get("attestation_id", ""),
            verifier_id=data.get("verifier_id", ""),
            verifier_name=data.get("verifier_name", ""),
            object_ref=data.get("object_ref", ""),
            state_hash=data.get("state_hash", ""),
            passed=data.get("passed", False),
            confidence=data.get("confidence", 0.0),
            evidence=data.get("evidence", {}),
            metadata=data.get("metadata", {}),
            signature=data.get("signature", ""),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
        )

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> VerifierAttestation:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise InvalidAttestationError(f"Failed to parse JSON: {e}") from e
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Signing and verification
# ---------------------------------------------------------------------------


def sign_attestation(
    attestation: VerifierAttestation,
    secret: bytes,
) -> VerifierAttestation:
    """Sign an attestation with HMAC-SHA256.

    The signature is computed over all fields except 'signature' itself.

    Args:
        attestation: The attestation to sign (modified in place and returned).
        secret: The HMAC secret key.

    Returns:
        The same attestation with its signature field set.
    """
    data = _canonical_json(attestation._signing_data())
    attestation.signature = hmac.new(secret, data, hashlib.sha256).hexdigest()
    return attestation


def verify_attestation(
    attestation: VerifierAttestation,
    secret: bytes,
) -> bool:
    """Verify the HMAC-SHA256 signature of an attestation.

    Args:
        attestation: The attestation to verify.
        secret: The HMAC secret key.

    Returns:
        True if the signature is valid, False otherwise.
    """
    if not attestation.signature:
        return False
    data = _canonical_json(attestation._signing_data())
    expected = hmac.new(secret, data, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, attestation.signature)


# ---------------------------------------------------------------------------
# Attestation creation helpers
# ---------------------------------------------------------------------------


def create_attestation(
    verifier_id: str,
    verifier_name: str,
    object_ref: str,
    state_hash: str,
    passed: bool,
    confidence: float = 0.0,
    evidence: Optional[dict[str, Any]] = None,
    metadata: Optional[dict[str, Any]] = None,
    secret: Optional[bytes] = None,
) -> VerifierAttestation:
    """Create and optionally sign a verifier attestation.

    Args:
        verifier_id: The verifier that produced the result.
        verifier_name: Human-readable name of the verifier.
        object_ref: The ai:// object reference the verifier was run against.
        state_hash: Hash of the state at the time of verification.
        passed: Whether the verifier passed.
        confidence: Confidence score (0.0 to 1.0).
        evidence: Arbitrary evidence dict from the verifier run.
        metadata: Additional metadata.
        secret: Optional HMAC secret key. If provided, the attestation is signed.

    Returns:
        A new VerifierAttestation, optionally signed.

    Raises:
        InvalidAttestationError: If object_ref is invalid.
    """
    _validate_object_ref(object_ref, "object_ref")

    if not state_hash:
        raise InvalidAttestationError("state_hash is empty")

    attestation = VerifierAttestation(
        verifier_id=verifier_id,
        verifier_name=verifier_name,
        object_ref=object_ref,
        state_hash=state_hash,
        passed=passed,
        confidence=confidence,
        evidence=evidence or {},
        metadata=metadata or {},
    )

    if secret is not None:
        sign_attestation(attestation, secret)

    return attestation


def compute_state_hash(state: dict[str, Any], algorithm: str = DEFAULT_HASH_ALGORITHM) -> str:
    """Compute a hash of a state dict for use in attestations.

    Args:
        state: The state dict to hash.
        algorithm: Hash algorithm ('sha256' or 'sha512').

    Returns:
        Hex digest string.
    """
    return _compute_hash(state, algorithm)


# ---------------------------------------------------------------------------
# VerifierAttestationStore
# ---------------------------------------------------------------------------


class VerifierAttestationStore:
    """SQLite-backed store for verifier attestations.

    Supports creating, signing, verifying, and querying attestations.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cursor = self._conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS verifier_attestations (
                attestation_id TEXT PRIMARY KEY,
                verifier_id TEXT NOT NULL,
                verifier_name TEXT NOT NULL,
                object_ref TEXT NOT NULL,
                state_hash TEXT NOT NULL,
                passed INTEGER NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.0,
                evidence TEXT NOT NULL DEFAULT '{}',
                metadata TEXT NOT NULL DEFAULT '{}',
                signature TEXT NOT NULL DEFAULT '',
                schema_version TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_attestations_verifier_id
            ON verifier_attestations(verifier_id)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_attestations_object_ref
            ON verifier_attestations(object_ref)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_attestations_passed
            ON verifier_attestations(passed)
        """)
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_attestations_created_at
            ON verifier_attestations(created_at)
        """)
        self._conn.commit()

    def store(self, attestation: VerifierAttestation) -> VerifierAttestation:
        """Store an attestation in the database.

        Args:
            attestation: The attestation to store.

        Returns:
            The stored attestation.

        Raises:
            InvalidAttestationError: If the attestation has invalid fields.
        """
        _validate_object_ref(attestation.object_ref, "object_ref")
        if not attestation.verifier_id:
            raise InvalidAttestationError("verifier_id is empty")
        if not attestation.state_hash:
            raise InvalidAttestationError("state_hash is empty")

        cursor = self._conn.cursor()
        cursor.execute(
            """INSERT OR REPLACE INTO verifier_attestations
               (attestation_id, verifier_id, verifier_name, object_ref, state_hash,
                passed, confidence, evidence, metadata, signature, schema_version, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                attestation.attestation_id,
                attestation.verifier_id,
                attestation.verifier_name,
                attestation.object_ref,
                attestation.state_hash,
                1 if attestation.passed else 0,
                attestation.confidence,
                json.dumps(attestation.evidence, default=str, sort_keys=True),
                json.dumps(attestation.metadata, default=str, sort_keys=True),
                attestation.signature,
                attestation.schema_version,
                attestation.created_at,
            ),
        )
        self._conn.commit()
        return attestation

    def get(self, attestation_id: str) -> VerifierAttestation | None:
        """Retrieve an attestation by ID.

        Args:
            attestation_id: The attestation ID.

        Returns:
            The attestation if found, None otherwise.
        """
        cursor = self._conn.cursor()
        cursor.execute(
            "SELECT * FROM verifier_attestations WHERE attestation_id = ?",
            (attestation_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None
        return self._row_to_attestation(row)

    def require(self, attestation_id: str) -> VerifierAttestation:
        """Retrieve an attestation by ID, raising AttestationNotFoundError if not found.

        Args:
            attestation_id: The attestation ID.

        Returns:
            The attestation.

        Raises:
            AttestationNotFoundError: If the attestation is not found.
        """
        attestation = self.get(attestation_id)
        if attestation is None:
            raise AttestationNotFoundError(f"Attestation '{attestation_id}' not found")
        return attestation

    def list(
        self,
        verifier_id: str | None = None,
        object_ref: str | None = None,
        passed: bool | None = None,
        limit: int = 100,
    ) -> list[VerifierAttestation]:
        """List attestations, optionally filtered.

        Args:
            verifier_id: Optional filter by verifier ID.
            object_ref: Optional filter by object reference.
            passed: Optional filter by pass/fail status.
            limit: Maximum number of results (default 100).

        Returns:
            A list of matching attestations, ordered by created_at descending.
        """
        cursor = self._conn.cursor()
        query = "SELECT * FROM verifier_attestations"
        conditions: list[str] = []
        params: list[Any] = []

        if verifier_id is not None:
            conditions.append("verifier_id = ?")
            params.append(verifier_id)
        if object_ref is not None:
            conditions.append("object_ref = ?")
            params.append(object_ref)
        if passed is not None:
            conditions.append("passed = ?")
            params.append(1 if passed else 0)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        cursor.execute(query, params)
        return [self._row_to_attestation(row) for row in cursor.fetchall()]

    def count(
        self,
        verifier_id: str | None = None,
        object_ref: str | None = None,
        passed: bool | None = None,
    ) -> int:
        """Count attestations, optionally filtered.

        Args:
            verifier_id: Optional filter by verifier ID.
            object_ref: Optional filter by object reference.
            passed: Optional filter by pass/fail status.

        Returns:
            The count of matching attestations.
        """
        cursor = self._conn.cursor()
        query = "SELECT COUNT(*) FROM verifier_attestations"
        conditions: list[str] = []
        params: list[Any] = []

        if verifier_id is not None:
            conditions.append("verifier_id = ?")
            params.append(verifier_id)
        if object_ref is not None:
            conditions.append("object_ref = ?")
            params.append(object_ref)
        if passed is not None:
            conditions.append("passed = ?")
            params.append(1 if passed else 0)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)

        cursor.execute(query, params)
        row = cursor.fetchone()
        return row[0] if row else 0

    def delete(self, attestation_id: str) -> bool:
        """Delete an attestation by ID.

        Args:
            attestation_id: The attestation ID.

        Returns:
            True if deleted, False if not found.
        """
        cursor = self._conn.cursor()
        cursor.execute(
            "DELETE FROM verifier_attestations WHERE attestation_id = ?",
            (attestation_id,),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def _row_to_attestation(self, row: sqlite3.Row) -> VerifierAttestation:
        return VerifierAttestation(
            attestation_id=row["attestation_id"],
            verifier_id=row["verifier_id"],
            verifier_name=row["verifier_name"],
            object_ref=row["object_ref"],
            state_hash=row["state_hash"],
            passed=bool(row["passed"]),
            confidence=row["confidence"],
            evidence=json.loads(row["evidence"]) if row["evidence"] else {},
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
            signature=row["signature"],
            schema_version=row["schema_version"],
            created_at=row["created_at"],
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
