"""
Proof object model for the AI-native substrate.

Defines proof claims, evidence, witness, verifier, confidence, and scope.
Supports state transitions: PENDING -> VERIFYING -> PASSED/FAILED/EXPIRED -> REVOKED.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProofError(Exception):
    """Base exception for proof model errors."""
    pass


class InvalidStateTransitionError(ProofError):
    """Raised when an invalid state transition is attempted."""
    pass


class SerializationError(ProofError):
    """Raised when serialization/deserialization fails."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ProofState(Enum):
    """Possible states of a proof."""
    PENDING = "pending"
    VERIFYING = "verifying"
    PASSED = "passed"
    FAILED = "failed"
    EXPIRED = "expired"
    REVOKED = "revoked"


class ScopeKind(Enum):
    """Scope kinds for a proof."""
    COMMIT = "commit"
    SETTLEMENT = "settlement"
    ROLLBACK = "rollback"
    HUMAN_APPROVAL = "human_approval"
    VERIFICATION = "verification"
    AUDIT = "audit"


# ---------------------------------------------------------------------------
# Valid state transitions
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[ProofState, set[ProofState]] = {
    ProofState.PENDING: {ProofState.VERIFYING, ProofState.EXPIRED, ProofState.REVOKED},
    ProofState.VERIFYING: {ProofState.PASSED, ProofState.FAILED, ProofState.EXPIRED, ProofState.REVOKED},
    ProofState.PASSED: {ProofState.REVOKED},
    ProofState.FAILED: {ProofState.REVOKED},
    ProofState.EXPIRED: {ProofState.REVOKED},
    ProofState.REVOKED: set(),
}


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class Evidence:
    """A piece of evidence supporting a proof claim."""
    evidence_id: str = ""
    description: str = ""
    data: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.evidence_id:
            self.evidence_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class Witness:
    """A witness that attests to a proof claim."""
    witness_id: str = ""
    name: str = ""
    attestation: str = ""
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.witness_id:
            self.witness_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class VerifierResult:
    """Result from a single verifier evaluation."""
    verifier_id: str = ""
    passed: bool = False
    confidence: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)
    timestamp: str = ""

    def __post_init__(self) -> None:
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class Scope:
    """Scope definition for a proof."""
    kind: str = ""
    resource_ref: str = ""
    constraints: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Proof dataclass
# ---------------------------------------------------------------------------


@dataclass
class Proof:
    """A proof with claims, evidence, witnesses, verifier results, confidence, and scope."""
    proof_id: str = ""
    claim: str = ""
    state: str = ProofState.PENDING.value
    evidence: list[dict[str, Any]] = field(default_factory=list)
    witnesses: list[dict[str, Any]] = field(default_factory=list)
    verifier_results: list[dict[str, Any]] = field(default_factory=list)
    confidence: float = 0.0
    scope: Optional[dict[str, Any]] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.proof_id:
            self.proof_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(self, new_state: ProofState) -> None:
        current = ProofState(self.state)
        if new_state not in _VALID_TRANSITIONS.get(current, set()):
            raise InvalidStateTransitionError(
                f"Cannot transition from {current.value} to {new_state.value}"
            )
        self.state = new_state.value
        self.updated_at = _now_iso()

    def start_verification(self) -> None:
        """Transition from PENDING to VERIFYING."""
        self._transition(ProofState.VERIFYING)

    def mark_passed(self) -> None:
        """Transition from VERIFYING to PASSED."""
        self._transition(ProofState.PASSED)
        self._recompute_confidence()

    def mark_failed(self) -> None:
        """Transition from VERIFYING to FAILED."""
        self._transition(ProofState.FAILED)
        self.confidence = 0.0

    def mark_expired(self) -> None:
        """Transition from PENDING or VERIFYING to EXPIRED."""
        self._transition(ProofState.EXPIRED)

    def revoke(self) -> None:
        """Transition from any non-REVOKED state to REVOKED."""
        self._transition(ProofState.REVOKED)

    # ------------------------------------------------------------------
    # Evidence and witnesses
    # ------------------------------------------------------------------

    def add_evidence(self, evidence: Evidence) -> None:
        """Add an evidence item."""
        self.evidence.append(asdict(evidence))
        self.updated_at = _now_iso()

    def add_witness(self, witness: Witness) -> None:
        """Add a witness."""
        self.witnesses.append(asdict(witness))
        self.updated_at = _now_iso()

    def add_verifier_result(self, result: VerifierResult) -> None:
        """Add a verifier result and recompute confidence."""
        self.verifier_results.append(asdict(result))
        self._recompute_confidence()
        self.updated_at = _now_iso()

    def _recompute_confidence(self) -> None:
        """Recompute overall confidence from verifier results."""
        if not self.verifier_results:
            self.confidence = 0.0
            return
        total = 0.0
        count = 0
        for vr in self.verifier_results:
            if vr.get("passed", False):
                total += vr.get("confidence", 0.0)
                count += 1
        if count > 0:
            self.confidence = total / count
        else:
            self.confidence = 0.0

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Proof:
        """Deserialize from a dict, filling missing fields with defaults."""
        return cls(
            proof_id=data.get("proof_id", ""),
            claim=data.get("claim", ""),
            state=data.get("state", ProofState.PENDING.value),
            evidence=data.get("evidence", []),
            witnesses=data.get("witnesses", []),
            verifier_results=data.get("verifier_results", []),
            confidence=data.get("confidence", 0.0),
            scope=data.get("scope"),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
        )

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        try:
            return json.dumps(self.to_dict(), sort_keys=True, default=str)
        except (TypeError, ValueError) as e:
            raise SerializationError(f"Failed to serialize to JSON: {e}") from e

    @classmethod
    def from_json(cls, json_str: str) -> Proof:
        """Deserialize from a JSON string."""
        try:
            data = json.loads(json_str)
        except (json.JSONDecodeError, TypeError) as e:
            raise SerializationError(f"Failed to parse JSON: {e}") from e
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def create_proof(
    claim: str,
    scope_kind: str = ScopeKind.COMMIT.value,
    metadata: Optional[dict[str, Any]] = None,
) -> Proof:
    """Create a new proof with the given claim and scope."""
    proof = Proof(
        claim=claim,
        scope={"kind": scope_kind, "resource_ref": "", "constraints": {}},
        metadata=metadata or {},
    )
    return proof


def aggregate_confidence(proofs: list[Proof]) -> float:
    """Aggregate confidence across multiple proofs (average)."""
    if not proofs:
        return 0.0
    total = sum(p.confidence for p in proofs)
    return total / len(proofs)


def proofs_all_passed(proofs: list[Proof]) -> bool:
    """Check if all proofs are in PASSED state."""
    return all(p.state == ProofState.PASSED.value for p in proofs)


def proofs_any_failed(proofs: list[Proof]) -> bool:
    """Check if any proof is in FAILED state."""
    return any(p.state == ProofState.FAILED.value for p in proofs)


def filter_proofs_by_scope(
    proofs: list[Proof],
    scope_kind: str,
) -> list[Proof]:
    """Filter proofs by scope kind."""
    return [p for p in proofs if p.scope and p.scope.get("kind") == scope_kind]


def filter_proofs_by_state(
    proofs: list[Proof],
    state: str,
) -> list[Proof]:
    """Filter proofs by state."""
    return [p for p in proofs if p.state == state]
