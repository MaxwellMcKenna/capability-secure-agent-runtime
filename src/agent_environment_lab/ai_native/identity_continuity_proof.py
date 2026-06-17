"""
Identity Continuity Proof: prove that a resumed agent/worker is authorized
to continue the same mission under the same constraints.

Provides ContinuityProof dataclass, a store, a prover, and a verifier.
State transitions are explicit.  Authority, capabilities, side effects,
memory, and cross-peer mentions require explicit policy / capability / proof
inputs (provided as callables or structured requirements).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_json(data: dict[str, Any]) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class IdentityContinuityError(Exception):
    """Base exception for identity continuity errors."""


class InvalidProofStateError(IdentityContinuityError):
    """Raised when an invalid state transition is attempted."""


class ProofNotFoundError(IdentityContinuityError):
    """Raised when a proof is not found in the store."""


class IdentityNotFoundError(IdentityContinuityError):
    """Raised when the referenced agent or intent does not exist."""


class SignatureVerificationError(IdentityContinuityError):
    """Raised when the proof signature does not match the agent's identity."""


class CapabilityDeniedError(IdentityContinuityError):
    """Raised when the agent lacks a required capability."""


class AttestationRequiredError(IdentityContinuityError):
    """Raised when a required attestation is missing or invalid."""


class PolicyViolationError(IdentityContinuityError):
    """Raised when a policy constraint is violated."""


class VerificationFailureError(IdentityContinuityError):
    """Raised when a verifier in the proof fails."""


# ---------------------------------------------------------------------------
# Proof state machine
# ---------------------------------------------------------------------------


class ProofState(str, Enum):
    PENDING = "pending"
    VERIFYING = "verifying"
    VERIFIED = "verified"
    FAILED = "failed"
    REVOKED = "revoked"


_VALID_TRANSITIONS: dict[ProofState, set[ProofState]] = {
    ProofState.PENDING: {ProofState.VERIFYING, ProofState.REVOKED},
    ProofState.VERIFYING: {ProofState.VERIFIED, ProofState.FAILED, ProofState.REVOKED},
    ProofState.VERIFIED: {ProofState.REVOKED},
    ProofState.FAILED: {ProofState.REVOKED},
    ProofState.REVOKED: set(),
}


def _assert_transition(current: ProofState, target: ProofState) -> None:
    allowed = _VALID_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise InvalidProofStateError(
            f"Cannot transition from {current.value} to {target.value}"
        )


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class ContinuityProof:
    """A signed, verifiable proof that an agent may continue a mission."""
    proof_id: str = ""
    agent_ref: str = ""          # ai://agent/<id>
    intent_ref: str = ""         # ai://intent/<id>
    resume_state_hash: str = ""  # sha256 of resumable state
    constraints: list[dict[str, Any]] = field(default_factory=list)  # list of ResumeRequirement
    signature: str = ""          # hex-encoded ed25519 signature over canonical payload
    state: str = ProofState.PENDING.value
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if not self.proof_id:
            self.proof_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ContinuityProof:
        return cls(
            proof_id=data.get("proof_id", ""),
            agent_ref=data.get("agent_ref", ""),
            intent_ref=data.get("intent_ref", ""),
            resume_state_hash=data.get("resume_state_hash", ""),
            constraints=data.get("constraints", []),
            signature=data.get("signature", ""),
            state=data.get("state", ProofState.PENDING.value),
            created_at=data.get("created_at", ""),
            updated_at=data.get("updated_at", ""),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> ContinuityProof:
        return cls.from_dict(json.loads(json_str))

    def _signing_payload(self) -> dict[str, Any]:
        """Return the data that will be signed (excludes signature and state)."""
        return {
            "proof_id": self.proof_id,
            "agent_ref": self.agent_ref,
            "intent_ref": self.intent_ref,
            "resume_state_hash": self.resume_state_hash,
            "constraints": self.constraints,
            "schema_version": self.schema_version,
            "created_at": self.created_at,
        }


# ---------------------------------------------------------------------------
# Store
# ---------------------------------------------------------------------------


class ContinuityProofStore:
    """SQLite-backed store for ContinuityProof persistence."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS continuity_proofs (
                proof_id TEXT PRIMARY KEY,
                agent_ref TEXT NOT NULL,
                intent_ref TEXT NOT NULL,
                resume_state_hash TEXT NOT NULL DEFAULT '',
                constraints TEXT NOT NULL DEFAULT '[]',
                signature TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                schema_version TEXT NOT NULL DEFAULT '1.0.0'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_continuity_proofs_agent_ref
            ON continuity_proofs(agent_ref)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_continuity_proofs_intent_ref
            ON continuity_proofs(intent_ref)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_continuity_proofs_state
            ON continuity_proofs(state)
        """)
        self._conn.commit()

    def _row_to_proof(self, row: sqlite3.Row) -> ContinuityProof:
        return ContinuityProof(
            proof_id=row["proof_id"],
            agent_ref=row["agent_ref"],
            intent_ref=row["intent_ref"],
            resume_state_hash=row["resume_state_hash"],
            constraints=json.loads(row["constraints"]),
            signature=row["signature"],
            state=row["state"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
            schema_version=row["schema_version"],
        )

    def create(self, proof: ContinuityProof) -> ContinuityProof:
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO continuity_proofs
               (proof_id, agent_ref, intent_ref, resume_state_hash,
                constraints, signature, state, created_at, updated_at,
                metadata, schema_version)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                proof.proof_id,
                proof.agent_ref,
                proof.intent_ref,
                proof.resume_state_hash,
                json.dumps(proof.constraints),
                proof.signature,
                proof.state,
                proof.created_at,
                proof.updated_at,
                json.dumps(proof.metadata),
                proof.schema_version,
            ),
        )
        self._conn.commit()
        return proof

    def get(self, proof_id: str) -> ContinuityProof | None:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM continuity_proofs WHERE proof_id = ?",
            (proof_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_proof(row)

    def require(self, proof_id: str) -> ContinuityProof:
        proof = self.get(proof_id)
        if proof is None:
            raise ProofNotFoundError(f"Proof '{proof_id}' not found")
        return proof

    def update(self, proof: ContinuityProof) -> ContinuityProof:
        cur = self._conn.cursor()
        cur.execute(
            """UPDATE continuity_proofs SET
               agent_ref = ?, intent_ref = ?, resume_state_hash = ?,
               constraints = ?, signature = ?, state = ?,
               updated_at = ?, metadata = ?, schema_version = ?
               WHERE proof_id = ?""",
            (
                proof.agent_ref,
                proof.intent_ref,
                proof.resume_state_hash,
                json.dumps(proof.constraints),
                proof.signature,
                proof.state,
                proof.updated_at,
                json.dumps(proof.metadata),
                proof.schema_version,
                proof.proof_id,
            ),
        )
        self._conn.commit()
        return proof

    def list(
        self,
        agent_ref: str | None = None,
        intent_ref: str | None = None,
        state: str | None = None,
    ) -> list[ContinuityProof]:
        query = "SELECT * FROM continuity_proofs"
        conditions: list[str] = []
        params: list[Any] = []
        if agent_ref is not None:
            conditions.append("agent_ref = ?")
            params.append(agent_ref)
        if intent_ref is not None:
            conditions.append("intent_ref = ?")
            params.append(intent_ref)
        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_proof(row) for row in cur.fetchall()]

    def close(self) -> None:
        self._conn.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Prover
# ---------------------------------------------------------------------------


class IdentityContinuityProver:
    """Creates a ContinuityProof on behalf of an agent, using its identity
    and the intent it wishes to resume.

    Requires access to the agent's private key (or an AgentIdentity with
    private key) to sign the proof.
    """

    def __init__(
        self,
        identity_store: "AgentIdentityStore" = None,  # type: ignore[assignment]
        intent_store: "IntentCellStore" = None,         # type: ignore[assignment]
    ) -> None:
        self._identity_store = identity_store
        self._intent_store = intent_store

    def create_proof(
        self,
        agent_ref: str,
        intent_ref: str,
        resume_state_hash: str,
        constraints: Sequence[dict[str, Any]] = (),
        metadata: dict[str, Any] | None = None,
    ) -> ContinuityProof:
        """Create an unsigned proof.  The caller must sign it via
        :meth:`sign_proof` (or separately)."""
        # Basic validation: existence of agent and intent
        if self._identity_store:
            agent_id = _extract_id(agent_ref, "agent")
            identity = self._identity_store.lookup(agent_id)
            if identity is None:
                raise IdentityNotFoundError(f"Agent '{agent_id}' not found")
        if self._intent_store:
            intent_id = _extract_id(intent_ref, "intent")
            intent_cell = self._intent_store.get(intent_id)
            if intent_cell is None:
                raise IdentityNotFoundError(f"Intent '{intent_id}' not found")

        proof = ContinuityProof(
            agent_ref=agent_ref,
            intent_ref=intent_ref,
            resume_state_hash=resume_state_hash,
            constraints=list(constraints),
            metadata=metadata or {},
        )
        return proof

    def sign_proof(
        self,
        proof: ContinuityProof,
        agent_identity: "AgentIdentity",  # type: ignore[assignment]
    ) -> ContinuityProof:
        """Sign the proof with the agent's private key via ed25519."""
        if not agent_identity.private_key:
            raise IdentityContinuityError("Agent identity has no private key")
        payload = proof._signing_payload()
        signature = agent_identity.sign(payload)
        proof.signature = signature
        proof.updated_at = _now_iso()
        return proof


# ---------------------------------------------------------------------------
# Verifier
# ---------------------------------------------------------------------------


class IdentityContinuityVerifier:
    """Verifies a ContinuityProof against identity, capabilities, policy, and
    optional verifier mesh.  All authority checks and side effects are gated
    by explicit capability/provider inputs."""

    def __init__(
        self,
        identity_store: Optional["AgentIdentityStore"] = None,  # type: ignore[assignment]
        capability_gate: Optional[Any] = None,  # CapabilityGate
        policy_evaluator: Optional[Callable[[dict[str, Any], dict[str, Any]], bool]] = None,
        verifier_mesh: Optional[Any] = None,  # VerifierMesh
    ) -> None:
        self._identity_store = identity_store
        self._capability_gate = capability_gate
        self._policy_evaluator = policy_evaluator
        self._verifier_mesh = verifier_mesh

    def verify(
        self,
        proof: ContinuityProof,
        context: dict[str, Any] | None = None,
    ) -> ContinuityProof:
        """Run full verification and return the updated proof.

        The proof's state will be transitioned to VERIFYING and then
        VERIFIED or FAILED depending on checks.  If already VERIFIED/FAILED,
        raises InvalidProofStateError.
        """
        current = ProofState(proof.state)
        if current not in (ProofState.PENDING,):
            raise InvalidProofStateError(
                f"Proof is {current.value}; cannot verify again"
            )

        _assert_transition(current, ProofState.VERIFYING)
        proof.state = ProofState.VERIFYING.value
        proof.updated_at = _now_iso()

        try:
            self._run_checks(proof, context or {})
            _assert_transition(ProofState.VERIFYING, ProofState.VERIFIED)
            proof.state = ProofState.VERIFIED.value
        except IdentityContinuityError:
            _assert_transition(ProofState.VERIFYING, ProofState.FAILED)
            proof.state = ProofState.FAILED.value
            raise
        finally:
            proof.updated_at = _now_iso()
        return proof

    def _run_checks(self, proof: ContinuityProof, context: dict[str, Any]) -> None:
        # 1. Signature validation
        self._verify_signature(proof)

        # 2. Agent identity exists
        agent_id = _extract_id(proof.agent_ref, "agent")
        if self._identity_store:
            identity = self._identity_store.lookup(agent_id)
            if identity is None:
                raise IdentityNotFoundError(f"Agent '{agent_id}' not found")

        # 3. Constraints evaluation
        for constraint in proof.constraints:
            self._evaluate_constraint(constraint, proof, context)

    def _verify_signature(self, proof: ContinuityProof) -> None:
        """Check the ed25519 signature against the agent's public key."""
        if not proof.signature:
            raise SignatureVerificationError("Proof has no signature")

        agent_id = _extract_id(proof.agent_ref, "agent")
        if self._identity_store:
            identity = self._identity_store.lookup(agent_id)
            if identity is None:
                raise SignatureVerificationError(f"Unknown agent: {agent_id}")
            payload = proof._signing_payload()
            if not identity.verify(payload, proof.signature):
                raise SignatureVerificationError("Signature mismatch")
        else:
            # Without an identity store we can't verify; raise if signature present
            raise SignatureVerificationError("No identity store configured to verify signature")

    def _evaluate_constraint(
        self,
        constraint: dict[str, Any],
        proof: ContinuityProof,
        context: dict[str, Any],
    ) -> None:
        ctype = constraint.get("requirement_type") or constraint.get("type", "")
        target = constraint.get("target", "")
        params = constraint.get("params", {})

        if ctype == "capability":
            self._check_capability(target, proof, context)
        elif ctype == "attestation":
            self._check_attestation(target, proof, context)
        elif ctype == "verifier":
            self._check_verifier(target, proof, context, params)
        elif ctype == "policy":
            self._check_policy(target, proof, context, params)
        elif ctype == "signature":
            # Already handled globally
            pass
        else:
            raise PolicyViolationError(f"Unknown constraint type: {ctype}")

    def _check_capability(
        self,
        capability_action: str,
        proof: ContinuityProof,
        context: dict[str, Any],
    ) -> None:
        """Use the capability gate to ensure the agent holds the required token."""
        if self._capability_gate is None:
            raise CapabilityDeniedError("Capability gate not configured")
        agent_id = _extract_id(proof.agent_ref, "agent")
        # CapabilityGate.authorize_action expects Action object
        from agent_environment_lab.models import Action
        action = Action(
            kind=capability_action,
            target_id=proof.intent_ref,
            params=context,
            capability_id=None,
        )
        decision = self._capability_gate.authorize_action(
            action, subject_id=agent_id, context=context, capability_id=None
        )
        if not decision.allowed:
            raise CapabilityDeniedError(
                f"Capability '{capability_action}' denied: {decision.reason}"
            )

    def _check_attestation(
        self,
        attester_ref: str,
        proof: ContinuityProof,
        context: dict[str, Any],
    ) -> None:
        """Verify that the agent's attestation chain contains a valid attestation
        from the specified attester (or any)."""
        if self._identity_store is None:
            raise AttestationRequiredError("No identity store; cannot check attestations")
        agent_id = _extract_id(proof.agent_ref, "agent")
        attestations = self._identity_store.attestations_for(agent_id)
        # Simple: require at least one attestation from the named attester
        if attester_ref:
            attester_id = _extract_id(attester_ref, "agent")
            if not any(
                att.attester_id == attester_id
                for att in attestations
            ):
                raise AttestationRequiredError(
                    f"No attestation from {attester_ref}"
                )
        else:
            if not attestations:
                raise AttestationRequiredError("No attestations present")

    def _check_verifier(
        self,
        verifier_id: str,
        proof: ContinuityProof,
        context: dict[str, Any],
        params: dict[str, Any],
    ) -> None:
        """Run a verifier from the VerifierMesh."""
        if self._verifier_mesh is None:
            raise VerificationFailureError("VerifierMesh not configured")
        try:
            run = self._verifier_mesh.run(verifier_id, input_data=json.dumps({
                "proof_id": proof.proof_id,
                "agent_ref": proof.agent_ref,
                "intent_ref": proof.intent_ref,
                "context": context,
            }))
        except Exception as e:
            raise VerificationFailureError(f"Verifier {verifier_id} failed: {e}")
        if not run.passed:
            raise VerificationFailureError(f"Verifier {verifier_id} did not pass")

    def _check_policy(
        self,
        policy_ref: str,
        proof: ContinuityProof,
        context: dict[str, Any],
        params: dict[str, Any],
    ) -> None:
        """Evaluate a custom policy function if available."""
        if self._policy_evaluator is None:
            raise PolicyViolationError("No policy evaluator configured")
        if not self._policy_evaluator({"policy_ref": policy_ref, "proof": proof, "context": context}):
            raise PolicyViolationError(f"Policy '{policy_ref}' not satisfied")

    # ------------------------------------------------------------------
    # Revoke
    # ------------------------------------------------------------------

    def revoke(self, proof: ContinuityProof) -> ContinuityProof:
        current = ProofState(proof.state)
        _assert_transition(current, ProofState.REVOKED)
        proof.state = ProofState.REVOKED.value
        proof.updated_at = _now_iso()
        return proof


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_id(ref: str, expected_kind: str) -> str:
    """Extract the ID portion from an ai://kind/id reference."""
    # Relaxed: allow just raw id for backward compatibility in tests
    if not ref.startswith("ai://"):
        return ref
    prefix = f"ai://{expected_kind}/"
    if ref.startswith(prefix):
        return ref[len(prefix):]
    raise IdentityContinuityError(f"Invalid reference: {ref}")


def compute_resume_state_hash(state_dict: dict[str, Any]) -> str:
    """Compute the SHA-256 hash of a resumable state dict (deterministic)."""
    return hashlib.sha256(_canonical_json(state_dict)).hexdigest()
