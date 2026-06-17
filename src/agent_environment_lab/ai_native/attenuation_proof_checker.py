"""
Attenuation proof checker for AI-native authority delegation chains.

Verifies that every delegation (parent -> child) never expands
authority and preserves caveats. Produces signed AttenuationProof
records for audit trails.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any

from agent_environment_lab.ai_native.capability_token import CapabilityToken, TokenExpiredError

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
    """Deterministic canonical JSON encoding for signing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _parse_iso_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include timezone")
    return parsed.astimezone(timezone.utc)


# ---------------------------------------------------------------------------
# AttenuationProof dataclass
# ---------------------------------------------------------------------------


@dataclass
class AttenuationProof:
    """Proof that a child token is a valid attenuation of a parent token."""
    proof_id: str
    parent_token_id: str
    child_token_id: str
    valid: bool
    reason: str
    evidence: dict[str, Any] = field(default_factory=dict)
    signature: str = ""
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""


def _create_proof(
    parent: CapabilityToken,
    child: CapabilityToken,
    valid: bool,
    reason: str,
    evidence: dict[str, Any] | None = None,
) -> AttenuationProof:
    return AttenuationProof(
        proof_id=_generate_id(),
        parent_token_id=parent.token_id,
        child_token_id=child.token_id,
        valid=valid,
        reason=reason,
        evidence=evidence or {},
        created_at=_now_iso(),
    )


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------


def verify_attenuation(parent: CapabilityToken, child: CapabilityToken) -> AttenuationProof:
    """Verify that child is a valid attenuation of parent.

    Checks:
    - Parent is not expired (uses TokenExpiredError timing).
    - Child expiry is not later than parent expiry.
    - Child allowed_actions is a subset of parent (unless parent is '*')
    - Child granted_capabilities is a subset of parent (unless parent is '*')
    - Child target_ids is a subset of parent target_ids (if parent targets are not None)
    - Child caveats include all of parent's caveats.
    - Child parent_id matches parent token_id.
    - Caveats are only added, never removed.

    Returns AttenuationProof with valid=False and reason if fails.
    """
    now = datetime.now(timezone.utc)

    # 1. Parent expiry
    try:
        parent_expires = _parse_iso_utc(parent.expiry)
    except ValueError:
        return _create_proof(parent, child, False, f"Parent token has malformed expiry: {parent.expiry}")
    if now > parent_expires:
        return _create_proof(parent, child, False, f"Parent token expired at {parent.expiry}")

    # 2. Child expiry must be <= parent expiry
    try:
        child_expires = _parse_iso_utc(child.expiry)
    except ValueError:
        return _create_proof(parent, child, False, f"Child token has malformed expiry: {child.expiry}")
    if child_expires > parent_expires:
        return _create_proof(
            parent, child, False,
            f"Child expiry {child.expiry} is later than parent expiry {parent.expiry}",
        )

    # 3. Parent lineage
    if child.parent_id != parent.token_id:
        return _create_proof(
            parent, child, False,
            f"Child parent_id '{child.parent_id}' does not match parent token_id '{parent.token_id}'",
        )

    # 4. Allowed actions must be subset (if parent not wildcard)
    if "*" not in parent.allowed_actions:
        if not set(child.allowed_actions).issubset(set(parent.allowed_actions)):
            return _create_proof(
                parent, child, False,
                f"Child allowed_actions {list(child.allowed_actions)} is not a subset of parent {list(parent.allowed_actions)}",
            )

    # 5. Granted capabilities must be subset (if parent not wildcard)
    if "*" not in parent.allowed_actions:
        # a parent action '*' implies any capability is allowed, so no restriction
        parent_caps = set(parent.granted_capabilities)
        child_caps = set(child.granted_capabilities)
        if not child_caps.issubset(parent_caps):
            return _create_proof(
                parent, child, False,
                f"Child granted_capabilities {list(child.granted_capabilities)} is not a subset of parent {list(parent.granted_capabilities)}",
            )

    # 6. Target IDs must be subset (if parent targets not None)
    if parent.target_ids is not None:
        if child.target_ids is None:
            return _create_proof(parent, child, False, "Child target_ids is None but parent has restricted targets")
        if not set(child.target_ids).issubset(set(parent.target_ids)):
            return _create_proof(
                parent, child, False,
                f"Child target_ids {list(child.target_ids)} is not a subset of parent {list(parent.target_ids)}",
            )
    else:
        if child.target_ids is not None:
            return _create_proof(parent, child, False, "Child specifies target_ids but parent has no restriction")

    # 7. Caveats: all parent caveats must be present in child
    parent_caveats = set(parent.caveats)
    child_caveats = set(child.caveats)
    if not parent_caveats.issubset(child_caveats):
        missing = parent_caveats - child_caveats
        return _create_proof(
            parent, child, False,
            f"Child caveats missing parent caveats: {sorted(missing)}",
        )

    # Success
    return _create_proof(
        parent, child, True,
        "Attenuation is valid",
        evidence={
            "parent_expiry": parent.expiry,
            "child_expiry": child.expiry,
            "parent_allowed_actions": list(parent.allowed_actions),
            "child_allowed_actions": list(child.allowed_actions),
            "parent_granted_capabilities": list(parent.granted_capabilities),
            "child_granted_capabilities": list(child.granted_capabilities),
            "parent_target_ids": list(parent.target_ids) if parent.target_ids is not None else None,
            "child_target_ids": list(child.target_ids) if child.target_ids is not None else None,
            "parent_caveats": list(parent.caveats),
            "child_caveats": list(child.caveats),
        },
    )


# ---------------------------------------------------------------------------
# Chain verification
# ---------------------------------------------------------------------------


def verify_chain(tokens: list[CapabilityToken]) -> list[AttenuationProof]:
    """Verify a sequence of attenuations, from earliest to latest.

    Each pair (tokens[i], tokens[i+1]) must be a valid attenuation.
    Returns a list of proofs, one per adjacent pair.
    """
    if len(tokens) < 2:
        return []

    proofs: list[AttenuationProof] = []
    for i in range(len(tokens) - 1):
        parent = tokens[i]
        child = tokens[i + 1]
        proof = verify_attenuation(parent, child)
        proofs.append(proof)
        if not proof.valid:
            # short-circuit on first failure
            break
    return proofs


# ---------------------------------------------------------------------------
# Proof signing (HMAC-SHA256)
# ---------------------------------------------------------------------------


def sign_proof(proof: AttenuationProof, secret: bytes) -> AttenuationProof:
    """Sign an attenuation proof with HMAC-SHA256.

    Returns the same proof with signature field populated.
    """
    payload = {
        "proof_id": proof.proof_id,
        "parent_token_id": proof.parent_token_id,
        "child_token_id": proof.child_token_id,
        "valid": proof.valid,
        "reason": proof.reason,
        "evidence": proof.evidence,
        "schema_version": proof.schema_version,
        "created_at": proof.created_at,
    }
    data = _canonical_json(payload)
    proof.signature = hmac.new(secret, data, hashlib.sha256).hexdigest()
    return proof


def verify_proof_signature(proof: AttenuationProof, secret: bytes) -> bool:
    """Verify the HMAC-SHA256 signature of an attenuation proof."""
    if not proof.signature:
        return False
    payload = {
        "proof_id": proof.proof_id,
        "parent_token_id": proof.parent_token_id,
        "child_token_id": proof.child_token_id,
        "valid": proof.valid,
        "reason": proof.reason,
        "evidence": proof.evidence,
        "schema_version": proof.schema_version,
        "created_at": proof.created_at,
    }
    data = _canonical_json(payload)
    expected = hmac.new(secret, data, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, proof.signature)
