"""
Delegated authority receipts.

Issues non-repudiable receipts for every delegated capability, capturing
issuer, holder, caveats, purpose, allowed actions, and expiry.
Each receipt is a signed, serializable record that can be stored and
verified independently of the capability wallet.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Optional

from agent_environment_lab.ai_native.capability_token import CapabilityToken

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ReceiptError(Exception):
    """Base exception for receipt errors."""
    pass

class InvalidReceiptError(ReceiptError):
    """Raised when a receipt is invalid (e.g., missing fields)."""
    pass

class SignatureVerificationError(ReceiptError):
    """Raised when receipt signature verification fails."""
    pass

class ReceiptExpiredError(ReceiptError):
    """Raised when a receipt has expired."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return f"rec_{uuid.uuid4().hex[:16]}"

def _canonical_json(data: dict[str, Any]) -> bytes:
    """Deterministic canonical JSON encoding for signing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")

def _validate_ai_ref(ref: str, field_name: str) -> None:
    """Validate that a reference looks like an ai:// object reference."""
    from agent_environment_lab.ai_native.object_ref import is_object_ref
    if not ref:
        raise InvalidReceiptError(f"{field_name} must not be empty")
    if not is_object_ref(ref):
        raise InvalidReceiptError(f"Invalid object reference in {field_name}: {ref!r}")


# ---------------------------------------------------------------------------
# DelegatedAuthorityReceipt
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DelegatedAuthorityReceipt:
    """
    A signed receipt proving a capability has been delegated.

    Fields:
        receipt_id: Unique identifier for this receipt.
        delegator_ref: The entity that delegated the capability (ai:// reference).
        holder_ref: The entity receiving the delegation.
        capability_token_id: The ID of the delegated capability token.
        allowed_actions: The actions permitted by the delegated capability.
        caveats: Caveats that narrow the delegated authority.
        purpose: Human-readable purpose of the delegation.
        issued_at: ISO 8601 timestamp of issuance.
        expires_at: Optional expiration timestamp (mirrors token, may be None).
        ceremony_ref: Optional reference to the delegation ceremony that produced this receipt.
        signature: HMAC-SHA256 signature over the receipt fields (excluding signature).
    """
    receipt_id: str
    delegator_ref: str
    holder_ref: str
    capability_token_id: str
    allowed_actions: tuple[str, ...]
    caveats: tuple[str, ...]
    purpose: str
    issued_at: str
    expires_at: str | None = None
    ceremony_ref: str | None = None
    signature: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable dict."""
        return {
            "receipt_id": self.receipt_id,
            "delegator_ref": self.delegator_ref,
            "holder_ref": self.holder_ref,
            "capability_token_id": self.capability_token_id,
            "allowed_actions": list(self.allowed_actions),
            "caveats": list(self.caveats),
            "purpose": self.purpose,
            "issued_at": self.issued_at,
            "expires_at": self.expires_at,
            "ceremony_ref": self.ceremony_ref,
            "signature": self.signature,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DelegatedAuthorityReceipt:
        """Deserialize from a dict (as produced by to_dict)."""
        return cls(
            receipt_id=str(data.get("receipt_id", "")),
            delegator_ref=str(data.get("delegator_ref", "")),
            holder_ref=str(data.get("holder_ref", "")),
            capability_token_id=str(data.get("capability_token_id", "")),
            allowed_actions=tuple(data.get("allowed_actions", [])),
            caveats=tuple(data.get("caveats", [])),
            purpose=str(data.get("purpose", "")),
            issued_at=str(data.get("issued_at", "")),
            expires_at=data.get("expires_at"),
            ceremony_ref=data.get("ceremony_ref"),
            signature=str(data.get("signature", "")),
        )


# ---------------------------------------------------------------------------
# Signing and verification
# ---------------------------------------------------------------------------

def _signing_payload(receipt: DelegatedAuthorityReceipt) -> dict[str, Any]:
    """Return the canonical payload for signing (excluding signature)."""
    return {
        "receipt_id": receipt.receipt_id,
        "delegator_ref": receipt.delegator_ref,
        "holder_ref": receipt.holder_ref,
        "capability_token_id": receipt.capability_token_id,
        "allowed_actions": list(receipt.allowed_actions),
        "caveats": list(receipt.caveats),
        "purpose": receipt.purpose,
        "issued_at": receipt.issued_at,
        "expires_at": receipt.expires_at,
        "ceremony_ref": receipt.ceremony_ref,
    }


def sign_receipt(receipt: DelegatedAuthorityReceipt, signing_key: bytes) -> DelegatedAuthorityReceipt:
    """
    Sign a receipt using HMAC-SHA256 over canonical JSON.

    Returns a new receipt with the signature field set.
    """
    payload = _signing_payload(receipt)
    canonical = _canonical_json(payload)
    signature = hmac.new(signing_key, canonical, hashlib.sha256).hexdigest()
    return replace(receipt, signature=signature)


def verify_receipt_signature(receipt: DelegatedAuthorityReceipt, verification_key: bytes) -> bool:
    """
    Verify the HMAC-SHA256 signature of a receipt.

    Returns True if the signature is valid.
    """
    if not receipt.signature:
        return False
    payload = _signing_payload(receipt)
    canonical = _canonical_json(payload)
    expected = hmac.new(verification_key, canonical, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, receipt.signature)


# ---------------------------------------------------------------------------
# Receipt issuance
# ---------------------------------------------------------------------------

def create_receipt(
    delegator_ref: str,
    holder_ref: str,
    capability_token: CapabilityToken,
    purpose: str,
    ceremony_ref: str | None = None,
    receipt_id: str | None = None,
    issued_at: str | None = None,
) -> DelegatedAuthorityReceipt:
    """
    Create an unsigned delegated authority receipt from a capability token.

    Args:
        delegator_ref: ai:// reference of the delegator.
        holder_ref: ai:// reference of the delegatee.
        capability_token: The delegated CapabilityToken.
        purpose: Human-readable purpose of the delegation.
        ceremony_ref: Optional reference to the ceremony that authorized this delegation.
        receipt_id: Optional receipt id (auto-generated if not provided).
        issued_at: ISO 8601 timestamp (auto-generated if not provided).

    Returns:
        An unsigned DelegatedAuthorityReceipt.

    Raises:
        InvalidReceiptError: If references are invalid.
    """
    _validate_ai_ref(delegator_ref, "delegator_ref")
    _validate_ai_ref(holder_ref, "holder_ref")

    return DelegatedAuthorityReceipt(
        receipt_id=receipt_id or _generate_id(),
        delegator_ref=delegator_ref,
        holder_ref=holder_ref,
        capability_token_id=capability_token.token_id,
        allowed_actions=capability_token.allowed_actions,
        caveats=capability_token.caveats,
        purpose=purpose,
        issued_at=issued_at or _now_iso(),
        expires_at=capability_token.expiry if capability_token.expiry else None,
        ceremony_ref=ceremony_ref,
        signature="",
    )


def issue_receipt(
    delegator_ref: str,
    holder_ref: str,
    capability_token: CapabilityToken,
    purpose: str,
    signing_key: bytes,
    ceremony_ref: str | None = None,
    receipt_id: str | None = None,
) -> DelegatedAuthorityReceipt:
    """
    Create and sign a delegated authority receipt.

    This is the primary path for issuing a non-repudiable proof of delegation.

    Args:
        delegator_ref: ai:// reference of the delegator.
        holder_ref: ai:// reference of the delegatee.
        capability_token: The delegated CapabilityToken.
        purpose: Human-readable purpose.
        signing_key: HMAC secret key used to sign the receipt.
        ceremony_ref: Optional ceremony reference.
        receipt_id: Optional receipt id.

    Returns:
        A signed DelegatedAuthorityReceipt.
    """
    receipt = create_receipt(
        delegator_ref=delegator_ref,
        holder_ref=holder_ref,
        capability_token=capability_token,
        purpose=purpose,
        ceremony_ref=ceremony_ref,
        receipt_id=receipt_id,
    )
    return sign_receipt(receipt, signing_key)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_receipt(
    receipt: DelegatedAuthorityReceipt,
    expected_holder_ref: str,
    verification_key: bytes,
    current_time: Optional[datetime] = None,
) -> None:
    """
    Validate a signed receipt for correctness, holder, and expiry.

    Checks:
    - Signature validity.
    - Holder matches expected_holder_ref.
    - Receipt has not expired (if expires_at is set).

    Args:
        receipt: The receipt to validate.
        expected_holder_ref: The expected holder's ai:// reference.
        verification_key: The HMAC secret key for signature verification.
        current_time: Optional datetime to check expiry against (default utcnow).

    Raises:
        SignatureVerificationError: If signature is invalid.
        InvalidReceiptError: If holder does not match.
        ReceiptExpiredError: If the receipt has expired.
    """
    if not verify_receipt_signature(receipt, verification_key):
        raise SignatureVerificationError("Receipt signature is invalid")

    if receipt.holder_ref != expected_holder_ref:
        raise InvalidReceiptError(
            f"Holder does not match: expected {expected_holder_ref}, got {receipt.holder_ref}"
        )

    now = current_time or datetime.now(timezone.utc)
    if receipt.expires_at:
        try:
            expires = datetime.fromisoformat(receipt.expires_at.replace("Z", "+00:00"))
            if expires.tzinfo is None:
                expires = expires.replace(tzinfo=timezone.utc)
        except ValueError:
            raise InvalidReceiptError(f"Invalid expiry timestamp: {receipt.expires_at}")
        if now > expires:
            raise ReceiptExpiredError(f"Receipt expired at {receipt.expires_at}")
