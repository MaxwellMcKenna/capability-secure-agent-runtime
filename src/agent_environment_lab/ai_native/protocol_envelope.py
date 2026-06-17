"""
Protocol envelope: signed, verifiable message wrapper for AI-native protocols.

Provides a standard envelope format with HMAC-SHA256 signing over
deterministic canonical JSON. Supports all registered protocol names.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, List, Optional

from agent_environment_lab.ai_native.object_ref import (
    InvalidObjectRefError,
    UnknownKindError,
    parse_object_ref,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_PROTOCOLS = frozenset({
    "intent",
    "capsule",
    "capability",
    "agent_port",
    "contract",
    "proof",
    "mesh",
    "instrument",
    "memory",
    "economy",
    "human_control",
    "oldworld_adapter",
})

_REF_SHAPE_PATTERN = re.compile(r"^ai://([a-z]+)/([a-zA-Z0-9_.-]+)$")

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProtocolEnvelopeError(Exception):
    """Base exception for protocol envelope errors."""
    pass


class InvalidProtocolError(ProtocolEnvelopeError):
    """Raised when an unknown protocol name is used."""

    def __init__(self, protocol: str) -> None:
        self.protocol = protocol
        super().__init__(f"Unknown protocol: {protocol!r}")


class InvalidReferenceError(ProtocolEnvelopeError):
    """Raised when a reference field is invalid."""

    def __init__(self, field: str, ref: str, reason: str) -> None:
        self.field = field
        self.ref = ref
        self.reason = reason
        super().__init__(f"Invalid {field} reference {ref!r}: {reason}")


class SignatureVerificationError(ProtocolEnvelopeError):
    """Raised when signature verification fails."""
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


def _validate_ref(ref: str, field_name: str, *, allow_unknown_kind: bool = False) -> None:
    """Validate a single canonical AI-native object reference."""

    if not isinstance(ref, str):
        raise InvalidReferenceError(field_name, ref, "reference must be a string")
    try:
        parse_object_ref(ref)
    except UnknownKindError as exc:
        if allow_unknown_kind and _REF_SHAPE_PATTERN.fullmatch(ref) and ".." not in ref:
            return
        raise InvalidReferenceError(field_name, ref, str(exc)) from exc
    except InvalidObjectRefError as exc:
        raise InvalidReferenceError(field_name, ref, str(exc)) from exc


def _validate_refs(refs: List[str], field_name: str) -> None:
    """Validate a list of canonical AI-native object references."""

    for ref in refs:
        _validate_ref(ref, field_name)


# ---------------------------------------------------------------------------
# ProtocolEnvelope dataclass
# ---------------------------------------------------------------------------


@dataclass
class ProtocolEnvelope:
    """A signed protocol envelope for AI-native communication."""
    envelope_id: str
    protocol: str
    message_type: str
    sender_ref: str
    recipient_ref: str
    body: dict[str, Any]
    object_refs: List[str] = field(default_factory=list)
    nonce: str = ""
    created_at: str = ""
    signature: str = ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def create_envelope(
    protocol: str,
    message_type: str,
    sender_ref: str,
    recipient_ref: str,
    body: dict[str, Any],
    object_refs: Optional[List[str]] = None,
    nonce: Optional[str] = None,
    created_at: Optional[str] = None,
) -> ProtocolEnvelope:
    """Create a new unsigned ProtocolEnvelope.

    Args:
        protocol: Must be one of the valid protocol names.
        message_type: Arbitrary message type string.
        sender_ref: ai:// object reference for sender.
        recipient_ref: ai:// object reference for recipient.
        body: Arbitrary JSON-serializable payload.
        object_refs: Optional list of ai:// object references.
        nonce: Optional nonce string (auto-generated if not provided).
        created_at: Optional ISO timestamp (auto-generated if not provided).

    Returns:
        A new ProtocolEnvelope with empty signature.

    Raises:
        InvalidProtocolError: If protocol is not valid.
        InvalidReferenceError: If any reference is invalid.
    """
    if protocol not in VALID_PROTOCOLS:
        raise InvalidProtocolError(protocol)

    _validate_ref(sender_ref, "sender_ref", allow_unknown_kind=True)
    _validate_ref(recipient_ref, "recipient_ref", allow_unknown_kind=True)
    if object_refs is not None:
        _validate_refs(object_refs, "object_refs")

    return ProtocolEnvelope(
        envelope_id=_generate_id(),
        protocol=protocol,
        message_type=message_type,
        sender_ref=sender_ref,
        recipient_ref=recipient_ref,
        body=body,
        object_refs=object_refs or [],
        nonce=nonce if nonce is not None else _generate_id(),
        created_at=created_at or _now_iso(),
        signature="",
    )


def sign_envelope(envelope: ProtocolEnvelope, secret: bytes) -> ProtocolEnvelope:
    """Sign an envelope with HMAC-SHA256 using deterministic canonical JSON.

    The signature is computed over all fields except 'signature' itself.

    Args:
        envelope: The envelope to sign (modified in place and returned).
        secret: The HMAC secret key.

    Returns:
        The same envelope with its signature field set.
    """
    data = _canonical_json({
        "envelope_id": envelope.envelope_id,
        "protocol": envelope.protocol,
        "message_type": envelope.message_type,
        "sender_ref": envelope.sender_ref,
        "recipient_ref": envelope.recipient_ref,
        "body": envelope.body,
        "object_refs": envelope.object_refs,
        "nonce": envelope.nonce,
        "created_at": envelope.created_at,
    })
    envelope.signature = hmac.new(secret, data, hashlib.sha256).hexdigest()
    return envelope


def verify_envelope(envelope: ProtocolEnvelope, secret: bytes) -> bool:
    """Verify the HMAC-SHA256 signature of an envelope.

    Args:
        envelope: The envelope to verify.
        secret: The HMAC secret key.

    Returns:
        True if the signature is valid, False otherwise.
    """
    if not envelope.signature:
        return False
    data = _canonical_json({
        "envelope_id": envelope.envelope_id,
        "protocol": envelope.protocol,
        "message_type": envelope.message_type,
        "sender_ref": envelope.sender_ref,
        "recipient_ref": envelope.recipient_ref,
        "body": envelope.body,
        "object_refs": envelope.object_refs,
        "nonce": envelope.nonce,
        "created_at": envelope.created_at,
    })
    expected = hmac.new(secret, data, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, envelope.signature)


def envelope_to_dict(envelope: ProtocolEnvelope) -> dict[str, Any]:
    """Convert a ProtocolEnvelope to a JSON-serializable dict."""
    return asdict(envelope)


def envelope_from_dict(data: dict[str, Any]) -> ProtocolEnvelope:
    """Create a ProtocolEnvelope from a dict (as produced by envelope_to_dict).

    Args:
        data: A dict with keys matching ProtocolEnvelope fields.

    Returns:
        A ProtocolEnvelope instance.

    Raises:
        InvalidProtocolError: If protocol is not valid.
        InvalidReferenceError: If any reference is invalid.
    """
    protocol = data.get("protocol", "")
    if protocol not in VALID_PROTOCOLS:
        raise InvalidProtocolError(protocol)

    sender_ref = data.get("sender_ref", "")
    recipient_ref = data.get("recipient_ref", "")
    object_refs = data.get("object_refs", [])
    _validate_ref(sender_ref, "sender_ref", allow_unknown_kind=True)
    _validate_ref(recipient_ref, "recipient_ref", allow_unknown_kind=True)
    _validate_refs(object_refs, "object_refs")

    return ProtocolEnvelope(
        envelope_id=data.get("envelope_id", ""),
        protocol=protocol,
        message_type=data.get("message_type", ""),
        sender_ref=sender_ref,
        recipient_ref=recipient_ref,
        body=data.get("body", {}),
        object_refs=object_refs,
        nonce=data.get("nonce", ""),
        created_at=data.get("created_at", ""),
        signature=data.get("signature", ""),
    )
