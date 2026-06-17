"""
Protocol version negotiation for core protocol envelopes.

Provides version, feature, deprecation, and compatibility negotiation
using the existing protocol envelope format. Models state transitions
explicitly for later inspection, replay, or verification.

Where authority, side effects, or cross-peer communication occur,
explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.object_ref import make_object_ref, parse_object_ref
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
    InvalidProtocolError,
    InvalidReferenceError,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# The protocol name used inside the envelope for version negotiation messages.
# The envelope itself already carries a protocol field (like "agent_port"),
# so we use a distinct message_type to identify negotiation payloads.
NEGOTIATION_MESSAGE_TYPE_REQUEST = "version_negotiation_request"
NEGOTIATION_MESSAGE_TYPE_RESPONSE = "version_negotiation_response"

# Minimal semantic version pattern: MAJOR.MINOR.PATCH
_VERSION_PATTERN = re.compile(r"^\d+\.\d+\.\d+$")

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class NegotiationError(Exception):
    """Base exception for protocol version negotiation errors."""
    pass


class PolicyRequiredError(NegotiationError):
    """Raised when an explicit policy/capability/proof input is required."""
    pass


class InvalidStateError(NegotiationError):
    """Raised when an operation is attempted in an invalid state."""
    pass


class CompatibilityError(NegotiationError):
    """Raised when version compatibility cannot be established."""
    pass


class InvalidVersionError(NegotiationError):
    """Raised when a version string does not match the expected format."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class NegotiationState(Enum):
    """States for a negotiation session from the initiator's perspective."""
    INITIATED = "initiated"
    OFFER_SENT = "offer_sent"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    EXPIRED = "expired"


# ---------------------------------------------------------------------------
# VersionSpec and helpers
# ---------------------------------------------------------------------------


@dataclass
class VersionSpec:
    """Describes the version capabilities of a protocol for a peer."""
    protocol_name: str
    version: str
    features: List[str] = field(default_factory=list)
    deprecations: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Validate version format
        if not _VERSION_PATTERN.match(self.version):
            raise InvalidVersionError(
                f"Version '{self.version}' does not match MAJOR.MINOR.PATCH"
            )
        # Ensure no duplicates
        self.features = sorted(set(self.features))
        self.deprecations = sorted(set(self.deprecations))

    def supports_feature(self, feature: str) -> bool:
        """Return True if this version advertises support for the feature."""
        return feature in self.features

    def deprecates_feature(self, feature: str) -> bool:
        """Return True if this version marks the feature as deprecated."""
        return feature in self.deprecations

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol_name": self.protocol_name,
            "version": self.version,
            "features": self.features,
            "deprecations": self.deprecations,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> VersionSpec:
        return cls(
            protocol_name=data["protocol_name"],
            version=data["version"],
            features=data.get("features", []),
            deprecations=data.get("deprecations", []),
        )


def compare_versions(a: str, b: str) -> int:
    """
    Compare two semantic version strings (MAJOR.MINOR.PATCH).
    Returns negative if a < b, 0 if equal, positive if a > b.
    """
    ma = tuple(int(x) for x in a.split("."))
    mb = tuple(int(x) for x in b.split("."))
    if ma < mb:
        return -1
    if ma > mb:
        return 1
    return 0


def check_compatibility(
    local: VersionSpec,
    remote: VersionSpec,
) -> Tuple[bool, str]:
    """
    Determine if two version specs are compatible for protocol communication.

    Compatibility rules:
    - The major version must match exactly.
    - The highest common minor version is chosen; if remote's minor is higher but
      no features are required that local lacks, it's still compatible.
    - Feature set must be a subset of local's features (remote can advertise more
      features than local, but local must support all that remote requires).
    - Deprecations are a warning but do not block compatibility.

    Returns (compatible, reason).
    """
    if local.protocol_name != remote.protocol_name:
        return False, f"Protocol mismatch: {local.protocol_name} vs {remote.protocol_name}"

    local_major, local_minor, _ = local.version.split(".")
    remote_major, remote_minor, _ = remote.version.split(".")

    if local_major != remote_major:
        return False, f"Major version mismatch: {local_major} vs {remote_major}"

    # Determine a common version: use the higher minor, but ensure feature compatibility.
    # For now, we simply check if remote's features are all supported by local.
    unsupported = [f for f in remote.features if not local.supports_feature(f)]
    if unsupported:
        return False, f"Remote requires features not supported by local: {unsupported}"

    # Check if local's features are required by remote? Not needed: local may have extra
    # features that remote doesn't care about.

    # Deprecation warnings
    deprecation_warnings = [f for f in local.deprecations if remote.supports_feature(f)]
    if deprecation_warnings:
        # Still compatible, but include a note.
        return True, f"Compatible (deprecated features in use: {deprecation_warnings})"

    return True, "Compatible"


def negotiate_version(
    local: VersionSpec,
    remote: VersionSpec,
) -> Tuple[str, bool, str]:
    """
    Negotiate the highest mutually supported protocol version.

    Returns (agreed_version, accepted, reason).
    """
    compatible, reason = check_compatibility(local, remote)
    if not compatible:
        return local.version, False, reason

    # Determine the agreed version: must be a version that both understand.
    # Simplest rule: use the higher of the two versions, provided major matches.
    # Since major already matches, pick the higher version (lexicographic of numbers).
    # But ensure the version actually exists in either spec. We'll use the maximum of the two.
    local_ver = tuple(int(x) for x in local.version.split("."))
    remote_ver = tuple(int(x) for x in remote.version.split("."))
    agreed = local.version if local_ver >= remote_ver else remote.version
    return agreed, True, f"Agreed version {agreed}"


# ---------------------------------------------------------------------------
# NegotiationSession
# ---------------------------------------------------------------------------


@dataclass
class NegotiationSession:
    """
    Represents one side of a protocol version negotiation.

    Models state transitions explicitly:
      INITIATED -> OFFER_SENT
      OFFER_SENT -> ACCEPTED  (after receiving an accept response)
      OFFER_SENT -> REJECTED  (after receiving a reject response)

    Does not contain secrets; envelope signing/verification is handled
    by the caller via the provided secret bytes.
    """
    state: NegotiationState = NegotiationState.INITIATED
    protocol_name: str = ""
    local_spec: VersionSpec = field(default_factory=lambda: VersionSpec("unknown", "0.0.0"))
    remote_spec: Optional[VersionSpec] = None
    envelope_id: str = ""
    agreed_version: str = ""

    def _require_state(self, allowed: Tuple[NegotiationState, ...]) -> None:
        if self.state not in allowed:
            raise InvalidStateError(
                f"Expected state in {[s.value for s in allowed]}, got {self.state.value}"
            )

    def initiate_offer(
        self,
        recipient_ref: str,
        secret: bytes,
        policy: Any,
    ) -> ProtocolEnvelope:
        """
        Transition to OFFER_SENT and produce a signed version negotiation
        request envelope. Requires explicit policy/capability/proof input.
        """
        if policy is None:
            raise PolicyRequiredError("initiate_offer requires explicit policy input")
        self._require_state((NegotiationState.INITIATED,))

        sender_ref = make_object_ref("agent", "local-agent")  # caller should adjust
        body = {
            "negotiation_type": "request",
            "spec": self.local_spec.to_dict(),
        }
        envelope = create_envelope(
            protocol=self.protocol_name,  # e.g., "agent_port"
            message_type=NEGOTIATION_MESSAGE_TYPE_REQUEST,
            sender_ref=sender_ref,
            recipient_ref=recipient_ref,
            body=body,
        )
        # Signing will be done after creation; the session expects a signed envelope
        # when processing responses, so we return unsigned and the caller signs.
        signed = sign_envelope(envelope, secret)
        self.state = NegotiationState.OFFER_SENT
        self.envelope_id = signed.envelope_id
        return signed

    def process_response(
        self,
        envelope: ProtocolEnvelope,
        secret: bytes,
        policy: Any,
    ) -> None:
        """
        Process a version negotiation response from the remote peer.
        The session must be in OFFER_SENT state.
        Requires explicit policy/capability/proof input.
        """
        if policy is None:
            raise PolicyRequiredError("process_response requires explicit policy input")
        self._require_state((NegotiationState.OFFER_SENT,))

        # Verify envelope signature
        if not verify_envelope(envelope, secret):
            raise NegotiationError("Response envelope signature verification failed")

        body = envelope.body
        if not isinstance(body, dict):
            raise NegotiationError("Response body is not a dict")

        agreed = body.get("agreed")
        if agreed is not True:
            reason = body.get("reason", "No reason provided")
            self.state = NegotiationState.REJECTED
            raise CompatibilityError(f"Negotiation rejected: {reason}")

        # Save remote spec from the response if present (we already have it from offer).
        remote_spec_data = body.get("spec")
        if remote_spec_data and isinstance(remote_spec_data, dict):
            self.remote_spec = VersionSpec.from_dict(remote_spec_data)

        self.agreed_version = body.get("version", self.local_spec.version)
        self.state = NegotiationState.ACCEPTED

    def is_complete(self) -> bool:
        return self.state in (NegotiationState.ACCEPTED, NegotiationState.REJECTED)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state.value,
            "protocol_name": self.protocol_name,
            "local_spec": self.local_spec.to_dict(),
            "remote_spec": self.remote_spec.to_dict() if self.remote_spec else None,
            "envelope_id": self.envelope_id,
            "agreed_version": self.agreed_version,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> NegotiationSession:
        session = cls()
        session.state = NegotiationState(data["state"])
        session.protocol_name = data["protocol_name"]
        session.local_spec = VersionSpec.from_dict(data["local_spec"])
        remote_data = data.get("remote_spec")
        session.remote_spec = VersionSpec.from_dict(remote_data) if remote_data else None
        session.envelope_id = data.get("envelope_id", "")
        session.agreed_version = data.get("agreed_version", "")
        return session


# ---------------------------------------------------------------------------
# Standalone negotiation functions (for the responder side)
# ---------------------------------------------------------------------------


def create_negotiation_response(
    request_envelope: ProtocolEnvelope,
    local_spec: VersionSpec,
    secret: bytes,
    policy: Any,
) -> ProtocolEnvelope:
    """
    Create a response envelope to a version negotiation request.
    Determines compatibility and returns either an accept or reject envelope.
    Requires explicit policy input.
    """
    if policy is None:
        raise PolicyRequiredError("create_negotiation_response requires explicit policy input")

    body = request_envelope.body
    if not isinstance(body, dict):
        raise NegotiationError("Request body is not a dict")

    remote_spec_data = body.get("spec")
    if not remote_spec_data or not isinstance(remote_spec_data, dict):
        raise NegotiationError("Missing or invalid remote spec in request")

    remote_spec = VersionSpec.from_dict(remote_spec_data)
    compatible, reason = check_compatibility(local_spec, remote_spec)

    # Swap sender/recipient for response
    response_body = {
        "agreed": compatible,
        "reason": reason if not compatible else "Compatible",
    }
    if compatible:
        agreed_version, _, _ = negotiate_version(local_spec, remote_spec)
        response_body["version"] = agreed_version
        response_body["spec"] = local_spec.to_dict()
        response_body["negotiation_type"] = "response"

    envelope = create_envelope(
        protocol=request_envelope.protocol,
        message_type=NEGOTIATION_MESSAGE_TYPE_RESPONSE,
        sender_ref=request_envelope.recipient_ref,
        recipient_ref=request_envelope.sender_ref,
        body=response_body,
    )
    return sign_envelope(envelope, secret)
