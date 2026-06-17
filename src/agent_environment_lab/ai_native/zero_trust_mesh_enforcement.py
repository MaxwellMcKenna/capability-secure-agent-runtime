"""
Zero-trust mesh enforcement.

Requires every cross-peer action to carry:
- identity (agent card references and trust domain)
- capability (valid, non-revoked capability token)
- policy (policy engine evaluation succeeds)
- nonce (present in the envelope)
- proof (valid envelope signature)
- trust-domain labels (from the sender's agent card public_metadata)

A cross-peer action is represented by a ProtocolEnvelope received at a mesh
boundary.  This module validates the envelope and extracts a
``ZeroTrustAction`` record, or raises an appropriate error.
"""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.object_ref import parse_object_ref
from agent_environment_lab.ai_native.peer_discovery import AgentCard, PeerRegistry
from agent_environment_lab.ai_native.policy_engine import (
    PolicyAction,
    PolicyEngine,
    PolicyResult,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope,
    verify_envelope,
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ZeroTrustError(Exception):
    """Base exception for zero-trust enforcement errors."""
    pass


class MissingIdentityError(ZeroTrustError):
    """Raised when a required identity field is missing."""
    pass


class MissingTrustDomainError(ZeroTrustError):
    """Raised when the sender's agent card lacks a trust_domain label."""
    pass


class MissingNonceError(ZeroTrustError):
    """Raised when the envelope nonce is empty."""
    pass


class InvalidProofError(ZeroTrustError):
    """Raised when envelope signature verification fails."""
    pass


class MissingCapabilityError(ZeroTrustError):
    """Raised when no grant_id is provided in the envelope body."""
    pass


class CapabilityError(ZeroTrustError):
    """Raised when the capability grant is invalid, revoked, or expired."""
    pass


class PolicyDeniedError(ZeroTrustError):
    """Raised when the policy engine denies the action."""
    pass


# ---------------------------------------------------------------------------
# Zero-trust action record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ZeroTrustAction:
    """A fully-validated cross-peer action with all zero-trust fields present."""
    envelope: ProtocolEnvelope
    sender_card: AgentCard
    capability_grant_id: str
    policy_allowed: bool
    policy_reason: str
    trust_domain: str

    @property
    def sender_id(self) -> str:
        # Extract agent-id from sender_ref (ai://agent/<id>)
        return parse_object_ref(self.envelope.sender_ref).object_id

    @property
    def recipient_id(self) -> str:
        return parse_object_ref(self.envelope.recipient_ref).object_id

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sender_id": self.sender_id,
            "recipient_id": self.recipient_id,
            "trust_domain": self.trust_domain,
            "capability_grant_id": self.capability_grant_id,
            "policy_allowed": self.policy_allowed,
            "policy_reason": self.policy_reason,
            "envelope_nonce": self.envelope.nonce,
        }


# ---------------------------------------------------------------------------
# ZeroTrustMeshEnforcement
# ---------------------------------------------------------------------------


class ZeroTrustMeshEnforcement:
    """
    Enforce zero-trust rules on every cross-peer action (ProtocolEnvelope).

    Requires:
    - a PeerRegistry to look up agent cards
    - a CapabilityWallet to validate grants
    - a PolicyEngine to evaluate the action
    - a dict mapping agent_id -> signing secret (for proof verification)

    The envelope body is expected to contain:
    - ``action_type`` (str)      -- the action kind
    - ``params`` (dict)          -- action parameters
    - ``grant_id`` (str)         -- a wallet grant id
    """

    def __init__(
        self,
        peer_registry: PeerRegistry,
        wallet: CapabilityWallet,
        policy_engine: PolicyEngine,
        secrets: Dict[str, bytes],
    ) -> None:
        self._peer_registry = peer_registry
        self._wallet = wallet
        self._policy_engine = policy_engine
        self._secrets = secrets

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, envelope: ProtocolEnvelope) -> ZeroTrustAction:
        """
        Validate that *envelope* meets all zero-trust requirements.

        Returns a ``ZeroTrustAction`` record on success.

        Raises:
            MissingIdentityError      -- sender/recipient refs can't be resolved
            MissingTrustDomainError   -- sender card lacks trust_domain
            MissingNonceError         -- nonce is empty
            InvalidProofError         -- signature verification fails
            MissingCapabilityError    -- grant_id not present in body
            CapabilityError           -- grant is not active
            PolicyDeniedError         -- policy evaluation rejects
        """
        # 1. Identity — resolve sender and recipient card
        sender_ref = envelope.sender_ref
        recipient_ref = envelope.recipient_ref
        sender_id = self._ref_to_agent_id(sender_ref)
        # recipient_id is just for completeness; we don't need card for now.
        # But we validate the ref is parseable.
        _ = self._ref_to_agent_id(recipient_ref)

        sender_card = self._peer_registry.get_card(sender_id)
        if sender_card is None:
            raise MissingIdentityError(
                f"Sender agent card not found for {sender_id}"
            )

        # 2. Trust-domain label — must be in sender card public_metadata
        trust_domain = sender_card.public_metadata.get("trust_domain")
        if not trust_domain or not isinstance(trust_domain, str) or not trust_domain.strip():
            raise MissingTrustDomainError(
                f"Agent {sender_id} does not declare a trust_domain in its public_metadata"
            )

        # 3. Nonce — must be present (ProtocolEnvelope generates one by default,
        #    but we enforce it explicitly)
        if not envelope.nonce:
            raise MissingNonceError("Envelope nonce is empty")

        # 4. Proof — envelope signature verification (HMAC-SHA256)
        secret = self._secrets.get(sender_id)
        if secret is None:
            raise InvalidProofError(
                f"No signing secret configured for agent {sender_id}"
            )
        if not verify_envelope(envelope, secret):
            raise InvalidProofError(
                f"Envelope signature verification failed for agent {sender_id}"
            )

        # 5. Capability — grant_id must be present and grant must be active
        grant_id = envelope.body.get("grant_id")
        if not grant_id or not isinstance(grant_id, str) or not grant_id.strip():
            raise MissingCapabilityError("grant_id missing in envelope body")

        grant = self._wallet.get(grant_id)
        if grant is None:
            raise CapabilityError(f"Capability grant '{grant_id}' not found")
        if grant.status != "active":
            raise CapabilityError(
                f"Capability grant '{grant_id}' is not active (status={grant.status})"
            )

        # 6. Policy — evaluate the action via policy engine
        action_type = envelope.body.get("action_type", "")
        params = envelope.body.get("params", {})
        policy_action = PolicyAction(
            action_id=envelope.envelope_id,
            domain="mesh",  # cross-peer falls under mesh domain
            action_type=action_type,
            actor=sender_id,
            target=self._ref_to_agent_id(recipient_ref),
            payload=params,
            metadata={
                "grant_id": grant_id,
                "correlation_id": envelope.nonce,
            },
        )
        policy_result = self._policy_engine.evaluate(policy_action, context=None)
        if not policy_result.allowed:
            raise PolicyDeniedError(
                f"Policy denied: {policy_result.reason}"
            )

        return ZeroTrustAction(
            envelope=envelope,
            sender_card=sender_card,
            capability_grant_id=grant_id,
            policy_allowed=True,
            policy_reason=policy_result.reason,
            trust_domain=trust_domain,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _ref_to_agent_id(ref: str) -> str:
        """Extract agent id from an ai:// reference.

        Raises MissingIdentityError if the reference cannot be parsed or
        the kind is not 'agent'.
        """
        try:
            obj = parse_object_ref(ref)
        except Exception as exc:
            raise MissingIdentityError(
                f"Invalid sender/recipient reference {ref!r}: {exc}"
            ) from exc
        if obj.kind != "agent":
            raise MissingIdentityError(
                f"Reference {ref!r} is not an agent reference (kind={obj.kind})"
            )
        return obj.object_id


# ---------------------------------------------------------------------------
# Convenience helper for creating a validated envelope body
# ---------------------------------------------------------------------------

def build_action_envelope_body(
    action_type: str,
    params: Dict[str, Any],
    grant_id: str,
) -> Dict[str, Any]:
    """Return a body dict suitable for use with ProtocolEnvelope creation.

    The caller must still create and sign the envelope.
    """
    return {
        "action_type": action_type,
        "params": params,
        "grant_id": grant_id,
    }


__all__ = [
    "ZeroTrustMeshEnforcement",
    "ZeroTrustAction",
    "ZeroTrustError",
    "MissingIdentityError",
    "MissingTrustDomainError",
    "MissingNonceError",
    "InvalidProofError",
    "MissingCapabilityError",
    "CapabilityError",
    "PolicyDeniedError",
    "build_action_envelope_body",
]
