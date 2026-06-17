"""
Agent Port: machine-to-machine interface for agent communication.

Provides signed message exchange, contract proposals, proof submissions,
and state capsule transfers between agents without browser/email/SaaS.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _canonical_json(data: dict[str, Any]) -> bytes:
    """Deterministic canonical JSON encoding for signing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


@dataclass
class SignedEnvelope:
    envelope_id: str
    sender_id: str
    recipient_id: str
    message_type: str
    payload: dict[str, Any]
    ts: str
    signature: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SignedEnvelope:
        return cls(**data)


@dataclass
class AgentPortMessage:
    """Helper constants for standard message types."""
    CONTRACT_PROPOSED = "contract.proposed"
    CONTRACT_ACCEPTED = "contract.accepted"
    PROOF_SUBMITTED = "proof.submitted"
    CAPSULE_TRANSFERRED = "capsule.transferred"


class InProcessAgentTransport:
    """In-memory mailbox transport for agent communication."""

    def __init__(self) -> None:
        self._mailboxes: dict[str, list[SignedEnvelope]] = {}

    def send(self, envelope: SignedEnvelope) -> None:
        if envelope.recipient_id not in self._mailboxes:
            self._mailboxes[envelope.recipient_id] = []
        self._mailboxes[envelope.recipient_id].append(envelope)

    def receive(self, agent_id: str) -> list[SignedEnvelope]:
        return self._mailboxes.get(agent_id, [])

    def clear(self, agent_id: str) -> None:
        self._mailboxes[agent_id] = []


class AgentPort:
    """Agent communication port with signing and verification."""

    def __init__(self, transport: InProcessAgentTransport | None = None) -> None:
        self._secrets: dict[str, bytes] = {}
        self._transport = transport or InProcessAgentTransport()

    def register_agent(self, agent_id: str, secret: bytes) -> None:
        if not secret:
            raise ValueError("Secret must be non-empty")
        self._secrets[agent_id] = secret

    def _sign(self, sender_id: str, envelope: SignedEnvelope) -> str:
        if sender_id not in self._secrets:
            raise KeyError(f"Agent '{sender_id}' not registered")
        secret = self._secrets[sender_id]
        data = _canonical_json({
            "envelope_id": envelope.envelope_id,
            "sender_id": envelope.sender_id,
            "recipient_id": envelope.recipient_id,
            "message_type": envelope.message_type,
            "payload": envelope.payload,
            "ts": envelope.ts,
        })
        return hmac.new(secret, data, hashlib.sha256).hexdigest()

    def verify(self, envelope: SignedEnvelope) -> bool:
        if envelope.sender_id not in self._secrets:
            return False
        secret = self._secrets[envelope.sender_id]
        data = _canonical_json({
            "envelope_id": envelope.envelope_id,
            "sender_id": envelope.sender_id,
            "recipient_id": envelope.recipient_id,
            "message_type": envelope.message_type,
            "payload": envelope.payload,
            "ts": envelope.ts,
        })
        expected = hmac.new(secret, data, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, envelope.signature)

    def send(
        self,
        sender_id: str,
        recipient_id: str,
        message_type: str,
        payload: dict[str, Any],
    ) -> SignedEnvelope:
        if sender_id not in self._secrets:
            raise KeyError(f"Agent '{sender_id}' not registered")
        envelope = SignedEnvelope(
            envelope_id=_generate_id(),
            sender_id=sender_id,
            recipient_id=recipient_id,
            message_type=message_type,
            payload=payload,
            ts=_now_iso(),
        )
        envelope.signature = self._sign(sender_id, envelope)
        self._transport.send(envelope)
        return envelope

    def receive(self, agent_id: str) -> list[SignedEnvelope]:
        return self._transport.receive(agent_id)

    def receive_verified(self, agent_id: str) -> list[SignedEnvelope]:
        """Return only envelopes with valid signatures. Reject invalid ones silently."""
        envelopes = self._transport.receive(agent_id)
        valid: list[SignedEnvelope] = []
        for env in envelopes:
            if self.verify(env):
                valid.append(env)
        # Replace mailbox with only valid envelopes (reject invalid)
        self._transport._mailboxes[agent_id] = valid
        return valid
