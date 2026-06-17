"""Transport-agnostic agent-to-agent introduction protocol."""
from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, field, replace
from typing import Any

from agent_environment_lab.agent_identity import (
    AgentIdentity,
    AgentIdentityStore,
    AttestationRecord,
    canonical_json,
    utc_now,
    verify_json,
)
from agent_environment_lab.capabilities import CapabilityGate, CapabilityToken


@dataclass(frozen=True)
class IntroductionRequest:
    agent_id: str
    public_key: str
    attestation_chain: list[AttestationRecord]
    intent: dict[str, Any]
    nonce: str
    created_at: str
    signature: str = ""

    def signing_payload(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "public_key": self.public_key,
            "attestation_chain": [record.to_dict() for record in self.attestation_chain],
            "intent": self.intent,
            "nonce": self.nonce,
            "created_at": self.created_at,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.signing_payload(), "signature": self.signature}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "IntroductionRequest":
        return cls(
            agent_id=str(raw["agent_id"]),
            public_key=str(raw["public_key"]),
            attestation_chain=[AttestationRecord.from_dict(item) for item in raw.get("attestation_chain", [])],
            intent=dict(raw.get("intent") or {}),
            nonce=str(raw["nonce"]),
            created_at=str(raw["created_at"]),
            signature=str(raw.get("signature") or ""),
        )


@dataclass(frozen=True)
class IntroductionResponse:
    responder_id: str
    request_nonce: str
    accepted: bool
    reason: str | None
    capability_token: CapabilityToken | None
    created_at: str
    signature: str = ""

    def signing_payload(self) -> dict[str, Any]:
        return {
            "responder_id": self.responder_id,
            "request_nonce": self.request_nonce,
            "accepted": self.accepted,
            "reason": self.reason,
            "capability_token": None if self.capability_token is None else self.capability_token.to_dict(),
            "created_at": self.created_at,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.signing_payload(), "signature": self.signature}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "IntroductionResponse":
        from agent_environment_lab.capabilities import CapabilityToken

        token_raw = raw.get("capability_token")
        token = None
        if token_raw is not None:
            token = CapabilityToken(
                token_id=str(token_raw["token_id"]),
                subject=str(token_raw["subject"]),
                adapter=str(token_raw["adapter"]),
                allowed_actions=tuple(token_raw.get("allowed_actions", [])),
                granted_capabilities=tuple(token_raw.get("granted_capabilities", [])),
                target_ids=None if token_raw.get("target_ids") is None else tuple(token_raw.get("target_ids", [])),
                caveats=tuple(token_raw.get("caveats", [])),
                expires_at=str(token_raw["expires_at"]),
                parent_id=None if token_raw.get("parent_id") is None else str(token_raw["parent_id"]),
                signature=str(token_raw["signature"]),
                alg=str(token_raw.get("alg") or "HS256"),  # type: ignore[arg-type]
                iss=token_raw.get("iss"),
                aud=token_raw.get("aud"),
                kid=token_raw.get("kid"),
            )
        return cls(
            responder_id=str(raw["responder_id"]),
            request_nonce=str(raw["request_nonce"]),
            accepted=bool(raw["accepted"]),
            reason=None if raw.get("reason") is None else str(raw["reason"]),
            capability_token=token,
            created_at=str(raw["created_at"]),
            signature=str(raw.get("signature") or ""),
        )


@dataclass
class IntroductionAuditEvent:
    kind: str
    ts: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "ts": self.ts, "data": self.data}


class IntroductionService:
    """In-process implementation of the A2A introduction shape."""

    def __init__(self, store: AgentIdentityStore, gate: CapabilityGate) -> None:
        self.store = store
        self.gate = gate
        self.audit: list[IntroductionAuditEvent] = []
        self._seen_nonces: set[str] = set()

    def make_request(
        self,
        agent_id: str,
        intent: dict[str, Any],
        *,
        attestations: list[AttestationRecord] | None = None,
        nonce: str | None = None,
    ) -> IntroductionRequest:
        identity = self._must(agent_id)
        request = IntroductionRequest(
            agent_id=agent_id,
            public_key=identity.public_key.hex(),
            attestation_chain=list(attestations if attestations is not None else identity.attestation_chain),
            intent=dict(intent),
            nonce=nonce or secrets.token_hex(16),
            created_at=utc_now(),
        )
        signed = replace(request, signature=identity.sign(request.signing_payload()))
        self._audit("introduction_request_signed", {"agent_id": agent_id, "nonce": signed.nonce})
        return signed

    def verify_request(self, request: IntroductionRequest, *, reject_replay: bool = True) -> tuple[bool, str]:
        try:
            public_key = bytes.fromhex(request.public_key)
        except ValueError:
            return False, "public key malformed"
        if reject_replay and request.nonce in self._seen_nonces:
            return False, "nonce replayed"
        if not verify_json(request.signing_payload(), request.signature, public_key):
            return False, "request signature invalid"
        known = self.store.lookup(request.agent_id)
        if known is not None and known.public_key != public_key and public_key not in self.store.verification_keys(request.agent_id):
            return False, "public key does not match identity store"
        for record in request.attestation_chain:
            if not self.store.verify_attestation(record):
                return False, "attestation verification failed"
            if record.attestee_id != request.agent_id:
                return False, "attestation attestee mismatch"
        if reject_replay:
            self._seen_nonces.add(request.nonce)
        return True, "ok"

    def respond(
        self,
        responder_id: str,
        request: IntroductionRequest,
        *,
        accept: bool | None = None,
        reason: str | None = None,
        ttl_seconds: int = 3600,
    ) -> IntroductionResponse:
        responder = self._must(responder_id)
        ok, why = self.verify_request(request)
        allowed = ok if accept is None else accept and ok
        token = None
        response_reason = None if allowed else (reason or why)
        if allowed:
            intent = request.intent
            actions = tuple(map(str, intent.get("allowed_actions") or intent.get("actions") or ("*",)))
            adapter = str(intent.get("adapter") or responder.default_audience or "*")
            targets = intent.get("target_ids")
            token = self.gate.issue(
                subject=request.agent_id,
                adapter=adapter,
                allowed_actions=actions,
                granted_capabilities=tuple(map(str, intent.get("granted_capabilities") or ())),
                target_ids=None if targets is None else tuple(map(str, targets)),
                caveats=tuple(map(str, intent.get("caveats") or ())),
                ttl_seconds=int(intent.get("ttl_seconds") or ttl_seconds),
                aud=intent.get("aud"),
            )
            self.store.add_capability(request.agent_id, token.token_id)
        response = IntroductionResponse(
            responder_id=responder_id,
            request_nonce=request.nonce,
            accepted=allowed,
            reason=response_reason,
            capability_token=token,
            created_at=utc_now(),
        )
        signed = replace(response, signature=responder.sign(response.signing_payload()))
        self._audit("introduction_response_signed", {"responder_id": responder_id, "accepted": allowed, "token_id": None if token is None else token.token_id})
        return signed

    def verify_response(self, response: IntroductionResponse) -> tuple[bool, str]:
        responder = self.store.lookup(response.responder_id)
        if responder is None:
            return False, "unknown responder"
        if not responder.verify(response.signing_payload(), response.signature):
            return False, "response signature invalid"
        if response.accepted and response.capability_token is None:
            return False, "accepted response missing capability token"
        return True, "ok"

    def attenuate_to_subagent(
        self,
        parent_agent_id: str,
        subagent_id: str,
        parent_token_id: str,
        *,
        allowed_actions: list[str] | None = None,
        caveats: list[str] | None = None,
        ttl_seconds: int | None = None,
    ) -> CapabilityToken:
        parent = self._must(parent_agent_id)
        subagent = self._must(subagent_id)
        token = self.gate.attenuate(
            parent_token_id,
            allowed_actions=allowed_actions,
            add_caveats=tuple(caveats or [f"delegated_by:{parent.agent_id}"]),
            ttl_seconds=ttl_seconds,
        )
        delegated = replace(token, subject=subagent.agent_id)
        # CapabilityGate does not rewrite attenuated subjects, so we issue an
        # equivalent narrowed token for the subagent while preserving parent_id.
        delegated = self.gate.issue(
            subject=subagent.agent_id,
            adapter=token.adapter,
            allowed_actions=token.allowed_actions,
            granted_capabilities=token.granted_capabilities,
            target_ids=token.target_ids,
            caveats=token.caveats,
            expires_at=token.expires_at,
            parent_id=parent_token_id,
            token_id=delegated.token_id,
        )
        self.store.add_capability(subagent_id, delegated.token_id)
        self._audit("capability_attenuated", {"from": parent_agent_id, "to": subagent_id, "token_id": delegated.token_id})
        return delegated

    def _must(self, agent_id: str) -> AgentIdentity:
        identity = self.store.lookup(agent_id)
        if identity is None:
            raise ValueError(f"unknown agent: {agent_id}")
        return identity

    def _audit(self, kind: str, data: dict[str, Any]) -> None:
        self.audit.append(IntroductionAuditEvent(kind=kind, ts=utc_now(), data=data))


def request_json(request: IntroductionRequest) -> str:
    return json.dumps(request.to_dict(), indent=2, sort_keys=True) + "\n"


def response_json(response: IntroductionResponse) -> str:
    return json.dumps(response.to_dict(), indent=2, sort_keys=True) + "\n"

