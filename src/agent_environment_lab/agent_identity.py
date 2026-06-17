"""Persistent agent identities and attestations."""
from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agent_environment_lab import _vendored_ed25519
from agent_environment_lab.ai_native.peer_discovery import AgentCard, create_card, verify_card
from agent_environment_lab.capabilities import CapabilityGate
from agent_environment_lab.models import Action

IDENTITY_CREATE = "identity:create"
IDENTITY_ROTATE = "identity:rotate"
IDENTITY_ATTEST = "identity:attest"


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include timezone")
    return parsed.astimezone(timezone.utc)


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def public_key_from_seed(seed: bytes) -> bytes:
    return _vendored_ed25519.public_key_from_seed(seed)


def sign_json(value: Any, private_key: bytes) -> str:
    return _vendored_ed25519.sign(canonical_json(value), private_key).hex()


def verify_json(value: Any, signature: str, public_key: bytes) -> bool:
    try:
        return _vendored_ed25519.verify(bytes.fromhex(signature), canonical_json(value), public_key)
    except ValueError:
        return False


@dataclass(frozen=True)
class KeyHistoryEntry:
    public_key: bytes
    rotated_at: str
    valid_until: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"public_key": self.public_key.hex(), "rotated_at": self.rotated_at, "valid_until": self.valid_until}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "KeyHistoryEntry":
        return cls(bytes.fromhex(str(raw["public_key"])), str(raw["rotated_at"]), raw.get("valid_until"))


@dataclass(frozen=True)
class AttestationRecord:
    attester_id: str
    attestee_id: str
    claim: str
    valid_from: str
    valid_to: str | None = None
    signature: str = ""
    kid: str | None = None

    def signing_payload(self) -> dict[str, Any]:
        return {
            "attester_id": self.attester_id,
            "attestee_id": self.attestee_id,
            "claim": self.claim,
            "valid_from": self.valid_from,
            "valid_to": self.valid_to,
            "kid": self.kid,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**self.signing_payload(), "signature": self.signature}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AttestationRecord":
        return cls(
            attester_id=str(raw["attester_id"]),
            attestee_id=str(raw["attestee_id"]),
            claim=str(raw["claim"]),
            valid_from=str(raw["valid_from"]),
            valid_to=None if raw.get("valid_to") is None else str(raw["valid_to"]),
            signature=str(raw.get("signature") or ""),
            kid=None if raw.get("kid") is None else str(raw["kid"]),
        )


@dataclass(frozen=True)
class AgentIdentity:
    agent_id: str
    display_name: str
    public_key: bytes
    private_key: bytes
    key_history: list[KeyHistoryEntry] = field(default_factory=list)
    wallet_address: str | None = None
    attestation_chain: list[AttestationRecord] = field(default_factory=list)
    default_subject: str | None = None
    created_at: str = field(default_factory=utc_now)
    default_audience: str | None = None
    capability_bag: set[str] = field(default_factory=set)
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_private: bool = True) -> dict[str, Any]:
        raw: dict[str, Any] = {
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "public_key": self.public_key.hex(),
            "key_history": [entry.to_dict() for entry in self.key_history],
            "wallet_address": self.wallet_address,
            "attestation_chain": [record.to_dict() for record in self.attestation_chain],
            "default_subject": self.default_subject or self.agent_id,
            "created_at": self.created_at,
            "default_audience": self.default_audience,
            "capability_bag": sorted(self.capability_bag),
            "provenance": dict(self.provenance),
        }
        if include_private:
            raw["private_key"] = self.private_key.hex()
        return raw

    def public_dict(self) -> dict[str, Any]:
        return self.to_dict(include_private=False)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "AgentIdentity":
        return cls(
            agent_id=str(raw["agent_id"]),
            display_name=str(raw.get("display_name") or raw["agent_id"]),
            public_key=bytes.fromhex(str(raw["public_key"])),
            private_key=bytes.fromhex(str(raw.get("private_key") or "")),
            key_history=[KeyHistoryEntry.from_dict(item) for item in raw.get("key_history", [])],
            wallet_address=None if raw.get("wallet_address") is None else str(raw["wallet_address"]),
            attestation_chain=[AttestationRecord.from_dict(item) for item in raw.get("attestation_chain", [])],
            default_subject=str(raw.get("default_subject") or raw["agent_id"]),
            created_at=str(raw.get("created_at") or utc_now()),
            default_audience=None if raw.get("default_audience") is None else str(raw["default_audience"]),
            capability_bag=set(map(str, raw.get("capability_bag", []))),
            provenance=dict(raw.get("provenance") or {}),
        )

    def sign(self, payload: Any) -> str:
        if not self.private_key:
            raise ValueError("private key is not available")
        return sign_json(payload, self.private_key)

    def verify(self, payload: Any, signature: str) -> bool:
        return verify_json(payload, signature, self.public_key)


class AgentIdentityStore:
    """Append-only JSONL identity store."""

    def __init__(
        self,
        path: str | Path,
        *,
        gate: CapabilityGate | None = None,
        admin_capability_id: str | None = None,
        rotation_grace_seconds: int = 24 * 60 * 60,
    ) -> None:
        self.path = Path(path)
        self.gate = gate
        self.admin_capability_id = admin_capability_id
        self.rotation_grace_seconds = rotation_grace_seconds
        self._agents: dict[str, AgentIdentity] = {}
        self._audit: list[dict[str, Any]] = []
        self._load()

    def create_agent(
        self,
        agent_id: str,
        display_name: str,
        *,
        wallet_address: str | None = None,
        default_subject: str | None = None,
        default_audience: str | None = None,
        capability_id: str | None = None,
        private_key: bytes | None = None,
        created_at: str | None = None,
        provenance: dict[str, Any] | None = None,
    ) -> AgentIdentity:
        self._require(IDENTITY_CREATE, agent_id, capability_id)
        if agent_id in self._agents:
            raise ValueError(f"agent already exists: {agent_id}")
        seed = private_key or secrets.token_bytes(32)
        identity = AgentIdentity(
            agent_id=agent_id,
            display_name=display_name,
            public_key=public_key_from_seed(seed),
            private_key=seed,
            wallet_address=wallet_address,
            default_subject=default_subject or agent_id,
            created_at=created_at or utc_now(),
            default_audience=default_audience,
            provenance=provenance or {"created_by": "AgentIdentityStore"},
        )
        self._agents[agent_id] = identity
        self._append("upsert", identity.to_dict(), {"action": IDENTITY_CREATE, "agent_id": agent_id})
        return identity

    def lookup(self, agent_id: str) -> AgentIdentity | None:
        return self._agents.get(agent_id)

    def list_agents(self) -> list[AgentIdentity]:
        return [self._agents[key] for key in sorted(self._agents)]

    def rotate_key(
        self,
        agent_id: str,
        *,
        capability_id: str | None = None,
        rotated_at: str | None = None,
        new_private_key: bytes | None = None,
    ) -> AgentIdentity:
        self._require(IDENTITY_ROTATE, agent_id, capability_id)
        identity = self._must(agent_id)
        ts = rotated_at or utc_now()
        valid_until = (parse_utc(ts) + timedelta(seconds=self.rotation_grace_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")
        history = list(identity.key_history) + [KeyHistoryEntry(identity.public_key, ts, valid_until)]
        seed = new_private_key or secrets.token_bytes(32)
        updated = replace(identity, public_key=public_key_from_seed(seed), private_key=seed, key_history=history)
        self._agents[agent_id] = updated
        self._append("upsert", updated.to_dict(), {"action": IDENTITY_ROTATE, "agent_id": agent_id})
        return updated

    def attest(
        self,
        attester_id: str,
        attestee_id: str,
        claim: str,
        *,
        valid_from: str | None = None,
        valid_to: str | None = None,
        capability_id: str | None = None,
    ) -> AttestationRecord:
        self._require(IDENTITY_ATTEST, attestee_id, capability_id)
        attester = self._must(attester_id)
        attestee = self._must(attestee_id)
        unsigned = AttestationRecord(attester_id, attestee_id, claim, valid_from or utc_now(), valid_to, kid=attester.public_key.hex())
        signed = replace(unsigned, signature=attester.sign(unsigned.signing_payload()))
        updated = replace(attestee, attestation_chain=list(attestee.attestation_chain) + [signed])
        self._agents[attestee_id] = updated
        self._append("upsert", updated.to_dict(), {"action": IDENTITY_ATTEST, "agent_id": attestee_id})
        return signed

    def verify_attestation(self, record: AttestationRecord, *, at: str | None = None) -> bool:
        if self.lookup(record.attester_id) is None:
            return False
        when = parse_utc(at or utc_now())
        if when < parse_utc(record.valid_from):
            return False
        if record.valid_to is not None and when > parse_utc(record.valid_to):
            return False
        return any(verify_json(record.signing_payload(), record.signature, key) for key in self.verification_keys(record.attester_id, at=at))

    def verification_keys(self, agent_id: str, *, at: str | None = None) -> list[bytes]:
        identity = self._must(agent_id)
        when = parse_utc(at or utc_now())
        keys = [identity.public_key]
        for entry in identity.key_history:
            if entry.valid_until is None or when <= parse_utc(entry.valid_until):
                keys.append(entry.public_key)
        return keys

    def add_capability(self, agent_id: str, token_id: str) -> None:
        identity = self._must(agent_id)
        updated = replace(identity, capability_bag=set(identity.capability_bag) | {token_id})
        self._agents[agent_id] = updated
        self._append("upsert", updated.to_dict(), {"action": "identity:capability:add", "agent_id": agent_id})

    def remove_capability(self, agent_id: str, token_id: str) -> None:
        identity = self._must(agent_id)
        updated = replace(identity, capability_bag=set(identity.capability_bag) - {token_id})
        self._agents[agent_id] = updated
        self._append("upsert", updated.to_dict(), {"action": "identity:capability:remove", "agent_id": agent_id})

    def attestations_for(self, agent_id: str) -> list[AttestationRecord]:
        identity = self.lookup(agent_id)
        return [] if identity is None else list(identity.attestation_chain)

    def audit(self, agent_id: str | None = None) -> list[dict[str, Any]]:
        return list(self._audit) if agent_id is None else [row for row in self._audit if row.get("agent_id") == agent_id]

    def _must(self, agent_id: str) -> AgentIdentity:
        identity = self.lookup(agent_id)
        if identity is None:
            raise ValueError(f"unknown agent: {agent_id}")
        return identity

    def _require(self, action: str, target: str, capability_id: str | None) -> None:
        cap_id = capability_id or self.admin_capability_id
        if self.gate is None:
            return
        decision = self.gate.authorize_action(Action(kind=action, target_id=target, params={}, capability_id=cap_id), "identity", None, cap_id)
        if not decision.allowed:
            raise PermissionError(decision.reason)

    def _append(self, op: str, agent: dict[str, Any], audit: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        row = {"op": op, "ts": utc_now(), "agent": agent, **audit}
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n")
        self._audit.append({key: value for key, value in row.items() if key != "agent"})

    def _load(self) -> None:
        if not self.path.exists():
            return
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("op") == "upsert":
                identity = AgentIdentity.from_dict(row["agent"])
                self._agents[identity.agent_id] = identity
            self._audit.append({key: value for key, value in row.items() if key != "agent"})


def public_identity_json(identity: AgentIdentity) -> str:
    return json.dumps(identity.public_dict(), indent=2, sort_keys=True) + "\n"
