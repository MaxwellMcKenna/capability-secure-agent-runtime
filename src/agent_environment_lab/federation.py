"""Federated V0Runtime delegation with capability-gated trust boundaries."""
from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Literal

from agent_environment_lab.action_def import ActionDefinition
from agent_environment_lab.capabilities import CapabilityToken, ed25519_public_key_from_seed
from agent_environment_lab.models import Action


FEDERATION_KID = "federation"
CROSS_NODE_DELEGATE_ACTION = "cross_node:delegate"
FEDERATION_DELEGATE_CAPABILITY = "federation:delegate"
TRUSTED_AUTHORITY_CAPABILITIES = {
    "trusted:authority",
    "federation:trusted",
    "federation:trusted_authority",
}
TRUSTED_AUTHORITY_TAGS = {
    "trusted",
    "trusted_authority",
    "requires_trusted_peer",
}


class FederationError(Exception):
    """Raised when federation discovery, trust, or authorization fails."""


@dataclass
class PeerRecord:
    """A known peer in the federated runtime network."""

    node_id: str
    public_key: bytes
    endpoint: str
    trust_level: Literal["trusted", "untrusted"] = "untrusted"
    last_seen: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self) -> None:
        if self.trust_level not in {"trusted", "untrusted"}:
            raise ValueError("trust_level must be 'trusted' or 'untrusted'")
        self.public_key = bytes(self.public_key)
        if self.last_seen.tzinfo is None:
            self.last_seen = self.last_seen.replace(tzinfo=timezone.utc)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "public_key": self.public_key.hex(),
            "endpoint": self.endpoint,
            "trust_level": self.trust_level,
            "last_seen": _iso(self.last_seen),
        }


def _noop_schema(state: object, entity: object) -> list[Action]:
    return []


def _noop_effect(state: object, action: Action) -> None:
    return None


DELEGATE_ACTION_DEFINITION = ActionDefinition(
    kind=CROSS_NODE_DELEGATE_ACTION,
    schema=_noop_schema,
    effect=_noop_effect,
    reversible=True,
    description="Delegate a capability-gated skill invocation to a federated peer",
    metadata={"domain": "federation"},
    required_capabilities=[FEDERATION_DELEGATE_CAPABILITY],
)


_LOCAL_ENDPOINTS: dict[str, "FederationNode"] = {}
_LOCAL_NODES: dict[str, "FederationNode"] = {}


class FederationNode:
    """Wrap a V0Runtime with peer discovery, delegation, and revocation sync."""

    def __init__(
        self,
        runtime: Any,
        node_id: str,
        signing_key: bytes | None = None,
        *,
        public_key: bytes | None = None,
        endpoint: str | None = None,
        private_key_seed: bytes | None = None,
    ) -> None:
        self.runtime = runtime
        self.node_id = str(node_id)
        self.endpoint = endpoint or f"local://{self.node_id}"
        self._signing_key = bytes(private_key_seed or signing_key or secrets.token_bytes(32))
        derived_public_key = ed25519_public_key_from_seed(self._signing_key)
        self.public_key = bytes(public_key) if public_key is not None else derived_public_key
        if public_key is not None and self.public_key != derived_public_key:
            raise ValueError("public_key does not match the Ed25519 signing key")
        self.peers: dict[str, PeerRecord] = {}
        self._register_issuer(self.node_id, self.public_key)
        audiences = getattr(self.runtime.gate, "_audiences", None)
        if isinstance(audiences, set):
            audiences.add(self.node_id)
        _LOCAL_ENDPOINTS[self.endpoint] = self
        _LOCAL_NODES[self.node_id] = self

    def announce(self, peer: PeerRecord) -> None:
        """Register a peer and trust its federation signing key."""

        self.peers[peer.node_id] = peer
        self._register_issuer(peer.node_id, peer.public_key)

    def revoke_peer(self, node_id: str) -> None:
        """Remove a peer and revoke local tokens scoped to or issued by it."""

        self.peers.pop(node_id, None)
        for token in list(getattr(self.runtime.gate, "_tokens", {}).values()):
            if token.iss == node_id or _has_target_node_caveat(token, node_id):
                self.runtime.gate.revoke(token.token_id, f"peer revoked:{node_id}")

    def issue_cross_node_token(
        self,
        target_node_id: str,
        allowed_actions: Iterable[str],
        granted_capabilities: Iterable[str],
        ttl_seconds: int = 300,
    ) -> CapabilityToken:
        """Issue an Ed25519 token scoped to one peer by a target_node caveat."""

        if target_node_id not in self.peers:
            raise FederationError(f"unknown peer: {target_node_id}")
        subject = getattr(getattr(self.runtime, "identity", None), "default_subject", self.node_id)
        return self.runtime.gate.issue(
            subject=str(subject),
            adapter="*",
            allowed_actions=tuple(allowed_actions),
            granted_capabilities=tuple(granted_capabilities),
            caveats=(f"target_node:{target_node_id}",),
            ttl_seconds=ttl_seconds,
            alg="EdDSA",
            iss=self.node_id,
            kid=FEDERATION_KID,
            signing_key=self._signing_key,
        )

    def delegate(
        self,
        target_node_id: str,
        skill_id: str,
        args: dict[str, Any],
        token: CapabilityToken,
    ) -> dict[str, Any]:
        """Validate local delegation authority and invoke a known peer's skill."""

        if target_node_id not in self.peers:
            raise FederationError(f"unknown peer: {target_node_id}")
        if not isinstance(args, dict):
            raise FederationError("delegation args must be a dictionary")
        if token.iss not in {None, self.node_id}:
            raise FederationError(f"token issuer {token.iss!r} does not match node {self.node_id!r}")
        self._remember_token(token)
        self._authorize_delegate(target_node_id, skill_id, token)
        target = self._resolve_peer(self.peers[target_node_id])
        return target._receive_delegation(self.node_id, skill_id, dict(args), token)

    def handle_revocation_feed(self, events: list[dict]) -> None:
        """Import peer revocations for tokens whose issuer matches a known peer."""

        for event in events:
            if not isinstance(event, dict):
                continue
            token_id = event.get("token_id")
            if not token_id:
                continue
            token_id = str(token_id)
            token = self.runtime.gate.get(token_id)
            issuer = event.get("issuer") or event.get("iss") or event.get("node_id")
            if issuer is None and token is not None:
                issuer = token.iss
            if issuer is None or str(issuer) not in self.peers:
                continue
            if token is not None and token.iss != str(issuer):
                continue
            self.runtime.revocation_store.revoke(
                token_id,
                event.get("reason") or "federated revocation",
                str(event.get("ts") or _now_iso()),
            )

    def get_peers(self) -> list[PeerRecord]:
        return [self.peers[node_id] for node_id in sorted(self.peers)]

    def revocation_events(self, since: str | None = None) -> list[dict[str, Any]]:
        """Return local revocations enriched with known token issuer metadata."""

        events: list[dict[str, Any]] = []
        for record in self.runtime.revocation_store.list_revoked(since):
            token = self.runtime.gate.get(record.token_id)
            events.append({
                "token_id": record.token_id,
                "reason": record.reason,
                "ts": record.ts,
                "issuer": token.iss if token is not None else None,
            })
        return events

    def _receive_delegation(
        self,
        source_node_id: str,
        skill_id: str,
        args: dict[str, Any],
        token: CapabilityToken,
    ) -> dict[str, Any]:
        if source_node_id not in self.peers:
            raise FederationError(f"unknown source peer: {source_node_id}")
        if token.iss != source_node_id:
            raise FederationError(f"token issuer {token.iss!r} does not match source {source_node_id!r}")
        self._remember_token(token)
        self._authorize_delegate(self.node_id, skill_id, token)
        peer = self.peers[source_node_id]
        if peer.trust_level != "trusted" and self._skill_requires_trusted_authority(skill_id):
            raise FederationError("source peer lacks trusted authority")
        result = self.runtime.skill_executor.execute(
            skill_id,
            token.token_id,
            dict(args),
            auth_params={"target_node": self.node_id, "source_node": source_node_id},
        )
        if result.get("status") != "ok":
            raise FederationError(str(result.get("reason") or "skill invocation denied"))
        return result

    def _authorize_delegate(self, target_node_id: str, skill_id: str, token: CapabilityToken) -> None:
        action = Action(
            kind=CROSS_NODE_DELEGATE_ACTION,
            target_id=target_node_id,
            params={"target_node": target_node_id, "skill_id": skill_id},
            capability_id=token.token_id,
        )
        decision = self.runtime.gate.authorize_action(
            action,
            "federation",
            DELEGATE_ACTION_DEFINITION,
            token.token_id,
        )
        if not decision.allowed:
            raise FederationError(decision.reason)

    def _remember_token(self, token: CapabilityToken) -> None:
        tokens = getattr(self.runtime.gate, "_tokens", None)
        if isinstance(tokens, dict):
            tokens[token.token_id] = token

    def _resolve_peer(self, peer: PeerRecord) -> "FederationNode":
        target = _LOCAL_ENDPOINTS.get(peer.endpoint) or _LOCAL_NODES.get(peer.node_id)
        if target is None:
            raise FederationError(f"peer endpoint unavailable: {peer.endpoint}")
        return target

    def _register_issuer(self, node_id: str, public_key: bytes) -> None:
        self.runtime.issuer_registry.register_issuer(
            node_id,
            FEDERATION_KID,
            "EdDSA",
            public_key,
        )

    def _skill_requires_trusted_authority(self, skill_id: str) -> bool:
        manifest = self.runtime.skill_registry.get(skill_id)
        if manifest is None:
            return False
        required = set(manifest.required_capabilities)
        tags = set(manifest.tags)
        return bool(required & TRUSTED_AUTHORITY_CAPABILITIES or tags & TRUSTED_AUTHORITY_TAGS)


def _has_target_node_caveat(token: CapabilityToken, node_id: str) -> bool:
    return f"target_node:{node_id}" in token.caveats


def _iso(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _now_iso() -> str:
    return _iso(datetime.now(timezone.utc))


__all__ = [
    "CROSS_NODE_DELEGATE_ACTION",
    "DELEGATE_ACTION_DEFINITION",
    "FEDERATION_DELEGATE_CAPABILITY",
    "FEDERATION_KID",
    "FederationError",
    "FederationNode",
    "PeerRecord",
]
