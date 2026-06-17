"""
Capability tokens and runtime gate.

Implements the missing primitive the v4 thesis names: bounded, attenuable,
revocable authority enforced at the action boundary. Actions reach
adapter.commit() only if a presented token permits them.

This is intentionally a small, self-contained reference implementation, not
a production capability system. It is macaroon-shaped (caveats narrow scope,
parent_id chains attenuation, HMAC signature binds the token), sufficient
to demonstrate enforcement semantics. Distributed revocation, OAuth bridging,
and network delegation come later.
"""
from __future__ import annotations

import hmac
import hashlib
import json
import secrets
import uuid
import base64
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterable, Literal, Protocol, TYPE_CHECKING
from urllib.parse import parse_qs, unquote, urlencode, urlparse, urlunparse
from urllib.request import urlopen

from agent_environment_lab import _vendored_ed25519
from agent_environment_lab.models import Action

if TYPE_CHECKING:
    from agent_environment_lab.action_def import ActionDefinition, ActionRegistry


# Sensitivity tags actions can declare on their definition's metadata.
TAG_IRREVERSIBLE = "irreversible"
TAG_EXTERNAL_COMMUNICATION = "external_communication"
TAG_SENSITIVE_DATA = "sensitive_data"
TAG_SCHEDULE_CHANGE = "schedule_change"
TAG_FINANCIAL = "financial"

SignatureAlgorithm = Literal["HS256", "EdDSA"]
_ALGORITHMS = {"HS256", "EdDSA"}


@dataclass(frozen=True)
class CapabilityToken:
    """
    A signed, attenuable, revocable authority grant.

    The token is the unit of bounded authority: it names a subject, the
    adapter scope, allowed action kinds, optional target restrictions,
    caveats that narrow scope further, and an expiry. The HMAC signature
    binds all of those so the gate can detect tampering.
    """
    token_id: str
    subject: str
    adapter: str
    allowed_actions: tuple[str, ...]
    granted_capabilities: tuple[str, ...]
    target_ids: tuple[str, ...] | None
    caveats: tuple[str, ...]
    expires_at: str
    parent_id: str | None
    signature: str
    alg: SignatureAlgorithm = "HS256"
    iss: str | None = None
    aud: str | None = None
    kid: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Decision:
    """Outcome of a single authorization check."""
    allowed: bool
    reason: str
    action_kind: str
    action_target: str | None
    token_id: str | None
    caveat: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class RevocationRecord:
    """A durable revocation fact that can be shared between gates."""
    token_id: str
    reason: str | None
    ts: str

    def to_dict(self) -> dict:
        return asdict(self)


class DurableRevocationStore(Protocol):
    """Abstract revocation state used by local gates and sync feeds."""

    def is_revoked(self, token_id: str) -> bool:
        ...

    def revoke(self, token_id: str, reason: str | None, ts: str) -> None:
        ...

    def list_revoked(self, since: str | None) -> list[RevocationRecord]:
        ...

    def poll(self, since: str | None) -> tuple[list[RevocationRecord], str]:
        ...


class InMemoryRevocationStore:
    """In-process revocation store, optionally wrapping an existing set."""

    def __init__(self, revoked: set[str] | None = None) -> None:
        self._revoked = revoked if revoked is not None else set()
        self._records: dict[str, RevocationRecord] = {}

    def is_revoked(self, token_id: str) -> bool:
        return token_id in self._revoked

    def revoke(self, token_id: str, reason: str | None, ts: str) -> None:
        if token_id not in self._records:
            self._records[token_id] = RevocationRecord(token_id=token_id, reason=reason, ts=ts)
        self._revoked.add(token_id)

    def list_revoked(self, since: str | None) -> list[RevocationRecord]:
        records = list(self._records.values())
        if since is not None:
            records = [record for record in records if record.ts > since]
        return sorted(records, key=lambda record: (record.ts, record.token_id))

    def poll(self, since: str | None) -> tuple[list[RevocationRecord], str]:
        records = self.list_revoked(since)
        cursor = records[-1].ts if records else (since or "")
        return records, cursor


class FileBackedRevocationStore:
    """Append-only JSONL revocation store that survives process restarts."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._records: dict[str, RevocationRecord] = {}
        self._revoked: set[str] = set()
        self._load_from_disk()

    def is_revoked(self, token_id: str) -> bool:
        self._load_from_disk()
        return token_id in self._revoked

    def revoke(self, token_id: str, reason: str | None, ts: str) -> None:
        self._load_from_disk()
        if token_id in self._revoked:
            return
        record = RevocationRecord(token_id=token_id, reason=reason, ts=ts)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")
        self._records[token_id] = record
        self._revoked.add(token_id)

    def list_revoked(self, since: str | None) -> list[RevocationRecord]:
        self._load_from_disk()
        records = list(self._records.values())
        if since is not None:
            records = [record for record in records if record.ts > since]
        return sorted(records, key=lambda record: (record.ts, record.token_id))

    def poll(self, since: str | None) -> tuple[list[RevocationRecord], str]:
        records = self.list_revoked(since)
        cursor = records[-1].ts if records else (since or "")
        return records, cursor

    def _load_from_disk(self) -> None:
        if not self._path.exists():
            return
        records: dict[str, RevocationRecord] = {}
        revoked: set[str] = set()
        for line in self._path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            record = RevocationRecord(
                token_id=str(raw["token_id"]),
                reason=raw.get("reason"),
                ts=str(raw["ts"]),
            )
            if record.token_id not in records:
                records[record.token_id] = record
            revoked.add(record.token_id)
        self._records = records
        self._revoked = revoked


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _url_with_last_seen(url: str, since: str | None) -> str:
    if since is None:
        return url
    parsed = urlparse(url)
    params = parse_qs(parsed.query, keep_blank_values=True)
    params["last_seen_ts"] = [since]
    return urlunparse(parsed._replace(query=urlencode(params, doseq=True)))


def _fetch_text(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme == "file":
        return Path(unquote(parsed.path)).read_text(encoding="utf-8")
    with urlopen(url) as response:
        return response.read().decode("utf-8")


class RevocationFeed:
    """Cursor-based JSONL revocation feed importer."""

    def __init__(self, store: DurableRevocationStore) -> None:
        self._store = store
        self._cursor: str | None = None

    def sync(self, feed_url: str) -> int:
        text = _fetch_text(_url_with_last_seen(feed_url, self._cursor))
        imported = 0
        max_seen = self._cursor
        for line in text.splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            record = RevocationRecord(
                token_id=str(raw["token_id"]),
                reason=raw.get("reason"),
                ts=str(raw["ts"]),
            )
            if self._cursor is not None and record.ts <= self._cursor:
                continue
            if not self._store.is_revoked(record.token_id):
                self._store.revoke(record.token_id, record.reason, record.ts)
                imported += 1
            if max_seen is None or record.ts > max_seen:
                max_seen = record.ts
        self._cursor = max_seen
        return imported


def _canonical(token: CapabilityToken) -> bytes:
    payload = {
        "alg": token.alg,
        "token_id": token.token_id,
        "subject": token.subject,
        "adapter": token.adapter,
        "iss": token.iss,
        "aud": token.aud,
        "kid": token.kid,
        "allowed_actions": list(token.allowed_actions),
        "granted_capabilities": list(token.granted_capabilities),
        "target_ids": list(token.target_ids) if token.target_ids is not None else None,
        "caveats": list(token.caveats),
        "expires_at": token.expires_at,
        "parent_id": token.parent_id,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _legacy_canonical(token: CapabilityToken) -> bytes:
    payload = {
        "token_id": token.token_id,
        "subject": token.subject,
        "adapter": token.adapter,
        "allowed_actions": list(token.allowed_actions),
        "granted_capabilities": list(token.granted_capabilities),
        "target_ids": list(token.target_ids) if token.target_ids is not None else None,
        "caveats": list(token.caveats),
        "expires_at": token.expires_at,
        "parent_id": token.parent_id,
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sign(canonical: bytes, key: bytes) -> str:
    return hmac.new(key, canonical, hashlib.sha256).hexdigest()


def _sign_token(canonical: bytes, key: bytes, alg: SignatureAlgorithm) -> str:
    if alg == "HS256":
        return _sign(canonical, key)
    if alg == "EdDSA":
        return _vendored_ed25519.sign(canonical, key).hex()
    raise ValueError(f"unsupported capability signature algorithm: {alg}")


def ed25519_public_key_from_seed(seed: bytes) -> bytes:
    """Return the 32-byte Ed25519 public key for a 32-byte private seed."""
    return _vendored_ed25519.public_key_from_seed(seed)


def _b64url_decode(value: str) -> bytes:
    padded = value + "=" * (-len(value) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii"))


def _jwk_verifying_key(jwk: dict, alg: SignatureAlgorithm) -> bytes:
    if alg == "EdDSA":
        if jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519" or "x" not in jwk:
            raise ValueError("EdDSA JWKS keys must be OKP Ed25519 public keys")
        key = _b64url_decode(str(jwk["x"]))
        if len(key) != 32:
            raise ValueError("Ed25519 JWKS public key must be 32 bytes")
        return key
    if alg == "HS256":
        if jwk.get("kty") != "oct" or "k" not in jwk:
            raise ValueError("HS256 JWKS keys must be oct keys")
        return _b64url_decode(str(jwk["k"]))
    raise ValueError(f"unsupported capability signature algorithm: {alg}")


@dataclass(frozen=True)
class IssuerKey:
    alg: SignatureAlgorithm
    verifying_key: bytes
    removed_at: str | None = None


@dataclass
class IssuerConfig:
    issuer_jwks_url: str | None = None
    rotation_grace_seconds: int = 24 * 60 * 60


class IssuerRegistry:
    """In-memory trust registry mapping issuer/key-id pairs to verification keys."""

    def __init__(self, now: Callable[[], datetime] | None = None) -> None:
        self._keys: dict[tuple[str, str], IssuerKey] = {}
        self._issuers: dict[str, IssuerConfig] = {}
        self._now = now or (lambda: datetime.now(timezone.utc))

    def register_issuer(
        self,
        iss: str,
        kid: str,
        alg: SignatureAlgorithm,
        verifying_key: bytes,
        issuer_jwks_url: str | None = None,
        rotation_grace_seconds: int | None = None,
    ) -> None:
        if alg not in _ALGORITHMS:
            raise ValueError(f"unsupported capability signature algorithm: {alg}")
        config = self._issuers.get(iss, IssuerConfig())
        if issuer_jwks_url is not None:
            config.issuer_jwks_url = issuer_jwks_url
        if rotation_grace_seconds is not None:
            config.rotation_grace_seconds = rotation_grace_seconds
        self._issuers[iss] = config
        self._keys[(iss, kid)] = IssuerKey(alg=alg, verifying_key=bytes(verifying_key))

    def configure_issuer(
        self,
        iss: str,
        *,
        issuer_jwks_url: str | None = None,
        rotation_grace_seconds: int | None = None,
    ) -> None:
        config = self._issuers.get(iss, IssuerConfig())
        if issuer_jwks_url is not None:
            config.issuer_jwks_url = issuer_jwks_url
        if rotation_grace_seconds is not None:
            config.rotation_grace_seconds = rotation_grace_seconds
        self._issuers[iss] = config

    def lookup(self, iss: str, kid: str) -> tuple[SignatureAlgorithm, bytes] | None:
        found, _reason = self.lookup_status(iss, kid)
        return found

    def lookup_status(self, iss: str, kid: str) -> tuple[tuple[SignatureAlgorithm, bytes] | None, str]:
        found = self._keys.get((iss, kid))
        if found is None:
            return None, "unknown key id"
        if found.removed_at is not None:
            config = self._issuers.get(iss, IssuerConfig())
            removed_at = _parse_iso_utc(found.removed_at)
            if self._now().astimezone(timezone.utc) > removed_at + timedelta(seconds=config.rotation_grace_seconds):
                return None, "key rotated out"
        return (found.alg, found.verifying_key), "ok"

    def has_issuer(self, iss: str) -> bool:
        return iss in self._issuers

    def refresh_keys(self, iss: str) -> None:
        config = self._issuers.get(iss)
        if config is None:
            raise ValueError(f"unknown issuer: {iss}")
        if config.issuer_jwks_url is None:
            raise ValueError(f"issuer has no jwks url: {iss}")

        raw = json.loads(_fetch_text(config.issuer_jwks_url))
        keys = raw.get("keys")
        if not isinstance(keys, list):
            raise ValueError("jwks document must contain a keys list")

        now = self._now().astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        current_kids: set[str] = set()
        for jwk in keys:
            if not isinstance(jwk, dict):
                continue
            kid = str(jwk["kid"])
            alg = str(jwk.get("alg") or "EdDSA")
            if alg not in _ALGORITHMS:
                raise ValueError(f"unsupported capability signature algorithm: {alg}")
            verifying_key = _jwk_verifying_key(jwk, alg)  # type: ignore[arg-type]
            self._keys[(iss, kid)] = IssuerKey(alg=alg, verifying_key=verifying_key)
            current_kids.add(kid)

        for key_iss, kid in list(self._keys):
            if key_iss != iss or kid in current_kids:
                continue
            found = self._keys[(key_iss, kid)]
            if found.removed_at is None:
                self._keys[(key_iss, kid)] = replace(found, removed_at=now)


def _action_tags(action_def: "ActionDefinition | None") -> set[str]:
    if action_def is None:
        return set()
    raw = action_def.metadata.get("tags") if action_def.metadata else None
    if not raw:
        return set()
    return set(raw)


def _required_capabilities(action_def: "ActionDefinition | None") -> set[str]:
    if action_def is None:
        return set()
    return set(action_def.required_capabilities or [])


def _parse_iso_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include timezone")
    return parsed.astimezone(timezone.utc)


class CapabilityGate:
    """
    Validates actions against issued tokens before they reach an adapter.

    All-or-nothing semantics: a plan is denied if any of its actions
    fails authorization. Partial commits are forbidden — they create
    confusing audit traces and weak demos.
    """

    def __init__(
        self,
        signing_key: bytes | None = None,
        issuer_registry: IssuerRegistry | None = None,
        audience: str | Iterable[str] | None = None,
        revocation_store: DurableRevocationStore | None = None,
    ) -> None:
        self._key = signing_key or secrets.token_bytes(32)
        self._issuer_registry = issuer_registry
        if audience is None:
            self._audiences: set[str] = set()
        elif isinstance(audience, str):
            self._audiences = {audience}
        else:
            self._audiences = set(audience)
        self._tokens: dict[str, CapabilityToken] = {}
        self._revoked: set[str] = set()
        self._revocation_store = revocation_store

    # --- issuance ---

    def issue(
        self,
        *,
        subject: str,
        adapter: str = "*",
        allowed_actions: Iterable[str] = ("*",),
        granted_capabilities: Iterable[str] = (),
        target_ids: Iterable[str] | None = None,
        caveats: Iterable[str] = (),
        ttl_seconds: int = 3600,
        expires_at: str | None = None,
        parent_id: str | None = None,
        token_id: str | None = None,
        alg: SignatureAlgorithm = "HS256",
        iss: str | None = None,
        aud: str | None = None,
        kid: str | None = None,
        signing_key: bytes | None = None,
    ) -> CapabilityToken:
        """Mint a fresh token. Default TTL 1 hour."""
        if alg not in _ALGORITHMS:
            raise ValueError(f"unsupported capability signature algorithm: {alg}")
        if expires_at is None:
            expires_at = (
                datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
            ).strftime("%Y-%m-%dT%H:%M:%SZ")

        targets = tuple(target_ids) if target_ids is not None else None
        token_id = token_id or f"cap_{uuid.uuid4().hex[:16]}"

        unsigned = CapabilityToken(
            token_id=token_id,
            subject=subject,
            adapter=adapter,
            allowed_actions=tuple(allowed_actions),
            granted_capabilities=tuple(granted_capabilities),
            target_ids=targets,
            caveats=tuple(caveats),
            expires_at=expires_at,
            parent_id=parent_id,
            signature="",
            alg=alg,
            iss=iss,
            aud=aud,
            kid=kid,
        )
        signature = _sign_token(_canonical(unsigned), signing_key or self._key, alg)
        token = replace(unsigned, signature=signature)
        self._tokens[token_id] = token
        return token

    def attenuate(
        self,
        parent_id: str,
        *,
        allowed_actions: Iterable[str] | None = None,
        granted_capabilities: Iterable[str] | None = None,
        target_ids: Iterable[str] | None = None,
        add_caveats: Iterable[str] = (),
        ttl_seconds: int | None = None,
    ) -> CapabilityToken:
        """
        Narrow a parent token. Cannot expand: any field given here must be
        a subset (for allowlists) or a superset (for caveats) of the parent.
        """
        parent = self._tokens.get(parent_id)
        if parent is None:
            raise ValueError(f"unknown parent token: {parent_id}")
        if self._is_revoked(parent.token_id):
            raise ValueError(f"parent token revoked: {parent_id}")

        # Narrow allowed_actions
        if allowed_actions is not None:
            req = set(allowed_actions)
            if "*" not in parent.allowed_actions:
                if not req.issubset(set(parent.allowed_actions)):
                    raise ValueError(
                        f"attenuation cannot expand allowed_actions; parent={list(parent.allowed_actions)} child={sorted(req)}"
                    )
            new_actions = tuple(sorted(req))
        else:
            new_actions = parent.allowed_actions

        # Narrow granted capabilities.
        if granted_capabilities is not None:
            req_grants = set(granted_capabilities)
            parent_grants = set(parent.granted_capabilities) | set(parent.allowed_actions)
            if "*" not in parent.allowed_actions and not req_grants.issubset(parent_grants):
                raise ValueError("attenuation cannot expand granted_capabilities")
            new_grants = tuple(sorted(req_grants))
        else:
            new_grants = parent.granted_capabilities

        # Narrow targets
        if target_ids is not None:
            req_targets = tuple(target_ids)
            if parent.target_ids is not None:
                if not set(req_targets).issubset(set(parent.target_ids)):
                    raise ValueError("attenuation cannot expand target_ids")
            new_targets: tuple[str, ...] | None = req_targets
        else:
            new_targets = parent.target_ids

        new_caveats = tuple(parent.caveats) + tuple(add_caveats)

        # Narrow expiry
        if ttl_seconds is not None:
            child_expiry = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
            parent_expiry = _parse_iso_utc(parent.expires_at)
            if child_expiry > parent_expiry:
                child_expiry = parent_expiry
            new_expires = child_expiry.strftime("%Y-%m-%dT%H:%M:%SZ")
        else:
            new_expires = parent.expires_at

        return self.issue(
            subject=parent.subject,
            adapter=parent.adapter,
            allowed_actions=new_actions,
            granted_capabilities=new_grants,
            target_ids=new_targets,
            caveats=new_caveats,
            expires_at=new_expires,
            parent_id=parent.token_id,
            alg=parent.alg,
            iss=parent.iss,
            aud=parent.aud,
            kid=parent.kid,
        )

    def revoke(self, token_id: str, reason: str | None = None, ts: str | None = None) -> None:
        if self._revocation_store is None:
            self._revoked.add(token_id)
            return
        self._revocation_store.revoke(token_id, reason, ts or _utc_now())

    def get(self, token_id: str) -> CapabilityToken | None:
        return self._tokens.get(token_id)

    # --- authorization ---

    def authorize_action(
        self,
        action: Action,
        adapter_name: str,
        action_def: "ActionDefinition | None",
        capability_id: str | None,
    ) -> Decision:
        if not capability_id:
            return Decision(False, "no capability presented", action.kind, action.target_id, None)

        token = self._tokens.get(capability_id)
        if token is None:
            return Decision(False, "unknown capability", action.kind, action.target_id, capability_id)

        if self._is_revoked(token.token_id) or self._is_ancestor_revoked(token):
            return Decision(False, "capability revoked", action.kind, action.target_id, capability_id)

        aud_decision = self._check_audience(token, action, adapter_name, capability_id)
        if aud_decision is not None:
            return aud_decision

        key_result = self._verification_key(token)
        if key_result[0] is None:
            return Decision(False, key_result[1], action.kind, action.target_id, capability_id)
        key_alg, verifying_key = key_result[0]
        if key_alg != token.alg:
            return Decision(
                False,
                f"issuer key algorithm '{key_alg}' does not match token alg '{token.alg}'",
                action.kind, action.target_id, capability_id,
            )
        if not self._verify_signature(token, verifying_key):
            return Decision(False, "capability signature invalid", action.kind, action.target_id, capability_id)

        try:
            expires = _parse_iso_utc(token.expires_at)
        except ValueError:
            return Decision(False, "capability expiry malformed", action.kind, action.target_id, capability_id)
        if datetime.now(timezone.utc) > expires:
            return Decision(False, f"capability expired at {token.expires_at}", action.kind, action.target_id, capability_id)

        if token.adapter != "*" and token.adapter != adapter_name:
            return Decision(
                False,
                f"adapter '{adapter_name}' not permitted (token allows '{token.adapter}')",
                action.kind, action.target_id, capability_id,
            )

        if "*" not in token.allowed_actions and action.kind not in token.allowed_actions:
            return Decision(
                False,
                f"action kind '{action.kind}' not in allowed_actions {list(token.allowed_actions)}",
                action.kind, action.target_id, capability_id,
            )

        required = _required_capabilities(action_def)
        if required:
            grants = set(token.granted_capabilities) | set(token.allowed_actions)
            missing = sorted(required - grants)
            if missing:
                return Decision(
                    False,
                    f"missing required_capabilities {missing}",
                    action.kind, action.target_id, capability_id,
                )

        if token.target_ids is not None:
            if action.target_id is None:
                return Decision(
                    False,
                    "targetless action not permitted by target-scoped capability",
                    action.kind, action.target_id, capability_id,
                )
            if action.target_id not in token.target_ids:
                return Decision(
                    False,
                    f"target '{action.target_id}' not in capability target_ids",
                    action.kind, action.target_id, capability_id,
                )

        for caveat in token.caveats:
            violation = self._check_caveat(caveat, action, action_def)
            if violation:
                return Decision(False, violation, action.kind, action.target_id, capability_id, caveat=caveat)

        return Decision(True, "ok", action.kind, action.target_id, capability_id)

    def authorize_plan(
        self,
        actions: list[Action],
        adapter_name: str,
        registry: "ActionRegistry | None",
    ) -> tuple[bool, list[Decision]]:
        """All-or-nothing authorization for a plan's worth of actions."""
        decisions: list[Decision] = []

        # Plan-level caveat: max_actions
        # Group by capability_id and enforce the smallest max_actions across them.
        per_token_counts: dict[str, int] = {}

        for action in actions:
            cap_id = action.capability_id
            action_def = registry.get(action.kind) if registry is not None else None
            decision = self.authorize_action(action, adapter_name, action_def, cap_id)
            decisions.append(decision)
            if cap_id:
                per_token_counts[cap_id] = per_token_counts.get(cap_id, 0) + 1

        # Apply max_actions caveat per token
        for cap_id, count in per_token_counts.items():
            token = self._tokens.get(cap_id)
            if token is None:
                continue
            for caveat in token.caveats:
                if caveat.startswith("max_actions:"):
                    try:
                        limit = int(caveat.split(":", 1)[1])
                    except ValueError:
                        decisions = self._deny_token_decisions(
                            decisions,
                            cap_id,
                            f"malformed caveat '{caveat}'",
                            caveat,
                        )
                        continue
                    if limit < 0:
                        decisions = self._deny_token_decisions(
                            decisions,
                            cap_id,
                            f"malformed caveat '{caveat}'",
                            caveat,
                        )
                        continue
                    if count > limit:
                        decisions = self._deny_token_decisions(
                            decisions,
                            cap_id,
                            f"caveat '{caveat}' exceeded ({count} > {limit})",
                            caveat,
                        )

        allowed = all(d.allowed for d in decisions)
        return allowed, decisions

    # --- internals ---

    def _check_audience(
        self,
        token: CapabilityToken,
        action: Action,
        adapter_name: str,
        capability_id: str,
    ) -> Decision | None:
        if token.aud is None:
            return None
        allowed = {adapter_name, *self._audiences}
        if token.aud in allowed:
            return None
        return Decision(
            False,
            f"audience '{token.aud}' not accepted by gate",
            action.kind,
            action.target_id,
            capability_id,
        )

    def _verification_key(
        self,
        token: CapabilityToken,
    ) -> tuple[tuple[SignatureAlgorithm, bytes] | None, str]:
        if token.iss is not None:
            if self._issuer_registry is None or not self._issuer_registry.has_issuer(token.iss):
                return None, "unknown issuer"
            if token.kid is None:
                return None, "unknown key id"
            found, reason = self._issuer_registry.lookup_status(token.iss, token.kid)
            if found is None:
                return None, reason
            return found, "ok"

        if token.alg == "EdDSA":
            try:
                return ("EdDSA", ed25519_public_key_from_seed(self._key)), "ok"
            except ValueError:
                return None, "capability signature invalid"
        return ("HS256", self._key), "ok"

    def _verify_signature(self, token: CapabilityToken, verifying_key: bytes) -> bool:
        unsigned = replace(token, signature="")
        canonical = _canonical(unsigned)
        if token.alg == "HS256":
            expected = _sign(canonical, verifying_key)
            if hmac.compare_digest(expected, token.signature):
                return True
            if token.iss is None and token.aud is None and token.kid is None:
                legacy_expected = _sign(_legacy_canonical(unsigned), verifying_key)
                return hmac.compare_digest(legacy_expected, token.signature)
            return False
        if token.alg == "EdDSA":
            try:
                signature = bytes.fromhex(token.signature)
            except ValueError:
                return False
            return _vendored_ed25519.verify(signature, canonical, verifying_key)
        return False

    def _is_ancestor_revoked(self, token: CapabilityToken) -> bool:
        cursor: CapabilityToken | None = token
        seen: set[str] = set()
        while cursor is not None and cursor.parent_id is not None:
            if cursor.token_id in seen:
                return False
            seen.add(cursor.token_id)
            if self._is_revoked(cursor.parent_id):
                return True
            cursor = self._tokens.get(cursor.parent_id)
        return False

    def _is_revoked(self, token_id: str) -> bool:
        if self._revocation_store is not None:
            return self._revocation_store.is_revoked(token_id)
        return token_id in self._revoked

    def _check_caveat(
        self,
        caveat: str,
        action: Action,
        action_def: "ActionDefinition | None",
    ) -> str | None:
        if caveat == "no_irreversible":
            if action_def is not None and action_def.reversible is False:
                return "caveat 'no_irreversible' denies action with reversible=False"
            if TAG_IRREVERSIBLE in _action_tags(action_def):
                return "caveat 'no_irreversible' denies action tagged irreversible"
            return None

        if caveat == "no_sensitive_export":
            if action.params.get("contains_export") or action.params.get("sensitive"):
                return "caveat 'no_sensitive_export' denies action with sensitive payload"
            if TAG_SENSITIVE_DATA in _action_tags(action_def):
                return "caveat 'no_sensitive_export' denies action tagged sensitive_data"
            return None

        if caveat == "no_external_communication":
            if TAG_EXTERNAL_COMMUNICATION in _action_tags(action_def):
                return "caveat 'no_external_communication' denies action tagged external_communication"
            return None

        if caveat == "no_schedule_change":
            if TAG_SCHEDULE_CHANGE in _action_tags(action_def):
                return "caveat 'no_schedule_change' denies action tagged schedule_change"
            return None

        if caveat == "no_financial":
            if TAG_FINANCIAL in _action_tags(action_def):
                return "caveat 'no_financial' denies action tagged financial"
            return None

        if caveat.startswith("deny_action:"):
            kind = caveat.split(":", 1)[1]
            if action.kind == kind:
                return f"caveat '{caveat}' denies action kind '{kind}'"
            return None

        if caveat.startswith("deny_tag:"):
            tag = caveat.split(":", 1)[1]
            if tag in _action_tags(action_def):
                return f"caveat '{caveat}' denies action tagged '{tag}'"
            return None

        if caveat.startswith("require_param:"):
            # require_param:identity_verified=true
            spec = caveat.split(":", 1)[1]
            if "=" not in spec:
                return f"malformed caveat '{caveat}'"
            key, expected = spec.split("=", 1)
            actual = action.params.get(key)
            if str(actual).lower() != expected.lower():
                return f"caveat '{caveat}' requires {key}={expected} (got {actual!r})"
            return None

        if caveat.startswith("expires:"):
            raw_expires = caveat.split(":", 1)[1]
            try:
                caveat_expires = _parse_iso_utc(raw_expires)
            except ValueError:
                return f"malformed caveat '{caveat}'"
            if datetime.now(timezone.utc) > caveat_expires:
                return f"caveat '{caveat}' expired at {raw_expires}"
            return None

        if caveat.startswith("max_actions:"):
            try:
                limit = int(caveat.split(":", 1)[1])
            except ValueError:
                return f"malformed caveat '{caveat}'"
            if limit < 0:
                return f"malformed caveat '{caveat}'"
            if limit == 0:
                return "caveat 'max_actions:0' denies all actions"
            return None  # handled at plan level

        if caveat.startswith("target_node:"):
            expected = caveat.split(":", 1)[1]
            if not expected:
                return f"malformed caveat '{caveat}'"
            actual = action.params.get("target_node")
            if action.kind == "cross_node:delegate":
                actual = actual or action.target_id
            if actual != expected:
                return f"caveat '{caveat}' requires target_node={expected} (got {actual!r})"
            return None

        # Unknown caveat: fail-safe deny
        return f"unknown caveat '{caveat}' (fail-safe deny)"

    def _deny_token_decisions(
        self,
        decisions: list[Decision],
        cap_id: str,
        reason: str,
        caveat: str,
    ) -> list[Decision]:
        new_decisions: list[Decision] = []
        for decision in decisions:
            if decision.token_id == cap_id and decision.allowed:
                new_decisions.append(Decision(
                    False,
                    reason,
                    decision.action_kind,
                    decision.action_target,
                    cap_id,
                    caveat=caveat,
                ))
            else:
                new_decisions.append(decision)
        return new_decisions
