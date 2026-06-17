"""
Signed agent identity: stable agent identity, keys, trust domains, and rotation.

Provides a self-contained module for creating, verifying, and rotating
agent identities with Ed25519 signing, trust domain scoping, and
deterministic state transitions suitable for later inspection/replay.
"""

from __future__ import annotations

import json
import secrets
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab import _vendored_ed25519

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_TRUST_DOMAIN = "local"
KEY_ROTATION_GRACE_SECONDS = 86400  # 24 hours

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SignedIdentityError(Exception):
    """Base exception for signed identity errors."""
    pass


class UnknownAgentError(SignedIdentityError):
    """Raised when an agent ID is not found."""
    pass


class DuplicateAgentError(SignedIdentityError):
    """Raised when attempting to create an agent that already exists."""
    pass


class SignatureVerificationError(SignedIdentityError):
    """Raised when signature verification fails."""
    pass


class TrustDomainError(SignedIdentityError):
    """Raised on trust domain mismatch."""
    pass


class KeyRotationError(SignedIdentityError):
    """Raised when key rotation is invalid."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _generate_seed() -> bytes:
    return secrets.token_bytes(32)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class KeyMaterial:
    """Ed25519 key pair material for an agent."""
    public_key: bytes
    private_key: bytes  # seed (32 bytes)

    def to_dict(self) -> Dict[str, str]:
        return {
            "public_key": self.public_key.hex(),
            "private_key": self.private_key.hex(),
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "KeyMaterial":
        return cls(
            public_key=bytes.fromhex(str(raw["public_key"])),
            private_key=bytes.fromhex(str(raw["private_key"])),
        )

    @classmethod
    def generate(cls) -> "KeyMaterial":
        seed = _generate_seed()
        public_key = _vendored_ed25519.public_key_from_seed(seed)
        return cls(public_key=public_key, private_key=seed)


@dataclass(frozen=True)
class KeyRotationEvent:
    """Record of a key rotation."""
    old_public_key: bytes
    new_public_key: bytes
    rotated_at: str
    valid_until: str  # grace period end

    def to_dict(self) -> Dict[str, str]:
        return {
            "old_public_key": self.old_public_key.hex(),
            "new_public_key": self.new_public_key.hex(),
            "rotated_at": self.rotated_at,
            "valid_until": self.valid_until,
        }

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "KeyRotationEvent":
        return cls(
            old_public_key=bytes.fromhex(str(raw["old_public_key"])),
            new_public_key=bytes.fromhex(str(raw["new_public_key"])),
            rotated_at=str(raw["rotated_at"]),
            valid_until=str(raw["valid_until"]),
        )


@dataclass(frozen=True)
class SignedIdentity:
    """A stable agent identity with Ed25519 keys and trust domain."""
    agent_id: str
    display_name: str
    trust_domain: str
    key_material: KeyMaterial
    key_history: List[KeyRotationEvent] = field(default_factory=list)
    created_at: str = field(default_factory=_utc_now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def sign(self, payload: Any) -> str:
        """Sign a payload with the current private key.

        Returns hex-encoded signature.
        """
        return _vendored_ed25519.sign(
            _canonical_json(payload), self.key_material.private_key
        ).hex()

    def verify(self, payload: Any, signature_hex: str) -> bool:
        """Verify a signature against the current public key.

        Also checks all historical keys within their validity windows.
        """
        signature = bytes.fromhex(signature_hex)
        message = _canonical_json(payload)
        # Check current key
        if _vendored_ed25519.verify(signature, message, self.key_material.public_key):
            return True
        # Check historical keys within grace period
        now = _utc_now()
        for event in self.key_history:
            if event.valid_until >= now:
                if _vendored_ed25519.verify(signature, message, event.old_public_key):
                    return True
        return False

    def to_dict(self, include_private: bool = False) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "agent_id": self.agent_id,
            "display_name": self.display_name,
            "trust_domain": self.trust_domain,
            "public_key": self.key_material.public_key.hex(),
            "key_history": [e.to_dict() for e in self.key_history],
            "created_at": self.created_at,
            "metadata": dict(self.metadata),
        }
        if include_private:
            result["private_key"] = self.key_material.private_key.hex()
        return result

    def public_dict(self) -> Dict[str, Any]:
        return self.to_dict(include_private=False)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "SignedIdentity":
        key_material = KeyMaterial(
            public_key=bytes.fromhex(str(raw["public_key"])),
            private_key=bytes.fromhex(str(raw.get("private_key", ""))),
        )
        return cls(
            agent_id=str(raw["agent_id"]),
            display_name=str(raw.get("display_name", raw["agent_id"])),
            trust_domain=str(raw.get("trust_domain", DEFAULT_TRUST_DOMAIN)),
            key_material=key_material,
            key_history=[KeyRotationEvent.from_dict(e) for e in raw.get("key_history", [])],
            created_at=str(raw.get("created_at", _utc_now())),
            metadata=dict(raw.get("metadata", {})),
        )


# ---------------------------------------------------------------------------
# Identity Store
# ---------------------------------------------------------------------------


class SignedIdentityStore:
    """In-memory store for signed agent identities with JSONL persistence."""

    def __init__(self, db_path: Optional[str] = None) -> None:
        self._db_path = db_path
        self._identities: Dict[str, SignedIdentity] = {}
        self._audit_log: List[Dict[str, Any]] = []
        if db_path:
            self._load()

    # ---- CRUD ----

    def create_identity(
        self,
        agent_id: str,
        display_name: str,
        trust_domain: str = DEFAULT_TRUST_DOMAIN,
        metadata: Optional[Dict[str, Any]] = None,
        seed: Optional[bytes] = None,
    ) -> SignedIdentity:
        """Create a new signed identity.

        Raises DuplicateAgentError if agent_id already exists.
        """
        if agent_id in self._identities:
            raise DuplicateAgentError(f"Agent '{agent_id}' already exists")
        if not agent_id:
            raise ValueError("agent_id must be non-empty")
        if not display_name:
            raise ValueError("display_name must be non-empty")
        if not trust_domain:
            raise ValueError("trust_domain must be non-empty")

        if seed:
            if len(seed) != 32:
                raise ValueError("seed must be 32 bytes")
            public_key = _vendored_ed25519.public_key_from_seed(seed)
            key_material = KeyMaterial(public_key=public_key, private_key=seed)
        else:
            key_material = KeyMaterial.generate()

        identity = SignedIdentity(
            agent_id=agent_id,
            display_name=display_name,
            trust_domain=trust_domain,
            key_material=key_material,
            metadata=metadata or {},
        )
        self._identities[agent_id] = identity
        self._audit("create", agent_id, {"trust_domain": trust_domain})
        self._persist()
        return identity

    def lookup(self, agent_id: str) -> Optional[SignedIdentity]:
        """Look up an identity by agent_id."""
        return self._identities.get(agent_id)

    def get(self, agent_id: str) -> SignedIdentity:
        """Get an identity, raising UnknownAgentError if not found."""
        identity = self.lookup(agent_id)
        if identity is None:
            raise UnknownAgentError(f"Unknown agent: {agent_id}")
        return identity

    def list_identities(self) -> List[SignedIdentity]:
        """List all identities sorted by agent_id."""
        return [self._identities[k] for k in sorted(self._identities)]

    def delete_identity(self, agent_id: str) -> None:
        """Delete an identity. Raises UnknownAgentError if not found."""
        if agent_id not in self._identities:
            raise UnknownAgentError(f"Unknown agent: {agent_id}")
        del self._identities[agent_id]
        self._audit("delete", agent_id, {})
        self._persist()

    # ---- Key rotation ----

    def rotate_key(
        self,
        agent_id: str,
        new_seed: Optional[bytes] = None,
        rotated_at: Optional[str] = None,
    ) -> SignedIdentity:
        """Rotate the key pair for an agent.

        The old key remains valid for KEY_ROTATION_GRACE_SECONDS.
        Raises UnknownAgentError if agent_id not found.
        """
        identity = self.get(agent_id)
        ts = rotated_at or _utc_now()

        # Compute valid_until for the old key
        from datetime import timedelta
        try:
            parsed = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        except ValueError:
            parsed = datetime.now(timezone.utc)
        valid_until = (parsed + timedelta(seconds=KEY_ROTATION_GRACE_SECONDS)).strftime("%Y-%m-%dT%H:%M:%SZ")

        # Generate new key material
        if new_seed:
            if len(new_seed) != 32:
                raise KeyRotationError("new_seed must be 32 bytes")
            new_public = _vendored_ed25519.public_key_from_seed(new_seed)
            new_key = KeyMaterial(public_key=new_public, private_key=new_seed)
        else:
            new_key = KeyMaterial.generate()

        # Record rotation event
        rotation = KeyRotationEvent(
            old_public_key=identity.key_material.public_key,
            new_public_key=new_key.public_key,
            rotated_at=ts,
            valid_until=valid_until,
        )

        updated = replace(
            identity,
            key_material=new_key,
            key_history=list(identity.key_history) + [rotation],
        )
        self._identities[agent_id] = updated
        self._audit("rotate_key", agent_id, {"rotated_at": ts})
        self._persist()
        return updated

    # ---- Signing and verification ----

    def sign(self, agent_id: str, payload: Any) -> str:
        """Sign a payload with the agent's current key.

        Raises UnknownAgentError if agent_id not found.
        """
        identity = self.get(agent_id)
        return identity.sign(payload)

    def verify(self, agent_id: str, payload: Any, signature_hex: str) -> bool:
        """Verify a signature for an agent.

        Checks current key and historical keys within grace period.
        Returns False if agent_id is unknown.
        """
        identity = self.lookup(agent_id)
        if identity is None:
            return False
        return identity.verify(payload, signature_hex)

    # ---- Trust domain ----

    def list_by_trust_domain(self, trust_domain: str) -> List[SignedIdentity]:
        """List all identities in a given trust domain."""
        return [
            identity
            for identity in self._identities.values()
            if identity.trust_domain == trust_domain
        ]

    def verify_trust_domain(self, agent_id: str, expected_domain: str) -> bool:
        """Check if an agent belongs to the expected trust domain."""
        identity = self.lookup(agent_id)
        if identity is None:
            return False
        return identity.trust_domain == expected_domain

    # ---- Audit ----

    def audit_log(self) -> List[Dict[str, Any]]:
        """Return the audit log."""
        return list(self._audit_log)

    # ---- Internal ----

    def _audit(self, action: str, agent_id: str, details: Dict[str, Any]) -> None:
        self._audit_log.append({
            "action": action,
            "agent_id": agent_id,
            "timestamp": _utc_now(),
            **details,
        })

    def _persist(self) -> None:
        if not self._db_path:
            return
        import pathlib
        path = pathlib.Path(self._db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for identity in self._identities.values():
                f.write(json.dumps(identity.to_dict(include_private=True), sort_keys=True) + "\n")

    def _load(self) -> None:
        if not self._db_path:
            return
        import pathlib
        path = pathlib.Path(self._db_path)
        if not path.exists():
            return
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                identity = SignedIdentity.from_dict(raw)
                self._identities[identity.agent_id] = identity
