"""
Public-key capability tokens with issuer, audience, expiry, caveats, parent,
nonce, invocation binding, and signature verification.

This module provides a self-contained capability token implementation that
supports both HMAC (HS256) and EdDSA signatures, issuer/audience validation,
caveat-based attenuation, and revocation checking.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import uuid
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Iterable, Literal, Optional

from agent_environment_lab import _vendored_ed25519

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SignatureAlgorithm = Literal["HS256", "EdDSA"]
_VALID_ALGORITHMS = frozenset({"HS256", "EdDSA"})

DEFAULT_TTL_SECONDS = 3600  # 1 hour

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CapabilityTokenError(Exception):
    """Base exception for capability token errors."""
    pass


class UnknownAlgorithmError(CapabilityTokenError):
    """Raised when an unsupported signature algorithm is used."""

    def __init__(self, alg: str) -> None:
        self.alg = alg
        super().__init__(f"Unsupported signature algorithm: {alg!r}")


class SignatureVerificationError(CapabilityTokenError):
    """Raised when signature verification fails."""
    pass


class TokenExpiredError(CapabilityTokenError):
    """Raised when a token has expired."""
    pass


class TokenRevokedError(CapabilityTokenError):
    """Raised when a token has been revoked."""
    pass


class CaveatViolationError(CapabilityTokenError):
    """Raised when a caveat check fails."""
    pass


class IssuerNotTrustedError(CapabilityTokenError):
    """Raised when the issuer is not in the trusted registry."""
    pass


class AudienceMismatchError(CapabilityTokenError):
    """Raised when the token audience does not match the expected audience."""
    pass


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _generate_id() -> str:
    return f"ct_{uuid.uuid4().hex[:16]}"


def _generate_nonce() -> str:
    return secrets.token_hex(16)


def _parse_iso_utc(value: str) -> datetime:
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must include timezone")
    return parsed.astimezone(timezone.utc)


def _canonical_json(data: dict[str, Any]) -> bytes:
    """Deterministic canonical JSON encoding for signing."""
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")


# ---------------------------------------------------------------------------
# CapabilityToken dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CapabilityToken:
    """
    A signed, attenuable, revocable capability token with public-key support.

    Fields:
        token_id: Unique identifier for this token.
        issuer: The entity that issued the token (ai:// reference or string).
        subject: The entity that holds the token.
        audience: The intended recipient/verifier of the token.
        expiry: ISO 8601 timestamp when the token expires.
        caveats: List of caveat strings that narrow the token's scope.
        parent_id: Optional parent token ID for attenuation chains.
        nonce: Unique nonce to prevent replay.
        invocation_binding: Optional binding to a specific invocation context.
        allowed_actions: Tuple of allowed action kinds ('*' for all).
        granted_capabilities: Tuple of granted capability names.
        target_ids: Optional tuple of target IDs the token applies to.
        adapter: The adapter scope this token applies to.
        alg: Signature algorithm ('HS256' or 'EdDSA').
        kid: Key ID for issuer key lookup.
        signature: The cryptographic signature.
        created_at: ISO 8601 timestamp when the token was created.
    """
    token_id: str
    issuer: str
    subject: str
    audience: str
    expiry: str
    caveats: tuple[str, ...] = field(default_factory=tuple)
    parent_id: str | None = None
    nonce: str = ""
    invocation_binding: str | None = None
    allowed_actions: tuple[str, ...] = ("*",)
    granted_capabilities: tuple[str, ...] = field(default_factory=tuple)
    target_ids: tuple[str, ...] | None = None
    adapter: str = "*"
    alg: SignatureAlgorithm = "HS256"
    kid: str | None = None
    signature: str = ""
    created_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable dict."""
        return {
            "token_id": self.token_id,
            "issuer": self.issuer,
            "subject": self.subject,
            "audience": self.audience,
            "expiry": self.expiry,
            "caveats": list(self.caveats),
            "parent_id": self.parent_id,
            "nonce": self.nonce,
            "invocation_binding": self.invocation_binding,
            "allowed_actions": list(self.allowed_actions),
            "granted_capabilities": list(self.granted_capabilities),
            "target_ids": list(self.target_ids) if self.target_ids is not None else None,
            "adapter": self.adapter,
            "alg": self.alg,
            "kid": self.kid,
            "signature": self.signature,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CapabilityToken:
        """Deserialize from a dict (as produced by to_dict)."""
        return cls(
            token_id=str(data.get("token_id", "")),
            issuer=str(data.get("issuer", "")),
            subject=str(data.get("subject", "")),
            audience=str(data.get("audience", "")),
            expiry=str(data.get("expiry", "")),
            caveats=tuple(data.get("caveats", [])),
            parent_id=data.get("parent_id"),
            nonce=str(data.get("nonce", "")),
            invocation_binding=data.get("invocation_binding"),
            allowed_actions=tuple(data.get("allowed_actions", ("*",))),
            granted_capabilities=tuple(data.get("granted_capabilities", [])),
            target_ids=tuple(data["target_ids"]) if data.get("target_ids") is not None else None,
            adapter=str(data.get("adapter", "*")),
            alg=str(data.get("alg", "HS256")),  # type: ignore[assignment]
            kid=data.get("kid"),
            signature=str(data.get("signature", "")),
            created_at=str(data.get("created_at", "")),
        )


# ---------------------------------------------------------------------------
# Signing payload
# ---------------------------------------------------------------------------


def _signing_payload(token: CapabilityToken) -> dict[str, Any]:
    """Return the canonical payload for signing (excluding signature)."""
    return {
        "token_id": token.token_id,
        "issuer": token.issuer,
        "subject": token.subject,
        "audience": token.audience,
        "expiry": token.expiry,
        "caveats": list(token.caveats),
        "parent_id": token.parent_id,
        "nonce": token.nonce,
        "invocation_binding": token.invocation_binding,
        "allowed_actions": list(token.allowed_actions),
        "granted_capabilities": list(token.granted_capabilities),
        "target_ids": list(token.target_ids) if token.target_ids is not None else None,
        "adapter": token.adapter,
        "alg": token.alg,
        "kid": token.kid,
        "created_at": token.created_at,
    }


# ---------------------------------------------------------------------------
# Signing and verification
# ---------------------------------------------------------------------------


def sign_token(token: CapabilityToken, key: bytes) -> CapabilityToken:
    """Sign a token with the given key.

    For HS256, key is the HMAC secret.
    For EdDSA, key is the 32-byte private seed.

    Returns a new token with the signature field set.
    """
    if token.alg not in _VALID_ALGORITHMS:
        raise UnknownAlgorithmError(token.alg)

    payload = _signing_payload(token)
    canonical = _canonical_json(payload)

    if token.alg == "HS256":
        signature = hmac.new(key, canonical, hashlib.sha256).hexdigest()
    elif token.alg == "EdDSA":
        signature = _vendored_ed25519.sign(canonical, key).hex()
    else:
        raise UnknownAlgorithmError(token.alg)

    return replace(token, signature=signature)


def verify_token(token: CapabilityToken, key: bytes) -> bool:
    """Verify the signature of a token.

    For HS256, key is the HMAC secret.
    For EdDSA, key is the 32-byte public key.

    Returns True if the signature is valid, False otherwise.
    """
    if not token.signature:
        return False
    if token.alg not in _VALID_ALGORITHMS:
        return False

    payload = _signing_payload(token)
    canonical = _canonical_json(payload)

    if token.alg == "HS256":
        expected = hmac.new(key, canonical, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, token.signature)
    elif token.alg == "EdDSA":
        try:
            signature_bytes = bytes.fromhex(token.signature)
        except ValueError:
            return False
        return _vendored_ed25519.verify(signature_bytes, canonical, key)
    else:
        return False


# ---------------------------------------------------------------------------
# Token creation
# ---------------------------------------------------------------------------


def create_token(
    issuer: str,
    subject: str,
    audience: str,
    *,
    allowed_actions: Iterable[str] = ("*",),
    granted_capabilities: Iterable[str] = (),
    target_ids: Iterable[str] | None = None,
    adapter: str = "*",
    caveats: Iterable[str] = (),
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    expiry: str | None = None,
    parent_id: str | None = None,
    nonce: str | None = None,
    invocation_binding: str | None = None,
    alg: SignatureAlgorithm = "HS256",
    kid: str | None = None,
    token_id: str | None = None,
    created_at: str | None = None,
) -> CapabilityToken:
    """Create an unsigned capability token.

    Args:
        issuer: The entity issuing the token.
        subject: The entity that will hold the token.
        audience: The intended recipient/verifier.
        allowed_actions: Allowed action kinds ('*' for all).
        granted_capabilities: Granted capability names.
        target_ids: Optional target ID restrictions.
        adapter: Adapter scope.
        caveats: List of caveat strings.
        ttl_seconds: Time-to-live in seconds (used if expiry not given).
        expiry: ISO 8601 expiry timestamp (overrides ttl_seconds).
        parent_id: Optional parent token ID for attenuation.
        nonce: Optional nonce (auto-generated if not provided).
        invocation_binding: Optional invocation context binding.
        alg: Signature algorithm ('HS256' or 'EdDSA').
        kid: Optional key ID for issuer key lookup.
        token_id: Optional token ID (auto-generated if not provided).
        created_at: Optional creation timestamp (auto-generated if not provided).

    Returns:
        An unsigned CapabilityToken (signature is empty string).
    """
    if alg not in _VALID_ALGORITHMS:
        raise UnknownAlgorithmError(alg)

    if expiry is None:
        expiry = (datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")

    targets = tuple(target_ids) if target_ids is not None else None

    return CapabilityToken(
        token_id=token_id or _generate_id(),
        issuer=issuer,
        subject=subject,
        audience=audience,
        expiry=expiry,
        caveats=tuple(caveats),
        parent_id=parent_id,
        nonce=nonce or _generate_nonce(),
        invocation_binding=invocation_binding,
        allowed_actions=tuple(allowed_actions),
        granted_capabilities=tuple(granted_capabilities),
        target_ids=targets,
        adapter=adapter,
        alg=alg,
        kid=kid,
        signature="",
        created_at=created_at or _now_iso(),
    )


def issue_token(
    issuer: str,
    subject: str,
    audience: str,
    signing_key: bytes,
    *,
    allowed_actions: Iterable[str] = ("*",),
    granted_capabilities: Iterable[str] = (),
    target_ids: Iterable[str] | None = None,
    adapter: str = "*",
    caveats: Iterable[str] = (),
    ttl_seconds: int = DEFAULT_TTL_SECONDS,
    expiry: str | None = None,
    parent_id: str | None = None,
    nonce: str | None = None,
    invocation_binding: str | None = None,
    alg: SignatureAlgorithm = "HS256",
    kid: str | None = None,
    token_id: str | None = None,
) -> CapabilityToken:
    """Create and sign a capability token in one step.

    Args:
        issuer: The entity issuing the token.
        subject: The entity that will hold the token.
        audience: The intended recipient/verifier.
        signing_key: The key to sign with (HMAC secret for HS256, private seed for EdDSA).
        allowed_actions: Allowed action kinds ('*' for all).
        granted_capabilities: Granted capability names.
        target_ids: Optional target ID restrictions.
        adapter: Adapter scope.
        caveats: List of caveat strings.
        ttl_seconds: Time-to-live in seconds (used if expiry not given).
        expiry: ISO 8601 expiry timestamp (overrides ttl_seconds).
        parent_id: Optional parent token ID for attenuation.
        nonce: Optional nonce (auto-generated if not provided).
        invocation_binding: Optional invocation context binding.
        alg: Signature algorithm ('HS256' or 'EdDSA').
        kid: Optional key ID for issuer key lookup.
        token_id: Optional token ID (auto-generated if not provided).

    Returns:
        A signed CapabilityToken.
    """
    token = create_token(
        issuer=issuer,
        subject=subject,
        audience=audience,
        allowed_actions=allowed_actions,
        granted_capabilities=granted_capabilities,
        target_ids=target_ids,
        adapter=adapter,
        caveats=caveats,
        ttl_seconds=ttl_seconds,
        expiry=expiry,
        parent_id=parent_id,
        nonce=nonce,
        invocation_binding=invocation_binding,
        alg=alg,
        kid=kid,
        token_id=token_id,
    )
    return sign_token(token, signing_key)


# ---------------------------------------------------------------------------
# Attenuation
# ---------------------------------------------------------------------------


def attenuate_token(
    token: CapabilityToken,
    signing_key: bytes,
    *,
    allowed_actions: Iterable[str] | None = None,
    granted_capabilities: Iterable[str] | None = None,
    target_ids: Iterable[str] | None = None,
    add_caveats: Iterable[str] = (),
    ttl_seconds: int | None = None,
    expiry: str | None = None,
    nonce: str | None = None,
    invocation_binding: str | None = None,
) -> CapabilityToken:
    """Attenuate a token, producing a child token with narrower scope.

    The child token inherits the issuer, subject, audience, and adapter
    from the parent. Allowed actions, granted capabilities, and target IDs
    can only be narrowed (subset). Caveats are additive. Expiry can only
    be shortened.

    Args:
        token: The parent token to attenuate.
        signing_key: The key to sign the child token with.
        allowed_actions: Narrower set of allowed actions (subset of parent).
        granted_capabilities: Narrower set of granted capabilities (subset of parent).
        target_ids: Narrower set of target IDs (subset of parent).
        add_caveats: Additional caveats to add.
        ttl_seconds: TTL for the child token (must be <= remaining parent TTL).
        expiry: Explicit expiry for the child token (must be <= parent expiry).
        nonce: Optional nonce for the child token.
        invocation_binding: Optional invocation binding for the child token.

    Returns:
        A new signed CapabilityToken with parent_id set to the parent's token_id.

    Raises:
        ValueError: If attenuation would expand scope.
        TokenExpiredError: If the parent token is expired.
    """
    # Check parent expiry
    try:
        parent_expires = _parse_iso_utc(token.expiry)
    except ValueError:
        raise ValueError(f"Parent token has malformed expiry: {token.expiry}")
    if datetime.now(timezone.utc) > parent_expires:
        raise TokenExpiredError(f"Parent token expired at {token.expiry}")

    # Determine child allowed_actions (must be subset)
    if allowed_actions is not None:
        child_actions = tuple(allowed_actions)
        if "*" not in token.allowed_actions:
            if not set(child_actions).issubset(set(token.allowed_actions)):
                raise ValueError(
                    f"Cannot expand allowed_actions: parent={list(token.allowed_actions)}, "
                    f"child={list(child_actions)}"
                )
    else:
        child_actions = token.allowed_actions

    # Determine child granted_capabilities (must be subset)
    if granted_capabilities is not None:
        child_grants = tuple(granted_capabilities)
        parent_grants = set(token.granted_capabilities) | set(token.allowed_actions)
        if "*" not in token.allowed_actions and not set(child_grants).issubset(parent_grants):
            raise ValueError(
                f"Cannot expand granted_capabilities: parent={list(token.granted_capabilities)}, "
                f"child={list(child_grants)}"
            )
    else:
        child_grants = token.granted_capabilities

    # Determine child target_ids (must be subset)
    if target_ids is not None:
        child_targets = tuple(target_ids)
        if token.target_ids is not None:
            if not set(child_targets).issubset(set(token.target_ids)):
                raise ValueError(
                    f"Cannot expand target_ids: parent={list(token.target_ids)}, "
                    f"child={list(child_targets)}"
                )
    else:
        child_targets = token.target_ids

    # Determine child caveats (additive)
    child_caveats = tuple(token.caveats) + tuple(add_caveats)

    # Determine child expiry (must be <= parent expiry)
    if expiry is not None:
        child_expires = _parse_iso_utc(expiry)
        if child_expires > parent_expires:
            raise ValueError(
                f"Child expiry {expiry} must not exceed parent expiry {token.expiry}"
            )
        child_expiry = expiry
    elif ttl_seconds is not None:
        child_expires = datetime.now(timezone.utc) + timedelta(seconds=ttl_seconds)
        if child_expires > parent_expires:
            child_expires = parent_expires
        child_expiry = child_expires.strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        child_expiry = token.expiry

    # Create child token
    child = create_token(
        issuer=token.issuer,
        subject=token.subject,
        audience=token.audience,
        allowed_actions=child_actions,
        granted_capabilities=child_grants,
        target_ids=child_targets,
        adapter=token.adapter,
        caveats=child_caveats,
        expiry=child_expiry,
        parent_id=token.token_id,
        nonce=nonce,
        invocation_binding=invocation_binding,
        alg=token.alg,
        kid=token.kid,
    )
    return sign_token(child, signing_key)


# ---------------------------------------------------------------------------
# Verification and validation
# ---------------------------------------------------------------------------


def validate_token(
    token: CapabilityToken,
    expected_audience: str,
    trusted_issuers: set[str] | None = None,
    verification_keys: dict[str, bytes] | None = None,
    revocation_check: Callable[[str], bool] | None = None,
    now: datetime | None = None,
) -> None:
    """Validate a capability token.

    Checks:
    - Signature validity (if verification_keys provided)
    - Issuer is trusted (if trusted_issuers provided)
    - Audience matches expected_audience
    - Token is not expired
    - Token is not revoked (if revocation_check provided)

    Args:
        token: The token to validate.
        expected_audience: The expected audience value.
        trusted_issuers: Set of trusted issuer identifiers.
        verification_keys: Dict mapping issuer to verification key bytes.
        revocation_check: Callable that returns True if a token_id is revoked.
        now: Current datetime (defaults to utcnow).

    Raises:
        IssuerNotTrustedError: If the issuer is not in trusted_issuers.
        AudienceMismatchError: If the audience does not match.
        TokenExpiredError: If the token has expired.
        TokenRevokedError: If the token has been revoked.
        SignatureVerificationError: If signature verification fails.
    """
    current = now or datetime.now(timezone.utc)

    # Check issuer trust
    if trusted_issuers is not None and token.issuer not in trusted_issuers:
        raise IssuerNotTrustedError(
            f"Issuer '{token.issuer}' is not in trusted issuers: {trusted_issuers}"
        )

    # Check audience
    if token.audience != expected_audience:
        raise AudienceMismatchError(
            f"Expected audience '{expected_audience}', got '{token.audience}'"
        )

    # Check expiry
    try:
        expires = _parse_iso_utc(token.expiry)
    except ValueError:
        raise TokenExpiredError(f"Token has malformed expiry: {token.expiry}")
    if current > expires:
        raise TokenExpiredError(f"Token expired at {token.expiry}")

    # Check revocation
    if revocation_check is not None and revocation_check(token.token_id):
        raise TokenRevokedError(f"Token '{token.token_id}' has been revoked")

    # Check signature
    if verification_keys is not None:
        key = verification_keys.get(token.issuer)
        if key is None:
            raise SignatureVerificationError(
                f"No verification key found for issuer '{token.issuer}'"
            )
        if not verify_token(token, key):
            raise SignatureVerificationError("Token signature is invalid")


# ---------------------------------------------------------------------------
# Caveat checking
# ---------------------------------------------------------------------------


def check_caveats(
    token: CapabilityToken,
    action_kind: str,
    action_params: dict[str, Any] | None = None,
) -> list[str]:
    """Check all caveats on a token against an action.

    Returns a list of violation messages (empty if all pass).
    """
    violations: list[str] = []
    params = action_params or {}

    for caveat in token.caveats:
        violation = _check_single_caveat(caveat, action_kind, params)
        if violation is not None:
            violations.append(violation)

    return violations


def _check_single_caveat(
    caveat: str,
    action_kind: str,
    params: dict[str, Any],
) -> str | None:
    """Check a single caveat. Returns a violation message or None."""
    if caveat == "no_irreversible":
        if params.get("reversible", True) is False:
            return "caveat 'no_irreversible' denies irreversible action"
        return None

    if caveat == "no_external_communication":
        if params.get("external_communication", False):
            return "caveat 'no_external_communication' denies external communication"
        return None

    if caveat == "no_sensitive_data":
        if params.get("sensitive", False):
            return "caveat 'no_sensitive_data' denies action with sensitive data"
        return None

    if caveat.startswith("deny_action:"):
        denied_kind = caveat.split(":", 1)[1]
        if action_kind == denied_kind:
            return f"caveat '{caveat}' denies action kind '{denied_kind}'"
        return None

    if caveat.startswith("require_param:"):
        spec = caveat.split(":", 1)[1]
        if "=" not in spec:
            return f"malformed caveat '{caveat}'"
        key, expected = spec.split("=", 1)
        actual = params.get(key)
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

    # Unknown caveat: fail-safe deny
    return f"unknown caveat '{caveat}' (fail-safe deny)"


# ---------------------------------------------------------------------------
# EdDSA key helpers
# ---------------------------------------------------------------------------


def ed25519_public_key_from_seed(seed: bytes) -> bytes:
    """Derive the 32-byte Ed25519 public key from a 32-byte private seed."""
    return _vendored_ed25519.public_key_from_seed(seed)


def generate_ed25519_keypair() -> tuple[bytes, bytes]:
    """Generate a new Ed25519 keypair.

    Returns:
        Tuple of (private_seed, public_key), each 32 bytes.
    """
    seed = secrets.token_bytes(32)
    public_key = ed25519_public_key_from_seed(seed)
    return seed, public_key


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def token_to_json(token: CapabilityToken) -> str:
    """Serialize a token to JSON string."""
    return json.dumps(token.to_dict(), sort_keys=True)


def token_from_json(data: str) -> CapabilityToken:
    """Deserialize a token from a JSON string."""
    return CapabilityToken.from_dict(json.loads(data))


# ---------------------------------------------------------------------------
# Token store (in-memory)
# ---------------------------------------------------------------------------


class InMemoryTokenStore:
    """Simple in-memory token store with revocation support."""

    def __init__(self) -> None:
        self._tokens: dict[str, CapabilityToken] = {}
        self._revoked: set[str] = set()

    def add(self, token: CapabilityToken) -> None:
        """Store a token."""
        self._tokens[token.token_id] = token

    def get(self, token_id: str) -> CapabilityToken | None:
        """Retrieve a token by ID."""
        return self._tokens.get(token_id)

    def revoke(self, token_id: str) -> None:
        """Mark a token as revoked."""
        self._revoked.add(token_id)

    def is_revoked(self, token_id: str) -> bool:
        """Check if a token is revoked."""
        return token_id in self._revoked

    def list_active(self) -> list[CapabilityToken]:
        """List all non-revoked tokens."""
        return [t for tid, t in self._tokens.items() if tid not in self._revoked]

    def clear(self) -> None:
        """Clear all tokens and revocations."""
        self._tokens.clear()
        self._revoked.clear()
