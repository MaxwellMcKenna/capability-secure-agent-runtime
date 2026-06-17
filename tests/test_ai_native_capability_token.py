"""
Tests for the capability_token module.

Covers:
- Token creation and signing (HS256 and EdDSA)
- Signature verification (success and failure)
- Audience validation
- Expiry checking
- Attenuation (narrowing scope)
- Caveat checking
- Revocation
- Serialization round-trip
- Edge cases (empty fields, malformed data)
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import pytest

from agent_environment_lab.ai_native.capability_token import (
    CapabilityToken,
    CaveatViolationError,
    IssuerNotTrustedError,
    AudienceMismatchError,
    SignatureVerificationError,
    TokenExpiredError,
    TokenRevokedError,
    UnknownAlgorithmError,
    attenuate_token,
    check_caveats,
    create_token,
    ed25519_public_key_from_seed,
    generate_ed25519_keypair,
    issue_token,
    sign_token,
    token_from_json,
    token_to_json,
    validate_token,
    verify_token,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def hmac_key() -> bytes:
    return b"test-hmac-secret-key-32-bytes!!"


@pytest.fixture
def ed25519_keypair() -> tuple[bytes, bytes]:
    return generate_ed25519_keypair()


@pytest.fixture
def ed25519_seed(ed25519_keypair: tuple[bytes, bytes]) -> bytes:
    return ed25519_keypair[0]


@pytest.fixture
def ed25519_public(ed25519_keypair: tuple[bytes, bytes]) -> bytes:
    return ed25519_keypair[1]


@pytest.fixture
def hs256_token(hmac_key: bytes) -> CapabilityToken:
    return issue_token(
        issuer="ai://principal/alice",
        subject="ai://agent/bob",
        audience="ai://gate/main",
        signing_key=hmac_key,
        allowed_actions=("read", "write"),
        granted_capabilities=("filesystem",),
        target_ids=("file:///tmp",),
        adapter="filesystem",
        caveats=("no_irreversible",),
        alg="HS256",
    )


@pytest.fixture
def ed25519_token(ed25519_seed: bytes) -> CapabilityToken:
    public_key = ed25519_public_key_from_seed(ed25519_seed)
    return issue_token(
        issuer="ai://principal/alice",
        subject="ai://agent/bob",
        audience="ai://gate/main",
        signing_key=ed25519_seed,
        allowed_actions=("read", "write"),
        granted_capabilities=("filesystem",),
        adapter="filesystem",
        caveats=("no_irreversible",),
        alg="EdDSA",
        kid=public_key.hex()[:16],
    )


# ---------------------------------------------------------------------------
# Token creation
# ---------------------------------------------------------------------------


class TestCreateToken:
    def test_create_unsigned(self) -> None:
        token = create_token(
            issuer="ai://principal/alice",
            subject="ai://agent/bob",
            audience="ai://gate/main",
        )
        assert token.issuer == "ai://principal/alice"
        assert token.subject == "ai://agent/bob"
        assert token.audience == "ai://gate/main"
        assert token.signature == ""
        assert token.nonce != ""
        assert token.token_id.startswith("ct_")

    def test_create_with_all_fields(self) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            allowed_actions=("read",),
            granted_capabilities=("cap1",),
            target_ids=("target1",),
            adapter="test",
            caveats=("caveat1",),
            ttl_seconds=60,
            parent_id="parent123",
            nonce="custom-nonce",
            invocation_binding="invoke-abc",
            alg="HS256",
            kid="key1",
            token_id="custom-id",
        )
        assert token.token_id == "custom-id"
        assert token.issuer == "issuer"
        assert token.subject == "subject"
        assert token.audience == "audience"
        assert token.allowed_actions == ("read",)
        assert token.granted_capabilities == ("cap1",)
        assert token.target_ids == ("target1",)
        assert token.adapter == "test"
        assert token.caveats == ("caveat1",)
        assert token.parent_id == "parent123"
        assert token.nonce == "custom-nonce"
        assert token.invocation_binding == "invoke-abc"
        assert token.alg == "HS256"
        assert token.kid == "key1"

    def test_create_unknown_algorithm(self) -> None:
        with pytest.raises(UnknownAlgorithmError):
            create_token(
                issuer="issuer",
                subject="subject",
                audience="audience",
                alg="UNKNOWN",  # type: ignore[arg-type]
            )

    def test_create_default_expiry(self) -> None:
        before = datetime.now(timezone.utc)
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            ttl_seconds=3600,
        )
        after = datetime.now(timezone.utc)
        expires = datetime.fromisoformat(token.expiry.replace("Z", "+00:00"))
        assert before + timedelta(seconds=3599) <= expires <= after + timedelta(seconds=3601)


# ---------------------------------------------------------------------------
# Signing and verification
# ---------------------------------------------------------------------------


class TestSignAndVerify:
    def test_sign_hs256(self, hmac_key: bytes) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            alg="HS256",
        )
        signed = sign_token(token, hmac_key)
        assert signed.signature != ""
        assert verify_token(signed, hmac_key)

    def test_sign_ed25519(self, ed25519_seed: bytes, ed25519_public: bytes) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            alg="EdDSA",
        )
        signed = sign_token(token, ed25519_seed)
        assert signed.signature != ""
        assert verify_token(signed, ed25519_public)

    def test_verify_wrong_key(self, hmac_key: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            alg="HS256",
        )
        wrong_key = b"wrong-key-32-bytes-long!!!!!!"
        assert not verify_token(token, wrong_key)

    def test_verify_tampered_token(self, hmac_key: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            alg="HS256",
        )
        # Tamper with the subject
        tampered = CapabilityToken(
            token_id=token.token_id,
            issuer=token.issuer,
            subject="tampered-subject",
            audience=token.audience,
            expiry=token.expiry,
            caveats=token.caveats,
            parent_id=token.parent_id,
            nonce=token.nonce,
            invocation_binding=token.invocation_binding,
            allowed_actions=token.allowed_actions,
            granted_capabilities=token.granted_capabilities,
            target_ids=token.target_ids,
            adapter=token.adapter,
            alg=token.alg,
            kid=token.kid,
            signature=token.signature,
            created_at=token.created_at,
        )
        assert not verify_token(tampered, hmac_key)

    def test_verify_empty_signature(self, hmac_key: bytes) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
        )
        assert not verify_token(token, hmac_key)

    def test_issue_token(self, hmac_key: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
        )
        assert token.signature != ""
        assert verify_token(token, hmac_key)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


class TestValidateToken:
    def test_validate_success(self, hs256_token: CapabilityToken, hmac_key: bytes) -> None:
        verification_keys = {"ai://principal/alice": hmac_key}
        trusted_issuers = {"ai://principal/alice"}
        # Should not raise
        validate_token(
            hs256_token,
            expected_audience="ai://gate/main",
            trusted_issuers=trusted_issuers,
            verification_keys=verification_keys,
        )

    def test_validate_wrong_audience(self, hs256_token: CapabilityToken, hmac_key: bytes) -> None:
        verification_keys = {"ai://principal/alice": hmac_key}
        with pytest.raises(AudienceMismatchError):
            validate_token(
                hs256_token,
                expected_audience="wrong-audience",
                verification_keys=verification_keys,
            )

    def test_validate_untrusted_issuer(self, hs256_token: CapabilityToken) -> None:
        with pytest.raises(IssuerNotTrustedError):
            validate_token(
                hs256_token,
                expected_audience="ai://gate/main",
                trusted_issuers={"ai://principal/other"},
            )

    def test_validate_expired(self, hmac_key: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            ttl_seconds=0,  # Expired immediately
        )
        # Small delay to ensure expiry
        time.sleep(0.01)
        with pytest.raises(TokenExpiredError):
            validate_token(
                token,
                expected_audience="audience",
                verification_keys={"issuer": hmac_key},
            )

    def test_validate_revoked(self, hs256_token: CapabilityToken, hmac_key: bytes) -> None:
        revoked_tokens: set[str] = set()

        def revocation_check(token_id: str) -> bool:
            return token_id in revoked_tokens

        revoked_tokens.add(hs256_token.token_id)
        with pytest.raises(TokenRevokedError):
            validate_token(
                hs256_token,
                expected_audience="ai://gate/main",
                verification_keys={"ai://principal/alice": hmac_key},
                revocation_check=revocation_check,
            )

    def test_validate_bad_signature(self, hmac_key: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
        )
        wrong_key = b"wrong-key-32-bytes-long!!!!!!"
        with pytest.raises(SignatureVerificationError):
            validate_token(
                token,
                expected_audience="audience",
                verification_keys={"issuer": wrong_key},
            )


# ---------------------------------------------------------------------------
# Attenuation
# ---------------------------------------------------------------------------


class TestAttenuateToken:
    def test_attenuate_narrow_actions(self, hs256_token: CapabilityToken, hmac_key: bytes) -> None:
        child = attenuate_token(
            hs256_token,
            hmac_key,
            allowed_actions=("read",),
        )
        assert child.parent_id == hs256_token.token_id
        assert child.allowed_actions == ("read",)
        assert child.issuer == hs256_token.issuer
        assert child.subject == hs256_token.subject
        assert child.audience == hs256_token.audience
        assert verify_token(child, hmac_key)

    def test_attenuate_add_caveats(self, hs256_token: CapabilityToken, hmac_key: bytes) -> None:
        child = attenuate_token(
            hs256_token,
            hmac_key,
            add_caveats=("no_external_communication",),
        )
        assert "no_irreversible" in child.caveats
        assert "no_external_communication" in child.caveats
        assert verify_token(child, hmac_key)

    def test_attenuate_narrow_targets(self, hs256_token: CapabilityToken, hmac_key: bytes) -> None:
        child = attenuate_token(
            hs256_token,
            hmac_key,
            target_ids=("file:///tmp",),
        )
        assert child.target_ids == ("file:///tmp",)
        assert verify_token(child, hmac_key)

    def test_attenuate_cannot_expand_actions(self, hs256_token: CapabilityToken, hmac_key: bytes) -> None:
        with pytest.raises(ValueError, match="Cannot expand"):
            attenuate_token(
                hs256_token,
                hmac_key,
                allowed_actions=("read", "write", "delete"),
            )

    def test_attenuate_cannot_expand_targets(self, hmac_key: bytes) -> None:
        parent = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            target_ids=("target1",),
        )
        with pytest.raises(ValueError, match="Cannot expand"):
            attenuate_token(
                parent,
                hmac_key,
                target_ids=("target1", "target2"),
            )

    def test_attenuate_expired_parent(self, hmac_key: bytes) -> None:
        parent = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            ttl_seconds=0,
        )
        time.sleep(0.01)
        with pytest.raises(TokenExpiredError):
            attenuate_token(parent, hmac_key)

    def test_attenuate_shortens_expiry(self, hs256_token: CapabilityToken, hmac_key: bytes) -> None:
        child = attenuate_token(
            hs256_token,
            hmac_key,
            ttl_seconds=1,
        )
        child_expires = datetime.fromisoformat(child.expiry.replace("Z", "+00:00"))
        parent_expires = datetime.fromisoformat(hs256_token.expiry.replace("Z", "+00:00"))
        assert child_expires <= parent_expires

    def test_attenuate_ed25519(self, ed25519_token: CapabilityToken, ed25519_seed: bytes, ed25519_public: bytes) -> None:
        child = attenuate_token(
            ed25519_token,
            ed25519_seed,
            allowed_actions=("read",),
        )
        assert child.parent_id == ed25519_token.token_id
        assert verify_token(child, ed25519_public)


# ---------------------------------------------------------------------------
# Caveat checking
# ---------------------------------------------------------------------------


class TestCheckCaveats:
    def test_no_irreversible_pass(self) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            caveats=("no_irreversible",),
        )
        violations = check_caveats(token, "read", {"reversible": True})
        assert violations == []

    def test_no_irreversible_fail(self) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            caveats=("no_irreversible",),
        )
        violations = check_caveats(token, "delete", {"reversible": False})
        assert len(violations) == 1
        assert "no_irreversible" in violations[0]

    def test_deny_action(self) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            caveats=("deny_action:delete",),
        )
        violations = check_caveats(token, "delete")
        assert len(violations) == 1
        assert "deny_action:delete" in violations[0]

        violations = check_caveats(token, "read")
        assert violations == []

    def test_require_param(self) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            caveats=("require_param:verified=true",),
        )
        violations = check_caveats(token, "read", {"verified": "true"})
        assert violations == []

        violations = check_caveats(token, "read", {"verified": "false"})
        assert len(violations) == 1

    def test_expires_caveat(self) -> None:
        future = (datetime.now(timezone.utc) + timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            caveats=(f"expires:{future}",),
        )
        violations = check_caveats(token, "read")
        assert violations == []

    def test_expires_caveat_expired(self) -> None:
        past = (datetime.now(timezone.utc) - timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            caveats=(f"expires:{past}",),
        )
        violations = check_caveats(token, "read")
        assert len(violations) == 1
        assert "expired" in violations[0]

    def test_unknown_caveat_fails_safe(self) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            caveats=("unknown_caveat_xyz",),
        )
        violations = check_caveats(token, "read")
        assert len(violations) == 1
        assert "unknown caveat" in violations[0]

    def test_no_caveats(self) -> None:
        token = create_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
        )
        violations = check_caveats(token, "read")
        assert violations == []


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_to_json_round_trip(self, hs256_token: CapabilityToken) -> None:
        json_str = token_to_json(hs256_token)
        parsed = json.loads(json_str)
        assert parsed["token_id"] == hs256_token.token_id
        assert parsed["issuer"] == hs256_token.issuer
        assert parsed["signature"] == hs256_token.signature

        restored = token_from_json(json_str)
        assert restored == hs256_token

    def test_to_dict_round_trip(self, hs256_token: CapabilityToken) -> None:
        d = hs256_token.to_dict()
        restored = CapabilityToken.from_dict(d)
        assert restored == hs256_token

    def test_serialization_ed25519(self, ed25519_token: CapabilityToken) -> None:
        json_str = token_to_json(ed25519_token)
        restored = token_from_json(json_str)
        assert restored.token_id == ed25519_token.token_id
        assert restored.alg == "EdDSA"
        assert restored.signature == ed25519_token.signature


# ---------------------------------------------------------------------------
# EdDSA key helpers
# ---------------------------------------------------------------------------


class TestEd25519Keys:
    def test_generate_keypair(self) -> None:
        seed, public = generate_ed25519_keypair()
        assert len(seed) == 32
        assert len(public) == 32

    def test_public_key_from_seed(self) -> None:
        seed, public = generate_ed25519_keypair()
        derived = ed25519_public_key_from_seed(seed)
        assert derived == public

    def test_sign_and_verify_ed25519(self, ed25519_seed: bytes, ed25519_public: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=ed25519_seed,
            alg="EdDSA",
        )
        assert verify_token(token, ed25519_public)


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_allowed_actions(self, hmac_key: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            allowed_actions=(),
        )
        assert token.allowed_actions == ()
        assert verify_token(token, hmac_key)

    def test_no_target_ids(self, hmac_key: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            target_ids=None,
        )
        assert token.target_ids is None
        assert verify_token(token, hmac_key)

    def test_long_caveats(self, hmac_key: bytes) -> None:
        caveats = tuple(f"caveat_{i}" for i in range(100))
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            caveats=caveats,
        )
        assert len(token.caveats) == 100
        assert verify_token(token, hmac_key)

    def test_verify_with_wrong_algorithm_key(self, hmac_key: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            alg="HS256",
        )
        # EdDSA public key is 32 bytes, HMAC key is arbitrary bytes
        # This should not crash, just return False
        ed_seed, ed_pub = generate_ed25519_keypair()
        assert not verify_token(token, ed_pub)

    def test_token_with_all_fields_none(self, hmac_key: bytes) -> None:
        token = issue_token(
            issuer="issuer",
            subject="subject",
            audience="audience",
            signing_key=hmac_key,
            parent_id=None,
            invocation_binding=None,
            kid=None,
            target_ids=None,
        )
        assert token.parent_id is None
        assert token.invocation_binding is None
        assert token.kid is None
        assert token.target_ids is None
        assert verify_token(token, hmac_key)


# ---------------------------------------------------------------------------
# Integration: full flow
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_full_flow_hs256(self, hmac_key: bytes) -> None:
        # 1. Issue token
        token = issue_token(
            issuer="ai://principal/alice",
            subject="ai://agent/bob",
            audience="ai://gate/main",
            signing_key=hmac_key,
            allowed_actions=("read", "write"),
            caveats=("no_irreversible",),
        )

        # 2. Verify signature
        assert verify_token(token, hmac_key)

        # 3. Validate
        validate_token(
            token,
            expected_audience="ai://gate/main",
            verification_keys={"ai://principal/alice": hmac_key},
        )

        # 4. Attenuate
        child = attenuate_token(
            token,
            hmac_key,
            allowed_actions=("read",),
            add_caveats=("no_external_communication",),
        )
        assert verify_token(child, hmac_key)
        assert child.allowed_actions == ("read",)
        assert "no_irreversible" in child.caveats
        assert "no_external_communication" in child.caveats

        # 5. Check caveats on child
        violations = check_caveats(child, "read", {"reversible": True})
        assert violations == []

        violations = check_caveats(child, "write", {"reversible": True})
        assert len(violations) == 1  # deny_action not present, but write not in allowed_actions

        # 6. Serialize and restore
        json_str = token_to_json(child)
        restored = token_from_json(json_str)
        assert restored == child
        assert verify_token(restored, hmac_key)

    def test_full_flow_ed25519(self, ed25519_seed: bytes, ed25519_public: bytes) -> None:
        # 1. Issue token
        token = issue_token(
            issuer="ai://principal/alice",
            subject="ai://agent/bob",
            audience="ai://gate/main",
            signing_key=ed25519_seed,
            allowed_actions=("read",),
            alg="EdDSA",
            kid=ed25519_public.hex()[:16],
        )

        # 2. Verify signature
        assert verify_token(token, ed25519_public)

        # 3. Validate
        validate_token(
            token,
            expected_audience="ai://gate/main",
            verification_keys={"ai://principal/alice": ed25519_public},
        )

        # 4. Attenuate
        child = attenuate_token(
            token,
            ed25519_seed,
            allowed_actions=("read",),
        )
        assert verify_token(child, ed25519_public)
        assert child.parent_id == token.token_id

        # 5. Serialize and restore
        json_str = token_to_json(child)
        restored = token_from_json(json_str)
        assert restored == child
        assert verify_token(restored, ed25519_public)
