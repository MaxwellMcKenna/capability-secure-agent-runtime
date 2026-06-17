"""
Tests for delegated authority receipts.
"""

import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from agent_environment_lab.ai_native.delegated_authority_receipts import (
    DelegatedAuthorityReceipt,
    create_receipt,
    issue_receipt,
    sign_receipt,
    verify_receipt_signature,
    validate_receipt,
    InvalidReceiptError,
    SignatureVerificationError,
    ReceiptExpiredError,
)
from agent_environment_lab.ai_native.capability_token import create_token

# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

DELEGATOR_REF = "ai://principal/alice"
HOLDER_REF = "ai://agent/bob"
OTHER_HOLDER = "ai://agent/carol"
SIGNING_KEY = b"a-very-secret-key-for-hmac-sha256!!"
WRONG_KEY = b"wrong-secret-key-for-hmac-sha256!"


def make_test_token(**kwargs):
    """Create a basic CapabilityToken for testing."""
    return create_token(
        issuer=DELEGATOR_REF,
        subject=HOLDER_REF,
        audience="ai://gate/main",
        allowed_actions=("read", "write"),
        caveats=("no_irreversible",),
        ttl_seconds=3600,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Tests: creation
# ---------------------------------------------------------------------------

class TestCreateReceipt:
    def test_create_unsigned_receipt(self):
        token = make_test_token()
        receipt = create_receipt(
            delegator_ref=DELEGATOR_REF,
            holder_ref=HOLDER_REF,
            capability_token=token,
            purpose="test delegation",
        )
        assert receipt.receipt_id
        assert receipt.delegator_ref == DELEGATOR_REF
        assert receipt.holder_ref == HOLDER_REF
        assert receipt.capability_token_id == token.token_id
        assert receipt.allowed_actions == ("read", "write")
        assert receipt.caveats == ("no_irreversible",)
        assert receipt.purpose == "test delegation"
        assert receipt.issued_at
        assert receipt.expires_at is not None  # token has expiry
        assert receipt.signature == ""

    def test_create_receipt_rejects_invalid_refs(self):
        token = make_test_token()
        with pytest.raises(InvalidReceiptError):
            create_receipt("not-an-ai-ref", HOLDER_REF, token, "purpose")
        with pytest.raises(InvalidReceiptError):
            create_receipt(DELEGATOR_REF, "not-an-ai-ref", token, "purpose")

    def test_create_receipt_uses_custom_ids(self):
        token = make_test_token()
        receipt = create_receipt(
            DELEGATOR_REF, HOLDER_REF, token, "p",
            receipt_id="custom-123", issued_at="2025-01-01T00:00:00Z",
        )
        assert receipt.receipt_id == "custom-123"
        assert receipt.issued_at == "2025-01-01T00:00:00Z"


# ---------------------------------------------------------------------------
# Tests: signing & verification
# ---------------------------------------------------------------------------

class TestSignAndVerify:
    def test_sign_and_verify_success(self):
        token = make_test_token()
        receipt = issue_receipt(
            DELEGATOR_REF, HOLDER_REF, token, "test",
            signing_key=SIGNING_KEY,
        )
        assert receipt.signature != ""
        assert verify_receipt_signature(receipt, SIGNING_KEY)

    def test_wrong_key_fails(self):
        token = make_test_token()
        receipt = issue_receipt(
            DELEGATOR_REF, HOLDER_REF, token, "test",
            signing_key=SIGNING_KEY,
        )
        assert not verify_receipt_signature(receipt, WRONG_KEY)

    def test_unsigned_receipt_verify_fails(self):
        token = make_test_token()
        receipt = create_receipt(DELEGATOR_REF, HOLDER_REF, token, "test")
        assert not verify_receipt_signature(receipt, SIGNING_KEY)

    def test_sign_preserves_all_fields(self):
        token = make_test_token()
        receipt = create_receipt(DELEGATOR_REF, HOLDER_REF, token, "p")
        signed = sign_receipt(receipt, SIGNING_KEY)
        assert signed.receipt_id == receipt.receipt_id
        assert signed.delegator_ref == receipt.delegator_ref
        assert signed.purpose == receipt.purpose
        assert signed.signature != ""


# ---------------------------------------------------------------------------
# Tests: validation
# ---------------------------------------------------------------------------

class TestValidate:
    def test_validate_success(self):
        token = make_test_token()
        receipt = issue_receipt(DELEGATOR_REF, HOLDER_REF, token, "test", signing_key=SIGNING_KEY)
        validate_receipt(receipt, HOLDER_REF, SIGNING_KEY)  # does not raise

    def test_validate_wrong_holder(self):
        token = make_test_token()
        receipt = issue_receipt(DELEGATOR_REF, HOLDER_REF, token, "test", signing_key=SIGNING_KEY)
        with pytest.raises(InvalidReceiptError, match="Holder does not match"):
            validate_receipt(receipt, OTHER_HOLDER, SIGNING_KEY)

    def test_validate_expired(self):
        past = (datetime.now(timezone.utc) - timedelta(seconds=10)).strftime("%Y-%m-%dT%H:%M:%SZ")
        token = make_test_token(expiry=past)
        receipt = issue_receipt(DELEGATOR_REF, HOLDER_REF, token, "test", signing_key=SIGNING_KEY)
        with pytest.raises(ReceiptExpiredError):
            validate_receipt(receipt, HOLDER_REF, SIGNING_KEY)

    def test_validate_bad_signature_detected(self):
        token = make_test_token()
        receipt = issue_receipt(DELEGATOR_REF, HOLDER_REF, token, "test", signing_key=SIGNING_KEY)
        # Construct a signed receipt with a tampered purpose but same signature
        tampered = DelegatedAuthorityReceipt(
            receipt_id=receipt.receipt_id,
            delegator_ref=receipt.delegator_ref,
            holder_ref=receipt.holder_ref,
            capability_token_id=receipt.capability_token_id,
            allowed_actions=receipt.allowed_actions,
            caveats=receipt.caveats,
            purpose="tampered",
            issued_at=receipt.issued_at,
            expires_at=receipt.expires_at,
            ceremony_ref=receipt.ceremony_ref,
            signature=receipt.signature,
        )
        with pytest.raises(SignatureVerificationError):
            validate_receipt(tampered, HOLDER_REF, SIGNING_KEY)


# ---------------------------------------------------------------------------
# Tests: serialization
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_to_dict_and_from_dict(self):
        token = make_test_token()
        receipt = issue_receipt(DELEGATOR_REF, HOLDER_REF, token, "test", signing_key=SIGNING_KEY)
        data = receipt.to_dict()
        # Ensure all expected keys are present
        for key in (
            "receipt_id", "delegator_ref", "holder_ref", "capability_token_id",
            "allowed_actions", "caveats", "purpose", "issued_at",
            "expires_at", "ceremony_ref", "signature",
        ):
            assert key in data
        restored = DelegatedAuthorityReceipt.from_dict(data)
        assert restored == receipt

    def test_to_dict_json_serializable(self):
        token = make_test_token()
        receipt = issue_receipt(DELEGATOR_REF, HOLDER_REF, token, "test", signing_key=SIGNING_KEY)
        json_str = json.dumps(receipt.to_dict())
        parsed = json.loads(json_str)
        assert parsed["receipt_id"] == receipt.receipt_id

    def test_roundtrip_verification(self):
        token = make_test_token()
        receipt = issue_receipt(DELEGATOR_REF, HOLDER_REF, token, "test", signing_key=SIGNING_KEY)
        data = receipt.to_dict()
        restored = DelegatedAuthorityReceipt.from_dict(data)
        assert verify_receipt_signature(restored, SIGNING_KEY)

    def test_from_dict_missing_fields(self):
        # Minimal dict should still work; empty fields become defaults
        data = {"receipt_id": "r1"}
        receipt = DelegatedAuthorityReceipt.from_dict(data)
        assert receipt.receipt_id == "r1"
        assert receipt.delegator_ref == ""
        assert receipt.signature == ""


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_ceremony_ref_is_preserved(self):
        token = make_test_token()
        receipt = issue_receipt(
            DELEGATOR_REF, HOLDER_REF, token, "delegation",
            signing_key=SIGNING_KEY,
            ceremony_ref="ai://ceremony/cer-001",
        )
        assert receipt.ceremony_ref == "ai://ceremony/cer-001"
        # cer reference is not validated as ai ref (it may be a foreign format)
        # But it remains as given.

    def test_expires_at_none_when_token_has_no_expiry(self):
        token = create_token(
            issuer=DELEGATOR_REF,
            subject=HOLDER_REF,
            audience="ai://gate/main",
            allowed_actions=("*",),
            expiry=None,  # no expiry
        )
        receipt = create_receipt(DELEGATOR_REF, HOLDER_REF, token, "p")
        assert receipt.expires_at is None

    def test_validate_does_not_throw_when_expires_at_is_none(self):
        token = create_token(
            issuer=DELEGATOR_REF,
            subject=HOLDER_REF,
            audience="ai://gate/main",
            allowed_actions=("*",),
            expiry=None,
        )
        receipt = issue_receipt(DELEGATOR_REF, HOLDER_REF, token, "p", signing_key=SIGNING_KEY)
        validate_receipt(receipt, HOLDER_REF, SIGNING_KEY)  # no expiry, should pass

    def test_frozen_dataclass(self):
        token = make_test_token()
        receipt = issue_receipt(DELEGATOR_REF, HOLDER_REF, token, "p", signing_key=SIGNING_KEY)
        with pytest.raises(Exception):
            receipt.purpose = "no"  # frozen
