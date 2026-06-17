"""
Tests for the protocol envelope module.
"""

from __future__ import annotations

import copy
import json
import pytest

from agent_environment_lab.ai_native.protocol_envelope import (
    VALID_PROTOCOLS,
    ProtocolEnvelope,
    ProtocolEnvelopeError,
    InvalidProtocolError,
    InvalidReferenceError,
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def secret() -> bytes:
    return b"test-secret-key-12345"


@pytest.fixture
def valid_sender_ref() -> str:
    return "ai://agent/agent-001"


@pytest.fixture
def valid_recipient_ref() -> str:
    return "ai://agent/agent-002"


@pytest.fixture
def valid_body() -> dict:
    return {"action": "ping", "data": {"value": 42}}


@pytest.fixture
def valid_object_refs() -> list:
    return ["ai://intent/intent-abc", "ai://capsule/capsule-xyz"]


@pytest.fixture
def unsigned_envelope(
    valid_sender_ref: str,
    valid_recipient_ref: str,
    valid_body: dict,
    valid_object_refs: list,
) -> ProtocolEnvelope:
    return create_envelope(
        protocol="intent",
        message_type="intent.propose",
        sender_ref=valid_sender_ref,
        recipient_ref=valid_recipient_ref,
        body=valid_body,
        object_refs=valid_object_refs,
    )


@pytest.fixture
def signed_envelope(
    unsigned_envelope: ProtocolEnvelope,
    secret: bytes,
) -> ProtocolEnvelope:
    return sign_envelope(unsigned_envelope, secret)


# ---------------------------------------------------------------------------
# Test: create_envelope
# ---------------------------------------------------------------------------


class TestCreateEnvelope:
    def test_basic_creation(
        self,
        valid_sender_ref: str,
        valid_recipient_ref: str,
        valid_body: dict,
    ) -> None:
        env = create_envelope(
            protocol="intent",
            message_type="intent.propose",
            sender_ref=valid_sender_ref,
            recipient_ref=valid_recipient_ref,
            body=valid_body,
        )
        assert env.envelope_id
        assert env.protocol == "intent"
        assert env.message_type == "intent.propose"
        assert env.sender_ref == valid_sender_ref
        assert env.recipient_ref == valid_recipient_ref
        assert env.body == valid_body
        assert env.object_refs == []
        assert env.nonce
        assert env.created_at
        assert env.signature == ""

    def test_all_fields(
        self,
        valid_sender_ref: str,
        valid_recipient_ref: str,
        valid_body: dict,
        valid_object_refs: list,
    ) -> None:
        env = create_envelope(
            protocol="capsule",
            message_type="capsule.transfer",
            sender_ref=valid_sender_ref,
            recipient_ref=valid_recipient_ref,
            body=valid_body,
            object_refs=valid_object_refs,
            nonce="custom-nonce",
            created_at="2025-01-01T00:00:00.000000Z",
        )
        assert env.protocol == "capsule"
        assert env.object_refs == valid_object_refs
        assert env.nonce == "custom-nonce"
        assert env.created_at == "2025-01-01T00:00:00.000000Z"

    def test_invalid_protocol(
        self,
        valid_sender_ref: str,
        valid_recipient_ref: str,
        valid_body: dict,
    ) -> None:
        with pytest.raises(InvalidProtocolError):
            create_envelope(
                protocol="unknown_protocol",
                message_type="test",
                sender_ref=valid_sender_ref,
                recipient_ref=valid_recipient_ref,
                body=valid_body,
            )

    def test_invalid_sender_ref(
        self,
        valid_recipient_ref: str,
        valid_body: dict,
    ) -> None:
        with pytest.raises(InvalidReferenceError):
            create_envelope(
                protocol="intent",
                message_type="test",
                sender_ref="invalid://ref",
                recipient_ref=valid_recipient_ref,
                body=valid_body,
            )

    def test_invalid_recipient_ref(
        self,
        valid_sender_ref: str,
        valid_body: dict,
    ) -> None:
        with pytest.raises(InvalidReferenceError):
            create_envelope(
                protocol="intent",
                message_type="test",
                sender_ref=valid_sender_ref,
                recipient_ref="bad-ref",
                body=valid_body,
            )

    def test_invalid_object_refs(
        self,
        valid_sender_ref: str,
        valid_recipient_ref: str,
        valid_body: dict,
    ) -> None:
        with pytest.raises(InvalidReferenceError):
            create_envelope(
                protocol="intent",
                message_type="test",
                sender_ref=valid_sender_ref,
                recipient_ref=valid_recipient_ref,
                body=valid_body,
                object_refs=["ai://unknown/foo"],
            )

    def test_empty_sender_ref(
        self,
        valid_recipient_ref: str,
        valid_body: dict,
    ) -> None:
        with pytest.raises(InvalidReferenceError):
            create_envelope(
                protocol="intent",
                message_type="test",
                sender_ref="",
                recipient_ref=valid_recipient_ref,
                body=valid_body,
            )

    def test_all_valid_protocols(
        self,
        valid_sender_ref: str,
        valid_recipient_ref: str,
        valid_body: dict,
    ) -> None:
        for protocol in VALID_PROTOCOLS:
            env = create_envelope(
                protocol=protocol,
                message_type=f"{protocol}.test",
                sender_ref=valid_sender_ref,
                recipient_ref=valid_recipient_ref,
                body=valid_body,
            )
            assert env.protocol == protocol


# ---------------------------------------------------------------------------
# Test: sign_envelope and verify_envelope
# ---------------------------------------------------------------------------


class TestSignAndVerify:
    def test_sign_sets_signature(self, unsigned_envelope: ProtocolEnvelope, secret: bytes) -> None:
        env = sign_envelope(unsigned_envelope, secret)
        assert env.signature
        assert isinstance(env.signature, str)
        assert len(env.signature) == 64  # SHA256 hex digest

    def test_verify_valid_signature(self, signed_envelope: ProtocolEnvelope, secret: bytes) -> None:
        assert verify_envelope(signed_envelope, secret) is True

    def test_verify_wrong_secret(self, signed_envelope: ProtocolEnvelope) -> None:
        wrong_secret = b"wrong-secret"
        assert verify_envelope(signed_envelope, wrong_secret) is False

    def test_verify_empty_signature(self, unsigned_envelope: ProtocolEnvelope, secret: bytes) -> None:
        assert verify_envelope(unsigned_envelope, secret) is False

    def test_verify_tampered_envelope_id(
        self, signed_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        tampered = copy.deepcopy(signed_envelope)
        tampered.envelope_id = "different-id"
        assert verify_envelope(tampered, secret) is False

    def test_verify_tampered_protocol(
        self, signed_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        tampered = copy.deepcopy(signed_envelope)
        tampered.protocol = "capsule"
        assert verify_envelope(tampered, secret) is False

    def test_verify_tampered_message_type(
        self, signed_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        tampered = copy.deepcopy(signed_envelope)
        tampered.message_type = "different.type"
        assert verify_envelope(tampered, secret) is False

    def test_verify_tampered_sender_ref(
        self, signed_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        tampered = copy.deepcopy(signed_envelope)
        tampered.sender_ref = "ai://agent/attacker"
        assert verify_envelope(tampered, secret) is False

    def test_verify_tampered_recipient_ref(
        self, signed_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        tampered = copy.deepcopy(signed_envelope)
        tampered.recipient_ref = "ai://agent/victim"
        assert verify_envelope(tampered, secret) is False

    def test_verify_tampered_body(
        self, signed_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        tampered = copy.deepcopy(signed_envelope)
        tampered.body = {"malicious": True}
        assert verify_envelope(tampered, secret) is False

    def test_verify_tampered_object_refs(
        self, signed_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        tampered = copy.deepcopy(signed_envelope)
        tampered.object_refs = ["ai://intent/evil"]
        assert verify_envelope(tampered, secret) is False

    def test_verify_tampered_nonce(
        self, signed_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        tampered = copy.deepcopy(signed_envelope)
        tampered.nonce = "tampered-nonce"
        assert verify_envelope(tampered, secret) is False

    def test_verify_tampered_created_at(
        self, signed_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        tampered = copy.deepcopy(signed_envelope)
        tampered.created_at = "2099-01-01T00:00:00.000000Z"
        assert verify_envelope(tampered, secret) is False

    def test_round_trip_sign_and_verify(
        self, unsigned_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        env = sign_envelope(unsigned_envelope, secret)
        assert verify_envelope(env, secret) is True
        # Verify again (idempotent)
        assert verify_envelope(env, secret) is True

    def test_sign_returns_same_object(
        self, unsigned_envelope: ProtocolEnvelope, secret: bytes
    ) -> None:
        result = sign_envelope(unsigned_envelope, secret)
        assert result is unsigned_envelope


# ---------------------------------------------------------------------------
# Test: envelope_to_dict and envelope_from_dict
# ---------------------------------------------------------------------------


class TestDictConversion:
    def test_to_dict(self, signed_envelope: ProtocolEnvelope) -> None:
        d = envelope_to_dict(signed_envelope)
        assert isinstance(d, dict)
        assert d["envelope_id"] == signed_envelope.envelope_id
        assert d["protocol"] == signed_envelope.protocol
        assert d["message_type"] == signed_envelope.message_type
        assert d["sender_ref"] == signed_envelope.sender_ref
        assert d["recipient_ref"] == signed_envelope.recipient_ref
        assert d["body"] == signed_envelope.body
        assert d["object_refs"] == signed_envelope.object_refs
        assert d["nonce"] == signed_envelope.nonce
        assert d["created_at"] == signed_envelope.created_at
        assert d["signature"] == signed_envelope.signature

    def test_from_dict(self, signed_envelope: ProtocolEnvelope) -> None:
        d = envelope_to_dict(signed_envelope)
        restored = envelope_from_dict(d)
        assert restored == signed_envelope

    def test_round_trip_dict(self, signed_envelope: ProtocolEnvelope) -> None:
        d = envelope_to_dict(signed_envelope)
        restored = envelope_from_dict(d)
        assert restored.envelope_id == signed_envelope.envelope_id
        assert restored.protocol == signed_envelope.protocol
        assert restored.message_type == signed_envelope.message_type
        assert restored.sender_ref == signed_envelope.sender_ref
        assert restored.recipient_ref == signed_envelope.recipient_ref
        assert restored.body == signed_envelope.body
        assert restored.object_refs == signed_envelope.object_refs
        assert restored.nonce == signed_envelope.nonce
        assert restored.created_at == signed_envelope.created_at
        assert restored.signature == signed_envelope.signature

    def test_from_dict_invalid_protocol(self, signed_envelope: ProtocolEnvelope) -> None:
        d = envelope_to_dict(signed_envelope)
        d["protocol"] = "unknown"
        with pytest.raises(InvalidProtocolError):
            envelope_from_dict(d)

    def test_from_dict_invalid_sender_ref(self, signed_envelope: ProtocolEnvelope) -> None:
        d = envelope_to_dict(signed_envelope)
        d["sender_ref"] = "bad://ref"
        with pytest.raises(InvalidReferenceError):
            envelope_from_dict(d)

    def test_from_dict_invalid_recipient_ref(self, signed_envelope: ProtocolEnvelope) -> None:
        d = envelope_to_dict(signed_envelope)
        d["recipient_ref"] = "also-bad"
        with pytest.raises(InvalidReferenceError):
            envelope_from_dict(d)

    def test_from_dict_invalid_object_refs(self, signed_envelope: ProtocolEnvelope) -> None:
        d = envelope_to_dict(signed_envelope)
        d["object_refs"] = ["ai://unknown/foo"]
        with pytest.raises(InvalidReferenceError):
            envelope_from_dict(d)

    def test_json_serialization_round_trip(self, signed_envelope: ProtocolEnvelope) -> None:
        d = envelope_to_dict(signed_envelope)
        json_str = json.dumps(d, sort_keys=True)
        loaded = json.loads(json_str)
        restored = envelope_from_dict(loaded)
        assert restored == signed_envelope


# ---------------------------------------------------------------------------
# Test: Full round-trip with signing
# ---------------------------------------------------------------------------


class TestFullRoundTrip:
    def test_create_sign_verify(
        self,
        valid_sender_ref: str,
        valid_recipient_ref: str,
        valid_body: dict,
        valid_object_refs: list,
        secret: bytes,
    ) -> None:
        env = create_envelope(
            protocol="contract",
            message_type="contract.propose",
            sender_ref=valid_sender_ref,
            recipient_ref=valid_recipient_ref,
            body=valid_body,
            object_refs=valid_object_refs,
        )
        assert env.signature == ""
        sign_envelope(env, secret)
        assert env.signature != ""
        assert verify_envelope(env, secret) is True

    def test_create_sign_dict_restore_verify(
        self,
        valid_sender_ref: str,
        valid_recipient_ref: str,
        valid_body: dict,
        secret: bytes,
    ) -> None:
        env = create_envelope(
            protocol="proof",
            message_type="proof.submit",
            sender_ref=valid_sender_ref,
            recipient_ref=valid_recipient_ref,
            body=valid_body,
        )
        sign_envelope(env, secret)
        d = envelope_to_dict(env)
        restored = envelope_from_dict(d)
        assert verify_envelope(restored, secret) is True

    def test_tamper_after_dict_round_trip(
        self,
        valid_sender_ref: str,
        valid_recipient_ref: str,
        valid_body: dict,
        secret: bytes,
    ) -> None:
        env = create_envelope(
            protocol="mesh",
            message_type="mesh.route",
            sender_ref=valid_sender_ref,
            recipient_ref=valid_recipient_ref,
            body=valid_body,
        )
        sign_envelope(env, secret)
        d = envelope_to_dict(env)
        d["body"]["extra"] = "malicious"
        restored = envelope_from_dict(d)
        assert verify_envelope(restored, secret) is False


# ---------------------------------------------------------------------------
# Test: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_body(self, valid_sender_ref: str, valid_recipient_ref: str, secret: bytes) -> None:
        env = create_envelope(
            protocol="intent",
            message_type="test",
            sender_ref=valid_sender_ref,
            recipient_ref=valid_recipient_ref,
            body={},
        )
        sign_envelope(env, secret)
        assert verify_envelope(env, secret) is True

    def test_nested_body(self, valid_sender_ref: str, valid_recipient_ref: str, secret: bytes) -> None:
        body = {
            "level1": {
                "level2": [1, 2, {"key": "value"}],
                "sorted": True,
            },
            "a": 1,
            "z": 26,
        }
        env = create_envelope(
            protocol="capsule",
            message_type="test",
            sender_ref=valid_sender_ref,
            recipient_ref=valid_recipient_ref,
            body=body,
        )
        sign_envelope(env, secret)
        assert verify_envelope(env, secret) is True

    def test_deterministic_signing(self, unsigned_envelope: ProtocolEnvelope, secret: bytes) -> None:
        env1 = sign_envelope(copy.deepcopy(unsigned_envelope), secret)
        env2 = sign_envelope(copy.deepcopy(unsigned_envelope), secret)
        assert env1.signature == env2.signature

    def test_verify_without_signature(self, unsigned_envelope: ProtocolEnvelope, secret: bytes) -> None:
        assert verify_envelope(unsigned_envelope, secret) is False

    def test_verify_empty_signature_string(self, unsigned_envelope: ProtocolEnvelope, secret: bytes) -> None:
        unsigned_envelope.signature = ""
        assert verify_envelope(unsigned_envelope, secret) is False
