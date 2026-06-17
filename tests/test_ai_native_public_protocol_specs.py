"""
Tests for the AI-native public protocol specifications.

This module tests the public protocol envelope, object reference,
and event envelope specifications that third parties would use
to interoperate without private implementation knowledge.
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    is_object_ref,
    normalize_object_ref,
    ObjectRef,
    InvalidObjectRefError,
    UnknownKindError,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
    ProtocolEnvelope,
    InvalidProtocolError,
    InvalidReferenceError,
    SignatureVerificationError,
    VALID_PROTOCOLS,
)
from agent_environment_lab.ai_native.event_envelope import (
    normalize_event,
    NormalizedEventEnvelope,
    generate_correlation_id,
)


# ---------------------------------------------------------------------------
# Object Reference Tests
# ---------------------------------------------------------------------------


class TestObjectRef:
    def test_make_valid_ref(self) -> None:
        """Success: create a valid object reference."""
        ref = make_object_ref("agent", "test-1")
        assert ref == "ai://agent/test-1"

    def test_make_ref_unknown_kind(self) -> None:
        """Failure: unknown kind raises UnknownKindError."""
        with pytest.raises(UnknownKindError, match="unknown"):
            make_object_ref("unknown", "id")

    def test_make_ref_empty_id(self) -> None:
        """Failure: empty id raises ValueError."""
        with pytest.raises(ValueError, match="non-empty"):
            make_object_ref("agent", "")

    def test_make_ref_invalid_id_chars(self) -> None:
        """Failure: id with invalid characters raises ValueError."""
        with pytest.raises(ValueError, match="invalid characters"):
            make_object_ref("agent", "a/b")
        with pytest.raises(ValueError, match="invalid characters"):
            make_object_ref("agent", "a?b")
        with pytest.raises(ValueError, match="invalid characters"):
            make_object_ref("agent", "a#b")
        with pytest.raises(ValueError, match="invalid characters"):
            make_object_ref("agent", "..")

    def test_parse_valid_ref(self) -> None:
        """Success: parse a valid object reference."""
        parsed = parse_object_ref("ai://agent/test-1")
        assert parsed.kind == "agent"
        assert parsed.object_id == "test-1"

    def test_parse_invalid_scheme(self) -> None:
        """Failure: invalid scheme raises InvalidObjectRefError."""
        with pytest.raises(InvalidObjectRefError, match="must start with 'ai://'"):
            parse_object_ref("http://agent/x")

    def test_parse_missing_kind(self) -> None:
        """Failure: missing kind raises InvalidObjectRefError."""
        with pytest.raises(InvalidObjectRefError, match="kind is empty"):
            parse_object_ref("ai:///x")

    def test_parse_unknown_kind(self) -> None:
        """Failure: unknown kind raises UnknownKindError."""
        with pytest.raises(UnknownKindError, match="unknown"):
            parse_object_ref("ai://unknown/x")

    def test_parse_extra_segments(self) -> None:
        """Failure: extra path segments raises InvalidObjectRefError."""
        with pytest.raises(InvalidObjectRefError, match="extra path segments"):
            parse_object_ref("ai://agent/a/b")

    def test_parse_query_string(self) -> None:
        """Failure: query string raises InvalidObjectRefError."""
        with pytest.raises(InvalidObjectRefError, match="query strings"):
            parse_object_ref("ai://agent/a?b=1")

    def test_parse_fragment(self) -> None:
        """Failure: fragment raises InvalidObjectRefError."""
        with pytest.raises(InvalidObjectRefError, match="fragments"):
            parse_object_ref("ai://agent/a#section")

    def test_parse_path_traversal(self) -> None:
        """Failure: path traversal raises InvalidObjectRefError."""
        with pytest.raises(InvalidObjectRefError, match="path traversal"):
            parse_object_ref("ai://agent/../secret")

    def test_is_object_ref_valid(self) -> None:
        """Success: is_object_ref returns True for valid ref."""
        assert is_object_ref("ai://agent/test-1") is True

    def test_is_object_ref_invalid(self) -> None:
        """Success: is_object_ref returns False for invalid ref."""
        assert is_object_ref("invalid") is False
        assert is_object_ref("ai://unknown/x") is False

    def test_normalize_object_ref(self) -> None:
        """Success: normalize returns canonical form."""
        normalized = normalize_object_ref("ai://agent/test-1")
        assert normalized == "ai://agent/test-1"

    def test_object_ref_dataclass(self) -> None:
        """Success: ObjectRef dataclass works correctly."""
        ref = ObjectRef(kind="agent", object_id="test-1")
        assert str(ref) == "ai://agent/test-1"
        assert repr(ref) == "ObjectRef(kind='agent', object_id='test-1')"

    def test_all_valid_kinds(self) -> None:
        """Success: all known schema kinds produce valid refs."""
        kinds = [
            "principal", "intent", "capsule", "capability", "agent",
            "instrument", "contract", "proof", "event", "memory",
            "constraint", "resource", "route", "commit",
        ]
        for kind in kinds:
            ref = make_object_ref(kind, "test-id")
            assert ref.startswith(f"ai://{kind}/")
            parsed = parse_object_ref(ref)
            assert parsed.kind == kind
            assert parsed.object_id == "test-id"


# ---------------------------------------------------------------------------
# Protocol Envelope Tests
# ---------------------------------------------------------------------------


class TestProtocolEnvelope:
    def test_create_valid_envelope(self) -> None:
        """Success: create a valid protocol envelope."""
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"data": 42},
        )
        assert env.protocol == "agent_port"
        assert env.message_type == "ping"
        assert env.sender_ref == "ai://agent/alice"
        assert env.recipient_ref == "ai://agent/bob"
        assert env.body["data"] == 42
        assert env.signature == ""
        assert env.envelope_id != ""

    def test_create_envelope_unknown_protocol(self) -> None:
        """Failure: unknown protocol raises InvalidProtocolError."""
        with pytest.raises(InvalidProtocolError, match="unknown"):
            create_envelope(
                protocol="unknown",
                message_type="t",
                sender_ref="ai://agent/a",
                recipient_ref="ai://agent/b",
                body={},
            )

    def test_create_envelope_invalid_sender_ref(self) -> None:
        """Failure: invalid sender ref raises InvalidReferenceError."""
        with pytest.raises(InvalidReferenceError, match="sender_ref"):
            create_envelope(
                protocol="agent_port",
                message_type="t",
                sender_ref="invalid",
                recipient_ref="ai://agent/b",
                body={},
            )

    def test_create_envelope_invalid_recipient_ref(self) -> None:
        """Failure: invalid recipient ref raises InvalidReferenceError."""
        with pytest.raises(InvalidReferenceError, match="recipient_ref"):
            create_envelope(
                protocol="agent_port",
                message_type="t",
                sender_ref="ai://agent/a",
                recipient_ref="invalid",
                body={},
            )

    def test_create_envelope_invalid_object_refs(self) -> None:
        """Failure: invalid object_refs raises InvalidReferenceError."""
        with pytest.raises(InvalidReferenceError, match="object_refs"):
            create_envelope(
                protocol="agent_port",
                message_type="t",
                sender_ref="ai://agent/a",
                recipient_ref="ai://agent/b",
                body={},
                object_refs=["invalid"],
            )

    def test_sign_and_verify_envelope(self) -> None:
        """Success: sign and verify an envelope."""
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"data": 42},
        )
        secret = b"test-secret-32-bytes-long-for-hmac!!"
        signed = sign_envelope(env, secret)
        assert signed.signature != ""
        assert verify_envelope(signed, secret) is True

    def test_verify_wrong_secret(self) -> None:
        """Failure: verify with wrong secret returns False."""
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"data": 42},
        )
        secret = b"correct-secret-32-bytes-long-for-hmac!!"
        wrong_secret = b"wrong-secret-32-bytes-long-for-hmac!!!"
        signed = sign_envelope(env, secret)
        assert verify_envelope(signed, wrong_secret) is False

    def test_verify_unsigned_envelope(self) -> None:
        """Failure: verify unsigned envelope returns False."""
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"data": 42},
        )
        secret = b"secret"
        assert verify_envelope(env, secret) is False

    def test_envelope_to_dict_roundtrip(self) -> None:
        """Success: envelope_to_dict and envelope_from_dict roundtrip."""
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"data": 42},
            object_refs=["ai://capsule/cap-1"],
        )
        secret = b"test-secret-32-bytes-long-for-hmac!!"
        signed = sign_envelope(env, secret)

        data = envelope_to_dict(signed)
        restored = envelope_from_dict(data)
        assert restored.protocol == signed.protocol
        assert restored.message_type == signed.message_type
        assert restored.sender_ref == signed.sender_ref
        assert restored.recipient_ref == signed.recipient_ref
        assert restored.body == signed.body
        assert restored.object_refs == signed.object_refs
        assert restored.signature == signed.signature
        assert verify_envelope(restored, secret) is True

    def test_envelope_from_dict_invalid_protocol(self) -> None:
        """Failure: envelope_from_dict with unknown protocol raises."""
        with pytest.raises(InvalidProtocolError, match="unknown"):
            envelope_from_dict({
                "protocol": "unknown",
                "sender_ref": "ai://agent/a",
                "recipient_ref": "ai://agent/b",
            })

    def test_envelope_from_dict_invalid_ref(self) -> None:
        """Failure: envelope_from_dict with invalid ref raises."""
        with pytest.raises(InvalidReferenceError):
            envelope_from_dict({
                "protocol": "agent_port",
                "sender_ref": "invalid",
                "recipient_ref": "ai://agent/b",
            })

    def test_all_valid_protocols(self) -> None:
        """Success: all valid protocols can create envelopes."""
        for protocol in VALID_PROTOCOLS:
            env = create_envelope(
                protocol=protocol,
                message_type="test",
                sender_ref="ai://agent/a",
                recipient_ref="ai://agent/b",
                body={},
            )
            assert env.protocol == protocol

    def test_envelope_with_nonce_and_created_at(self) -> None:
        """Success: envelope with explicit nonce and created_at."""
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={},
            nonce="custom-nonce",
            created_at="2025-01-01T00:00:00Z",
        )
        assert env.nonce == "custom-nonce"
        assert env.created_at == "2025-01-01T00:00:00Z"


# ---------------------------------------------------------------------------
# Event Envelope Tests
# ---------------------------------------------------------------------------


class TestEventEnvelope:
    def test_normalize_event(self) -> None:
        """Success: normalize an event with all fields."""
        event = normalize_event(
            event_type="test.event",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="ai://capsule/cap-1",
            authority_ref="ai://capability/cap-1",
            evidence={"result": "ok"},
            before_state={"count": 0},
            after_state={"count": 1},
            verifier="v1",
            passed=True,
            metadata={"source": "test"},
        )
        assert event.event_type == "test.event"
        assert event.actor_id == "agent-1"
        assert event.intent_id == "intent-1"
        assert event.object_ref == "ai://capsule/cap-1"
        assert event.authority_ref == "ai://capability/cap-1"
        assert event.evidence["result"] == "ok"
        assert event.before_state["count"] == 0
        assert event.after_state["count"] == 1
        assert event.verifier == "v1"
        assert event.passed is True
        assert event.metadata["source"] == "test"
        assert event.correlation_id != ""
        assert event.event_id != ""
        assert event.created_at != ""

    def test_normalize_event_minimal(self) -> None:
        """Success: normalize an event with minimal fields."""
        event = normalize_event(
            event_type="test",
            actor_id="a",
            intent_id="i",
            object_ref="ai://capsule/c",
            authority_ref="ai://capability/c",
        )
        assert event.event_type == "test"
        assert event.actor_id == "a"
        assert event.evidence == {}
        assert event.before_state == {}
        assert event.after_state == {}
        assert event.verifier == ""
        assert event.passed is None

    def test_normalize_event_correlation_id(self) -> None:
        """Success: correlation_id is stored in metadata."""
        event = normalize_event(
            event_type="test",
            actor_id="a",
            intent_id="i",
            object_ref="ai://capsule/c",
            authority_ref="ai://capability/c",
        )
        assert event.metadata["correlation_id"] == event.correlation_id

    def test_normalize_event_explicit_correlation_id(self) -> None:
        """Success: explicit correlation_id is preserved."""
        event = normalize_event(
            event_type="test",
            actor_id="a",
            intent_id="i",
            object_ref="ai://capsule/c",
            authority_ref="ai://capability/c",
            correlation_id="custom-correlation",
        )
        assert event.correlation_id == "custom-correlation"
        assert event.metadata["correlation_id"] == "custom-correlation"

    def test_generate_correlation_id(self) -> None:
        """Success: generate_correlation_id returns a non-empty string."""
        cid = generate_correlation_id()
        assert cid != ""
        assert isinstance(cid, str)

    def test_normalized_event_envelope_dataclass(self) -> None:
        """Success: NormalizedEventEnvelope dataclass works."""
        event = NormalizedEventEnvelope(
            event_id="e1",
            event_type="test",
            actor_id="a",
            intent_id="i",
            object_ref="ai://capsule/c",
            authority_ref="ai://capability/c",
        )
        assert event.event_id == "e1"
        assert event.event_type == "test"
        assert event.actor_id == "a"
        assert event.intent_id == "i"
        assert event.object_ref == "ai://capsule/c"
        assert event.authority_ref == "ai://capability/c"
        assert event.evidence == {}
        assert event.before_state == {}
        assert event.after_state == {}
        assert event.verifier == ""
        assert event.passed is None
        assert event.created_at == ""
        assert event.metadata == {}
        assert event.correlation_id == ""
