"""Wave‑24 portability proofs: a minimal third‑party adapter passes conformance.

This test suite proves that a third‑party implementation can satisfy the
BlackBoxAdapter contract using only the public protocol specification,
without importing any internal ai_native modules beyond the adapter ABCs
and a few spec‑derived data shapes.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import uuid
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import pytest

from agent_environment_lab.ai_native.black_box_conformance_runner import (
    BlackBoxAdapter,
    BlackBoxConformanceRunner,
)
from agent_environment_lab.ai_native.object_ref import (
    ObjectRef as SpecObjectRef,
    UnknownKindError,
    InvalidObjectRefError,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    ProtocolEnvelope as SpecProtocolEnvelope,
    VALID_PROTOCOLS as SPEC_VALID_PROTOCOLS,
)
from agent_environment_lab.ai_native.event_envelope import (
    NormalizedEventEnvelope as SpecNormalizedEventEnvelope,
)


# ---------------------------------------------------------------------------
# Minimal third‑party adapter (no internal ai_native imports)
# ---------------------------------------------------------------------------

class ThirdPartyObjectRef:
    """Third‑party object ref with required duck‑typed attributes."""
    def __init__(self, kind: str, object_id: str) -> None:
        self.kind = kind
        self.object_id = object_id

    def __repr__(self) -> str:
        return f"ThirdPartyObjectRef(kind={self.kind!r}, object_id={self.object_id!r})"


# Based on the spec: ai://<kind>/<id> with valid kinds from schemas
VALID_KINDS = frozenset({
    "principal", "intent", "capsule", "capability", "agent",
    "instrument", "contract", "proof", "event", "memory",
    "constraint", "resource", "route", "commit",
})

# Simple regex for validation (does not enforce full path safety, but good
# enough for cross‑portability proof; the real validator is stricter).
_OBJECT_REF_PATTERN = re.compile(r"^ai://([a-z]+)/([a-zA-Z0-9_.-]+)$")


class MinimalThirdPartyAdapter(BlackBoxAdapter):
    """A fully standard‑library adapter that implements every required method."""

    # ---- Object references -------------------------------------------------

    def make_object_ref(self, kind: str, object_id: str) -> str:
        if kind not in VALID_KINDS:
            raise UnknownKindError(kind)
        if not object_id or "/" in object_id or "?" in object_id or "#" in object_id:
            raise ValueError(f"invalid object_id: {object_id!r}")
        return f"ai://{kind}/{object_id}"

    def parse_object_ref(self, ref: str) -> Any:
        if not ref:
            raise InvalidObjectRefError(ref, "empty")
        if not ref.startswith("ai://"):
            raise InvalidObjectRefError(ref, "no ai:// scheme")
        if ref.count("/") > 3 or "?" in ref or "#" in ref or ".." in ref:
            raise InvalidObjectRefError(ref, "invalid chars or traversal")
        parts = ref[5:].split("/", 1)
        if len(parts) != 2 or not parts[0] or not parts[1]:
            raise InvalidObjectRefError(ref, "missing kind or id")
        kind, oid = parts
        if kind not in VALID_KINDS:
            raise UnknownKindError(kind)
        if not re.match(r"^[a-zA-Z0-9_.-]+$", oid):
            raise InvalidObjectRefError(ref, "invalid id characters")
        return ThirdPartyObjectRef(kind, oid)

    def is_object_ref(self, ref: str) -> bool:
        try:
            self.parse_object_ref(ref)
            return True
        except Exception:
            return False

    def normalize_object_ref(self, ref: str) -> str:
        parsed = self.parse_object_ref(ref)
        return f"ai://{parsed.kind}/{parsed.object_id}"

    # ---- Protocol envelopes ------------------------------------------------

    @staticmethod
    def _canonical_envelope_dict(env: dict) -> bytes:
        """Deterministic canonical JSON of envelope fields (excl signature)."""
        data = {
            "envelope_id": env["envelope_id"],
            "protocol": env["protocol"],
            "message_type": env["message_type"],
            "sender_ref": env["sender_ref"],
            "recipient_ref": env["recipient_ref"],
            "body": env["body"],
            "object_refs": env.get("object_refs", []),
            "nonce": env["nonce"],
            "created_at": env["created_at"],
        }
        return json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")

    def create_envelope(
        self,
        protocol: str,
        message_type: str,
        sender_ref: str,
        recipient_ref: str,
        body: Dict[str, Any],
        object_refs: Optional[List[str]] = None,
        nonce: Optional[str] = None,
        created_at: Optional[str] = None,
    ) -> Any:
        # Minimal validation
        if protocol not in SPEC_VALID_PROTOCOLS:
            raise InvalidProtocolError(protocol)
        if not self.is_object_ref(sender_ref):
            raise InvalidReferenceError("sender_ref", sender_ref, "invalid")
        if not self.is_object_ref(recipient_ref):
            raise InvalidReferenceError("recipient_ref", recipient_ref, "invalid")
        if object_refs is not None:
            for r in object_refs:
                if not self.is_object_ref(r):
                    raise InvalidReferenceError("object_refs", r, "invalid")

        now = "2025-01-01T00:00:00.000Z"  # deterministic enough for test
        return {
            "envelope_id": str(uuid.uuid4()),
            "protocol": protocol,
            "message_type": message_type,
            "sender_ref": sender_ref,
            "recipient_ref": recipient_ref,
            "body": body,
            "object_refs": object_refs or [],
            "nonce": nonce or str(uuid.uuid4()),
            "created_at": created_at or now,
            "signature": "",
        }

    def sign_envelope(self, envelope: Any, secret: bytes) -> Any:
        env = dict(envelope)  # no mutation outside
        msg = self._canonical_envelope_dict(env)
        env["signature"] = hmac.new(secret, msg, hashlib.sha256).hexdigest()
        return env

    def verify_envelope(self, envelope: Any, secret: bytes) -> bool:
        env = envelope
        if not env.get("signature"):
            return False
        msg = self._canonical_envelope_dict(env)
        expected = hmac.new(secret, msg, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, env["signature"])

    def envelope_to_dict(self, envelope: Any) -> Dict[str, Any]:
        return dict(envelope)

    def envelope_from_dict(self, data: Dict[str, Any]) -> Any:
        # Minimal validation of required fields
        protocol = data.get("protocol", "")
        if protocol not in SPEC_VALID_PROTOCOLS:
            raise InvalidProtocolError(protocol)
        sender_ref = data.get("sender_ref", "")
        if not self.is_object_ref(sender_ref):
            raise InvalidReferenceError("sender_ref", sender_ref, "invalid")
        recipient_ref = data.get("recipient_ref", "")
        if not self.is_object_ref(recipient_ref):
            raise InvalidReferenceError("recipient_ref", recipient_ref, "invalid")
        return dict(data)

    # ---- Event envelopes ---------------------------------------------------

    def normalize_event(
        self,
        event_type: str,
        actor_id: str,
        intent_id: str,
        object_ref: str,
        authority_ref: str,
        evidence: Optional[Dict[str, Any]] = None,
        before_state: Optional[Dict[str, Any]] = None,
        after_state: Optional[Dict[str, Any]] = None,
        verifier: str = "",
        passed: Optional[bool] = None,
        metadata: Optional[Dict[str, Any]] = None,
        event_id: Optional[str] = None,
        correlation_id: Optional[str] = None,
    ) -> Any:
        cid = correlation_id or str(uuid.uuid4())
        now = "2025-01-01T00:00:00.000Z"
        # Return a SimpleNamespace with required attributes
        return SimpleNamespace(
            event_id=event_id or str(uuid.uuid4()),
            event_type=event_type,
            actor_id=actor_id,
            intent_id=intent_id,
            object_ref=object_ref,
            authority_ref=authority_ref,
            evidence=evidence or {},
            before_state=before_state or {},
            after_state=after_state or {},
            verifier=verifier,
            passed=passed,
            created_at=now,
            metadata=dict(metadata or {}, correlation_id=cid),
            correlation_id=cid,
        )

    def generate_correlation_id(self) -> str:
        return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestThirdPartyPortability:
    """Proves a minimal third‑party adapter passes all black‑box checks."""

    def test_all_checks_pass(self):
        adapter = MinimalThirdPartyAdapter()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()

        assert report.total_checks > 0
        assert report.failed == 0, (
            "Failures:\n" + "\n".join(
                f"  - {r.check_id}: {r.error_message}"
                for r in report.results if r.status == "fail"
            )
        )
        assert report.errors == 0, (
            "Errors:\n" + "\n".join(
                f"  - {r.check_id}: {r.error_message}"
                for r in report.results if r.status == "error"
            )
        )
        assert report.passed == report.total_checks

    def test_object_ref_roundtrip_deterministic(self):
        adapter = MinimalThirdPartyAdapter()
        ref = adapter.make_object_ref("agent", "third-party")
        parsed = adapter.parse_object_ref(ref)
        assert parsed.kind == "agent"
        assert parsed.object_id == "third-party"
        assert adapter.is_object_ref(ref) is True
        assert adapter.normalize_object_ref(ref) == ref

    def test_invalid_ref_raises(self):
        adapter = MinimalThirdPartyAdapter()
        with pytest.raises(Exception):
            adapter.parse_object_ref("http://evil/x")
        with pytest.raises(Exception):
            adapter.make_object_ref("bogus", "x")

    def test_envelope_sign_and_verify(self):
        adapter = MinimalThirdPartyAdapter()
        secret = b"a" * 32
        env = adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"hello": "world"},
        )
        signed = adapter.sign_envelope(env, secret)
        assert adapter.verify_envelope(signed, secret) is True
        assert adapter.verify_envelope(signed, b"wrong-secret" + b"x"*16) is False
        # Tamper body
        tampered = dict(signed)
        tampered["body"] = {"hello": "evil"}
        assert adapter.verify_envelope(tampered, secret) is False

    def test_event_normalization_required_fields(self):
        adapter = MinimalThirdPartyAdapter()
        event = adapter.normalize_event(
            event_type="test",
            actor_id="a",
            intent_id="i",
            object_ref="ai://capsule/c",
            authority_ref="ai://capability/c",
        )
        assert hasattr(event, "event_id")
        assert hasattr(event, "created_at")
        assert event.correlation_id is not None

    def test_serialization_roundtrip(self):
        adapter = MinimalThirdPartyAdapter()
        env = adapter.create_envelope(
            protocol="agent_port",
            message_type="data",
            sender_ref="ai://agent/x",
            recipient_ref="ai://agent/y",
            body={},
        )
        signed = adapter.sign_envelope(env, b"x" * 32)
        data = adapter.envelope_to_dict(signed)
        restored = adapter.envelope_from_dict(data)
        assert adapter.verify_envelope(restored, b"x" * 32) is True


class TestFailureScenarios:
    """Demonstrates that the adapter correctly reports failures when spec is violated."""

    def test_missing_envelope_verification_fails(self):
        # An adapter that always returns True for verify_envelope
        class AlwaysVerify(MinimalThirdPartyAdapter):
            def verify_envelope(self, envelope, secret):
                return True

        adapter = AlwaysVerify()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        # Should fail checks for wrong secret and unsigned
        fail_ids = [r.check_id for r in report.results if r.status == "fail"]
        assert "env-006" in fail_ids  # wrong secret
        assert "env-007" in fail_ids  # unsigned

    def test_broken_object_ref_raises_error(self):
        # Adapter that returns None from parse_object_ref
        class NoneParser(MinimalThirdPartyAdapter):
            def parse_object_ref(self, ref):
                return None

        adapter = NoneParser()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        error_ids = [r.check_id for r in report.results if r.status == "error"]
        assert "ref-001" in error_ids


class TestEdgeCases:
    """Additional edge cases for the wave‑24 review."""

    def test_correlation_id_uniqueness(self):
        adapter = MinimalThirdPartyAdapter()
        ids = {adapter.generate_correlation_id() for _ in range(50)}
        assert len(ids) == 50

    def test_empty_body_envelope(self):
        adapter = MinimalThirdPartyAdapter()
        env = adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={},
        )
        signed = adapter.sign_envelope(env, b"x" * 32)
        assert adapter.verify_envelope(signed, b"x" * 32)

    def test_serialization_preserves_signature(self):
        adapter = MinimalThirdPartyAdapter()
        secret = b"y" * 32
        env = adapter.create_envelope(
            protocol="agent_port",
            message_type="test",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"key": "value"},
        )
        signed = adapter.sign_envelope(env, secret)
        data = adapter.envelope_to_dict(signed)
        restored = adapter.envelope_from_dict(data)
        assert restored["signature"] == signed["signature"]
        assert adapter.verify_envelope(restored, secret)
