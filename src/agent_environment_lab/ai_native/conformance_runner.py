"""
Conformance runner for AI-native protocol specifications.

Provides a standalone runner that third parties can use to verify
their implementations conform to the AI-native protocol specifications
(object references, protocol envelopes, event envelopes, proof model).

The runner executes a suite of conformance checks and produces a
detailed report of pass/fail results with evidence.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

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
    VALID_PROTOCOLS,
)
from agent_environment_lab.ai_native.event_envelope import (
    normalize_event,
    NormalizedEventEnvelope,
    generate_correlation_id,
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
    Evidence,
    Witness,
    VerifierResult,
    Scope,
    aggregate_confidence,
    proofs_all_passed,
    proofs_any_failed,
    filter_proofs_by_scope,
    filter_proofs_by_state,
    InvalidStateTransitionError,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

CONFORMANCE_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ConformanceError(Exception):
    """Base exception for conformance runner errors."""
    pass


class CheckFailedError(ConformanceError):
    """Raised when a conformance check fails."""
    pass


class InvalidCheckError(ConformanceError):
    """Raised when an invalid check is requested."""
    pass


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class CheckStatus(Enum):
    """Status of a single conformance check."""
    PASS = "pass"
    FAIL = "fail"
    SKIP = "skip"
    ERROR = "error"


class ConformanceLevel(Enum):
    """Conformance level for a check suite."""
    CORE = "core"
    FULL = "full"
    EXTENDED = "extended"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class CheckResult:
    """Result of a single conformance check."""
    check_id: str
    name: str
    description: str
    status: str  # CheckStatus value
    evidence: dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    duration_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckResult:
        return cls(**data)


@dataclass
class ConformanceReport:
    """Report from a conformance run."""
    report_id: str
    timestamp: str
    conformance_version: str
    level: str  # ConformanceLevel value
    total_checks: int = 0
    passed: int = 0
    failed: int = 0
    skipped: int = 0
    errors: int = 0
    results: list[dict[str, Any]] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ConformanceReport:
        return cls(**data)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> ConformanceReport:
        data = json.loads(json_str)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Check definitions
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# ConformanceRunner
# ---------------------------------------------------------------------------


class ConformanceRunner:
    """
    Standalone conformance runner for AI-native protocol specifications.

    Third parties can instantiate this runner and call run() to execute
    a suite of conformance checks against their implementations.

    The runner produces a ConformanceReport with detailed pass/fail results.
    """

    def __init__(self, level: str = ConformanceLevel.CORE.value) -> None:
        if level not in {e.value for e in ConformanceLevel}:
            raise ValueError(f"Invalid conformance level: {level!r}. Must be one of: {[e.value for e in ConformanceLevel]}")
        self._level = level
        self._checks: list[dict[str, Any]] = []
        self._register_checks()

    def _register_checks(self) -> None:
        """Register all conformance checks based on level."""
        # Core checks (always run)
        self._checks.extend([
            {
                "check_id": "object-ref-001",
                "name": "make_object_ref creates valid reference",
                "description": "Verify that make_object_ref produces a correctly formatted ai:// reference.",
                "fn": self._check_make_object_ref_valid,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-002",
                "name": "parse_object_ref parses valid reference",
                "description": "Verify that parse_object_ref correctly parses a valid ai:// reference.",
                "fn": self._check_parse_object_ref_valid,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-003",
                "name": "is_object_ref validates correct references",
                "description": "Verify that is_object_ref returns True for valid references and False for invalid ones.",
                "fn": self._check_is_object_ref,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-004",
                "name": "normalize_object_ref returns canonical form",
                "description": "Verify that normalize_object_ref returns a canonical reference string.",
                "fn": self._check_normalize_object_ref,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-005",
                "name": "make_object_ref rejects unknown kind",
                "description": "Verify that make_object_ref raises UnknownKindError for unknown kinds.",
                "fn": self._check_make_object_ref_unknown_kind,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-006",
                "name": "make_object_ref rejects empty id",
                "description": "Verify that make_object_ref raises ValueError for empty id.",
                "fn": self._check_make_object_ref_empty_id,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-007",
                "name": "parse_object_ref rejects invalid scheme",
                "description": "Verify that parse_object_ref raises InvalidObjectRefError for invalid scheme.",
                "fn": self._check_parse_object_ref_invalid_scheme,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-008",
                "name": "parse_object_ref rejects extra segments",
                "description": "Verify that parse_object_ref rejects references with extra path segments.",
                "fn": self._check_parse_object_ref_extra_segments,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-009",
                "name": "parse_object_ref rejects query strings",
                "description": "Verify that parse_object_ref rejects references with query strings.",
                "fn": self._check_parse_object_ref_query_string,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-010",
                "name": "parse_object_ref rejects fragments",
                "description": "Verify that parse_object_ref rejects references with fragments.",
                "fn": self._check_parse_object_ref_fragment,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "object-ref-011",
                "name": "parse_object_ref rejects path traversal",
                "description": "Verify that parse_object_ref rejects references with path traversal.",
                "fn": self._check_parse_object_ref_path_traversal,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "protocol-env-001",
                "name": "create_envelope creates valid envelope",
                "description": "Verify that create_envelope produces a correctly structured ProtocolEnvelope.",
                "fn": self._check_create_envelope_valid,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "protocol-env-002",
                "name": "create_envelope rejects unknown protocol",
                "description": "Verify that create_envelope raises InvalidProtocolError for unknown protocols.",
                "fn": self._check_create_envelope_unknown_protocol,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "protocol-env-003",
                "name": "create_envelope rejects invalid sender ref",
                "description": "Verify that create_envelope raises InvalidReferenceError for invalid sender ref.",
                "fn": self._check_create_envelope_invalid_sender,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "protocol-env-004",
                "name": "create_envelope rejects invalid recipient ref",
                "description": "Verify that create_envelope raises InvalidReferenceError for invalid recipient ref.",
                "fn": self._check_create_envelope_invalid_recipient,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "protocol-env-005",
                "name": "sign_envelope produces valid signature",
                "description": "Verify that sign_envelope sets a non-empty signature.",
                "fn": self._check_sign_envelope_valid,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "protocol-env-006",
                "name": "verify_envelope verifies correct signature",
                "description": "Verify that verify_envelope returns True for a correctly signed envelope.",
                "fn": self._check_verify_envelope_correct,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "protocol-env-007",
                "name": "verify_envelope rejects wrong secret",
                "description": "Verify that verify_envelope returns False for a wrong secret.",
                "fn": self._check_verify_envelope_wrong_secret,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "protocol-env-008",
                "name": "verify_envelope rejects unsigned envelope",
                "description": "Verify that verify_envelope returns False for an unsigned envelope.",
                "fn": self._check_verify_envelope_unsigned,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "protocol-env-009",
                "name": "envelope_to_dict roundtrip",
                "description": "Verify that envelope_to_dict and envelope_from_dict roundtrip correctly.",
                "fn": self._check_envelope_dict_roundtrip,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "event-env-001",
                "name": "normalize_event creates valid event",
                "description": "Verify that normalize_event produces a correctly structured NormalizedEventEnvelope.",
                "fn": self._check_normalize_event_valid,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "event-env-002",
                "name": "normalize_event minimal fields",
                "description": "Verify that normalize_event works with minimal required fields.",
                "fn": self._check_normalize_event_minimal,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "event-env-003",
                "name": "normalize_event correlation_id in metadata",
                "description": "Verify that correlation_id is stored in metadata.",
                "fn": self._check_normalize_event_correlation_metadata,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "event-env-004",
                "name": "generate_correlation_id returns non-empty",
                "description": "Verify that generate_correlation_id returns a non-empty string.",
                "fn": self._check_generate_correlation_id,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "proof-model-001",
                "name": "create_proof creates valid proof",
                "description": "Verify that create_proof produces a correctly structured Proof.",
                "fn": self._check_create_proof_valid,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "proof-model-002",
                "name": "Proof state transitions: PENDING -> VERIFYING -> PASSED",
                "description": "Verify that Proof state transitions work correctly for success path.",
                "fn": self._check_proof_state_transitions_success,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "proof-model-003",
                "name": "Proof state transitions: PENDING -> VERIFYING -> FAILED",
                "description": "Verify that Proof state transitions work correctly for failure path.",
                "fn": self._check_proof_state_transitions_failure,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "proof-model-004",
                "name": "Proof state transitions: invalid transition raises",
                "description": "Verify that invalid state transitions raise InvalidStateTransitionError.",
                "fn": self._check_proof_invalid_transition,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "proof-model-005",
                "name": "Proof serialization roundtrip",
                "description": "Verify that Proof to_dict/from_dict roundtrips correctly.",
                "fn": self._check_proof_serialization_roundtrip,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "proof-model-006",
                "name": "Proof JSON serialization roundtrip",
                "description": "Verify that Proof to_json/from_json roundtrips correctly.",
                "fn": self._check_proof_json_roundtrip,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "proof-model-007",
                "name": "aggregate_confidence computes correctly",
                "description": "Verify that aggregate_confidence computes average confidence.",
                "fn": self._check_aggregate_confidence,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "proof-model-008",
                "name": "proofs_all_passed and proofs_any_failed",
                "description": "Verify that proofs_all_passed and proofs_any_failed work correctly.",
                "fn": self._check_proofs_all_passed_any_failed,
                "level": ConformanceLevel.CORE.value,
            },
            {
                "check_id": "proof-model-009",
                "name": "filter_proofs_by_scope and filter_proofs_by_state",
                "description": "Verify that filter functions work correctly.",
                "fn": self._check_filter_proofs,
                "level": ConformanceLevel.CORE.value,
            },
        ])

        # Full level checks
        if self._level in (ConformanceLevel.FULL.value, ConformanceLevel.EXTENDED.value):
            self._checks.extend([
                {
                    "check_id": "object-ref-012",
                    "name": "ObjectRef dataclass string representation",
                    "description": "Verify that ObjectRef dataclass __str__ and __repr__ work correctly.",
                    "fn": self._check_object_ref_dataclass_str,
                    "level": ConformanceLevel.FULL.value,
                },
                {
                    "check_id": "protocol-env-010",
                    "name": "All valid protocols can create envelopes",
                    "description": "Verify that all protocols in VALID_PROTOCOLS can create envelopes.",
                    "fn": self._check_all_valid_protocols,
                    "level": ConformanceLevel.FULL.value,
                },
                {
                    "check_id": "protocol-env-011",
                    "name": "Envelope with explicit nonce and created_at",
                    "description": "Verify that explicit nonce and created_at are preserved.",
                    "fn": self._check_envelope_explicit_nonce_created,
                    "level": ConformanceLevel.FULL.value,
                },
                {
                    "check_id": "protocol-env-012",
                    "name": "envelope_from_dict rejects invalid protocol",
                    "description": "Verify that envelope_from_dict raises InvalidProtocolError for unknown protocol.",
                    "fn": self._check_envelope_from_dict_invalid_protocol,
                    "level": ConformanceLevel.FULL.value,
                },
                {
                    "check_id": "protocol-env-013",
                    "name": "envelope_from_dict rejects invalid ref",
                    "description": "Verify that envelope_from_dict raises InvalidReferenceError for invalid ref.",
                    "fn": self._check_envelope_from_dict_invalid_ref,
                    "level": ConformanceLevel.FULL.value,
                },
                {
                    "check_id": "event-env-005",
                    "name": "normalize_event explicit correlation_id",
                    "description": "Verify that explicit correlation_id is preserved.",
                    "fn": self._check_normalize_event_explicit_correlation,
                    "level": ConformanceLevel.FULL.value,
                },
                {
                    "check_id": "proof-model-010",
                    "name": "Proof add_evidence and add_witness",
                    "description": "Verify that add_evidence and add_witness work correctly.",
                    "fn": self._check_proof_add_evidence_witness,
                    "level": ConformanceLevel.FULL.value,
                },
                {
                    "check_id": "proof-model-011",
                    "name": "Proof revoke from any non-revoked state",
                    "description": "Verify that revoke works from any non-revoked state.",
                    "fn": self._check_proof_revoke,
                    "level": ConformanceLevel.FULL.value,
                },
            ])

        # Extended level checks
        if self._level == ConformanceLevel.EXTENDED.value:
            self._checks.extend([
                {
                    "check_id": "object-ref-013",
                    "name": "All known schema kinds produce valid refs",
                    "description": "Verify that all known schema kinds produce valid object references.",
                    "fn": self._check_all_known_kinds,
                    "level": ConformanceLevel.EXTENDED.value,
                },
                {
                    "check_id": "protocol-env-014",
                    "name": "Envelope with object_refs list",
                    "description": "Verify that envelope with object_refs list works correctly.",
                    "fn": self._check_envelope_with_object_refs,
                    "level": ConformanceLevel.EXTENDED.value,
                },
                {
                    "check_id": "proof-model-012",
                    "name": "Proof add_verifier_result recomputes confidence",
                    "description": "Verify that add_verifier_result recomputes overall confidence.",
                    "fn": self._check_proof_verifier_result_confidence,
                    "level": ConformanceLevel.EXTENDED.value,
                },
                {
                    "check_id": "proof-model-013",
                    "name": "Proof mark_expired from PENDING and VERIFYING",
                    "description": "Verify that mark_expired works from PENDING and VERIFYING states.",
                    "fn": self._check_proof_mark_expired,
                    "level": ConformanceLevel.EXTENDED.value,
                },
            ])

    # ------------------------------------------------------------------
    # Check implementations
    # ------------------------------------------------------------------

    def _check_make_object_ref_valid(self) -> dict[str, Any]:
        ref = make_object_ref("agent", "test-1")
        assert ref == "ai://agent/test-1", f"Expected 'ai://agent/test-1', got {ref!r}"
        return {"reference": ref}

    def _check_parse_object_ref_valid(self) -> dict[str, Any]:
        parsed = parse_object_ref("ai://agent/test-1")
        assert parsed.kind == "agent", f"Expected kind 'agent', got {parsed.kind!r}"
        assert parsed.object_id == "test-1", f"Expected id 'test-1', got {parsed.object_id!r}"
        return {"kind": parsed.kind, "object_id": parsed.object_id}

    def _check_is_object_ref(self) -> dict[str, Any]:
        assert is_object_ref("ai://agent/test-1") is True
        assert is_object_ref("invalid") is False
        assert is_object_ref("ai://unknown/x") is False
        return {"valid": True, "invalid": False, "unknown_kind": False}

    def _check_normalize_object_ref(self) -> dict[str, Any]:
        normalized = normalize_object_ref("ai://agent/test-1")
        assert normalized == "ai://agent/test-1"
        return {"normalized": normalized}

    def _check_make_object_ref_unknown_kind(self) -> dict[str, Any]:
        try:
            make_object_ref("unknown", "id")
            raise AssertionError("Expected UnknownKindError")
        except UnknownKindError:
            return {"raised": "UnknownKindError"}

    def _check_make_object_ref_empty_id(self) -> dict[str, Any]:
        try:
            make_object_ref("agent", "")
            raise AssertionError("Expected ValueError")
        except ValueError:
            return {"raised": "ValueError"}

    def _check_parse_object_ref_invalid_scheme(self) -> dict[str, Any]:
        try:
            parse_object_ref("http://agent/x")
            raise AssertionError("Expected InvalidObjectRefError")
        except InvalidObjectRefError:
            return {"raised": "InvalidObjectRefError"}

    def _check_parse_object_ref_extra_segments(self) -> dict[str, Any]:
        try:
            parse_object_ref("ai://agent/a/b")
            raise AssertionError("Expected InvalidObjectRefError")
        except InvalidObjectRefError:
            return {"raised": "InvalidObjectRefError"}

    def _check_parse_object_ref_query_string(self) -> dict[str, Any]:
        try:
            parse_object_ref("ai://agent/a?b=1")
            raise AssertionError("Expected InvalidObjectRefError")
        except InvalidObjectRefError:
            return {"raised": "InvalidObjectRefError"}

    def _check_parse_object_ref_fragment(self) -> dict[str, Any]:
        try:
            parse_object_ref("ai://agent/a#section")
            raise AssertionError("Expected InvalidObjectRefError")
        except InvalidObjectRefError:
            return {"raised": "InvalidObjectRefError"}

    def _check_parse_object_ref_path_traversal(self) -> dict[str, Any]:
        try:
            parse_object_ref("ai://agent/../secret")
            raise AssertionError("Expected InvalidObjectRefError")
        except InvalidObjectRefError:
            return {"raised": "InvalidObjectRefError"}

    def _check_create_envelope_valid(self) -> dict[str, Any]:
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
        return {"envelope_id": env.envelope_id, "protocol": env.protocol}

    def _check_create_envelope_unknown_protocol(self) -> dict[str, Any]:
        try:
            create_envelope(
                protocol="unknown",
                message_type="t",
                sender_ref="ai://agent/a",
                recipient_ref="ai://agent/b",
                body={},
            )
            raise AssertionError("Expected InvalidProtocolError")
        except InvalidProtocolError:
            return {"raised": "InvalidProtocolError"}

    def _check_create_envelope_invalid_sender(self) -> dict[str, Any]:
        try:
            create_envelope(
                protocol="agent_port",
                message_type="t",
                sender_ref="invalid",
                recipient_ref="ai://agent/b",
                body={},
            )
            raise AssertionError("Expected InvalidReferenceError")
        except InvalidReferenceError:
            return {"raised": "InvalidReferenceError"}

    def _check_create_envelope_invalid_recipient(self) -> dict[str, Any]:
        try:
            create_envelope(
                protocol="agent_port",
                message_type="t",
                sender_ref="ai://agent/a",
                recipient_ref="invalid",
                body={},
            )
            raise AssertionError("Expected InvalidReferenceError")
        except InvalidReferenceError:
            return {"raised": "InvalidReferenceError"}

    def _check_sign_envelope_valid(self) -> dict[str, Any]:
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
        return {"signature": signed.signature[:16] + "..."}

    def _check_verify_envelope_correct(self) -> dict[str, Any]:
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"data": 42},
        )
        secret = b"test-secret-32-bytes-long-for-hmac!!"
        signed = sign_envelope(env, secret)
        assert verify_envelope(signed, secret) is True
        return {"verified": True}

    def _check_verify_envelope_wrong_secret(self) -> dict[str, Any]:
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
        return {"verified": False}

    def _check_verify_envelope_unsigned(self) -> dict[str, Any]:
        env = create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={"data": 42},
        )
        secret = b"secret"
        assert verify_envelope(env, secret) is False
        return {"verified": False}

    def _check_envelope_dict_roundtrip(self) -> dict[str, Any]:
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
        return {"roundtrip": True}

    def _check_normalize_event_valid(self) -> dict[str, Any]:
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
        return {"event_id": event.event_id, "correlation_id": event.correlation_id}

    def _check_normalize_event_minimal(self) -> dict[str, Any]:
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
        return {"event_type": event.event_type}

    def _check_normalize_event_correlation_metadata(self) -> dict[str, Any]:
        event = normalize_event(
            event_type="test",
            actor_id="a",
            intent_id="i",
            object_ref="ai://capsule/c",
            authority_ref="ai://capability/c",
        )
        assert event.metadata["correlation_id"] == event.correlation_id
        return {"correlation_id": event.correlation_id}

    def _check_generate_correlation_id(self) -> dict[str, Any]:
        cid = generate_correlation_id()
        assert cid != ""
        assert isinstance(cid, str)
        return {"correlation_id": cid}

    def _check_create_proof_valid(self) -> dict[str, Any]:
        proof = create_proof(claim="test claim", scope_kind="commit")
        assert proof.claim == "test claim"
        assert proof.state == ProofState.PENDING.value
        assert proof.proof_id != ""
        assert proof.scope is not None
        assert proof.scope["kind"] == "commit"
        return {"proof_id": proof.proof_id, "state": proof.state}

    def _check_proof_state_transitions_success(self) -> dict[str, Any]:
        proof = create_proof(claim="success test")
        assert proof.state == ProofState.PENDING.value
        proof.start_verification()
        assert proof.state == ProofState.VERIFYING.value
        proof.mark_passed()
        assert proof.state == ProofState.PASSED.value
        return {"transitions": ["PENDING", "VERIFYING", "PASSED"]}

    def _check_proof_state_transitions_failure(self) -> dict[str, Any]:
        proof = create_proof(claim="failure test")
        assert proof.state == ProofState.PENDING.value
        proof.start_verification()
        assert proof.state == ProofState.VERIFYING.value
        proof.mark_failed()
        assert proof.state == ProofState.FAILED.value
        assert proof.confidence == 0.0
        return {"transitions": ["PENDING", "VERIFYING", "FAILED"]}

    def _check_proof_invalid_transition(self) -> dict[str, Any]:
        proof = create_proof(claim="invalid transition test")
        # PENDING -> PASSED is invalid
        try:
            proof.mark_passed()
            raise AssertionError("Expected InvalidStateTransitionError")
        except InvalidStateTransitionError:
            return {"raised": "InvalidStateTransitionError"}

    def _check_proof_serialization_roundtrip(self) -> dict[str, Any]:
        proof = create_proof(claim="serialization test")
        proof.start_verification()
        proof.mark_passed()
        data = proof.to_dict()
        restored = Proof.from_dict(data)
        assert restored.proof_id == proof.proof_id
        assert restored.claim == proof.claim
        assert restored.state == proof.state
        assert restored.confidence == proof.confidence
        return {"roundtrip": True}

    def _check_proof_json_roundtrip(self) -> dict[str, Any]:
        proof = create_proof(claim="json test")
        proof.start_verification()
        proof.mark_passed()
        json_str = proof.to_json()
        restored = Proof.from_json(json_str)
        assert restored.proof_id == proof.proof_id
        assert restored.claim == proof.claim
        assert restored.state == proof.state
        return {"roundtrip": True}

    def _check_aggregate_confidence(self) -> dict[str, Any]:
        p1 = create_proof(claim="p1")
        p1.confidence = 0.8
        p2 = create_proof(claim="p2")
        p2.confidence = 0.6
        p3 = create_proof(claim="p3")
        p3.confidence = 0.4
        avg = aggregate_confidence([p1, p2, p3])
        assert abs(avg - 0.6) < 0.001, f"Expected 0.6, got {avg}"
        assert aggregate_confidence([]) == 0.0
        return {"average": avg}

    def _check_proofs_all_passed_any_failed(self) -> dict[str, Any]:
        p1 = create_proof(claim="p1")
        p1.state = ProofState.PASSED.value
        p2 = create_proof(claim="p2")
        p2.state = ProofState.PASSED.value
        assert proofs_all_passed([p1, p2]) is True
        assert proofs_any_failed([p1, p2]) is False
        p3 = create_proof(claim="p3")
        p3.state = ProofState.FAILED.value
        assert proofs_all_passed([p1, p3]) is False
        assert proofs_any_failed([p1, p3]) is True
        return {"all_passed": True, "any_failed": True}

    def _check_filter_proofs(self) -> dict[str, Any]:
        p1 = create_proof(claim="p1", scope_kind="commit")
        p2 = create_proof(claim="p2", scope_kind="settlement")
        p3 = create_proof(claim="p3", scope_kind="commit")
        p1.state = ProofState.PASSED.value
        p2.state = ProofState.FAILED.value
        p3.state = ProofState.PASSED.value
        commit_proofs = filter_proofs_by_scope([p1, p2, p3], "commit")
        assert len(commit_proofs) == 2
        passed_proofs = filter_proofs_by_state([p1, p2, p3], ProofState.PASSED.value)
        assert len(passed_proofs) == 2
        return {"commit_count": 2, "passed_count": 2}

    def _check_object_ref_dataclass_str(self) -> dict[str, Any]:
        ref = ObjectRef(kind="agent", object_id="test-1")
        assert str(ref) == "ai://agent/test-1"
        assert repr(ref) == "ObjectRef(kind='agent', object_id='test-1')"
        return {"str": str(ref), "repr": repr(ref)}

    def _check_all_valid_protocols(self) -> dict[str, Any]:
        results = {}
        for protocol in VALID_PROTOCOLS:
            env = create_envelope(
                protocol=protocol,
                message_type="test",
                sender_ref="ai://agent/a",
                recipient_ref="ai://agent/b",
                body={},
            )
            results[protocol] = env.protocol == protocol
        assert all(results.values())
        return {"protocols": list(VALID_PROTOCOLS)}

    def _check_envelope_explicit_nonce_created(self) -> dict[str, Any]:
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
        return {"nonce": env.nonce, "created_at": env.created_at}

    def _check_envelope_from_dict_invalid_protocol(self) -> dict[str, Any]:
        try:
            envelope_from_dict({
                "protocol": "unknown",
                "sender_ref": "ai://agent/a",
                "recipient_ref": "ai://agent/b",
            })
            raise AssertionError("Expected InvalidProtocolError")
        except InvalidProtocolError:
            return {"raised": "InvalidProtocolError"}

    def _check_envelope_from_dict_invalid_ref(self) -> dict[str, Any]:
        try:
            envelope_from_dict({
                "protocol": "agent_port",
                "sender_ref": "invalid",
                "recipient_ref": "ai://agent/b",
            })
            raise AssertionError("Expected InvalidReferenceError")
        except InvalidReferenceError:
            return {"raised": "InvalidReferenceError"}

    def _check_normalize_event_explicit_correlation(self) -> dict[str, Any]:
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
        return {"correlation_id": event.correlation_id}

    def _check_proof_add_evidence_witness(self) -> dict[str, Any]:
        proof = create_proof(claim="evidence test")
        evidence = Evidence(description="test evidence", data={"key": "value"})
        proof.add_evidence(evidence)
        assert len(proof.evidence) == 1
        assert proof.evidence[0]["description"] == "test evidence"
        witness = Witness(name="test witness", attestation="I attest")
        proof.add_witness(witness)
        assert len(proof.witnesses) == 1
        assert proof.witnesses[0]["name"] == "test witness"
        return {"evidence_count": 1, "witness_count": 1}

    def _check_proof_revoke(self) -> dict[str, Any]:
        proof = create_proof(claim="revoke test")
        proof.start_verification()
        proof.mark_passed()
        proof.revoke()
        assert proof.state == ProofState.REVOKED.value
        # Revoke from REVOKED should raise
        try:
            proof.revoke()
            raise AssertionError("Expected InvalidStateTransitionError")
        except InvalidStateTransitionError:
            return {"revoked": True}

    def _check_all_known_kinds(self) -> dict[str, Any]:
        kinds = [
            "principal", "intent", "capsule", "capability", "agent",
            "instrument", "contract", "proof", "event", "memory",
            "constraint", "resource", "route", "commit",
        ]
        results = {}
        for kind in kinds:
            ref = make_object_ref(kind, "test-id")
            assert ref.startswith(f"ai://{kind}/")
            parsed = parse_object_ref(ref)
            assert parsed.kind == kind
            assert parsed.object_id == "test-id"
            results[kind] = True
        return {"kinds": kinds}

    def _check_envelope_with_object_refs(self) -> dict[str, Any]:
        env = create_envelope(
            protocol="agent_port",
            message_type="test",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={},
            object_refs=["ai://capsule/c1", "ai://intent/i1"],
        )
        assert len(env.object_refs) == 2
        assert "ai://capsule/c1" in env.object_refs
        assert "ai://intent/i1" in env.object_refs
        return {"object_refs": env.object_refs}

    def _check_proof_verifier_result_confidence(self) -> dict[str, Any]:
        proof = create_proof(claim="confidence test")
        proof.start_verification()
        vr1 = VerifierResult(verifier_id="v1", passed=True, confidence=0.9)
        vr2 = VerifierResult(verifier_id="v2", passed=True, confidence=0.7)
        proof.add_verifier_result(vr1)
        proof.add_verifier_result(vr2)
        assert abs(proof.confidence - 0.8) < 0.001, f"Expected 0.8, got {proof.confidence}"
        return {"confidence": proof.confidence}

    def _check_proof_mark_expired(self) -> dict[str, Any]:
        p1 = create_proof(claim="expire from pending")
        p1.mark_expired()
        assert p1.state == ProofState.EXPIRED.value
        p2 = create_proof(claim="expire from verifying")
        p2.start_verification()
        p2.mark_expired()
        assert p2.state == ProofState.EXPIRED.value
        return {"expired_from_pending": True, "expired_from_verifying": True}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> ConformanceReport:
        """
        Execute all registered conformance checks.

        Returns a ConformanceReport with detailed results.
        """
        report_id = _generate_id()
        timestamp = _now_iso()
        results: list[dict[str, Any]] = []
        passed = 0
        failed = 0
        skipped = 0
        errors = 0

        for check in self._checks:
            check_id = check["check_id"]
            name = check["name"]
            description = check["description"]
            fn = check["fn"]
            check_level = check["level"]

            # Skip checks above current level
            level_order = {
                ConformanceLevel.CORE.value: 0,
                ConformanceLevel.FULL.value: 1,
                ConformanceLevel.EXTENDED.value: 2,
            }
            if level_order.get(check_level, 0) > level_order.get(self._level, 0):
                skipped += 1
                results.append(CheckResult(
                    check_id=check_id,
                    name=name,
                    description=description,
                    status=CheckStatus.SKIP.value,
                    evidence={"reason": f"Check level {check_level} exceeds runner level {self._level}"},
                ).to_dict())
                continue

            import time
            start = time.time()
            try:
                evidence = fn()
                duration = time.time() - start
                passed += 1
                results.append(CheckResult(
                    check_id=check_id,
                    name=name,
                    description=description,
                    status=CheckStatus.PASS.value,
                    evidence=evidence,
                    duration_seconds=duration,
                ).to_dict())
            except AssertionError as e:
                duration = time.time() - start
                failed += 1
                results.append(CheckResult(
                    check_id=check_id,
                    name=name,
                    description=description,
                    status=CheckStatus.FAIL.value,
                    error_message=str(e),
                    duration_seconds=duration,
                ).to_dict())
            except Exception as e:
                duration = time.time() - start
                errors += 1
                results.append(CheckResult(
                    check_id=check_id,
                    name=name,
                    description=description,
                    status=CheckStatus.ERROR.value,
                    error_message=str(e),
                    duration_seconds=duration,
                ).to_dict())

        total = len(results)
        summary = (
            f"Conformance run {report_id}: {passed}/{total} passed, "
            f"{failed} failed, {skipped} skipped, {errors} errors "
            f"(level: {self._level})"
        )

        return ConformanceReport(
            report_id=report_id,
            timestamp=timestamp,
            conformance_version=CONFORMANCE_VERSION,
            level=self._level,
            total_checks=total,
            passed=passed,
            failed=failed,
            skipped=skipped,
            errors=errors,
            results=results,
            summary=summary,
        )

    def run_check(self, check_id: str) -> CheckResult:
        """
        Execute a single conformance check by ID.

        Args:
            check_id: The ID of the check to run.

        Returns:
            A CheckResult for that check.

        Raises:
            InvalidCheckError: If the check_id is not found.
        """
        for check in self._checks:
            if check["check_id"] == check_id:
                fn = check["fn"]
                import time
                start = time.time()
                try:
                    evidence = fn()
                    duration = time.time() - start
                    return CheckResult(
                        check_id=check_id,
                        name=check["name"],
                        description=check["description"],
                        status=CheckStatus.PASS.value,
                        evidence=evidence,
                        duration_seconds=duration,
                    )
                except AssertionError as e:
                    duration = time.time() - start
                    return CheckResult(
                        check_id=check_id,
                        name=check["name"],
                        description=check["description"],
                        status=CheckStatus.FAIL.value,
                        error_message=str(e),
                        duration_seconds=duration,
                    )
                except Exception as e:
                    duration = time.time() - start
                    return CheckResult(
                        check_id=check_id,
                        name=check["name"],
                        description=check["description"],
                        status=CheckStatus.ERROR.value,
                        error_message=str(e),
                        duration_seconds=duration,
                    )
        raise InvalidCheckError(f"Check ID {check_id!r} not found")

    def list_checks(self) -> list[dict[str, Any]]:
        """List all registered checks with metadata."""
        return [
            {
                "check_id": c["check_id"],
                "name": c["name"],
                "description": c["description"],
                "level": c["level"],
            }
            for c in self._checks
        ]

    def get_level(self) -> str:
        """Get the current conformance level."""
        return self._level


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def run_conformance(level: str = ConformanceLevel.CORE.value) -> ConformanceReport:
    """
    Convenience function to create a runner and execute all checks.

    Args:
        level: Conformance level ('core', 'full', or 'extended').

    Returns:
        A ConformanceReport with results.
    """
    runner = ConformanceRunner(level=level)
    return runner.run()
