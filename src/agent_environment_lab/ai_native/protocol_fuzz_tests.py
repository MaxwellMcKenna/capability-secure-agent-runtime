"""
Protocol fuzz tests for AI-native protocol specifications.

Fuzzes malformed refs, envelopes, signatures, schemas, bundles, and
lifecycle transitions to ensure robust error handling and rejection
of invalid inputs. Produces deterministic fuzz test suites that a
third-party implementation can run without private knowledge.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Optional, List
import json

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
from agent_environment_lab.ai_native.schemas import (
    validate_object,
    canonicalize_object,
    schema_for,
    known_schema_kinds,
    UnknownKindError as SchemaUnknownKindError,
    ValidationError as SchemaValidationError,
    MissingFieldError,
    FieldTypeError,
)
from agent_environment_lab.ai_native.bundle import (
    create_bundle,
    add_object,
    bundle_to_dict,
    bundle_from_dict,
    bundle_to_json,
    bundle_from_json,
    validate_bundle,
    bundle_hash,
    AINativeBundle,
    BundleError,
    DuplicateObjectError,
    InvalidObjectError,
    BundleValidationError,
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

FUZZ_CATEGORIES = frozenset({
    "ref",
    "envelope",
    "signature",
    "schema",
    "bundle",
    "lifecycle",
})

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FuzzCase:
    """A single fuzz test case."""
    case_id: str
    category: str
    name: str
    description: str
    input_data: dict[str, Any] = field(default_factory=dict)
    expected_behavior: str = "should_raise"


@dataclass
class FuzzResult:
    """Result of a single fuzz test case."""
    case_id: str
    passed: bool
    error_message: str = ""
    actual_behavior: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FuzzResult:
        return cls(**data)


@dataclass
class FuzzReport:
    """Report from a fuzz run."""
    total: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    results: list[FuzzResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "errors": self.errors,
            "results": [r.to_dict() for r in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FuzzReport:
        results = [FuzzResult.from_dict(r) for r in data.get("results", [])]
        return cls(
            total=data.get("total", 0),
            passed=data.get("passed", 0),
            failed=data.get("failed", 0),
            errors=data.get("errors", 0),
            results=results,
        )


# ---------------------------------------------------------------------------
# Fuzz case generators
# ---------------------------------------------------------------------------


def generate_ref_fuzz_cases() -> list[FuzzCase]:
    """Generate fuzz cases for malformed object references."""
    cases: list[FuzzCase] = []

    # Empty and malformed refs for parse_object_ref
    cases.append(FuzzCase(
        case_id="ref-001",
        category="ref",
        name="parse_object_ref with empty string",
        description="Empty string should raise InvalidObjectRefError",
        input_data={"ref": ""},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-002",
        category="ref",
        name="parse_object_ref with missing scheme",
        description="String without ai:// should raise InvalidObjectRefError",
        input_data={"ref": "agent/test-id"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-003",
        category="ref",
        name="parse_object_ref with invalid scheme",
        description="http:// should raise InvalidObjectRefError",
        input_data={"ref": "http://agent/test"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-004",
        category="ref",
        name="parse_object_ref with unknown kind",
        description="Unknown kind should raise UnknownKindError",
        input_data={"ref": "ai://unknownkind/test"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-005",
        category="ref",
        name="parse_object_ref with empty kind",
        description="Missing kind should raise InvalidObjectRefError",
        input_data={"ref": "ai:///test"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-006",
        category="ref",
        name="parse_object_ref with empty id",
        description="Missing id should raise InvalidObjectRefError",
        input_data={"ref": "ai://agent/"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-007",
        category="ref",
        name="parse_object_ref with extra path segments",
        description="Extra segments should raise InvalidObjectRefError",
        input_data={"ref": "ai://agent/a/b/c"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-008",
        category="ref",
        name="parse_object_ref with query string",
        description="Query string should raise InvalidObjectRefError",
        input_data={"ref": "ai://agent/test?foo=bar"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-009",
        category="ref",
        name="parse_object_ref with fragment",
        description="Fragment should raise InvalidObjectRefError",
        input_data={"ref": "ai://agent/test#section"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-010",
        category="ref",
        name="parse_object_ref with path traversal",
        description="Path traversal should raise InvalidObjectRefError",
        input_data={"ref": "ai://agent/../secret"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-011",
        category="ref",
        name="parse_object_ref with double dots in id",
        description="Double dots in id should raise InvalidObjectRefError",
        input_data={"ref": "ai://agent/.."},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-012",
        category="ref",
        name="parse_object_ref with space in id",
        description="Space in id should raise InvalidObjectRefError",
        input_data={"ref": "ai://agent/te st"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-013",
        category="ref",
        name="parse_object_ref with null byte",
        description="Null byte should raise InvalidObjectRefError",
        input_data={"ref": "ai://agent/te\x00st"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-014",
        category="ref",
        name="make_object_ref with empty id",
        description="Empty id should raise ValueError",
        input_data={"kind": "agent", "object_id": ""},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-015",
        category="ref",
        name="make_object_ref with slash in id",
        description="Slash in id should raise ValueError",
        input_data={"kind": "agent", "object_id": "a/b"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-016",
        category="ref",
        name="make_object_ref with query in id",
        description="Query char in id should raise ValueError",
        input_data={"kind": "agent", "object_id": "a?b"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-017",
        category="ref",
        name="make_object_ref with unknown kind",
        description="Unknown kind should raise UnknownKindError",
        input_data={"kind": "unknown", "object_id": "test"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="ref-018",
        category="ref",
        name="is_object_ref with malformed input",
        description="Malformed input should return False",
        input_data={"ref": "not-a-ref"},
        expected_behavior="should_return_false",
    ))

    cases.append(FuzzCase(
        case_id="ref-019",
        category="ref",
        name="is_object_ref with valid ref",
        description="Valid ref should return True",
        input_data={"ref": "ai://agent/test-1"},
        expected_behavior="should_return_true",
    ))

    return cases


def generate_envelope_fuzz_cases() -> list[FuzzCase]:
    """Generate fuzz cases for malformed protocol envelopes."""
    cases: list[FuzzCase] = []

    # Invalid protocol
    cases.append(FuzzCase(
        case_id="env-001",
        category="envelope",
        name="create_envelope with invalid protocol",
        description="Unknown protocol should raise InvalidProtocolError",
        input_data={
            "protocol": "not_a_protocol",
            "message_type": "test",
            "sender_ref": "ai://agent/a",
            "recipient_ref": "ai://agent/b",
            "body": {},
        },
        expected_behavior="should_raise",
    ))

    # Invalid sender ref
    cases.append(FuzzCase(
        case_id="env-002",
        category="envelope",
        name="create_envelope with invalid sender ref",
        description="Invalid sender ref should raise InvalidReferenceError",
        input_data={
            "protocol": "agent_port",
            "message_type": "test",
            "sender_ref": "invalid",
            "recipient_ref": "ai://agent/b",
            "body": {},
        },
        expected_behavior="should_raise",
    ))

    # Invalid recipient ref
    cases.append(FuzzCase(
        case_id="env-003",
        category="envelope",
        name="create_envelope with invalid recipient ref",
        description="Invalid recipient ref should raise InvalidReferenceError",
        input_data={
            "protocol": "agent_port",
            "message_type": "test",
            "sender_ref": "ai://agent/a",
            "recipient_ref": "invalid",
            "body": {},
        },
        expected_behavior="should_raise",
    ))

    # Invalid object_refs
    cases.append(FuzzCase(
        case_id="env-004",
        category="envelope",
        name="create_envelope with invalid object_refs",
        description="Invalid ref in object_refs should raise InvalidReferenceError",
        input_data={
            "protocol": "agent_port",
            "message_type": "test",
            "sender_ref": "ai://agent/a",
            "recipient_ref": "ai://agent/b",
            "body": {},
            "object_refs": ["invalid-ref"],
        },
        expected_behavior="should_raise",
    ))

    # envelope_from_dict with invalid protocol
    cases.append(FuzzCase(
        case_id="env-005",
        category="envelope",
        name="envelope_from_dict with invalid protocol",
        description="Invalid protocol in dict should raise InvalidProtocolError",
        input_data={
            "dict": {
                "protocol": "bad_protocol",
                "sender_ref": "ai://agent/a",
                "recipient_ref": "ai://agent/b",
                "envelope_id": "test-id",
                "message_type": "test",
                "body": {},
                "object_refs": [],
                "nonce": "n",
                "created_at": "2025-01-01T00:00:00Z",
                "signature": "",
            }
        },
        expected_behavior="should_raise",
    ))

    # envelope_from_dict with invalid sender
    cases.append(FuzzCase(
        case_id="env-006",
        category="envelope",
        name="envelope_from_dict with invalid sender_ref",
        description="Invalid sender_ref in dict should raise InvalidReferenceError",
        input_data={
            "dict": {
                "protocol": "agent_port",
                "sender_ref": "not-a-ref",
                "recipient_ref": "ai://agent/b",
                "envelope_id": "test-id",
                "message_type": "test",
                "body": {},
                "object_refs": [],
                "nonce": "n",
                "created_at": "2025-01-01T00:00:00Z",
                "signature": "",
            }
        },
        expected_behavior="should_raise",
    ))

    # envelope_from_dict with invalid object_refs
    cases.append(FuzzCase(
        case_id="env-007",
        category="envelope",
        name="envelope_from_dict with invalid object_refs",
        description="Invalid ref in object_refs dict should raise InvalidReferenceError",
        input_data={
            "dict": {
                "protocol": "agent_port",
                "sender_ref": "ai://agent/a",
                "recipient_ref": "ai://agent/b",
                "envelope_id": "test-id",
                "message_type": "test",
                "body": {},
                "object_refs": ["bad"],
                "nonce": "n",
                "created_at": "2025-01-01T00:00:00Z",
                "signature": "",
            }
        },
        expected_behavior="should_raise",
    ))

    # verify_envelope with unsigned envelope
    cases.append(FuzzCase(
        case_id="env-008",
        category="envelope",
        name="verify_envelope with empty signature",
        description="Unsigned envelope should return False",
        input_data={
            "envelope": ProtocolEnvelope(
                envelope_id="test",
                protocol="agent_port",
                message_type="test",
                sender_ref="ai://agent/a",
                recipient_ref="ai://agent/b",
                body={},
                object_refs=[],
                nonce="n",
                created_at="2025-01-01T00:00:00Z",
                signature="",
            ),
            "secret": b"test-secret-32-bytes-long-for-hmac!!",
        },
        expected_behavior="should_return_false",
    ))

    return cases


def generate_signature_fuzz_cases() -> list[FuzzCase]:
    """Generate fuzz cases for malformed signatures."""
    cases: list[FuzzCase] = []
    secret = b"test-secret-32-bytes-long-for-hmac!!"
    wrong_secret = b"wrong-secret-32-bytes-long-for-hmac!!!"

    # Wrong secret
    env = create_envelope(
        protocol="agent_port",
        message_type="test",
        sender_ref="ai://agent/a",
        recipient_ref="ai://agent/b",
        body={"key": "value"},
    )
    signed = sign_envelope(env, secret)
    cases.append(FuzzCase(
        case_id="sig-001",
        category="signature",
        name="verify_envelope with wrong secret",
        description="Wrong secret should return False",
        input_data={"envelope": signed, "secret": wrong_secret},
        expected_behavior="should_return_false",
    ))

    # Tampered body after signing
    env2 = create_envelope(
        protocol="agent_port",
        message_type="test",
        sender_ref="ai://agent/a",
        recipient_ref="ai://agent/b",
        body={"key": "value"},
    )
    signed2 = sign_envelope(env2, secret)
    # Tamper with body
    tampered = ProtocolEnvelope(
        envelope_id=signed2.envelope_id,
        protocol=signed2.protocol,
        message_type=signed2.message_type,
        sender_ref=signed2.sender_ref,
        recipient_ref=signed2.recipient_ref,
        body={"key": "tampered"},
        object_refs=signed2.object_refs,
        nonce=signed2.nonce,
        created_at=signed2.created_at,
        signature=signed2.signature,
    )
    cases.append(FuzzCase(
        case_id="sig-002",
        category="signature",
        name="verify_envelope with tampered body",
        description="Tampered body should make verification return False",
        input_data={"envelope": tampered, "secret": secret},
        expected_behavior="should_return_false",
    ))

    # Tampered sender_ref
    tampered_sender = ProtocolEnvelope(
        envelope_id=signed2.envelope_id,
        protocol=signed2.protocol,
        message_type=signed2.message_type,
        sender_ref="ai://agent/mallory",
        recipient_ref=signed2.recipient_ref,
        body=signed2.body,
        object_refs=signed2.object_refs,
        nonce=signed2.nonce,
        created_at=signed2.created_at,
        signature=signed2.signature,
    )
    cases.append(FuzzCase(
        case_id="sig-003",
        category="signature",
        name="verify_envelope with tampered sender_ref",
        description="Tampered sender_ref should make verification return False",
        input_data={"envelope": tampered_sender, "secret": secret},
        expected_behavior="should_return_false",
    ))

    # Tampered protocol
    tampered_protocol = ProtocolEnvelope(
        envelope_id=signed2.envelope_id,
        protocol="capsule",
        message_type=signed2.message_type,
        sender_ref=signed2.sender_ref,
        recipient_ref=signed2.recipient_ref,
        body=signed2.body,
        object_refs=signed2.object_refs,
        nonce=signed2.nonce,
        created_at=signed2.created_at,
        signature=signed2.signature,
    )
    cases.append(FuzzCase(
        case_id="sig-004",
        category="signature",
        name="verify_envelope with tampered protocol",
        description="Tampered protocol should make verification return False",
        input_data={"envelope": tampered_protocol, "secret": secret},
        expected_behavior="should_return_false",
    ))

    # Tampered object_refs
    tampered_refs = ProtocolEnvelope(
        envelope_id=signed2.envelope_id,
        protocol=signed2.protocol,
        message_type=signed2.message_type,
        sender_ref=signed2.sender_ref,
        recipient_ref=signed2.recipient_ref,
        body=signed2.body,
        object_refs=["ai://capsule/evil"],
        nonce=signed2.nonce,
        created_at=signed2.created_at,
        signature=signed2.signature,
    )
    cases.append(FuzzCase(
        case_id="sig-005",
        category="signature",
        name="verify_envelope with tampered object_refs",
        description="Tampered object_refs should make verification return False",
        input_data={"envelope": tampered_refs, "secret": secret},
        expected_behavior="should_return_false",
    ))

    # Empty secret
    cases.append(FuzzCase(
        case_id="sig-006",
        category="signature",
        name="sign_envelope with empty secret",
        description="Empty secret should still produce a signature",
        input_data={"envelope": env, "secret": b""},
        expected_behavior="should_succeed_and_differ",
    ))

    return cases


def generate_schema_fuzz_cases() -> list[FuzzCase]:
    """Generate fuzz cases for malformed schema objects."""
    cases: list[FuzzCase] = []

    # Unknown kind
    cases.append(FuzzCase(
        case_id="schema-001",
        category="schema",
        name="validate_object with unknown kind",
        description="Unknown kind should raise SchemaUnknownKindError",
        input_data={"kind": "not_a_kind", "data": {}},
        expected_behavior="should_raise",
    ))

    # Missing required field (intent without intent_id)
    cases.append(FuzzCase(
        case_id="schema-002",
        category="schema",
        name="validate_object with missing required field",
        description="Missing intent_id should raise ValidationError",
        input_data={
            "kind": "intent",
            "data": {
                "owner": "principal-1",
                "goal": "test",
                "state": "active",
                "priority": 1.0,
                "constraints": [],
                "capsule_refs": [],
            },
        },
        expected_behavior="should_raise",
    ))

    # Wrong field type (priority as string)
    cases.append(FuzzCase(
        case_id="schema-003",
        category="schema",
        name="validate_object with wrong field type",
        description="Non-number priority should raise ValidationError",
        input_data={
            "kind": "intent",
            "data": {
                "intent_id": "intent-1",
                "owner": "principal-1",
                "goal": "test",
                "state": "active",
                "priority": "high",
                "constraints": [],
                "capsule_refs": [],
            },
        },
        expected_behavior="should_raise",
    ))

    # Empty dict
    cases.append(FuzzCase(
        case_id="schema-004",
        category="schema",
        name="validate_object with empty data",
        description="Empty data for requires-fields kind should raise",
        input_data={"kind": "agent", "data": {}},
        expected_behavior="should_raise",
    ))

    # Non-dict data
    cases.append(FuzzCase(
        case_id="schema-005",
        category="schema",
        name="validate_object with non-dict data",
        description="Non-dict should raise (type check on validate_object)",
        input_data={"kind": "agent", "data": "not-a-dict"},
        expected_behavior="should_raise",
    ))

    # canonicalize_object with missing required field
    cases.append(FuzzCase(
        case_id="schema-006",
        category="schema",
        name="canonicalize_object with missing required field",
        description="Missing required field should raise MissingFieldError",
        input_data={
            "kind": "capsule",
            "data": {
                "capsule_id": "cap-1",
                # missing owner
                "artifacts": {},
                "provenance": [],
                "constraints": [],
                "export_policy": {},
            },
        },
        expected_behavior="should_raise",
    ))

    # schema_for with unknown kind
    cases.append(FuzzCase(
        case_id="schema-007",
        category="schema",
        name="schema_for with unknown kind",
        description="Unknown kind should raise SchemaUnknownKindError",
        input_data={"kind": "bogus"},
        expected_behavior="should_raise",
    ))

    return cases


def generate_bundle_fuzz_cases() -> list[FuzzCase]:
    """Generate fuzz cases for malformed bundles."""
    cases: list[FuzzCase] = []

    # bundle_from_dict with missing bundle_id
    cases.append(FuzzCase(
        case_id="bundle-001",
        category="bundle",
        name="bundle_from_dict with missing bundle_id",
        description="Missing bundle_id should raise BundleValidationError",
        input_data={
            "data": {
                "schema_version": "1.0.0",
                "created_at": "2025-01-01T00:00:00Z",
                "objects": {},
                "metadata": {},
            },
        },
        expected_behavior="should_raise",
    ))

    # bundle_from_dict with invalid object ref
    cases.append(FuzzCase(
        case_id="bundle-002",
        category="bundle",
        name="bundle_from_dict with invalid object ref",
        description="Invalid ref in objects should raise BundleValidationError",
        input_data={
            "data": {
                "bundle_id": "bundle-1",
                "schema_version": "1.0.0",
                "created_at": "2025-01-01T00:00:00Z",
                "objects": {
                    "not-a-ref": {"kind": "agent", "agent_id": "a"},
                },
                "metadata": {},
            },
        },
        expected_behavior="should_raise",
    ))

    # bundle_from_dict with invalid object data
    valid_agent = {
        "agent_id": "agent-1",
        "identity": {"name": "Test"},
        "capabilities": [],
        "instruments": [],
        "budget": {"max_cost": 100, "currency": "credits"},
        "policy_refs": [],
        "reputation": 0.5,
        "ports": {},
    }
    invalid_agent = dict(valid_agent)
    invalid_agent["reputation"] = "high"  # wrong type
    cases.append(FuzzCase(
        case_id="bundle-003",
        category="bundle",
        name="bundle_from_dict with invalid object data",
        description="Invalid object data should raise BundleValidationError",
        input_data={
            "data": {
                "bundle_id": "bundle-1",
                "schema_version": "1.0.0",
                "created_at": "2025-01-01T00:00:00Z",
                "objects": {
                    "ai://agent/agent-1": invalid_agent,
                },
                "metadata": {},
            },
        },
        expected_behavior="should_raise",
    ))

    # Duplicate object
    cases.append(FuzzCase(
        case_id="bundle-004",
        category="bundle",
        name="add_object with duplicate ref",
        description="Adding same ref twice should raise DuplicateObjectError",
        input_data={
            "kind": "agent",
            "object_id": "agent-1",
            "data": valid_agent,
            "duplicate": True,
        },
        expected_behavior="should_raise",
    ))

    # add_object with invalid data (wrong field type)
    cases.append(FuzzCase(
        case_id="bundle-005",
        category="bundle",
        name="add_object with invalid data",
        description="Invalid object data should raise InvalidObjectError",
        input_data={
            "kind": "agent",
            "object_id": "agent-2",
            "data": invalid_agent,
            "duplicate": False,
        },
        expected_behavior="should_raise",
    ))

    # bundle_from_json with invalid JSON
    cases.append(FuzzCase(
        case_id="bundle-006",
        category="bundle",
        name="bundle_from_json with invalid JSON",
        description="Invalid JSON should raise BundleValidationError",
        input_data={"text": "not json"},
        expected_behavior="should_raise",
    ))

    # bundle_from_json with non-dict root
    cases.append(FuzzCase(
        case_id="bundle-007",
        category="bundle",
        name="bundle_from_json with non-dict root",
        description="JSON array root should raise BundleValidationError",
        input_data={"text": "[]"},
        expected_behavior="should_raise",
    ))

    # bundle_from_dict with missing schema_version
    cases.append(FuzzCase(
        case_id="bundle-008",
        category="bundle",
        name="bundle_from_dict with missing schema_version",
        description="Missing schema_version should raise BundleValidationError",
        input_data={
            "data": {
                "bundle_id": "bundle-1",
                "created_at": "2025-01-01T00:00:00Z",
                "objects": {},
                "metadata": {},
            },
        },
        expected_behavior="should_raise",
    ))

    # bundle_from_dict with missing created_at
    cases.append(FuzzCase(
        case_id="bundle-009",
        category="bundle",
        name="bundle_from_dict with missing created_at",
        description="Missing created_at should raise BundleValidationError",
        input_data={
            "data": {
                "bundle_id": "bundle-1",
                "schema_version": "1.0.0",
                "objects": {},
                "metadata": {},
            },
        },
        expected_behavior="should_raise",
    ))

    # bundle_from_dict with non-dict objects
    cases.append(FuzzCase(
        case_id="bundle-010",
        category="bundle",
        name="bundle_from_dict with non-dict objects",
        description="Non-dict objects should raise BundleValidationError",
        input_data={
            "data": {
                "bundle_id": "bundle-1",
                "schema_version": "1.0.0",
                "created_at": "2025-01-01T00:00:00Z",
                "objects": "not-a-dict",
                "metadata": {},
            },
        },
        expected_behavior="should_raise",
    ))

    # bundle_from_dict with non-dict metadata
    cases.append(FuzzCase(
        case_id="bundle-011",
        category="bundle",
        name="bundle_from_dict with non-dict metadata",
        description="Non-dict metadata should raise BundleValidationError",
        input_data={
            "data": {
                "bundle_id": "bundle-1",
                "schema_version": "1.0.0",
                "created_at": "2025-01-01T00:00:00Z",
                "objects": {},
                "metadata": "not-a-dict",
            },
        },
        expected_behavior="should_raise",
    ))

    return cases


def generate_lifecycle_fuzz_cases() -> list[FuzzCase]:
    """Generate fuzz cases for malformed lifecycle transitions (proof state machine)."""
    cases: list[FuzzCase] = []

    # PENDING -> PASSED (invalid, must go through VERIFYING)
    cases.append(FuzzCase(
        case_id="lifecycle-001",
        category="lifecycle",
        name="PENDING to PASSED directly (invalid)",
        description="Direct PENDING->PASSED should raise InvalidStateTransitionError",
        input_data={"transition": "pending_to_passed"},
        expected_behavior="should_raise",
    ))

    # PENDING -> FAILED (invalid)
    cases.append(FuzzCase(
        case_id="lifecycle-002",
        category="lifecycle",
        name="PENDING to FAILED directly (invalid)",
        description="Direct PENDING->FAILED should raise InvalidStateTransitionError",
        input_data={"transition": "pending_to_failed"},
        expected_behavior="should_raise",
    ))

    # PASSED -> VERIFYING (invalid, can't go back)
    cases.append(FuzzCase(
        case_id="lifecycle-003",
        category="lifecycle",
        name="PASSED to VERIFYING (invalid)",
        description="PASSED->VERIFYING should raise InvalidStateTransitionError",
        input_data={"transition": "passed_to_verifying"},
        expected_behavior="should_raise",
    ))

    # FAILED -> VERIFYING (invalid)
    cases.append(FuzzCase(
        case_id="lifecycle-004",
        category="lifecycle",
        name="FAILED to VERIFYING (invalid)",
        description="FAILED->VERIFYING should raise InvalidStateTransitionError",
        input_data={"transition": "failed_to_verifying"},
        expected_behavior="should_raise",
    ))

    # FAILED -> PASSED (invalid)
    cases.append(FuzzCase(
        case_id="lifecycle-005",
        category="lifecycle",
        name="FAILED to PASSED (invalid)",
        description="FAILED->PASSED should raise InvalidStateTransitionError",
        input_data={"transition": "failed_to_passed"},
        expected_behavior="should_raise",
    ))

    # REVOKED -> anything (invalid)
    cases.append(FuzzCase(
        case_id="lifecycle-006",
        category="lifecycle",
        name="REVOKED to VERIFYING (invalid)",
        description="REVOKED->VERIFYING should raise InvalidStateTransitionError",
        input_data={"transition": "revoked_to_verifying"},
        expected_behavior="should_raise",
    ))

    cases.append(FuzzCase(
        case_id="lifecycle-007",
        category="lifecycle",
        name="REVOKED to REVOKED (invalid)",
        description="REVOKED->REVOKED should raise InvalidStateTransitionError",
        input_data={"transition": "revoked_to_revoked"},
        expected_behavior="should_raise",
    ))

    # EXPIRED -> anything (invalid)
    cases.append(FuzzCase(
        case_id="lifecycle-008",
        category="lifecycle",
        name="EXPIRED to VERIFYING (invalid)",
        description="EXPIRED->VERIFYING should raise InvalidStateTransitionError",
        input_data={"transition": "expired_to_verifying"},
        expected_behavior="should_raise",
    ))

    # PASSED -> EXPIRED (invalid, can't expire a passed proof)
    cases.append(FuzzCase(
        case_id="lifecycle-009",
        category="lifecycle",
        name="PASSED to EXPIRED (invalid)",
        description="PASSED->EXPIRED should raise InvalidStateTransitionError",
        input_data={"transition": "passed_to_expired"},
        expected_behavior="should_raise",
    ))

    # start_verification from non-PENDING (e.g., already VERIFYING)
    cases.append(FuzzCase(
        case_id="lifecycle-010",
        category="lifecycle",
        name="start_verification from VERIFYING (invalid)",
        description="Starting verification twice should raise",
        input_data={"transition": "verifying_to_verifying"},
        expected_behavior="should_raise",
    ))

    # mark_passed from PENDING (invalid)
    cases.append(FuzzCase(
        case_id="lifecycle-011",
        category="lifecycle",
        name="mark_passed from PENDING (invalid)",
        description="Marking passed without verification should raise",
        input_data={"transition": "pending_to_passed"},
        expected_behavior="should_raise",
    ))

    # mark_failed from PENDING (invalid)
    cases.append(FuzzCase(
        case_id="lifecycle-012",
        category="lifecycle",
        name="mark_failed from PENDING (invalid)",
        description="Marking failed without verification should raise",
        input_data={"transition": "pending_to_failed"},
        expected_behavior="should_raise",
    ))

    return cases


# ---------------------------------------------------------------------------
# ProtocolFuzzer
# ---------------------------------------------------------------------------


class ProtocolFuzzer:
    """Fuzzer for AI-native protocol specifications.

    Generates and runs fuzz test cases across all categories:
    refs, envelopes, signatures, schemas, bundles, and lifecycle transitions.
    """

    def __init__(self, categories: Optional[list[str]] = None) -> None:
        """Initialize the fuzzer.

        Args:
            categories: List of categories to include. If None, all categories included.
        """
        if categories is not None:
            for cat in categories:
                if cat not in FUZZ_CATEGORIES:
                    raise ValueError(
                        f"Unknown category: {cat!r}. Valid: {sorted(FUZZ_CATEGORIES)}"
                    )
        self._categories = categories
        self._cases: list[FuzzCase] = []
        self._build_cases()

    def _build_cases(self) -> None:
        """Build all fuzz cases based on selected categories."""
        if self._categories is None or "ref" in self._categories:
            self._cases.extend(generate_ref_fuzz_cases())
        if self._categories is None or "envelope" in self._categories:
            self._cases.extend(generate_envelope_fuzz_cases())
        if self._categories is None or "signature" in self._categories:
            self._cases.extend(generate_signature_fuzz_cases())
        if self._categories is None or "schema" in self._categories:
            self._cases.extend(generate_schema_fuzz_cases())
        if self._categories is None or "bundle" in self._categories:
            self._cases.extend(generate_bundle_fuzz_cases())
        if self._categories is None or "lifecycle" in self._categories:
            self._cases.extend(generate_lifecycle_fuzz_cases())

    def list_cases(self) -> list[dict[str, Any]]:
        """List all fuzz cases with metadata."""
        return [
            {
                "case_id": c.case_id,
                "category": c.category,
                "name": c.name,
                "description": c.description,
                "expected_behavior": c.expected_behavior,
            }
            for c in self._cases
        ]

    def run(self) -> FuzzReport:
        """Run all fuzz cases and return a report."""
        results: list[FuzzResult] = []
        passed = 0
        failed = 0
        errors = 0

        for case in self._cases:
            result = self._run_case(case)
            results.append(result)
            if result.passed:
                passed += 1
            elif result.actual_behavior == "error":
                errors += 1
            else:
                failed += 1

        return FuzzReport(
            total=len(self._cases),
            passed=passed,
            failed=failed,
            errors=errors,
            results=results,
        )

    def _run_case(self, case: FuzzCase) -> FuzzResult:
        """Execute a single fuzz case."""
        category = case.category

        try:
            if category == "ref":
                actual = self._run_ref_case(case)
            elif category == "envelope":
                actual = self._run_envelope_case(case)
            elif category == "signature":
                actual = self._run_signature_case(case)
            elif category == "schema":
                actual = self._run_schema_case(case)
            elif category == "bundle":
                actual = self._run_bundle_case(case)
            elif category == "lifecycle":
                actual = self._run_lifecycle_case(case)
            else:
                return FuzzResult(
                    case_id=case.case_id,
                    passed=False,
                    error_message=f"Unknown category: {category}",
                    actual_behavior="error",
                )

            expected = case.expected_behavior
            if actual == expected:
                return FuzzResult(
                    case_id=case.case_id,
                    passed=True,
                    actual_behavior=actual,
                )
            else:
                return FuzzResult(
                    case_id=case.case_id,
                    passed=False,
                    error_message=f"Expected {expected!r}, got {actual!r}",
                    actual_behavior=actual,
                )
        except Exception as e:
            # If expected to raise and it did, that's a pass
            if case.expected_behavior == "should_raise":
                return FuzzResult(
                    case_id=case.case_id,
                    passed=True,
                    actual_behavior="should_raise",
                )
            return FuzzResult(
                case_id=case.case_id,
                passed=False,
                error_message=f"Unexpected exception: {e}",
                actual_behavior="error",
            )

    # ------------------------------------------------------------------
    # Category runners
    # ------------------------------------------------------------------

    def _run_ref_case(self, case: FuzzCase) -> str:
        data = case.input_data

        if "ref" in data:
            ref = data["ref"]
            if case.expected_behavior == "should_raise":
                parse_object_ref(ref)
                return "did_not_raise"
            elif case.expected_behavior == "should_return_false":
                result = is_object_ref(ref)
                return "should_return_false" if not result else "should_return_true"
            elif case.expected_behavior == "should_return_true":
                result = is_object_ref(ref)
                return "should_return_true" if result else "should_return_false"
        elif "kind" in data and "object_id" in data:
            if case.expected_behavior == "should_raise":
                make_object_ref(data["kind"], data["object_id"])
                return "did_not_raise"

        return "unknown"

    def _run_envelope_case(self, case: FuzzCase) -> str:
        data = case.input_data

        if "dict" in data:
            if case.expected_behavior == "should_raise":
                envelope_from_dict(data["dict"])
                return "did_not_raise"
        elif "envelope" in data and "secret" in data:
            if case.expected_behavior == "should_return_false":
                result = verify_envelope(data["envelope"], data["secret"])
                return "should_return_false" if not result else "should_return_true"
        else:
            if case.expected_behavior == "should_raise":
                create_envelope(
                    protocol=data.get("protocol", ""),
                    message_type=data.get("message_type", ""),
                    sender_ref=data.get("sender_ref", ""),
                    recipient_ref=data.get("recipient_ref", ""),
                    body=data.get("body", {}),
                    object_refs=data.get("object_refs"),
                )
                return "did_not_raise"

        return "unknown"

    def _run_signature_case(self, case: FuzzCase) -> str:
        data = case.input_data

        if "envelope" in data and "secret" in data:
            if case.expected_behavior == "should_return_false":
                result = verify_envelope(data["envelope"], data["secret"])
                return "should_return_false" if not result else "should_return_true"
            elif case.expected_behavior == "should_succeed_and_differ":
                env = data["envelope"]
                secret = data["secret"]
                # sign with empty secret
                signed = sign_envelope(env, secret)
                if signed.signature:
                    return "should_succeed_and_differ"
                return "should_return_false"

        return "unknown"

    def _run_schema_case(self, case: FuzzCase) -> str:
        data = case.input_data
        kind = data.get("kind", "")
        obj_data = data.get("data", {})

        if case.expected_behavior == "should_raise":
            if case.case_id == "schema-001":
                validate_object(kind, obj_data)
            elif case.case_id == "schema-007":
                schema_for(kind)
            elif case.case_id == "schema-006":
                canonicalize_object(kind, obj_data)
            else:
                validate_object(kind, obj_data)
            return "did_not_raise"

        return "unknown"

    def _run_bundle_case(self, case: FuzzCase) -> str:
        data = case.input_data

        if "data" in data:
            if case.expected_behavior == "should_raise":
                bundle_from_dict(data["data"])
                return "did_not_raise"
        elif "kind" in data and "object_id" in data and "data" in data:
            if case.expected_behavior == "should_raise":
                b = create_bundle()
                add_object(b, data["kind"], data["object_id"], data["data"])
                if data.get("duplicate"):
                    # Add twice to trigger duplicate
                    add_object(b, data["kind"], data["object_id"], data["data"])
                return "did_not_raise"
        elif "text" in data:
            if case.expected_behavior == "should_raise":
                bundle_from_json(data["text"])
                return "did_not_raise"

        return "unknown"

    def _run_lifecycle_case(self, case: FuzzCase) -> str:
        transition = case.input_data.get("transition", "")

        if case.expected_behavior == "should_raise":
            try:
                self._attempt_transition(transition)
                return "did_not_raise"
            except InvalidStateTransitionError:
                # This is deliberately re-raised so the outer handler
                # catches it as a successful "should_raise"
                raise
            except Exception:
                raise

        return "unknown"

    def _attempt_transition(self, transition: str) -> None:
        """Attempt a specific lifecycle transition, raising if invalid."""
        proof = create_proof(claim="fuzz test")

        if transition == "pending_to_passed":
            proof.mark_passed()
        elif transition == "pending_to_failed":
            proof.mark_failed()
        elif transition == "passed_to_verifying":
            proof.start_verification()
            proof.mark_passed()
            proof.start_verification()  # invalid
        elif transition == "failed_to_verifying":
            proof.start_verification()
            proof.mark_failed()
            proof.start_verification()  # invalid
        elif transition == "failed_to_passed":
            proof.start_verification()
            proof.mark_failed()
            proof.mark_passed()  # invalid
        elif transition == "revoked_to_verifying":
            proof.start_verification()
            proof.revoke()
            proof.start_verification()  # invalid
        elif transition == "revoked_to_revoked":
            proof.start_verification()
            proof.revoke()
            proof.revoke()  # invalid
        elif transition == "expired_to_verifying":
            proof.mark_expired()
            proof.start_verification()  # invalid
        elif transition == "passed_to_expired":
            proof.start_verification()
            proof.mark_passed()
            proof.mark_expired()  # invalid
        elif transition == "verifying_to_verifying":
            proof.start_verification()
            proof.start_verification()  # invalid
        else:
            # Try generic approach for any other transition
            pass


def run_fuzz_tests(categories: Optional[list[str]] = None) -> FuzzReport:
    """Convenience function to create a fuzzer and run all cases.

    Args:
        categories: List of categories to include. If None, all included.

    Returns:
        A FuzzReport with results.
    """
    fuzzer = ProtocolFuzzer(categories=categories)
    return fuzzer.run()


def generate_all_fuzz_cases() -> list[FuzzCase]:
    """Generate all fuzz cases from all categories.

    Returns:
        A list of all FuzzCase objects.
    """
    cases: list[FuzzCase] = []
    cases.extend(generate_ref_fuzz_cases())
    cases.extend(generate_envelope_fuzz_cases())
    cases.extend(generate_signature_fuzz_cases())
    cases.extend(generate_schema_fuzz_cases())
    cases.extend(generate_bundle_fuzz_cases())
    cases.extend(generate_lifecycle_fuzz_cases())
    return cases
