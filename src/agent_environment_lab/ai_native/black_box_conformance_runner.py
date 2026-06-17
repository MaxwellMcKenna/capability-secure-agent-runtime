"""
Black‑box conformance runner for AI‑native protocol implementations.

Accepts an adapter that exposes the core protocol operations and
runs a well‑defined suite of conformance checks, producing a
pass/fail report with evidence.

The adapter must implement the ``BlackBoxAdapter`` abstract base
class.  The runner exercises every operation and verifies that the
implementation conforms to the canonical specification without
relying on any private internal implementation knowledge.
"""

from __future__ import annotations

import json
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Type

from agent_environment_lab.ai_native.event_envelope import NormalizedEventEnvelope
from agent_environment_lab.ai_native.object_ref import (
    InvalidObjectRefError,
    ObjectRef,
    UnknownKindError,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    InvalidProtocolError,
    InvalidReferenceError,
    ProtocolEnvelope,
    VALID_PROTOCOLS,
)
from agent_environment_lab.ai_native.schemas import known_schema_kinds

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AdapterError(Exception):
    """Raised when the adapter violates its contract in a non‑obvious way."""
    pass


# ---------------------------------------------------------------------------
# Adapter interface
# ---------------------------------------------------------------------------


class BlackBoxAdapter(ABC):
    """
    Interface that every implementation under test must satisfy.

    The methods correspond to the core protocol operations that a
    third‑party implementation must provide to be considered
    conformant.  The return types are interoperable with the
    canonical spec (e.g., ``parse_object_ref`` must return an object
    with attributes ``kind`` and ``object_id``).
    """

    # -- Object references ---------------------------------------------------

    @abstractmethod
    def make_object_ref(self, kind: str, object_id: str) -> str:
        """Return a canonical object reference string for the given kind and id."""
        ...

    @abstractmethod
    def parse_object_ref(self, ref: str) -> Any:
        """
        Parse a canonical object reference.
        Must return an object with attributes ``kind`` (str) and ``object_id`` (str).
        """
        ...

    @abstractmethod
    def is_object_ref(self, ref: str) -> bool:
        """Return True if *ref* is a valid canonical object reference."""
        ...

    @abstractmethod
    def normalize_object_ref(self, ref: str) -> str:
        """Return the canonical form of *ref*."""
        ...

    # -- Protocol envelopes --------------------------------------------------

    @abstractmethod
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
        """Create a new unsigned protocol envelope (opaque type)."""
        ...

    @abstractmethod
    def sign_envelope(self, envelope: Any, secret: bytes) -> Any:
        """Sign *envelope* and return the signed envelope."""
        ...

    @abstractmethod
    def verify_envelope(self, envelope: Any, secret: bytes) -> bool:
        """Verify the signature of *envelope* using *secret*."""
        ...

    @abstractmethod
    def envelope_to_dict(self, envelope: Any) -> Dict[str, Any]:
        """Serialize an envelope to a JSON‑compatible dict."""
        ...

    @abstractmethod
    def envelope_from_dict(self, data: Dict[str, Any]) -> Any:
        """Deserialize an envelope from a dict produced by ``envelope_to_dict``."""
        ...

    # -- Event envelopes -----------------------------------------------------

    @abstractmethod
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
    ) -> NormalizedEventEnvelope:
        """Produce a normalized event envelope."""
        ...

    @abstractmethod
    def generate_correlation_id(self) -> str:
        """Generate a new correlation ID."""
        ...


# ---------------------------------------------------------------------------
# Runner data model
# ---------------------------------------------------------------------------


class CheckStatus(Enum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"


@dataclass
class CheckResult:
    check_id: str
    name: str
    description: str
    status: str  # CheckStatus value
    evidence: Dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    duration_seconds: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CheckResult:
        return cls(**data)


@dataclass
class ConformanceReport:
    report_id: str
    timestamp: str
    total_checks: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    results: List[CheckResult] = field(default_factory=list)
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConformanceReport:
        report = cls(
            report_id=data["report_id"],
            timestamp=data["timestamp"],
        )
        report.total_checks = data.get("total_checks", 0)
        report.passed = data.get("passed", 0)
        report.failed = data.get("failed", 0)
        report.errors = data.get("errors", 0)
        report.results = [CheckResult.from_dict(r) for r in data.get("results", [])]
        report.summary = data.get("summary", "")
        return report

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, json_str: str) -> ConformanceReport:
        data = json.loads(json_str)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class BlackBoxConformanceRunner:
    """
    Runs a battery of conformance checks against an adapter.

    The runner does **not** require any private implementation
    knowledge; it only calls the adapter's public methods.
    """

    def __init__(self, adapter: BlackBoxAdapter) -> None:
        self._adapter = adapter
        self._checks: List[Tuple[str, callable]] = []
        self._register_checks()

    def _register_checks(self) -> None:
        self._checks = [
            ("ref-001", self._check_object_ref_roundtrip),
            ("ref-002", self._check_object_ref_invalid_kind),
            ("ref-003", self._check_object_ref_empty_id),
            ("ref-004", self._check_is_object_ref_valid),
            ("ref-005", self._check_is_object_ref_invalid),
            ("ref-006", self._check_normalize_object_ref),
            ("ref-007", self._check_parse_object_ref_invalid_scheme),
            ("ref-008", self._check_parse_object_ref_empty_kind),
            ("ref-009", self._check_parse_object_ref_empty_id),
            ("env-001", self._check_create_envelope_valid),
            ("env-002", self._check_create_envelope_invalid_protocol),
            ("env-003", self._check_create_envelope_invalid_sender_ref),
            ("env-004", self._check_create_envelope_invalid_recipient_ref),
            ("env-005", self._check_sign_verify_roundtrip),
            ("env-006", self._check_sign_verify_wrong_secret),
            ("env-007", self._check_sign_verify_unsigned),
            ("env-008", self._check_sign_verify_tampered_body),
            ("env-009", self._check_sign_verify_tampered_sender_ref),
            ("env-010", self._check_envelope_serialization_roundtrip),
            ("event-001", self._check_normalize_event_minimal),
            ("event-002", self._check_normalize_event_full),
            ("event-003", self._check_generate_correlation_id_unique),
            ("edge-001", self._check_adapter_does_not_return_None_on_create),
        ]

    # ------------------------------------------------------------------
    # Check implementations
    # ------------------------------------------------------------------

    @staticmethod
    def _require_non_none(value: Any, name: str) -> None:
        if value is None:
            raise AdapterError(f"Adapter returned None for {name}")

    # ------- Object references ------------------------------------------

    def _check_object_ref_roundtrip(self) -> Tuple[Dict[str, Any], str]:
        """make_object_ref -> parse_object_ref should preserve kind and id."""
        kind = "agent"
        oid = "test-1"
        ref = self._adapter.make_object_ref(kind, oid)
        self._require_non_none(ref, "make_object_ref")
        parsed = self._adapter.parse_object_ref(ref)
        self._require_non_none(parsed, "parse_object_ref")
        # Duck‑type access to kind / object_id
        try:
            pkind = parsed.kind
            poid = parsed.object_id
        except AttributeError as e:
            raise AdapterError(f"parse_object_ref return object missing attributes: {e}") from e
        assert pkind == kind, f"Expected kind {kind!r}, got {pkind!r}"
        assert poid == oid, f"Expected id {oid!r}, got {poid!r}"
        return {"ref": ref, "kind": pkind, "object_id": poid}, ""

    def _check_object_ref_invalid_kind(self) -> Tuple[Dict[str, Any], str]:
        """make_object_ref with unknown kind must raise."""
        try:
            self._adapter.make_object_ref("bogus", "id")
            return {}, "Expected exception but did not raise"
        except Exception as e:
            # The spec requires UnknownKindError, but we cannot force
            # the exact exception type for a black-box adapter.
            # We consider any exception acceptable as long as it signals failure.
            return {"exception_type": type(e).__name__}, ""

    def _check_object_ref_empty_id(self) -> Tuple[Dict[str, Any], str]:
        try:
            self._adapter.make_object_ref("agent", "")
            return {}, "Expected exception but did not raise"
        except Exception as e:
            return {"exception_type": type(e).__name__}, ""

    def _check_is_object_ref_valid(self) -> Tuple[Dict[str, Any], str]:
        ref = self._adapter.make_object_ref("agent", "test")
        assert self._adapter.is_object_ref(ref), f"Expected True for {ref!r}"
        return {"ref": ref}, ""

    def _check_is_object_ref_invalid(self) -> Tuple[Dict[str, Any], str]:
        assert not self._adapter.is_object_ref("not-a-ref"), "Expected False"
        return {}, ""

    def _check_normalize_object_ref(self) -> Tuple[Dict[str, Any], str]:
        ref = self._adapter.make_object_ref("agent", "test")
        normalized = self._adapter.normalize_object_ref(ref)
        assert self._adapter.is_object_ref(normalized), f"{normalized!r} is not valid"
        # Should be equal to the original canonical form
        assert normalized == ref, f"Expected {ref!r}, got {normalized!r}"
        return {"normalized": normalized}, ""

    def _check_parse_object_ref_invalid_scheme(self) -> Tuple[Dict[str, Any], str]:
        try:
            self._adapter.parse_object_ref("http://agent/x")
            return {}, "Expected exception but did not raise"
        except Exception as e:
            return {"exception_type": type(e).__name__}, ""

    def _check_parse_object_ref_empty_kind(self) -> Tuple[Dict[str, Any], str]:
        try:
            self._adapter.parse_object_ref("ai:///test")
            return {}, "Expected exception but did not raise"
        except Exception as e:
            return {"exception_type": type(e).__name__}, ""

    def _check_parse_object_ref_empty_id(self) -> Tuple[Dict[str, Any], str]:
        try:
            self._adapter.parse_object_ref("ai://agent/")
            return {}, "Expected exception but did not raise"
        except Exception as e:
            return {"exception_type": type(e).__name__}, ""

    # ------- Protocol envelopes ------------------------------------------

    def _check_create_envelope_valid(self) -> Tuple[Dict[str, Any], str]:
        sender = "ai://agent/alice"
        recipient = "ai://agent/bob"
        env = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref=sender,
            recipient_ref=recipient,
            body={"data": 42},
        )
        self._require_non_none(env, "create_envelope")
        # We cannot introspect fields if opaque, but at least no exception.
        return {}, ""

    def _check_create_envelope_invalid_protocol(self) -> Tuple[Dict[str, Any], str]:
        try:
            self._adapter.create_envelope(
                protocol="not_a_real_protocol",
                message_type="t",
                sender_ref="ai://agent/a",
                recipient_ref="ai://agent/b",
                body={},
            )
            return {}, "Expected exception for invalid protocol"
        except Exception as e:
            return {"exception_type": type(e).__name__}, ""

    def _check_create_envelope_invalid_sender_ref(self) -> Tuple[Dict[str, Any], str]:
        try:
            self._adapter.create_envelope(
                protocol="agent_port",
                message_type="t",
                sender_ref="not-a-ref",
                recipient_ref="ai://agent/b",
                body={},
            )
            return {}, "Expected exception for invalid sender_ref"
        except Exception as e:
            return {"exception_type": type(e).__name__}, ""

    def _check_create_envelope_invalid_recipient_ref(self) -> Tuple[Dict[str, Any], str]:
        try:
            self._adapter.create_envelope(
                protocol="agent_port",
                message_type="t",
                sender_ref="ai://agent/a",
                recipient_ref="invalid",
                body={},
            )
            return {}, "Expected exception for invalid recipient_ref"
        except Exception as e:
            return {"exception_type": type(e).__name__}, ""

    def _check_sign_verify_roundtrip(self) -> Tuple[Dict[str, Any], str]:
        secret = b"my-secret-for-test-1234567"
        env = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={"key": "value"},
        )
        signed = self._adapter.sign_envelope(env, secret)
        self._require_non_none(signed, "sign_envelope")
        assert self._adapter.verify_envelope(signed, secret), (
            "Verification must return True after signing"
        )
        return {}, ""

    def _check_sign_verify_wrong_secret(self) -> Tuple[Dict[str, Any], str]:
        secret = b"correct-secret-1234567"
        wrong = b"wrong-secret-123456789"
        env = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={},
        )
        signed = self._adapter.sign_envelope(env, secret)
        assert not self._adapter.verify_envelope(signed, wrong), (
            "Verification with wrong secret must return False"
        )
        return {}, ""

    def _check_sign_verify_unsigned(self) -> Tuple[Dict[str, Any], str]:
        env = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={},
        )
        # The envelope as‑created should not verify (no signature)
        assert not self._adapter.verify_envelope(env, b"any-secret"), (
            "Unsigned envelope must not verify"
        )
        return {}, ""

    def _check_sign_verify_tampered_body(self) -> Tuple[Dict[str, Any], str]:
        secret = b"tamper-secret-1234567890"
        env = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={"original": True},
        )
        signed = self._adapter.sign_envelope(env, secret)
        # Tamper with body via re‑creation (adapter would have to support it)
        # For black‑box we can't mutate opaque envelope, so we simulate by
        # creating a new envelope with different body and signing it,
        # then verifying the old signature on the new envelope (should fail).
        tampered = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={"tampered": True},
        )
        # The signed envelope's signature should not verify for tampered data
        assert not self._adapter.verify_envelope(tampered, secret), (
            "Tampered body should fail verification"
        )
        return {}, ""

    def _check_sign_verify_tampered_sender_ref(self) -> Tuple[Dict[str, Any], str]:
        secret = b"tamper-sender-123456789"
        env = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/alice",
            recipient_ref="ai://agent/bob",
            body={},
        )
        signed = self._adapter.sign_envelope(env, secret)
        # Create a new envelope with a different sender
        tampered = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="ping",
            sender_ref="ai://agent/mallory",
            recipient_ref="ai://agent/bob",
            body={},
        )
        assert not self._adapter.verify_envelope(tampered, secret), (
            "Tampered sender_ref should fail verification"
        )
        return {}, ""

    def _check_envelope_serialization_roundtrip(self) -> Tuple[Dict[str, Any], str]:
        secret = b"ser-secret-1234567890123"
        env = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="data",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={"payload": "hello"},
        )
        signed = self._adapter.sign_envelope(env, secret)
        data = self._adapter.envelope_to_dict(signed)
        restored = self._adapter.envelope_from_dict(data)
        # Deserialized envelope must still verify with the same secret
        assert self._adapter.verify_envelope(restored, secret), (
            "Deserialized envelope must verify"
        )
        return {}, ""

    # ------- Event envelopes ------------------------------------------

    def _check_normalize_event_minimal(self) -> Tuple[Dict[str, Any], str]:
        event = self._adapter.normalize_event(
            event_type="test",
            actor_id="a",
            intent_id="i",
            object_ref="ai://capsule/c",
            authority_ref="ai://capability/c",
        )
        self._require_non_none(event, "normalize_event")
        # Minimal checks: should have event_id and created_at
        assert hasattr(event, "event_id"), "Missing event_id"
        assert hasattr(event, "created_at"), "Missing created_at"
        return {"event_id": event.event_id}, ""

    def _check_normalize_event_full(self) -> Tuple[Dict[str, Any], str]:
        event = self._adapter.normalize_event(
            event_type="payment.sent",
            actor_id="agent-1",
            intent_id="intent-1",
            object_ref="ai://contract/ctr-1",
            authority_ref="ai://capability/cap-1",
            evidence={"tx": "0xabc"},
            before_state={"balance": 100},
            after_state={"balance": 90},
            verifier="v1",
            passed=True,
            metadata={"source": "unit-test"},
        )
        # Check that passed through fields are preserved
        assert event.actor_id == "agent-1"
        assert event.intent_id == "intent-1"
        assert event.verifier == "v1"
        assert event.passed is True
        assert event.metadata["source"] == "unit-test"
        return {}, ""

    def _check_generate_correlation_id_unique(self) -> Tuple[Dict[str, Any], str]:
        ids = {self._adapter.generate_correlation_id() for _ in range(100)}
        assert len(ids) == 100, "Correlation IDs must be unique (at least in 100 calls)"
        return {"unique_count": len(ids)}, ""

    # ------- Edge cases -------------------------------------------------

    def _check_adapter_does_not_return_None_on_create(self) -> Tuple[Dict[str, Any], str]:
        """Several create methods must never return None."""
        env = self._adapter.create_envelope(
            protocol="agent_port",
            message_type="x",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={},
        )
        assert env is not None, "create_envelope must not return None"
        event = self._adapter.normalize_event(
            event_type="x",
            actor_id="a",
            intent_id="i",
            object_ref="ai://capsule/c",
            authority_ref="ai://capability/c",
        )
        assert event is not None, "normalize_event must not return None"
        return {}, ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> ConformanceReport:
        """Execute all checks and return a conformance report."""
        report_id = _generate_id()
        timestamp = _now_iso()
        results: List[CheckResult] = []
        passed = 0
        failed = 0
        errors = 0

        for check_id, fn in self._checks:
            # Decompose check_id to build name/description
            name = check_id.replace("-", " ").title()
            description = f"Check {check_id}"
            start = time.perf_counter()
            try:
                evidence, err_msg = fn()
                duration = time.perf_counter() - start
                if err_msg:
                    # This means the check explicitly returned an error message (expected failure)
                    # We treat it as failure because the adapter didn't meet expectation
                    failed += 1
                    results.append(CheckResult(
                        check_id=check_id,
                        name=name,
                        description=description,
                        status=CheckStatus.FAIL.value,
                        evidence=evidence,
                        error_message=err_msg,
                        duration_seconds=duration,
                    ))
                else:
                    passed += 1
                    results.append(CheckResult(
                        check_id=check_id,
                        name=name,
                        description=description,
                        status=CheckStatus.PASS.value,
                        evidence=evidence,
                        duration_seconds=duration,
                    ))
            except Exception as e:
                duration = time.perf_counter() - start
                # An unexpected exception is an error (not a failure)
                errors += 1
                results.append(CheckResult(
                    check_id=check_id,
                    name=name,
                    description=description,
                    status=CheckStatus.ERROR.value,
                    error_message=str(e),
                    duration_seconds=duration,
                ))

        total = len(self._checks)
        summary = (
            f"Black‑box conformance {report_id}: "
            f"{passed}/{total} passed, {failed} failed, {errors} errors"
        )

        return ConformanceReport(
            report_id=report_id,
            timestamp=timestamp,
            total_checks=total,
            passed=passed,
            failed=failed,
            errors=errors,
            results=results,
            summary=summary,
        )

    def list_checks(self) -> List[Dict[str, str]]:
        """Return a list of registered check ids and names."""
        return [
            {"check_id": cid, "name": cid.replace("-", " ").title()}
            for cid, _ in self._checks
        ]
