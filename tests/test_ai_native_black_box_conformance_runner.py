"""
Tests for the black‑box conformance runner.

Covers:
- Conforming adapter that passes all checks.
- Faulty adapter that fails specific checks.
- Serialization of the conformance report.
- Edge cases (adapter raising unexpected exceptions, returning None).
"""

import json

import pytest

from agent_environment_lab.ai_native.black_box_conformance_runner import (
    AdapterError,
    BlackBoxAdapter,
    BlackBoxConformanceRunner,
    CheckResult,
    CheckStatus,
    ConformanceReport,
)
from agent_environment_lab.ai_native.event_envelope import NormalizedEventEnvelope
from agent_environment_lab.ai_native.object_ref import (
    make_object_ref as real_make_object_ref,
    parse_object_ref as real_parse_object_ref,
    is_object_ref as real_is_object_ref,
    normalize_object_ref as real_normalize_object_ref,
    ObjectRef,
    UnknownKindError,
    InvalidObjectRefError,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    create_envelope as real_create_envelope,
    sign_envelope as real_sign_envelope,
    verify_envelope as real_verify_envelope,
    envelope_to_dict as real_envelope_to_dict,
    envelope_from_dict as real_envelope_from_dict,
    ProtocolEnvelope,
    InvalidProtocolError,
    InvalidReferenceError,
)
from agent_environment_lab.ai_native.event_envelope import (
    normalize_event as real_normalize_event,
    generate_correlation_id as real_generate_correlation_id,
)


# ---------------------------------------------------------------------------
# A fully conforming adapter that delegates to the real implementations.
# ---------------------------------------------------------------------------


class ConformingAdapter(BlackBoxAdapter):
    """Wraps the canonical implementation – should always pass."""

    def make_object_ref(self, kind, object_id):
        return real_make_object_ref(kind, object_id)

    def parse_object_ref(self, ref):
        return real_parse_object_ref(ref)

    def is_object_ref(self, ref):
        return real_is_object_ref(ref)

    def normalize_object_ref(self, ref):
        return real_normalize_object_ref(ref)

    def create_envelope(self, protocol, message_type, sender_ref, recipient_ref,
                        body, object_refs=None, nonce=None, created_at=None):
        return real_create_envelope(protocol, message_type, sender_ref, recipient_ref,
                                    body, object_refs=object_refs, nonce=nonce,
                                    created_at=created_at)

    def sign_envelope(self, envelope, secret):
        return real_sign_envelope(envelope, secret)

    def verify_envelope(self, envelope, secret):
        return real_verify_envelope(envelope, secret)

    def envelope_to_dict(self, envelope):
        return real_envelope_to_dict(envelope)

    def envelope_from_dict(self, data):
        return real_envelope_from_dict(data)

    def normalize_event(self, event_type, actor_id, intent_id, object_ref,
                        authority_ref, evidence=None, before_state=None,
                        after_state=None, verifier="", passed=None,
                        metadata=None, event_id=None, correlation_id=None):
        return real_normalize_event(
            event_type=event_type, actor_id=actor_id, intent_id=intent_id,
            object_ref=object_ref, authority_ref=authority_ref,
            evidence=evidence, before_state=before_state,
            after_state=after_state, verifier=verifier,
            passed=passed, metadata=metadata,
            event_id=event_id, correlation_id=correlation_id,
        )

    def generate_correlation_id(self):
        return real_generate_correlation_id()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestConformingAdapter:
    """Tests that the conforming adapter passes every check."""

    def test_run_all_pass(self):
        adapter = ConformingAdapter()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        assert report.total_checks == len(runner.list_checks())
        assert report.failed == 0, (
            f"Failures: {[r.error_message for r in report.results if r.status == CheckStatus.FAIL.value]}"
        )
        assert report.errors == 0, (
            f"Errors: {[r.error_message for r in report.results if r.status == CheckStatus.ERROR.value]}"
        )
        assert report.passed == report.total_checks

    def test_report_serialization(self):
        adapter = ConformingAdapter()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        json_repr = report.to_json()
        # Re‑parse
        restored = ConformanceReport.from_json(json_repr)
        assert restored.total_checks == report.total_checks
        assert restored.passed == report.passed
        assert restored.failed == report.failed
        assert restored.errors == report.errors
        assert len(restored.results) == len(report.results)
        # Check that a few results have the same check_id
        for orig, rest in zip(report.results, restored.results):
            assert orig.check_id == rest.check_id
            assert orig.status == rest.status

    def test_all_checks_listed(self):
        runner = BlackBoxConformanceRunner(ConformingAdapter())
        checks = runner.list_checks()
        assert len(checks) == len(runner._checks)
        # Verify that each listed check_id appears in the internal registry
        internal_ids = {cid for cid, _ in runner._checks}
        listed_ids = {c["check_id"] for c in checks}
        assert listed_ids == internal_ids


class TestFaultyAdapter:
    """Creates adapters that deliberately violate the spec."""

    def test_fails_verify_always_true(self):
        """An adapter that returns True for every verify call should fail."""
        class AlwaysVerify(ConformingAdapter):
            def verify_envelope(self, envelope, secret):
                return True

        adapter = AlwaysVerify()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        # The checks for wrong secret and unsigned should fail
        fail_ids = [r.check_id for r in report.results if r.status == CheckStatus.FAIL.value]
        assert "env-006" in fail_ids  # wrong secret
        assert "env-007" in fail_ids  # unsigned
        # Sign-verify roundtrip should pass because it expects True
        passing_ids = [r.check_id for r in report.results if r.status == CheckStatus.PASS.value]
        assert "env-005" in passing_ids

    def test_fails_verify_always_false(self):
        """Always returning False should cause sign/verify roundtrip to fail."""
        class NeverVerify(ConformingAdapter):
            def verify_envelope(self, envelope, secret):
                return False

        adapter = NeverVerify()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        fail_ids = [r.check_id for r in report.results if r.status == CheckStatus.FAIL.value]
        assert "env-005" in fail_ids  # roundtrip should fail

    def test_fails_make_object_ref_returns_invalid(self):
        """make_object_ref that returns an invalid ref should break parsing."""
        class BadMaker(ConformingAdapter):
            def make_object_ref(self, kind, object_id):
                return "not-a-valid-ref"

        adapter = BadMaker()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        # The roundtrip check will fail because parse_object_ref can't parse it
        fail_ids = [r.check_id for r in report.results if r.status == CheckStatus.FAIL.value]
        assert "ref-001" in fail_ids

    def test_parse_object_ref_returns_none(self):
        """Adapter that returns None from parse_object_ref causes an error."""
        class NoneParser(ConformingAdapter):
            def parse_object_ref(self, ref):
                return None

        adapter = NoneParser()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        # It will raise AdapterError, which the runner catches as an error
        error_ids = [r.check_id for r in report.results if r.status == CheckStatus.ERROR.value]
        assert "ref-001" in error_ids

    def test_envelope_create_returns_none(self):
        class NoneEnvelope(ConformingAdapter):
            def create_envelope(self, *args, **kwargs):
                return None

        adapter = NoneEnvelope()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        error_ids = [r.check_id for r in report.results if r.status == CheckStatus.ERROR.value]
        assert "env-001" in error_ids

    def test_normalize_event_returns_none(self):
        class NoneEvent(ConformingAdapter):
            def normalize_event(self, *args, **kwargs):
                return None

        adapter = NoneEvent()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        error_ids = [r.check_id for r in report.results if r.status == CheckStatus.ERROR.value]
        assert "event-001" in error_ids or "event-002" in error_ids


class TestEdgeCases:
    """Edge case behavior."""

    def test_adapter_that_raises_unexpected_exception_triggers_error(self):
        class EvilAdapter(ConformingAdapter):
            def make_object_ref(self, kind, object_id):
                raise RuntimeError("simulated crash")

        adapter = EvilAdapter()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        # ref-001 uses make_object_ref, should be an error
        ref_result = next(r for r in report.results if r.check_id == "ref-001")
        assert ref_result.status == CheckStatus.ERROR.value
        assert "simulated crash" in ref_result.error_message

    def test_missing_required_method(self):
        class IncompleteAdapter(BlackBoxAdapter):
            # Missing many methods – won't even instantiate correctly,
            # but if we try to use it, abstract method instantiation fails.
            pass

        with pytest.raises(TypeError):
            IncompleteAdapter()  # cannot instantiate abstract class

    def test_unexpected_kind_does_not_break_ref_check(self):
        """Even if adapter allows any kind, our test just expects roundtrip to preserve it."""
        class LaxAdapter(ConformingAdapter):
            def make_object_ref(self, kind, object_id):
                # Return a syntactically valid ref even for unknown kinds
                return f"ai://{kind}/{object_id}"

            def is_object_ref(self, ref):
                return ref.startswith("ai://")  # simplistic

            def parse_object_ref(self, ref):
                parts = ref[5:].split("/", 1)
                if len(parts) != 2:
                    raise InvalidObjectRefError(ref, "bad")
                kind, oid = parts
                return ObjectRef(kind=kind, object_id=oid)

        adapter = LaxAdapter()
        runner = BlackBoxConformanceRunner(adapter)
        report = runner.run()
        # Should still pass most checks, except maybe the invalid kind check (ref-002)
        # because the adapter does not raise on unknown kind. So that check will fail.
        fail_ids = [r.check_id for r in report.results if r.status == CheckStatus.FAIL.value]
        assert "ref-002" in fail_ids, "Adapter should have raised on unknown kind, but it didn't; test fails."

    def test_report_from_json_bad_input(self):
        with pytest.raises(Exception):
            ConformanceReport.from_json("not json")
        with pytest.raises(Exception):
            ConformanceReport.from_json('{"total": "not_int"}')
