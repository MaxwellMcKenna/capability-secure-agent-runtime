"""
Tests for protocol fuzz tests module.

Exercises the ProtocolFuzzer across all categories, verifying that
fuzz cases correctly catch malformed inputs and that valid inputs
are not incorrectly flagged.
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.protocol_fuzz_tests import (
    ProtocolFuzzer,
    FuzzCase,
    FuzzResult,
    FuzzReport,
    run_fuzz_tests,
    generate_all_fuzz_cases,
    generate_ref_fuzz_cases,
    generate_envelope_fuzz_cases,
    generate_signature_fuzz_cases,
    generate_schema_fuzz_cases,
    generate_bundle_fuzz_cases,
    generate_lifecycle_fuzz_cases,
    FUZZ_CATEGORIES,
)

from agent_environment_lab.ai_native.object_ref import (
    make_object_ref,
    parse_object_ref,
    is_object_ref,
    ObjectRef,
)
from agent_environment_lab.ai_native.protocol_envelope import (
    create_envelope,
    sign_envelope,
    verify_envelope,
    envelope_to_dict,
    envelope_from_dict,
    ProtocolEnvelope,
)
from agent_environment_lab.ai_native.schemas import (
    validate_object,
    canonicalize_object,
    schema_for,
    known_schema_kinds,
    UnknownKindError as SchemaUnknownKindError,
    ValidationError as SchemaValidationError,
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
)
from agent_environment_lab.ai_native.proof_model import (
    Proof,
    ProofState,
    create_proof,
    InvalidStateTransitionError,
)


# ---------------------------------------------------------------------------
# Tests: Fuzz case generation
# ---------------------------------------------------------------------------


class TestFuzzCaseGeneration:
    """Tests for fuzz case generation functions."""

    def test_generate_ref_fuzz_cases_returns_cases(self):
        """Ref fuzz cases should return a non-empty list."""
        cases = generate_ref_fuzz_cases()
        assert len(cases) > 0
        for case in cases:
            assert case.category == "ref"
            assert case.case_id.startswith("ref-")
            assert case.name
            assert case.description
            assert case.expected_behavior in (
                "should_raise",
                "should_return_false",
                "should_return_true",
            )

    def test_generate_envelope_fuzz_cases_returns_cases(self):
        """Envelope fuzz cases should return a non-empty list."""
        cases = generate_envelope_fuzz_cases()
        assert len(cases) > 0
        for case in cases:
            assert case.category == "envelope"
            assert case.case_id.startswith("env-")

    def test_generate_signature_fuzz_cases_returns_cases(self):
        """Signature fuzz cases should return a non-empty list."""
        cases = generate_signature_fuzz_cases()
        assert len(cases) > 0
        for case in cases:
            assert case.category == "signature"
            assert case.case_id.startswith("sig-")

    def test_generate_schema_fuzz_cases_returns_cases(self):
        """Schema fuzz cases should return a non-empty list."""
        cases = generate_schema_fuzz_cases()
        assert len(cases) > 0
        for case in cases:
            assert case.category == "schema"
            assert case.case_id.startswith("schema-")

    def test_generate_bundle_fuzz_cases_returns_cases(self):
        """Bundle fuzz cases should return a non-empty list."""
        cases = generate_bundle_fuzz_cases()
        assert len(cases) > 0
        for case in cases:
            assert case.category == "bundle"
            assert case.case_id.startswith("bundle-")

    def test_generate_lifecycle_fuzz_cases_returns_cases(self):
        """Lifecycle fuzz cases should return a non-empty list."""
        cases = generate_lifecycle_fuzz_cases()
        assert len(cases) > 0
        for case in cases:
            assert case.category == "lifecycle"
            assert case.case_id.startswith("lifecycle-")

    def test_generate_all_fuzz_cases_covers_all_categories(self):
        """All fuzz cases should cover every known category."""
        cases = generate_all_fuzz_cases()
        categories_found = {case.category for case in cases}
        assert categories_found == FUZZ_CATEGORIES


# ---------------------------------------------------------------------------
# Tests: ProtocolFuzzer
# ---------------------------------------------------------------------------


class TestProtocolFuzzer:
    """Tests for the ProtocolFuzzer class."""

    def test_initializes_with_all_categories_by_default(self):
        """Should include all categories when none specified."""
        fuzzer = ProtocolFuzzer()
        cases = fuzzer.list_cases()
        categories = {c["category"] for c in cases}
        assert categories == FUZZ_CATEGORIES

    def test_initializes_with_subset_of_categories(self):
        """Should include only specified categories."""
        fuzzer = ProtocolFuzzer(categories=["ref", "lifecycle"])
        cases = fuzzer.list_cases()
        categories = {c["category"] for c in cases}
        assert "ref" in categories
        assert "lifecycle" in categories
        assert "envelope" not in categories

    def test_initializes_with_invalid_category_raises(self):
        """Should raise ValueError for unknown category."""
        with pytest.raises(ValueError, match="Unknown category"):
            ProtocolFuzzer(categories=["bogus"])

    def test_list_cases_returns_valid_metadata(self):
        """Listed cases should have required metadata keys."""
        fuzzer = ProtocolFuzzer()
        cases = fuzzer.list_cases()
        for case in cases:
            assert "case_id" in case
            assert "category" in case
            assert "name" in case
            assert "description" in case
            assert "expected_behavior" in case

    def test_run_returns_fuzz_report(self):
        """Running the fuzzer should return a FuzzReport."""
        fuzzer = ProtocolFuzzer()
        report = fuzzer.run()
        assert isinstance(report, FuzzReport)
        assert report.total > 0
        assert report.passed + report.failed + report.errors == report.total

    def test_run_all_cases_pass(self):
        """All generated fuzz cases should pass (they test expected invalid inputs)."""
        fuzzer = ProtocolFuzzer()
        report = fuzzer.run()
        assert report.failed == 0, (
            f"Fuzz cases failed: "
            + "; ".join(
                r.error_message
                for r in report.results
                if not r.passed and r.actual_behavior != "error"
            )
        )
        assert report.errors == 0, (
            f"Fuzz cases errored: "
            + "; ".join(
                r.error_message
                for r in report.results
                if not r.passed and r.actual_behavior == "error"
            )
        )

    def test_run_ref_category_only(self):
        """Running only ref category should pass all ref cases."""
        fuzzer = ProtocolFuzzer(categories=["ref"])
        report = fuzzer.run()
        assert report.total == len(generate_ref_fuzz_cases())
        assert report.failed == 0
        assert report.errors == 0

    def test_run_envelope_category_only(self):
        """Running only envelope category should pass all envelope cases."""
        fuzzer = ProtocolFuzzer(categories=["envelope"])
        report = fuzzer.run()
        assert report.total == len(generate_envelope_fuzz_cases())
        assert report.failed == 0
        assert report.errors == 0

    def test_run_signature_category_only(self):
        """Running only signature category should pass all signature cases."""
        fuzzer = ProtocolFuzzer(categories=["signature"])
        report = fuzzer.run()
        assert report.total == len(generate_signature_fuzz_cases())
        assert report.failed == 0
        assert report.errors == 0

    def test_run_schema_category_only(self):
        """Running only schema category should pass all schema cases."""
        fuzzer = ProtocolFuzzer(categories=["schema"])
        report = fuzzer.run()
        assert report.total == len(generate_schema_fuzz_cases())
        assert report.failed == 0
        assert report.errors == 0

    def test_run_bundle_category_only(self):
        """Running only bundle category should pass all bundle cases."""
        fuzzer = ProtocolFuzzer(categories=["bundle"])
        report = fuzzer.run()
        assert report.total == len(generate_bundle_fuzz_cases())
        assert report.failed == 0
        assert report.errors == 0

    def test_run_lifecycle_category_only(self):
        """Running only lifecycle category should pass all lifecycle cases."""
        fuzzer = ProtocolFuzzer(categories=["lifecycle"])
        report = fuzzer.run()
        assert report.total == len(generate_lifecycle_fuzz_cases())
        assert report.failed == 0
        assert report.errors == 0


# ---------------------------------------------------------------------------
# Tests: convenience function
# ---------------------------------------------------------------------------


class TestRunFuzzTests:
    """Tests for the run_fuzz_tests convenience function."""

    def test_run_fuzz_tests_all_categories(self):
        """Should run all categories and return a passing report."""
        report = run_fuzz_tests()
        assert isinstance(report, FuzzReport)
        assert report.total > 0
        assert report.failed == 0
        assert report.errors == 0

    def test_run_fuzz_tests_subset(self):
        """Should run only specified categories."""
        report = run_fuzz_tests(categories=["signature", "lifecycle"])
        assert report.total > 0
        assert report.failed == 0
        assert report.errors == 0
        categories = {r.case_id.split("-")[0] for r in report.results}
        # signature cases start with "sig", lifecycle with "lifecycle"
        # But case_ids like "sig-001" or "lifecycle-001" help us check
        has_sig = any(r.case_id.startswith("sig-") for r in report.results)
        has_lifecycle = any(r.case_id.startswith("lifecycle-") for r in report.results)
        has_env = any(r.case_id.startswith("env-") for r in report.results)
        assert has_sig
        assert has_lifecycle
        assert not has_env


# ---------------------------------------------------------------------------
# Tests: FuzzResult and FuzzReport serialization
# ---------------------------------------------------------------------------


class TestFuzzSerialization:
    """Tests for FuzzResult and FuzzReport serialization."""

    def test_fuzz_result_to_dict_and_back(self):
        """FuzzResult should roundtrip through dict."""
        result = FuzzResult(
            case_id="test-001",
            passed=True,
            actual_behavior="should_raise",
        )
        data = result.to_dict()
        restored = FuzzResult.from_dict(data)
        assert restored.case_id == result.case_id
        assert restored.passed == result.passed
        assert restored.actual_behavior == result.actual_behavior

    def test_fuzz_report_to_dict_and_back(self):
        """FuzzReport should roundtrip through dict."""
        report = FuzzReport(
            total=2,
            passed=2,
            failed=0,
            errors=0,
            results=[
                FuzzResult(case_id="a", passed=True, actual_behavior="should_raise"),
                FuzzResult(case_id="b", passed=True, actual_behavior="should_return_false"),
            ],
        )
        data = report.to_dict()
        restored = FuzzReport.from_dict(data)
        assert restored.total == report.total
        assert restored.passed == report.passed
        assert restored.failed == report.failed
        assert restored.errors == report.errors
        assert len(restored.results) == len(report.results)
        assert restored.results[0].case_id == "a"
        assert restored.results[1].case_id == "b"


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestProtocolFuzzEdgeCases:
    """Edge case tests for protocol fuzzer."""

    def test_valid_refs_are_not_caught_by_ref_fuzz(self):
        """Valid object references should not fail in fuzz cases (fuzz cases are for malformed)."""
        # Create a valid ref - this shouldn't be in the fuzz cases as a failure
        valid_ref = make_object_ref("agent", "test-agent")
        assert is_object_ref(valid_ref)
        parsed = parse_object_ref(valid_ref)
        assert parsed.kind == "agent"

    def test_valid_envelope_verification_works(self):
        """Valid signatures should verify correctly (fuzz only tests invalid)."""
        secret = b"valid-secret-32-bytes-for-testing!!"
        env = create_envelope(
            protocol="agent_port",
            message_type="test",
            sender_ref="ai://agent/a",
            recipient_ref="ai://agent/b",
            body={"key": "value"},
        )
        signed = sign_envelope(env, secret)
        assert verify_envelope(signed, secret)

    def test_valid_schema_validation_works(self):
        """Valid schema objects should validate (fuzz only tests invalid)."""
        valid_intent = {
            "intent_id": "intent-1",
            "owner": "principal-1",
            "goal": "test",
            "state": "active",
            "priority": 1.0,
            "constraints": [],
            "capsule_refs": [],
        }
        validate_object("intent", valid_intent)

    def test_valid_bundle_works(self):
        """Valid bundles should work (fuzz only tests invalid)."""
        b = create_bundle()
        agent_data = {
            "agent_id": "agent-1",
            "identity": {"name": "Test"},
            "capabilities": [],
            "instruments": [],
            "budget": {"max_cost": 100, "currency": "credits"},
            "policy_refs": [],
            "reputation": 0.5,
            "ports": {},
        }
        b2 = add_object(b, "agent", "agent-1", agent_data)
        report = validate_bundle(b2)
        assert report["valid"]

    def test_valid_proof_lifecycle_works(self):
        """Valid proof lifecycle should work (fuzz only tests invalid transitions)."""
        proof = create_proof(claim="valid test")
        assert proof.state == ProofState.PENDING.value
        proof.start_verification()
        assert proof.state == ProofState.VERIFYING.value
        proof.mark_passed()
        assert proof.state == ProofState.PASSED.value

    def test_fuzzer_with_empty_category_list(self):
        """Fuzzer with empty category list should have no cases."""
        fuzzer = ProtocolFuzzer(categories=[])
        assert len(fuzzer.list_cases()) == 0
        report = fuzzer.run()
        assert report.total == 0
        assert report.passed == 0

    def test_fuzz_case_dataclass_construction(self):
        """FuzzCase should be constructable with all fields."""
        case = FuzzCase(
            case_id="test-001",
            category="ref",
            name="Test case",
            description="A test case",
            input_data={"key": "value"},
            expected_behavior="should_raise",
        )
        assert case.case_id == "test-001"
        assert case.category == "ref"
        assert case.input_data == {"key": "value"}

    def test_fuzz_result_defaults(self):
        """FuzzResult defaults should be sensible."""
        result = FuzzResult(case_id="x", passed=False)
        assert result.error_message == ""
        assert result.actual_behavior == ""
        data = result.to_dict()
        assert data["case_id"] == "x"
        assert data["passed"] is False

    def test_fuzz_report_empty_defaults(self):
        """FuzzReport defaults should be zeroed."""
        report = FuzzReport()
        assert report.total == 0
        assert report.passed == 0
        assert report.failed == 0
        assert report.errors == 0
        assert report.results == []

    def test_fuzz_report_to_dict_includes_all_fields(self):
        """FuzzReport.to_dict should include all summary fields."""
        report = FuzzReport(total=5, passed=4, failed=1, errors=0)
        data = report.to_dict()
        assert data["total"] == 5
        assert data["passed"] == 4
        assert data["failed"] == 1
        assert data["errors"] == 0
        assert isinstance(data["results"], list)
