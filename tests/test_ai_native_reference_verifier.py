"""
Tests for the ReferenceVerifier module.
"""

import json
import pytest

from agent_environment_lab.ai_native.reference_verifier import (
    ReferenceVerifier,
    VerificationResult,
    VerificationPolicyInput,
    VerificationState,
    VerificationPolicy,
    ReferenceVerifierError,
    InvalidInputError,
    PolicyViolationError,
    verify_reference,
    verify_references,
    is_valid_reference,
    format_verification_result,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def verifier() -> ReferenceVerifier:
    return ReferenceVerifier()


@pytest.fixture
def strict_verifier() -> ReferenceVerifier:
    return ReferenceVerifier(
        policy=VerificationPolicyInput(policy=VerificationPolicy.STRICT.value)
    )


@pytest.fixture
def permissive_verifier() -> ReferenceVerifier:
    return ReferenceVerifier(
        policy=VerificationPolicyInput(policy=VerificationPolicy.PERMISSIVE.value)
    )


# ---------------------------------------------------------------------------
# Success cases
# ---------------------------------------------------------------------------


class TestVerifySuccess:
    """Tests for successful verification of valid references."""

    def test_valid_agent_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/test-1")
        assert result.is_valid is True
        assert result.kind == "agent"
        assert result.object_id == "test-1"
        assert result.state == VerificationState.VALID.value
        assert result.error_message == ""

    def test_valid_capsule_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://capsule/cap-123")
        assert result.is_valid is True
        assert result.kind == "capsule"
        assert result.object_id == "cap-123"

    def test_valid_intent_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://intent/my_intent.1")
        assert result.is_valid is True
        assert result.kind == "intent"
        assert result.object_id == "my_intent.1"

    def test_valid_capability_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://capability/cap-1")
        assert result.is_valid is True
        assert result.kind == "capability"
        assert result.object_id == "cap-1"

    def test_valid_contract_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://contract/contract-42")
        assert result.is_valid is True
        assert result.kind == "contract"
        assert result.object_id == "contract-42"

    def test_valid_proof_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://proof/proof_abc")
        assert result.is_valid is True
        assert result.kind == "proof"
        assert result.object_id == "proof_abc"

    def test_valid_event_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://event/evt-001")
        assert result.is_valid is True
        assert result.kind == "event"
        assert result.object_id == "evt-001"

    def test_valid_memory_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://memory/mem-xyz")
        assert result.is_valid is True
        assert result.kind == "memory"
        assert result.object_id == "mem-xyz"

    def test_valid_constraint_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://constraint/con-1")
        assert result.is_valid is True
        assert result.kind == "constraint"
        assert result.object_id == "con-1"

    def test_valid_resource_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://resource/res-99")
        assert result.is_valid is True
        assert result.kind == "resource"
        assert result.object_id == "res-99"

    def test_valid_route_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://route/route-alpha")
        assert result.is_valid is True
        assert result.kind == "route"
        assert result.object_id == "route-alpha"

    def test_valid_commit_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://commit/commit-001")
        assert result.is_valid is True
        assert result.kind == "commit"
        assert result.object_id == "commit-001"

    def test_valid_principal_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://principal/principal-1")
        assert result.is_valid is True
        assert result.kind == "principal"
        assert result.object_id == "principal-1"

    def test_valid_instrument_reference(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://instrument/instr-1")
        assert result.is_valid is True
        assert result.kind == "instrument"
        assert result.object_id == "instr-1"

    def test_valid_reference_with_dots(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/test.1.2.3")
        assert result.is_valid is True
        assert result.kind == "agent"
        assert result.object_id == "test.1.2.3"

    def test_valid_reference_with_hyphens(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://capsule/my-capsule-v2")
        assert result.is_valid is True
        assert result.kind == "capsule"
        assert result.object_id == "my-capsule-v2"

    def test_valid_reference_with_underscores(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://intent/my_intent_1")
        assert result.is_valid is True
        assert result.kind == "intent"
        assert result.object_id == "my_intent_1"


# ---------------------------------------------------------------------------
# Denial / Failure cases
# ---------------------------------------------------------------------------


class TestVerifyFailure:
    """Tests for verification failures with invalid references."""

    def test_empty_string(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("")
        assert result.is_valid is False
        assert result.state == VerificationState.ERROR.value
        assert "non-empty" in result.error_message

    def test_not_a_string(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify(123)  # type: ignore[arg-type]
        assert result.is_valid is False
        assert result.state == VerificationState.ERROR.value
        assert "non-empty string" in result.error_message

    def test_invalid_scheme(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("http://agent/x")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value
        assert "must start with 'ai://'" in result.error_message

    def test_missing_kind(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value

    def test_missing_id(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value
        assert "id is empty" in result.error_message

    def test_extra_path_segments(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/a/b")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value
        assert "extra path segments" in result.error_message

    def test_query_string(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/a?b=1")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value
        assert "query strings" in result.error_message

    def test_fragment(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/a#section")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value
        assert "fragments" in result.error_message

    def test_path_traversal(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/../secret")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value
        assert "path traversal" in result.error_message

    def test_invalid_characters_in_id(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/id with spaces")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value

    def test_unknown_kind_strict(self, strict_verifier: ReferenceVerifier) -> None:
        result = strict_verifier.verify("ai://unknown/x")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value
        assert "Unknown object kind" in result.error_message

    def test_empty_kind(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai:///id")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value

    def test_double_slash(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent//id")
        assert result.is_valid is False
        assert result.state == VerificationState.INVALID.value


# ---------------------------------------------------------------------------
# Policy tests
# ---------------------------------------------------------------------------


class TestPolicy:
    """Tests for policy enforcement."""

    def test_allowed_kinds(self, verifier: ReferenceVerifier) -> None:
        policy = VerificationPolicyInput(
            allowed_kinds={"agent", "capsule"},
            policy=VerificationPolicy.STRICT.value,
        )
        result = verifier.verify("ai://agent/test-1", policy=policy)
        assert result.is_valid is True

        result = verifier.verify("ai://capsule/cap-1", policy=policy)
        assert result.is_valid is True

        result = verifier.verify("ai://intent/int-1", policy=policy)
        assert result.is_valid is False
        assert "not in allowed kinds" in result.error_message

    def test_blocked_kinds(self, verifier: ReferenceVerifier) -> None:
        policy = VerificationPolicyInput(
            blocked_kinds={"intent", "proof"},
            policy=VerificationPolicy.STRICT.value,
        )
        result = verifier.verify("ai://agent/test-1", policy=policy)
        assert result.is_valid is True

        result = verifier.verify("ai://intent/int-1", policy=policy)
        assert result.is_valid is False
        assert "in blocked kinds" in result.error_message

        result = verifier.verify("ai://proof/proof-1", policy=policy)
        assert result.is_valid is False
        assert "in blocked kinds" in result.error_message

    def test_max_id_length(self, verifier: ReferenceVerifier) -> None:
        policy = VerificationPolicyInput(max_id_length=10)
        result = verifier.verify("ai://agent/short", policy=policy)
        assert result.is_valid is True

        result = verifier.verify("ai://agent/this-id-is-too-long", policy=policy)
        assert result.is_valid is False
        assert "exceeds max allowed" in result.error_message

    def test_permissive_policy_unknown_kind(self, permissive_verifier: ReferenceVerifier) -> None:
        result = permissive_verifier.verify("ai://unknown/x")
        assert result.is_valid is True
        assert result.state == VerificationState.VALID.value

    def test_policy_overrides_instance_policy(self) -> None:
        verifier = ReferenceVerifier(
            policy=VerificationPolicyInput(
                allowed_kinds={"agent"},
                policy=VerificationPolicy.STRICT.value,
            )
        )
        # Instance policy blocks non-agent kinds
        result = verifier.verify("ai://capsule/cap-1")
        assert result.is_valid is False

        # Override with permissive policy
        override_policy = VerificationPolicyInput(
            policy=VerificationPolicy.PERMISSIVE.value,
        )
        result = verifier.verify("ai://capsule/cap-1", policy=override_policy)
        assert result.is_valid is True


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    """Tests for VerificationResult serialization."""

    def test_to_dict(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/test-1")
        data = result.to_dict()
        assert data["is_valid"] is True
        assert data["kind"] == "agent"
        assert data["object_id"] == "test-1"
        assert data["reference"] == "ai://agent/test-1"
        assert data["verifier_type"] == "reference_verifier"
        assert data["schema_version"] == "1.0.0"

    def test_from_dict(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/test-1")
        data = result.to_dict()
        restored = VerificationResult.from_dict(data)
        assert restored.is_valid == result.is_valid
        assert restored.kind == result.kind
        assert restored.object_id == result.object_id
        assert restored.reference == result.reference
        assert restored.state == result.state

    def test_to_json(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/test-1")
        json_str = result.to_json()
        data = json.loads(json_str)
        assert data["is_valid"] is True
        assert data["kind"] == "agent"
        assert data["object_id"] == "test-1"

    def test_from_json(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/test-1")
        json_str = result.to_json()
        restored = VerificationResult.from_json(json_str)
        assert restored.is_valid == result.is_valid
        assert restored.kind == result.kind
        assert restored.object_id == result.object_id

    def test_invalid_result_serialization(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("invalid")
        data = result.to_dict()
        assert data["is_valid"] is False
        assert data["error_message"] != ""
        restored = VerificationResult.from_dict(data)
        assert restored.is_valid is False
        assert restored.error_message == result.error_message


# ---------------------------------------------------------------------------
# Batch verification tests
# ---------------------------------------------------------------------------


class TestBatchVerification:
    """Tests for batch verification."""

    def test_batch_all_valid(self, verifier: ReferenceVerifier) -> None:
        refs = [
            "ai://agent/a",
            "ai://capsule/b",
            "ai://intent/c",
        ]
        results = verifier.verify_batch(refs)
        assert len(results) == 3
        assert all(r.is_valid for r in results)

    def test_batch_mixed(self, verifier: ReferenceVerifier) -> None:
        refs = [
            "ai://agent/a",
            "invalid",
            "ai://capsule/b",
        ]
        results = verifier.verify_batch(refs)
        assert len(results) == 3
        assert results[0].is_valid is True
        assert results[1].is_valid is False
        assert results[2].is_valid is True

    def test_batch_all_invalid(self, verifier: ReferenceVerifier) -> None:
        refs = [
            "",
            "invalid",
            "http://bad",
        ]
        results = verifier.verify_batch(refs)
        assert len(results) == 3
        assert all(not r.is_valid for r in results)

    def test_batch_empty(self, verifier: ReferenceVerifier) -> None:
        results = verifier.verify_batch([])
        assert results == []


# ---------------------------------------------------------------------------
# Convenience function tests
# ---------------------------------------------------------------------------


class TestConvenienceFunctions:
    """Tests for convenience functions."""

    def test_verify_reference_valid(self) -> None:
        result = verify_reference("ai://agent/test-1")
        assert result.is_valid is True

    def test_verify_reference_invalid(self) -> None:
        result = verify_reference("invalid")
        assert result.is_valid is False

    def test_verify_reference_with_policy(self) -> None:
        policy = VerificationPolicyInput(allowed_kinds={"agent"})
        result = verify_reference("ai://capsule/cap-1", policy=policy)
        assert result.is_valid is False

    def test_verify_references_valid(self) -> None:
        results = verify_references(["ai://agent/a", "ai://capsule/b"])
        assert len(results) == 2
        assert all(r.is_valid for r in results)

    def test_verify_references_mixed(self) -> None:
        results = verify_references(["ai://agent/a", "invalid"])
        assert len(results) == 2
        assert results[0].is_valid is True
        assert results[1].is_valid is False

    def test_is_valid_reference_true(self) -> None:
        assert is_valid_reference("ai://agent/test-1") is True

    def test_is_valid_reference_false(self) -> None:
        assert is_valid_reference("invalid") is False
        assert is_valid_reference("") is False

    def test_format_verification_result_valid(self) -> None:
        result = verify_reference("ai://agent/test-1")
        formatted = format_verification_result(result)
        assert "VALID" in formatted
        assert "ai://agent/test-1" in formatted
        assert "kind='agent'" in formatted
        assert "id='test-1'" in formatted

    def test_format_verification_result_invalid(self) -> None:
        result = verify_reference("invalid")
        formatted = format_verification_result(result)
        assert "INVALID" in formatted
        assert "invalid" in formatted


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Tests for edge cases."""

    def test_verifier_id_is_unique(self) -> None:
        v1 = ReferenceVerifier()
        v2 = ReferenceVerifier()
        assert v1.verifier_id != v2.verifier_id

    def test_verifier_to_dict(self, verifier: ReferenceVerifier) -> None:
        data = verifier.to_dict()
        assert data["verifier_type"] == "reference_verifier"
        assert data["schema_version"] == "1.0.0"
        assert "policy" in data
        assert data["policy"]["policy"] == "strict"

    def test_verification_result_defaults(self) -> None:
        result = VerificationResult()
        assert result.verifier_id != ""
        assert result.created_at != ""
        assert result.state == VerificationState.INPUT_RECEIVED.value
        assert result.is_valid is False
        assert result.reference == ""

    def test_verification_result_with_explicit_id(self) -> None:
        result = VerificationResult(verifier_id="custom-id")
        assert result.verifier_id == "custom-id"

    def test_verification_result_with_explicit_timestamp(self) -> None:
        result = VerificationResult(created_at="2025-01-01T00:00:00Z")
        assert result.created_at == "2025-01-01T00:00:00Z"

    def test_reference_with_numeric_id(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/12345")
        assert result.is_valid is True
        assert result.object_id == "12345"

    def test_reference_with_mixed_id(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://capsule/abc-123.def_456")
        assert result.is_valid is True
        assert result.object_id == "abc-123.def_456"

    def test_very_long_valid_reference(self, verifier: ReferenceVerifier) -> None:
        long_id = "a" * 200
        ref = f"ai://agent/{long_id}"
        result = verifier.verify(ref)
        assert result.is_valid is True
        assert result.object_id == long_id

    def test_reference_exceeding_max_id_length(self, verifier: ReferenceVerifier) -> None:
        policy = VerificationPolicyInput(max_id_length=10)
        long_id = "a" * 20
        ref = f"ai://agent/{long_id}"
        result = verifier.verify(ref, policy=policy)
        assert result.is_valid is False
        assert "exceeds max allowed" in result.error_message

    def test_unknown_kind_permissive(self) -> None:
        verifier = ReferenceVerifier(
            policy=VerificationPolicyInput(policy=VerificationPolicy.PERMISSIVE.value)
        )
        result = verifier.verify("ai://unknown/x")
        assert result.is_valid is True
        assert result.state == VerificationState.VALID.value

    def test_unknown_kind_none_policy(self) -> None:
        verifier = ReferenceVerifier(
            policy=VerificationPolicyInput(policy=VerificationPolicy.NONE.value)
        )
        result = verifier.verify("ai://unknown/x")
        assert result.is_valid is True
        assert result.state == VerificationState.VALID.value

    def test_allowed_and_blocked_kinds_conflict(self, verifier: ReferenceVerifier) -> None:
        # Blocked takes precedence over allowed
        policy = VerificationPolicyInput(
            allowed_kinds={"agent", "capsule"},
            blocked_kinds={"capsule"},
        )
        result = verifier.verify("ai://capsule/cap-1", policy=policy)
        assert result.is_valid is False
        assert "in blocked kinds" in result.error_message

        result = verifier.verify("ai://agent/test-1", policy=policy)
        assert result.is_valid is True

    def test_metadata_in_result(self, verifier: ReferenceVerifier) -> None:
        result = verifier.verify("ai://agent/test-1")
        assert isinstance(result.metadata, dict)
        assert len(result.metadata) == 0  # No extra metadata by default
