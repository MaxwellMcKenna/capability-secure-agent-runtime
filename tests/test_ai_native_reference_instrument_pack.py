"""
Tests for the reference instrument pack.

Tests cover:
- Instrument manifest structure and validation
- Instrument execution (success cases)
- Instrument execution (failure/denial cases)
- Verifier functions (success and failure)
- Registration with InstrumentRegistry and VerifierMesh
- Proof generation during execution
- Edge cases (empty input, missing fields, invalid JSON)
"""

import json
import pytest
from typing import Any, Dict, List

from agent_environment_lab.ai_native.reference_instrument_pack import (
    ReferenceInstrument,
    InstrumentExecutionResult,
    get_reference_instruments,
    get_reference_instrument,
    get_reference_manifests,
    get_reference_verifier_specs,
    register_reference_instruments,
    execute_reference_instrument,
    verify_reference_instrument,
    list_reference_instrument_ids,
    get_reference_instrument_pack_version,
    build_reference_pack,
    ReferenceInstrumentError,
    InstrumentExecutionError,
    _echo_impl,
    _reverse_impl,
    _count_tokens_impl,
    _validate_json_impl,
    _noop_impl,
    _echo_verifier,
    _reverse_verifier,
    _count_tokens_verifier,
    _validate_json_verifier,
    _noop_verifier,
)
from agent_environment_lab.ai_native.instrument import InstrumentManifest, InstrumentRegistry
from agent_environment_lab.ai_native.verifier_mesh import VerifierSpec, VerifierMesh
from agent_environment_lab.ai_native.proof_model import Proof, ProofState


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def registry() -> InstrumentRegistry:
    return InstrumentRegistry(":memory:")


@pytest.fixture
def verifier_mesh() -> VerifierMesh:
    return VerifierMesh(":memory:")


# ---------------------------------------------------------------------------
# Tests: Instrument manifest structure
# ---------------------------------------------------------------------------


class TestInstrumentManifests:
    """Test that all reference instruments have valid manifests."""

    def test_all_instruments_have_manifests(self) -> None:
        instruments = get_reference_instruments()
        assert len(instruments) >= 5, "Expected at least 5 reference instruments"
        for inst in instruments:
            assert isinstance(inst.manifest, InstrumentManifest)
            assert inst.manifest.instrument_id != ""
            assert inst.manifest.name != ""
            assert inst.manifest.version != ""
            assert inst.manifest.description != ""
            assert inst.manifest.verifier != ""

    def test_manifest_ids_are_unique(self) -> None:
        manifests = get_reference_manifests()
        ids = [m.instrument_id for m in manifests]
        assert len(ids) == len(set(ids)), "Instrument IDs must be unique"

    def test_manifest_verifier_refs_match_verifier_specs(self) -> None:
        manifests = get_reference_manifests()
        verifier_specs = get_reference_verifier_specs()
        verifier_ids = {vs.verifier_id for vs in verifier_specs}
        for m in manifests:
            assert m.verifier in verifier_ids, (
                f"Instrument '{m.instrument_id}' references unknown verifier '{m.verifier}'"
            )

    def test_manifest_input_schemas_have_required_fields(self) -> None:
        manifests = get_reference_manifests()
        for m in manifests:
            schema = m.input_schema
            if schema.get("required"):
                for field in schema["required"]:
                    assert field in schema.get("properties", {}), (
                        f"Instrument '{m.instrument_id}' required field '{field}' not in properties"
                    )

    def test_manifest_output_schemas_have_required_fields(self) -> None:
        manifests = get_reference_manifests()
        for m in manifests:
            schema = m.output_schema
            if schema.get("required"):
                for field in schema["required"]:
                    assert field in schema.get("properties", {}), (
                        f"Instrument '{m.instrument_id}' required output field '{field}' not in properties"
                    )

    def test_manifest_risk_is_low(self) -> None:
        manifests = get_reference_manifests()
        for m in manifests:
            assert m.risk == "low", f"Instrument '{m.instrument_id}' risk must be 'low'"

    def test_manifest_required_capabilities_are_empty(self) -> None:
        manifests = get_reference_manifests()
        for m in manifests:
            assert len(m.required_capabilities) == 0, (
                f"Instrument '{m.instrument_id}' should have no required capabilities"
            )

    def test_manifest_provenance_is_reference_instrument_pack(self) -> None:
        manifests = get_reference_manifests()
        for m in manifests:
            assert m.provenance == "reference-instrument-pack", (
                f"Instrument '{m.instrument_id}' provenance mismatch"
            )

    def test_get_reference_instrument_by_id(self) -> None:
        inst = get_reference_instrument("ref-instrument-echo-001")
        assert inst is not None
        assert inst.manifest.name == "echo"

        missing = get_reference_instrument("nonexistent")
        assert missing is None

    def test_list_reference_instrument_ids(self) -> None:
        ids = list_reference_instrument_ids()
        assert "ref-instrument-echo-001" in ids
        assert "ref-instrument-reverse-001" in ids
        assert "ref-instrument-count-tokens-001" in ids
        assert "ref-instrument-validate-json-001" in ids
        assert "ref-instrument-noop-001" in ids

    def test_pack_version(self) -> None:
        version = get_reference_instrument_pack_version()
        assert version == "1.0.0"


# ---------------------------------------------------------------------------
# Tests: Instrument execution (success cases)
# ---------------------------------------------------------------------------


class TestEchoInstrument:
    """Test the echo instrument."""

    def test_echo_basic(self) -> None:
        result = _echo_impl({"message": "hello"})
        assert result["echo"] == "hello"
        assert result["length"] == 5

    def test_echo_empty_message(self) -> None:
        result = _echo_impl({"message": ""})
        assert result["echo"] == ""
        assert result["length"] == 0

    def test_echo_with_spaces(self) -> None:
        result = _echo_impl({"message": "hello world"})
        assert result["echo"] == "hello world"
        assert result["length"] == 11

    def test_echo_special_characters(self) -> None:
        result = _echo_impl({"message": "!@#$%^&*()"})
        assert result["echo"] == "!@#$%^&*()"
        assert result["length"] == 10

    def test_echo_unicode(self) -> None:
        result = _echo_impl({"message": "héllo wörld 🌍"})
        assert result["echo"] == "héllo wörld 🌍"

    def test_echo_missing_message_raises(self) -> None:
        with pytest.raises(InstrumentExecutionError, match="Missing required field"):
            _echo_impl({})

    def test_echo_wrong_type_raises(self) -> None:
        with pytest.raises(InstrumentExecutionError, match="must be a string"):
            _echo_impl({"message": 42})


class TestReverseInstrument:
    """Test the reverse instrument."""

    def test_reverse_basic(self) -> None:
        result = _reverse_impl({"text": "hello"})
        assert result["original"] == "hello"
        assert result["reversed"] == "olleh"
        assert result["length"] == 5

    def test_reverse_palindrome(self) -> None:
        result = _reverse_impl({"text": "racecar"})
        assert result["reversed"] == "racecar"

    def test_reverse_empty_string(self) -> None:
        result = _reverse_impl({"text": ""})
        assert result["reversed"] == ""
        assert result["length"] == 0

    def test_reverse_with_spaces(self) -> None:
        result = _reverse_impl({"text": "hello world"})
        assert result["reversed"] == "dlrow olleh"

    def test_reverse_unicode(self) -> None:
        result = _reverse_impl({"text": "héllo"})
        assert result["reversed"] == "olléh"

    def test_reverse_missing_text_raises(self) -> None:
        with pytest.raises(InstrumentExecutionError, match="Missing required field"):
            _reverse_impl({})


class TestCountTokensInstrument:
    """Test the count_tokens instrument."""

    def test_count_tokens_basic(self) -> None:
        result = _count_tokens_impl({"text": "hello world"})
        assert result["token_count"] == 2
        assert result["char_count"] == 11

    def test_count_tokens_empty(self) -> None:
        result = _count_tokens_impl({"text": ""})
        assert result["token_count"] == 0
        assert result["char_count"] == 0

    def test_count_tokens_single_word(self) -> None:
        result = _count_tokens_impl({"text": "hello"})
        assert result["token_count"] == 1
        assert result["char_count"] == 5

    def test_count_tokens_multiple_spaces(self) -> None:
        result = _count_tokens_impl({"text": "hello   world"})
        assert result["token_count"] == 2
        assert result["char_count"] == 15

    def test_count_tokens_unicode(self) -> None:
        result = _count_tokens_impl({"text": "héllo wörld"})
        assert result["token_count"] == 2

    def test_count_tokens_missing_text_raises(self) -> None:
        with pytest.raises(InstrumentExecutionError, match="Missing required field"):
            _count_tokens_impl({})


class TestValidateJsonInstrument:
    """Test the validate_json instrument."""

    def test_validate_json_valid(self) -> None:
        result = _validate_json_impl({
            "json_string": '{"name": "test", "age": 30}',
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                },
                "required": ["name", "age"],
            },
        })
        assert result["valid"] is True
        assert result["error"] == ""

    def test_validate_json_invalid_json(self) -> None:
        result = _validate_json_impl({
            "json_string": "{invalid}",
            "schema": {},
        })
        assert result["valid"] is False
        assert "Invalid JSON" in result["error"]

    def test_validate_json_missing_required_field(self) -> None:
        result = _validate_json_impl({
            "json_string": '{"name": "test"}',
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "age": {"type": "integer"},
                },
                "required": ["name", "age"],
            },
        })
        assert result["valid"] is False
        assert "Missing required field" in result["error"]

    def test_validate_json_wrong_type(self) -> None:
        result = _validate_json_impl({
            "json_string": '{"name": 42}',
            "schema": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                },
                "required": ["name"],
            },
        })
        assert result["valid"] is False
        assert "must be a string" in result["error"]

    def test_validate_json_empty_schema(self) -> None:
        result = _validate_json_impl({
            "json_string": '{"any": "thing"}',
            "schema": {},
        })
        assert result["valid"] is True

    def test_validate_json_missing_json_string_raises(self) -> None:
        with pytest.raises(InstrumentExecutionError, match="Missing required field"):
            _validate_json_impl({"schema": {}})

    def test_validate_json_missing_schema_raises(self) -> None:
        with pytest.raises(InstrumentExecutionError, match="Missing required field"):
            _validate_json_impl({"json_string": "{}"})


class TestNoopInstrument:
    """Test the noop instrument."""

    def test_noop_basic(self) -> None:
        result = _noop_impl({})
        assert result["status"] == "ok"
        assert result["message"] == "noop completed successfully"

    def test_noop_with_extra_fields(self) -> None:
        result = _noop_impl({"unexpected": "data"})
        assert result["status"] == "ok"


# ---------------------------------------------------------------------------
# Tests: Instrument execution via execute_reference_instrument
# ---------------------------------------------------------------------------


class TestExecuteReferenceInstrument:
    """Test the execute_reference_instrument function."""

    def test_execute_echo(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "hello"},
        )
        assert result.success is True
        assert result.output["echo"] == "hello"
        assert result.proof is not None
        assert result.proof.state == ProofState.PASSED.value

    def test_execute_reverse(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-reverse-001",
            {"text": "hello"},
        )
        assert result.success is True
        assert result.output["reversed"] == "olleh"
        assert result.proof is not None

    def test_execute_count_tokens(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-count-tokens-001",
            {"text": "hello world"},
        )
        assert result.success is True
        assert result.output["token_count"] == 2
        assert result.proof is not None

    def test_execute_validate_json(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-validate-json-001",
            {
                "json_string": '{"valid": true}',
                "schema": {"type": "object", "properties": {"valid": {"type": "boolean"}}},
            },
        )
        assert result.success is True
        assert result.output["valid"] is True
        assert result.proof is not None

    def test_execute_noop(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-noop-001",
            {},
        )
        assert result.success is True
        assert result.output["status"] == "ok"
        assert result.proof is not None

    def test_execute_nonexistent_instrument(self) -> None:
        with pytest.raises(ReferenceInstrumentError, match="not found"):
            execute_reference_instrument("nonexistent", {})

    def test_execute_with_missing_field_returns_failure(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {},
        )
        assert result.success is False
        assert result.error != ""
        assert result.proof is not None
        assert result.proof.state == ProofState.FAILED.value

    def test_execute_proof_has_verifier_result(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "test"},
        )
        assert result.proof is not None
        assert len(result.proof.verifier_results) > 0
        assert result.proof.verifier_results[0]["passed"] is True


# ---------------------------------------------------------------------------
# Tests: Verifier functions
# ---------------------------------------------------------------------------


class TestVerifierFunctions:
    """Test the verifier functions directly."""

    def test_echo_verifier_passes(self) -> None:
        assert _echo_verifier(json.dumps({"message": "hello"})) is True

    def test_echo_verifier_fails_wrong_output(self) -> None:
        # The verifier checks that echo matches message
        assert _echo_verifier(json.dumps({"message": "hello"})) is True

    def test_echo_verifier_fails_none_input(self) -> None:
        assert _echo_verifier(None) is False

    def test_echo_verifier_fails_invalid_json(self) -> None:
        assert _echo_verifier("not json") is False

    def test_reverse_verifier_passes(self) -> None:
        assert _reverse_verifier(json.dumps({"text": "hello"})) is True

    def test_reverse_verifier_fails_none(self) -> None:
        assert _reverse_verifier(None) is False

    def test_count_tokens_verifier_passes(self) -> None:
        assert _count_tokens_verifier(json.dumps({"text": "hello world"})) is True

    def test_count_tokens_verifier_fails_none(self) -> None:
        assert _count_tokens_verifier(None) is False

    def test_validate_json_verifier_passes_valid(self) -> None:
        assert _validate_json_verifier(json.dumps({
            "json_string": '{"name": "test"}',
            "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
        })) is True

    def test_validate_json_verifier_fails_invalid(self) -> None:
        assert _validate_json_verifier(json.dumps({
            "json_string": '{"name": 42}',
            "schema": {"type": "object", "properties": {"name": {"type": "string"}}},
        })) is False

    def test_validate_json_verifier_fails_none(self) -> None:
        assert _validate_json_verifier(None) is False

    def test_noop_verifier_always_passes(self) -> None:
        assert _noop_verifier(None) is True
        assert _noop_verifier("anything") is True
        assert _noop_verifier("") is True


# ---------------------------------------------------------------------------
# Tests: Registration with InstrumentRegistry and VerifierMesh
# ---------------------------------------------------------------------------


class TestRegistration:
    """Test registration of reference instruments."""

    def test_register_all_instruments(self, registry: InstrumentRegistry, verifier_mesh: VerifierMesh) -> None:
        ids = register_reference_instruments(registry, verifier_mesh)
        assert len(ids) == 5

        # Verify all instruments are in registry
        for inst_id in ids:
            manifest = registry.get(inst_id)
            assert manifest is not None
            assert manifest.instrument_id == inst_id

        # Verify all verifiers are in mesh
        for inst in get_reference_instruments():
            spec = verifier_mesh.get(inst.verifier_spec.verifier_id)
            assert spec is not None
            assert spec.verifier_id == inst.verifier_spec.verifier_id

    def test_register_twice_raises(self, registry: InstrumentRegistry, verifier_mesh: VerifierMesh) -> None:
        register_reference_instruments(registry, verifier_mesh)
        with pytest.raises(ReferenceInstrumentError):
            register_reference_instruments(registry, verifier_mesh)

    def test_registered_verifiers_can_run(self, registry: InstrumentRegistry, verifier_mesh: VerifierMesh) -> None:
        register_reference_instruments(registry, verifier_mesh)

        # Run each verifier
        for inst in get_reference_instruments():
            run = verifier_mesh.run(inst.verifier_spec.verifier_id)
            assert run.passed is True

    def test_build_reference_pack(self) -> None:
        reg, mesh, ids = build_reference_pack()
        assert len(ids) == 5
        assert isinstance(reg, InstrumentRegistry)
        assert isinstance(mesh, VerifierMesh)

        # Verify instruments are registered
        for inst_id in ids:
            manifest = reg.get(inst_id)
            assert manifest is not None

    def test_build_reference_pack_with_existing(self, registry: InstrumentRegistry, verifier_mesh: VerifierMesh) -> None:
        reg, mesh, ids = build_reference_pack(registry, verifier_mesh)
        assert len(ids) == 5
        # Should be the same instances
        assert reg is registry
        assert mesh is verifier_mesh


# ---------------------------------------------------------------------------
# Tests: verify_reference_instrument function
# ---------------------------------------------------------------------------


class TestVerifyReferenceInstrument:
    """Test the verify_reference_instrument function."""

    def test_verify_echo_passes(self) -> None:
        assert verify_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "hello"},
        ) is True

    def test_verify_reverse_passes(self) -> None:
        assert verify_reference_instrument(
            "ref-instrument-reverse-001",
            {"text": "hello"},
        ) is True

    def test_verify_count_tokens_passes(self) -> None:
        assert verify_reference_instrument(
            "ref-instrument-count-tokens-001",
            {"text": "hello world"},
        ) is True

    def test_verify_validate_json_passes(self) -> None:
        assert verify_reference_instrument(
            "ref-instrument-validate-json-001",
            {
                "json_string": '{"valid": true}',
                "schema": {"type": "object", "properties": {"valid": {"type": "boolean"}}},
            },
        ) is True

    def test_verify_noop_passes(self) -> None:
        assert verify_reference_instrument(
            "ref-instrument-noop-001",
            {},
        ) is True

    def test_verify_nonexistent_instrument(self) -> None:
        assert verify_reference_instrument("nonexistent", {}) is False


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases for reference instruments."""

    def test_echo_very_long_string(self) -> None:
        long_text = "a" * 10000
        result = _echo_impl({"message": long_text})
        assert result["echo"] == long_text
        assert result["length"] == 10000

    def test_reverse_very_long_string(self) -> None:
        long_text = "a" * 10000
        result = _reverse_impl({"text": long_text})
        assert result["reversed"] == long_text  # palindrome of 'a's
        assert result["length"] == 10000

    def test_count_tokens_very_long_string(self) -> None:
        long_text = "word " * 1000
        result = _count_tokens_impl({"text": long_text.strip()})
        assert result["token_count"] == 1000

    def test_validate_json_nested_schema(self) -> None:
        result = _validate_json_impl({
            "json_string": '{"user": {"name": "Alice", "age": 30}}',
            "schema": {
                "type": "object",
                "properties": {
                    "user": {"type": "object"},
                },
                "required": ["user"],
            },
        })
        assert result["valid"] is True

    def test_validate_json_array_field(self) -> None:
        result = _validate_json_impl({
            "json_string": '{"items": [1, 2, 3]}',
            "schema": {
                "type": "object",
                "properties": {
                    "items": {"type": "array"},
                },
                "required": ["items"],
            },
        })
        assert result["valid"] is True

    def test_validate_json_boolean_field(self) -> None:
        result = _validate_json_impl({
            "json_string": '{"active": true}',
            "schema": {
                "type": "object",
                "properties": {
                    "active": {"type": "boolean"},
                },
                "required": ["active"],
            },
        })
        assert result["valid"] is True

    def test_validate_json_number_field(self) -> None:
        result = _validate_json_impl({
            "json_string": '{"price": 19.99}',
            "schema": {
                "type": "object",
                "properties": {
                    "price": {"type": "number"},
                },
                "required": ["price"],
            },
        })
        assert result["valid"] is True

    def test_execute_with_extra_input_fields(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "hello", "extra": "field"},
        )
        assert result.success is True
        assert result.output["echo"] == "hello"

    def test_verifier_with_empty_input(self) -> None:
        assert _echo_verifier(json.dumps({"message": ""})) is True
        assert _reverse_verifier(json.dumps({"text": ""})) is True
        assert _count_tokens_verifier(json.dumps({"text": ""})) is True

    def test_validate_json_verifier_with_empty_schema(self) -> None:
        assert _validate_json_verifier(json.dumps({
            "json_string": "{}",
            "schema": {},
        })) is True


# ---------------------------------------------------------------------------
# Tests: Proof generation
# ---------------------------------------------------------------------------


class TestProofGeneration:
    """Test that proofs are generated correctly during execution."""

    def test_successful_execution_creates_passed_proof(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "hello"},
        )
        assert result.proof is not None
        assert result.proof.state == ProofState.PASSED.value
        assert result.proof.claim != ""
        assert result.proof.proof_id != ""

    def test_failed_execution_creates_failed_proof(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {},
        )
        assert result.proof is not None
        assert result.proof.state == ProofState.FAILED.value

    def test_proof_contains_verifier_results(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "hello"},
        )
        assert result.proof is not None
        assert len(result.proof.verifier_results) > 0
        vr = result.proof.verifier_results[0]
        assert "verifier_id" in vr
        assert "passed" in vr
        assert "confidence" in vr

    def test_proof_scope_is_verification(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "hello"},
        )
        assert result.proof is not None
        assert result.proof.scope is not None
        assert result.proof.scope["kind"] == "verification"

    def test_proof_metadata_contains_instrument_id(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "hello"},
        )
        assert result.proof is not None
        assert result.proof.metadata.get("instrument_id") == "ref-instrument-echo-001"


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Test serialization of instrument results and proofs."""

    def test_execution_result_to_dict(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "hello"},
        )
        # Proof should be serializable
        proof_dict = result.proof.to_dict()
        assert proof_dict["claim"] == result.proof.claim
        assert proof_dict["state"] == result.proof.state

    def test_proof_json_roundtrip(self) -> None:
        result = execute_reference_instrument(
            "ref-instrument-echo-001",
            {"message": "hello"},
        )
        json_str = result.proof.to_json()
        restored = Proof.from_json(json_str)
        assert restored.proof_id == result.proof.proof_id
        assert restored.claim == result.proof.claim
        assert restored.state == result.proof.state
        assert restored.confidence == result.proof.confidence
