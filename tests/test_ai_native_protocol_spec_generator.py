"""
Tests for the protocol spec generator.
"""

import json
import copy
from datetime import datetime

import pytest

from agent_environment_lab.ai_native.protocol_spec_generator import (
    ProtocolSpecGenerator,
    ProtocolSpec,
    generate_protocol_spec,
    SPEC_VERSION,
)
from agent_environment_lab.ai_native.schemas import validate_object, UnknownKindError
from agent_environment_lab.ai_native.schema_conformance import sample_objects
from agent_environment_lab.ai_native.conformance_runner import ConformanceLevel
from agent_environment_lab.ai_native.proof_model import ProofState


# ---------------------------------------------------------------------------
# Helper: extract sample data from spec
# ---------------------------------------------------------------------------


def _get_spec() -> ProtocolSpec:
    """Generate a default spec (core level) for testing."""
    return generate_protocol_spec(ConformanceLevel.CORE.value)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestProtocolSpecGenerator:
    """Test the protocol spec generator."""

    def test_generate_returns_complete_spec(self):
        """Ensure the generated spec contains all required sections."""
        spec = _get_spec()
        assert isinstance(spec, ProtocolSpec)
        assert spec.spec_version == SPEC_VERSION
        assert isinstance(spec.generated_at, str)
        assert datetime.fromisoformat(spec.generated_at).tzinfo is not None

        # Required top‑level keys
        assert spec.schemas, "schemas must be non‑empty"
        assert spec.sample_objects, "sample_objects must be non‑empty"
        assert spec.lifecycle_rules, "lifecycle_rules must be present"
        assert spec.conformance_descriptions, "conformance_descriptions must be non‑empty"
        assert spec.examples, "examples must be present"

    def test_schemas_cover_all_known_kinds(self):
        """Each known schema kind is represented and matches the live definition."""
        spec = _get_spec()
        kinds_in_spec = {s["kind"] for s in spec.schemas}
        # All known kinds from the schemas module must appear
        from agent_environment_lab.ai_native.schemas import known_schema_kinds

        assert kinds_in_spec == set(known_schema_kinds())

        # Cross‑check a few fields against the real schema
        for s in spec.schemas:
            real = known_schema_kinds()
            assert s["kind"] in real
            real_schema = known_schema_kinds()
            # But we can also fetch the full ObjectSchema for deeper validation
            from agent_environment_lab.ai_native.schemas import schema_for
            live = schema_for(s["kind"])
            # Check field count and names
            live_names = {f.name for f in live.fields}
            spec_names = {f["name"] for f in s["fields"]}
            assert live_names == spec_names, f"Mismatch for kind {s['kind']}"

    def test_sample_objects_validate(self):
        """Every sample object in the spec must pass its own schema validation."""
        spec = _get_spec()
        for kind, obj in spec.sample_objects.items():
            try:
                validate_object(kind, obj)
            except Exception as e:
                pytest.fail(f"Sample object for kind '{kind}' failed validation: {e}")

    def test_lifecycle_rules_include_proof(self):
        """Proof lifecycle rule must be present and contain the official ProofState values."""
        spec = _get_spec()
        lifecycle = spec.lifecycle_rules
        assert len(lifecycle) >= 1
        proof_rule = next((r for r in lifecycle if r.get("object_kind") == "proof"), None)
        assert proof_rule is not None, "Missing proof lifecycle"

        # Verify states match the enum
        states = {s.value for s in ProofState}
        assert set(proof_rule["states"]) == states

        # Check initial and terminal sets are consistent
        assert proof_rule["initial_state"] == ProofState.PENDING.value
        terminal = set(proof_rule["terminal_states"])
        assert terminal == {
            ProofState.PASSED.value,
            ProofState.FAILED.value,
            ProofState.EXPIRED.value,
            ProofState.REVOKED.value,
        }

        # Spot‑check a few transitions
        transitions = {(t["from"], t["to"], t["trigger"]) for t in proof_rule["transitions"]}
        assert (ProofState.PENDING.value, ProofState.VERIFYING.value, "start_verification") in transitions
        assert (ProofState.VERIFYING.value, ProofState.PASSED.value, "mark_passed") in transitions
        assert (ProofState.VERIFYING.value, ProofState.FAILED.value, "mark_failed") in transitions

    def test_conformance_descriptions_are_well_formed(self):
        """Each conformance description must have the required keys."""
        spec = _get_spec()
        for desc in spec.conformance_descriptions:
            assert "check_id" in desc
            assert "name" in desc
            assert "description" in desc
            assert "level" in desc

    def test_examples_contain_interop_vectors(self):
        """The examples section must include the canonical interop vectors."""
        spec = _get_spec()
        examples = spec.examples
        assert "object_ref_vectors" in examples
        assert "protocol_envelope_vector" in examples
        assert "bundle_vector" in examples
        assert "proof_vector" in examples

        # Quick sanity: the envelope vector must have expected keys
        env = examples["protocol_envelope_vector"]
        assert "envelope" in env
        assert "expected_signature" in env

    def test_spec_serialization_roundtrip(self):
        """The spec can be serialised to JSON and deserialised back losslessly."""
        spec = _get_spec()
        json_str = spec.to_json()
        restored = ProtocolSpec.from_json(json_str)

        # Timestamp may differ if microsecond rounding, so compare ignoring it
        # but they should be the same because both come from same string
        assert restored.spec_version == spec.spec_version
        assert restored.generated_at == spec.generated_at
        assert restored.schemas == spec.schemas
        assert restored.sample_objects == spec.sample_objects
        assert restored.lifecycle_rules == spec.lifecycle_rules
        assert restored.conformance_descriptions == spec.conformance_descriptions
        assert restored.examples == spec.examples

    def test_generator_is_deterministic_given_same_input(self):
        """Two sequential calls with same parameters yield structurally identical output."""
        spec1 = generate_protocol_spec(ConformanceLevel.CORE.value)
        spec2 = generate_protocol_spec(ConformanceLevel.CORE.value)

        # generated_at will differ, but everything else should be identical
        assert spec1.spec_version == spec2.spec_version
        assert spec1.schemas == spec2.schemas
        assert spec1.sample_objects == spec2.sample_objects
        assert spec1.lifecycle_rules == spec2.lifecycle_rules
        assert spec1.conformance_descriptions == spec2.conformance_descriptions
        assert spec1.examples == spec2.examples

    def test_unknown_level_raises(self):
        """Passing an unknown conformance level must raise ValueError."""
        with pytest.raises(ValueError):
            ProtocolSpecGenerator(conformance_level="invalid")

    def test_generate_with_full_level(self):
        """Full level generation must succeed and include more conformance descriptions."""
        spec_full = generate_protocol_spec(ConformanceLevel.FULL.value)
        spec_core = _get_spec()
        assert len(spec_full.conformance_descriptions) > len(spec_core.conformance_descriptions)
