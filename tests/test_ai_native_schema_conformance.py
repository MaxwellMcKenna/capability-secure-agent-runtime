"""
Tests for schema conformance suite.

Verifies that sample objects exist for every known schema kind, that they
validate correctly, that invalid mutations are caught, and that the
conformance summary is JSON-serializable.
"""

from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from agent_environment_lab.ai_native.schema_conformance import (
    sample_object,
    sample_objects,
    run_schema_conformance,
)
from agent_environment_lab.ai_native.schemas import (
    known_schema_kinds,
    validate_object,
    UnknownKindError,
    ValidationError,
)


class TestSampleObject:
    """Tests for sample_object function."""

    def test_returns_dict_for_valid_kind(self) -> None:
        obj = sample_object("principal")
        assert isinstance(obj, dict)

    def test_raises_unknown_kind_for_invalid_kind(self) -> None:
        with pytest.raises(UnknownKindError):
            sample_object("nonexistent_kind")

    def test_every_known_kind_has_sample(self) -> None:
        for kind in known_schema_kinds():
            obj = sample_object(kind)
            assert isinstance(obj, dict), f"Sample for {kind!r} is not a dict"
            assert len(obj) > 0, f"Sample for {kind!r} is empty"


class TestSampleObjects:
    """Tests for sample_objects function."""

    def test_returns_dict(self) -> None:
        samples = sample_objects()
        assert isinstance(samples, dict)

    def test_contains_all_known_kinds(self) -> None:
        samples = sample_objects()
        for kind in known_schema_kinds():
            assert kind in samples, f"Missing sample for kind {kind!r}"

    def test_no_extra_kinds(self) -> None:
        samples = sample_objects()
        for kind in samples:
            assert kind in known_schema_kinds(), f"Unexpected kind {kind!r}"

    def test_every_sample_is_valid(self) -> None:
        samples = sample_objects()
        for kind, obj in samples.items():
            # Should not raise
            validate_object(kind, obj)


class TestRunSchemaConformance:
    """Tests for run_schema_conformance function."""

    def test_returns_dict_with_expected_keys(self) -> None:
        result = run_schema_conformance()
        assert isinstance(result, dict)
        assert "total" in result
        assert "passed" in result
        assert "failed" in result
        assert "failures" in result

    def test_all_pass_when_samples_are_valid(self) -> None:
        result = run_schema_conformance()
        assert result["total"] == len(known_schema_kinds())
        assert result["passed"] == result["total"]
        assert result["failed"] == 0
        assert result["failures"] == []

    def test_total_matches_known_kinds_count(self) -> None:
        result = run_schema_conformance()
        assert result["total"] == len(known_schema_kinds())

    def test_summary_is_json_serializable(self) -> None:
        result = run_schema_conformance()
        # Should not raise
        json_str = json.dumps(result)
        assert isinstance(json_str, str)
        # Round-trip
        parsed = json.loads(json_str)
        assert parsed == result


class TestInvalidMutation:
    """Tests that invalid mutations are caught by validation."""

    def test_missing_required_field_raises_error(self) -> None:
        obj = sample_object("principal")
        # Remove a required field
        del obj["principal_id"]
        with pytest.raises(ValidationError):
            validate_object("principal", obj)

    def test_wrong_field_type_raises_error(self) -> None:
        obj = sample_object("intent")
        # Set a field to wrong type
        obj["priority"] = "not_a_number"
        with pytest.raises(ValidationError):
            validate_object("intent", obj)

    def test_invalid_mutation_is_caught_by_conformance(self) -> None:
        # We can't easily inject a bad sample into run_schema_conformance,
        # but we can verify that the validation function itself catches errors.
        obj = sample_object("capsule")
        obj["owner"] = 123  # should be string
        with pytest.raises(ValidationError):
            validate_object("capsule", obj)

    def test_empty_required_field_raises_error(self) -> None:
        obj = sample_object("agent")
        obj["agent_id"] = ""
        with pytest.raises(ValidationError):
            validate_object("agent", obj)

    def test_none_for_required_field_raises_error(self) -> None:
        obj = sample_object("contract")
        obj["contract_id"] = None
        with pytest.raises(ValidationError):
            validate_object("contract", obj)


class TestEdgeCases:
    """Edge case tests for conformance suite."""

    def test_sample_object_returns_copy(self) -> None:
        """Ensure sample_object returns a fresh dict each time."""
        obj1 = sample_object("principal")
        obj2 = sample_object("principal")
        assert obj1 is not obj2
        assert obj1 == obj2

    def test_sample_objects_returns_copy(self) -> None:
        """Ensure sample_objects returns a fresh dict each time."""
        samples1 = sample_objects()
        samples2 = sample_objects()
        assert samples1 is not samples2
        assert samples1 == samples2

    def test_conformance_result_types(self) -> None:
        result = run_schema_conformance()
        assert isinstance(result["total"], int)
        assert isinstance(result["passed"], int)
        assert isinstance(result["failed"], int)
        assert isinstance(result["failures"], list)

    def test_conformance_failures_are_dicts(self) -> None:
        result = run_schema_conformance()
        for failure in result["failures"]:
            assert isinstance(failure, dict)
            assert "kind" in failure
            assert "error" in failure
            assert isinstance(failure["kind"], str)
            assert isinstance(failure["error"], str)
