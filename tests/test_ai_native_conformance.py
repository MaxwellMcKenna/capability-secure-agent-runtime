"""
Tests for the AI-native conformance suite.

Verifies that:
- All primitives are documented in the conformance markdown.
- ConformanceCase dataclass works correctly.
- Export functions produce JSON-serializable output.
- Default cases cover all primitives and behaviors.
"""

import json
import os
import sys
from typing import Any, Dict, List, Set

import pytest

# Ensure the package is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from agent_environment_lab.ai_native.conformance import (
    PRIMITIVE_NAMES,
    EXPECTED_BEHAVIORS,
    ConformanceCase,
    build_default_cases,
    export_primitive_list,
    export_expected_behaviors,
    export_cases_as_dicts,
    export_cases_as_json,
    validate_conformance_spec,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DOCS_PATH = os.path.join(os.path.dirname(__file__), "..", "docs", "AI_NATIVE_CONFORMANCE.md")


def read_docs() -> str:
    with open(DOCS_PATH, "r") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Tests: docs include all primitives
# ---------------------------------------------------------------------------


def test_docs_include_all_primitives() -> None:
    """The conformance markdown must mention every primitive name."""
    docs = read_docs()
    for prim in PRIMITIVE_NAMES:
        assert prim in docs, f"Primitive '{prim}' not found in docs"


def test_docs_include_all_behaviors() -> None:
    """The conformance markdown must mention every expected behavior."""
    docs = read_docs()
    for prim, behaviors in EXPECTED_BEHAVIORS.items():
        for behavior in behaviors:
            assert behavior in docs, (
                f"Behavior '{behavior}' for primitive '{prim}' not found in docs"
            )


# ---------------------------------------------------------------------------
# Tests: ConformanceCase dataclass
# ---------------------------------------------------------------------------


class TestConformanceCase:
    def test_valid_case(self) -> None:
        case = ConformanceCase(
            primitive="intent",
            behavior="create_intent",
            description="Test",
            input_example={"a": 1},
            expected_output_example={"b": 2},
        )
        assert case.primitive == "intent"
        assert case.behavior == "create_intent"
        assert case.required is True

    def test_invalid_primitive_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown primitive"):
            ConformanceCase(
                primitive="nonexistent",
                behavior="create_intent",
                description="Test",
            )

    def test_invalid_behavior_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown behavior"):
            ConformanceCase(
                primitive="intent",
                behavior="nonexistent",
                description="Test",
            )

    def test_to_dict(self) -> None:
        case = ConformanceCase(
            primitive="capsule",
            behavior="create_capsule",
            description="Test",
            input_example={"data": "x"},
            expected_output_example={"id": "y"},
            required=False,
        )
        d = case.to_dict()
        assert d["primitive"] == "capsule"
        assert d["behavior"] == "create_capsule"
        assert d["required"] is False
        assert d["input_example"] == {"data": "x"}
        assert d["expected_output_example"] == {"id": "y"}

    def test_to_dict_json_serializable(self) -> None:
        case = ConformanceCase(
            primitive="ledger",
            behavior="append_event",
            description="Test",
            input_example={"event": "e1"},
            expected_output_example={"ok": True},
        )
        json_str = json.dumps(case.to_dict())
        assert isinstance(json_str, str)


# ---------------------------------------------------------------------------
# Tests: build_default_cases
# ---------------------------------------------------------------------------


class TestBuildDefaultCases:
    def test_covers_all_primitives(self) -> None:
        cases = build_default_cases()
        primitives_in_cases: Set[str] = {c.primitive for c in cases}
        assert primitives_in_cases == set(PRIMITIVE_NAMES), (
            f"Missing primitives: {set(PRIMITIVE_NAMES) - primitives_in_cases}"
        )

    def test_covers_all_behaviors(self) -> None:
        cases = build_default_cases()
        behaviors_by_primitive: Dict[str, Set[str]] = {}
        for c in cases:
            behaviors_by_primitive.setdefault(c.primitive, set()).add(c.behavior)
        for prim, expected_behaviors in EXPECTED_BEHAVIORS.items():
            actual = behaviors_by_primitive.get(prim, set())
            missing = set(expected_behaviors) - actual
            assert not missing, (
                f"Primitive '{prim}' missing behaviors: {missing}"
            )

    def test_all_cases_required_by_default(self) -> None:
        cases = build_default_cases()
        for c in cases:
            assert c.required is True, (
                f"Case '{c.primitive}/{c.behavior}' should be required by default"
            )

    def test_all_cases_have_description(self) -> None:
        cases = build_default_cases()
        for c in cases:
            assert c.description, (
                f"Case '{c.primitive}/{c.behavior}' missing description"
            )

    def test_all_cases_have_input_and_output(self) -> None:
        cases = build_default_cases()
        for c in cases:
            assert c.input_example is not None, (
                f"Case '{c.primitive}/{c.behavior}' missing input_example"
            )
            assert c.expected_output_example is not None, (
                f"Case '{c.primitive}/{c.behavior}' missing expected_output_example"
            )


# ---------------------------------------------------------------------------
# Tests: export functions
# ---------------------------------------------------------------------------


class TestExportFunctions:
    def test_export_primitive_list(self) -> None:
        prims = export_primitive_list()
        assert prims == PRIMITIVE_NAMES

    def test_export_expected_behaviors(self) -> None:
        behaviors = export_expected_behaviors()
        assert behaviors == EXPECTED_BEHAVIORS

    def test_export_cases_as_dicts(self) -> None:
        dicts = export_cases_as_dicts()
        assert isinstance(dicts, list)
        assert len(dicts) > 0
        for d in dicts:
            assert "primitive" in d
            assert "behavior" in d
            assert "description" in d
            assert "input_example" in d
            assert "expected_output_example" in d
            assert "required" in d

    def test_export_cases_as_dicts_json_serializable(self) -> None:
        dicts = export_cases_as_dicts()
        json_str = json.dumps(dicts)
        assert isinstance(json_str, str)
        # Verify round-trip
        loaded = json.loads(json_str)
        assert len(loaded) == len(dicts)

    def test_export_cases_as_json(self) -> None:
        json_str = export_cases_as_json()
        assert isinstance(json_str, str)
        loaded = json.loads(json_str)
        assert isinstance(loaded, list)
        assert len(loaded) > 0

    def test_export_cases_as_json_indent(self) -> None:
        json_str_no_indent = export_cases_as_json(indent=None)
        json_str_indented = export_cases_as_json(indent=2)
        # Indented version should be longer due to whitespace
        assert len(json_str_indented) > len(json_str_no_indent)


# ---------------------------------------------------------------------------
# Tests: validate_conformance_spec
# ---------------------------------------------------------------------------


class TestValidateConformanceSpec:
    def test_valid_spec(self) -> None:
        spec = {
            "primitives": list(PRIMITIVE_NAMES),
            "behaviors": {p: list(b) for p, b in EXPECTED_BEHAVIORS.items()},
        }
        errors = validate_conformance_spec(spec)
        assert errors == []

    def test_missing_primitive(self) -> None:
        spec = {
            "primitives": ["intent", "capsule"],
            "behaviors": {},
        }
        errors = validate_conformance_spec(spec)
        assert any("Missing primitive" in e for e in errors)

    def test_missing_behavior(self) -> None:
        spec = {
            "primitives": list(PRIMITIVE_NAMES),
            "behaviors": {
                "intent": ["create_intent"],  # missing cancel_intent, query_intent_status
            },
        }
        errors = validate_conformance_spec(spec)
        assert any("Missing behavior" in e for e in errors)

    def test_empty_spec(self) -> None:
        spec: Dict[str, Any] = {}
        errors = validate_conformance_spec(spec)
        assert len(errors) > 0
