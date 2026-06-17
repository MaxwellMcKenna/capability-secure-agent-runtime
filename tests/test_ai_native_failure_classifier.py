"""
Tests for the failure classifier module.

Exercises:
- Classification of syntax, test, schema, integration, security, architecture drift, and unknown failures
- Evidence-based classification
- Error message classification
- Confidence threshold behavior
- Custom rules
- Serialization roundtrip
- Aggregation
- Edge cases (empty input, no match, etc.)
"""

import json
import pytest

from agent_environment_lab.ai_native.failure_classifier import (
    FailureClassifier,
    FailureCategory,
    RepairScope,
    FailureEvidence,
    ClassificationRecord,
    UnknownFailureCategoryError,
    UnknownRepairScopeError,
    classify_failure,
    classify_error,
    aggregate_classifications,
    VALID_FAILURE_CATEGORIES,
    VALID_REPAIR_SCOPES,
    DEFAULT_CONFIDENCE_THRESHOLD,
)


# ---------------------------------------------------------------------------
# ClassificationRecord tests
# ---------------------------------------------------------------------------


class TestClassificationRecord:
    def test_default_values(self) -> None:
        record = ClassificationRecord()
        assert record.classification_id != ""
        assert record.failure_category == "unknown"
        assert record.repair_scope == "unknown"
        assert record.confidence == 0.0
        assert record.evidence == []
        assert record.description == ""
        assert record.source_ref == ""
        assert record.metadata == {}
        assert record.created_at != ""

    def test_custom_values(self) -> None:
        record = ClassificationRecord(
            failure_category="syntax",
            repair_scope="file",
            confidence=0.95,
            evidence=[{"source": "compiler", "message": "SyntaxError"}],
            description="Invalid syntax",
            source_ref="ai://intent/test-1",
            metadata={"task": "DS-153"},
        )
        assert record.failure_category == "syntax"
        assert record.repair_scope == "file"
        assert record.confidence == 0.95
        assert len(record.evidence) == 1
        assert record.description == "Invalid syntax"
        assert record.source_ref == "ai://intent/test-1"
        assert record.metadata["task"] == "DS-153"

    def test_invalid_category_raises(self) -> None:
        with pytest.raises(UnknownFailureCategoryError):
            ClassificationRecord(failure_category="invalid")

    def test_invalid_scope_raises(self) -> None:
        with pytest.raises(UnknownRepairScopeError):
            ClassificationRecord(repair_scope="invalid")

    def test_serialization_roundtrip(self) -> None:
        original = ClassificationRecord(
            failure_category="test",
            repair_scope="module",
            confidence=0.85,
            evidence=[{"source": "pytest", "message": "AssertionError"}],
            description="Test assertion failed",
            source_ref="ai://intent/test-1",
            metadata={"task": "DS-153"},
        )
        data = original.to_dict()
        restored = ClassificationRecord.from_dict(data)
        assert restored.classification_id == original.classification_id
        assert restored.failure_category == original.failure_category
        assert restored.repair_scope == original.repair_scope
        assert restored.confidence == original.confidence
        assert restored.evidence == original.evidence
        assert restored.description == original.description
        assert restored.source_ref == original.source_ref
        assert restored.metadata == original.metadata

    def test_json_roundtrip(self) -> None:
        original = ClassificationRecord(
            failure_category="security",
            repair_scope="system",
            confidence=0.9,
            description="Security violation",
        )
        json_str = original.to_json()
        restored = ClassificationRecord.from_json(json_str)
        assert restored.classification_id == original.classification_id
        assert restored.failure_category == original.failure_category
        assert restored.repair_scope == original.repair_scope
        assert restored.confidence == original.confidence

    def test_from_dict_empty(self) -> None:
        restored = ClassificationRecord.from_dict({})
        assert restored.classification_id == ""
        assert restored.failure_category == "unknown"
        assert restored.repair_scope == "unknown"
        assert restored.confidence == 0.0

    def test_from_json_invalid(self) -> None:
        with pytest.raises(json.JSONDecodeError):
            ClassificationRecord.from_json("not json")


# ---------------------------------------------------------------------------
# FailureEvidence tests
# ---------------------------------------------------------------------------


class TestFailureEvidence:
    def test_default_values(self) -> None:
        ev = FailureEvidence()
        assert ev.source == ""
        assert ev.message == ""
        assert ev.code == ""
        assert ev.details == {}

    def test_custom_values(self) -> None:
        ev = FailureEvidence(
            source="compiler",
            message="SyntaxError: invalid syntax",
            code="E001",
            details={"line": 42, "column": 5},
        )
        assert ev.source == "compiler"
        assert ev.message == "SyntaxError: invalid syntax"
        assert ev.code == "E001"
        assert ev.details["line"] == 42


# ---------------------------------------------------------------------------
# FailureClassifier tests
# ---------------------------------------------------------------------------


class TestFailureClassifier:
    def test_classify_syntax_error(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="SyntaxError: invalid syntax at line 42",
            evidence=[FailureEvidence(source="compiler", message="SyntaxError: invalid syntax")],
        )
        assert record.failure_category == "syntax"
        assert record.repair_scope == "file"
        assert record.confidence >= 0.8

    def test_classify_test_failure(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="Test failed: AssertionError in test_foo",
            evidence=[FailureEvidence(source="pytest", message="AssertionError: expected 5, got 3")],
        )
        assert record.failure_category == "test"
        assert record.repair_scope == "module"
        assert record.confidence >= 0.8

    def test_classify_schema_violation(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="Schema validation error: missing required field 'owner'",
            evidence=[FailureEvidence(source="schema", message="MissingFieldError: owner")],
        )
        assert record.failure_category == "schema"
        assert record.repair_scope == "module"
        assert record.confidence >= 0.7

    def test_classify_integration_issue(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="Connection refused to service at localhost:8080",
            evidence=[FailureEvidence(source="network", message="Connection refused")],
        )
        assert record.failure_category == "integration"
        assert record.repair_scope == "component"
        assert record.confidence >= 0.7

    def test_classify_security_issue(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="Security audit found unauthorized access attempt",
            evidence=[FailureEvidence(source="audit", message="Unauthorized access denied")],
        )
        assert record.failure_category == "security"
        assert record.repair_scope == "system"
        assert record.confidence >= 0.8

    def test_classify_architecture_drift(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="Circular dependency detected between modules A and B",
            evidence=[FailureEvidence(source="linter", message="Circular dependency: A -> B -> A")],
        )
        assert record.failure_category == "architecture_drift"
        assert record.repair_scope == "component"
        assert record.confidence >= 0.7

    def test_classify_unknown(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="Something completely unexpected happened",
        )
        assert record.failure_category == "unknown"
        assert record.repair_scope == "unknown"
        assert record.confidence < DEFAULT_CONFIDENCE_THRESHOLD

    def test_classify_from_error(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify_from_error(
            error_message="SyntaxError: invalid syntax",
            error_code="E001",
            source="compiler",
        )
        assert record.failure_category == "syntax"
        assert record.confidence >= 0.8

    def test_classify_from_error_unknown(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify_from_error(
            error_message="Something completely unexpected",
        )
        assert record.failure_category == "unknown"

    def test_confidence_threshold_below(self) -> None:
        classifier = FailureClassifier(confidence_threshold=0.99)
        record = classifier.classify(
            description="SyntaxError: invalid syntax",
        )
        # With very high threshold, even a clear syntax error should fall to unknown
        assert record.failure_category == "unknown"

    def test_confidence_threshold_above(self) -> None:
        classifier = FailureClassifier(confidence_threshold=0.1)
        record = classifier.classify(
            description="SyntaxError: invalid syntax",
        )
        assert record.failure_category == "syntax"

    def test_custom_rules(self) -> None:
        custom_rules = [
            (["custom_error", "custom_failure"], "syntax", "file", 0.95),
        ]
        classifier = FailureClassifier(custom_rules=custom_rules)
        record = classifier.classify(
            description="custom_error occurred",
        )
        assert record.failure_category == "syntax"
        assert record.confidence >= 0.9

    def test_add_rule(self) -> None:
        classifier = FailureClassifier()
        classifier.add_rule(
            keywords=["my_special_error"],
            category="test",
            scope="module",
            weight=0.9,
        )
        record = classifier.classify(
            description="my_special_error happened",
        )
        assert record.failure_category == "test"
        assert record.repair_scope == "module"

    def test_add_rule_invalid_category_raises(self) -> None:
        classifier = FailureClassifier()
        with pytest.raises(UnknownFailureCategoryError):
            classifier.add_rule(["kw"], "invalid", "file")

    def test_add_rule_invalid_scope_raises(self) -> None:
        classifier = FailureClassifier()
        with pytest.raises(UnknownRepairScopeError):
            classifier.add_rule(["kw"], "syntax", "invalid")

    def test_get_rules(self) -> None:
        classifier = FailureClassifier()
        rules = classifier.get_rules()
        assert len(rules) > 0
        for rule in rules:
            assert "keywords" in rule
            assert "category" in rule
            assert "scope" in rule
            assert "weight" in rule

    def test_clear_rules(self) -> None:
        classifier = FailureClassifier()
        classifier.clear_rules()
        assert len(classifier.get_rules()) == 0

    def test_reset_rules(self) -> None:
        classifier = FailureClassifier()
        classifier.clear_rules()
        classifier.reset_rules()
        assert len(classifier.get_rules()) > 0

    def test_set_confidence_threshold(self) -> None:
        classifier = FailureClassifier()
        classifier.set_confidence_threshold(0.5)
        assert classifier.get_confidence_threshold() == 0.5

    def test_set_confidence_threshold_invalid(self) -> None:
        classifier = FailureClassifier()
        with pytest.raises(ValueError):
            classifier.set_confidence_threshold(1.5)
        with pytest.raises(ValueError):
            classifier.set_confidence_threshold(-0.1)

    def test_classify_with_metadata(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="SyntaxError",
            source_ref="ai://intent/test-1",
            metadata={"task": "DS-153", "wave": "DS-151"},
        )
        assert record.source_ref == "ai://intent/test-1"
        assert record.metadata["task"] == "DS-153"
        assert record.metadata["wave"] == "DS-151"


# ---------------------------------------------------------------------------
# Utility function tests
# ---------------------------------------------------------------------------


class TestUtilityFunctions:
    def test_classify_failure(self) -> None:
        record = classify_failure(
            description="SyntaxError: invalid syntax",
            evidence=[FailureEvidence(source="compiler", message="SyntaxError")],
        )
        assert record.failure_category == "syntax"

    def test_classify_failure_with_threshold(self) -> None:
        record = classify_failure(
            description="Something unexpected",
            confidence_threshold=0.99,
        )
        assert record.failure_category == "unknown"

    def test_classify_error(self) -> None:
        record = classify_error(
            error_message="AssertionError: expected 5, got 3",
            error_code="A001",
            source="pytest",
        )
        assert record.failure_category == "test"

    def test_classify_error_unknown(self) -> None:
        record = classify_error(
            error_message="Something completely unexpected",
        )
        assert record.failure_category == "unknown"

    def test_aggregate_classifications_empty(self) -> None:
        result = aggregate_classifications([])
        assert result["total"] == 0
        assert result["by_category"] == {}
        assert result["by_scope"] == {}
        assert result["average_confidence"] == 0.0
        assert result["primary_category"] == "unknown"
        assert result["primary_scope"] == "unknown"

    def test_aggregate_classifications(self) -> None:
        records = [
            ClassificationRecord(failure_category="syntax", repair_scope="file", confidence=0.9),
            ClassificationRecord(failure_category="syntax", repair_scope="file", confidence=0.8),
            ClassificationRecord(failure_category="test", repair_scope="module", confidence=0.85),
            ClassificationRecord(failure_category="security", repair_scope="system", confidence=0.95),
        ]
        result = aggregate_classifications(records)
        assert result["total"] == 4
        assert result["by_category"]["syntax"] == 2
        assert result["by_category"]["test"] == 1
        assert result["by_category"]["security"] == 1
        assert result["by_scope"]["file"] == 2
        assert result["by_scope"]["module"] == 1
        assert result["by_scope"]["system"] == 1
        assert abs(result["average_confidence"] - 0.875) < 0.001
        assert result["primary_category"] == "syntax"
        assert result["primary_scope"] == "file"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_description(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(description="")
        assert record.failure_category == "unknown"
        assert record.repair_scope == "unknown"

    def test_empty_evidence(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="SyntaxError",
            evidence=[],
        )
        assert record.failure_category == "syntax"

    def test_multiple_evidence_items(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="Multiple issues",
            evidence=[
                FailureEvidence(source="compiler", message="SyntaxError: invalid syntax"),
                FailureEvidence(source="linter", message="Circular dependency detected"),
            ],
        )
        # Syntax should win due to higher weight
        assert record.failure_category == "syntax"

    def test_case_insensitive_matching(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="SYNTAXERROR: INVALID SYNTAX",
        )
        assert record.failure_category == "syntax"

    def test_partial_match(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="The test failed with an assertion error",
        )
        assert record.failure_category == "test"

    def test_no_match_returns_unknown(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="This is a completely benign informational message",
        )
        assert record.failure_category == "unknown"

    def test_evidence_with_details(self) -> None:
        classifier = FailureClassifier()
        record = classifier.classify(
            description="Schema error",
            evidence=[
                FailureEvidence(
                    source="validator",
                    message="Validation failed",
                    details={"field": "owner", "expected": "str", "got": "int"},
                )
            ],
        )
        assert record.failure_category == "schema"

    def test_confidence_never_exceeds_one(self) -> None:
        classifier = FailureClassifier()
        # Add many matching rules to try to push confidence above 1.0
        for i in range(100):
            classifier.add_rule(
                keywords=[f"keyword_{i}"],
                category="syntax",
                scope="file",
                weight=0.5,
            )
        record = classifier.classify(
            description="keyword_0 keyword_1 keyword_2 syntax error",
        )
        assert record.confidence <= 1.0

    def test_serialization_preserves_all_fields(self) -> None:
        original = ClassificationRecord(
            failure_category="integration",
            repair_scope="component",
            confidence=0.82,
            evidence=[
                {"source": "network", "message": "Connection refused", "code": "ECONNREFUSED", "details": {"port": 8080}},
            ],
            description="Connection refused to service",
            source_ref="ai://intent/test-1",
            metadata={"task": "DS-153", "attempt": 3},
        )
        json_str = original.to_json()
        restored = ClassificationRecord.from_json(json_str)
        assert restored.classification_id == original.classification_id
        assert restored.failure_category == original.failure_category
        assert restored.repair_scope == original.repair_scope
        assert restored.confidence == original.confidence
        assert restored.evidence == original.evidence
        assert restored.description == original.description
        assert restored.source_ref == original.source_ref
        assert restored.metadata == original.metadata
        assert restored.created_at == original.created_at

    def test_aggregate_single_record(self) -> None:
        records = [
            ClassificationRecord(failure_category="syntax", repair_scope="file", confidence=0.9),
        ]
        result = aggregate_classifications(records)
        assert result["total"] == 1
        assert result["primary_category"] == "syntax"
        assert result["primary_scope"] == "file"
        assert result["average_confidence"] == 0.9

    def test_aggregate_tie_breaker(self) -> None:
        records = [
            ClassificationRecord(failure_category="syntax", repair_scope="file", confidence=0.9),
            ClassificationRecord(failure_category="syntax", repair_scope="file", confidence=0.8),
            ClassificationRecord(failure_category="test", repair_scope="module", confidence=0.85),
            ClassificationRecord(failure_category="test", repair_scope="module", confidence=0.75),
        ]
        result = aggregate_classifications(records)
        # Both syntax and test have 2 each; syntax comes first alphabetically
        assert result["primary_category"] in ("syntax", "test")
        assert result["primary_scope"] in ("file", "module")
