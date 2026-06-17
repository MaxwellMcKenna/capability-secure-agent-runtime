"""
Failure Classifier: classify implementation failures into syntax, test, schema,
integration, security, architecture drift, and unknown buckets with recommended
repair scope.

Provides a deterministic, stdlib-only classifier that maps failure descriptions
and evidence to predefined failure categories and suggests repair scopes.
Supports explicit classification records that can be inspected, replayed, or
verified by later waves.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_FAILURE_CATEGORIES = frozenset({
    "syntax",
    "test",
    "schema",
    "integration",
    "security",
    "architecture_drift",
    "unknown",
})

VALID_REPAIR_SCOPES = frozenset({
    "file",
    "module",
    "component",
    "system",
    "unknown",
})

# Default confidence threshold for automatic classification
DEFAULT_CONFIDENCE_THRESHOLD = 0.6


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class FailureClassifierError(Exception):
    """Base exception for failure classifier errors."""
    pass


class UnknownFailureCategoryError(FailureClassifierError):
    """Raised when an unknown failure category is used."""

    def __init__(self, category: str) -> None:
        self.category = category
        super().__init__(f"Unknown failure category: {category!r}")


class UnknownRepairScopeError(FailureClassifierError):
    """Raised when an unknown repair scope is used."""

    def __init__(self, scope: str) -> None:
        self.scope = scope
        super().__init__(f"Unknown repair scope: {scope!r}")


class ClassificationNotFoundError(FailureClassifierError):
    """Raised when a classification record is not found."""

    def __init__(self, classification_id: str) -> None:
        self.classification_id = classification_id
        super().__init__(f"Classification not found: {classification_id!r}")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class FailureCategory(Enum):
    """Predefined failure categories for implementation failures."""
    SYNTAX = "syntax"
    TEST = "test"
    SCHEMA = "schema"
    INTEGRATION = "integration"
    SECURITY = "security"
    ARCHITECTURE_DRIFT = "architecture_drift"
    UNKNOWN = "unknown"


class RepairScope(Enum):
    """Recommended repair scope for a failure."""
    FILE = "file"
    MODULE = "module"
    COMPONENT = "component"
    SYSTEM = "system"
    UNKNOWN = "unknown"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class FailureEvidence:
    """Evidence supporting a failure classification."""
    source: str = ""  # e.g., "compiler", "test_runner", "linter", "verifier"
    message: str = ""
    code: str = ""  # e.g., error code or exit code
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ClassificationRecord:
    """A single failure classification record."""
    classification_id: str = ""
    failure_category: str = "unknown"
    repair_scope: str = "unknown"
    confidence: float = 0.0
    evidence: list[dict[str, Any]] = field(default_factory=list)
    description: str = ""
    source_ref: str = ""  # Optional reference to the source object (e.g., ai://intent/...)
    metadata: dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.classification_id:
            self.classification_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if self.failure_category not in VALID_FAILURE_CATEGORIES:
            raise UnknownFailureCategoryError(self.failure_category)
        if self.repair_scope not in VALID_REPAIR_SCOPES:
            raise UnknownRepairScopeError(self.repair_scope)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ClassificationRecord:
        """Deserialize from a dict, filling missing fields with defaults."""
        return cls(
            classification_id=data.get("classification_id", ""),
            failure_category=data.get("failure_category", "unknown"),
            repair_scope=data.get("repair_scope", "unknown"),
            confidence=data.get("confidence", 0.0),
            evidence=data.get("evidence", []),
            description=data.get("description", ""),
            source_ref=data.get("source_ref", ""),
            metadata=data.get("metadata", {}),
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            created_at=data.get("created_at", ""),
        )

    def to_json(self) -> str:
        """Serialize to a JSON string."""
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    @classmethod
    def from_json(cls, json_str: str) -> ClassificationRecord:
        """Deserialize from a JSON string."""
        data = json.loads(json_str)
        return cls.from_dict(data)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Classification rules
# ---------------------------------------------------------------------------

# Each rule is a tuple of (keywords, category, scope, weight)
# Keywords are matched case-insensitively against evidence messages and descriptions.
_CLASSIFICATION_RULES: list[tuple[list[str], str, str, float]] = [
    # Syntax errors
    (["syntaxerror", "syntax error", "parsing error", "unexpected token",
      "invalid syntax", "missing parenthesis", "missing bracket",
      "indentation error", "compile error", "compilation error",
      "nameerror", "typeerror", "attributeerror", "importerror",
      "modulenotfounderror", "valueerror", "keyerror",
      "expected expression", "unexpected identifier",
      "missing semicolon", "unterminated string"], "syntax", "file", 0.9),

    # Test failures
    (["test failure", "test failed", "assertionerror", "assertion error",
      "test error", "unittest", "pytest", "test case", "test suite",
      "test runner", "test result", "failed test", "test_",
      "assertion failed", "expected", "actual", "assertEqual",
      "assertTrue", "assertFalse", "assertRaises",
      "test failed:", "FAILED", "tests failed", "test failed"], "test", "module", 0.85),

    # Schema violations
    (["schema", "validation error", "invalid schema", "schema violation",
      "missing field", "field type error", "unknown kind",
      "schema error", "validation failed", "invalid object",
      "canonicalization error", "object ref", "object reference",
      "invalid reference", "unknown kind", "missing required",
      "field type mismatch", "schema version"], "schema", "module", 0.8),

    # Integration issues
    (["integration", "connection refused", "timeout", "connection error",
      "network error", "api error", "http error", "status code",
      "service unavailable", "dependency", "missing dependency",
      "version mismatch", "incompatible", "protocol error",
      "handshake failed", "endpoint", "port", "bind",
      "address in use", "connection reset", "broken pipe"], "integration", "component", 0.8),

    # Security issues
    (["security", "unauthorized", "forbidden", "access denied",
      "permission denied", "authentication", "authorization",
      "capability denied", "policy denied", "secret detected",
      "pii detected", "sensitive data", "encryption",
      "injection", "xss", "csrf", "sql injection",
      "command injection", "path traversal", "buffer overflow",
      "privilege escalation", "denial of service",
      "man-in-the-middle", "replay attack", "nonce",
      "signature verification", "invalid signature",
      "token expired", "token revoked", "caveat violation",
      "audit finding", "security audit"], "security", "system", 0.85),

    # Architecture drift
    (["architecture", "drift", "circular dependency", "cyclic dependency",
      "tight coupling", "god object", "spaghetti code",
      "layering violation", "dependency inversion",
      "interface segregation", "single responsibility",
      "open-closed", "liskov substitution",
      "design pattern", "anti-pattern", "code smell",
      "technical debt", "refactoring", "redundant",
      "duplicate code", "dead code", "unused import",
      "unused variable", "unused function",
      "complexity", "cyclomatic complexity",
      "cognitive complexity", "nested too deep",
      "long method", "too many parameters"], "architecture_drift", "component", 0.75),
]


# ---------------------------------------------------------------------------
# FailureClassifier
# ---------------------------------------------------------------------------


class FailureClassifier:
    """
    Classifies implementation failures into predefined categories with
    recommended repair scope.

    Uses keyword-based pattern matching against failure descriptions and
    evidence messages. Returns a ClassificationRecord with confidence score.

    Supports explicit classification records that can be inspected, replayed,
    or verified by later waves.
    """

    def __init__(
        self,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        custom_rules: Optional[list[tuple[list[str], str, str, float]]] = None,
    ) -> None:
        """
        Args:
            confidence_threshold: Minimum confidence for automatic classification.
                                  Below this threshold, category defaults to 'unknown'.
            custom_rules: Optional list of custom classification rules.
                          Each rule is (keywords, category, scope, weight).
                          Custom rules are prepended to the default rules.
        """
        self._confidence_threshold = confidence_threshold
        self._rules: list[tuple[list[str], str, str, float]] = []
        if custom_rules:
            self._rules.extend(custom_rules)
        self._rules.extend(_CLASSIFICATION_RULES)

    # ------------------------------------------------------------------
    # Classification
    # ------------------------------------------------------------------

    def classify(
        self,
        description: str,
        evidence: Optional[list[FailureEvidence]] = None,
        source_ref: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ClassificationRecord:
        """
        Classify a failure based on its description and evidence.

        Args:
            description: A human-readable description of the failure.
            evidence: Optional list of FailureEvidence objects.
            source_ref: Optional reference to the source object.
            metadata: Optional metadata dict.

        Returns:
            A ClassificationRecord with the best-matching category and scope.
        """
        # Collect all text to analyze
        texts = [description.lower()]
        if evidence:
            for ev in evidence:
                if ev.message:
                    texts.append(ev.message.lower())
                if ev.details:
                    texts.append(json.dumps(ev.details, default=str).lower())

        combined_text = " ".join(texts)

        # Score each category
        category_scores: dict[str, float] = {}
        scope_scores: dict[str, float] = {}

        for keywords, category, scope, weight in self._rules:
            for keyword in keywords:
                if keyword.lower() in combined_text:
                    category_scores[category] = category_scores.get(category, 0.0) + weight
                    scope_scores[scope] = scope_scores.get(scope, 0.0) + weight
                    break  # Only count each rule once

        # Determine best category
        best_category = "unknown"
        best_category_score = 0.0
        for cat, score in category_scores.items():
            if score > best_category_score:
                best_category_score = score
                best_category = cat

        # Determine best scope
        best_scope = "unknown"
        best_scope_score = 0.0
        for scope, score in scope_scores.items():
            if score > best_scope_score:
                best_scope_score = score
                best_scope = scope

        # Normalize confidence to [0, 1]
        max_possible_score = sum(weight for _, _, _, weight in self._rules)
        confidence = min(best_category_score / max_possible_score, 1.0) if max_possible_score > 0 else 0.0

        # If confidence is below threshold, fall back to unknown
        if confidence < self._confidence_threshold:
            best_category = "unknown"
            best_scope = "unknown"

        # Build evidence list for the record
        evidence_dicts = [asdict(ev) for ev in (evidence or [])]

        return ClassificationRecord(
            failure_category=best_category,
            repair_scope=best_scope,
            confidence=round(confidence, 4),
            evidence=evidence_dicts,
            description=description,
            source_ref=source_ref,
            metadata=metadata or {},
        )

    def classify_from_error(
        self,
        error_message: str,
        error_code: str = "",
        source: str = "",
        source_ref: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> ClassificationRecord:
        """
        Classify a failure from a single error message.

        Convenience method for simple error classification.

        Args:
            error_message: The error message text.
            error_code: Optional error code.
            source: Optional source identifier (e.g., "compiler", "test_runner").
            source_ref: Optional reference to the source object.
            metadata: Optional metadata dict.

        Returns:
            A ClassificationRecord.
        """
        evidence = FailureEvidence(
            source=source,
            message=error_message,
            code=error_code,
        )
        return self.classify(
            description=error_message,
            evidence=[evidence],
            source_ref=source_ref,
            metadata=metadata,
        )

    # ------------------------------------------------------------------
    # Rule management
    # ------------------------------------------------------------------

    def add_rule(
        self,
        keywords: list[str],
        category: str,
        scope: str,
        weight: float = 0.8,
    ) -> None:
        """
        Add a custom classification rule.

        Args:
            keywords: List of keywords to match (case-insensitive).
            category: The failure category to assign.
            scope: The repair scope to recommend.
            weight: The weight/confidence contribution of this rule.

        Raises:
            UnknownFailureCategoryError: If category is invalid.
            UnknownRepairScopeError: If scope is invalid.
        """
        if category not in VALID_FAILURE_CATEGORIES:
            raise UnknownFailureCategoryError(category)
        if scope not in VALID_REPAIR_SCOPES:
            raise UnknownRepairScopeError(scope)
        self._rules.append((keywords, category, scope, weight))

    def get_rules(self) -> list[dict[str, Any]]:
        """Get all registered classification rules."""
        return [
            {
                "keywords": keywords,
                "category": category,
                "scope": scope,
                "weight": weight,
            }
            for keywords, category, scope, weight in self._rules
        ]

    def clear_rules(self) -> None:
        """Clear all classification rules (including defaults)."""
        self._rules.clear()

    def reset_rules(self) -> None:
        """Reset rules to defaults."""
        self._rules = list(_CLASSIFICATION_RULES)

    # ------------------------------------------------------------------
    # Confidence threshold
    # ------------------------------------------------------------------

    def set_confidence_threshold(self, threshold: float) -> None:
        """Set the confidence threshold for automatic classification.

        Args:
            threshold: Value between 0.0 and 1.0.
        """
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"Confidence threshold must be between 0.0 and 1.0, got {threshold}")
        self._confidence_threshold = threshold

    def get_confidence_threshold(self) -> float:
        """Get the current confidence threshold."""
        return self._confidence_threshold


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------


def classify_failure(
    description: str,
    evidence: Optional[list[FailureEvidence]] = None,
    source_ref: str = "",
    metadata: Optional[dict[str, Any]] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> ClassificationRecord:
    """
    Convenience function to classify a failure in one call.

    Args:
        description: A human-readable description of the failure.
        evidence: Optional list of FailureEvidence objects.
        source_ref: Optional reference to the source object.
        metadata: Optional metadata dict.
        confidence_threshold: Minimum confidence for automatic classification.

    Returns:
        A ClassificationRecord.
    """
    classifier = FailureClassifier(confidence_threshold=confidence_threshold)
    return classifier.classify(
        description=description,
        evidence=evidence,
        source_ref=source_ref,
        metadata=metadata,
    )


def classify_error(
    error_message: str,
    error_code: str = "",
    source: str = "",
    source_ref: str = "",
    metadata: Optional[dict[str, Any]] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> ClassificationRecord:
    """
    Convenience function to classify a failure from an error message.

    Args:
        error_message: The error message text.
        error_code: Optional error code.
        source: Optional source identifier.
        source_ref: Optional reference to the source object.
        metadata: Optional metadata dict.
        confidence_threshold: Minimum confidence for automatic classification.

    Returns:
        A ClassificationRecord.
    """
    classifier = FailureClassifier(confidence_threshold=confidence_threshold)
    return classifier.classify_from_error(
        error_message=error_message,
        error_code=error_code,
        source=source,
        source_ref=source_ref,
        metadata=metadata,
    )


def aggregate_classifications(
    classifications: list[ClassificationRecord],
) -> dict[str, Any]:
    """
    Aggregate multiple classification records into a summary.

    Args:
        classifications: List of ClassificationRecord objects.

    Returns:
        A dict with summary statistics:
        - total: total number of classifications
        - by_category: dict mapping category to count
        - by_scope: dict mapping scope to count
        - average_confidence: average confidence across all records
        - primary_category: most common category
        - primary_scope: most common scope
    """
    if not classifications:
        return {
            "total": 0,
            "by_category": {},
            "by_scope": {},
            "average_confidence": 0.0,
            "primary_category": "unknown",
            "primary_scope": "unknown",
        }

    by_category: dict[str, int] = {}
    by_scope: dict[str, int] = {}
    total_confidence = 0.0

    for record in classifications:
        by_category[record.failure_category] = by_category.get(record.failure_category, 0) + 1
        by_scope[record.repair_scope] = by_scope.get(record.repair_scope, 0) + 1
        total_confidence += record.confidence

    primary_category = max(by_category, key=by_category.get) if by_category else "unknown"
    primary_scope = max(by_scope, key=by_scope.get) if by_scope else "unknown"

    return {
        "total": len(classifications),
        "by_category": by_category,
        "by_scope": by_scope,
        "average_confidence": round(total_confidence / len(classifications), 4),
        "primary_category": primary_category,
        "primary_scope": primary_scope,
    }


# ---------------------------------------------------------------------------
# __all__
# ---------------------------------------------------------------------------

__all__ = [
    "FailureClassifier",
    "FailureCategory",
    "RepairScope",
    "FailureEvidence",
    "ClassificationRecord",
    "FailureClassifierError",
    "UnknownFailureCategoryError",
    "UnknownRepairScopeError",
    "ClassificationNotFoundError",
    "classify_failure",
    "classify_error",
    "aggregate_classifications",
    "VALID_FAILURE_CATEGORIES",
    "VALID_REPAIR_SCOPES",
    "DEFAULT_CONFIDENCE_THRESHOLD",
]
