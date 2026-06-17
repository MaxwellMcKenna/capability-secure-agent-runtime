"""
Tests for the memory_write_policy module.
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.memory_write_policy import (
    ConfidenceLevel,
    DeletionStrategy,
    InvalidConfidenceError,
    InvalidDeletionError,
    InvalidRetentionError,
    InvalidScopeError,
    InvalidSourceError,
    MemoryScope,
    MemoryWriteDecision,
    MemoryWritePolicyError,
    MemoryWriteRequest,
    PolicyDeniedError,
    RetentionPolicy,
    confidence_to_level,
    create_memory_write_request,
    evaluate_memory_write,
    memory_write_decision_to_dict,
    memory_write_request_to_dict,
    require_memory_write,
    validate_memory_write_request,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def valid_request() -> MemoryWriteRequest:
    return MemoryWriteRequest(
        memory_id="mem-001",
        scope=MemoryScope.PERSISTENT,
        confidence=0.85,
        source="test_source",
        retention=RetentionPolicy.IMPORTANT,
        deletion=DeletionStrategy.SOFT_DELETE,
        content={"key": "value"},
        actor_id="actor-001",
        authority_ref="ai://principal/test-authority",
        intent_id="intent-001",
    )


@pytest.fixture
def valid_ttl_request() -> MemoryWriteRequest:
    return MemoryWriteRequest(
        memory_id="mem-002",
        scope=MemoryScope.EPHEMERAL,
        confidence=0.3,
        source="test_source_ttl",
        retention=RetentionPolicy.VOLATILE,
        deletion=DeletionStrategy.TTL_EXPIRY,
        content={"temp": "data"},
        actor_id="actor-002",
        authority_ref="ai://principal/test-authority-2",
        intent_id="intent-002",
        ttl_seconds=3600,
    )


# ---------------------------------------------------------------------------
# Enum tests
# ---------------------------------------------------------------------------


class TestEnums:
    def test_memory_scope_values(self) -> None:
        assert MemoryScope.EPHEMERAL.value == "ephemeral"
        assert MemoryScope.SESSION.value == "session"
        assert MemoryScope.PERSISTENT.value == "persistent"
        assert MemoryScope.GLOBAL.value == "global"

    def test_confidence_level_values(self) -> None:
        assert ConfidenceLevel.LOW.value == "low"
        assert ConfidenceLevel.MEDIUM.value == "medium"
        assert ConfidenceLevel.HIGH.value == "high"
        assert ConfidenceLevel.VERIFIED.value == "verified"

    def test_retention_policy_values(self) -> None:
        assert RetentionPolicy.VOLATILE.value == "volatile"
        assert RetentionPolicy.NORMAL.value == "normal"
        assert RetentionPolicy.IMPORTANT.value == "important"
        assert RetentionPolicy.CRITICAL.value == "critical"

    def test_deletion_strategy_values(self) -> None:
        assert DeletionStrategy.SOFT_DELETE.value == "soft_delete"
        assert DeletionStrategy.HARD_DELETE.value == "hard_delete"
        assert DeletionStrategy.ARCHIVE.value == "archive"
        assert DeletionStrategy.TTL_EXPIRY.value == "ttl_expiry"


# ---------------------------------------------------------------------------
# MemoryWriteRequest tests
# ---------------------------------------------------------------------------


class TestMemoryWriteRequest:
    def test_create_valid(self, valid_request: MemoryWriteRequest) -> None:
        assert valid_request.memory_id == "mem-001"
        assert valid_request.scope == MemoryScope.PERSISTENT
        assert valid_request.confidence == 0.85
        assert valid_request.source == "test_source"
        assert valid_request.retention == RetentionPolicy.IMPORTANT
        assert valid_request.deletion == DeletionStrategy.SOFT_DELETE
        assert valid_request.content == {"key": "value"}
        assert valid_request.actor_id == "actor-001"
        assert valid_request.authority_ref == "ai://principal/test-authority"
        assert valid_request.intent_id == "intent-001"
        assert valid_request.ttl_seconds is None

    def test_create_valid_ttl(self, valid_ttl_request: MemoryWriteRequest) -> None:
        assert valid_ttl_request.memory_id == "mem-002"
        assert valid_ttl_request.scope == MemoryScope.EPHEMERAL
        assert valid_ttl_request.confidence == 0.3
        assert valid_ttl_request.deletion == DeletionStrategy.TTL_EXPIRY
        assert valid_ttl_request.ttl_seconds == 3600

    def test_frozen(self, valid_request: MemoryWriteRequest) -> None:
        with pytest.raises(AttributeError):
            valid_request.memory_id = "other"  # type: ignore


# ---------------------------------------------------------------------------
# create_memory_write_request tests
# ---------------------------------------------------------------------------


class TestCreateMemoryWriteRequest:
    def test_create_valid(self) -> None:
        request = create_memory_write_request(
            scope="persistent",
            confidence=0.85,
            source="test_source",
            retention="important",
            deletion="soft_delete",
            content={"key": "value"},
            actor_id="actor-001",
            authority_ref="ai://principal/test-authority",
            intent_id="intent-001",
        )
        assert request.scope == MemoryScope.PERSISTENT
        assert request.confidence == 0.85
        assert request.source == "test_source"
        assert request.retention == RetentionPolicy.IMPORTANT
        assert request.deletion == DeletionStrategy.SOFT_DELETE
        assert request.content == {"key": "value"}
        assert request.actor_id == "actor-001"
        assert request.authority_ref == "ai://principal/test-authority"
        assert request.intent_id == "intent-001"
        assert request.ttl_seconds is None

    def test_create_valid_ttl(self) -> None:
        request = create_memory_write_request(
            scope="ephemeral",
            confidence=0.3,
            source="ttl_source",
            retention="volatile",
            deletion="ttl_expiry",
            content={"temp": "data"},
            actor_id="actor-002",
            authority_ref="ai://principal/test-authority-2",
            ttl_seconds=3600,
        )
        assert request.deletion == DeletionStrategy.TTL_EXPIRY
        assert request.ttl_seconds == 3600

    def test_create_with_memory_id(self) -> None:
        request = create_memory_write_request(
            scope="session",
            confidence=0.5,
            source="test",
            retention="normal",
            deletion="hard_delete",
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
            memory_id="custom-id-001",
        )
        assert request.memory_id == "custom-id-001"

    def test_create_generates_memory_id(self) -> None:
        request = create_memory_write_request(
            scope="session",
            confidence=0.5,
            source="test",
            retention="normal",
            deletion="hard_delete",
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        assert request.memory_id is not None
        assert len(request.memory_id) > 0

    def test_invalid_scope_raises(self) -> None:
        with pytest.raises(InvalidScopeError, match="Invalid scope"):
            create_memory_write_request(
                scope="invalid_scope",
                confidence=0.5,
                source="test",
                retention="normal",
                deletion="hard_delete",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_confidence_out_of_range_raises(self) -> None:
        with pytest.raises(InvalidConfidenceError, match="out of range"):
            create_memory_write_request(
                scope="session",
                confidence=1.5,
                source="test",
                retention="normal",
                deletion="hard_delete",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_confidence_negative_raises(self) -> None:
        with pytest.raises(InvalidConfidenceError, match="out of range"):
            create_memory_write_request(
                scope="session",
                confidence=-0.1,
                source="test",
                retention="normal",
                deletion="hard_delete",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_empty_source_raises(self) -> None:
        with pytest.raises(InvalidSourceError, match="Source is required"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="",
                retention="normal",
                deletion="hard_delete",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_invalid_retention_raises(self) -> None:
        with pytest.raises(InvalidRetentionError, match="Invalid retention"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="test",
                retention="invalid_retention",
                deletion="hard_delete",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_invalid_deletion_raises(self) -> None:
        with pytest.raises(InvalidDeletionError, match="Invalid deletion"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="test",
                retention="normal",
                deletion="invalid_deletion",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_ttl_expiry_requires_ttl_seconds(self) -> None:
        with pytest.raises(InvalidDeletionError, match="TTL_EXPIRY requires positive ttl_seconds"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="test",
                retention="normal",
                deletion="ttl_expiry",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_ttl_expiry_requires_positive_ttl(self) -> None:
        with pytest.raises(InvalidDeletionError, match="TTL_EXPIRY requires positive ttl_seconds"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="test",
                retention="normal",
                deletion="ttl_expiry",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
                ttl_seconds=0,
            )

    def test_non_ttl_deletion_rejects_ttl_seconds(self) -> None:
        with pytest.raises(InvalidDeletionError, match="ttl_seconds should not be set"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="test",
                retention="normal",
                deletion="hard_delete",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
                ttl_seconds=3600,
            )

    def test_empty_actor_id_raises(self) -> None:
        with pytest.raises(InvalidSourceError, match="actor_id is required"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="test",
                retention="normal",
                deletion="hard_delete",
                content={"data": 1},
                actor_id="",
                authority_ref="ai://principal/test",
            )

    def test_empty_authority_ref_raises(self) -> None:
        with pytest.raises(InvalidSourceError, match="authority_ref is required"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="test",
                retention="normal",
                deletion="hard_delete",
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="",
            )

    def test_empty_content_raises(self) -> None:
        with pytest.raises(InvalidSourceError, match="content must be a non-empty dict"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="test",
                retention="normal",
                deletion="hard_delete",
                content={},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )

    def test_non_dict_content_raises(self) -> None:
        with pytest.raises(InvalidSourceError, match="content must be a non-empty dict"):
            create_memory_write_request(
                scope="session",
                confidence=0.5,
                source="test",
                retention="normal",
                deletion="hard_delete",
                content="not a dict",  # type: ignore
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )


# ---------------------------------------------------------------------------
# evaluate_memory_write tests
# ---------------------------------------------------------------------------


class TestEvaluateMemoryWrite:
    def test_allows_valid_request(self, valid_request: MemoryWriteRequest) -> None:
        decision = evaluate_memory_write(valid_request)
        assert decision.allowed is True
        assert decision.reason == "All policy checks passed"
        assert len(decision.policy_checks) == 8

    def test_allows_valid_ttl_request(self, valid_ttl_request: MemoryWriteRequest) -> None:
        decision = evaluate_memory_write(valid_ttl_request)
        assert decision.allowed is True
        assert decision.reason == "All policy checks passed"

    def test_denies_empty_source(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-003",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is False
        assert "source" in decision.reason.lower()

    def test_denies_confidence_out_of_range(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-004",
            scope=MemoryScope.SESSION,
            confidence=1.5,
            source="test",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is False
        assert "confidence" in decision.reason.lower()

    def test_denies_empty_actor(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-005",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="test",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"data": 1},
            actor_id="",
            authority_ref="ai://principal/test",
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is False
        assert "actor" in decision.reason.lower()

    def test_denies_empty_authority(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-006",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="test",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="",
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is False
        assert "authority" in decision.reason.lower()

    def test_denies_empty_content(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-007",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="test",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is False
        assert "content" in decision.reason.lower()

    def test_denies_ttl_mismatch(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-008",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="test",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.TTL_EXPIRY,
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
            ttl_seconds=None,
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is False
        assert "ttl" in decision.reason.lower()

    def test_denies_non_ttl_with_ttl_seconds(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-009",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="test",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
            ttl_seconds=3600,
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is False
        assert "ttl_seconds" in decision.reason.lower()

    def test_denies_long_source(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-010",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="x" * 257,
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is False
        assert "source" in decision.reason.lower()

    def test_policy_checks_list(self, valid_request: MemoryWriteRequest) -> None:
        decision = evaluate_memory_write(valid_request)
        assert len(decision.policy_checks) == 8
        check_names = [c["check"] for c in decision.policy_checks]
        assert "scope" in check_names
        assert "confidence" in check_names
        assert "source" in check_names
        assert "retention" in check_names
        assert "deletion" in check_names
        assert "actor" in check_names
        assert "authority" in check_names
        assert "content" in check_names

    def test_all_checks_pass(self, valid_request: MemoryWriteRequest) -> None:
        decision = evaluate_memory_write(valid_request)
        for check in decision.policy_checks:
            assert check["passed"] is True, f"Check '{check['check']}' failed: {check['reason']}"


# ---------------------------------------------------------------------------
# require_memory_write tests
# ---------------------------------------------------------------------------


class TestRequireMemoryWrite:
    def test_returns_request_if_allowed(self, valid_request: MemoryWriteRequest) -> None:
        result = require_memory_write(valid_request)
        assert result is valid_request

    def test_raises_if_denied(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-011",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        with pytest.raises(PolicyDeniedError, match="source"):
            require_memory_write(request)


# ---------------------------------------------------------------------------
# confidence_to_level tests
# ---------------------------------------------------------------------------


class TestConfidenceToLevel:
    def test_low(self) -> None:
        assert confidence_to_level(0.0) == ConfidenceLevel.LOW
        assert confidence_to_level(0.1) == ConfidenceLevel.LOW
        assert confidence_to_level(0.39) == ConfidenceLevel.LOW

    def test_medium(self) -> None:
        assert confidence_to_level(0.4) == ConfidenceLevel.MEDIUM
        assert confidence_to_level(0.5) == ConfidenceLevel.MEDIUM
        assert confidence_to_level(0.69) == ConfidenceLevel.MEDIUM

    def test_high(self) -> None:
        assert confidence_to_level(0.7) == ConfidenceLevel.HIGH
        assert confidence_to_level(0.8) == ConfidenceLevel.HIGH
        assert confidence_to_level(0.89) == ConfidenceLevel.HIGH

    def test_verified(self) -> None:
        assert confidence_to_level(0.9) == ConfidenceLevel.VERIFIED
        assert confidence_to_level(0.95) == ConfidenceLevel.VERIFIED
        assert confidence_to_level(1.0) == ConfidenceLevel.VERIFIED

    def test_out_of_range_raises(self) -> None:
        with pytest.raises(InvalidConfidenceError, match="out of range"):
            confidence_to_level(1.5)
        with pytest.raises(InvalidConfidenceError, match="out of range"):
            confidence_to_level(-0.1)


# ---------------------------------------------------------------------------
# validate_memory_write_request tests
# ---------------------------------------------------------------------------


class TestValidateMemoryWriteRequest:
    def test_valid_request_passes(self, valid_request: MemoryWriteRequest) -> None:
        # Should not raise
        validate_memory_write_request(valid_request)

    def test_valid_ttl_request_passes(self, valid_ttl_request: MemoryWriteRequest) -> None:
        validate_memory_write_request(valid_ttl_request)

    def test_invalid_scope_raises(self, valid_request: MemoryWriteRequest) -> None:
        with pytest.raises(InvalidScopeError):
            validate_memory_write_request(
                MemoryWriteRequest(
                    memory_id="mem-012",
                    scope="invalid_scope",  # type: ignore
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            )

    def test_confidence_out_of_range_raises(self, valid_request: MemoryWriteRequest) -> None:
        with pytest.raises(InvalidConfidenceError):
            validate_memory_write_request(
                MemoryWriteRequest(
                    memory_id="mem-013",
                    scope=MemoryScope.SESSION,
                    confidence=1.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            )

    def test_empty_source_raises(self, valid_request: MemoryWriteRequest) -> None:
        with pytest.raises(InvalidSourceError):
            validate_memory_write_request(
                MemoryWriteRequest(
                    memory_id="mem-014",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            )

    def test_empty_actor_id_raises(self, valid_request: MemoryWriteRequest) -> None:
        with pytest.raises(InvalidSourceError):
            validate_memory_write_request(
                MemoryWriteRequest(
                    memory_id="mem-015",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="",
                    authority_ref="ai://principal/test",
                )
            )

    def test_empty_authority_ref_raises(self, valid_request: MemoryWriteRequest) -> None:
        with pytest.raises(InvalidSourceError):
            validate_memory_write_request(
                MemoryWriteRequest(
                    memory_id="mem-016",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="",
                )
            )

    def test_empty_content_raises(self, valid_request: MemoryWriteRequest) -> None:
        with pytest.raises(InvalidSourceError):
            validate_memory_write_request(
                MemoryWriteRequest(
                    memory_id="mem-017",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            )

    def test_ttl_mismatch_raises(self) -> None:
        with pytest.raises(InvalidDeletionError):
            validate_memory_write_request(
                MemoryWriteRequest(
                    memory_id="mem-018",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.TTL_EXPIRY,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                    ttl_seconds=None,
                )
            )

    def test_non_ttl_with_ttl_seconds_raises(self) -> None:
        with pytest.raises(InvalidDeletionError):
            validate_memory_write_request(
                MemoryWriteRequest(
                    memory_id="mem-019",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                    ttl_seconds=3600,
                )
            )


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_request_to_dict(self, valid_request: MemoryWriteRequest) -> None:
        data = memory_write_request_to_dict(valid_request)
        assert data["memory_id"] == "mem-001"
        assert data["scope"] == "persistent"
        assert data["confidence"] == 0.85
        assert data["source"] == "test_source"
        assert data["retention"] == "important"
        assert data["deletion"] == "soft_delete"
        assert data["content"] == {"key": "value"}
        assert data["actor_id"] == "actor-001"
        assert data["authority_ref"] == "ai://principal/test-authority"
        assert data["intent_id"] == "intent-001"
        assert data["ttl_seconds"] is None
        assert data["metadata"] == {}

    def test_request_to_dict_ttl(self, valid_ttl_request: MemoryWriteRequest) -> None:
        data = memory_write_request_to_dict(valid_ttl_request)
        assert data["deletion"] == "ttl_expiry"
        assert data["ttl_seconds"] == 3600

    def test_decision_to_dict(self, valid_request: MemoryWriteRequest) -> None:
        decision = evaluate_memory_write(valid_request)
        data = memory_write_decision_to_dict(decision)
        assert data["allowed"] is True
        assert data["reason"] == "All policy checks passed"
        assert data["request"]["memory_id"] == "mem-001"
        assert len(data["policy_checks"]) == 8

    def test_decision_to_dict_denied(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-020",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        decision = evaluate_memory_write(request)
        data = memory_write_decision_to_dict(decision)
        assert data["allowed"] is False
        assert "source" in data["reason"].lower()

    def test_json_serializable(self, valid_request: MemoryWriteRequest) -> None:
        data = memory_write_request_to_dict(valid_request)
        # Should not raise
        json_str = json.dumps(data, sort_keys=True)
        parsed = json.loads(json_str)
        assert parsed["memory_id"] == "mem-001"
        assert parsed["scope"] == "persistent"


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_boundary_confidence_values(self) -> None:
        # Test exact boundaries
        for confidence in [0.0, 0.4, 0.7, 0.9, 1.0]:
            request = MemoryWriteRequest(
                memory_id=f"mem-boundary-{confidence}",
                scope=MemoryScope.SESSION,
                confidence=confidence,
                source="test",
                retention=RetentionPolicy.NORMAL,
                deletion=DeletionStrategy.HARD_DELETE,
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )
            decision = evaluate_memory_write(request)
            assert decision.allowed is True

    def test_all_scopes_valid(self) -> None:
        for scope in MemoryScope:
            request = MemoryWriteRequest(
                memory_id=f"mem-scope-{scope.value}",
                scope=scope,
                confidence=0.5,
                source="test",
                retention=RetentionPolicy.NORMAL,
                deletion=DeletionStrategy.HARD_DELETE,
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )
            decision = evaluate_memory_write(request)
            assert decision.allowed is True

    def test_all_retention_policies_valid(self) -> None:
        for retention in RetentionPolicy:
            request = MemoryWriteRequest(
                memory_id=f"mem-retention-{retention.value}",
                scope=MemoryScope.SESSION,
                confidence=0.5,
                source="test",
                retention=retention,
                deletion=DeletionStrategy.HARD_DELETE,
                content={"data": 1},
                actor_id="actor-001",
                authority_ref="ai://principal/test",
            )
            decision = evaluate_memory_write(request)
            assert decision.allowed is True

    def test_all_deletion_strategies_valid(self) -> None:
        for deletion in DeletionStrategy:
            if deletion == DeletionStrategy.TTL_EXPIRY:
                request = MemoryWriteRequest(
                    memory_id=f"mem-deletion-{deletion.value}",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=deletion,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                    ttl_seconds=3600,
                )
            else:
                request = MemoryWriteRequest(
                    memory_id=f"mem-deletion-{deletion.value}",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=deletion,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            decision = evaluate_memory_write(request)
            assert decision.allowed is True

    def test_global_scope_with_high_confidence(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-global-high",
            scope=MemoryScope.GLOBAL,
            confidence=0.95,
            source="verified_source",
            retention=RetentionPolicy.CRITICAL,
            deletion=DeletionStrategy.ARCHIVE,
            content={"important": "data"},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is True

    def test_ephemeral_scope_with_low_confidence(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-ephemeral-low",
            scope=MemoryScope.EPHEMERAL,
            confidence=0.05,
            source="debug_logger",
            retention=RetentionPolicy.VOLATILE,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"debug": "info"},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        decision = evaluate_memory_write(request)
        assert decision.allowed is True

    def test_confidence_to_level_all_boundaries(self) -> None:
        assert confidence_to_level(0.0) == ConfidenceLevel.LOW
        assert confidence_to_level(0.399) == ConfidenceLevel.LOW
        assert confidence_to_level(0.4) == ConfidenceLevel.MEDIUM
        assert confidence_to_level(0.699) == ConfidenceLevel.MEDIUM
        assert confidence_to_level(0.7) == ConfidenceLevel.HIGH
        assert confidence_to_level(0.899) == ConfidenceLevel.HIGH
        assert confidence_to_level(0.9) == ConfidenceLevel.VERIFIED
        assert confidence_to_level(1.0) == ConfidenceLevel.VERIFIED

    def test_require_memory_write_denied_raises_policy_denied(self) -> None:
        request = MemoryWriteRequest(
            memory_id="mem-deny-001",
            scope=MemoryScope.SESSION,
            confidence=0.5,
            source="",
            retention=RetentionPolicy.NORMAL,
            deletion=DeletionStrategy.HARD_DELETE,
            content={"data": 1},
            actor_id="actor-001",
            authority_ref="ai://principal/test",
        )
        with pytest.raises(PolicyDeniedError):
            require_memory_write(request)

    def test_evaluate_memory_write_raises_on_invalid_enum(self) -> None:
        # Test that evaluate_memory_write raises for invalid enum values
        with pytest.raises(InvalidScopeError):
            evaluate_memory_write(
                MemoryWriteRequest(
                    memory_id="mem-invalid",
                    scope="bad_scope",  # type: ignore
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            )

    def test_evaluate_memory_write_raises_on_invalid_confidence(self) -> None:
        with pytest.raises(InvalidConfidenceError):
            evaluate_memory_write(
                MemoryWriteRequest(
                    memory_id="mem-bad-conf",
                    scope=MemoryScope.SESSION,
                    confidence=2.0,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            )

    def test_evaluate_memory_write_raises_on_empty_source(self) -> None:
        with pytest.raises(InvalidSourceError):
            evaluate_memory_write(
                MemoryWriteRequest(
                    memory_id="mem-no-source",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="",
                    retention=RetentionPolicy.NORMAL,
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            )

    def test_evaluate_memory_write_raises_on_invalid_retention(self) -> None:
        with pytest.raises(InvalidRetentionError):
            evaluate_memory_write(
                MemoryWriteRequest(
                    memory_id="mem-bad-ret",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="test",
                    retention="bad_retention",  # type: ignore
                    deletion=DeletionStrategy.HARD_DELETE,
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            )

    def test_evaluate_memory_write_raises_on_invalid_deletion(self) -> None:
        with pytest.raises(InvalidDeletionError):
            evaluate_memory_write(
                MemoryWriteRequest(
                    memory_id="mem-bad-del",
                    scope=MemoryScope.SESSION,
                    confidence=0.5,
                    source="test",
                    retention=RetentionPolicy.NORMAL,
                    deletion="bad_deletion",  # type: ignore
                    content={"data": 1},
                    actor_id="actor-001",
                    authority_ref="ai://principal/test",
                )
            )
