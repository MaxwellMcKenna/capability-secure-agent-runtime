"""
Tests for MemoryReview: memory writes, source, confidence, scope, and delete controls.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
import uuid
from typing import Generator

import pytest

from agent_environment_lab.ai_native.memory_review import (
    MemoryReview,
    MemoryWrite,
    ReviewEvent,
    InvalidScopeError,
    InvalidConfidenceError,
    InvalidStatusTransitionError,
    MemoryNotFoundError,
    DeleteControlError,
    VALID_SCOPES,
    VALID_REVIEW_STATUSES,
    MIN_CONFIDENCE,
    MAX_CONFIDENCE,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> Generator[str, None, None]:
    """Create a temporary database path."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def review(db_path: str) -> Generator[MemoryReview, None, None]:
    """Create a MemoryReview instance backed by a temp database."""
    r = MemoryReview(db_path)
    yield r
    r.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sample_content(overrides: dict | None = None) -> dict:
    content = {"key": "value", "number": 42, "nested": {"a": 1}}
    if overrides:
        content.update(overrides)
    return content


# ---------------------------------------------------------------------------
# Write tests
# ---------------------------------------------------------------------------


class TestWrite:
    def test_write_basic(self, review: MemoryReview) -> None:
        """Write a basic memory entry and verify fields."""
        content = _sample_content()
        write = review.write(
            content=content,
            source="test_source",
            confidence=0.8,
            scope="global",
        )
        assert write.memory_id is not None
        assert write.content == content
        assert write.source == "test_source"
        assert write.confidence == 0.8
        assert write.scope == "global"
        assert write.status == "pending"
        assert write.created_at > 0
        assert write.updated_at > 0

    def test_write_with_explicit_id(self, review: MemoryReview) -> None:
        """Write with an explicit memory_id."""
        mem_id = str(uuid.uuid4())
        write = review.write(
            content={"foo": "bar"},
            source="explicit",
            memory_id=mem_id,
        )
        assert write.memory_id == mem_id

    def test_write_with_metadata(self, review: MemoryReview) -> None:
        """Write with metadata."""
        meta = {"reviewer": "alice", "priority": "high"}
        write = review.write(
            content={"x": 1},
            source="meta_test",
            metadata=meta,
        )
        assert write.metadata == meta

    def test_write_all_scopes(self, review: MemoryReview) -> None:
        """Write with each valid scope."""
        for scope in VALID_SCOPES:
            write = review.write(
                content={"scope_test": scope},
                source="scope_test",
                scope=scope,
            )
            assert write.scope == scope

    def test_write_invalid_scope(self, review: MemoryReview) -> None:
        """Write with an invalid scope raises InvalidScopeError."""
        with pytest.raises(InvalidScopeError):
            review.write(
                content={"bad": "scope"},
                source="test",
                scope="invalid_scope",
            )

    def test_write_confidence_bounds(self, review: MemoryReview) -> None:
        """Write with confidence at min and max."""
        write_min = review.write(content={"a": 1}, source="test", confidence=MIN_CONFIDENCE)
        assert write_min.confidence == MIN_CONFIDENCE

        write_max = review.write(content={"b": 2}, source="test", confidence=MAX_CONFIDENCE)
        assert write_max.confidence == MAX_CONFIDENCE

    def test_write_confidence_out_of_range(self, review: MemoryReview) -> None:
        """Write with confidence out of range raises InvalidConfidenceError."""
        with pytest.raises(InvalidConfidenceError):
            review.write(content={"a": 1}, source="test", confidence=-0.1)
        with pytest.raises(InvalidConfidenceError):
            review.write(content={"a": 1}, source="test", confidence=1.1)

    def test_write_empty_source(self, review: MemoryReview) -> None:
        """Write with empty source raises ValueError."""
        with pytest.raises(ValueError, match="source must be non-empty"):
            review.write(content={"a": 1}, source="")

    def test_write_duplicate_id(self, review: MemoryReview) -> None:
        """Write with a duplicate memory_id raises IntegrityError."""
        mem_id = str(uuid.uuid4())
        review.write(content={"a": 1}, source="test", memory_id=mem_id)
        with pytest.raises(Exception):  # sqlite3.IntegrityError
            review.write(content={"b": 2}, source="test", memory_id=mem_id)


# ---------------------------------------------------------------------------
# Get / require tests
# ---------------------------------------------------------------------------


class TestGet:
    def test_get_existing(self, review: MemoryReview) -> None:
        """Get an existing memory write."""
        write = review.write(content={"x": 1}, source="test")
        fetched = review.get(write.memory_id)
        assert fetched is not None
        assert fetched.memory_id == write.memory_id
        assert fetched.content == {"x": 1}

    def test_get_nonexistent(self, review: MemoryReview) -> None:
        """Get a nonexistent memory write returns None."""
        fetched = review.get("nonexistent")
        assert fetched is None

    def test_require_existing(self, review: MemoryReview) -> None:
        """Require an existing memory write."""
        write = review.write(content={"a": 1}, source="test")
        fetched = review.require(write.memory_id)
        assert fetched.memory_id == write.memory_id

    def test_require_nonexistent(self, review: MemoryReview) -> None:
        """Require a nonexistent memory write raises MemoryNotFoundError."""
        with pytest.raises(MemoryNotFoundError):
            review.require("nonexistent")


# ---------------------------------------------------------------------------
# List tests
# ---------------------------------------------------------------------------


class TestList:
    def test_list_all(self, review: MemoryReview) -> None:
        """List all memory writes."""
        review.write(content={"a": 1}, source="s1")
        review.write(content={"b": 2}, source="s2")
        entries = review.list()
        assert len(entries) == 2

    def test_list_by_scope(self, review: MemoryReview) -> None:
        """List filtered by scope."""
        review.write(content={"a": 1}, source="s1", scope="global")
        review.write(content={"b": 2}, source="s2", scope="intent")
        entries = review.list(scope="global")
        assert len(entries) == 1
        assert entries[0].scope == "global"

    def test_list_by_source(self, review: MemoryReview) -> None:
        """List filtered by source."""
        review.write(content={"a": 1}, source="src_a")
        review.write(content={"b": 2}, source="src_b")
        entries = review.list(source="src_a")
        assert len(entries) == 1
        assert entries[0].source == "src_a"

    def test_list_by_status(self, review: MemoryReview) -> None:
        """List filtered by status."""
        w1 = review.write(content={"a": 1}, source="s1")
        w2 = review.write(content={"b": 2}, source="s2")
        review.approve(w1.memory_id)
        entries = review.list(status="approved")
        assert len(entries) == 1
        assert entries[0].memory_id == w1.memory_id

    def test_list_by_confidence_range(self, review: MemoryReview) -> None:
        """List filtered by confidence range."""
        review.write(content={"a": 1}, source="s1", confidence=0.3)
        review.write(content={"b": 2}, source="s2", confidence=0.6)
        review.write(content={"c": 3}, source="s3", confidence=0.9)
        entries = review.list(min_confidence=0.5, max_confidence=0.8)
        assert len(entries) == 1
        assert entries[0].confidence == 0.6

    def test_list_multiple_filters(self, review: MemoryReview) -> None:
        """List with multiple filters combined."""
        review.write(content={"a": 1}, source="s1", scope="global", confidence=0.7)
        review.write(content={"b": 2}, source="s1", scope="intent", confidence=0.7)
        entries = review.list(source="s1", scope="global")
        assert len(entries) == 1

    def test_list_empty(self, review: MemoryReview) -> None:
        """List with no matching entries returns empty list."""
        entries = review.list(scope="ephemeral")
        assert entries == []


# ---------------------------------------------------------------------------
# Count tests
# ---------------------------------------------------------------------------


class TestCount:
    def test_count_all(self, review: MemoryReview) -> None:
        """Count all memory writes."""
        review.write(content={"a": 1}, source="s1")
        review.write(content={"b": 2}, source="s2")
        assert review.count() == 2

    def test_count_by_scope(self, review: MemoryReview) -> None:
        """Count filtered by scope."""
        review.write(content={"a": 1}, source="s1", scope="global")
        review.write(content={"b": 2}, source="s2", scope="intent")
        assert review.count(scope="global") == 1

    def test_count_by_status(self, review: MemoryReview) -> None:
        """Count filtered by status."""
        w = review.write(content={"a": 1}, source="s1")
        review.approve(w.memory_id)
        assert review.count(status="approved") == 1
        assert review.count(status="pending") == 0


# ---------------------------------------------------------------------------
# Review action tests
# ---------------------------------------------------------------------------


class TestReviewActions:
    def test_approve_pending(self, review: MemoryReview) -> None:
        """Approve a pending memory write."""
        w = review.write(content={"a": 1}, source="test")
        result = review.approve(w.memory_id, reason="looks good", actor_id="reviewer1")
        assert result.status == "approved"
        assert result.updated_at > result.created_at

    def test_reject_pending(self, review: MemoryReview) -> None:
        """Reject a pending memory write."""
        w = review.write(content={"a": 1}, source="test")
        result = review.reject(w.memory_id, reason="not relevant")
        assert result.status == "rejected"

    def test_flag_pending(self, review: MemoryReview) -> None:
        """Flag a pending memory write."""
        w = review.write(content={"a": 1}, source="test")
        result = review.flag(w.memory_id, reason="needs review")
        assert result.status == "flagged"

    def test_flag_approved(self, review: MemoryReview) -> None:
        """Flag an approved memory write."""
        w = review.write(content={"a": 1}, source="test")
        review.approve(w.memory_id)
        result = review.flag(w.memory_id, reason="new concern")
        assert result.status == "flagged"

    def test_approve_flagged(self, review: MemoryReview) -> None:
        """Approve a flagged memory write."""
        w = review.write(content={"a": 1}, source="test")
        review.flag(w.memory_id)
        result = review.approve(w.memory_id, reason="resolved")
        assert result.status == "approved"

    def test_reject_flagged(self, review: MemoryReview) -> None:
        """Reject a flagged memory write."""
        w = review.write(content={"a": 1}, source="test")
        review.flag(w.memory_id)
        result = review.reject(w.memory_id, reason="confirmed bad")
        assert result.status == "rejected"

    def test_reject_to_pending(self, review: MemoryReview) -> None:
        """Reject then restore to pending."""
        w = review.write(content={"a": 1}, source="test")
        review.reject(w.memory_id)
        result = review.restore(w.memory_id, reason="reconsidered")
        assert result.status == "pending"

    def test_delete_pending(self, review: MemoryReview) -> None:
        """Delete a pending memory write."""
        w = review.write(content={"a": 1}, source="test")
        result = review.delete(w.memory_id, reason="no longer needed")
        assert result.status == "deleted"

    def test_delete_approved(self, review: MemoryReview) -> None:
        """Delete an approved memory write."""
        w = review.write(content={"a": 1}, source="test")
        review.approve(w.memory_id)
        result = review.delete(w.memory_id, reason="removed by policy")
        assert result.status == "deleted"

    def test_delete_already_deleted(self, review: MemoryReview) -> None:
        """Delete an already deleted memory raises DeleteControlError."""
        w = review.write(content={"a": 1}, source="test")
        review.delete(w.memory_id)
        with pytest.raises(DeleteControlError, match="already deleted"):
            review.delete(w.memory_id)

    def test_restore_deleted(self, review: MemoryReview) -> None:
        """Restore a deleted memory write."""
        w = review.write(content={"a": 1}, source="test")
        review.delete(w.memory_id)
        result = review.restore(w.memory_id, reason="restored by admin")
        assert result.status == "pending"

    def test_restore_non_deleted(self, review: MemoryReview) -> None:
        """Restore a non-deleted memory raises InvalidStatusTransitionError."""
        w = review.write(content={"a": 1}, source="test")
        with pytest.raises(InvalidStatusTransitionError):
            review.restore(w.memory_id)


# ---------------------------------------------------------------------------
# Invalid transition tests
# ---------------------------------------------------------------------------


class TestInvalidTransitions:
    def test_approve_approved(self, review: MemoryReview) -> None:
        """Approve an already approved memory raises error."""
        w = review.write(content={"a": 1}, source="test")
        review.approve(w.memory_id)
        with pytest.raises(InvalidStatusTransitionError):
            review.approve(w.memory_id)

    def test_reject_rejected(self, review: MemoryReview) -> None:
        """Reject an already rejected memory raises error."""
        w = review.write(content={"a": 1}, source="test")
        review.reject(w.memory_id)
        with pytest.raises(InvalidStatusTransitionError):
            review.reject(w.memory_id)

    def test_approve_rejected(self, review: MemoryReview) -> None:
        """Approve a rejected memory raises error."""
        w = review.write(content={"a": 1}, source="test")
        review.reject(w.memory_id)
        with pytest.raises(InvalidStatusTransitionError):
            review.approve(w.memory_id)

    def test_reject_approved(self, review: MemoryReview) -> None:
        """Reject an approved memory raises error."""
        w = review.write(content={"a": 1}, source="test")
        review.approve(w.memory_id)
        with pytest.raises(InvalidStatusTransitionError):
            review.reject(w.memory_id)

    def test_delete_deleted(self, review: MemoryReview) -> None:
        """Delete a deleted memory raises DeleteControlError."""
        w = review.write(content={"a": 1}, source="test")
        review.delete(w.memory_id)
        with pytest.raises(DeleteControlError):
            review.delete(w.memory_id)


# ---------------------------------------------------------------------------
# Event / history tests
# ---------------------------------------------------------------------------


class TestEvents:
    def test_events_recorded(self, review: MemoryReview) -> None:
        """Review actions are recorded as events."""
        w = review.write(content={"a": 1}, source="test")
        review.approve(w.memory_id, reason="good", actor_id="alice")
        review.flag(w.memory_id, reason="concern", actor_id="bob")

        events = review.events(w.memory_id)
        assert len(events) == 3  # write, approve, flag

        assert events[0].action == "write"
        assert events[0].new_status == "pending"

        assert events[1].action == "approve"
        assert events[1].previous_status == "pending"
        assert events[1].new_status == "approved"
        assert events[1].reason == "good"
        assert events[1].actor_id == "alice"

        assert events[2].action == "flag"
        assert events[2].previous_status == "approved"
        assert events[2].new_status == "flagged"
        assert events[2].reason == "concern"
        assert events[2].actor_id == "bob"

    def test_all_events(self, review: MemoryReview) -> None:
        """All events are returned in order."""
        w1 = review.write(content={"a": 1}, source="s1")
        w2 = review.write(content={"b": 2}, source="s2")
        review.approve(w1.memory_id)
        review.reject(w2.memory_id)

        all_events = review.all_events()
        assert len(all_events) == 4  # 2 writes + 2 actions

    def test_events_empty(self, review: MemoryReview) -> None:
        """Events for nonexistent memory returns empty list."""
        assert review.events("nonexistent") == []


# ---------------------------------------------------------------------------
# Summary tests
# ---------------------------------------------------------------------------


class TestSummary:
    def test_summary_empty(self, review: MemoryReview) -> None:
        """Summary on empty database."""
        s = review.summary()
        assert s["total_memories"] == 0
        assert s["total_events"] == 0
        assert s["by_status"] == {}
        assert s["by_scope"] == {}
        assert s["by_source"] == {}

    def test_summary_with_data(self, review: MemoryReview) -> None:
        """Summary with multiple entries."""
        w1 = review.write(content={"a": 1}, source="src1", scope="global")
        w2 = review.write(content={"b": 2}, source="src2", scope="intent")
        review.approve(w1.memory_id)
        review.reject(w2.memory_id)

        s = review.summary()
        assert s["total_memories"] == 2
        assert s["total_events"] == 4  # 2 writes + 2 actions
        assert s["by_status"].get("approved") == 1
        assert s["by_status"].get("rejected") == 1
        assert s["by_scope"].get("global") == 1
        assert s["by_scope"].get("intent") == 1
        assert s["by_source"].get("src1") == 1
        assert s["by_source"].get("src2") == 1


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_large_content(self, review: MemoryReview) -> None:
        """Write and retrieve large content."""
        large_content = {"data": "x" * 10000}
        w = review.write(content=large_content, source="large")
        fetched = review.get(w.memory_id)
        assert fetched is not None
        assert len(fetched.content["data"]) == 10000

    def test_special_chars_in_source(self, review: MemoryReview) -> None:
        """Source with special characters."""
        w = review.write(
            content={"a": 1},
            source="source_with_@#$%_chars",
        )
        assert w.source == "source_with_@#$%_chars"

    def test_unicode_content(self, review: MemoryReview) -> None:
        """Content with unicode characters."""
        content = {"message": "Hello, 世界! 🌍"}
        w = review.write(content=content, source="unicode")
        fetched = review.get(w.memory_id)
        assert fetched is not None
        assert fetched.content["message"] == "Hello, 世界! 🌍"

    def test_multiple_writes_same_source(self, review: MemoryReview) -> None:
        """Multiple writes from the same source."""
        for i in range(5):
            review.write(content={"i": i}, source="same_source")
        entries = review.list(source="same_source")
        assert len(entries) == 5

    def test_confidence_precision(self, review: MemoryReview) -> None:
        """Confidence with high precision."""
        w = review.write(content={"a": 1}, source="test", confidence=0.123456789)
        fetched = review.get(w.memory_id)
        assert fetched is not None
        assert fetched.confidence == 0.123456789

    def test_scope_case_sensitivity(self, review: MemoryReview) -> None:
        """Scope is case-sensitive."""
        with pytest.raises(InvalidScopeError):
            review.write(content={"a": 1}, source="test", scope="GLOBAL")

    def test_delete_with_metadata(self, review: MemoryReview) -> None:
        """Delete with metadata records it in the event."""
        w = review.write(content={"a": 1}, source="test")
        meta = {"policy": "retention_expired", "expired_at": "2024-01-01"}
        review.delete(w.memory_id, reason="expired", metadata=meta)
        events = review.events(w.memory_id)
        delete_event = [e for e in events if e.action == "delete"]
        assert len(delete_event) == 1
        assert delete_event[0].metadata == meta

    def test_concurrent_writes(self, review: MemoryReview) -> None:
        """Multiple writes in sequence are all recorded."""
        ids = []
        for i in range(10):
            w = review.write(content={"i": i}, source="concurrent")
            ids.append(w.memory_id)
        assert len(set(ids)) == 10  # all unique
        assert review.count() == 10


# ---------------------------------------------------------------------------
# Serialization / round-trip tests
# ---------------------------------------------------------------------------


class TestSerialization:
    def test_write_round_trip(self, review: MemoryReview) -> None:
        """Write and retrieve preserves all fields."""
        content = {"list": [1, 2, 3], "nested": {"key": "val"}}
        meta = {"version": 1, "tags": ["test"]}
        w = review.write(
            content=content,
            source="round_trip",
            confidence=0.75,
            scope="agent",
            metadata=meta,
        )
        fetched = review.get(w.memory_id)
        assert fetched is not None
        assert fetched.content == content
        assert fetched.source == "round_trip"
        assert fetched.confidence == 0.75
        assert fetched.scope == "agent"
        assert fetched.metadata == meta
        assert fetched.status == "pending"

    def test_review_round_trip(self, review: MemoryReview) -> None:
        """Full review lifecycle round-trip."""
        w = review.write(content={"a": 1}, source="lifecycle")
        assert w.status == "pending"

        w = review.approve(w.memory_id, reason="ok")
        assert w.status == "approved"

        w = review.flag(w.memory_id, reason="issue")
        assert w.status == "flagged"

        w = review.reject(w.memory_id, reason="bad")
        assert w.status == "rejected"

        w = review.restore(w.memory_id, reason="retry")
        assert w.status == "pending"

        w = review.delete(w.memory_id, reason="cleanup")
        assert w.status == "deleted"

        # Verify event trail
        events = review.events(w.memory_id)
        assert len(events) == 6
        actions = [e.action for e in events]
        assert actions == ["write", "approve", "flag", "reject", "restore", "delete"]
