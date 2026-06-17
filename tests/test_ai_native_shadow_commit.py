"""
Tests for the shadow commit module.

Covers:
- Creating shadow commit records with valid and invalid inputs.
- Status transitions (start_shadow_execution, verify_shadow, commit, reject, fail, retry).
- Invalid transitions (e.g., committing from pending).
- Policy enforcement: require_shadow_for_risky_action.
- Serialization round-trip for records and events.
- Edge cases: empty inputs, unknown action kinds, missing records.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Generator, Optional

import pytest

from agent_environment_lab.ai_native.shadow_commit import (
    RISKY_ACTION_KINDS,
    VALID_SHADOW_COMMIT_STATUSES,
    InvalidStatusTransitionError,
    RiskyActionNotShadowedError,
    ShadowCommitError,
    ShadowCommitEvent,
    ShadowCommitManager,
    ShadowCommitNotFoundError,
    ShadowCommitRecord,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> Generator[str, None, None]:
    """Create a temporary database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def manager(db_path: str) -> ShadowCommitManager:
    """Create a ShadowCommitManager with a temporary database."""
    mgr = ShadowCommitManager(db_path=db_path)
    yield mgr
    mgr.close()


@pytest.fixture
def sample_intent_id() -> str:
    return f"intent-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def sample_branch_id() -> str:
    return f"branch-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def sample_destination() -> str:
    return f"/tmp/dest-{uuid.uuid4().hex[:8]}"


# ---------------------------------------------------------------------------
# Tests: Constants
# ---------------------------------------------------------------------------


class TestConstants:
    """Test module-level constants."""

    def test_risky_action_kinds(self) -> None:
        """RISKY_ACTION_KINDS should contain all expected kinds."""
        assert "authority" in RISKY_ACTION_KINDS
        assert "money" in RISKY_ACTION_KINDS
        assert "side_effect" in RISKY_ACTION_KINDS
        assert "memory_write" in RISKY_ACTION_KINDS
        assert "cross_peer" in RISKY_ACTION_KINDS
        assert len(RISKY_ACTION_KINDS) == 5

    def test_valid_shadow_commit_statuses(self) -> None:
        """VALID_SHADOW_COMMIT_STATUSES should contain all expected statuses."""
        assert "pending" in VALID_SHADOW_COMMIT_STATUSES
        assert "shadow_executing" in VALID_SHADOW_COMMIT_STATUSES
        assert "shadow_verified" in VALID_SHADOW_COMMIT_STATUSES
        assert "committed" in VALID_SHADOW_COMMIT_STATUSES
        assert "rejected" in VALID_SHADOW_COMMIT_STATUSES
        assert "failed" in VALID_SHADOW_COMMIT_STATUSES
        assert len(VALID_SHADOW_COMMIT_STATUSES) == 6


# ---------------------------------------------------------------------------
# Tests: ShadowCommitRecord and ShadowCommitEvent
# ---------------------------------------------------------------------------


class TestDataclasses:
    """Test dataclass creation and defaults."""

    def test_shadow_commit_record_defaults(self) -> None:
        """Should create a record with default values."""
        record = ShadowCommitRecord(
            record_id="rec-1",
            intent_id="intent-1",
            action_kind="authority",
            action_description="Grant capability",
            branch_id="branch-1",
            destination="/tmp/dest",
        )
        assert record.record_id == "rec-1"
        assert record.intent_id == "intent-1"
        assert record.action_kind == "authority"
        assert record.action_description == "Grant capability"
        assert record.branch_id == "branch-1"
        assert record.destination == "/tmp/dest"
        assert record.status == "pending"
        assert record.verifier_results == {}
        assert record.constraint_decisions == []
        assert record.metadata == {}
        assert record.created_at == ""
        assert record.updated_at == ""

    def test_shadow_commit_event_defaults(self) -> None:
        """Should create an event with default values."""
        event = ShadowCommitEvent(
            event_id="evt-1",
            record_id="rec-1",
            from_status="pending",
            to_status="shadow_executing",
        )
        assert event.event_id == "evt-1"
        assert event.record_id == "rec-1"
        assert event.from_status == "pending"
        assert event.to_status == "shadow_executing"
        assert event.reason == ""
        assert event.timestamp == ""
        assert event.metadata == {}


# ---------------------------------------------------------------------------
# Tests: CRUD
# ---------------------------------------------------------------------------


class TestCRUD:
    """Test create, get, require, list operations."""

    def test_create(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should create a shadow commit record."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant admin capability",
            branch_id=sample_branch_id,
            destination=sample_destination,
            metadata={"source": "test"},
        )
        assert record.record_id
        assert record.intent_id == sample_intent_id
        assert record.action_kind == "authority"
        assert record.action_description == "Grant admin capability"
        assert record.branch_id == sample_branch_id
        assert record.destination == sample_destination
        assert record.status == "pending"
        assert record.metadata == {"source": "test"}
        assert record.created_at
        assert record.updated_at

    def test_create_all_risky_kinds(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should create records for all risky action kinds."""
        for kind in RISKY_ACTION_KINDS:
            record = manager.create(
                intent_id=sample_intent_id,
                action_kind=kind,
                action_description=f"Test {kind}",
                branch_id=sample_branch_id,
                destination=sample_destination,
            )
            assert record.action_kind == kind
            assert record.status == "pending"

    def test_create_invalid_action_kind(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should raise ValueError for invalid action kind."""
        with pytest.raises(ValueError, match="Invalid action_kind"):
            manager.create(
                intent_id=sample_intent_id,
                action_kind="invalid_kind",
                action_description="Test",
                branch_id=sample_branch_id,
                destination=sample_destination,
            )

    def test_create_empty_intent_id(self, manager: ShadowCommitManager, sample_branch_id: str, sample_destination: str) -> None:
        """Should raise ValueError for empty intent_id."""
        with pytest.raises(ValueError, match="intent_id must be non-empty"):
            manager.create(
                intent_id="",
                action_kind="authority",
                action_description="Test",
                branch_id=sample_branch_id,
                destination=sample_destination,
            )

    def test_create_empty_branch_id(self, manager: ShadowCommitManager, sample_intent_id: str, sample_destination: str) -> None:
        """Should raise ValueError for empty branch_id."""
        with pytest.raises(ValueError, match="branch_id must be non-empty"):
            manager.create(
                intent_id=sample_intent_id,
                action_kind="authority",
                action_description="Test",
                branch_id="",
                destination=sample_destination,
            )

    def test_create_empty_destination(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str) -> None:
        """Should raise ValueError for empty destination."""
        with pytest.raises(ValueError, match="destination must be non-empty"):
            manager.create(
                intent_id=sample_intent_id,
                action_kind="authority",
                action_description="Test",
                branch_id=sample_branch_id,
                destination="",
            )

    def test_get_existing(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should retrieve an existing record."""
        created = manager.create(
            intent_id=sample_intent_id,
            action_kind="money",
            action_description="Transfer credits",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        fetched = manager.get(created.record_id)
        assert fetched is not None
        assert fetched.record_id == created.record_id
        assert fetched.intent_id == sample_intent_id
        assert fetched.action_kind == "money"

    def test_get_nonexistent(self, manager: ShadowCommitManager) -> None:
        """Should return None for nonexistent record."""
        assert manager.get("nonexistent") is None

    def test_require_existing(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should return an existing record."""
        created = manager.create(
            intent_id=sample_intent_id,
            action_kind="side_effect",
            action_description="Write file",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        fetched = manager.require(created.record_id)
        assert fetched.record_id == created.record_id

    def test_require_nonexistent(self, manager: ShadowCommitManager) -> None:
        """Should raise ShadowCommitNotFoundError for nonexistent record."""
        with pytest.raises(ShadowCommitNotFoundError):
            manager.require("nonexistent")

    def test_list_all(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should list all records."""
        manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.create(
            intent_id=sample_intent_id,
            action_kind="money",
            action_description="Transfer",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        records = manager.list()
        assert len(records) == 2

    def test_list_by_intent(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should filter by intent_id."""
        other_intent = f"intent-{uuid.uuid4().hex[:8]}"
        manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.create(
            intent_id=other_intent,
            action_kind="money",
            action_description="Transfer",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        records = manager.list(intent_id=sample_intent_id)
        assert len(records) == 1
        assert records[0].intent_id == sample_intent_id

    def test_list_by_status(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should filter by status."""
        manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        records = manager.list(status="pending")
        assert len(records) == 1
        assert records[0].status == "pending"

    def test_list_by_action_kind(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should filter by action_kind."""
        manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.create(
            intent_id=sample_intent_id,
            action_kind="money",
            action_description="Transfer",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        records = manager.list(action_kind="authority")
        assert len(records) == 1
        assert records[0].action_kind == "authority"


# ---------------------------------------------------------------------------
# Tests: Status transitions
# ---------------------------------------------------------------------------


class TestStatusTransitions:
    """Test status transition methods."""

    def test_start_shadow_execution(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should transition from pending to shadow_executing."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        updated = manager.start_shadow_execution(record.record_id)
        assert updated.status == "shadow_executing"

    def test_start_shadow_execution_from_non_pending(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should raise InvalidStatusTransitionError if not pending."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.start_shadow_execution(record.record_id)

    def test_verify_shadow_success(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should transition to shadow_verified when all checks pass."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        updated = manager.verify_shadow(
            record.record_id,
            verifier_results={"verifier_1": True, "verifier_2": True},
            constraint_decisions=[
                {"rule_id": "rule_1", "allowed": True},
                {"rule_id": "rule_2", "allowed": True},
            ],
        )
        assert updated.status == "shadow_verified"
        assert updated.verifier_results == {"verifier_1": True, "verifier_2": True}
        assert len(updated.constraint_decisions) == 2

    def test_verify_shadow_failure_verifier(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should reject when a verifier fails."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        updated = manager.verify_shadow(
            record.record_id,
            verifier_results={"verifier_1": False},
        )
        assert updated.status == "rejected"
        assert updated.verifier_results == {"verifier_1": False}

    def test_verify_shadow_failure_constraint(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should reject when a constraint denies."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        updated = manager.verify_shadow(
            record.record_id,
            verifier_results={"verifier_1": True},
            constraint_decisions=[
                {"rule_id": "rule_1", "allowed": False, "reason": "Budget exceeded"},
            ],
        )
        assert updated.status == "rejected"
        assert updated.constraint_decisions[0]["allowed"] is False

    def test_verify_shadow_from_non_executing(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should raise InvalidStatusTransitionError if not shadow_executing."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        with pytest.raises(InvalidStatusTransitionError):
            manager.verify_shadow(record.record_id)

    def test_commit_success(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should transition from shadow_verified to committed."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        manager.verify_shadow(
            record.record_id,
            verifier_results={"v1": True},
        )
        updated = manager.commit(record.record_id)
        assert updated.status == "committed"

    def test_commit_from_non_verified(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should raise InvalidStatusTransitionError if not shadow_verified."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        with pytest.raises(InvalidStatusTransitionError):
            manager.commit(record.record_id)

    def test_reject_from_pending(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should reject from pending."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        updated = manager.reject(record.record_id, reason="Policy violation")
        assert updated.status == "rejected"

    def test_reject_from_shadow_executing(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should reject from shadow_executing."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        updated = manager.reject(record.record_id, reason="Manual rejection")
        assert updated.status == "rejected"

    def test_reject_from_committed_raises(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should raise InvalidStatusTransitionError when rejecting from committed."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        manager.verify_shadow(record.record_id, verifier_results={"v1": True})
        manager.commit(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.reject(record.record_id)

    def test_fail_from_shadow_executing(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should fail from shadow_executing."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        updated = manager.fail(record.record_id, reason="Execution error")
        assert updated.status == "failed"

    def test_fail_from_pending_raises(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should raise InvalidStatusTransitionError when failing from pending."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        with pytest.raises(InvalidStatusTransitionError):
            manager.fail(record.record_id)

    def test_retry_from_failed(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should retry from failed to shadow_executing."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        manager.fail(record.record_id)
        updated = manager.retry(record.record_id, reason="Retrying after fix")
        assert updated.status == "shadow_executing"

    def test_retry_from_pending_raises(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should raise InvalidStatusTransitionError when retrying from pending."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        with pytest.raises(InvalidStatusTransitionError):
            manager.retry(record.record_id)


# ---------------------------------------------------------------------------
# Tests: Event recording
# ---------------------------------------------------------------------------


class TestEvents:
    """Test that events are recorded for status transitions."""

    def test_creation_creates_event(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should create an event on record creation."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        events = manager.events(record.record_id)
        assert len(events) == 1
        assert events[0].from_status == ""
        assert events[0].to_status == "pending"
        assert events[0].reason == "shadow commit created"

    def test_transition_creates_event(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should create an event on each transition."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        events = manager.events(record.record_id)
        assert len(events) == 2
        assert events[1].from_status == "pending"
        assert events[1].to_status == "shadow_executing"

    def test_full_lifecycle_events(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should record events for a full lifecycle."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        manager.verify_shadow(record.record_id, verifier_results={"v1": True})
        manager.commit(record.record_id)
        events = manager.events(record.record_id)
        assert len(events) == 4
        expected = [
            ("", "pending"),
            ("pending", "shadow_executing"),
            ("shadow_executing", "shadow_verified"),
            ("shadow_verified", "committed"),
        ]
        for event, (from_s, to_s) in zip(events, expected):
            assert event.from_status == from_s
            assert event.to_status == to_s

    def test_all_events(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should return all events across records."""
        r1 = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        r2 = manager.create(
            intent_id=sample_intent_id,
            action_kind="money",
            action_description="Transfer",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(r1.record_id)
        all_events = manager.all_events()
        assert len(all_events) == 3  # 2 creations + 1 start


# ---------------------------------------------------------------------------
# Tests: Policy enforcement
# ---------------------------------------------------------------------------


class TestPolicyEnforcement:
    """Test require_shadow_for_risky_action."""

    def test_require_shadow_for_risky_action(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should create and start shadow execution for a risky action."""
        record = manager.require_shadow_for_risky_action(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant admin capability",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        assert record.status == "shadow_executing"
        assert record.action_kind == "authority"
        assert record.intent_id == sample_intent_id

    def test_require_shadow_for_all_risky_kinds(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should work for all risky action kinds."""
        for kind in RISKY_ACTION_KINDS:
            record = manager.require_shadow_for_risky_action(
                intent_id=sample_intent_id,
                action_kind=kind,
                action_description=f"Test {kind}",
                branch_id=sample_branch_id,
                destination=sample_destination,
            )
            assert record.status == "shadow_executing"
            assert record.action_kind == kind

    def test_require_shadow_invalid_kind(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should raise ValueError for invalid action kind."""
        with pytest.raises(ValueError, match="Invalid action_kind"):
            manager.require_shadow_for_risky_action(
                intent_id=sample_intent_id,
                action_kind="invalid",
                action_description="Test",
                branch_id=sample_branch_id,
                destination=sample_destination,
            )


# ---------------------------------------------------------------------------
# Tests: Serialization
# ---------------------------------------------------------------------------


class TestSerialization:
    """Test JSON serialization round-trip."""

    def test_record_serialization(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should serialize and deserialize a record via JSON."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
            metadata={"key": "value"},
        )
        data = {
            "record_id": record.record_id,
            "intent_id": record.intent_id,
            "action_kind": record.action_kind,
            "action_description": record.action_description,
            "branch_id": record.branch_id,
            "destination": record.destination,
            "status": record.status,
            "verifier_results": record.verifier_results,
            "constraint_decisions": record.constraint_decisions,
            "metadata": record.metadata,
            "created_at": record.created_at,
            "updated_at": record.updated_at,
        }
        json_str = json.dumps(data, sort_keys=True)
        restored = json.loads(json_str)
        assert restored["record_id"] == record.record_id
        assert restored["intent_id"] == sample_intent_id
        assert restored["action_kind"] == "authority"
        assert restored["status"] == "pending"
        assert restored["metadata"] == {"key": "value"}

    def test_event_serialization(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should serialize and deserialize an event via JSON."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        events = manager.events(record.record_id)
        event = events[1]  # the start event
        data = {
            "event_id": event.event_id,
            "record_id": event.record_id,
            "from_status": event.from_status,
            "to_status": event.to_status,
            "reason": event.reason,
            "timestamp": event.timestamp,
            "metadata": event.metadata,
        }
        json_str = json.dumps(data, sort_keys=True)
        restored = json.loads(json_str)
        assert restored["event_id"] == event.event_id
        assert restored["from_status"] == "pending"
        assert restored["to_status"] == "shadow_executing"


# ---------------------------------------------------------------------------
# Tests: Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    """Test edge cases and failure modes."""

    def test_missing_record_operations(self, manager: ShadowCommitManager) -> None:
        """All operations on missing records should raise ShadowCommitNotFoundError."""
        with pytest.raises(ShadowCommitNotFoundError):
            manager.start_shadow_execution("nonexistent")
        with pytest.raises(ShadowCommitNotFoundError):
            manager.verify_shadow("nonexistent")
        with pytest.raises(ShadowCommitNotFoundError):
            manager.commit("nonexistent")
        with pytest.raises(ShadowCommitNotFoundError):
            manager.reject("nonexistent")
        with pytest.raises(ShadowCommitNotFoundError):
            manager.fail("nonexistent")
        with pytest.raises(ShadowCommitNotFoundError):
            manager.retry("nonexistent")

    def test_close_and_reopen(self, db_path: str, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should persist data across close and reopen."""
        mgr1 = ShadowCommitManager(db_path=db_path)
        record = mgr1.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        mgr1.start_shadow_execution(record.record_id)
        mgr1.verify_shadow(record.record_id, verifier_results={"v1": True})
        mgr1.commit(record.record_id)
        mgr1.close()

        mgr2 = ShadowCommitManager(db_path=db_path)
        fetched = mgr2.get(record.record_id)
        assert fetched is not None
        assert fetched.status == "committed"
        assert fetched.intent_id == sample_intent_id
        assert fetched.action_kind == "authority"
        events = mgr2.events(record.record_id)
        assert len(events) == 4
        mgr2.close()

    def test_concurrent_access(self, db_path: str, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Should handle concurrent access safely."""
        import threading

        mgr = ShadowCommitManager(db_path=db_path)
        errors: list[Exception] = []
        lock = threading.Lock()

        def worker(worker_id: int) -> None:
            try:
                kind = list(RISKY_ACTION_KINDS)[worker_id % len(RISKY_ACTION_KINDS)]
                record = mgr.create(
                    intent_id=sample_intent_id,
                    action_kind=kind,
                    action_description=f"Worker {worker_id}",
                    branch_id=f"{sample_branch_id}-{worker_id}",
                    destination=f"{sample_destination}-{worker_id}",
                )
                mgr.start_shadow_execution(record.record_id)
                mgr.verify_shadow(record.record_id, verifier_results={"v1": True})
                mgr.commit(record.record_id)
            except Exception as e:
                with lock:
                    errors.append(e)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert len(errors) == 0
        records = mgr.list()
        assert len(records) == 10
        assert all(r.status == "committed" for r in records)
        mgr.close()

    def test_denial_failure_invalid_transitions(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Test that invalid transitions fail closed."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )

        # Cannot commit from pending
        with pytest.raises(InvalidStatusTransitionError):
            manager.commit(record.record_id)

        # Cannot verify from pending
        with pytest.raises(InvalidStatusTransitionError):
            manager.verify_shadow(record.record_id)

        # Cannot fail from pending
        with pytest.raises(InvalidStatusTransitionError):
            manager.fail(record.record_id)

        # Cannot retry from pending
        with pytest.raises(InvalidStatusTransitionError):
            manager.retry(record.record_id)

    def test_denial_failure_committed_is_terminal(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Test that committed is a terminal state."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.start_shadow_execution(record.record_id)
        manager.verify_shadow(record.record_id, verifier_results={"v1": True})
        manager.commit(record.record_id)

        # No transitions allowed from committed
        with pytest.raises(InvalidStatusTransitionError):
            manager.start_shadow_execution(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.verify_shadow(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.commit(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.fail(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.retry(record.record_id)

    def test_denial_failure_rejected_is_terminal(self, manager: ShadowCommitManager, sample_intent_id: str, sample_branch_id: str, sample_destination: str) -> None:
        """Test that rejected is a terminal state."""
        record = manager.create(
            intent_id=sample_intent_id,
            action_kind="authority",
            action_description="Grant",
            branch_id=sample_branch_id,
            destination=sample_destination,
        )
        manager.reject(record.record_id)

        # No transitions allowed from rejected
        with pytest.raises(InvalidStatusTransitionError):
            manager.start_shadow_execution(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.verify_shadow(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.commit(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.fail(record.record_id)
        with pytest.raises(InvalidStatusTransitionError):
            manager.retry(record.record_id)
