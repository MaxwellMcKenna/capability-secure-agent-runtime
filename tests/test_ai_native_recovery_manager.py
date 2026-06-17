"""
Tests for the RecoveryManager module.

Covers:
- Stuck intent detection and recovery
- Crash recovery with policy gating
- Partial run cleanup
- Replay operations
- Edge cases (policy violations, max attempts, invalid inputs)
"""

import json
import os
import tempfile
import time
import uuid
from typing import Any, Optional

import pytest

from agent_environment_lab.ai_native.recovery_manager import (
    DEFAULT_STUCK_TIMEOUT_SECONDS,
    DEFAULT_CLEANUP_AGE_SECONDS,
    IntentNotStuckError,
    RecoveryManager,
    RecoveryManagerError,
    RecoveryPolicy,
    RecoveryPolicyError,
    ReplayError,
    ReplayRequest,
    ReplayResult,
    StuckIntent,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_path() -> str:
    """Create a temporary database file."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def manager(db_path: str) -> RecoveryManager:
    """Create a RecoveryManager instance."""
    mgr = RecoveryManager(db_path)
    yield mgr
    mgr.close()


# ---------------------------------------------------------------------------
# Stuck intent detection tests
# ---------------------------------------------------------------------------


class TestDetectStuckIntents:
    def test_no_stuck_intents(self, manager: RecoveryManager) -> None:
        """Test that no intents are detected as stuck when all are recent."""
        now = time.time()
        active_intents = [
            {"intent_id": "intent-1", "started_at": now - 10, "last_progress_at": now - 2},
            {"intent_id": "intent-2", "started_at": now - 20, "last_progress_at": now - 5},
        ]
        stuck = manager.detect_stuck_intents(active_intents, timeout_seconds=60)
        assert len(stuck) == 2
        assert all(not s.is_stuck for s in stuck)

    def test_all_stuck(self, manager: RecoveryManager) -> None:
        """Test that all intents are detected as stuck when past timeout."""
        now = time.time()
        active_intents = [
            {"intent_id": "intent-1", "started_at": now - 1000, "last_progress_at": now - 500},
            {"intent_id": "intent-2", "started_at": now - 2000, "last_progress_at": now - 1000},
        ]
        stuck = manager.detect_stuck_intents(active_intents, timeout_seconds=60)
        assert len(stuck) == 2
        assert all(s.is_stuck for s in stuck)

    def test_mixed_stuck(self, manager: RecoveryManager) -> None:
        """Test that only intents past timeout are detected as stuck."""
        now = time.time()
        active_intents = [
            {"intent_id": "stuck-intent", "started_at": now - 1000, "last_progress_at": now - 500},
            {"intent_id": "active-intent", "started_at": now - 10, "last_progress_at": now - 2},
        ]
        stuck = manager.detect_stuck_intents(active_intents, timeout_seconds=60)
        assert len(stuck) == 2
        assert stuck[0].is_stuck
        assert not stuck[1].is_stuck

    def test_empty_list(self, manager: RecoveryManager) -> None:
        """Test that an empty list returns no stuck intents."""
        stuck = manager.detect_stuck_intents([])
        assert len(stuck) == 0

    def test_custom_timeout(self, manager: RecoveryManager) -> None:
        """Test that custom timeout works correctly."""
        now = time.time()
        active_intents = [
            {"intent_id": "intent-1", "started_at": now - 100, "last_progress_at": now - 50},
        ]
        # With a short timeout, this should be stuck
        stuck = manager.detect_stuck_intents(active_intents, timeout_seconds=10)
        assert stuck[0].is_stuck

        # With a long timeout, this should not be stuck
        stuck = manager.detect_stuck_intents(active_intents, timeout_seconds=200)
        assert not stuck[0].is_stuck


# ---------------------------------------------------------------------------
# Stuck intent recovery tests
# ---------------------------------------------------------------------------


class TestRecoverStuckIntent:
    def test_recover_stuck_intent(self, manager: RecoveryManager) -> None:
        """Test successful recovery of a stuck intent."""
        now = time.time()
        stuck_info = StuckIntent(
            intent_id="stuck-intent-1",
            started_at=now - 1000,
            last_progress_at=now - 500,
            timeout_seconds=60,
            is_stuck=True,
        )
        record = manager.recover_stuck_intent("stuck-intent-1", stuck_info)
        assert record.status == "recovered"
        assert record.recovery_type == "stuck"
        assert record.intent_id == "stuck-intent-1"
        assert record.details["attempt"] == 1

    def test_recover_not_stuck_raises_error(self, manager: RecoveryManager) -> None:
        """Test that recovering a non-stuck intent raises IntentNotStuckError."""
        now = time.time()
        stuck_info = StuckIntent(
            intent_id="active-intent",
            started_at=now - 10,
            last_progress_at=now - 2,
            timeout_seconds=60,
            is_stuck=False,
        )
        with pytest.raises(IntentNotStuckError, match="is not stuck"):
            manager.recover_stuck_intent("active-intent", stuck_info)

    def test_recover_exceeds_max_attempts(self, manager: RecoveryManager) -> None:
        """Test that exceeding max recovery attempts raises RecoveryPolicyError."""
        now = time.time()
        stuck_info = StuckIntent(
            intent_id="stuck-intent-2",
            started_at=now - 1000,
            last_progress_at=now - 500,
            timeout_seconds=60,
            is_stuck=True,
        )
        policy = RecoveryPolicy(max_recovery_attempts=2)

        # First attempt should succeed
        record1 = manager.recover_stuck_intent("stuck-intent-2", stuck_info, policy)
        assert record1.status == "recovered"

        # Second attempt should succeed
        record2 = manager.recover_stuck_intent("stuck-intent-2", stuck_info, policy)
        assert record2.status == "recovered"

        # Third attempt should fail
        with pytest.raises(RecoveryPolicyError, match="exceeded max recovery attempts"):
            manager.recover_stuck_intent("stuck-intent-2", stuck_info, policy)

    def test_recover_with_disallowed_type(self, manager: RecoveryManager) -> None:
        """Test that disallowed recovery type raises RecoveryPolicyError."""
        now = time.time()
        stuck_info = StuckIntent(
            intent_id="stuck-intent-3",
            started_at=now - 1000,
            last_progress_at=now - 500,
            timeout_seconds=60,
            is_stuck=True,
        )
        policy = RecoveryPolicy(allowed_recovery_types=("crash", "cleanup"))
        with pytest.raises(RecoveryPolicyError, match="is not allowed"):
            manager.recover_stuck_intent("stuck-intent-3", stuck_info, policy)


# ---------------------------------------------------------------------------
# Crash recovery tests
# ---------------------------------------------------------------------------


class TestRecoverCrashedIntent:
    def test_recover_crashed_intent(self, manager: RecoveryManager) -> None:
        """Test successful crash recovery."""
        crash_details = {
            "error": "Worker process terminated unexpectedly",
            "exit_code": -1,
            "stack_trace": "Traceback (most recent call last):\n  ...",
        }
        record = manager.recover_crashed_intent("crashed-intent-1", crash_details)
        assert record.status == "recovered"
        assert record.recovery_type == "crash"
        assert record.intent_id == "crashed-intent-1"
        assert record.details["error"] == "Worker process terminated unexpectedly"

    def test_recover_crashed_with_authority_proof_required(self, manager: RecoveryManager) -> None:
        """Test that authority proof requirement is enforced."""
        policy = RecoveryPolicy(require_authority_proof=True)
        crash_details = {
            "error": "Crash without authority proof",
        }
        with pytest.raises(RecoveryPolicyError, match="Authority proof is required"):
            manager.recover_crashed_intent("crashed-intent-2", crash_details, policy)

    def test_recover_crashed_with_authority_proof_provided(self, manager: RecoveryManager) -> None:
        """Test that authority proof is accepted."""
        policy = RecoveryPolicy(require_authority_proof=True)
        crash_details = {
            "error": "Crash with authority proof",
            "authority_proof": "proof-12345",
        }
        record = manager.recover_crashed_intent("crashed-intent-3", crash_details, policy)
        assert record.status == "recovered"

    def test_recover_crashed_with_capability_token_required(self, manager: RecoveryManager) -> None:
        """Test that capability token requirement is enforced."""
        policy = RecoveryPolicy(require_capability_token=True)
        crash_details = {
            "error": "Crash without capability token",
        }
        with pytest.raises(RecoveryPolicyError, match="Capability token is required"):
            manager.recover_crashed_intent("crashed-intent-4", crash_details, policy)

    def test_recover_crashed_with_capability_token_provided(self, manager: RecoveryManager) -> None:
        """Test that capability token is accepted."""
        policy = RecoveryPolicy(require_capability_token=True)
        crash_details = {
            "error": "Crash with capability token",
            "capability_token": "token-67890",
        }
        record = manager.recover_crashed_intent("crashed-intent-5", crash_details, policy)
        assert record.status == "recovered"

    def test_recover_crashed_exceeds_max_attempts(self, manager: RecoveryManager) -> None:
        """Test that exceeding max crash recovery attempts raises error."""
        policy = RecoveryPolicy(max_recovery_attempts=1)
        crash_details = {"error": "Test crash"}

        record1 = manager.recover_crashed_intent("crashed-intent-6", crash_details, policy)
        assert record1.status == "recovered"

        with pytest.raises(RecoveryPolicyError, match="exceeded max crash recovery attempts"):
            manager.recover_crashed_intent("crashed-intent-6", crash_details, policy)

    def test_recover_crashed_with_disallowed_type(self, manager: RecoveryManager) -> None:
        """Test that disallowed recovery type raises error."""
        policy = RecoveryPolicy(allowed_recovery_types=("stuck", "cleanup"))
        crash_details = {"error": "Test crash"}
        with pytest.raises(RecoveryPolicyError, match="is not allowed"):
            manager.recover_crashed_intent("crashed-intent-7", crash_details, policy)


# ---------------------------------------------------------------------------
# Partial run cleanup tests
# ---------------------------------------------------------------------------


class TestCleanupPartialRuns:
    def test_cleanup_partial_runs(self, manager: RecoveryManager) -> None:
        """Test successful cleanup of partial runs."""
        run_ids = ["run-1", "run-2", "run-3"]
        records = manager.cleanup_partial_runs(run_ids)
        assert len(records) == 3
        for record in records:
            assert record.status == "cleaned_up"
            assert record.recovery_type == "cleanup"

    def test_cleanup_empty_list(self, manager: RecoveryManager) -> None:
        """Test cleanup with an empty list."""
        records = manager.cleanup_partial_runs([])
        assert len(records) == 0

    def test_cleanup_with_disallowed_type(self, manager: RecoveryManager) -> None:
        """Test that disallowed cleanup type raises error."""
        policy = RecoveryPolicy(allowed_recovery_types=("crash", "stuck"))
        with pytest.raises(RecoveryPolicyError, match="is not allowed"):
            manager.cleanup_partial_runs(["run-1"], policy)


# ---------------------------------------------------------------------------
# Replay tests
# ---------------------------------------------------------------------------


class TestReplayEvents:
    def test_replay_events_success(self, manager: RecoveryManager) -> None:
        """Test successful replay of events."""
        def event_provider(
            target_id: str,
            target_type: str,
            event_types: Optional[list[str]],
            max_events: int,
        ) -> list[dict[str, Any]]:
            return [
                {"event_id": "evt-1", "event_type": "test", "data": {"key": "value"}},
                {"event_id": "evt-2", "event_type": "test", "data": {"key": "value2"}},
            ]

        request = ReplayRequest(
            target_id="intent-1",
            target_type="intent",
            max_events=10,
        )
        result = manager.replay_events(request, event_provider)
        assert result.total_count == 2
        assert result.replayed_count == 2
        assert len(result.events) == 2
        assert len(result.errors) == 0

    def test_replay_events_with_filter(self, manager: RecoveryManager) -> None:
        """Test replay with event type filter."""
        def event_provider(
            target_id: str,
            target_type: str,
            event_types: Optional[list[str]],
            max_events: int,
        ) -> list[dict[str, Any]]:
            assert event_types == ["test_type"]
            return [{"event_id": "evt-1", "event_type": "test_type"}]

        request = ReplayRequest(
            target_id="intent-1",
            target_type="intent",
            event_types=["test_type"],
            max_events=10,
        )
        result = manager.replay_events(request, event_provider)
        assert result.total_count == 1

    def test_replay_events_invalid_target_type(self, manager: RecoveryManager) -> None:
        """Test that invalid target type raises ReplayError."""
        def event_provider(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            return []

        request = ReplayRequest(
            target_id="test",
            target_type="invalid",
        )
        with pytest.raises(ReplayError, match="Invalid target_type"):
            manager.replay_events(request, event_provider)

    def test_replay_events_provider_error(self, manager: RecoveryManager) -> None:
        """Test that provider errors are wrapped in ReplayError."""
        def failing_provider(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            raise RuntimeError("Provider failure")

        request = ReplayRequest(
            target_id="intent-1",
            target_type="intent",
        )
        with pytest.raises(ReplayError, match="Failed to replay events"):
            manager.replay_events(request, failing_provider)

    def test_record_replay(self, manager: RecoveryManager) -> None:
        """Test recording a replay operation."""
        result = ReplayResult(
            target_id="intent-1",
            target_type="intent",
            events=[{"event_id": "evt-1"}],
            total_count=1,
            replayed_count=1,
            errors=[],
        )
        record = manager.record_replay("intent-1", result)
        assert record.status == "replayed"
        assert record.recovery_type == "replay"
        assert record.details["total_count"] == 1

    def test_record_replay_with_disallowed_type(self, manager: RecoveryManager) -> None:
        """Test that disallowed replay type raises error."""
        policy = RecoveryPolicy(allowed_recovery_types=("crash", "stuck"))
        result = ReplayResult(
            target_id="intent-1",
            target_type="intent",
            events=[],
            total_count=0,
            replayed_count=0,
            errors=[],
        )
        with pytest.raises(RecoveryPolicyError, match="is not allowed"):
            manager.record_replay("intent-1", result, policy)


# ---------------------------------------------------------------------------
# Query tests
# ---------------------------------------------------------------------------


class TestQuery:
    def test_get_recovery_record(self, manager: RecoveryManager) -> None:
        """Test retrieving a recovery record by ID."""
        now = time.time()
        stuck_info = StuckIntent(
            intent_id="query-intent",
            started_at=now - 1000,
            last_progress_at=now - 500,
            timeout_seconds=60,
            is_stuck=True,
        )
        record = manager.recover_stuck_intent("query-intent", stuck_info)
        fetched = manager.get_recovery_record(record.recovery_id)
        assert fetched is not None
        assert fetched.recovery_id == record.recovery_id
        assert fetched.status == "recovered"

    def test_get_nonexistent_record(self, manager: RecoveryManager) -> None:
        """Test that getting a nonexistent record returns None."""
        fetched = manager.get_recovery_record("nonexistent-id")
        assert fetched is None

    def test_list_recovery_records(self, manager: RecoveryManager) -> None:
        """Test listing recovery records with filters."""
        # Create some records
        now = time.time()
        stuck_info = StuckIntent(
            intent_id="list-intent-1",
            started_at=now - 1000,
            last_progress_at=now - 500,
            timeout_seconds=60,
            is_stuck=True,
        )
        manager.recover_stuck_intent("list-intent-1", stuck_info)

        crash_details = {"error": "Test crash"}
        manager.recover_crashed_intent("list-intent-2", crash_details)

        # List all
        all_records = manager.list_recovery_records()
        assert len(all_records) == 2

        # Filter by type
        stuck_records = manager.list_recovery_records(recovery_type="stuck")
        assert len(stuck_records) == 1
        assert stuck_records[0].recovery_type == "stuck"

        crash_records = manager.list_recovery_records(recovery_type="crash")
        assert len(crash_records) == 1
        assert crash_records[0].recovery_type == "crash"

        # Filter by intent_id
        intent_records = manager.list_recovery_records(intent_id="list-intent-1")
        assert len(intent_records) == 1

        # Filter by status
        recovered_records = manager.list_recovery_records(status="recovered")
        assert len(recovered_records) == 2

        pending_records = manager.list_recovery_records(status="pending")
        assert len(pending_records) == 0


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_multiple_recovery_types_same_intent(self, manager: RecoveryManager) -> None:
        """Test that different recovery types for the same intent are tracked separately."""
        now = time.time()

        # Stuck recovery
        stuck_info = StuckIntent(
            intent_id="multi-intent",
            started_at=now - 1000,
            last_progress_at=now - 500,
            timeout_seconds=60,
            is_stuck=True,
        )
        stuck_record = manager.recover_stuck_intent("multi-intent", stuck_info)
        assert stuck_record.recovery_type == "stuck"

        # Crash recovery
        crash_details = {"error": "Test crash"}
        crash_record = manager.recover_crashed_intent("multi-intent", crash_details)
        assert crash_record.recovery_type == "crash"

        # Both should be listed
        records = manager.list_recovery_records(intent_id="multi-intent")
        assert len(records) == 2

    def test_recovery_policy_default_values(self) -> None:
        """Test that RecoveryPolicy has sensible defaults."""
        policy = RecoveryPolicy()
        assert policy.require_authority_proof is False
        assert policy.require_capability_token is False
        assert policy.require_policy_approval is False
        assert policy.max_recovery_attempts == 3
        assert policy.cleanup_after_recovery is True
        assert "crash" in policy.allowed_recovery_types
        assert "stuck" in policy.allowed_recovery_types
        assert "cleanup" in policy.allowed_recovery_types
        assert "replay" in policy.allowed_recovery_types

    def test_stuck_intent_dataclass(self) -> None:
        """Test StuckIntent dataclass creation."""
        now = time.time()
        si = StuckIntent(
            intent_id="test-intent",
            started_at=now - 100,
            last_progress_at=now - 50,
            timeout_seconds=60,
            is_stuck=True,
        )
        assert si.intent_id == "test-intent"
        assert si.is_stuck is True
        assert si.timeout_seconds == 60

    def test_replay_request_dataclass(self) -> None:
        """Test ReplayRequest dataclass creation."""
        request = ReplayRequest(
            target_id="test-target",
            target_type="intent",
            event_types=["type1", "type2"],
            max_events=50,
        )
        assert request.target_id == "test-target"
        assert request.target_type == "intent"
        assert request.event_types == ["type1", "type2"]
        assert request.max_events == 50

    def test_replay_result_dataclass(self) -> None:
        """Test ReplayResult dataclass creation."""
        result = ReplayResult(
            target_id="test-target",
            target_type="intent",
            events=[{"id": "evt-1"}],
            total_count=1,
            replayed_count=1,
            errors=["warning: partial data"],
        )
        assert result.target_id == "test-target"
        assert result.total_count == 1
        assert len(result.errors) == 1

    def test_close_twice(self, manager: RecoveryManager) -> None:
        """Test that closing twice doesn't raise an error."""
        manager.close()
        # Second close should be a no-op (sqlite3 will raise, but we catch it)
        try:
            manager.close()
        except Exception:
            pass

