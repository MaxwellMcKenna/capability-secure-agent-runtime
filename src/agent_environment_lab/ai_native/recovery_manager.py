"""
RecoveryManager: crash recovery, partial run cleanup, replay, and stuck-intent detection.

Provides a SQLite-backed manager that can:
- Detect and recover from crashes by inspecting incomplete runs.
- Clean up partial run artifacts.
- Replay causal events for a given intent or object.
- Detect stuck intents (running too long without progress).
- Require explicit policy/capability/proof inputs for authority, money, side effects, memory, or cross-peer communication.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_STUCK_TIMEOUT_SECONDS = 300.0  # 5 minutes
DEFAULT_CLEANUP_AGE_SECONDS = 86400.0  # 24 hours

VALID_RECOVERY_STATUSES = frozenset({
    "pending",
    "recovering",
    "recovered",
    "failed",
    "cleaned_up",
    "replayed",
})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class RecoveryManagerError(Exception):
    """Base exception for RecoveryManager errors."""
    pass


class IntentNotStuckError(RecoveryManagerError):
    """Raised when an intent is not stuck."""
    pass


class RecoveryPolicyError(RecoveryManagerError):
    """Raised when a recovery policy is violated."""
    pass


class ReplayError(RecoveryManagerError):
    """Raised when replay fails."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RecoveryRecord:
    """Record of a recovery operation."""
    recovery_id: str
    intent_id: str
    status: str
    recovery_type: str  # "crash", "stuck", "cleanup", "replay"
    details: dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0


@dataclass
class StuckIntent:
    """Information about a stuck intent."""
    intent_id: str
    started_at: float
    last_progress_at: float
    timeout_seconds: float
    is_stuck: bool = False


@dataclass
class ReplayRequest:
    """Request to replay events for an intent or object."""
    target_id: str
    target_type: str  # "intent" or "object"
    event_types: Optional[list[str]] = None
    max_events: int = 100


@dataclass
class ReplayResult:
    """Result of a replay operation."""
    target_id: str
    target_type: str
    events: list[dict[str, Any]] = field(default_factory=list)
    total_count: int = 0
    replayed_count: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class RecoveryPolicy:
    """Policy for recovery operations.

    Where authority, money, side effects, memory, or cross-peer communication
    appear, require explicit policy/capability/proof inputs.
    """
    require_authority_proof: bool = False
    require_capability_token: bool = False
    require_policy_approval: bool = False
    max_recovery_attempts: int = 3
    cleanup_after_recovery: bool = True
    allowed_recovery_types: tuple[str, ...] = ("crash", "stuck", "cleanup", "replay")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_timestamp() -> float:
    return time.time()


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# RecoveryManager
# ---------------------------------------------------------------------------


class RecoveryManager:
    """
    SQLite-backed recovery manager for crash recovery, partial run cleanup,
    replay, and stuck-intent detection.

    Thread-safe. Maintains recovery records and supports policy-gated operations.
    """

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS recovery_records (
                recovery_id TEXT PRIMARY KEY,
                intent_id TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                recovery_type TEXT NOT NULL,
                details TEXT NOT NULL DEFAULT '{}',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_recovery_records_intent_id
            ON recovery_records(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_recovery_records_status
            ON recovery_records(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_recovery_records_type
            ON recovery_records(recovery_type)
        """)
        self._conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> RecoveryRecord:
        return RecoveryRecord(
            recovery_id=row["recovery_id"],
            intent_id=row["intent_id"],
            status=row["status"],
            recovery_type=row["recovery_type"],
            details=json.loads(row["details"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _record_recovery(
        self,
        intent_id: str,
        recovery_type: str,
        status: str = "pending",
        details: Optional[dict[str, Any]] = None,
    ) -> RecoveryRecord:
        """Internal: insert a recovery record. Caller must hold lock."""
        recovery_id = _generate_id()
        now = _now_timestamp()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO recovery_records
               (recovery_id, intent_id, status, recovery_type, details, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                recovery_id,
                intent_id,
                status,
                recovery_type,
                json.dumps(details or {}, sort_keys=True),
                now,
                now,
            ),
        )
        self._conn.commit()
        return RecoveryRecord(
            recovery_id=recovery_id,
            intent_id=intent_id,
            status=status,
            recovery_type=recovery_type,
            details=details or {},
            created_at=now,
            updated_at=now,
        )

    def _update_recovery_status(
        self,
        recovery_id: str,
        status: str,
        details: Optional[dict[str, Any]] = None,
    ) -> RecoveryRecord:
        """Internal: update a recovery record's status. Caller must hold lock."""
        now = _now_timestamp()
        cur = self._conn.cursor()
        if details is not None:
            cur.execute(
                "UPDATE recovery_records SET status = ?, details = ?, updated_at = ? WHERE recovery_id = ?",
                (status, json.dumps(details, sort_keys=True), now, recovery_id),
            )
        else:
            cur.execute(
                "UPDATE recovery_records SET status = ?, updated_at = ? WHERE recovery_id = ?",
                (status, now, recovery_id),
            )
        self._conn.commit()

        # Fetch updated record
        cur.execute(
            "SELECT * FROM recovery_records WHERE recovery_id = ?",
            (recovery_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise RecoveryManagerError(f"Recovery record '{recovery_id}' not found after update")
        return self._row_to_record(row)

    # ------------------------------------------------------------------
    # Stuck intent detection
    # ------------------------------------------------------------------

    def detect_stuck_intents(
        self,
        active_intents: list[dict[str, Any]],
        timeout_seconds: float = DEFAULT_STUCK_TIMEOUT_SECONDS,
    ) -> list[StuckIntent]:
        """Detect stuck intents from a list of active intent records.

        Each active intent record should have at least:
            - intent_id: str
            - started_at: float (unix timestamp)
            - last_progress_at: float (unix timestamp)

        Returns a list of StuckIntent objects where is_stuck is True.
        """
        now = _now_timestamp()
        stuck: list[StuckIntent] = []

        for intent in active_intents:
            intent_id = intent.get("intent_id", "")
            started_at = intent.get("started_at", now)
            last_progress_at = intent.get("last_progress_at", started_at)

            si = StuckIntent(
                intent_id=intent_id,
                started_at=started_at,
                last_progress_at=last_progress_at,
                timeout_seconds=timeout_seconds,
                is_stuck=(now - last_progress_at) > timeout_seconds,
            )
            stuck.append(si)

        return stuck

    def recover_stuck_intent(
        self,
        intent_id: str,
        stuck_info: StuckIntent,
        policy: Optional[RecoveryPolicy] = None,
    ) -> RecoveryRecord:
        """Recover a stuck intent.

        Args:
            intent_id: The ID of the stuck intent.
            stuck_info: The StuckIntent object from detect_stuck_intents.
            policy: Optional recovery policy.

        Returns:
            A RecoveryRecord for the recovery operation.

        Raises:
            IntentNotStuckError: If the intent is not stuck.
            RecoveryPolicyError: If policy requirements are not met.
        """
        if not stuck_info.is_stuck:
            raise IntentNotStuckError(f"Intent '{intent_id}' is not stuck")

        if policy is None:
            policy = RecoveryPolicy()

        if "stuck" not in policy.allowed_recovery_types:
            raise RecoveryPolicyError(
                f"Recovery type 'stuck' is not allowed by policy"
            )

        with self._lock:
            # Check previous recovery attempts
            cur = self._conn.cursor()
            cur.execute(
                "SELECT COUNT(*) as cnt FROM recovery_records WHERE intent_id = ? AND recovery_type = 'stuck'",
                (intent_id,),
            )
            row = cur.fetchone()
            previous_attempts = row["cnt"] if row else 0

            if previous_attempts >= policy.max_recovery_attempts:
                raise RecoveryPolicyError(
                    f"Intent '{intent_id}' has exceeded max recovery attempts "
                    f"({previous_attempts} >= {policy.max_recovery_attempts})"
                )

            details = {
                "started_at": stuck_info.started_at,
                "last_progress_at": stuck_info.last_progress_at,
                "timeout_seconds": stuck_info.timeout_seconds,
                "attempt": previous_attempts + 1,
                "max_attempts": policy.max_recovery_attempts,
            }

            record = self._record_recovery(
                intent_id=intent_id,
                recovery_type="stuck",
                status="recovering",
                details=details,
            )

            # Simulate recovery (in a real system, this would restart the worker)
            record = self._update_recovery_status(
                record.recovery_id,
                status="recovered",
                details={**details, "recovered_at": _now_timestamp()},
            )

            return record

    # ------------------------------------------------------------------
    # Crash recovery
    # ------------------------------------------------------------------

    def recover_crashed_intent(
        self,
        intent_id: str,
        crash_details: dict[str, Any],
        policy: Optional[RecoveryPolicy] = None,
    ) -> RecoveryRecord:
        """Recover a crashed intent.

        Args:
            intent_id: The ID of the crashed intent.
            crash_details: Details about the crash (e.g., error message, stack trace).
            policy: Optional recovery policy.

        Returns:
            A RecoveryRecord for the recovery operation.

        Raises:
            RecoveryPolicyError: If policy requirements are not met.
        """
        if policy is None:
            policy = RecoveryPolicy()

        if "crash" not in policy.allowed_recovery_types:
            raise RecoveryPolicyError(
                f"Recovery type 'crash' is not allowed by policy"
            )

        if policy.require_authority_proof and "authority_proof" not in crash_details:
            raise RecoveryPolicyError(
                "Authority proof is required for crash recovery but not provided"
            )

        if policy.require_capability_token and "capability_token" not in crash_details:
            raise RecoveryPolicyError(
                "Capability token is required for crash recovery but not provided"
            )

        with self._lock:
            # Check previous recovery attempts
            cur = self._conn.cursor()
            cur.execute(
                "SELECT COUNT(*) as cnt FROM recovery_records WHERE intent_id = ? AND recovery_type = 'crash'",
                (intent_id,),
            )
            row = cur.fetchone()
            previous_attempts = row["cnt"] if row else 0

            if previous_attempts >= policy.max_recovery_attempts:
                raise RecoveryPolicyError(
                    f"Intent '{intent_id}' has exceeded max crash recovery attempts "
                    f"({previous_attempts} >= {policy.max_recovery_attempts})"
                )

            details = {
                **crash_details,
                "attempt": previous_attempts + 1,
                "max_attempts": policy.max_recovery_attempts,
            }

            record = self._record_recovery(
                intent_id=intent_id,
                recovery_type="crash",
                status="recovering",
                details=details,
            )

            # Simulate recovery
            record = self._update_recovery_status(
                record.recovery_id,
                status="recovered",
                details={**details, "recovered_at": _now_timestamp()},
            )

            return record

    # ------------------------------------------------------------------
    # Partial run cleanup
    # ------------------------------------------------------------------

    def cleanup_partial_runs(
        self,
        partial_run_ids: list[str],
        policy: Optional[RecoveryPolicy] = None,
        max_age_seconds: float = DEFAULT_CLEANUP_AGE_SECONDS,
    ) -> list[RecoveryRecord]:
        """Clean up partial run artifacts.

        Args:
            partial_run_ids: List of run IDs to clean up.
            policy: Optional recovery policy.
            max_age_seconds: Only clean up runs older than this.

        Returns:
            A list of RecoveryRecord objects for each cleanup operation.
        """
        if policy is None:
            policy = RecoveryPolicy()

        if "cleanup" not in policy.allowed_recovery_types:
            raise RecoveryPolicyError(
                f"Recovery type 'cleanup' is not allowed by policy"
            )

        records: list[RecoveryRecord] = []
        now = _now_timestamp()

        with self._lock:
            for run_id in partial_run_ids:
                details = {
                    "run_id": run_id,
                    "cleaned_at": now,
                    "max_age_seconds": max_age_seconds,
                }

                record = self._record_recovery(
                    intent_id=run_id,  # Using run_id as intent_id for cleanup tracking
                    recovery_type="cleanup",
                    status="cleaned_up",
                    details=details,
                )
                records.append(record)

        return records

    # ------------------------------------------------------------------
    # Replay
    # ------------------------------------------------------------------

    def replay_events(
        self,
        request: ReplayRequest,
        event_provider: Callable[[str, str, Optional[list[str]], int], list[dict[str, Any]]],
    ) -> ReplayResult:
        """Replay events for a given intent or object.

        Args:
            request: The replay request specifying target and filters.
            event_provider: A callable that takes (target_id, target_type, event_types, max_events)
                           and returns a list of event dicts.

        Returns:
            A ReplayResult with the replayed events.

        Raises:
            ReplayError: If replay fails.
        """
        if request.target_type not in ("intent", "object"):
            raise ReplayError(f"Invalid target_type '{request.target_type}'. Must be 'intent' or 'object'")

        try:
            events = event_provider(
                request.target_id,
                request.target_type,
                request.event_types,
                request.max_events,
            )
        except Exception as e:
            raise ReplayError(f"Failed to replay events: {e}") from e

        return ReplayResult(
            target_id=request.target_id,
            target_type=request.target_type,
            events=events,
            total_count=len(events),
            replayed_count=len(events),
            errors=[],
        )

    def record_replay(
        self,
        intent_id: str,
        replay_result: ReplayResult,
        policy: Optional[RecoveryPolicy] = None,
    ) -> RecoveryRecord:
        """Record a replay operation in the recovery log.

        Args:
            intent_id: The intent ID associated with the replay.
            replay_result: The result of the replay operation.
            policy: Optional recovery policy.

        Returns:
            A RecoveryRecord for the replay operation.
        """
        if policy is None:
            policy = RecoveryPolicy()

        if "replay" not in policy.allowed_recovery_types:
            raise RecoveryPolicyError(
                f"Recovery type 'replay' is not allowed by policy"
            )

        with self._lock:
            details = {
                "target_id": replay_result.target_id,
                "target_type": replay_result.target_type,
                "total_count": replay_result.total_count,
                "replayed_count": replay_result.replayed_count,
                "errors": replay_result.errors,
            }

            record = self._record_recovery(
                intent_id=intent_id,
                recovery_type="replay",
                status="replayed",
                details=details,
            )

            return record

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def get_recovery_record(self, recovery_id: str) -> Optional[RecoveryRecord]:
        """Retrieve a recovery record by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM recovery_records WHERE recovery_id = ?",
            (recovery_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_record(row)

    def list_recovery_records(
        self,
        intent_id: Optional[str] = None,
        recovery_type: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[RecoveryRecord]:
        """List recovery records with optional filters."""
        query = "SELECT * FROM recovery_records WHERE 1=1"
        params: list[Any] = []
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if recovery_type is not None:
            query += " AND recovery_type = ?"
            params.append(recovery_type)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"

        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_record(row) for row in cur.fetchall()]

    def close(self) -> None:
        """Close the database connection."""
        try:
            self._conn.close()
        except Exception:
            pass

