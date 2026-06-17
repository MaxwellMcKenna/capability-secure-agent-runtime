"""
Mesh observability: peer liveness, queue depth, failure reason, and route history.

Provides SQLite-backed tracking for mesh health metrics including:
- Peer liveness checks (heartbeat timestamps)
- Queue depth per peer (pending message count)
- Failure reasons (structured error records)
- Route history (from MeshRouter decisions)

All state transitions are recorded with timestamps for later inspection,
replay, or verification.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass(frozen=True)
class PeerLivenessRecord:
    """Record of a peer liveness check."""
    record_id: str
    agent_id: str
    status: str  # "alive", "unreachable", "timeout"
    latency_ms: float
    checked_at: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class QueueDepthRecord:
    """Record of queue depth measurement for a peer."""
    record_id: str
    agent_id: str
    queue_depth: int
    measured_at: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class FailureReasonRecord:
    """Record of a failure reason for a peer or operation."""
    record_id: str
    agent_id: str
    operation: str
    reason: str
    category: str  # "timeout", "auth", "capability", "internal", "network", "other"
    occurred_at: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RouteHistoryRecord:
    """Record of a route decision for observability."""
    record_id: str
    request_id: str
    accepted: bool
    agent_id: Optional[str]
    capability: str
    rank_score: Optional[float]
    reason: str
    routed_at: str
    metadata: Dict[str, Any] = field(default_factory=dict)


class MeshObservability:
    """
    SQLite-backed mesh health and observability tracker.

    Records peer liveness, queue depth, failure reasons, and route history
    with deterministic state transitions for later inspection, replay, or verification.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS peer_liveness (
                    record_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN ('alive', 'unreachable', 'timeout')),
                    latency_ms REAL NOT NULL,
                    checked_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_liveness_agent_id
                ON peer_liveness(agent_id)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_liveness_checked_at
                ON peer_liveness(checked_at)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS queue_depth (
                    record_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    queue_depth INTEGER NOT NULL CHECK(queue_depth >= 0),
                    measured_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_queue_depth_agent_id
                ON queue_depth(agent_id)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS failure_reasons (
                    record_id TEXT PRIMARY KEY,
                    agent_id TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    category TEXT NOT NULL CHECK(category IN ('timeout', 'auth', 'capability', 'internal', 'network', 'other')),
                    occurred_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_failure_agent_id
                ON failure_reasons(agent_id)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_failure_occurred_at
                ON failure_reasons(occurred_at)
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS route_history (
                    record_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    accepted INTEGER NOT NULL CHECK(accepted IN (0, 1)),
                    agent_id TEXT,
                    capability TEXT NOT NULL,
                    rank_score REAL,
                    reason TEXT NOT NULL,
                    routed_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_route_history_request_id
                ON route_history(request_id)
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_route_history_routed_at
                ON route_history(routed_at)
                """
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Peer liveness
    # ------------------------------------------------------------------

    def record_liveness(
        self,
        agent_id: str,
        status: str,
        latency_ms: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> PeerLivenessRecord:
        """Record a peer liveness check result.

        Args:
            agent_id: The peer agent identifier.
            status: One of "alive", "unreachable", "timeout".
            latency_ms: Measured latency in milliseconds.
            metadata: Optional additional metadata.

        Returns:
            The created PeerLivenessRecord.

        Raises:
            ValueError: If status is invalid.
        """
        if status not in ("alive", "unreachable", "timeout"):
            raise ValueError(f"Invalid liveness status: {status!r}")
        record_id = _generate_id()
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """INSERT INTO peer_liveness
                   (record_id, agent_id, status, latency_ms, checked_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (record_id, agent_id, status, latency_ms, now, meta_json),
            )
            self._conn.commit()
        return PeerLivenessRecord(
            record_id=record_id,
            agent_id=agent_id,
            status=status,
            latency_ms=latency_ms,
            checked_at=now,
            metadata=metadata or {},
        )

    def get_liveness_history(
        self,
        agent_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[PeerLivenessRecord]:
        """Retrieve liveness records, optionally filtered by agent_id."""
        query = "SELECT * FROM peer_liveness"
        params: List[Any] = []
        if agent_id is not None:
            query += " WHERE agent_id = ?"
            params.append(agent_id)
        query += " ORDER BY checked_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        results: List[PeerLivenessRecord] = []
        for row in rows:
            results.append(PeerLivenessRecord(
                record_id=row["record_id"],
                agent_id=row["agent_id"],
                status=row["status"],
                latency_ms=row["latency_ms"],
                checked_at=row["checked_at"],
                metadata=json.loads(row["metadata"]),
            ))
        return results

    def get_latest_liveness(self, agent_id: str) -> Optional[PeerLivenessRecord]:
        """Get the most recent liveness record for a peer."""
        with self._lock:
            row = self._conn.execute(
                """SELECT * FROM peer_liveness
                   WHERE agent_id = ?
                   ORDER BY checked_at DESC LIMIT 1""",
                (agent_id,),
            ).fetchone()
        if row is None:
            return None
        return PeerLivenessRecord(
            record_id=row["record_id"],
            agent_id=row["agent_id"],
            status=row["status"],
            latency_ms=row["latency_ms"],
            checked_at=row["checked_at"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Queue depth
    # ------------------------------------------------------------------

    def record_queue_depth(
        self,
        agent_id: str,
        queue_depth: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> QueueDepthRecord:
        """Record a queue depth measurement for a peer.

        Args:
            agent_id: The peer agent identifier.
            queue_depth: Number of pending messages (must be >= 0).
            metadata: Optional additional metadata.

        Returns:
            The created QueueDepthRecord.

        Raises:
            ValueError: If queue_depth is negative.
        """
        if queue_depth < 0:
            raise ValueError(f"Queue depth must be non-negative, got {queue_depth}")
        record_id = _generate_id()
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """INSERT INTO queue_depth
                   (record_id, agent_id, queue_depth, measured_at, metadata)
                   VALUES (?, ?, ?, ?, ?)""",
                (record_id, agent_id, queue_depth, now, meta_json),
            )
            self._conn.commit()
        return QueueDepthRecord(
            record_id=record_id,
            agent_id=agent_id,
            queue_depth=queue_depth,
            measured_at=now,
            metadata=metadata or {},
        )

    def get_queue_depth_history(
        self,
        agent_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[QueueDepthRecord]:
        """Retrieve queue depth records, optionally filtered by agent_id."""
        query = "SELECT * FROM queue_depth"
        params: List[Any] = []
        if agent_id is not None:
            query += " WHERE agent_id = ?"
            params.append(agent_id)
        query += " ORDER BY measured_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        results: List[QueueDepthRecord] = []
        for row in rows:
            results.append(QueueDepthRecord(
                record_id=row["record_id"],
                agent_id=row["agent_id"],
                queue_depth=row["queue_depth"],
                measured_at=row["measured_at"],
                metadata=json.loads(row["metadata"]),
            ))
        return results

    def get_latest_queue_depth(self, agent_id: str) -> Optional[QueueDepthRecord]:
        """Get the most recent queue depth measurement for a peer."""
        with self._lock:
            row = self._conn.execute(
                """SELECT * FROM queue_depth
                   WHERE agent_id = ?
                   ORDER BY measured_at DESC LIMIT 1""",
                (agent_id,),
            ).fetchone()
        if row is None:
            return None
        return QueueDepthRecord(
            record_id=row["record_id"],
            agent_id=row["agent_id"],
            queue_depth=row["queue_depth"],
            measured_at=row["measured_at"],
            metadata=json.loads(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Failure reasons
    # ------------------------------------------------------------------

    def record_failure(
        self,
        agent_id: str,
        operation: str,
        reason: str,
        category: str = "other",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> FailureReasonRecord:
        """Record a failure reason for a peer or operation.

        Args:
            agent_id: The peer agent identifier.
            operation: The operation that failed.
            reason: Human-readable failure reason.
            category: One of "timeout", "auth", "capability", "internal", "network", "other".
            metadata: Optional additional metadata.

        Returns:
            The created FailureReasonRecord.

        Raises:
            ValueError: If category is invalid.
        """
        valid_categories = {"timeout", "auth", "capability", "internal", "network", "other"}
        if category not in valid_categories:
            raise ValueError(f"Invalid failure category: {category!r}")
        record_id = _generate_id()
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """INSERT INTO failure_reasons
                   (record_id, agent_id, operation, reason, category, occurred_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (record_id, agent_id, operation, reason, category, now, meta_json),
            )
            self._conn.commit()
        return FailureReasonRecord(
            record_id=record_id,
            agent_id=agent_id,
            operation=operation,
            reason=reason,
            category=category,
            occurred_at=now,
            metadata=metadata or {},
        )

    def get_failure_history(
        self,
        agent_id: Optional[str] = None,
        category: Optional[str] = None,
        limit: int = 100,
    ) -> List[FailureReasonRecord]:
        """Retrieve failure records, optionally filtered by agent_id and/or category."""
        conditions: List[str] = []
        params: List[Any] = []
        if agent_id is not None:
            conditions.append("agent_id = ?")
            params.append(agent_id)
        if category is not None:
            conditions.append("category = ?")
            params.append(category)
        query = "SELECT * FROM failure_reasons"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY occurred_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        results: List[FailureReasonRecord] = []
        for row in rows:
            results.append(FailureReasonRecord(
                record_id=row["record_id"],
                agent_id=row["agent_id"],
                operation=row["operation"],
                reason=row["reason"],
                category=row["category"],
                occurred_at=row["occurred_at"],
                metadata=json.loads(row["metadata"]),
            ))
        return results

    # ------------------------------------------------------------------
    # Route history
    # ------------------------------------------------------------------

    def record_route(
        self,
        request_id: str,
        accepted: bool,
        capability: str,
        reason: str,
        agent_id: Optional[str] = None,
        rank_score: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> RouteHistoryRecord:
        """Record a route decision for observability.

        Args:
            request_id: The route request identifier.
            accepted: Whether the route was accepted.
            capability: The required capability.
            reason: Human-readable reason for the decision.
            agent_id: The selected peer agent (None if denied).
            rank_score: The rank score of the selected candidate (None if denied).
            metadata: Optional additional metadata.

        Returns:
            The created RouteHistoryRecord.
        """
        record_id = _generate_id()
        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """INSERT INTO route_history
                   (record_id, request_id, accepted, agent_id, capability,
                    rank_score, reason, routed_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (record_id, request_id, 1 if accepted else 0, agent_id,
                 capability, rank_score, reason, now, meta_json),
            )
            self._conn.commit()
        return RouteHistoryRecord(
            record_id=record_id,
            request_id=request_id,
            accepted=accepted,
            agent_id=agent_id,
            capability=capability,
            rank_score=rank_score,
            reason=reason,
            routed_at=now,
            metadata=metadata or {},
        )

    def get_route_history(
        self,
        request_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[RouteHistoryRecord]:
        """Retrieve route history records, optionally filtered by request_id."""
        query = "SELECT * FROM route_history"
        params: List[Any] = []
        if request_id is not None:
            query += " WHERE request_id = ?"
            params.append(request_id)
        query += " ORDER BY routed_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        results: List[RouteHistoryRecord] = []
        for row in rows:
            results.append(RouteHistoryRecord(
                record_id=row["record_id"],
                request_id=row["request_id"],
                accepted=bool(row["accepted"]),
                agent_id=row["agent_id"],
                capability=row["capability"],
                rank_score=row["rank_score"],
                reason=row["reason"],
                routed_at=row["routed_at"],
                metadata=json.loads(row["metadata"]),
            ))
        return results

    # ------------------------------------------------------------------
    # Summary / health
    # ------------------------------------------------------------------

    def peer_health_summary(self, agent_id: str) -> Dict[str, Any]:
        """Return a summary of health metrics for a peer.

        Includes latest liveness, latest queue depth, recent failure count,
        and recent route acceptance rate.
        """
        latest_liveness = self.get_latest_liveness(agent_id)
        latest_queue = self.get_latest_queue_depth(agent_id)

        # Count failures in last hour
        with self._lock:
            row = self._conn.execute(
                """SELECT COUNT(*) FROM failure_reasons
                   WHERE agent_id = ?
                   AND occurred_at >= datetime('now', '-1 hour')""",
                (agent_id,),
            ).fetchone()
            recent_failures = row[0] if row else 0

        # Count route decisions in last hour
        with self._lock:
            row = self._conn.execute(
                """SELECT COUNT(*), COALESCE(SUM(accepted), 0)
                   FROM route_history
                   WHERE agent_id = ?
                   AND routed_at >= datetime('now', '-1 hour')""",
                (agent_id,),
            ).fetchone()
            total_routes = row[0] if row else 0
            accepted_routes = row[1] if row else 0

        acceptance_rate = accepted_routes / total_routes if total_routes > 0 else 0.0

        return {
            "agent_id": agent_id,
            "latest_liveness": {
                "status": latest_liveness.status if latest_liveness else None,
                "latency_ms": latest_liveness.latency_ms if latest_liveness else None,
                "checked_at": latest_liveness.checked_at if latest_liveness else None,
            } if latest_liveness else None,
            "latest_queue_depth": latest_queue.queue_depth if latest_queue else None,
            "recent_failures_1h": recent_failures,
            "route_acceptance_rate_1h": acceptance_rate,
            "total_routes_1h": total_routes,
        }

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
