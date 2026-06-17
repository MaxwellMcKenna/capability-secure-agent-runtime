"""
Settlement Risk Reserve: reserve budget for disputes, retries, verifier challenges,
rollback, compensation, and failed deliveries.

Explicit state transitions: reserved -> committed -> released / refunded / revoked.
Requires explicit policy/capability/proof inputs for authority-bearing operations.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_RISK_TYPES = frozenset({
    "dispute",
    "retry",
    "verifier_challenge",
    "rollback",
    "compensation",
    "failed_delivery",
})

VALID_ALLOCATION_STATUSES = frozenset({
    "reserved",
    "committed",
    "released",
    "refunded",
    "revoked",
})

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReserveError(Exception):
    """Base exception for settlement risk reserve errors."""
    pass


class InvalidRiskTypeError(ReserveError):
    """Raised when an unknown risk type is used."""
    def __init__(self, risk_type: str) -> None:
        self.risk_type = risk_type
        super().__init__(f"Invalid risk type: {risk_type!r}")


class InsufficientReserveError(ReserveError):
    """Raised when there is not enough remaining reserve for an allocation."""
    def __init__(self, requested: float, remaining: float) -> None:
        self.requested = requested
        self.remaining = remaining
        super().__init__(
            f"Insufficient reserve: requested {requested}, remaining {remaining}"
        )


class AllocationNotFoundError(ReserveError):
    """Raised when an allocation is not found."""
    def __init__(self, allocation_id: str) -> None:
        self.allocation_id = allocation_id
        super().__init__(f"Allocation not found: {allocation_id!r}")


class InvalidStatusTransitionError(ReserveError):
    """Raised when an invalid status transition is attempted."""
    def __init__(self, allocation_id: str, from_status: str, to_status: str) -> None:
        self.allocation_id = allocation_id
        self.from_status = from_status
        self.to_status = to_status
        super().__init__(
            f"Cannot transition allocation '{allocation_id}' from '{from_status}' to '{to_status}'"
        )


class MissingProofError(ReserveError):
    """Raised when an authority-bearing operation is attempted without proof."""
    def __init__(self, operation: str) -> None:
        self.operation = operation
        super().__init__(f"Proof required for operation: {operation!r}")


class ReserveNotInitializedError(ReserveError):
    """Raised when the reserve has not been initialized yet."""
    pass


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class RiskAllocation:
    """A risk allocation drawn from the settlement reserve."""
    allocation_id: str
    risk_type: str
    amount: float
    status: str
    intent_id: str = ""
    contract_ref: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ReserveEvent:
    """A state transition event in the settlement reserve."""
    event_id: str
    allocation_id: str
    risk_type: str
    from_status: str
    to_status: str
    amount: float
    reason: str
    timestamp: str
    proof: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Valid state transitions for allocations
# ---------------------------------------------------------------------------

_VALID_TRANSITIONS: dict[str, set[str]] = {
    "reserved": {"committed", "revoked"},
    "committed": {"released", "refunded", "revoked"},
    "released": set(),
    "refunded": set(),
    "revoked": set(),
}


def _validate_transition(from_status: str, to_status: str) -> None:
    allowed = _VALID_TRANSITIONS.get(from_status, set())
    if to_status not in allowed:
        raise InvalidStatusTransitionError("?", from_status, to_status)


# ---------------------------------------------------------------------------
# SettlementRiskReserve
# ---------------------------------------------------------------------------


class SettlementRiskReserve:
    """
    SQLite-backed settlement risk reserve.

    Manages a pool of credits set aside for disputes, retries, verifier challenges,
    rollback, compensation, and failed deliveries.  Allocations follow a strict
    state machine and every authority-bearing operation requires an explicit proof
    dict.
    """

    def __init__(self, db_path: str = ":memory:") -> None:
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS reserve_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS risk_allocations (
                allocation_id TEXT PRIMARY KEY,
                risk_type TEXT NOT NULL,
                amount REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'reserved',
                intent_id TEXT NOT NULL DEFAULT '',
                contract_ref TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS reserve_events (
                event_id TEXT PRIMARY KEY,
                allocation_id TEXT NOT NULL,
                risk_type TEXT NOT NULL,
                from_status TEXT NOT NULL,
                to_status TEXT NOT NULL,
                amount REAL NOT NULL,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                proof TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_risk_allocations_type
            ON risk_allocations(risk_type)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_risk_allocations_status
            ON risk_allocations(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_reserve_events_allocation
            ON reserve_events(allocation_id)
        """)
        self._conn.commit()

    def _row_to_allocation(self, row: sqlite3.Row) -> RiskAllocation:
        return RiskAllocation(
            allocation_id=row["allocation_id"],
            risk_type=row["risk_type"],
            amount=row["amount"],
            status=row["status"],
            intent_id=row["intent_id"],
            contract_ref=row["contract_ref"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_event(self, row: sqlite3.Row) -> ReserveEvent:
        return ReserveEvent(
            event_id=row["event_id"],
            allocation_id=row["allocation_id"],
            risk_type=row["risk_type"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            amount=row["amount"],
            reason=row["reason"],
            timestamp=row["timestamp"],
            proof=json.loads(row["proof"]),
        )

    # ------------------------------------------------------------------
    # Reserve lifecycle
    # ------------------------------------------------------------------

    def initialize(self, total_amount: float) -> None:
        """Set up the reserve pool with a fixed total amount.

        Must be called before any allocation.
        """
        if total_amount < 0:
            raise ValueError("total_amount must be non-negative")
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT OR REPLACE INTO reserve_metadata (key, value) VALUES ('total_reserve', ?)",
                (json.dumps(total_amount),),
            )
            self._conn.commit()

    @property
    def total_reserve(self) -> float:
        """Return the total amount set during initialization."""
        cur = self._conn.cursor()
        cur.execute("SELECT value FROM reserve_metadata WHERE key = 'total_reserve'")
        row = cur.fetchone()
        if row is None:
            raise ReserveNotInitializedError("Reserve has not been initialized")
        return float(json.loads(row["value"]))

    @property
    def allocated(self) -> float:
        """Sum of amounts in non-revoked allocations (reserved, committed)."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT COALESCE(SUM(amount), 0.0) FROM risk_allocations WHERE status IN ('reserved', 'committed')"
        )
        row = cur.fetchone()
        return float(row[0]) if row else 0.0

    @property
    def remaining(self) -> float:
        """Reserve remaining after non-revoked allocations."""
        return max(0.0, self.total_reserve - self.allocated)

    # ------------------------------------------------------------------
    # Allocation management
    # ------------------------------------------------------------------

    def _validate_risk_type(self, risk_type: str) -> None:
        if risk_type not in VALID_RISK_TYPES:
            raise InvalidRiskTypeError(risk_type)

    def allocate(
        self,
        risk_type: str,
        amount: float,
        proof: dict[str, Any],
        intent_id: str = "",
        contract_ref: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> RiskAllocation:
        """Reserve an amount from the pool for a specific risk type.

        Args:
            risk_type: One of the valid risk types.
            amount: The amount to reserve (must be >= 0).
            proof: Capability/authority proof dict (non-empty).
            intent_id: Optional intent ID.
            contract_ref: Optional contract reference.
            metadata: Optional metadata dict.

        Returns:
            The created RiskAllocation in 'reserved' state.

        Raises:
            InvalidRiskTypeError: If risk_type is unknown.
            ValueError: If amount is negative.
            MissingProofError: If proof is empty.
            InsufficientReserveError: If remaining reserve is not enough.
            ReserveNotInitializedError: If reserve has not been initialized.
        """
        self._validate_risk_type(risk_type)
        if amount < 0:
            raise ValueError("Allocation amount must be non-negative")
        if not proof:
            raise MissingProofError("allocate")

        with self._lock:
            # Enforce that total_reserve is accessible (raises if not init)
            _ = self.total_reserve
            if self.remaining < amount:
                raise InsufficientReserveError(amount, self.remaining)

            allocation_id = _generate_id()
            now = _now_iso()
            meta_json = json.dumps(metadata or {}, sort_keys=True)
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO risk_allocations
                   (allocation_id, risk_type, amount, status, intent_id, contract_ref,
                    created_at, updated_at, metadata)
                   VALUES (?, ?, ?, 'reserved', ?, ?, ?, ?, ?)""",
                (allocation_id, risk_type, amount, intent_id, contract_ref, now, now, meta_json),
            )
            self._conn.commit()

            allocation = RiskAllocation(
                allocation_id=allocation_id,
                risk_type=risk_type,
                amount=amount,
                status="reserved",
                intent_id=intent_id,
                contract_ref=contract_ref,
                created_at=now,
                updated_at=now,
                metadata=metadata or {},
            )

            self._record_event(
                allocation_id=allocation_id,
                risk_type=risk_type,
                from_status="",
                to_status="reserved",
                amount=amount,
                reason="allocated",
                proof=proof,
            )
            return allocation

    def get_allocation(self, allocation_id: str) -> Optional[RiskAllocation]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM risk_allocations WHERE allocation_id = ?",
            (allocation_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_allocation(row)

    def require_allocation(self, allocation_id: str) -> RiskAllocation:
        allocation = self.get_allocation(allocation_id)
        if allocation is None:
            raise AllocationNotFoundError(allocation_id)
        return allocation

    def list_allocations(
        self,
        risk_type: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[RiskAllocation]:
        query = "SELECT * FROM risk_allocations WHERE 1=1"
        params: list[Any] = []
        if risk_type is not None:
            self._validate_risk_type(risk_type)
            query += " AND risk_type = ?"
            params.append(risk_type)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_allocation(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # State transitions
    # ------------------------------------------------------------------

    def _transition(
        self,
        allocation_id: str,
        new_status: str,
        proof: dict[str, Any],
        reason: str = "",
    ) -> RiskAllocation:
        if not proof:
            raise MissingProofError(f"transition to {new_status}")

        allocation = self.require_allocation(allocation_id)
        _validate_transition(allocation.status, new_status)

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE risk_allocations SET status = ?, updated_at = ? WHERE allocation_id = ?",
            (new_status, now, allocation_id),
        )
        self._conn.commit()

        self._record_event(
            allocation_id=allocation_id,
            risk_type=allocation.risk_type,
            from_status=allocation.status,
            to_status=new_status,
            amount=allocation.amount,
            reason=reason,
            proof=proof,
        )

        allocation.status = new_status
        allocation.updated_at = now
        return allocation

    def commit(
        self,
        allocation_id: str,
        proof: dict[str, Any],
        reason: str = "",
    ) -> RiskAllocation:
        """Commit a reserved allocation (funds are now set aside for the risk)."""
        return self._transition(allocation_id, "committed", proof, reason)

    def release(
        self,
        allocation_id: str,
        proof: dict[str, Any],
        reason: str = "",
    ) -> RiskAllocation:
        """Release committed funds (e.g., pay out compensation)."""
        return self._transition(allocation_id, "released", proof, reason)

    def refund(
        self,
        allocation_id: str,
        proof: dict[str, Any],
        reason: str = "",
    ) -> RiskAllocation:
        """Refund committed funds back to the reserve."""
        return self._transition(allocation_id, "refunded", proof, reason)

    def revoke(
        self,
        allocation_id: str,
        proof: dict[str, Any],
        reason: str = "",
    ) -> RiskAllocation:
        """Revoke a reserved or committed allocation."""
        return self._transition(allocation_id, "revoked", proof, reason)

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def _record_event(
        self,
        allocation_id: str,
        risk_type: str,
        from_status: str,
        to_status: str,
        amount: float,
        reason: str,
        proof: dict[str, Any],
    ) -> None:
        event_id = _generate_id()
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO reserve_events
               (event_id, allocation_id, risk_type, from_status, to_status,
                amount, reason, timestamp, proof)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event_id,
                allocation_id,
                risk_type,
                from_status,
                to_status,
                amount,
                reason,
                now,
                json.dumps(proof, sort_keys=True),
            ),
        )
        self._conn.commit()

    def events(self, allocation_id: Optional[str] = None) -> list[ReserveEvent]:
        query = "SELECT * FROM reserve_events"
        params: list[Any] = []
        if allocation_id is not None:
            query += " WHERE allocation_id = ?"
            params.append(allocation_id)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    def all_events(self) -> list[ReserveEvent]:
        return self.events()

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize the whole reserve state to a dict."""
        # total_reserve may raise if not initialized
        try:
            total = self.total_reserve
        except ReserveNotInitializedError:
            total = 0.0

        return {
            "total_reserve": total,
            "allocated": self.allocated,
            "remaining": self.remaining,
            "allocations": [
                {
                    "allocation_id": a.allocation_id,
                    "risk_type": a.risk_type,
                    "amount": a.amount,
                    "status": a.status,
                    "intent_id": a.intent_id,
                    "contract_ref": a.contract_ref,
                    "created_at": a.created_at,
                    "updated_at": a.updated_at,
                    "metadata": a.metadata,
                }
                for a in self.list_allocations()
            ],
            "events": [
                {
                    "event_id": e.event_id,
                    "allocation_id": e.allocation_id,
                    "risk_type": e.risk_type,
                    "from_status": e.from_status,
                    "to_status": e.to_status,
                    "amount": e.amount,
                    "reason": e.reason,
                    "timestamp": e.timestamp,
                    "proof": e.proof,
                }
                for e in self.all_events()
            ],
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, default=str)

    def close(self) -> None:
        self._conn.close()
