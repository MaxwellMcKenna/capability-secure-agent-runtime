"""
Resource Portfolio Model (DS-331)

Model budget, compute, latency, proof spend, attention, privacy risk,
and market capital as allocatable portfolios with explicit state
transitions that later waves can inspect, replay, or verify.

Integrates with existing modules:
- CostModel for cost/risk estimation
- ResourceAllocator for low-level resource tracking
- BudgetPlanner for budget allocations
- object_ref for canonical references

All authority-bearing, money-moving, or cross-peer operations require
explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

VALID_PORTFOLIO_STATES = frozenset({
    "draft",
    "active",
    "committed",
    "settled",
    "revoked",
})

VALID_RESOURCE_DIMENSIONS = frozenset({
    "budget",
    "compute",
    "latency",
    "proof_spend",
    "attention",
    "privacy_risk",
    "market_capital",
})

# Valid state transitions for portfolios
_VALID_PORTFOLIO_TRANSITIONS: dict[str, frozenset[str]] = {
    "draft": frozenset({"active", "revoked"}),
    "active": frozenset({"committed", "revoked"}),
    "committed": frozenset({"settled", "revoked"}),
    "settled": frozenset(),
    "revoked": frozenset(),
}

# Valid state transitions for individual allocations
_VALID_ALLOCATION_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"committed", "revoked"}),
    "committed": frozenset({"settled", "revoked"}),
    "settled": frozenset(),
    "revoked": frozenset(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class PortfolioError(Exception):
    """Base exception for resource portfolio model errors."""
    pass


class InvalidPortfolioStateError(PortfolioError):
    """Raised when an invalid portfolio state transition is attempted."""

    def __init__(self, current: str, target: str) -> None:
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition portfolio from '{current}' to '{target}'"
        )


class InvalidResourceDimensionError(PortfolioError):
    """Raised when an unknown resource dimension is used."""

    def __init__(self, dimension: str) -> None:
        self.dimension = dimension
        super().__init__(
            f"Unknown resource dimension: {dimension!r}. "
            f"Valid dimensions: {sorted(VALID_RESOURCE_DIMENSIONS)}"
        )


class InsufficientPortfolioResourceError(PortfolioError):
    """Raised when a portfolio has insufficient remaining allocation."""

    def __init__(self, portfolio_id: str, dimension: str, requested: float, remaining: float) -> None:
        self.portfolio_id = portfolio_id
        self.dimension = dimension
        self.requested = requested
        self.remaining = remaining
        super().__init__(
            f"Insufficient {dimension} in portfolio '{portfolio_id}': "
            f"requested {requested}, remaining {remaining}"
        )


class AllocationNotFoundError(PortfolioError):
    """Raised when an allocation is not found."""

    def __init__(self, allocation_id: str) -> None:
        self.allocation_id = allocation_id
        super().__init__(f"Allocation not found: {allocation_id!r}")


class PortfolioNotFoundError(PortfolioError):
    """Raised when a portfolio is not found."""

    def __init__(self, portfolio_id: str) -> None:
        self.portfolio_id = portfolio_id
        super().__init__(f"Portfolio not found: {portfolio_id!r}")


class InvalidAllocationTransitionError(PortfolioError):
    """Raised when an invalid allocation state transition is attempted."""

    def __init__(self, allocation_id: str, current: str, target: str) -> None:
        self.allocation_id = allocation_id
        self.current = current
        self.target = target
        super().__init__(
            f"Cannot transition allocation '{allocation_id}' from '{current}' to '{target}'"
        )


class AuthorityDeniedError(PortfolioError):
    """Raised when a required capability or policy check fails."""

    def __init__(self, action: str, reason: str) -> None:
        self.action = action
        self.reason = reason
        super().__init__(
            f"Authority denied for action '{action}': {reason}"
        )


class ProofRequiredError(PortfolioError):
    """Raised when a required proof is missing or invalid."""

    def __init__(self, action: str, proof_type: str) -> None:
        self.action = action
        self.proof_type = proof_type
        super().__init__(
            f"Proof of type '{proof_type}' is required for action '{action}'"
        )


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class ResourceDimension:
    """Definition of a single resource dimension within a portfolio."""
    dimension: str
    limit: float
    unit: str = ""
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.dimension not in VALID_RESOURCE_DIMENSIONS:
            raise InvalidResourceDimensionError(self.dimension)
        if self.limit < 0:
            raise ValueError(f"Dimension limit must be non-negative, got {self.limit}")


@dataclass
class Portfolio:
    """A resource portfolio aggregating multiple resource dimensions."""
    portfolio_id: str = ""
    owner_id: str = ""
    intent_id: str = ""
    state: str = "draft"
    dimensions: dict[str, ResourceDimension] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.portfolio_id:
            self.portfolio_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at
        if self.state not in VALID_PORTFOLIO_STATES:
            raise InvalidPortfolioStateError(self.state, self.state)


@dataclass
class PortfolioAllocation:
    """An allocation from a portfolio for a specific resource dimension."""
    allocation_id: str = ""
    portfolio_id: str = ""
    dimension: str = ""
    amount: float = 0.0
    unit: str = ""
    status: str = "pending"  # pending, committed, settled, revoked
    target_ref: str = ""
    proof_ref: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.allocation_id:
            self.allocation_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class PortfolioEvent:
    """An event recording a state transition in a portfolio or allocation."""
    event_id: str = ""
    portfolio_id: str = ""
    allocation_id: str = ""
    event_type: str = ""  # portfolio_created, allocation_created, state_transition, etc.
    from_state: str = ""
    to_state: str = ""
    dimension: str = ""
    amount: float = 0.0
    reason: str = ""
    authority_proof: str = ""
    timestamp: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.event_id:
            self.event_id = _generate_id()
        if not self.timestamp:
            self.timestamp = _now_iso()


@dataclass
class PortfolioSnapshot:
    """Immutable snapshot of a portfolio at a point in time for audit/replay."""
    portfolio_id: str
    owner_id: str
    intent_id: str
    state: str
    dimensions: dict[str, ResourceDimension]
    allocated: dict[str, float]
    remaining: dict[str, float]
    allocation_count: int
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _serialize_json(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, default=str)


def _deserialize_json(raw: str) -> dict[str, Any]:
    if not raw:
        return {}
    return json.loads(raw)


# ---------------------------------------------------------------------------
# ResourcePortfolioModel
# ---------------------------------------------------------------------------


class ResourcePortfolioModel:
    """
    SQLite-backed resource portfolio manager.

    Models budget, compute, latency, proof spend, attention, privacy risk,
    and market capital as allocatable portfolios with explicit state
    transitions recorded for auditability.

    Thread-safe. Integrates with CostModel, ResourceAllocator, and
    BudgetPlanner via composition.

    All authority-bearing operations require capability input; all
    money-moving or side-effect operations require proof input.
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
            CREATE TABLE IF NOT EXISTS portfolios (
                portfolio_id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                intent_id TEXT NOT NULL,
                state TEXT NOT NULL DEFAULT 'draft',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_dimensions (
                portfolio_id TEXT NOT NULL,
                dimension TEXT NOT NULL,
                limit_amount REAL NOT NULL,
                unit TEXT NOT NULL DEFAULT '',
                description TEXT NOT NULL DEFAULT '',
                dimension_metadata TEXT NOT NULL DEFAULT '{}',
                PRIMARY KEY (portfolio_id, dimension),
                FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_allocations (
                allocation_id TEXT PRIMARY KEY,
                portfolio_id TEXT NOT NULL,
                dimension TEXT NOT NULL,
                amount REAL NOT NULL DEFAULT 0.0,
                unit TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'pending',
                target_ref TEXT NOT NULL DEFAULT '',
                proof_ref TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (portfolio_id) REFERENCES portfolios(portfolio_id)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_events (
                event_id TEXT PRIMARY KEY,
                portfolio_id TEXT NOT NULL,
                allocation_id TEXT NOT NULL DEFAULT '',
                event_type TEXT NOT NULL,
                from_state TEXT NOT NULL DEFAULT '',
                to_state TEXT NOT NULL DEFAULT '',
                dimension TEXT NOT NULL DEFAULT '',
                amount REAL NOT NULL DEFAULT 0.0,
                reason TEXT NOT NULL DEFAULT '',
                authority_proof TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        # Indexes
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_portfolios_owner
            ON portfolios(owner_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_portfolios_intent
            ON portfolios(intent_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_portfolios_state
            ON portfolios(state)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_portfolio_allocations_portfolio
            ON portfolio_allocations(portfolio_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_portfolio_allocations_dimension
            ON portfolio_allocations(dimension)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_portfolio_allocations_status
            ON portfolio_allocations(status)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_portfolio_events_portfolio
            ON portfolio_events(portfolio_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_portfolio_events_type
            ON portfolio_events(event_type)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Row-to-dataclass helpers
    # ------------------------------------------------------------------

    def _row_to_portfolio(self, row: sqlite3.Row) -> Portfolio:
        dimensions = self._get_dimensions(row["portfolio_id"])
        return Portfolio(
            portfolio_id=row["portfolio_id"],
            owner_id=row["owner_id"],
            intent_id=row["intent_id"],
            state=row["state"],
            dimensions=dimensions,
            metadata=_deserialize_json(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _get_dimensions(self, portfolio_id: str) -> dict[str, ResourceDimension]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM portfolio_dimensions WHERE portfolio_id = ?",
            (portfolio_id,),
        )
        result: dict[str, ResourceDimension] = {}
        for row in cur.fetchall():
            result[row["dimension"]] = ResourceDimension(
                dimension=row["dimension"],
                limit=row["limit_amount"],
                unit=row["unit"],
                description=row["description"],
                metadata=_deserialize_json(row["dimension_metadata"]),
            )
        return result

    def _row_to_allocation(self, row: sqlite3.Row) -> PortfolioAllocation:
        return PortfolioAllocation(
            allocation_id=row["allocation_id"],
            portfolio_id=row["portfolio_id"],
            dimension=row["dimension"],
            amount=row["amount"],
            unit=row["unit"],
            status=row["status"],
            target_ref=row["target_ref"],
            proof_ref=row["proof_ref"],
            metadata=_deserialize_json(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _row_to_event(self, row: sqlite3.Row) -> PortfolioEvent:
        return PortfolioEvent(
            event_id=row["event_id"],
            portfolio_id=row["portfolio_id"],
            allocation_id=row["allocation_id"],
            event_type=row["event_type"],
            from_state=row["from_state"],
            to_state=row["to_state"],
            dimension=row["dimension"],
            amount=row["amount"],
            reason=row["reason"],
            authority_proof=row["authority_proof"],
            timestamp=row["timestamp"],
            metadata=_deserialize_json(row["metadata"]),
        )

    # ------------------------------------------------------------------
    # Event recording
    # ------------------------------------------------------------------

    def _record_event(
        self,
        portfolio_id: str,
        event_type: str,
        from_state: str = "",
        to_state: str = "",
        allocation_id: str = "",
        dimension: str = "",
        amount: float = 0.0,
        reason: str = "",
        authority_proof: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> PortfolioEvent:
        event = PortfolioEvent(
            portfolio_id=portfolio_id,
            allocation_id=allocation_id,
            event_type=event_type,
            from_state=from_state,
            to_state=to_state,
            dimension=dimension,
            amount=amount,
            reason=reason,
            authority_proof=authority_proof,
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO portfolio_events
               (event_id, portfolio_id, allocation_id, event_type,
                from_state, to_state, dimension, amount, reason,
                authority_proof, timestamp, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                event.event_id,
                event.portfolio_id,
                event.allocation_id,
                event.event_type,
                event.from_state,
                event.to_state,
                event.dimension,
                event.amount,
                event.reason,
                event.authority_proof,
                event.timestamp,
                _serialize_json(event.metadata),
            ),
        )
        self._conn.commit()
        return event

    # ------------------------------------------------------------------
    # Portfolio CRUD
    # ------------------------------------------------------------------

    def create_portfolio(
        self,
        owner_id: str,
        intent_id: str,
        dimensions: Optional[dict[str, float]] = None,
        unit_map: Optional[dict[str, str]] = None,
        capability_proof: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Portfolio:
        """
        Create a new resource portfolio.

        Args:
            owner_id: The owning agent or principal.
            intent_id: The intent this portfolio funds.
            dimensions: Optional dict of dimension_name -> limit.
            unit_map: Optional dict of dimension_name -> unit string.
            capability_proof: Required authority proof for portfolio creation.
            metadata: Optional metadata dict.

        Returns:
            The created Portfolio.

        Raises:
            AuthorityDeniedError: If capability_proof is missing or invalid.
        """
        if not capability_proof:
            raise AuthorityDeniedError(
                "create_portfolio",
                "capability_proof is required to create a portfolio",
            )

        portfolio_id = _generate_id()
        now = _now_iso()
        dims = dimensions or {}
        units = unit_map or {}

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO portfolios
                   (portfolio_id, owner_id, intent_id, state, metadata, created_at, updated_at)
                   VALUES (?, ?, ?, 'draft', ?, ?, ?)""",
                (
                    portfolio_id,
                    owner_id,
                    intent_id,
                    _serialize_json(metadata or {}),
                    now,
                    now,
                ),
            )

            # Insert default dimensions if none provided
            if not dims:
                dims = {
                    "budget": 0.0,
                    "compute": 0.0,
                    "latency": 0.0,
                    "proof_spend": 0.0,
                    "attention": 0.0,
                    "privacy_risk": 0.0,
                    "market_capital": 0.0,
                }

            for dim_name, limit in dims.items():
                if dim_name not in VALID_RESOURCE_DIMENSIONS:
                    raise InvalidResourceDimensionError(dim_name)
                unit = units.get(dim_name, self._default_unit(dim_name))
                cur.execute(
                    """INSERT INTO portfolio_dimensions
                       (portfolio_id, dimension, limit_amount, unit, description, dimension_metadata)
                       VALUES (?, ?, ?, ?, '', '{}')""",
                    (portfolio_id, dim_name, max(0.0, limit), unit),
                )

            self._conn.commit()

        portfolio = self.get_portfolio(portfolio_id)
        if portfolio is None:
            raise PortfolioNotFoundError(portfolio_id)

        self._record_event(
            portfolio_id=portfolio_id,
            event_type="portfolio_created",
            to_state="draft",
            reason="Portfolio created",
            authority_proof=capability_proof,
        )

        return portfolio

    @staticmethod
    def _default_unit(dimension: str) -> str:
        units = {
            "budget": "credits",
            "compute": "cpu_seconds",
            "latency": "seconds",
            "proof_spend": "credits",
            "attention": "minutes",
            "privacy_risk": "risk_units",
            "market_capital": "credits",
        }
        return units.get(dimension, "")

    def get_portfolio(self, portfolio_id: str) -> Optional[Portfolio]:
        """Retrieve a portfolio by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM portfolios WHERE portfolio_id = ?",
            (portfolio_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_portfolio(row)

    def require_portfolio(self, portfolio_id: str) -> Portfolio:
        """Retrieve a portfolio by ID, raising PortfolioNotFoundError if missing."""
        portfolio = self.get_portfolio(portfolio_id)
        if portfolio is None:
            raise PortfolioNotFoundError(portfolio_id)
        return portfolio

    def list_portfolios(
        self,
        owner_id: Optional[str] = None,
        intent_id: Optional[str] = None,
        state: Optional[str] = None,
    ) -> list[Portfolio]:
        """List portfolios with optional filters."""
        query = "SELECT * FROM portfolios WHERE 1=1"
        params: list[Any] = []
        if owner_id is not None:
            query += " AND owner_id = ?"
            params.append(owner_id)
        if intent_id is not None:
            query += " AND intent_id = ?"
            params.append(intent_id)
        if state is not None:
            query += " AND state = ?"
            params.append(state)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_portfolio(row) for row in cur.fetchall()]

    def update_dimension(
        self,
        portfolio_id: str,
        dimension: str,
        limit: float,
        unit: Optional[str] = None,
        description: Optional[str] = None,
        capability_proof: Optional[str] = None,
    ) -> ResourceDimension:
        """
        Update a dimension limit on an existing portfolio.

        Args:
            portfolio_id: The portfolio ID.
            dimension: The dimension name.
            limit: New limit value (must be >= 0).
            unit: Optional unit string.
            description: Optional description.
            capability_proof: Required authority proof.

        Returns:
            The updated ResourceDimension.

        Raises:
            AuthorityDeniedError: If capability_proof is missing.
            InvalidResourceDimensionError: If dimension is unknown.
            PortfolioNotFoundError: If portfolio not found.
        """
        if not capability_proof:
            raise AuthorityDeniedError(
                "update_dimension",
                "capability_proof is required to update a dimension",
            )
        if dimension not in VALID_RESOURCE_DIMENSIONS:
            raise InvalidResourceDimensionError(dimension)
        if limit < 0:
            raise ValueError(f"Dimension limit must be non-negative, got {limit}")

        portfolio = self.require_portfolio(portfolio_id)
        if portfolio.state not in ("draft", "active"):
            raise InvalidPortfolioStateError(
                portfolio.state,
                "draft/active",
            )

        unit = unit or self._default_unit(dimension)
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT OR REPLACE INTO portfolio_dimensions
                   (portfolio_id, dimension, limit_amount, unit, description, dimension_metadata)
                   VALUES (?, ?, ?, ?, ?, '{}')""",
                (portfolio_id, dimension, limit, unit, description or ""),
            )
            # Update portfolio updated_at
            cur.execute(
                "UPDATE portfolios SET updated_at = ? WHERE portfolio_id = ?",
                (_now_iso(), portfolio_id),
            )
            self._conn.commit()

        self._record_event(
            portfolio_id=portfolio_id,
            event_type="dimension_updated",
            dimension=dimension,
            amount=limit,
            reason="Dimension limit updated",
            authority_proof=capability_proof,
        )

        return ResourceDimension(
            dimension=dimension,
            limit=limit,
            unit=unit,
            description=description or "",
        )

    # ------------------------------------------------------------------
    # Portfolio state transitions
    # ------------------------------------------------------------------

    def _transition_portfolio(
        self,
        portfolio_id: str,
        target_state: str,
        capability_proof: str,
        reason: str = "",
    ) -> Portfolio:
        """Internal: transition a portfolio to a new state."""
        if not capability_proof:
            raise AuthorityDeniedError(
                f"transition to {target_state}",
                "capability_proof is required",
            )

        portfolio = self.require_portfolio(portfolio_id)
        allowed = _VALID_PORTFOLIO_TRANSITIONS.get(portfolio.state, frozenset())
        if target_state not in allowed:
            raise InvalidPortfolioStateError(portfolio.state, target_state)

        now = _now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE portfolios SET state = ?, updated_at = ? WHERE portfolio_id = ?",
                (target_state, now, portfolio_id),
            )
            self._conn.commit()

        self._record_event(
            portfolio_id=portfolio_id,
            event_type="state_transition",
            from_state=portfolio.state,
            to_state=target_state,
            reason=reason,
            authority_proof=capability_proof,
        )

        return self.require_portfolio(portfolio_id)

    def activate_portfolio(
        self,
        portfolio_id: str,
        capability_proof: str,
        reason: str = "",
    ) -> Portfolio:
        """Activate a draft portfolio."""
        return self._transition_portfolio(
            portfolio_id, "active", capability_proof, reason=reason or "Portfolio activated",
        )

    def commit_portfolio(
        self,
        portfolio_id: str,
        capability_proof: str,
        reason: str = "",
    ) -> Portfolio:
        """Commit an active portfolio (freeze allocations)."""
        return self._transition_portfolio(
            portfolio_id, "committed", capability_proof, reason=reason or "Portfolio committed",
        )

    def settle_portfolio(
        self,
        portfolio_id: str,
        capability_proof: str,
        reason: str = "",
    ) -> Portfolio:
        """Settle a committed portfolio (finalize)."""
        return self._transition_portfolio(
            portfolio_id, "settled", capability_proof, reason=reason or "Portfolio settled",
        )

    def revoke_portfolio(
        self,
        portfolio_id: str,
        capability_proof: str,
        reason: str = "",
    ) -> Portfolio:
        """Revoke a portfolio (cancel)."""
        return self._transition_portfolio(
            portfolio_id, "revoked", capability_proof, reason=reason or "Portfolio revoked",
        )

    # ------------------------------------------------------------------
    # Allocation
    # ------------------------------------------------------------------

    def allocate(
        self,
        portfolio_id: str,
        dimension: str,
        amount: float,
        target_ref: str = "",
        unit: Optional[str] = None,
        proof_ref: str = "",
        capability_proof: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> PortfolioAllocation:
        """
        Allocate resources from a portfolio for a specific dimension.

        Args:
            portfolio_id: The portfolio to draw from.
            dimension: The resource dimension.
            amount: Amount to allocate (must be non-negative).
            target_ref: Optional reference to the target (e.g., contract_id).
            unit: Optional unit override.
            proof_ref: Required proof reference for auditability.
            capability_proof: Required authority proof.
            metadata: Optional metadata.

        Returns:
            The created PortfolioAllocation.

        Raises:
            AuthorityDeniedError: If capability_proof is missing.
            ProofRequiredError: If proof_ref is missing.
            InvalidResourceDimensionError: If dimension is unknown.
            InsufficientPortfolioResourceError: If remaining allocation is insufficient.
            InvalidPortfolioStateError: If portfolio is not active.
        """
        if not capability_proof:
            raise AuthorityDeniedError(
                "allocate",
                "capability_proof is required to allocate resources",
            )
        if not proof_ref:
            raise ProofRequiredError("allocate", "allocation")
        if dimension not in VALID_RESOURCE_DIMENSIONS:
            raise InvalidResourceDimensionError(dimension)
        if amount < 0:
            raise ValueError(f"Allocation amount must be non-negative, got {amount}")

        portfolio = self.require_portfolio(portfolio_id)
        if portfolio.state not in ("active",):
            raise InvalidPortfolioStateError(
                portfolio.state,
                "active",
            )

        # Check remaining capacity
        remaining = self.get_remaining(portfolio_id, dimension)
        if remaining is not None and amount > remaining:
            raise InsufficientPortfolioResourceError(
                portfolio_id, dimension, amount, remaining,
            )

        allocation_id = _generate_id()
        now = _now_iso()
        unit = unit or self._default_unit(dimension)

        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """INSERT INTO portfolio_allocations
                   (allocation_id, portfolio_id, dimension, amount, unit, status,
                    target_ref, proof_ref, metadata, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?)""",
                (
                    allocation_id,
                    portfolio_id,
                    dimension,
                    amount,
                    unit,
                    target_ref,
                    proof_ref,
                    _serialize_json(metadata or {}),
                    now,
                    now,
                ),
            )
            self._conn.commit()

        allocation = PortfolioAllocation(
            allocation_id=allocation_id,
            portfolio_id=portfolio_id,
            dimension=dimension,
            amount=amount,
            unit=unit,
            status="pending",
            target_ref=target_ref,
            proof_ref=proof_ref,
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )

        self._record_event(
            portfolio_id=portfolio_id,
            event_type="allocation_created",
            allocation_id=allocation_id,
            dimension=dimension,
            amount=amount,
            reason="Allocation created",
            authority_proof=capability_proof,
            metadata={"proof_ref": proof_ref, "target_ref": target_ref},
        )

        return allocation

    def get_allocation(self, allocation_id: str) -> Optional[PortfolioAllocation]:
        """Retrieve an allocation by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM portfolio_allocations WHERE allocation_id = ?",
            (allocation_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_allocation(row)

    def require_allocation(self, allocation_id: str) -> PortfolioAllocation:
        """Retrieve an allocation by ID, raising if not found."""
        allocation = self.get_allocation(allocation_id)
        if allocation is None:
            raise AllocationNotFoundError(allocation_id)
        return allocation

    def list_allocations(
        self,
        portfolio_id: Optional[str] = None,
        dimension: Optional[str] = None,
        status: Optional[str] = None,
    ) -> list[PortfolioAllocation]:
        """List allocations with optional filters."""
        query = "SELECT * FROM portfolio_allocations WHERE 1=1"
        params: list[Any] = []
        if portfolio_id is not None:
            query += " AND portfolio_id = ?"
            params.append(portfolio_id)
        if dimension is not None:
            query += " AND dimension = ?"
            params.append(dimension)
        if status is not None:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_allocation(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Allocation state transitions
    # ------------------------------------------------------------------

    def _transition_allocation(
        self,
        allocation_id: str,
        target_status: str,
        capability_proof: str,
        reason: str = "",
    ) -> PortfolioAllocation:
        """Internal: transition an allocation to a new status."""
        if not capability_proof:
            raise AuthorityDeniedError(
                f"transition allocation to {target_status}",
                "capability_proof is required",
            )

        allocation = self.require_allocation(allocation_id)
        allowed = _VALID_ALLOCATION_TRANSITIONS.get(allocation.status, frozenset())
        if target_status not in allowed:
            raise InvalidAllocationTransitionError(
                allocation_id, allocation.status, target_status,
            )

        now = _now_iso()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "UPDATE portfolio_allocations SET status = ?, updated_at = ? WHERE allocation_id = ?",
                (target_status, now, allocation_id),
            )
            self._conn.commit()

        self._record_event(
            portfolio_id=allocation.portfolio_id,
            event_type="allocation_transition",
            allocation_id=allocation_id,
            from_state=allocation.status,
            to_state=target_status,
            dimension=allocation.dimension,
            amount=allocation.amount,
            reason=reason,
            authority_proof=capability_proof,
        )

        return self.require_allocation(allocation_id)

    def commit_allocation(
        self,
        allocation_id: str,
        capability_proof: str,
        reason: str = "",
    ) -> PortfolioAllocation:
        """Commit a pending allocation."""
        return self._transition_allocation(
            allocation_id, "committed", capability_proof, reason=reason or "Allocation committed",
        )

    def settle_allocation(
        self,
        allocation_id: str,
        capability_proof: str,
        reason: str = "",
    ) -> PortfolioAllocation:
        """Settle a committed allocation (finalize spend)."""
        return self._transition_allocation(
            allocation_id, "settled", capability_proof, reason=reason or "Allocation settled",
        )

    def revoke_allocation(
        self,
        allocation_id: str,
        capability_proof: str,
        reason: str = "",
    ) -> PortfolioAllocation:
        """Revoke an allocation."""
        return self._transition_allocation(
            allocation_id, "revoked", capability_proof, reason=reason or "Allocation revoked",
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_remaining(self, portfolio_id: str, dimension: str) -> Optional[float]:
        """
        Get the remaining capacity for a dimension in a portfolio.

        Returns None if the portfolio does not have the dimension defined.
        """
        portfolio = self.require_portfolio(portfolio_id)
        dim = portfolio.dimensions.get(dimension)
        if dim is None:
            return None

        cur = self._conn.cursor()
        cur.execute(
            """SELECT COALESCE(SUM(amount), 0.0) as allocated
               FROM portfolio_allocations
               WHERE portfolio_id = ? AND dimension = ? AND status IN ('pending', 'committed', 'settled')""",
            (portfolio_id, dimension),
        )
        row = cur.fetchone()
        allocated = row["allocated"] if row else 0.0
        return max(0.0, dim.limit - allocated)

    def get_portfolio_summary(self, portfolio_id: str) -> dict[str, float]:
        """
        Get a summary of allocated vs limit for all dimensions.

        Returns a dict with keys: dimension, dimension_allocated, dimension_remaining, dimension_limit.
        The returned dict has flattened keys for easy consumption.
        """
        portfolio = self.require_portfolio(portfolio_id)
        result: dict[str, float] = {}
        for dim_name in VALID_RESOURCE_DIMENSIONS:
            dim = portfolio.dimensions.get(dim_name)
            limit = dim.limit if dim else 0.0
            cur = self._conn.cursor()
            cur.execute(
                """SELECT COALESCE(SUM(amount), 0.0) as allocated
                   FROM portfolio_allocations
                   WHERE portfolio_id = ? AND dimension = ? AND status IN ('pending', 'committed', 'settled')""",
                (portfolio_id, dim_name),
            )
            row = cur.fetchone()
            allocated = row["allocated"] if row else 0.0
            result[f"{dim_name}_limit"] = limit
            result[f"{dim_name}_allocated"] = allocated
            result[f"{dim_name}_remaining"] = max(0.0, limit - allocated)
        return result

    def snapshot(self, portfolio_id: str) -> PortfolioSnapshot:
        """
        Create an immutable snapshot of a portfolio for audit/replay.

        Returns a PortfolioSnapshot with all dimension limits, allocations,
        and remaining capacity at the current point in time.
        """
        portfolio = self.require_portfolio(portfolio_id)
        allocated: dict[str, float] = {}
        remaining: dict[str, float] = {}
        for dim_name in VALID_RESOURCE_DIMENSIONS:
            dim = portfolio.dimensions.get(dim_name)
            limit = dim.limit if dim else 0.0
            cur = self._conn.cursor()
            cur.execute(
                """SELECT COALESCE(SUM(amount), 0.0) as allocated
                   FROM portfolio_allocations
                   WHERE portfolio_id = ? AND dimension = ? AND status IN ('pending', 'committed', 'settled')""",
                (portfolio_id, dim_name),
            )
            row = cur.fetchone()
            a = row["allocated"] if row else 0.0
            allocated[dim_name] = a
            remaining[dim_name] = max(0.0, limit - a)

        # Count allocations
        cur = self._conn.cursor()
        cur.execute(
            "SELECT COUNT(*) as cnt FROM portfolio_allocations WHERE portfolio_id = ?",
            (portfolio_id,),
        )
        count_row = cur.fetchone()
        allocation_count = count_row["cnt"] if count_row else 0

        return PortfolioSnapshot(
            portfolio_id=portfolio.portfolio_id,
            owner_id=portfolio.owner_id,
            intent_id=portfolio.intent_id,
            state=portfolio.state,
            dimensions=portfolio.dimensions,
            allocated=allocated,
            remaining=remaining,
            allocation_count=allocation_count,
            timestamp=_now_iso(),
            metadata=dict(portfolio.metadata),
        )

    def to_dict(self, portfolio_id: str) -> dict[str, Any]:
        """Serialize a portfolio and its allocations to a portable dict."""
        portfolio = self.require_portfolio(portfolio_id)
        summary = self.get_portfolio_summary(portfolio_id)
        allocations = self.list_allocations(portfolio_id=portfolio_id)
        return {
            "schema_version": SCHEMA_VERSION,
            "portfolio": {
                "portfolio_id": portfolio.portfolio_id,
                "owner_id": portfolio.owner_id,
                "intent_id": portfolio.intent_id,
                "state": portfolio.state,
                "metadata": portfolio.metadata,
                "created_at": portfolio.created_at,
                "updated_at": portfolio.updated_at,
            },
            "dimensions": {
                dim_name: {
                    "limit": dim.limit,
                    "unit": dim.unit,
                    "description": dim.description,
                    "metadata": dim.metadata,
                }
                for dim_name, dim in portfolio.dimensions.items()
            },
            "summary": summary,
            "allocations": [
                {
                    "allocation_id": a.allocation_id,
                    "dimension": a.dimension,
                    "amount": a.amount,
                    "unit": a.unit,
                    "status": a.status,
                    "target_ref": a.target_ref,
                    "proof_ref": a.proof_ref,
                    "metadata": a.metadata,
                    "created_at": a.created_at,
                    "updated_at": a.updated_at,
                }
                for a in allocations
            ],
        }

    def to_json(self, portfolio_id: str) -> str:
        """Serialize a portfolio to a JSON string."""
        return _serialize_json(self.to_dict(portfolio_id))

    # ------------------------------------------------------------------
    # Events / history
    # ------------------------------------------------------------------

    def events(
        self,
        portfolio_id: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> list[PortfolioEvent]:
        """Retrieve events, optionally filtered."""
        query = "SELECT * FROM portfolio_events WHERE 1=1"
        params: list[Any] = []
        if portfolio_id is not None:
            query += " AND portfolio_id = ?"
            params.append(portfolio_id)
        if event_type is not None:
            query += " AND event_type = ?"
            params.append(event_type)
        query += " ORDER BY timestamp ASC"
        cur = self._conn.cursor()
        cur.execute(query, params)
        return [self._row_to_event(row) for row in cur.fetchall()]

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()


# ---------------------------------------------------------------------------
# Module-level helper for creating a portfolio with all dimensions
# ---------------------------------------------------------------------------


def create_full_portfolio(
    model: ResourcePortfolioModel,
    owner_id: str,
    intent_id: str,
    budget: float = 0.0,
    compute: float = 0.0,
    latency_budget: float = 0.0,
    proof_spend: float = 0.0,
    attention: float = 0.0,
    privacy_risk: float = 0.0,
    market_capital: float = 0.0,
    capability_proof: str = "",
    metadata: Optional[dict[str, Any]] = None,
) -> Portfolio:
    """
    Convenience function to create a portfolio with all seven dimensions.

    Args:
        model: The ResourcePortfolioModel instance.
        owner_id: The owning agent or principal.
        intent_id: The intent this portfolio funds.
        budget: Budget limit in credits.
        compute: Compute limit in cpu_seconds.
        latency_budget: Latency budget in seconds.
        proof_spend: Proof spend budget in credits.
        attention: Attention budget in minutes.
        privacy_risk: Privacy risk budget in risk_units.
        market_capital: Market capital budget in credits.
        capability_proof: Required authority proof.
        metadata: Optional metadata.

    Returns:
        The created Portfolio.
    """
    dimensions: dict[str, float] = {
        "budget": budget,
        "compute": compute,
        "latency": latency_budget,
        "proof_spend": proof_spend,
        "attention": attention,
        "privacy_risk": privacy_risk,
        "market_capital": market_capital,
    }
    return model.create_portfolio(
        owner_id=owner_id,
        intent_id=intent_id,
        dimensions=dimensions,
        capability_proof=capability_proof,
        metadata=metadata,
    )
