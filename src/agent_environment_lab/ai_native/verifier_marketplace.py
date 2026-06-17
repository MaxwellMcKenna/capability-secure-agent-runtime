"""
Verifier Marketplace: allow agents to request external verifier work through contracts.

Provides VerifierContract, VerifierMarketplaceRequest, VerifierMarketplaceOffer,
and a SQLite-backed VerifierMarketplace for managing the lifecycle of verifier
work requests and offers.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_REQUEST_STATES = frozenset({
    "open",
    "offered",
    "accepted",
    "running",
    "completed",
    "failed",
    "cancelled",
})

VALID_OFFER_STATES = frozenset({
    "pending",
    "accepted",
    "rejected",
    "withdrawn",
})

# Legal transitions for request state
REQUEST_TRANSITIONS: dict[str, set[str]] = {
    "open": {"offered", "cancelled"},
    "offered": {"accepted", "cancelled"},
    "accepted": {"running", "cancelled"},
    "running": {"completed", "failed"},
    "completed": set(),
    "failed": set(),
    "cancelled": set(),
}

# Legal transitions for offer state
OFFER_TRANSITIONS: dict[str, set[str]] = {
    "pending": {"accepted", "rejected", "withdrawn"},
    "accepted": set(),
    "rejected": set(),
    "withdrawn": set(),
}


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class VerifierMarketplaceError(Exception):
    """Base exception for verifier marketplace errors."""
    pass


class InvalidStateTransitionError(VerifierMarketplaceError):
    """Raised when an invalid state transition is attempted."""
    pass


class NotFoundError(VerifierMarketplaceError):
    """Raised when a request or offer is not found."""
    pass


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class VerifierMarketplaceRequest:
    """A request for external verifier work."""
    request_id: str = ""
    requester_id: str = ""
    verifier_type: str = "command"  # command, python_callable_name, static_check
    description: str = ""
    required_capabilities: list[str] = field(default_factory=list)
    max_price: float = 0.0
    currency: str = "FCT"
    deadline: str = ""
    state: str = "open"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.request_id:
            self.request_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class VerifierMarketplaceOffer:
    """An offer to fulfill a verifier marketplace request."""
    offer_id: str = ""
    request_id: str = ""
    provider_id: str = ""
    price: float = 0.0
    currency: str = "FCT"
    estimated_duration: float = 0.0  # seconds
    state: str = "pending"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.offer_id:
            self.offer_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


@dataclass
class VerifierContract:
    """A contract between requester and provider for verifier work."""
    contract_id: str = ""
    request_id: str = ""
    offer_id: str = ""
    requester_id: str = ""
    provider_id: str = ""
    verifier_type: str = ""
    description: str = ""
    price: float = 0.0
    currency: str = "FCT"
    state: str = "active"  # active, completed, failed, disputed
    result: Optional[dict[str, Any]] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if not self.contract_id:
            self.contract_id = str(uuid.uuid4())
        if not self.created_at:
            self.created_at = _now_iso()
        if not self.updated_at:
            self.updated_at = self.created_at


# ---------------------------------------------------------------------------
# VerifierMarketplace
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


class VerifierMarketplace:
    """
    SQLite-backed marketplace for verifier work requests and offers.

    Allows agents to:
    - Create verifier work requests
    - Browse open requests
    - Submit offers on requests
    - Accept offers and create contracts
    - Track contract lifecycle
    """

    def __init__(self, db_path: str = ":memory:"):
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS verifier_requests (
                request_id TEXT PRIMARY KEY,
                requester_id TEXT NOT NULL,
                verifier_type TEXT NOT NULL DEFAULT 'command',
                description TEXT NOT NULL DEFAULT '',
                required_capabilities TEXT NOT NULL DEFAULT '[]',
                max_price REAL NOT NULL DEFAULT 0.0,
                currency TEXT NOT NULL DEFAULT 'FCT',
                deadline TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'open',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS verifier_offers (
                offer_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                provider_id TEXT NOT NULL,
                price REAL NOT NULL DEFAULT 0.0,
                currency TEXT NOT NULL DEFAULT 'FCT',
                estimated_duration REAL NOT NULL DEFAULT 0.0,
                state TEXT NOT NULL DEFAULT 'pending',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (request_id) REFERENCES verifier_requests(request_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_offers_request_id
            ON verifier_offers(request_id)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS verifier_contracts (
                contract_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                offer_id TEXT NOT NULL,
                requester_id TEXT NOT NULL,
                provider_id TEXT NOT NULL,
                verifier_type TEXT NOT NULL DEFAULT 'command',
                description TEXT NOT NULL DEFAULT '',
                price REAL NOT NULL DEFAULT 0.0,
                currency TEXT NOT NULL DEFAULT 'FCT',
                state TEXT NOT NULL DEFAULT 'active',
                result TEXT,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (request_id) REFERENCES verifier_requests(request_id),
                FOREIGN KEY (offer_id) REFERENCES verifier_offers(offer_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_contracts_request_id
            ON verifier_contracts(request_id)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_contracts_provider_id
            ON verifier_contracts(provider_id)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # Request management
    # ------------------------------------------------------------------

    def create_request(
        self,
        requester_id: str,
        verifier_type: str = "command",
        description: str = "",
        required_capabilities: Optional[list[str]] = None,
        max_price: float = 0.0,
        currency: str = "FCT",
        deadline: str = "",
        metadata: Optional[dict[str, Any]] = None,
        request_id: Optional[str] = None,
    ) -> VerifierMarketplaceRequest:
        """Create a new verifier work request."""
        if request_id is None:
            request_id = _generate_id()
        else:
            cur = self._conn.cursor()
            cur.execute("SELECT 1 FROM verifier_requests WHERE request_id = ?", (request_id,))
            if cur.fetchone() is not None:
                raise ValueError(f"Request with id '{request_id}' already exists")

        now = _now_iso()
        caps_json = json.dumps(required_capabilities or [], sort_keys=True)
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO verifier_requests
               (request_id, requester_id, verifier_type, description,
                required_capabilities, max_price, currency, deadline,
                state, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?)""",
            (
                request_id,
                requester_id,
                verifier_type,
                description,
                caps_json,
                max_price,
                currency,
                deadline,
                meta_json,
                now,
                now,
            ),
        )
        self._conn.commit()
        return VerifierMarketplaceRequest(
            request_id=request_id,
            requester_id=requester_id,
            verifier_type=verifier_type,
            description=description,
            required_capabilities=required_capabilities or [],
            max_price=max_price,
            currency=currency,
            deadline=deadline,
            state="open",
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )

    def get_request(self, request_id: str) -> Optional[VerifierMarketplaceRequest]:
        """Retrieve a request by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM verifier_requests WHERE request_id = ?", (request_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_request(row)

    def require_request(self, request_id: str) -> VerifierMarketplaceRequest:
        """Retrieve a request by ID, raising NotFoundError if not found."""
        req = self.get_request(request_id)
        if req is None:
            raise NotFoundError(f"Request '{request_id}' not found")
        return req

    def list_requests(
        self,
        state: Optional[str] = None,
        requester_id: Optional[str] = None,
    ) -> list[VerifierMarketplaceRequest]:
        """List requests, optionally filtered by state and/or requester_id."""
        cur = self._conn.cursor()
        conditions: list[str] = []
        params: list[Any] = []
        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        if requester_id is not None:
            conditions.append("requester_id = ?")
            params.append(requester_id)
        where = ""
        if conditions:
            where = "WHERE " + " AND ".join(conditions)
        cur.execute(f"SELECT * FROM verifier_requests {where} ORDER BY created_at DESC", params)
        return [self._row_to_request(row) for row in cur.fetchall()]

    def _row_to_request(self, row: sqlite3.Row) -> VerifierMarketplaceRequest:
        return VerifierMarketplaceRequest(
            request_id=row["request_id"],
            requester_id=row["requester_id"],
            verifier_type=row["verifier_type"],
            description=row["description"],
            required_capabilities=json.loads(row["required_capabilities"]),
            max_price=row["max_price"],
            currency=row["currency"],
            deadline=row["deadline"],
            state=row["state"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _transition_request(self, request_id: str, new_state: str) -> VerifierMarketplaceRequest:
        """Transition a request to a new state, validating the transition."""
        req = self.require_request(request_id)
        allowed = REQUEST_TRANSITIONS.get(req.state, set())
        if new_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition request '{request_id}' from '{req.state}' to '{new_state}'. "
                f"Allowed: {sorted(allowed)}"
            )
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE verifier_requests SET state = ?, updated_at = ? WHERE request_id = ?",
            (new_state, now, request_id),
        )
        self._conn.commit()
        req.state = new_state
        req.updated_at = now
        return req

    def cancel_request(self, request_id: str) -> VerifierMarketplaceRequest:
        """Cancel an open or offered request."""
        return self._transition_request(request_id, "cancelled")

    # ------------------------------------------------------------------
    # Offer management
    # ------------------------------------------------------------------

    def create_offer(
        self,
        request_id: str,
        provider_id: str,
        price: float = 0.0,
        currency: str = "FCT",
        estimated_duration: float = 0.0,
        metadata: Optional[dict[str, Any]] = None,
        offer_id: Optional[str] = None,
    ) -> VerifierMarketplaceOffer:
        """Create an offer on a request. The request must be in 'open' state."""
        req = self.require_request(request_id)
        if req.state != "open":
            raise InvalidStateTransitionError(
                f"Cannot create offer on request '{request_id}' in state '{req.state}'. "
                "Request must be 'open'."
            )

        if offer_id is None:
            offer_id = _generate_id()
        else:
            cur = self._conn.cursor()
            cur.execute("SELECT 1 FROM verifier_offers WHERE offer_id = ?", (offer_id,))
            if cur.fetchone() is not None:
                raise ValueError(f"Offer with id '{offer_id}' already exists")

        now = _now_iso()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO verifier_offers
               (offer_id, request_id, provider_id, price, currency,
                estimated_duration, state, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)""",
            (
                offer_id,
                request_id,
                provider_id,
                price,
                currency,
                estimated_duration,
                meta_json,
                now,
                now,
            ),
        )
        self._conn.commit()

        # Transition request to 'offered' state
        self._transition_request(request_id, "offered")

        return VerifierMarketplaceOffer(
            offer_id=offer_id,
            request_id=request_id,
            provider_id=provider_id,
            price=price,
            currency=currency,
            estimated_duration=estimated_duration,
            state="pending",
            metadata=metadata or {},
            created_at=now,
            updated_at=now,
        )

    def get_offer(self, offer_id: str) -> Optional[VerifierMarketplaceOffer]:
        """Retrieve an offer by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM verifier_offers WHERE offer_id = ?", (offer_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_offer(row)

    def require_offer(self, offer_id: str) -> VerifierMarketplaceOffer:
        """Retrieve an offer by ID, raising NotFoundError if not found."""
        offer = self.get_offer(offer_id)
        if offer is None:
            raise NotFoundError(f"Offer '{offer_id}' not found")
        return offer

    def list_offers(
        self,
        request_id: Optional[str] = None,
        provider_id: Optional[str] = None,
        state: Optional[str] = None,
    ) -> list[VerifierMarketplaceOffer]:
        """List offers, optionally filtered."""
        cur = self._conn.cursor()
        conditions: list[str] = []
        params: list[Any] = []
        if request_id is not None:
            conditions.append("request_id = ?")
            params.append(request_id)
        if provider_id is not None:
            conditions.append("provider_id = ?")
            params.append(provider_id)
        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        where = ""
        if conditions:
            where = "WHERE " + " AND ".join(conditions)
        cur.execute(f"SELECT * FROM verifier_offers {where} ORDER BY created_at DESC", params)
        return [self._row_to_offer(row) for row in cur.fetchall()]

    def _row_to_offer(self, row: sqlite3.Row) -> VerifierMarketplaceOffer:
        return VerifierMarketplaceOffer(
            offer_id=row["offer_id"],
            request_id=row["request_id"],
            provider_id=row["provider_id"],
            price=row["price"],
            currency=row["currency"],
            estimated_duration=row["estimated_duration"],
            state=row["state"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _transition_offer(self, offer_id: str, new_state: str) -> VerifierMarketplaceOffer:
        """Transition an offer to a new state, validating the transition."""
        offer = self.require_offer(offer_id)
        allowed = OFFER_TRANSITIONS.get(offer.state, set())
        if new_state not in allowed:
            raise InvalidStateTransitionError(
                f"Cannot transition offer '{offer_id}' from '{offer.state}' to '{new_state}'. "
                f"Allowed: {sorted(allowed)}"
            )
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE verifier_offers SET state = ?, updated_at = ? WHERE offer_id = ?",
            (new_state, now, offer_id),
        )
        self._conn.commit()
        offer.state = new_state
        offer.updated_at = now
        return offer

    def accept_offer(self, offer_id: str) -> VerifierContract:
        """Accept an offer and create a contract.

        Transitions the offer to 'accepted', the request to 'accepted',
        and creates a VerifierContract in 'active' state.
        """
        offer = self.require_offer(offer_id)
        if offer.state != "pending":
            raise InvalidStateTransitionError(
                f"Cannot accept offer '{offer_id}' in state '{offer.state}'. "
                "Offer must be 'pending'."
            )

        req = self.require_request(offer.request_id)
        if req.state not in ("offered", "open"):
            raise InvalidStateTransitionError(
                f"Cannot accept offer on request '{offer.request_id}' in state '{req.state}'. "
                "Request must be 'offered' or 'open'."
            )

        # Transition offer to accepted
        self._transition_offer(offer_id, "accepted")

        # Transition request to accepted
        self._transition_request(offer.request_id, "accepted")

        # Create contract
        now = _now_iso()
        contract_id = _generate_id()
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO verifier_contracts
               (contract_id, request_id, offer_id, requester_id, provider_id,
                verifier_type, description, price, currency, state,
                result, metadata, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', NULL, ?, ?, ?)""",
            (
                contract_id,
                offer.request_id,
                offer_id,
                req.requester_id,
                offer.provider_id,
                req.verifier_type,
                req.description,
                offer.price,
                offer.currency,
                json.dumps({}),
                now,
                now,
            ),
        )
        self._conn.commit()

        return VerifierContract(
            contract_id=contract_id,
            request_id=offer.request_id,
            offer_id=offer_id,
            requester_id=req.requester_id,
            provider_id=offer.provider_id,
            verifier_type=req.verifier_type,
            description=req.description,
            price=offer.price,
            currency=offer.currency,
            state="active",
            result=None,
            metadata={},
            created_at=now,
            updated_at=now,
        )

    def reject_offer(self, offer_id: str) -> VerifierMarketplaceOffer:
        """Reject a pending offer."""
        return self._transition_offer(offer_id, "rejected")

    def withdraw_offer(self, offer_id: str) -> VerifierMarketplaceOffer:
        """Withdraw a pending offer."""
        return self._transition_offer(offer_id, "withdrawn")

    # ------------------------------------------------------------------
    # Contract management
    # ------------------------------------------------------------------

    def get_contract(self, contract_id: str) -> Optional[VerifierContract]:
        """Retrieve a contract by ID."""
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM verifier_contracts WHERE contract_id = ?", (contract_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_contract(row)

    def require_contract(self, contract_id: str) -> VerifierContract:
        """Retrieve a contract by ID, raising NotFoundError if not found."""
        contract = self.get_contract(contract_id)
        if contract is None:
            raise NotFoundError(f"Contract '{contract_id}' not found")
        return contract

    def list_contracts(
        self,
        requester_id: Optional[str] = None,
        provider_id: Optional[str] = None,
        state: Optional[str] = None,
    ) -> list[VerifierContract]:
        """List contracts, optionally filtered."""
        cur = self._conn.cursor()
        conditions: list[str] = []
        params: list[Any] = []
        if requester_id is not None:
            conditions.append("requester_id = ?")
            params.append(requester_id)
        if provider_id is not None:
            conditions.append("provider_id = ?")
            params.append(provider_id)
        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        where = ""
        if conditions:
            where = "WHERE " + " AND ".join(conditions)
        cur.execute(f"SELECT * FROM verifier_contracts {where} ORDER BY created_at DESC", params)
        return [self._row_to_contract(row) for row in cur.fetchall()]

    def _row_to_contract(self, row: sqlite3.Row) -> VerifierContract:
        result_raw = row["result"]
        result: Optional[dict[str, Any]] = None
        if result_raw is not None:
            try:
                result = json.loads(result_raw)
            except (json.JSONDecodeError, TypeError):
                result = None
        return VerifierContract(
            contract_id=row["contract_id"],
            request_id=row["request_id"],
            offer_id=row["offer_id"],
            requester_id=row["requester_id"],
            provider_id=row["provider_id"],
            verifier_type=row["verifier_type"],
            description=row["description"],
            price=row["price"],
            currency=row["currency"],
            state=row["state"],
            result=result,
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def complete_contract(
        self,
        contract_id: str,
        result: dict[str, Any],
    ) -> VerifierContract:
        """Mark a contract as completed with a result."""
        contract = self.require_contract(contract_id)
        if contract.state != "active":
            raise InvalidStateTransitionError(
                f"Cannot complete contract '{contract_id}' in state '{contract.state}'. "
                "Contract must be 'active'."
            )
        now = _now_iso()
        result_json = json.dumps(result, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE verifier_contracts SET state = 'completed', result = ?, updated_at = ? WHERE contract_id = ?",
            (result_json, now, contract_id),
        )
        # Transition request to completed
        self._transition_request(contract.request_id, "completed")
        self._conn.commit()
        contract.state = "completed"
        contract.result = result
        contract.updated_at = now
        return contract

    def fail_contract(
        self,
        contract_id: str,
        reason: str = "",
    ) -> VerifierContract:
        """Mark a contract as failed."""
        contract = self.require_contract(contract_id)
        if contract.state != "active":
            raise InvalidStateTransitionError(
                f"Cannot fail contract '{contract_id}' in state '{contract.state}'. "
                "Contract must be 'active'."
            )
        now = _now_iso()
        result = {"error": reason} if reason else {}
        result_json = json.dumps(result, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE verifier_contracts SET state = 'failed', result = ?, updated_at = ? WHERE contract_id = ?",
            (result_json, now, contract_id),
        )
        # Transition request to failed
        self._transition_request(contract.request_id, "failed")
        self._conn.commit()
        contract.state = "failed"
        contract.result = result
        contract.updated_at = now
        return contract

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
