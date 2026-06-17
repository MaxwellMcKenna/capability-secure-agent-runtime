"""
Auction mechanisms: fixed price, reverse auction, and quality-weighted selection.

Provides dataclasses and functions for creating, managing, and resolving
auctions with explicit state transitions and policy/capability inputs.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class AuctionError(Exception):
    """Base exception for auction errors."""
    pass


class InvalidStateError(AuctionError):
    """Raised when an operation is invalid for the current auction state."""
    pass


class InsufficientAuthorityError(AuctionError):
    """Raised when required authority/capability is missing."""
    pass


class InvalidBidError(AuctionError):
    """Raised when a bid is invalid."""
    pass


# ---------------------------------------------------------------------------
# Auction types
# ---------------------------------------------------------------------------


class AuctionType:
    """Enum-like constants for auction types."""
    FIXED_PRICE = "fixed_price"
    REVERSE = "reverse"
    QUALITY_WEIGHTED = "quality_weighted"


VALID_AUCTION_TYPES = frozenset({
    AuctionType.FIXED_PRICE,
    AuctionType.REVERSE,
    AuctionType.QUALITY_WEIGHTED,
})


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------


VALID_STATES = frozenset({
    "draft",
    "open",
    "closed",
    "awarded",
    "cancelled",
})

TRANSITIONS: dict[str, set[str]] = {
    "draft": {"open", "cancelled"},
    "open": {"closed", "cancelled"},
    "closed": {"awarded", "cancelled"},
    "awarded": set(),
    "cancelled": set(),
}


def _validate_transition(current: str, next_state: str) -> None:
    allowed = TRANSITIONS.get(current, set())
    if next_state not in allowed:
        raise InvalidStateError(
            f"Invalid transition from '{current}' to '{next_state}'. "
            f"Allowed: {sorted(allowed)}"
        )


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class AuctionBid:
    """A bid in an auction."""
    bid_id: str
    auction_id: str
    bidder_id: str
    price: float
    currency: str
    quality_score: float = 0.0  # 0.0 to 1.0 for quality-weighted
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = "placed"
    created_at: str = ""


@dataclass
class AuctionEvent:
    """An event in an auction lifecycle."""
    kind: str
    ts: str
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class Auction:
    """An auction listing with state machine."""
    auction_id: str
    auction_type: str
    seller_id: str
    title: str
    description: str
    reserve_price: float  # For fixed price: the price; for reverse: max budget; for quality-weighted: base price
    currency: str
    required_capabilities: list[str]
    verifier: str
    state: str
    winner_id: str = ""
    winning_bid_id: str = ""
    created_at: str = ""
    updated_at: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Quality-weighted selection function
# ---------------------------------------------------------------------------


def select_quality_weighted_winner(
    bids: list[AuctionBid],
    price_weight: float = 0.5,
    quality_weight: float = 0.5,
) -> Optional[AuctionBid]:
    """Select the best bid using a weighted score of price and quality.

    For each bid, score = quality_weight * quality_score - price_weight * (price / max_price)
    where max_price is the maximum price among all bids (to normalize).

    Args:
        bids: List of bids to evaluate.
        price_weight: Weight for price component (lower price is better).
        quality_weight: Weight for quality component (higher quality is better).

    Returns:
        The winning bid, or None if no bids.
    """
    if not bids:
        return None

    max_price = max(b.price for b in bids)
    if max_price <= 0:
        max_price = 1.0  # Avoid division by zero

    best_bid: Optional[AuctionBid] = None
    best_score: float = -float("inf")

    for bid in bids:
        price_component = bid.price / max_price
        score = quality_weight * bid.quality_score - price_weight * price_component
        if score > best_score:
            best_score = score
            best_bid = bid

    return best_bid


# ---------------------------------------------------------------------------
# AuctionStore
# ---------------------------------------------------------------------------


class AuctionStore:
    """SQLite-backed store for auctions, bids, and events."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS auctions (
                auction_id TEXT PRIMARY KEY,
                auction_type TEXT NOT NULL,
                seller_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                reserve_price REAL NOT NULL DEFAULT 0.0,
                currency TEXT NOT NULL DEFAULT 'FCT',
                required_capabilities TEXT NOT NULL DEFAULT '[]',
                verifier TEXT NOT NULL DEFAULT '',
                state TEXT NOT NULL DEFAULT 'draft',
                winner_id TEXT NOT NULL DEFAULT '',
                winning_bid_id TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS auction_bids (
                bid_id TEXT PRIMARY KEY,
                auction_id TEXT NOT NULL,
                bidder_id TEXT NOT NULL,
                price REAL NOT NULL DEFAULT 0.0,
                currency TEXT NOT NULL DEFAULT 'FCT',
                quality_score REAL NOT NULL DEFAULT 0.0,
                metadata TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'placed',
                created_at TEXT NOT NULL,
                FOREIGN KEY (auction_id) REFERENCES auctions(auction_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_auction_bids_auction_id
            ON auction_bids(auction_id)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS auction_events (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                auction_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                ts TEXT NOT NULL,
                data TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (auction_id) REFERENCES auctions(auction_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_auction_events_auction_id
            ON auction_events(auction_id)
        """)
        self._conn.commit()

    def _row_to_auction(self, row: sqlite3.Row) -> Auction:
        return Auction(
            auction_id=row["auction_id"],
            auction_type=row["auction_type"],
            seller_id=row["seller_id"],
            title=row["title"],
            description=row["description"],
            reserve_price=row["reserve_price"],
            currency=row["currency"],
            required_capabilities=json.loads(row["required_capabilities"]),
            verifier=row["verifier"],
            state=row["state"],
            winner_id=row["winner_id"],
            winning_bid_id=row["winning_bid_id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_bid(self, row: sqlite3.Row) -> AuctionBid:
        return AuctionBid(
            bid_id=row["bid_id"],
            auction_id=row["auction_id"],
            bidder_id=row["bidder_id"],
            price=row["price"],
            currency=row["currency"],
            quality_score=row["quality_score"],
            metadata=json.loads(row["metadata"]),
            status=row["status"],
            created_at=row["created_at"],
        )

    def _append_event(self, auction_id: str, kind: str, data: dict[str, Any] | None = None) -> AuctionEvent:
        now = _now_iso()
        data_json = json.dumps(data or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO auction_events (auction_id, kind, ts, data) VALUES (?, ?, ?, ?)",
            (auction_id, kind, now, data_json),
        )
        self._conn.commit()
        return AuctionEvent(kind=kind, ts=now, data=data or {})

    # -----------------------------------------------------------------------
    # Auction CRUD
    # -----------------------------------------------------------------------

    def create_auction(
        self,
        auction_type: str,
        seller_id: str,
        title: str,
        description: str = "",
        reserve_price: float = 0.0,
        currency: str = "FCT",
        required_capabilities: list[str] | None = None,
        verifier: str = "",
        metadata: dict[str, Any] | None = None,
        auction_id: str | None = None,
    ) -> Auction:
        if auction_type not in VALID_AUCTION_TYPES:
            raise ValueError(f"Invalid auction type: {auction_type!r}. Valid: {sorted(VALID_AUCTION_TYPES)}")

        if auction_id is None:
            auction_id = _generate_id()
        else:
            cur = self._conn.cursor()
            cur.execute("SELECT 1 FROM auctions WHERE auction_id = ?", (auction_id,))
            if cur.fetchone() is not None:
                raise ValueError(f"Auction with id '{auction_id}' already exists")

        now = _now_iso()
        caps_json = json.dumps(required_capabilities or [], sort_keys=True)
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO auctions
               (auction_id, auction_type, seller_id, title, description, reserve_price,
                currency, required_capabilities, verifier, state, created_at, updated_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'draft', ?, ?, ?)""",
            (
                auction_id,
                auction_type,
                seller_id,
                title,
                description,
                reserve_price,
                currency,
                caps_json,
                verifier,
                now,
                now,
                meta_json,
            ),
        )
        self._conn.commit()
        self._append_event(auction_id, "auction.created", {
            "auction_type": auction_type,
            "seller_id": seller_id,
            "title": title,
            "reserve_price": reserve_price,
            "currency": currency,
        })
        return Auction(
            auction_id=auction_id,
            auction_type=auction_type,
            seller_id=seller_id,
            title=title,
            description=description,
            reserve_price=reserve_price,
            currency=currency,
            required_capabilities=required_capabilities or [],
            verifier=verifier,
            state="draft",
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )

    def get_auction(self, auction_id: str) -> Auction | None:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM auctions WHERE auction_id = ?", (auction_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_auction(row)

    def require_auction(self, auction_id: str) -> Auction:
        auction = self.get_auction(auction_id)
        if auction is None:
            raise KeyError(f"Auction with id '{auction_id}' not found")
        return auction

    def list_auctions(self, state: str | None = None, seller_id: str | None = None) -> list[Auction]:
        cur = self._conn.cursor()
        conditions: list[str] = []
        params: list[Any] = []
        if state is not None:
            conditions.append("state = ?")
            params.append(state)
        if seller_id is not None:
            conditions.append("seller_id = ?")
            params.append(seller_id)
        where = ""
        if conditions:
            where = "WHERE " + " AND ".join(conditions)
        cur.execute(f"SELECT * FROM auctions {where} ORDER BY created_at", params)
        return [self._row_to_auction(row) for row in cur.fetchall()]

    # -----------------------------------------------------------------------
    # State transitions
    # -----------------------------------------------------------------------

    def open_auction(self, auction_id: str) -> Auction:
        auction = self.require_auction(auction_id)
        _validate_transition(auction.state, "open")
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE auctions SET state = 'open', updated_at = ? WHERE auction_id = ?",
            (now, auction_id),
        )
        self._conn.commit()
        self._append_event(auction_id, "auction.opened", {
            "from": auction.state,
            "to": "open",
        })
        auction.state = "open"
        auction.updated_at = now
        return auction

    def close_auction(self, auction_id: str) -> Auction:
        auction = self.require_auction(auction_id)
        _validate_transition(auction.state, "closed")
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE auctions SET state = 'closed', updated_at = ? WHERE auction_id = ?",
            (now, auction_id),
        )
        self._conn.commit()
        self._append_event(auction_id, "auction.closed", {
            "from": auction.state,
            "to": "closed",
        })
        auction.state = "closed"
        auction.updated_at = now
        return auction

    def cancel_auction(self, auction_id: str) -> Auction:
        auction = self.require_auction(auction_id)
        _validate_transition(auction.state, "cancelled")
        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE auctions SET state = 'cancelled', updated_at = ? WHERE auction_id = ?",
            (now, auction_id),
        )
        self._conn.commit()
        self._append_event(auction_id, "auction.cancelled", {
            "from": auction.state,
            "to": "cancelled",
        })
        auction.state = "cancelled"
        auction.updated_at = now
        return auction

    # -----------------------------------------------------------------------
    # Bidding
    # -----------------------------------------------------------------------

    def place_bid(
        self,
        auction_id: str,
        bidder_id: str,
        price: float,
        currency: str | None = None,
        quality_score: float = 0.0,
        metadata: dict[str, Any] | None = None,
        authority_check: Callable[[str, str, str], bool] | None = None,
    ) -> AuctionBid:
        auction = self.require_auction(auction_id)
        if auction.state != "open":
            raise InvalidStateError(
                f"Cannot place bid on auction '{auction_id}' in state '{auction.state}'. Must be 'open'."
            )

        # Authority check: bidder must have required capabilities
        if authority_check is not None:
            for cap in auction.required_capabilities:
                if not authority_check(bidder_id, cap, auction_id):
                    raise InsufficientAuthorityError(
                        f"Bidder '{bidder_id}' lacks required capability '{cap}' for auction '{auction_id}'"
                    )

        bid_currency = currency if currency is not None else auction.currency

        # Validate based on auction type
        if auction.auction_type == AuctionType.FIXED_PRICE:
            if price != auction.reserve_price:
                raise InvalidBidError(
                    f"Fixed price auction requires price exactly {auction.reserve_price}, got {price}"
                )
        elif auction.auction_type == AuctionType.REVERSE:
            if price > auction.reserve_price:
                raise InvalidBidError(
                    f"Reverse auction bid price {price} exceeds reserve price {auction.reserve_price}"
                )
            if price <= 0:
                raise InvalidBidError("Reverse auction bid price must be positive")
        elif auction.auction_type == AuctionType.QUALITY_WEIGHTED:
            if price <= 0:
                raise InvalidBidError("Quality-weighted auction bid price must be positive")
            if not (0.0 <= quality_score <= 1.0):
                raise InvalidBidError(f"Quality score must be between 0.0 and 1.0, got {quality_score}")

        now = _now_iso()
        bid_id = _generate_id()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO auction_bids
               (bid_id, auction_id, bidder_id, price, currency, quality_score, metadata, status, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'placed', ?)""",
            (bid_id, auction_id, bidder_id, price, bid_currency, quality_score, meta_json, now),
        )
        self._conn.commit()
        self._append_event(auction_id, "bid.placed", {
            "bid_id": bid_id,
            "bidder_id": bidder_id,
            "price": price,
            "currency": bid_currency,
            "quality_score": quality_score,
        })
        return AuctionBid(
            bid_id=bid_id,
            auction_id=auction_id,
            bidder_id=bidder_id,
            price=price,
            currency=bid_currency,
            quality_score=quality_score,
            metadata=metadata or {},
            status="placed",
            created_at=now,
        )

    def get_bid(self, bid_id: str) -> AuctionBid | None:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM auction_bids WHERE bid_id = ?", (bid_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_bid(row)

    def require_bid(self, bid_id: str) -> AuctionBid:
        bid = self.get_bid(bid_id)
        if bid is None:
            raise KeyError(f"Bid with id '{bid_id}' not found")
        return bid

    def list_bids(self, auction_id: str) -> list[AuctionBid]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM auction_bids WHERE auction_id = ? ORDER BY created_at",
            (auction_id,),
        )
        return [self._row_to_bid(row) for row in cur.fetchall()]

    # -----------------------------------------------------------------------
    # Awarding
    # -----------------------------------------------------------------------

    def award_winner(
        self,
        auction_id: str,
        winner_bid_id: str | None = None,
        authority_check: Callable[[str, str, str], bool] | None = None,
    ) -> Auction:
        """Award the auction to a winning bid.

        For fixed price and reverse auctions, the lowest price bid wins.
        For quality-weighted auctions, the quality-weighted score determines the winner.

        Args:
            auction_id: The auction to award.
            winner_bid_id: Optional specific bid to award. If None, auto-select.
            authority_check: Optional authority check for the seller.

        Returns:
            The updated Auction with winner info.
        """
        auction = self.require_auction(auction_id)
        _validate_transition(auction.state, "awarded")

        # Authority check for seller
        if authority_check is not None:
            if not authority_check(auction.seller_id, "award", auction_id):
                raise InsufficientAuthorityError(
                    f"Seller '{auction.seller_id}' lacks authority to award auction '{auction_id}'"
                )

        bids = self.list_bids(auction_id)
        placed_bids = [b for b in bids if b.status == "placed"]

        if not placed_bids:
            raise InvalidBidError(f"No placed bids to award for auction '{auction_id}'")

        if winner_bid_id is not None:
            # Use specified bid
            winning_bid = self.require_bid(winner_bid_id)
            if winning_bid.auction_id != auction_id:
                raise InvalidBidError(f"Bid '{winner_bid_id}' does not belong to auction '{auction_id}'")
            if winning_bid.status != "placed":
                raise InvalidBidError(f"Bid '{winner_bid_id}' is not in 'placed' status")
        else:
            # Auto-select based on auction type
            if auction.auction_type == AuctionType.FIXED_PRICE:
                # First placed bid wins (or could be random; here we pick first)
                winning_bid = placed_bids[0]
            elif auction.auction_type == AuctionType.REVERSE:
                # Lowest price wins
                winning_bid = min(placed_bids, key=lambda b: b.price)
            elif auction.auction_type == AuctionType.QUALITY_WEIGHTED:
                # Quality-weighted selection
                selected = select_quality_weighted_winner(placed_bids)
                if selected is None:
                    raise InvalidBidError("Quality-weighted selection returned no winner")
                winning_bid = selected
            else:
                raise ValueError(f"Unknown auction type: {auction.auction_type}")

        now = _now_iso()
        cur = self._conn.cursor()

        # Mark winning bid as accepted
        cur.execute(
            "UPDATE auction_bids SET status = 'accepted' WHERE bid_id = ?",
            (winning_bid.bid_id,),
        )

        # Mark other placed bids as rejected
        for bid in placed_bids:
            if bid.bid_id != winning_bid.bid_id:
                cur.execute(
                    "UPDATE auction_bids SET status = 'rejected' WHERE bid_id = ?",
                    (bid.bid_id,),
                )

        # Update auction
        cur.execute(
            """UPDATE auctions
               SET state = 'awarded', winner_id = ?, winning_bid_id = ?, updated_at = ?
               WHERE auction_id = ?""",
            (winning_bid.bidder_id, winning_bid.bid_id, now, auction_id),
        )
        self._conn.commit()

        self._append_event(auction_id, "auction.awarded", {
            "from": auction.state,
            "to": "awarded",
            "winner_id": winning_bid.bidder_id,
            "winning_bid_id": winning_bid.bid_id,
            "price": winning_bid.price,
            "currency": winning_bid.currency,
        })

        auction.state = "awarded"
        auction.winner_id = winning_bid.bidder_id
        auction.winning_bid_id = winning_bid.bid_id
        auction.updated_at = now
        return auction

    # -----------------------------------------------------------------------
    # Events
    # -----------------------------------------------------------------------

    def events(self, auction_id: str) -> list[AuctionEvent]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT kind, ts, data FROM auction_events WHERE auction_id = ? ORDER BY row_id",
            (auction_id,),
        )
        result: list[AuctionEvent] = []
        for row in cur.fetchall():
            result.append(
                AuctionEvent(
                    kind=row["kind"],
                    ts=row["ts"],
                    data=json.loads(row["data"]),
                )
            )
        return result

    def close(self) -> None:
        self._conn.close()
