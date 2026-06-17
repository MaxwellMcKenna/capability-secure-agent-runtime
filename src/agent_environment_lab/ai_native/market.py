"""
Agent Market: local fake-credit market for AI-native capabilities.

SQLite-backed with listings, bids, and lifecycle events.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class MarketListing:
    listing_id: str
    seller_id: str
    affordance_name: str
    description: str
    price: float
    currency: str
    required_capabilities: list[str]
    verifier: str
    status: str
    created_at: str
    metadata: dict[str, Any]


@dataclass
class MarketBid:
    bid_id: str
    listing_id: str
    buyer_id: str
    price: float
    currency: str
    status: str
    created_at: str
    metadata: dict[str, Any]


@dataclass
class MarketEvent:
    kind: str
    ts: str
    data: dict[str, Any] = field(default_factory=dict)


class AgentMarket:
    """SQLite-backed market for AI-native capability listings and bids."""

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS market_listings (
                listing_id TEXT PRIMARY KEY,
                seller_id TEXT NOT NULL,
                affordance_name TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                price REAL NOT NULL DEFAULT 0.0,
                currency TEXT NOT NULL DEFAULT 'FCT',
                required_capabilities TEXT NOT NULL DEFAULT '[]',
                verifier TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'active',
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS market_bids (
                bid_id TEXT PRIMARY KEY,
                listing_id TEXT NOT NULL,
                buyer_id TEXT NOT NULL,
                price REAL NOT NULL DEFAULT 0.0,
                currency TEXT NOT NULL DEFAULT 'FCT',
                status TEXT NOT NULL DEFAULT 'placed',
                created_at TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (listing_id) REFERENCES market_listings(listing_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_market_bids_listing_id
            ON market_bids(listing_id)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS market_events (
                row_id INTEGER PRIMARY KEY AUTOINCREMENT,
                listing_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                ts TEXT NOT NULL,
                data TEXT NOT NULL DEFAULT '{}',
                FOREIGN KEY (listing_id) REFERENCES market_listings(listing_id)
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_market_events_listing_id
            ON market_events(listing_id)
        """)
        self._conn.commit()

    def _row_to_listing(self, row: sqlite3.Row) -> MarketListing:
        return MarketListing(
            listing_id=row["listing_id"],
            seller_id=row["seller_id"],
            affordance_name=row["affordance_name"],
            description=row["description"],
            price=row["price"],
            currency=row["currency"],
            required_capabilities=json.loads(row["required_capabilities"]),
            verifier=row["verifier"],
            status=row["status"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _row_to_bid(self, row: sqlite3.Row) -> MarketBid:
        return MarketBid(
            bid_id=row["bid_id"],
            listing_id=row["listing_id"],
            buyer_id=row["buyer_id"],
            price=row["price"],
            currency=row["currency"],
            status=row["status"],
            created_at=row["created_at"],
            metadata=json.loads(row["metadata"]),
        )

    def _append_event(self, listing_id: str, kind: str, data: dict[str, Any] | None = None) -> MarketEvent:
        now = _now_iso()
        data_json = json.dumps(data or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            "INSERT INTO market_events (listing_id, kind, ts, data) VALUES (?, ?, ?, ?)",
            (listing_id, kind, now, data_json),
        )
        self._conn.commit()
        return MarketEvent(kind=kind, ts=now, data=data or {})

    def create_listing(
        self,
        seller_id: str,
        affordance_name: str,
        description: str = "",
        price: float = 0.0,
        currency: str = "FCT",
        required_capabilities: list[str] | None = None,
        verifier: str = "",
        metadata: dict[str, Any] | None = None,
        listing_id: str | None = None,
    ) -> MarketListing:
        if listing_id is None:
            listing_id = _generate_id()
        else:
            cur = self._conn.cursor()
            cur.execute("SELECT 1 FROM market_listings WHERE listing_id = ?", (listing_id,))
            if cur.fetchone() is not None:
                raise ValueError(f"Listing with id '{listing_id}' already exists")

        now = _now_iso()
        caps_json = json.dumps(required_capabilities or [], sort_keys=True)
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO market_listings
               (listing_id, seller_id, affordance_name, description, price, currency,
                required_capabilities, verifier, status, created_at, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)""",
            (
                listing_id,
                seller_id,
                affordance_name,
                description,
                price,
                currency,
                caps_json,
                verifier,
                now,
                meta_json,
            ),
        )
        self._conn.commit()
        self._append_event(listing_id, "listing.created", {
            "seller_id": seller_id,
            "affordance_name": affordance_name,
            "price": price,
            "currency": currency,
        })
        return MarketListing(
            listing_id=listing_id,
            seller_id=seller_id,
            affordance_name=affordance_name,
            description=description,
            price=price,
            currency=currency,
            required_capabilities=required_capabilities or [],
            verifier=verifier,
            status="active",
            created_at=now,
            metadata=metadata or {},
        )

    def get_listing(self, listing_id: str) -> MarketListing | None:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM market_listings WHERE listing_id = ?", (listing_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_listing(row)

    def require_listing(self, listing_id: str) -> MarketListing:
        listing = self.get_listing(listing_id)
        if listing is None:
            raise KeyError(f"Listing with id '{listing_id}' not found")
        return listing

    def list_listings(self, status: str | None = None, seller_id: str | None = None) -> list[MarketListing]:
        cur = self._conn.cursor()
        conditions: list[str] = []
        params: list[Any] = []
        if status is not None:
            conditions.append("status = ?")
            params.append(status)
        if seller_id is not None:
            conditions.append("seller_id = ?")
            params.append(seller_id)
        where = ""
        if conditions:
            where = "WHERE " + " AND ".join(conditions)
        cur.execute(f"SELECT * FROM market_listings {where} ORDER BY created_at", params)
        return [self._row_to_listing(row) for row in cur.fetchall()]

    def place_bid(
        self,
        listing_id: str,
        buyer_id: str,
        price: float | None = None,
        currency: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MarketBid:
        listing = self.require_listing(listing_id)
        if listing.status != "active":
            raise ValueError(f"Listing '{listing_id}' is not active (status: {listing.status})")

        bid_price = price if price is not None else listing.price
        bid_currency = currency if currency is not None else listing.currency
        now = _now_iso()
        bid_id = _generate_id()
        meta_json = json.dumps(metadata or {}, sort_keys=True)
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO market_bids
               (bid_id, listing_id, buyer_id, price, currency, status, created_at, metadata)
               VALUES (?, ?, ?, ?, ?, 'placed', ?, ?)""",
            (bid_id, listing_id, buyer_id, bid_price, bid_currency, now, meta_json),
        )
        self._conn.commit()
        self._append_event(listing_id, "bid.placed", {
            "bid_id": bid_id,
            "buyer_id": buyer_id,
            "price": bid_price,
            "currency": bid_currency,
        })
        return MarketBid(
            bid_id=bid_id,
            listing_id=listing_id,
            buyer_id=buyer_id,
            price=bid_price,
            currency=bid_currency,
            status="placed",
            created_at=now,
            metadata=metadata or {},
        )

    def _get_bid(self, bid_id: str) -> MarketBid | None:
        cur = self._conn.cursor()
        cur.execute("SELECT * FROM market_bids WHERE bid_id = ?", (bid_id,))
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_bid(row)

    def _require_bid(self, bid_id: str) -> MarketBid:
        bid = self._get_bid(bid_id)
        if bid is None:
            raise KeyError(f"Bid with id '{bid_id}' not found")
        return bid

    def accept_bid(self, bid_id: str) -> MarketBid:
        bid = self._require_bid(bid_id)
        if bid.status != "placed":
            raise ValueError(f"Bid '{bid_id}' is not in 'placed' status (status: {bid.status})")
        listing = self.require_listing(bid.listing_id)
        if listing.status != "active":
            raise ValueError(f"Listing '{bid.listing_id}' is not active (status: {listing.status})")

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE market_bids SET status = 'accepted' WHERE bid_id = ?",
            (bid_id,),
        )
        cur.execute(
            "UPDATE market_listings SET status = 'in_progress' WHERE listing_id = ?",
            (bid.listing_id,),
        )
        self._conn.commit()
        self._append_event(bid.listing_id, "bid.accepted", {
            "bid_id": bid_id,
            "buyer_id": bid.buyer_id,
        })
        bid.status = "accepted"
        return bid

    def reject_bid(self, bid_id: str, reason: str | None = None) -> MarketBid:
        bid = self._require_bid(bid_id)
        if bid.status != "placed":
            raise ValueError(f"Bid '{bid_id}' is not in 'placed' status (status: {bid.status})")

        now = _now_iso()
        cur = self._conn.cursor()
        cur.execute(
            "UPDATE market_bids SET status = 'rejected' WHERE bid_id = ?",
            (bid_id,),
        )
        self._conn.commit()
        event_data: dict[str, Any] = {"bid_id": bid_id, "buyer_id": bid.buyer_id}
        if reason is not None:
            event_data["reason"] = reason
        self._append_event(bid.listing_id, "bid.rejected", event_data)
        bid.status = "rejected"
        return bid

    def complete_bid(
        self,
        bid_id: str,
        proof: dict[str, Any] | None = None,
        passed: bool = True,
    ) -> MarketBid:
        bid = self._require_bid(bid_id)
        if bid.status != "accepted":
            raise ValueError(f"Bid '{bid_id}' is not in 'accepted' status (status: {bid.status})")
        listing = self.require_listing(bid.listing_id)
        if listing.status != "in_progress":
            raise ValueError(f"Listing '{bid.listing_id}' is not in 'in_progress' status (status: {listing.status})")

        now = _now_iso()
        cur = self._conn.cursor()
        if passed:
            new_bid_status = "completed"
            new_listing_status = "completed"
        else:
            new_bid_status = "failed"
            new_listing_status = "active"

        cur.execute(
            "UPDATE market_bids SET status = ? WHERE bid_id = ?",
            (new_bid_status, bid_id),
        )
        cur.execute(
            "UPDATE market_listings SET status = ? WHERE listing_id = ?",
            (new_listing_status, bid.listing_id),
        )
        self._conn.commit()
        event_data: dict[str, Any] = {
            "bid_id": bid_id,
            "buyer_id": bid.buyer_id,
            "passed": passed,
        }
        if proof is not None:
            event_data["proof"] = proof
        self._append_event(bid.listing_id, "bid.completed", event_data)
        bid.status = new_bid_status
        return bid

    def events(self, listing_id: str) -> list[MarketEvent]:
        cur = self._conn.cursor()
        cur.execute(
            "SELECT kind, ts, data FROM market_events WHERE listing_id = ? ORDER BY row_id",
            (listing_id,),
        )
        result: list[MarketEvent] = []
        for row in cur.fetchall():
            result.append(
                MarketEvent(
                    kind=row["kind"],
                    ts=row["ts"],
                    data=json.loads(row["data"]),
                )
            )
        return result

    def close(self) -> None:
        self._conn.close()
