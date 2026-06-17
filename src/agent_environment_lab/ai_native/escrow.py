"""
Fake-credit escrow ledger for agent contracts and market bids.

Provides SQLite-backed escrow accounts, holds, and ledger entries.
Prevents overdraft and double release/refund.
"""

import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


@dataclass
class Account:
    agent_id: str
    balance: int = 0


@dataclass
class EscrowHold:
    hold_id: int
    buyer: str
    seller: str
    amount: int
    ref: str
    status: str  # "held", "released", "refunded"
    created_at: str


@dataclass
class LedgerEntry:
    entry_id: int
    agent_id: str
    delta: int
    balance_after: int
    ref: str
    timestamp: str


class EscrowLedger:
    """SQLite-backed fake-credit escrow ledger."""

    def __init__(self, db_path: str = ":memory:"):
        self._db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript("""
                CREATE TABLE IF NOT EXISTS accounts (
                    agent_id TEXT PRIMARY KEY,
                    balance INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS holds (
                    hold_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    buyer TEXT NOT NULL,
                    seller TEXT NOT NULL,
                    amount INTEGER NOT NULL,
                    ref TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'held',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS ledger (
                    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_id TEXT NOT NULL,
                    delta INTEGER NOT NULL,
                    balance_after INTEGER NOT NULL,
                    ref TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                );
            """)
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def create_account(self, agent_id: str, balance: int = 0) -> Account:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "INSERT OR IGNORE INTO accounts (agent_id, balance) VALUES (?, ?)",
                (agent_id, balance),
            )
            if cur.rowcount == 0:
                # Account already exists; optionally update balance if higher?
                # For simplicity, we do not overwrite.
                pass
            self._conn.commit()
            return self._get_account(agent_id)

    def _get_account(self, agent_id: str) -> Account:
        cur = self._conn.cursor()
        cur.execute("SELECT agent_id, balance FROM accounts WHERE agent_id = ?", (agent_id,))
        row = cur.fetchone()
        if row is None:
            raise ValueError(f"Account not found: {agent_id}")
        return Account(agent_id=row["agent_id"], balance=row["balance"])

    def balance(self, agent_id: str) -> int:
        return self._get_account(agent_id).balance

    def hold(self, buyer: str, seller: str, amount: int, ref: str) -> EscrowHold:
        if amount <= 0:
            raise ValueError("Amount must be positive")
        with self._lock:
            cur = self._conn.cursor()
            # Check buyer balance
            cur.execute("SELECT balance FROM accounts WHERE agent_id = ?", (buyer,))
            row = cur.fetchone()
            if row is None:
                raise ValueError(f"Buyer account not found: {buyer}")
            if row["balance"] < amount:
                raise ValueError(f"Insufficient balance for buyer {buyer}: {row['balance']} < {amount}")
            # Deduct from buyer
            new_buyer_balance = row["balance"] - amount
            cur.execute("UPDATE accounts SET balance = ? WHERE agent_id = ?", (new_buyer_balance, buyer))
            # Create hold
            now = datetime.now(timezone.utc).isoformat()
            cur.execute(
                "INSERT INTO holds (buyer, seller, amount, ref, status, created_at) VALUES (?, ?, ?, ?, 'held', ?)",
                (buyer, seller, amount, ref, now),
            )
            hold_id = cur.lastrowid
            # Ledger entry for buyer
            cur.execute(
                "INSERT INTO ledger (agent_id, delta, balance_after, ref, timestamp) VALUES (?, ?, ?, ?, ?)",
                (buyer, -amount, new_buyer_balance, f"hold:{hold_id}:{ref}", now),
            )
            self._conn.commit()
            return EscrowHold(
                hold_id=hold_id,
                buyer=buyer,
                seller=seller,
                amount=amount,
                ref=ref,
                status="held",
                created_at=now,
            )

    def release(self, hold_id: int) -> EscrowHold:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM holds WHERE hold_id = ?", (hold_id,))
            row = cur.fetchone()
            if row is None:
                raise ValueError(f"Hold not found: {hold_id}")
            if row["status"] != "held":
                raise ValueError(f"Hold {hold_id} already {row['status']}")
            # Credit seller
            cur.execute("SELECT balance FROM accounts WHERE agent_id = ?", (row["seller"],))
            seller_row = cur.fetchone()
            if seller_row is None:
                raise ValueError(f"Seller account not found: {row['seller']}")
            new_seller_balance = seller_row["balance"] + row["amount"]
            cur.execute("UPDATE accounts SET balance = ? WHERE agent_id = ?", (new_seller_balance, row["seller"]))
            # Update hold status
            now = datetime.now(timezone.utc).isoformat()
            cur.execute("UPDATE holds SET status = 'released' WHERE hold_id = ?", (hold_id,))
            # Ledger entry for seller
            cur.execute(
                "INSERT INTO ledger (agent_id, delta, balance_after, ref, timestamp) VALUES (?, ?, ?, ?, ?)",
                (row["seller"], row["amount"], new_seller_balance, f"release:{hold_id}:{row['ref']}", now),
            )
            self._conn.commit()
            return EscrowHold(
                hold_id=row["hold_id"],
                buyer=row["buyer"],
                seller=row["seller"],
                amount=row["amount"],
                ref=row["ref"],
                status="released",
                created_at=row["created_at"],
            )

    def refund(self, hold_id: int) -> EscrowHold:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT * FROM holds WHERE hold_id = ?", (hold_id,))
            row = cur.fetchone()
            if row is None:
                raise ValueError(f"Hold not found: {hold_id}")
            if row["status"] != "held":
                raise ValueError(f"Hold {hold_id} already {row['status']}")
            # Refund buyer
            cur.execute("SELECT balance FROM accounts WHERE agent_id = ?", (row["buyer"],))
            buyer_row = cur.fetchone()
            if buyer_row is None:
                raise ValueError(f"Buyer account not found: {row['buyer']}")
            new_buyer_balance = buyer_row["balance"] + row["amount"]
            cur.execute("UPDATE accounts SET balance = ? WHERE agent_id = ?", (new_buyer_balance, row["buyer"]))
            # Update hold status
            now = datetime.now(timezone.utc).isoformat()
            cur.execute("UPDATE holds SET status = 'refunded' WHERE hold_id = ?", (hold_id,))
            # Ledger entry for buyer
            cur.execute(
                "INSERT INTO ledger (agent_id, delta, balance_after, ref, timestamp) VALUES (?, ?, ?, ?, ?)",
                (row["buyer"], row["amount"], new_buyer_balance, f"refund:{hold_id}:{row['ref']}", now),
            )
            self._conn.commit()
            return EscrowHold(
                hold_id=row["hold_id"],
                buyer=row["buyer"],
                seller=row["seller"],
                amount=row["amount"],
                ref=row["ref"],
                status="refunded",
                created_at=row["created_at"],
            )
