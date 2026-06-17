"""
Peer discovery and agent cards.

Implements local peer discovery using signed agent cards.
"""

import dataclasses
import datetime
import hashlib
import hmac
import json
import sqlite3
import threading
from typing import Any, Dict, List, Optional


_SHARED_SECRET = b"agent-environment-lab-v0-secret"


@dataclasses.dataclass
class AgentCard:
    """Agent card representing a peer agent's identity and capabilities."""

    agent_id: str
    display_name: str
    endpoint: str
    capabilities: List[str]
    public_metadata: Dict[str, Any]
    created_at: str  # ISO 8601
    signature: str  # HMAC-SHA256 hex digest


def _sign_card(card: AgentCard, secret: bytes = _SHARED_SECRET) -> str:
    """Sign an agent card using HMAC-SHA256."""
    payload = _card_payload(card)
    return hmac.new(secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()


def _card_payload(card: AgentCard) -> str:
    """Return the canonical payload string for signing."""
    return json.dumps(
        {
            "agent_id": card.agent_id,
            "display_name": card.display_name,
            "endpoint": card.endpoint,
            "capabilities": sorted(card.capabilities),
            "public_metadata": card.public_metadata,
            "created_at": card.created_at,
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def verify_card(card: AgentCard, secret: bytes = _SHARED_SECRET) -> bool:
    """Verify the HMAC signature of an agent card."""
    expected = _sign_card(card, secret)
    return hmac.compare_digest(expected, card.signature)


def create_card(
    agent_id: str,
    display_name: str,
    endpoint: str,
    capabilities: Optional[List[str]] = None,
    public_metadata: Optional[Dict[str, Any]] = None,
    secret: bytes = _SHARED_SECRET,
) -> AgentCard:
    """Create a new signed agent card."""
    card = AgentCard(
        agent_id=agent_id,
        display_name=display_name,
        endpoint=endpoint,
        capabilities=capabilities or [],
        public_metadata=public_metadata or {},
        created_at=datetime.datetime.utcnow().isoformat() + "Z",
        signature="",
    )
    card.signature = _sign_card(card, secret)
    return card


def card_to_dict(card: AgentCard) -> Dict[str, Any]:
    """Export agent card as a dictionary (/.well-known/agent-card.json style)."""
    return {
        "agent_id": card.agent_id,
        "display_name": card.display_name,
        "endpoint": card.endpoint,
        "capabilities": sorted(card.capabilities),
        "public_metadata": card.public_metadata,
        "created_at": card.created_at,
        "signature": card.signature,
    }


def card_from_dict(data: Dict[str, Any]) -> AgentCard:
    """Create an AgentCard from a dictionary."""
    return AgentCard(
        agent_id=data["agent_id"],
        display_name=data["display_name"],
        endpoint=data["endpoint"],
        capabilities=data.get("capabilities", []),
        public_metadata=data.get("public_metadata", {}),
        created_at=data["created_at"],
        signature=data["signature"],
    )


@dataclasses.dataclass
class PeerRecord:
    """Record of a discovered peer."""

    card: AgentCard
    last_seen: str  # ISO 8601
    reachable: bool = True


class PeerRegistry:
    """SQLite-backed registry for agent cards."""

    def __init__(self, db_path: str = ":memory:", secret: Optional[bytes] = None):
        self._db_path = db_path
        self._secret = secret if secret is not None else _SHARED_SECRET
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS peer_cards (
                    agent_id TEXT PRIMARY KEY,
                    display_name TEXT NOT NULL,
                    endpoint TEXT NOT NULL,
                    capabilities TEXT NOT NULL,
                    public_metadata TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    signature TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    reachable INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            self._conn.commit()

    def publish_card(self, card: AgentCard) -> None:
        """Publish (upsert) an agent card."""
        if not verify_card(card, self._secret):
            raise ValueError("Invalid card signature")
        now = datetime.datetime.utcnow().isoformat() + "Z"
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO peer_cards
                    (agent_id, display_name, endpoint, capabilities,
                     public_metadata, created_at, signature, last_seen, reachable)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    card.agent_id,
                    card.display_name,
                    card.endpoint,
                    json.dumps(sorted(card.capabilities)),
                    json.dumps(card.public_metadata),
                    card.created_at,
                    card.signature,
                    now,
                ),
            )
            self._conn.commit()

    def import_card(self, card: AgentCard) -> bool:
        """Import a card if signature is valid. Returns True if imported."""
        if not verify_card(card, self._secret):
            return False
        now = datetime.datetime.utcnow().isoformat() + "Z"
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO peer_cards
                    (agent_id, display_name, endpoint, capabilities,
                     public_metadata, created_at, signature, last_seen, reachable)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
                """,
                (
                    card.agent_id,
                    card.display_name,
                    card.endpoint,
                    json.dumps(sorted(card.capabilities)),
                    json.dumps(card.public_metadata),
                    card.created_at,
                    card.signature,
                    now,
                ),
            )
            self._conn.commit()
        return True

    def get_card(self, agent_id: str) -> Optional[AgentCard]:
        """Retrieve a card by agent_id."""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM peer_cards WHERE agent_id = ?", (agent_id,)
            ).fetchone()
        if row is None:
            return None
        return self._row_to_card(row)

    def list_cards(self) -> List[AgentCard]:
        """List all known agent cards."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM peer_cards ORDER BY last_seen DESC"
            ).fetchall()
        return [self._row_to_card(r) for r in rows]

    def find_by_capability(self, capability: str) -> List[AgentCard]:
        """Find cards that have a specific capability."""
        results: List[AgentCard] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM peer_cards WHERE reachable = 1"
            ).fetchall()
        for row in rows:
            caps = json.loads(row[3])
            if capability in caps:
                results.append(self._row_to_card(row))
        return results

    def mark_unreachable(self, agent_id: str) -> None:
        """Mark a peer as unreachable."""
        with self._lock:
            self._conn.execute(
                "UPDATE peer_cards SET reachable = 0 WHERE agent_id = ?",
                (agent_id,),
            )
            self._conn.commit()

    def _row_to_card(self, row: sqlite3.Row) -> AgentCard:
        return AgentCard(
            agent_id=row[0],
            display_name=row[1],
            endpoint=row[2],
            capabilities=json.loads(row[3]),
            public_metadata=json.loads(row[4]),
            created_at=row[5],
            signature=row[6],
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
