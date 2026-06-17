"""
Instrument Discovery Index.

Stores instruments indexed by capability, schema, trust domain, proof strength,
cost, latency, reputation, and policy requirements. Provides search and retrieval
appropriate for mesh routing, capability-aware scheduling, and instrument selection
inside policy evaluation loops. All entries are persistent in SQLite.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class DiscoveryIndexError(Exception):
    """Base exception for discovery index errors."""
    pass


class InstrumentNotFoundError(DiscoveryIndexError):
    """Raised when a requested instrument is not found."""
    def __init__(self, instrument_id: str) -> None:
        self.instrument_id = instrument_id
        super().__init__(f"Instrument '{instrument_id}' not found in discovery index")


class InvalidFilterError(DiscoveryIndexError):
    """Raised when a search filter is invalid."""
    pass


# ---------------------------------------------------------------------------
# Entry dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InstrumentIndexEntry:
    """A single entry in the instrument discovery index."""
    instrument_id: str
    capability: str               # primary capability the instrument provides
    schema_info: Dict[str, Any]   # JSON-able representation of input/output schemas
    trust_domain: str             # e.g., "local", "peer", "public"
    proof_strength: float         # measured strength of verifier attestations (0.0–1.0)
    cost: float                   # estimated cost in credits or tokens
    latency: float                # estimated execution latency in seconds
    reputation: float             # computed reputation score
    policy_requirements: Tuple[str, ...]   # list of policy constraints required
    metadata: Dict[str, Any] = ()
    status: str = "active"
    indexed_at: str = ""

    def __post_init__(self) -> None:
        if not self.instrument_id:
            raise ValueError("instrument_id must be non-empty")
        if self.proof_strength < 0.0 or self.proof_strength > 1.0:
            raise ValueError("proof_strength must be between 0.0 and 1.0")
        if self.cost < 0.0:
            raise ValueError("cost must be non-negative")
        if self.latency < 0.0:
            raise ValueError("latency must be non-negative")

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a JSON-safe dict."""
        data = asdict(self)
        data["policy_requirements"] = list(self.policy_requirements)
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> InstrumentIndexEntry:
        """Deserialize from a dict."""
        return cls(
            instrument_id=data["instrument_id"],
            capability=data["capability"],
            schema_info=data["schema_info"],
            trust_domain=data["trust_domain"],
            proof_strength=data["proof_strength"],
            cost=data["cost"],
            latency=data["latency"],
            reputation=data["reputation"],
            policy_requirements=tuple(data.get("policy_requirements", [])),
            metadata=data.get("metadata", {}),
            status=data.get("status", "active"),
            indexed_at=data.get("indexed_at", ""),
        )


# ---------------------------------------------------------------------------
# Discovery Index
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class InstrumentDiscoveryIndex:
    """
    Persistent discovery index for instruments.

    Stores entries keyed by instrument_id and supports multi-dimensional search
    over capability, trust domain, proof strength, cost, latency, reputation, and
    required policies.
    """

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS instrument_index (
                instrument_id TEXT PRIMARY KEY,
                capability TEXT NOT NULL,
                schema_json TEXT NOT NULL,
                trust_domain TEXT NOT NULL,
                proof_strength REAL NOT NULL,
                cost REAL NOT NULL,
                latency REAL NOT NULL,
                reputation REAL NOT NULL,
                policy_requirements TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}',
                status TEXT NOT NULL DEFAULT 'active',
                indexed_at TEXT NOT NULL DEFAULT ''
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_instrument_index_capability
            ON instrument_index(capability)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_instrument_index_trust_domain
            ON instrument_index(trust_domain)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_instrument_index_proof_strength
            ON instrument_index(proof_strength)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_instrument_index_cost
            ON instrument_index(cost)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_instrument_index_reputation
            ON instrument_index(reputation)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_instrument_index_status
            ON instrument_index(status)
        """)
        self._conn.commit()

    # ------------------------------------------------------------------
    # CRUD
    # ------------------------------------------------------------------

    def index(self, entry: InstrumentIndexEntry) -> None:
        """Insert or update an instrument entry in the index."""
        now = _now_iso()
        schema_json = json.dumps(entry.schema_info, sort_keys=True)
        policy_json = json.dumps(list(entry.policy_requirements), sort_keys=True)
        meta_json = json.dumps(entry.metadata, sort_keys=True)

        cur = self._conn.cursor()
        cur.execute(
            """INSERT OR REPLACE INTO instrument_index
               (instrument_id, capability, schema_json, trust_domain,
                proof_strength, cost, latency, reputation, policy_requirements,
                metadata_json, status, indexed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry.instrument_id,
                entry.capability,
                schema_json,
                entry.trust_domain,
                entry.proof_strength,
                entry.cost,
                entry.latency,
                entry.reputation,
                policy_json,
                meta_json,
                entry.status,
                now,
            ),
        )
        self._conn.commit()

    def get(self, instrument_id: str) -> Optional[InstrumentIndexEntry]:
        """Retrieve a single instrument entry by ID."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM instrument_index WHERE instrument_id = ?",
            (instrument_id,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def require(self, instrument_id: str) -> InstrumentIndexEntry:
        """Retrieve an instrument entry by ID or raise InstrumentNotFoundError."""
        entry = self.get(instrument_id)
        if entry is None:
            raise InstrumentNotFoundError(instrument_id)
        return entry

    def remove(self, instrument_id: str) -> bool:
        """Permanently remove an instrument from the index."""
        cur = self._conn.cursor()
        cur.execute(
            "DELETE FROM instrument_index WHERE instrument_id = ?",
            (instrument_id,),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def list_active(self) -> List[InstrumentIndexEntry]:
        """Return all active instrument entries."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM instrument_index WHERE status = 'active' ORDER BY instrument_id"
        )
        return [self._row_to_entry(row) for row in cur.fetchall()]

    def count(self) -> int:
        """Return total number of indexed instruments."""
        cur = self._conn.cursor()
        cur.execute("SELECT COUNT(*) FROM instrument_index")
        return cur.fetchone()[0]

    # ------------------------------------------------------------------
    # Search / Query
    # ------------------------------------------------------------------

    def search(
        self,
        *,
        capability: Optional[str] = None,
        trust_domain: Optional[str] = None,
        min_proof_strength: Optional[float] = None,
        max_cost: Optional[float] = None,
        max_latency: Optional[float] = None,
        min_reputation: Optional[float] = None,
        required_policies: Optional[Sequence[str]] = None,
        status: str = "active",
    ) -> List[InstrumentIndexEntry]:
        """
        Search instruments by multiple dimensions.

        All parameters are optional filters. Only instruments matching **all**
        provided filters are returned.

        For `required_policies`, an instrument is considered matching only if
        **all** given policy strings appear somewhere in its policy_requirements
        list.
        """
        if status and status not in ("active", "deprecated", "removed"):
            raise InvalidFilterError(f"Unknown status filter: {status!r}")

        conditions: List[str] = []
        params: List[Any] = []

        if status is not None:
            conditions.append("status = ?")
            params.append(status)

        if capability is not None:
            conditions.append("capability = ?")
            params.append(capability)

        if trust_domain is not None:
            conditions.append("trust_domain = ?")
            params.append(trust_domain)

        if min_proof_strength is not None:
            if min_proof_strength < 0.0:
                raise InvalidFilterError("min_proof_strength must be >= 0.0")
            conditions.append("proof_strength >= ?")
            params.append(min_proof_strength)

        if max_cost is not None:
            if max_cost < 0.0:
                raise InvalidFilterError("max_cost must be non-negative")
            conditions.append("cost <= ?")
            params.append(max_cost)

        if max_latency is not None:
            if max_latency < 0.0:
                raise InvalidFilterError("max_latency must be non-negative")
            conditions.append("latency <= ?")
            params.append(max_latency)

        if min_reputation is not None:
            conditions.append("reputation >= ?")
            params.append(min_reputation)

        query = "SELECT * FROM instrument_index"
        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY instrument_id"

        cur = self._conn.cursor()
        cur.execute(query, params)
        rows = cur.fetchall()

        entries = [self._row_to_entry(row) for row in rows]

        # Post-filter for required_policies (we can't do it in SQL efficiently
        # with the JSON array, so do it in Python).
        if required_policies is not None:
            req_set = set(required_policies)
            if req_set:  # empty list means no filter
                entries = [
                    e for e in entries
                    if req_set.issubset(set(e.policy_requirements))
                ]

        return entries

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _row_to_entry(self, row: sqlite3.Row) -> InstrumentIndexEntry:
        return InstrumentIndexEntry(
            instrument_id=row["instrument_id"],
            capability=row["capability"],
            schema_info=json.loads(row["schema_json"]),
            trust_domain=row["trust_domain"],
            proof_strength=row["proof_strength"],
            cost=row["cost"],
            latency=row["latency"],
            reputation=row["reputation"],
            policy_requirements=tuple(json.loads(row["policy_requirements"])),
            metadata=json.loads(row["metadata_json"]),
            status=row["status"],
            indexed_at=row["indexed_at"],
        )

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
