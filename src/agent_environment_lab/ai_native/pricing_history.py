"""
Pricing History: track prices by capability, quality, latency, demand, and proof strength.

Provides a SQLite-backed store for recording and querying price observations
across multiple dimensions. Supports aggregation and trend analysis for
later waves (DS-108+).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class PriceObservation:
    """A single price observation with associated dimensions."""
    observation_id: str = ""
    capability: str = ""
    price: float = 0.0
    currency: str = "FCT"
    quality: float = 0.0
    latency_ms: float = 0.0
    demand: float = 0.0
    proof_strength: float = 0.0
    provider_id: str = ""
    buyer_id: str = ""
    ref: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.observation_id:
            self.observation_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()


@dataclass
class PriceSummary:
    """Aggregated price summary for a capability."""
    capability: str = ""
    min_price: float = 0.0
    max_price: float = 0.0
    avg_price: float = 0.0
    median_price: float = 0.0
    count: int = 0
    avg_quality: float = 0.0
    avg_latency_ms: float = 0.0
    avg_demand: float = 0.0
    avg_proof_strength: float = 0.0
    last_updated: str = ""


class PricingHistory:
    """SQLite-backed store for price observations and summaries."""

    def __init__(self, db_path: str = ":memory:"):
        self._db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self) -> None:
        cur = self._conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS price_observations (
                observation_id TEXT PRIMARY KEY,
                capability TEXT NOT NULL,
                price REAL NOT NULL,
                currency TEXT NOT NULL DEFAULT 'FCT',
                quality REAL NOT NULL DEFAULT 0.0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                demand REAL NOT NULL DEFAULT 0.0,
                proof_strength REAL NOT NULL DEFAULT 0.0,
                provider_id TEXT NOT NULL DEFAULT '',
                buyer_id TEXT NOT NULL DEFAULT '',
                ref TEXT NOT NULL DEFAULT '',
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_price_obs_capability
            ON price_observations(capability)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_price_obs_created_at
            ON price_observations(created_at)
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS idx_price_obs_provider
            ON price_observations(provider_id)
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS price_summaries (
                capability TEXT PRIMARY KEY,
                min_price REAL NOT NULL DEFAULT 0.0,
                max_price REAL NOT NULL DEFAULT 0.0,
                avg_price REAL NOT NULL DEFAULT 0.0,
                median_price REAL NOT NULL DEFAULT 0.0,
                count INTEGER NOT NULL DEFAULT 0,
                avg_quality REAL NOT NULL DEFAULT 0.0,
                avg_latency_ms REAL NOT NULL DEFAULT 0.0,
                avg_demand REAL NOT NULL DEFAULT 0.0,
                avg_proof_strength REAL NOT NULL DEFAULT 0.0,
                last_updated TEXT NOT NULL
            )
        """)
        self._conn.commit()

    def record_observation(
        self,
        capability: str,
        price: float,
        currency: str = "FCT",
        quality: float = 0.0,
        latency_ms: float = 0.0,
        demand: float = 0.0,
        proof_strength: float = 0.0,
        provider_id: str = "",
        buyer_id: str = "",
        ref: str = "",
        metadata: Optional[dict[str, Any]] = None,
    ) -> PriceObservation:
        """Record a new price observation.

        Args:
            capability: The capability name (e.g., 'code_review', 'data_analysis').
            price: The price in the given currency.
            currency: Currency code (default 'FCT' for fake credits).
            quality: Quality score (0.0 to 1.0).
            latency_ms: Latency in milliseconds.
            demand: Demand level (0.0 to 1.0).
            proof_strength: Proof strength (0.0 to 1.0).
            provider_id: Identifier of the provider agent.
            buyer_id: Identifier of the buyer agent.
            ref: Reference string (e.g., contract_id or listing_id).
            metadata: Optional additional metadata.

        Returns:
            The created PriceObservation.
        """
        obs = PriceObservation(
            capability=capability,
            price=price,
            currency=currency,
            quality=quality,
            latency_ms=latency_ms,
            demand=demand,
            proof_strength=proof_strength,
            provider_id=provider_id,
            buyer_id=buyer_id,
            ref=ref,
            metadata=metadata or {},
        )
        cur = self._conn.cursor()
        cur.execute(
            """INSERT INTO price_observations
               (observation_id, capability, price, currency, quality, latency_ms,
                demand, proof_strength, provider_id, buyer_id, ref, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                obs.observation_id,
                obs.capability,
                obs.price,
                obs.currency,
                obs.quality,
                obs.latency_ms,
                obs.demand,
                obs.proof_strength,
                obs.provider_id,
                obs.buyer_id,
                obs.ref,
                json.dumps(obs.metadata, sort_keys=True),
                obs.created_at,
            ),
        )
        self._conn.commit()
        self._update_summary(capability)
        return obs

    def _update_summary(self, capability: str) -> None:
        """Recompute the summary for a given capability."""
        cur = self._conn.cursor()
        cur.execute(
            "SELECT price, quality, latency_ms, demand, proof_strength FROM price_observations WHERE capability = ?",
            (capability,),
        )
        rows = cur.fetchall()
        if not rows:
            return

        prices = [r["price"] for r in rows]
        qualities = [r["quality"] for r in rows]
        latencies = [r["latency_ms"] for r in rows]
        demands = [r["demand"] for r in rows]
        strengths = [r["proof_strength"] for r in rows]

        sorted_prices = sorted(prices)
        n = len(sorted_prices)
        if n % 2 == 1:
            median = sorted_prices[n // 2]
        else:
            median = (sorted_prices[n // 2 - 1] + sorted_prices[n // 2]) / 2.0

        summary = PriceSummary(
            capability=capability,
            min_price=min(prices),
            max_price=max(prices),
            avg_price=sum(prices) / n,
            median_price=median,
            count=n,
            avg_quality=sum(qualities) / n,
            avg_latency_ms=sum(latencies) / n,
            avg_demand=sum(demands) / n,
            avg_proof_strength=sum(strengths) / n,
            last_updated=_now_iso(),
        )

        cur.execute(
            """INSERT OR REPLACE INTO price_summaries
               (capability, min_price, max_price, avg_price, median_price, count,
                avg_quality, avg_latency_ms, avg_demand, avg_proof_strength, last_updated)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                summary.capability,
                summary.min_price,
                summary.max_price,
                summary.avg_price,
                summary.median_price,
                summary.count,
                summary.avg_quality,
                summary.avg_latency_ms,
                summary.avg_demand,
                summary.avg_proof_strength,
                summary.last_updated,
            ),
        )
        self._conn.commit()

    def get_observations(
        self,
        capability: Optional[str] = None,
        provider_id: Optional[str] = None,
        buyer_id: Optional[str] = None,
        since: Optional[str] = None,
        limit: int = 100,
    ) -> list[PriceObservation]:
        """Query price observations with optional filters.

        Args:
            capability: Filter by capability name.
            provider_id: Filter by provider agent ID.
            buyer_id: Filter by buyer agent ID.
            since: ISO timestamp; only return observations after this time.
            limit: Maximum number of results (default 100).

        Returns:
            List of PriceObservation matching the filters.
        """
        cur = self._conn.cursor()
        query = "SELECT * FROM price_observations"
        conditions: list[str] = []
        params: list[Any] = []

        if capability is not None:
            conditions.append("capability = ?")
            params.append(capability)
        if provider_id is not None:
            conditions.append("provider_id = ?")
            params.append(provider_id)
        if buyer_id is not None:
            conditions.append("buyer_id = ?")
            params.append(buyer_id)
        if since is not None:
            conditions.append("created_at > ?")
            params.append(since)

        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)

        cur.execute(query, params)
        return [self._row_to_observation(row) for row in cur.fetchall()]

    def _row_to_observation(self, row: sqlite3.Row) -> PriceObservation:
        return PriceObservation(
            observation_id=row["observation_id"],
            capability=row["capability"],
            price=row["price"],
            currency=row["currency"],
            quality=row["quality"],
            latency_ms=row["latency_ms"],
            demand=row["demand"],
            proof_strength=row["proof_strength"],
            provider_id=row["provider_id"],
            buyer_id=row["buyer_id"],
            ref=row["ref"],
            metadata=json.loads(row["metadata"]),
            created_at=row["created_at"],
        )

    def get_summary(self, capability: str) -> Optional[PriceSummary]:
        """Get the aggregated price summary for a capability.

        Args:
            capability: The capability name.

        Returns:
            PriceSummary if observations exist, else None.
        """
        cur = self._conn.cursor()
        cur.execute(
            "SELECT * FROM price_summaries WHERE capability = ?",
            (capability,),
        )
        row = cur.fetchone()
        if row is None:
            return None
        return PriceSummary(
            capability=row["capability"],
            min_price=row["min_price"],
            max_price=row["max_price"],
            avg_price=row["avg_price"],
            median_price=row["median_price"],
            count=row["count"],
            avg_quality=row["avg_quality"],
            avg_latency_ms=row["avg_latency_ms"],
            avg_demand=row["avg_demand"],
            avg_proof_strength=row["avg_proof_strength"],
            last_updated=row["last_updated"],
        )

    def list_capabilities(self) -> list[str]:
        """List all capabilities that have price observations."""
        cur = self._conn.cursor()
        cur.execute("SELECT DISTINCT capability FROM price_observations ORDER BY capability")
        return [row["capability"] for row in cur.fetchall()]

    def get_trend(
        self,
        capability: str,
        window_minutes: int = 60,
    ) -> list[PriceObservation]:
        """Get recent price observations for trend analysis.

        Args:
            capability: The capability name.
            window_minutes: Time window in minutes (default 60).

        Returns:
            List of PriceObservation within the time window, ordered by created_at.
        """
        cur = self._conn.cursor()
        cur.execute(
            """SELECT * FROM price_observations
               WHERE capability = ?
                 AND created_at >= datetime('now', ?)
               ORDER BY created_at""",
            (capability, f"-{window_minutes} minutes"),
        )
        return [self._row_to_observation(row) for row in cur.fetchall()]

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
