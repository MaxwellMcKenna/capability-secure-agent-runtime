"""
Mesh Router: chooses peer agents by capability/reputation/cost.

Uses PeerRegistry, ReputationLedger, and AgentMarket to rank peers
and produce deterministic, explainable route decisions.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass(frozen=True)
class RouteRequest:
    """Request to route to a peer agent with a required capability."""

    required_capability: str
    max_price: float = float("inf")
    min_reputation: float = float("-inf")
    request_id: str = field(default_factory=_generate_id)


@dataclass(frozen=True)
class RouteCandidate:
    """A candidate peer with computed ranking score and explanation."""

    agent_id: str
    display_name: str
    endpoint: str
    capability: str
    reputation_score: float
    listing_price: float
    reachable: bool
    rank_score: float
    explanation: str


@dataclass(frozen=True)
class RouteDecision:
    """Final routing decision."""

    accepted: bool
    candidate: Optional[RouteCandidate]
    reason: str
    request_id: str


class MeshRouter:
    """
    Routes requests to the best peer agent based on capability, reputation, cost, and reachability.

    Ranking formula (deterministic):
        rank_score = reputation_score * 10.0 - listing_price
    Higher is better. Only reachable peers with matching capability and within price/reputation bounds are considered.
    """

    def __init__(
        self,
        peer_registry: Any,
        reputation_ledger: Any,
        agent_market: Any,
        db_path: str = ":memory:",
    ) -> None:
        self._peer_registry = peer_registry
        self._reputation_ledger = reputation_ledger
        self._agent_market = agent_market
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
                CREATE TABLE IF NOT EXISTS route_decisions (
                    decision_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    accepted INTEGER NOT NULL,
                    agent_id TEXT,
                    display_name TEXT,
                    endpoint TEXT,
                    capability TEXT,
                    reputation_score REAL,
                    listing_price REAL,
                    rank_score REAL,
                    explanation TEXT,
                    reason TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def route(self, request: RouteRequest) -> RouteDecision:
        """
        Evaluate peers and return the best candidate or a denied decision.

        Steps:
        1. Find peers with the required capability (reachable only).
        2. For each, fetch reputation score and cheapest active listing price.
        3. Filter by max_price and min_reputation.
        4. Rank by (reputation_score * 10.0 - listing_price).
        5. Return the top candidate or a denied decision.
        """
        # 1. Find reachable peers with the required capability
        cards = self._peer_registry.find_by_capability(request.required_capability)
        # cards are already filtered by reachable=1 in find_by_capability

        candidates: List[RouteCandidate] = []

        for card in cards:
            agent_id = card.agent_id

            # 2a. Reputation score
            try:
                rep_score = self._reputation_ledger.score(agent_id)
            except Exception:
                rep_score = 0.0

            # 2b. Cheapest active listing price for this capability
            listing_price = 0.0
            try:
                listings = self._agent_market.list_listings(
                    status="active", seller_id=agent_id
                )
                # Filter listings that match the required capability
                matching = [
                    l
                    for l in listings
                    if request.required_capability in l.required_capabilities
                ]
                if matching:
                    listing_price = min(l.price for l in matching)
            except Exception:
                listing_price = 0.0

            # 3. Filter by max_price and min_reputation
            if listing_price > request.max_price:
                continue
            if rep_score < request.min_reputation:
                continue

            # 4. Compute rank score
            rank_score = rep_score * 10.0 - listing_price

            explanation = (
                f"capability={request.required_capability}, "
                f"reputation={rep_score:.2f}, "
                f"price={listing_price:.2f}, "
                f"rank_score={rank_score:.2f}"
            )

            candidate = RouteCandidate(
                agent_id=agent_id,
                display_name=card.display_name,
                endpoint=card.endpoint,
                capability=request.required_capability,
                reputation_score=rep_score,
                listing_price=listing_price,
                reachable=True,
                rank_score=rank_score,
                explanation=explanation,
            )
            candidates.append(candidate)

        if not candidates:
            decision = RouteDecision(
                accepted=False,
                candidate=None,
                reason="No matching peer found",
                request_id=request.request_id,
            )
            self._store_decision(decision)
            return decision

        # 5. Sort by rank_score descending (deterministic tie-break by agent_id)
        candidates.sort(key=lambda c: (-c.rank_score, c.agent_id))
        best = candidates[0]

        decision = RouteDecision(
            accepted=True,
            candidate=best,
            reason=f"Selected peer {best.agent_id} with rank_score={best.rank_score:.2f}",
            request_id=request.request_id,
        )
        self._store_decision(decision)
        return decision

    def _store_decision(self, decision: RouteDecision) -> None:
        decision_id = _generate_id()
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO route_decisions
                    (decision_id, request_id, accepted, agent_id, display_name,
                     endpoint, capability, reputation_score, listing_price,
                     rank_score, explanation, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision_id,
                    decision.request_id,
                    1 if decision.accepted else 0,
                    decision.candidate.agent_id if decision.candidate else None,
                    decision.candidate.display_name if decision.candidate else None,
                    decision.candidate.endpoint if decision.candidate else None,
                    decision.candidate.capability if decision.candidate else None,
                    decision.candidate.reputation_score if decision.candidate else None,
                    decision.candidate.listing_price if decision.candidate else None,
                    decision.candidate.rank_score if decision.candidate else None,
                    decision.candidate.explanation if decision.candidate else None,
                    decision.reason,
                    now,
                ),
            )
            self._conn.commit()

    def get_decision_history(
        self, limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Retrieve recent route decisions."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM route_decisions ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        result = []
        for row in rows:
            result.append(dict(row))
        return result

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
