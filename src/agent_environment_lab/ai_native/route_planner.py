"""
Route Planner v2: route by capability, cost, reputation, privacy zone, availability, and proof strength.

Provides a deterministic, explainable route planning system that selects the best peer
for a given request based on multiple weighted criteria. Integrates with MeshRouter,
PeerRegistry, ReputationLedger, AgentMarket, and CostModel for comprehensive routing.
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


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RouteRequest:
    """Request to route to a peer agent with required capability and constraints."""

    required_capability: str
    max_cost: float = float("inf")
    min_reputation: float = float("-inf")
    required_privacy_zone: Optional[str] = None
    min_availability: float = 0.0
    min_proof_strength: float = 0.0
    request_id: str = field(default_factory=_generate_id)


@dataclass(frozen=True)
class RouteCandidate:
    """A candidate peer with computed scores and explanation."""

    agent_id: str
    display_name: str
    endpoint: str
    capability: str
    reputation_score: float
    cost_estimate: float
    availability: float
    proof_strength: float
    privacy_zone: str
    reachable: bool
    rank_score: float
    explanation: str


@dataclass(frozen=True)
class RouteDecision:
    """Final routing decision with full traceability."""

    accepted: bool
    candidate: Optional[RouteCandidate]
    reason: str
    request_id: str
    decision_id: str = field(default_factory=_generate_id)
    created_at: str = field(default_factory=_now_iso)


# ---------------------------------------------------------------------------
# RoutePlanner
# ---------------------------------------------------------------------------


class RoutePlanner:
    """
    Routes requests to the best peer agent based on capability, cost, reputation,
    privacy zone, availability, and proof strength.

    Ranking formula (deterministic):
        rank_score = (reputation_score * 10.0) - cost_estimate + (availability * 5.0) + (proof_strength * 3.0)

    Higher is better. Only reachable peers with matching capability and within
    all constraint bounds are considered. Privacy zone must match exactly if required.
    """

    def __init__(
        self,
        peer_registry: Any,
        reputation_ledger: Any,
        agent_market: Any,
        cost_model: Any,
        db_path: str = ":memory:",
    ) -> None:
        self._peer_registry = peer_registry
        self._reputation_ledger = reputation_ledger
        self._agent_market = agent_market
        self._cost_model = cost_model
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
                    cost_estimate REAL,
                    availability REAL,
                    proof_strength REAL,
                    privacy_zone TEXT,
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
        2. For each, fetch reputation score, cost estimate, availability, proof strength, privacy zone.
        3. Filter by max_cost, min_reputation, required_privacy_zone, min_availability, min_proof_strength.
        4. Rank by (reputation_score * 10.0) - cost_estimate + (availability * 5.0) + (proof_strength * 3.0).
        5. Return the top candidate or a denied decision.
        """
        # 1. Find reachable peers with the required capability
        cards = self._peer_registry.find_by_capability(request.required_capability)

        candidates: List[RouteCandidate] = []

        for card in cards:
            agent_id = card.agent_id

            # 2a. Reputation score
            try:
                rep_score = self._reputation_ledger.score(agent_id)
            except Exception:
                rep_score = 0.0

            # 2b. Cost estimate from cost model
            try:
                cost_est = self._cost_model.estimate_cost(
                    capability=request.required_capability,
                    agent_id=agent_id,
                )
            except Exception:
                cost_est = 0.0

            # 2c. Availability from agent market (fraction of time agent is responsive)
            availability = 0.0
            try:
                listings = self._agent_market.list_listings(
                    status="active", seller_id=agent_id
                )
                matching = [
                    l
                    for l in listings
                    if request.required_capability in l.required_capabilities
                ]
                if matching:
                    # Use average availability from metadata if present, else 1.0
                    avail_values = [
                        l.metadata.get("availability", 1.0)
                        for l in matching
                        if hasattr(l, "metadata") and isinstance(l.metadata, dict)
                    ]
                    if avail_values:
                        availability = sum(avail_values) / len(avail_values)
                    else:
                        availability = 1.0
            except Exception:
                availability = 0.0

            # 2d. Proof strength from reputation ledger (normalized 0-1)
            proof_strength = 0.0
            try:
                summary = self._reputation_ledger.summarize(agent_id)
                total = summary.get("total_events", 0)
                if total > 0:
                    successes = summary.get("successes", 0)
                    proof_strength = successes / total
            except Exception:
                proof_strength = 0.0

            # 2e. Privacy zone from card metadata
            privacy_zone = card.public_metadata.get("privacy_zone", "public")

            # 3. Filter by constraints
            if cost_est > request.max_cost:
                continue
            if rep_score < request.min_reputation:
                continue
            if request.required_privacy_zone is not None and privacy_zone != request.required_privacy_zone:
                continue
            if availability < request.min_availability:
                continue
            if proof_strength < request.min_proof_strength:
                continue

            # 4. Compute rank score
            rank_score = (rep_score * 10.0) - cost_est + (availability * 5.0) + (proof_strength * 3.0)

            explanation = (
                f"capability={request.required_capability}, "
                f"reputation={rep_score:.2f}, "
                f"cost={cost_est:.2f}, "
                f"availability={availability:.2f}, "
                f"proof_strength={proof_strength:.2f}, "
                f"privacy_zone={privacy_zone}, "
                f"rank_score={rank_score:.2f}"
            )

            candidate = RouteCandidate(
                agent_id=agent_id,
                display_name=card.display_name,
                endpoint=card.endpoint,
                capability=request.required_capability,
                reputation_score=rep_score,
                cost_estimate=cost_est,
                availability=availability,
                proof_strength=proof_strength,
                privacy_zone=privacy_zone,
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
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO route_decisions
                    (decision_id, request_id, accepted, agent_id, display_name,
                     endpoint, capability, reputation_score, cost_estimate,
                     availability, proof_strength, privacy_zone, rank_score,
                     explanation, reason, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    decision.decision_id,
                    decision.request_id,
                    1 if decision.accepted else 0,
                    decision.candidate.agent_id if decision.candidate else None,
                    decision.candidate.display_name if decision.candidate else None,
                    decision.candidate.endpoint if decision.candidate else None,
                    decision.candidate.capability if decision.candidate else None,
                    decision.candidate.reputation_score if decision.candidate else None,
                    decision.candidate.cost_estimate if decision.candidate else None,
                    decision.candidate.availability if decision.candidate else None,
                    decision.candidate.proof_strength if decision.candidate else None,
                    decision.candidate.privacy_zone if decision.candidate else None,
                    decision.candidate.rank_score if decision.candidate else None,
                    decision.candidate.explanation if decision.candidate else None,
                    decision.reason,
                    decision.created_at,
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
