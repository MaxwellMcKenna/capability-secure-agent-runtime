"""
Mesh Load Balancer: distribute work across peers while respecting
privacy, authority, cost, reputation, liveness, and failure domains.

Provides a deterministic, explainable load-balancing algorithm that
ranks peers by a configurable weighted scoring function and records
every assignment with state transitions for later audit, replay,
or verification.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agent_environment_lab.ai_native.peer_discovery import AgentCard, PeerRegistry
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.mesh_observability import MeshObservability

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_WEIGHTS = {
    "reputation": 10.0,
    "cost": 1.0,
    "queue_depth": 0.1,
    "failure_count": 1.0,
}

REQUIRED_CAPABILITY_ASSIGN = "mesh_load_balancer.assign"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MeshLoadBalancerError(Exception):
    """Base exception for mesh load balancer errors."""


class InsufficientAuthorityError(MeshLoadBalancerError):
    """Raised when a required capability proof is missing or insufficient."""

    def __init__(self, reason: str = "") -> None:
        super().__init__(f"Insufficient authority: {reason}" if reason else "Insufficient authority")


class NoEligiblePeerError(MeshLoadBalancerError):
    """Raised when no peer meets all requirements."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class WorkRequest:
    """A unit of work to be distributed to a peer."""

    request_id: str = field(default_factory=_generate_id)
    required_capability: str = ""
    max_price: float = float("inf")
    min_reputation: float = float("-inf")
    privacy_requirements: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "required_capability": self.required_capability,
            "max_price": self.max_price,
            "min_reputation": self.min_reputation,
            "privacy_requirements": self.privacy_requirements,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> WorkRequest:
        return cls(
            request_id=data.get("request_id", ""),
            required_capability=data.get("required_capability", ""),
            max_price=data.get("max_price", float("inf")),
            min_reputation=data.get("min_reputation", float("-inf")),
            privacy_requirements=data.get("privacy_requirements", {}),
            metadata=data.get("metadata", {}),
        )


@dataclass
class PeerLoadInfo:
    """Live load and health indicators for a peer."""

    agent_id: str
    queue_depth: int = 0
    recent_failure_count: int = 0
    is_alive: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "queue_depth": self.queue_depth,
            "recent_failure_count": self.recent_failure_count,
            "is_alive": self.is_alive,
        }


@dataclass
class LoadBalancingDecision:
    """Result of a load-balancing decision."""

    request_id: str
    accepted: bool
    assigned_peer: Optional[str] = None
    reason: str = ""
    score: Optional[float] = None
    candidate_scores: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "request_id": self.request_id,
            "accepted": self.accepted,
            "assigned_peer": self.assigned_peer,
            "reason": self.reason,
            "score": self.score,
            "candidate_scores": self.candidate_scores,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LoadBalancingDecision:
        return cls(
            request_id=data.get("request_id", ""),
            accepted=data.get("accepted", False),
            assigned_peer=data.get("assigned_peer"),
            reason=data.get("reason", ""),
            score=data.get("score"),
            candidate_scores=data.get("candidate_scores", []),
        )


# ---------------------------------------------------------------------------
# MeshLoadBalancer
# ---------------------------------------------------------------------------


class MeshLoadBalancer:
    """
    Distributes work requests across peers using a multi-factor scoring model.

    Integrates with PeerRegistry, ReputationLedger, AgentMarket, and optionally
    MeshObservability for liveness, queue depth, and failure history.

    The scoring function is:
        score = w_rep * reputation - w_cost * price - w_queue * queue - w_fail * failures

    Authority: the caller must provide a capability proof that contains
    ``mesh_load_balancer.assign``.  Every assignment is recorded in an
    auditable SQLite ledger.
    """

    def __init__(
        self,
        peer_registry: PeerRegistry,
        reputation_ledger: ReputationLedger,
        agent_market: AgentMarket,
        mesh_observability: Optional[MeshObservability] = None,
        db_path: str = ":memory:",
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self._peer_registry = peer_registry
        self._reputation_ledger = reputation_ledger
        self._agent_market = agent_market
        self._mesh_observability = mesh_observability
        self._weights = weights or DEFAULT_WEIGHTS
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS assignments (
                    assignment_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL,
                    assigned_peer TEXT,
                    accepted INTEGER NOT NULL,
                    score REAL,
                    reason TEXT NOT NULL,
                    candidate_scores TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{}'
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_assignments_request ON assignments(request_id)"
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _authorize(self, capability_proof: Optional[Dict[str, Any]]) -> None:
        """Verify that the proof includes the required assign capability."""
        if capability_proof is None:
            raise InsufficientAuthorityError("no capability proof provided")
        caps = capability_proof.get("capabilities", [])
        if REQUIRED_CAPABILITY_ASSIGN not in caps:
            raise InsufficientAuthorityError(
                f"missing required capability '{REQUIRED_CAPABILITY_ASSIGN}'"
            )

    def _privacy_match(self, peer_metadata: Dict[str, Any], requirements: Dict[str, Any]) -> bool:
        """Check that peer's public_metadata satisfies all key-value requirements."""
        if not requirements:
            return True
        for key, value in requirements.items():
            if peer_metadata.get(key) != value:
                return False
        return True

    def _get_load_info(self, agent_id: str) -> PeerLoadInfo:
        """Extract load information for a peer from observability (or defaults)."""
        if self._mesh_observability is None:
            return PeerLoadInfo(agent_id=agent_id)

        health = self._mesh_observability.peer_health_summary(agent_id)
        alive = (
            health.get("latest_liveness") is not None
            and health["latest_liveness"].get("status") == "alive"
        )
        queue = health.get("latest_queue_depth", 0) or 0
        failures = health.get("recent_failures_1h", 0)
        return PeerLoadInfo(
            agent_id=agent_id,
            queue_depth=queue,
            recent_failure_count=failures,
            is_alive=alive,
        )

    def _peer_score(
        self,
        reputation: float,
        price: float,
        queue: int,
        failures: int,
    ) -> float:
        """Compute a weighted score for a candidate peer."""
        w = self._weights
        return (
            w.get("reputation", DEFAULT_WEIGHTS["reputation"]) * reputation
            - w.get("cost", DEFAULT_WEIGHTS["cost"]) * price
            - w.get("queue_depth", DEFAULT_WEIGHTS["queue_depth"]) * queue
            - w.get("failure_count", DEFAULT_WEIGHTS["failure_count"]) * failures
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def balance(
        self,
        request: WorkRequest,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> LoadBalancingDecision:
        """
        Select the best peer for the given work request.

        Args:
            request: the work to distribute.
            capability_proof: a dict that must contain
                ``{"capabilities": ["mesh_load_balancer.assign"]}``
                or equivalent.

        Returns:
            A LoadBalancingDecision with ``accepted=True`` and
            ``assigned_peer`` set to the winning peer, or ``accepted=False``
            with a reason.

        Raises:
            InsufficientAuthorityError: if the proof is missing or invalid.
        """
        self._authorize(capability_proof)

        # 1. Find peers with the required capability
        cards = self._peer_registry.find_by_capability(request.required_capability)
        if not cards:
            return self._record_decision(request, False, reason="No peers with required capability")

        candidates = []
        for card in cards:
            agent_id = card.agent_id

            # 2a. Reputation
            try:
                rep = self._reputation_ledger.score(agent_id)
            except Exception:
                rep = 0.0

            # 2b. Price
            price = 0.0
            try:
                listings = self._agent_market.list_listings(status="active", seller_id=agent_id)
                matching = [
                    l for l in listings
                    if request.required_capability in l.required_capabilities
                ]
                if matching:
                    price = min(l.price for l in matching)
            except Exception:
                price = 0.0

            # 2c. Load info
            load_info = self._get_load_info(agent_id)

            # 3. Filtering
            if rep < request.min_reputation:
                continue
            if price > request.max_price:
                continue
            if not load_info.is_alive:
                continue
            if not self._privacy_match(card.public_metadata, request.privacy_requirements):
                continue

            score = self._peer_score(rep, price, load_info.queue_depth, load_info.recent_failure_count)
            candidates.append({
                "agent_id": agent_id,
                "display_name": card.display_name,
                "score": score,
                "reputation": rep,
                "price": price,
                "queue_depth": load_info.queue_depth,
                "recent_failure_count": load_info.recent_failure_count,
            })

        if not candidates:
            return self._record_decision(
                request,
                False,
                reason="No eligible peer after filtering (budget/reputation/privacy/liveness)",
            )

        # 4. Choose best (highest score, tie-breaker on queue depth then agent_id)
        candidates.sort(key=lambda c: (-c["score"], c["queue_depth"], c["agent_id"]))
        best = candidates[0]
        decision = LoadBalancingDecision(
            request_id=request.request_id,
            accepted=True,
            assigned_peer=best["agent_id"],
            reason=f"Selected peer {best['agent_id']} with score {best['score']:.2f}",
            score=best["score"],
            candidate_scores=candidates,
        )
        return self._record_decision(request, True, decision=decision)

    def _record_decision(
        self,
        request: WorkRequest,
        accepted: bool,
        decision: Optional[LoadBalancingDecision] = None,
        reason: str = "",
    ) -> LoadBalancingDecision:
        """Persist the assignment and return the decision object."""
        if decision is None:
            decision = LoadBalancingDecision(
                request_id=request.request_id,
                accepted=False,
                reason=reason,
            )
        assignment_id = _generate_id()
        now = _now_iso()
        with self._lock:
            self._conn.execute(
                """INSERT INTO assignments
                   (assignment_id, request_id, assigned_peer, accepted, score, reason,
                    candidate_scores, created_at, metadata)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    assignment_id,
                    decision.request_id,
                    decision.assigned_peer,
                    1 if decision.accepted else 0,
                    decision.score,
                    decision.reason,
                    json.dumps(decision.candidate_scores, sort_keys=True, default=str),
                    now,
                    json.dumps(request.metadata, sort_keys=True, default=str),
                ),
            )
            self._conn.commit()
        return decision

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_assignment_history(
        self,
        request_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """Retrieve past assignments, optionally filtered by request_id."""
        query = "SELECT * FROM assignments"
        params: List[Any] = []
        if request_id is not None:
            query += " WHERE request_id = ?"
            params.append(request_id)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        results = []
        for row in rows:
            results.append({
                "assignment_id": row["assignment_id"],
                "request_id": row["request_id"],
                "assigned_peer": row["assigned_peer"],
                "accepted": bool(row["accepted"]),
                "score": row["score"],
                "reason": row["reason"],
                "candidate_scores": json.loads(row["candidate_scores"]),
                "created_at": row["created_at"],
                "metadata": json.loads(row["metadata"]),
            })
        return results

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
