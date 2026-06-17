"""
Reputation liquidity model (DS-335)

Models how verified history improves route selection, pricing,
dispute outcomes, and market participation.

All state transitions (queries) are recorded explicitly so that later waves
can inspect, replay, or verify them. Authority-bearing operations require
explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from agent_environment_lab.ai_native.reputation_graph import (
    ReputationGraph,
    ReputationScore,
)
from agent_environment_lab.ai_native.causal_ledger import CausalLedger

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ReputationLiquidityError(Exception):
    """Base exception for reputation liquidity model errors."""
    pass


class AgentNotFoundError(ReputationLiquidityError):
    """Raised when an agent is not found in the reputation graph."""
    pass


class AuthorityDeniedError(ReputationLiquidityError):
    """Raised when a policy/capability check fails."""
    pass


# ---------------------------------------------------------------------------
# Query record (state transition)
# ---------------------------------------------------------------------------


@dataclass
class LiquidityQueryRecord:
    """A recorded query against the reputation liquidity model."""
    query_id: str
    action: str  # "route_selection", "pricing", "dispute", "market_access"
    agent_id: str
    inputs: Dict[str, Any]
    result: Any
    capability_proof: Optional[Dict[str, Any]] = None
    timestamp: str = field(default_factory=lambda: _now_iso())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query_id": self.query_id,
            "action": self.action,
            "agent_id": self.agent_id,
            "inputs": self.inputs,
            "result": self.result,
            "capability_proof": self.capability_proof,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LiquidityQueryRecord:
        return cls(
            query_id=data["query_id"],
            action=data["action"],
            agent_id=data["agent_id"],
            inputs=data["inputs"],
            result=data["result"],
            capability_proof=data.get("capability_proof"),
            timestamp=data["timestamp"],
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


def _normalize_score(score: float, min_val: float = -10.0, max_val: float = 10.0) -> float:
    """Clamp and normalise a reputation score to [0.0, 1.0]."""
    clamped = max(min_val, min(max_val, score))
    return (clamped - min_val) / (max_val - min_val)


# ---------------------------------------------------------------------------
# ReputationLiquidityModel
# ---------------------------------------------------------------------------


class ReputationLiquidityModel:
    """
    Query reputation-derived liquidity for routing, pricing, disputes, and
    market participation.

    Uses a ReputationGraph for multi-dimensional reputation and records all
    queries as explicit state transitions for auditability. Optional policy
    check gates authority-bearing queries.
    """

    def __init__(
        self,
        reputation_graph: ReputationGraph,
        causal_ledger: Optional[CausalLedger] = None,
        policy_check: Optional[Callable[[str, str, Optional[Dict[str, Any]]], bool]] = None,
        market_reputation_threshold: float = 0.3,  # normalised threshold for market access
        dispute_history_weight: float = 0.5,        # weight of past disputes in dispute outcome
    ) -> None:
        self._graph = reputation_graph
        self._causal = causal_ledger
        self._policy_check = policy_check
        self._market_threshold = market_reputation_threshold
        self._dispute_history_weight = dispute_history_weight
        self._query_log: List[LiquidityQueryRecord] = []

    # ------------------------------------------------------------------
    # Record management
    # ------------------------------------------------------------------

    def _record_query(
        self,
        action: str,
        agent_id: str,
        inputs: Dict[str, Any],
        result: Any,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> LiquidityQueryRecord:
        record = LiquidityQueryRecord(
            query_id=_generate_id(),
            action=action,
            agent_id=agent_id,
            inputs=inputs,
            result=result,
            capability_proof=capability_proof,
        )
        self._query_log.append(record)

        if self._causal:
            try:
                self._causal.append(
                    event_type=f"reputation_liquidity.{action}",
                    actor_id=agent_id,
                    intent_id="",
                    object_ref=f"ai://agent/{agent_id}",
                    authority_ref=str(capability_proof or {}),
                    evidence={"inputs": inputs, "result": result},
                )
            except Exception:
                pass

        return record

    def _enforce_policy(
        self,
        action: str,
        agent_id: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._policy_check is not None:
            if not self._policy_check(action, agent_id, capability_proof):
                raise AuthorityDeniedError(
                    f"Policy denied action '{action}' for agent '{agent_id}'"
                )

    def query_log(self) -> List[LiquidityQueryRecord]:
        """Return the list of all recorded queries."""
        return list(self._query_log)

    def clear_query_log(self) -> None:
        self._query_log.clear()

    # ------------------------------------------------------------------
    # Route selection weight
    # ------------------------------------------------------------------

    def route_selection_weight(
        self,
        agent_id: str,
        capability: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Return a weight factor [0.0, 2.0] indicating how much reputation
        should boost the agent's routing score for a given capability.

        1.0 means no effect; >1.0 boosts, <1.0 penalises.
        """
        self._enforce_policy("route_selection", agent_id, capability_proof)

        # Try to get the capability-specific reputation score
        try:
            score = self._graph.score_for_agent_by_capability(agent_id, capability)
            norm = _normalize_score(score.score)  # 0..1
        except Exception:
            # If capability node or agent node missing, treat as unknown (0.5)
            norm = 0.5

        # Map normalised reputation to weight: weight = 1.0 + (norm - 0.5) * 2.0
        # So norm=1.0 -> weight=2.0, norm=0.0 -> weight=0.0
        weight = 1.0 + (norm - 0.5) * 2.0
        weight = max(0.0, min(2.0, weight))

        self._record_query(
            action="route_selection",
            agent_id=agent_id,
            inputs={"capability": capability},
            result=weight,
            capability_proof=capability_proof,
        )
        return weight

    # ------------------------------------------------------------------
    # Pricing multiplier
    # ------------------------------------------------------------------

    def pricing_multiplier(
        self,
        agent_id: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Return a pricing multiplier for work offered by the agent.

        A high reputation implies trust, leading to a multiplier < 1.0
        (discount). Low reputation incurs a risk premium (multiplier > 1.0).
        Range is typically [0.5, 2.0].
        """
        self._enforce_policy("pricing", agent_id, capability_proof)

        # Use the agent's overall reputation score
        try:
            overall = self._graph.overall_score(agent_id)
            norm = _normalize_score(overall.score)
        except Exception:
            norm = 0.5

        # multiplier = 2.0 - norm * 1.5   => norm=1.0 -> 0.5, norm=0.0 -> 2.0
        multiplier = 2.0 - norm * 1.5
        multiplier = max(0.5, min(2.0, multiplier))

        self._record_query(
            action="pricing",
            agent_id=agent_id,
            inputs={},
            result=multiplier,
            capability_proof=capability_proof,
        )
        return multiplier

    # ------------------------------------------------------------------
    # Dispute outcome weight
    # ------------------------------------------------------------------

    def dispute_outcome_weight(
        self,
        claimant_id: str,
        respondent_id: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Estimate the likelihood that the claimant wins a dispute (0.0–1.0)
        based on the reputation of both parties and their past interactions.

        A value > 0.5 favours the claimant.
        """
        self._enforce_policy("dispute", claimant_id, capability_proof)

        try:
            # Get overall scores for each
            rep_c = self._graph.overall_score(claimant_id)
            rep_r = self._graph.overall_score(respondent_id)
            norm_c = _normalize_score(rep_c.score)
            norm_r = _normalize_score(rep_r.score)

            # Bidirectional score between the two agents
            bi_score = self._graph.score_for_agent_by_counterparty(claimant_id, respondent_id)
            norm_bi = _normalize_score(bi_score.score)
        except Exception:
            # Default neutral if agents not found
            norm_c = 0.5
            norm_r = 0.5
            norm_bi = 0.5

        # Weight: base 0.5, adjusted by difference in reputation, plus history
        base = 0.5 + (norm_c - norm_r) * 0.3  # reputation advantage
        weight = base + self._dispute_history_weight * (norm_bi - 0.5)
        weight = max(0.0, min(1.0, weight))

        self._record_query(
            action="dispute",
            agent_id=claimant_id,
            inputs={"respondent_id": respondent_id},
            result=weight,
            capability_proof=capability_proof,
        )
        return weight

    # ------------------------------------------------------------------
    # Market access
    # ------------------------------------------------------------------

    def market_access(
        self,
        agent_id: str,
        capability_proof: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Determine if the agent has sufficient reputation to participate
        in markets (e.g., bid on listings).

        Returns True if the normalised overall reputation meets the threshold.
        """
        self._enforce_policy("market_access", agent_id, capability_proof)

        try:
            overall = self._graph.overall_score(agent_id)
            norm = _normalize_score(overall.score)
        except Exception:
            norm = 0.0

        access = norm >= self._market_threshold

        self._record_query(
            action="market_access",
            agent_id=agent_id,
            inputs={},
            result=access,
            capability_proof=capability_proof,
        )
        return access

    # ------------------------------------------------------------------
    # Serialization of query log
    # ------------------------------------------------------------------

    def query_log_to_dicts(self) -> List[Dict[str, Any]]:
        return [r.to_dict() for r in self._query_log]

    @classmethod
    def query_log_from_dicts(cls, records: List[Dict[str, Any]]) -> List[LiquidityQueryRecord]:
        return [LiquidityQueryRecord.from_dict(d) for d in records]
