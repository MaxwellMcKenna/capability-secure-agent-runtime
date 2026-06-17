"""
Verified history compounding model for the AI-native substrate.

Models how more proofs, outcomes, memories, and reputation improve
future routing, pricing, trust, and automation.

Requires explicit policy/capability/proof inputs for any operation
involving authority, money, side effects, memory, or cross-peer
communication.
"""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.ai_native.reputation_and_network_effects_simulator import (
    ReputationAndNetworkEffectsSimulator,
    WorkCompletion,
    AgentNotFoundError,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CompoundingError(Exception):
    """Base exception for compounding model errors."""


class AuthorityDeniedError(CompoundingError):
    """Raised when required authority is missing."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class Action:
    """Minimal action stub for authority checks."""
    kind: str
    target_id: str


# ---------------------------------------------------------------------------
# Compounding metrics
# ---------------------------------------------------------------------------

@dataclass
class CompoundingMetrics:
    """Metrics quantifying compounding advantages at a point in time."""
    metric_id: str = ""
    agent_id: str = ""
    capability: str = ""
    routing_advantage: float = 0.0
    pricing_advantage: float = 0.0
    trust_advantage: float = 0.0
    automation_advantage: float = 0.0
    overall_compounding_score: float = 0.0
    created_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.metric_id:
            self.metric_id = _generate_id()
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> CompoundingMetrics:
        return cls(
            metric_id=data.get("metric_id", ""),
            agent_id=data.get("agent_id", ""),
            capability=data.get("capability", ""),
            routing_advantage=float(data.get("routing_advantage", 0.0)),
            pricing_advantage=float(data.get("pricing_advantage", 0.0)),
            trust_advantage=float(data.get("trust_advantage", 0.0)),
            automation_advantage=float(data.get("automation_advantage", 0.0)),
            overall_compounding_score=float(data.get("overall_compounding_score", 0.0)),
            created_at=data.get("created_at", ""),
            metadata=data.get("metadata", {}),
        )


# ---------------------------------------------------------------------------
# VerifiedHistoryCompoundingModel
# ---------------------------------------------------------------------------

class VerifiedHistoryCompoundingModel:
    """
    Models compounding benefits as proofs, outcomes, and reputation accumulate.

    Uses an underlying ReputationAndNetworkEffectsSimulator to measure
    routing, market, and trust advantages after each proof addition.

    Authority, money, side effects, memory, and cross-peer communication
    require explicit policy/capability/proof inputs via grant_id.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        simulator: ReputationAndNetworkEffectsSimulator,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._sim = simulator

    # ------------------------------------------------------------------
    # Authority helper
    # ------------------------------------------------------------------

    def _require_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        try:
            action = Action(kind=action_kind, target_id=target)
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=action,
                adapter_name="verified_history_compounding_model",
            )
            if not decision.allowed:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} denied action {action_kind!r}"
                )
        except KeyError:
            raise AuthorityDeniedError(f"Grant {grant_id!r} not found")

    # ------------------------------------------------------------------
    # Recording a single proof
    # ------------------------------------------------------------------

    def record_proof(
        self,
        agent_id: str,
        proof: Proof,
        capability: str,
        grant_id: str,
    ) -> WorkCompletion:
        """
        Record a passed proof as a verified work completion.

        Args:
            agent_id: The agent that performed the work.
            proof: A proof in PASSED state.
            capability: The capability the proof exercises.
            grant_id: Authority grant authorising ``compounding:record_proof``.

        Returns:
            The WorkCompletion from the simulator.

        Raises:
            AuthorityDeniedError: If grant does not authorise the action.
            ValueError: If proof is not in PASSED state.
        """
        self._require_authority(grant_id, "compounding:record_proof", agent_id)
        if proof.state != ProofState.PASSED.value:
            raise ValueError(
                f"Proof {proof.proof_id} is not in PASSED state: {proof.state}"
            )
        verifier = (
            proof.verifier_results[0].get("verifier_id", "unknown")
            if proof.verifier_results
            else "unknown"
        )
        return self._sim.record_verified_work(
            agent_id=agent_id,
            capability=capability,
            description=proof.claim,
            verifier_id=verifier,
            proof=proof,
            grant_id=grant_id,
        )

    # ------------------------------------------------------------------
    # Simulate compounding over a sequence of proofs
    # ------------------------------------------------------------------

    def simulate_compounding(
        self,
        agent_id: str,
        capability: str,
        proofs: Sequence[Proof],
        grant_id: str,
    ) -> List[CompoundingMetrics]:
        """
        Apply a sequence of proofs and capture compounding metrics
        after each proof.

        Args:
            agent_id: The agent under test.
            capability: The capability being exercised.
            proofs: Newly completed proofs (must be in PASSED state).
            grant_id: Authority grant authorising ``compounding:simulate``.

        Returns:
            A list of CompoundingMetrics captured after each proof.

        Raises:
            AuthorityDeniedError: If grant does not authorise the action.
        """
        self._require_authority(grant_id, "compounding:simulate", agent_id)

        # Ensure agent exists in the simulator
        try:
            self._sim.get_agent(agent_id)
        except AgentNotFoundError:
            self._sim.add_agent(
                agent_id=agent_id,
                display_name=agent_id,
                capabilities=[capability],
                grant_id=grant_id,
            )

        metrics_list: List[CompoundingMetrics] = []

        for proof in proofs:
            self.record_proof(agent_id, proof, capability, grant_id)

            # Measure current advantages
            market = self._sim.simulate_market_advantage(agent_id, capability, grant_id=grant_id)
            route = self._sim.simulate_route_advantage(agent_id, capability, grant_id=grant_id)

            # Average trust toward other agents
            trust_avg = 0.0
            other_agents = [a for a in self._sim._agents if a != agent_id]
            if other_agents:
                trusts = [
                    self._sim.simulate_trust_advantage(agent_id, other, grant_id=grant_id).trust_score
                    for other in other_agents
                ]
                trust_avg = sum(trusts) / len(trusts)

            # Automation advantage from history
            agent_state = self._sim.get_agent(agent_id)
            pass_rate = agent_state.work_pass_rate(capability)
            total_work = len(agent_state.completed_work)
            automation = min(1.0, total_work / 10.0) * pass_rate

            # Map advantage levels to numeric scores
            level_score = {"high": 1.0, "medium": 0.5, "low": 0.2, "none": 0.0}
            routing_adv = level_score.get(route.advantage_level, 0.0)
            pricing_adv = level_score.get(market.advantage_level, 0.0)

            overall = (routing_adv + pricing_adv + trust_avg + automation) / 4.0

            metrics = CompoundingMetrics(
                agent_id=agent_id,
                capability=capability,
                routing_advantage=routing_adv,
                pricing_advantage=pricing_adv,
                trust_advantage=trust_avg,
                automation_advantage=automation,
                overall_compounding_score=overall,
                created_at=_now_iso(),
            )
            metrics_list.append(metrics)

        return metrics_list

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Release resources (ownership remains with caller)."""
        pass
