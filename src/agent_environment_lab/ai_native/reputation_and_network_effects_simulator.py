"""
Reputation and network-effects simulator.

Demonstrates how verified work history, conformance, and reputation accumulate
into route, market, and trust advantages across a peer network.

Models explicit state transitions that later waves can inspect, replay,
or verify.  Where authority, money, side effects, memory, or cross-peer
communication appear, explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent_environment_lab.ai_native.reputation import ReputationLedger, ReputationRecord
from agent_environment_lab.ai_native.reputation_graph import (
    ReputationGraph,
    ReputationNode,
    ReputationEdge,
    ReputationScore,
)
from agent_environment_lab.ai_native.proof_model import Proof, ProofState
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec, VerifierRun
from agent_environment_lab.ai_native.market import AgentMarket, MarketListing
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine, MatchRequest, MatchResult
from agent_environment_lab.ai_native.mesh_router import MeshRouter, RouteRequest, RouteDecision, RouteCandidate
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, AgentCard, create_card
from agent_environment_lab.ai_native.object_ref import make_object_ref


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class SimulatorError(Exception):
    """Base exception for simulator errors."""


class AgentNotFoundError(SimulatorError):
    """Raised when an agent is not found."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        super().__init__(f"Agent not found: {agent_id!r}")


class InsufficientProofError(SimulatorError):
    """Raised when required proof is missing or invalid."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"Insufficient proof: {reason}")


class CapabilityRequiredError(SimulatorError):
    """Raised when a required capability input is missing."""


class InvalidStateTransitionError(SimulatorError):
    """Raised when an invalid state transition is attempted."""


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class WorkCompletion:
    """A single verified work completion by an agent."""
    completion_id: str
    agent_id: str
    capability: str
    description: str
    verifier_id: str
    proof_id: str
    passed: bool = True
    score_delta: float = 0.0
    completed_at: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.completion_id:
            self.completion_id = str(uuid.uuid4())
        if not self.completed_at:
            self.completed_at = _now_iso()


@dataclass
class ConformanceResult:
    """Result of a conformance check for an agent on a capability."""
    conformance_id: str
    agent_id: str
    capability: str
    passed: bool
    score: float = 0.0
    details: str = ""
    checked_at: str = ""

    def __post_init__(self) -> None:
        if not self.conformance_id:
            self.conformance_id = str(uuid.uuid4())
        if not self.checked_at:
            self.checked_at = _now_iso()


@dataclass
class AgentState:
    """Mutable state of one agent in the simulation."""
    agent_id: str
    display_name: str
    capabilities: List[str] = field(default_factory=list)
    completed_work: List[WorkCompletion] = field(default_factory=list)
    conformance_results: List[ConformanceResult] = field(default_factory=list)
    reputation_score: float = 0.0
    trust_scores: Dict[str, float] = field(default_factory=dict)  # peer_id -> trust

    def work_pass_rate(self, capability: Optional[str] = None) -> float:
        """Return the fraction of completed work that passed."""
        work = self.completed_work
        if capability:
            work = [w for w in work if w.capability == capability]
        if not work:
            return 0.0
        passed = sum(1 for w in work if w.passed)
        return passed / len(work)

    def conformance_score(self, capability: Optional[str] = None) -> float:
        """Return the average conformance score."""
        results = self.conformance_results
        if capability:
            results = [r for r in results if r.capability == capability]
        if not results:
            return 0.0
        return sum(r.score for r in results) / len(results)


@dataclass
class MarketAdvantage:
    """Quantified market advantage for an agent."""
    agent_id: str
    capability: str
    market_position: int = 0  # 0 = worst (rank among peers)
    total_peers: int = 0
    match_score: float = 0.0
    prefer_verifier_bonus: float = 0.0
    reputation_weight: float = 0.0
    advantage_level: str = "none"  # none, low, medium, high


@dataclass
class RouteAdvantage:
    """Quantified route advantage for an agent."""
    agent_id: str
    capability: str
    rank_position: int = 0
    total_candidates: int = 0
    rank_score: float = 0.0
    selected: bool = False
    advantage_level: str = "none"


@dataclass
class TrustAdvantage:
    """Quantified trust advantage between two agents."""
    source_agent_id: str
    target_agent_id: str
    trust_score: float = 0.0
    basis: str = ""  # e.g. "direct_work", "conformance", "endorsement"
    advantage_level: str = "none"


@dataclass
class SimulationSnapshot:
    """Immutable snapshot of the entire simulation state for replay/inspection."""
    snapshot_id: str
    agents: Dict[str, Dict[str, Any]]
    market_advantages: List[Dict[str, Any]]
    route_advantages: List[Dict[str, Any]]
    trust_advantages: List[Dict[str, Any]]
    captured_at: str = ""

    def __post_init__(self) -> None:
        if not self.snapshot_id:
            self.snapshot_id = str(uuid.uuid4())
        if not self.captured_at:
            self.captured_at = _now_iso()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# ReputationAndNetworkEffectsSimulator
# ---------------------------------------------------------------------------


class ReputationAndNetworkEffectsSimulator:
    """
    Simulates how verified work, conformance, and reputation produce
    route, market, and trust advantages in a peer network.

    Requires explicit policy/capability/proof inputs for all authority,
    money, side-effect, memory, or cross-peer operations.

    State transitions are modelled explicitly so later waves can inspect,
    replay, or verify them via snapshots and the underlying SQLite modules.
    """

    def __init__(
        self,
        reputation_ledger: ReputationLedger,
        reputation_graph: ReputationGraph,
        verifier_mesh: VerifierMesh,
        agent_market: AgentMarket,
        market_clearing: MarketClearingEngine,
        mesh_router: MeshRouter,
        peer_registry: PeerRegistry,
    ) -> None:
        self._ledger = reputation_ledger
        self._graph = reputation_graph
        self._verifier_mesh = verifier_mesh
        self._market = agent_market
        self._market_clearing = market_clearing
        self._mesh_router = mesh_router
        self._peer_registry = peer_registry

        self._agents: Dict[str, AgentState] = {}
        self._snapshots: List[SimulationSnapshot] = []

    # ------------------------------------------------------------------
    # Agent management
    # ------------------------------------------------------------------

    def add_agent(
        self,
        agent_id: str,
        display_name: str,
        capabilities: Sequence[str],
        endpoint: str = "localhost:0",
        grant_id: Optional[str] = None,
    ) -> AgentState:
        """
        Add an agent to the simulation.

        Requires a grant with action 'simulation:add_agent' if provided.
        The agent is registered in the peer registry and reputation graph.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "simulation:add_agent", agent_id)

        if agent_id in self._agents:
            raise SimulatorError(f"Agent {agent_id!r} already exists")

        state = AgentState(
            agent_id=agent_id,
            display_name=display_name,
            capabilities=list(capabilities),
        )
        self._agents[agent_id] = state

        # Register in peer registry
        card = create_card(
            agent_id=agent_id,
            display_name=display_name,
            endpoint=endpoint,
            capabilities=list(capabilities),
        )
        self._peer_registry.register(card)

        # Create node in reputation graph
        self._graph.get_or_create_node(
            node_id=agent_id,
            node_type="agent",
            label=display_name,
        )

        # Create capability nodes and default domain node
        for cap in capabilities:
            self._graph.get_or_create_node(
                node_id=f"cap:{cap}",
                node_type="capability",
                label=cap,
            )

        return state

    def get_agent(self, agent_id: str) -> AgentState:
        """Retrieve an agent state, raising if not found."""
        if agent_id not in self._agents:
            raise AgentNotFoundError(agent_id)
        return self._agents[agent_id]

    # ------------------------------------------------------------------
    # Verified work recording
    # ------------------------------------------------------------------

    def record_verified_work(
        self,
        agent_id: str,
        capability: str,
        description: str,
        verifier_id: str,
        proof: Optional[Proof] = None,
        grant_id: Optional[str] = None,
    ) -> WorkCompletion:
        """
        Record a verified work completion for an agent.

        A proof must be provided that is in PASSED state, or a verifier
        run is triggered.  The work updates the agent's work history,
        reputation score (via the ledger), and reputation graph.

        Requires a grant with action 'simulation:record_work' if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "simulation:record_work", agent_id)

        agent = self.get_agent(agent_id)

        # Verify proof or run verifier
        if proof is not None:
            if proof.state != ProofState.PASSED.value:
                raise InsufficientProofError(
                    f"Proof {proof.proof_id} is not in PASSED state (current: {proof.state})"
                )
            passed = True
        else:
            try:
                run = self._verifier_mesh.run(verifier_id)
                passed = run.passed
            except KeyError:
                raise InsufficientProofError(f"Verifier {verifier_id!r} not registered")

        score_delta = 1.0 if passed else -2.0  # strong penalty for failed work

        # Record reputation delta
        self._ledger.record(
            agent_id=agent_id,
            event_type="verified_work",
            score_delta=score_delta,
            evidence=f"cap={capability} desc={description} verifier={verifier_id}",
        )

        # Record in reputation graph (agent -> capability edge)
        cap_node_id = f"cap:{capability}"
        self._graph.get_or_create_node(node_id=cap_node_id, node_type="capability", label=capability)

        if passed:
            self._graph.record_success(
                source_id=agent_id,
                target_id=cap_node_id,
                weight=1.0,
                metadata={"verifier": verifier_id},
            )
        else:
            self._graph.record_failure(
                source_id=agent_id,
                target_id=cap_node_id,
                weight=1.0,
                metadata={"verifier": verifier_id},
            )

        completion = WorkCompletion(
            agent_id=agent_id,
            capability=capability,
            description=description,
            verifier_id=verifier_id,
            proof_id=proof.proof_id if proof else "",
            passed=passed,
            score_delta=score_delta,
        )
        agent.completed_work.append(completion)
        agent.reputation_score = self._ledger.score(agent_id)

        return completion

    # ------------------------------------------------------------------
    # Conformance
    # ------------------------------------------------------------------

    def record_conformance(
        self,
        agent_id: str,
        capability: str,
        passed: bool,
        score: float = 1.0,
        details: str = "",
        grant_id: Optional[str] = None,
    ) -> ConformanceResult:
        """
        Record a conformance check result for an agent on a capability.

        Conformance results affect the agent's trustworthiness and
        contribute to market and routing advantages.

        Requires a grant with action 'simulation:record_conformance' if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "simulation:record_conformance", agent_id)

        agent = self.get_agent(agent_id)

        if not (0.0 <= score <= 1.0):
            raise ValueError(f"Conformance score must be in [0.0, 1.0], got {score}")

        result = ConformanceResult(
            agent_id=agent_id,
            capability=capability,
            passed=passed,
            score=score,
            details=details,
        )
        agent.conformance_results.append(result)

        # Update reputation graph with endorsement from implicit conformance authority
        cap_node_id = f"cap:{capability}"
        self._graph.get_or_create_node(node_id=cap_node_id, node_type="capability", label=capability)

        self._graph.record_endorsement(
            source_id="conformance",
            target_id=agent_id,
            weight=score,
            metadata={"capability": capability, "passed": passed},
        )

        return result

    # ------------------------------------------------------------------
    # Market advantage simulation
    # ------------------------------------------------------------------

    def simulate_market_advantage(
        self,
        agent_id: str,
        capability: str,
        buyer_id: str = "test-buyer",
        max_price: float = float("inf"),
        grant_id: Optional[str] = None,
    ) -> MarketAdvantage:
        """
        Compute the market advantage for an agent with respect to a capability.

        Creates market listings for all agents with the capability, then
        uses the MarketClearingEngine to rank them.  Returns the agent's
        position and advantage level.

        Requires a grant with action 'simulation:market_advantage' if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "simulation:market_advantage", agent_id)

        agent = self.get_agent(agent_id)
        if capability not in agent.capabilities:
            return MarketAdvantage(
                agent_id=agent_id,
                capability=capability,
                market_position=0,
                total_peers=0,
                advantage_level="none",
            )

        # Create listings for all agents with this capability
        peers_with_cap = [
            a for a in self._agents.values()
            if capability in a.capabilities
        ]
        listing_ids: List[str] = []

        for peer in peers_with_cap:
            rep_score = self._ledger.score(peer.agent_id)
            listing = self._market.create_listing(
                seller_id=peer.agent_id,
                affordance_name=capability,
                description=f"Capability: {capability}",
                price=max(0.01, 10.0 - rep_score),  # higher rep → lower price
                required_capabilities=[capability],
                verifier="conformance" if peer.conformance_score(capability) > 0.5 else "",
            )
            listing_ids.append(listing.listing_id)

        # Run market clearing
        match_req = MatchRequest(
            buyer_id=buyer_id,
            required_capabilities=[capability],
            max_price=max_price,
            min_reputation=-100.0,
        )
        match = self._market_clearing.find_best_listing(match_req)

        # Determine agent's position
        all_listings = [
            l for l in self._market.list_listings(status="active")
            if l.affordance_name == capability
        ]
        # Sort by ranking_fn
        sorted_listings = sorted(
            all_listings,
            key=lambda l: (-self._market_clearing._ranking_fn(l, match_req), l.listing_id),
        )

        position = 0
        total = len(sorted_listings)
        for i, l in enumerate(sorted_listings):
            if l.seller_id == agent_id:
                position = i + 1  # 1-indexed
                break

        if position == 0:
            advantage_level = "none"
        elif position == 1:
            advantage_level = "high"
        elif position <= max(1, total // 3):
            advantage_level = "medium"
        else:
            advantage_level = "low"

        return MarketAdvantage(
            agent_id=agent_id,
            capability=capability,
            market_position=position,
            total_peers=total,
            match_score=match.score if match.listing and match.listing.seller_id == agent_id else 0.0,
            prefer_verifier_bonus=0.0,
            reputation_weight=self._ledger.score(agent_id) * 0.05,
            advantage_level=advantage_level,
        )

    # ------------------------------------------------------------------
    # Route advantage simulation
    # ------------------------------------------------------------------

    def simulate_route_advantage(
        self,
        agent_id: str,
        capability: str,
        max_price: float = float("inf"),
        min_reputation: float = float("-inf"),
        grant_id: Optional[str] = None,
    ) -> RouteAdvantage:
        """
        Compute the route advantage for an agent for a capability.

        Uses the MeshRouter to rank all peers and returns the agent's
        ranking position and advantage level.

        Requires a grant with action 'simulation:route_advantage' if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "simulation:route_advantage", agent_id)

        # Ensure all agents are registered as peers with listing prices
        for a in self._agents.values():
            if capability in a.capabilities:
                rep_score = self._ledger.score(a.agent_id)
                # Create listing so market can find price
                existing = self._market.list_listings(seller_id=a.agent_id)
                if not any(l.affordance_name == capability for l in existing):
                    self._market.create_listing(
                        seller_id=a.agent_id,
                        affordance_name=capability,
                        price=max(0.01, 10.0 - rep_score),
                        required_capabilities=[capability],
                    )

        req = RouteRequest(
            required_capability=capability,
            max_price=max_price,
            min_reputation=min_reputation,
        )
        decision = self._mesh_router.route(req)

        # Build sorted candidate list manually
        cards = self._peer_registry.find_by_capability(capability)
        candidates: List[RouteCandidate] = []
        for card in cards:
            rep_score = self._ledger.score(card.agent_id)
            listings = [
                l for l in self._market.list_listings(seller_id=card.agent_id, status="active")
                if capability in l.required_capabilities
            ]
            price = min(l.price for l in listings) if listings else 0.0
            rank_score = rep_score * 10.0 - price
            candidates.append(RouteCandidate(
                agent_id=card.agent_id,
                display_name=card.display_name,
                endpoint=card.endpoint,
                capability=capability,
                reputation_score=rep_score,
                listing_price=price,
                reachable=True,
                rank_score=rank_score,
                explanation="",
            ))

        candidates.sort(key=lambda c: (-c.rank_score, c.agent_id))

        rank = 0
        for i, c in enumerate(candidates):
            if c.agent_id == agent_id:
                rank = i + 1
                break

        selected = decision.accepted and decision.candidate is not None and decision.candidate.agent_id == agent_id

        if rank == 1:
            advantage_level = "high"
        elif 2 <= rank <= 3:
            advantage_level = "medium"
        elif rank > 3:
            advantage_level = "low"
        else:
            advantage_level = "none"

        return RouteAdvantage(
            agent_id=agent_id,
            capability=capability,
            rank_position=rank,
            total_candidates=len(candidates),
            rank_score=candidates[rank - 1].rank_score if rank > 0 else 0.0,
            selected=selected,
            advantage_level=advantage_level,
        )

    # ------------------------------------------------------------------
    # Trust advantage simulation
    # ------------------------------------------------------------------

    def simulate_trust_advantage(
        self,
        source_agent_id: str,
        target_agent_id: str,
        grant_id: Optional[str] = None,
    ) -> TrustAdvantage:
        """
        Compute the trust advantage between two agents.

        Trust is derived from:
        - Direct work interactions (edges in reputation graph)
        - Conformance of the target agent
        - Mutual capability endorsements

        Requires a grant with action 'simulation:trust_advantage' if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "simulation:trust_advantage", source_agent_id)

        self.get_agent(source_agent_id)
        target = self.get_agent(target_agent_id)

        # Bidirectional reputation score
        score = self._graph.score_for_agent_by_counterparty(source_agent_id, target_agent_id)

        # Weight by target's overall reputation
        ledger_score = self._ledger.score(target_agent_id)
        # Normalize to [0, 1] range for compositing
        ledger_norm = max(0.0, min(1.0, (ledger_score + 10.0) / 20.0))

        # Target's average conformance across capabilities
        conf_avg = target.conformance_score()

        # Composite trust score
        trust = 0.4 * score.success_rate + 0.3 * ledger_norm + 0.3 * conf_avg

        if score.edge_count == 0:
            basis = "reputation_only"
        elif ledger_norm > 0.5:
            basis = "direct_work"
        else:
            basis = "conformance"

        if trust >= 0.7:
            advantage_level = "high"
        elif trust >= 0.4:
            advantage_level = "medium"
        elif trust > 0.0:
            advantage_level = "low"
        else:
            advantage_level = "none"

        # Store in agent state
        source = self._agents[source_agent_id]
        source.trust_scores[target_agent_id] = trust

        return TrustAdvantage(
            source_agent_id=source_agent_id,
            target_agent_id=target_agent_id,
            trust_score=trust,
            basis=basis,
            advantage_level=advantage_level,
        )

    # ------------------------------------------------------------------
    # Network effects summary
    # ------------------------------------------------------------------

    def get_network_effects_summary(
        self,
        agent_id: str,
        grant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Produce a summary of all network effects for an agent.

        Aggregates market, route, and trust advantages across all
        the agent's capabilities.

        Requires a grant with action 'simulation:summary' if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "simulation:summary", agent_id)

        agent = self.get_agent(agent_id)

        market_advantages: List[MarketAdvantage] = []
        route_advantages: List[RouteAdvantage] = []
        for cap in agent.capabilities:
            market_advantages.append(self.simulate_market_advantage(agent_id, cap))
            route_advantages.append(self.simulate_route_advantage(agent_id, cap))

        trust_advantages: List[TrustAdvantage] = []
        for other_id in self._agents:
            if other_id != agent_id:
                trust_advantages.append(self.simulate_trust_advantage(agent_id, other_id))

        # Compute aggregate advantage levels
        def _level_to_num(level: str) -> int:
            return {"high": 3, "medium": 2, "low": 1, "none": 0}.get(level, 0)

        avg_market = sum(_level_to_num(m.advantage_level) for m in market_advantages) / max(1, len(market_advantages))
        avg_route = sum(_level_to_num(r.advantage_level) for r in route_advantages) / max(1, len(route_advantages))
        avg_trust = sum(_level_to_num(t.advantage_level) for t in trust_advantages) / max(1, len(trust_advantages))

        overall = (avg_market + avg_route + avg_trust) / 3.0

        return {
            "agent_id": agent_id,
            "display_name": agent.display_name,
            "reputation_score": agent.reputation_score,
            "total_completed_work": len(agent.completed_work),
            "work_pass_rate": agent.work_pass_rate(),
            "conformance_score": agent.conformance_score(),
            "market_advantages": [
                {"capability": m.capability, "position": m.market_position,
                 "total_peers": m.total_peers, "level": m.advantage_level}
                for m in market_advantages
            ],
            "route_advantages": [
                {"capability": r.capability, "rank": r.rank_position,
                 "total_candidates": r.total_candidates, "selected": r.selected,
                 "level": r.advantage_level}
                for r in route_advantages
            ],
            "trust_advantages": [
                {"peer": t.target_agent_id, "trust_score": round(t.trust_score, 3),
                 "basis": t.basis, "level": t.advantage_level}
                for t in trust_advantages
            ],
            "aggregate_advantage": {
                "market": round(avg_market, 2),
                "route": round(avg_route, 2),
                "trust": round(avg_trust, 2),
                "overall": round(overall, 2),
            },
        }

    # ------------------------------------------------------------------
    # Snapshots
    # ------------------------------------------------------------------

    def take_snapshot(self) -> SimulationSnapshot:
        """Capture an immutable snapshot of the current simulation state."""
        market_adv: List[Dict[str, Any]] = []
        route_adv: List[Dict[str, Any]] = []
        trust_adv: List[Dict[str, Any]] = []

        for agent_id in self._agents:
            summary = self.get_network_effects_summary(agent_id)
            for m in summary["market_advantages"]:
                market_adv.append({"agent_id": agent_id, **m})
            for r in summary["route_advantages"]:
                route_adv.append({"agent_id": agent_id, **r})
            for t in summary["trust_advantages"]:
                trust_adv.append({"from": agent_id, **t})

        agents_dict = {
            a.agent_id: {
                "display_name": a.display_name,
                "capabilities": a.capabilities,
                "reputation_score": a.reputation_score,
                "completed_work_count": len(a.completed_work),
                "conformance_count": len(a.conformance_results),
                "trust_scores": a.trust_scores,
            }
            for a in self._agents.values()
        }

        snapshot = SimulationSnapshot(
            agents=agents_dict,
            market_advantages=market_adv,
            route_advantages=route_adv,
            trust_advantages=trust_adv,
        )
        self._snapshots.append(snapshot)
        return snapshot

    def get_snapshots(self) -> List[SimulationSnapshot]:
        """Return all captured snapshots."""
        return list(self._snapshots)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _require_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        """Placeholder authority check.  Real implementations would plug
        into CapabilityWallet.authorize_action."""
        if not grant_id:
            raise CapabilityRequiredError(
                f"Grant ID required for action '{action_kind}' on '{target}', but none provided"
            )
        # In a full integration this would delegate to CapabilityWallet
        # For the simulator slice we accept any non-empty grant_id

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        self._ledger.close()
        self._graph.close()
        self._verifier_mesh.close()
        self._market.close()
        self._mesh_router.close()
        self._peer_registry.close()


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def create_simulator(
    ledger_db: str = ":memory:",
    graph_db: str = ":memory:",
    verifier_db: str = ":memory:",
    market_db: str = ":memory:",
    clearing_db: str = ":memory:",
    router_db: str = ":memory:",
    peer_db: str = ":memory:",
) -> ReputationAndNetworkEffectsSimulator:
    """Create a fully wired simulator with in-memory stores."""
    ledger = ReputationLedger(ledger_db)
    graph = ReputationGraph(graph_db)
    verifier_mesh = VerifierMesh(verifier_db)
    agent_market = AgentMarket(market_db)
    market_clearing = MarketClearingEngine(agent_market, ledger, clearing_db)
    peer_registry = PeerRegistry(peer_db)
    mesh_router = MeshRouter(peer_registry, ledger, agent_market, router_db)
    return ReputationAndNetworkEffectsSimulator(
        reputation_ledger=ledger,
        reputation_graph=graph,
        verifier_mesh=verifier_mesh,
        agent_market=agent_market,
        market_clearing=market_clearing,
        mesh_router=mesh_router,
        peer_registry=peer_registry,
    )
