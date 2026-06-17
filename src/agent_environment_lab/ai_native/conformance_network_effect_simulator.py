"""
Conformance network effect simulator.

Models how agents, instruments, verifiers, stores, and meshes accumulate
compounding advantages from shared protocol conformance.

Every operation that involves authority, money, side effects, memory, or
cross-peer communication requires an explicit grant (capability/proof).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, AgentCard, create_card
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.mesh_router import MeshRouter


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class ConformanceNetworkError(Exception):
    """Base exception for conformance network effect errors."""


class AuthorityDeniedError(ConformanceNetworkError):
    """Raised when the required authority grant is missing or invalid."""


class ComponentNotFoundError(ConformanceNetworkError):
    """Raised when a component is not found."""


class InvalidComponentTypeError(ConformanceNetworkError):
    """Raised when an invalid component type is used."""


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

VALID_COMPONENT_TYPES = frozenset({"agent", "instrument", "verifier", "store", "mesh"})

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")

def _generate_id() -> str:
    return str(uuid.uuid4())

@dataclass
class Action:
    kind: str
    target_id: str

# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------

@dataclass
class ConformanceCheck:
    """A single conformance check result for a component."""
    check_id: str = ""
    component_type: str = ""
    component_id: str = ""
    capability: str = ""
    passed: bool = False
    score: float = 0.0
    details: str = ""
    checked_at: str = ""

    def __post_init__(self) -> None:
        if not self.check_id:
            self.check_id = _generate_id()
        if not self.checked_at:
            self.checked_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ConformanceCheck:
        return cls(
            check_id=data.get("check_id", ""),
            component_type=data.get("component_type", ""),
            component_id=data.get("component_id", ""),
            capability=data.get("capability", ""),
            passed=data.get("passed", False),
            score=data.get("score", 0.0),
            details=data.get("details", ""),
            checked_at=data.get("checked_at", ""),
        )


@dataclass
class ComponentState:
    """Mutable state of one component in the simulation."""
    component_type: str
    component_id: str
    capabilities: List[str] = field(default_factory=list)
    conformance_checks: List[ConformanceCheck] = field(default_factory=list)
    # Derived metrics (cached)
    total_checks: int = 0
    passed_checks: int = 0
    avg_score: float = 0.0

    def record_check(self, check: ConformanceCheck) -> None:
        self.conformance_checks.append(check)
        self.total_checks += 1
        if check.passed:
            self.passed_checks += 1
        self.avg_score = (
            sum(c.score for c in self.conformance_checks) / self.total_checks
            if self.total_checks > 0
            else 0.0
        )


@dataclass
class NetworkEffectMetrics:
    """Aggregated network effect advantage for an agent."""
    agent_id: str
    conformance_score: float = 0.0          # agent's own conformance
    market_advantage: float = 0.0           # relative market position
    routing_advantage: float = 0.0          # routing preference
    trust_advantage: float = 0.0            # trust from other agents
    overall_network_effect: float = 0.0     # composite
    ecosystem_readiness: float = 0.0        # overall protocol conformance in ecosystem
    created_at: str = ""

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> NetworkEffectMetrics:
        return cls(
            agent_id=data.get("agent_id", ""),
            conformance_score=data.get("conformance_score", 0.0),
            market_advantage=data.get("market_advantage", 0.0),
            routing_advantage=data.get("routing_advantage", 0.0),
            trust_advantage=data.get("trust_advantage", 0.0),
            overall_network_effect=data.get("overall_network_effect", 0.0),
            ecosystem_readiness=data.get("ecosystem_readiness", 0.0),
            created_at=data.get("created_at", ""),
        )


# ---------------------------------------------------------------------------
# ConformanceNetworkEffectSimulator
# ---------------------------------------------------------------------------

class ConformanceNetworkEffectSimulator:
    """
    Simulates compounding advantages from protocol conformance across
    agents, instruments, verifiers, stores, and meshes.

    Uses explicit grant inputs for all authority-gated operations.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        reputation_ledger: ReputationLedger,
        reputation_graph: ReputationGraph,
        peer_registry: PeerRegistry,
        agent_market: AgentMarket,
        market_clearing: MarketClearingEngine,
        mesh_router: MeshRouter,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._reputation_ledger = reputation_ledger
        self._reputation_graph = reputation_graph
        self._peer_registry = peer_registry
        self._agent_market = agent_market
        self._market_clearing = market_clearing
        self._mesh_router = mesh_router

        # Registry of all components: key = (component_type, component_id)
        self._components: Dict[tuple[str, str], ComponentState] = {}

    # ------------------------------------------------------------------
    # Authority helper
    # ------------------------------------------------------------------

    def _require_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        try:
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=Action(kind=action_kind, target_id=target),
                adapter_name="conformance_network_effect",
            )
            if not decision.allowed:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} denied action {action_kind!r}: {decision.reason}"
                )
        except KeyError:
            raise AuthorityDeniedError(f"Grant {grant_id!r} not found")

    # ------------------------------------------------------------------
    # Component management
    # ------------------------------------------------------------------

    def register_component(
        self,
        component_type: str,
        component_id: str,
        capabilities: Optional[List[str]] = None,
        grant_id: Optional[str] = None,
    ) -> ComponentState:
        """
        Register a component (agent, instrument, verifier, store, mesh)
        in the simulation.

        Requires grant with action ``conformance:register`` if provided.
        """
        if component_type not in VALID_COMPONENT_TYPES:
            raise InvalidComponentTypeError(
                f"Invalid component type {component_type!r}; must be one of {VALID_COMPONENT_TYPES}"
            )
        if grant_id is not None:
            self._require_authority(grant_id, "conformance:register", component_id)

        key = (component_type, component_id)
        if key in self._components:
            raise ConformanceNetworkError(
                f"Component {component_type!r}/{component_id!r} already exists"
            )

        state = ComponentState(
            component_type=component_type,
            component_id=component_id,
            capabilities=capabilities or [],
        )
        self._components[key] = state

        # If agent, also register in peer registry and reputation graph
        if component_type == "agent":
            card = create_card(
                agent_id=component_id,
                display_name=component_id,
                endpoint=f"local://{component_id}",
                capabilities=capabilities or [],
            )
            self._peer_registry.publish_card(card)
            self._reputation_graph.get_or_create_node(
                node_id=component_id,
                node_type="agent",
                label=component_id,
            )

        return state

    def get_component(self, component_type: str, component_id: str) -> ComponentState:
        """Retrieve a component state, raising if not found."""
        key = (component_type, component_id)
        if key not in self._components:
            raise ComponentNotFoundError(
                f"Component {component_type!r}/{component_id!r} not found"
            )
        return self._components[key]

    # ------------------------------------------------------------------
    # Conformance recording
    # ------------------------------------------------------------------

    def record_conformance(
        self,
        component_type: str,
        component_id: str,
        capability: str,
        passed: bool,
        score: Optional[float] = None,
        details: str = "",
        grant_id: Optional[str] = None,
    ) -> ConformanceCheck:
        """
        Record a conformance check result for a component.

        Requires grant with action ``conformance:record`` if provided.
        """
        if score is None:
            score = 1.0 if passed else 0.0
        if grant_id is not None:
            self._require_authority(grant_id, "conformance:record", component_id)

        component = self.get_component(component_type, component_id)

        check = ConformanceCheck(
            component_type=component_type,
            component_id=component_id,
            capability=capability,
            passed=passed,
            score=score,
            details=details,
        )
        component.record_check(check)

        # Update reputation graph & ledger based on conformance
        # Use a pseudo-issuer "conformance" as the endorser
        self._reputation_graph.record_endorsement(
            source_id="conformance",
            target_id=component_id,
            weight=score,
            metadata={
                "component_type": component_type,
                "capability": capability,
                "passed": passed,
            },
        )

        # If agent, update its reputation ledger
        if component_type == "agent":
            self._reputation_ledger.record(
                agent_id=component_id,
                event_type="conformance",
                score_delta=score,
                evidence=f"{component_type} conformance on {capability}: {'PASS' if passed else 'FAIL'}",
            )

        return check

    # ------------------------------------------------------------------
    # Network effect computation
    # ------------------------------------------------------------------

    def compute_ecosystem_readiness(self) -> float:
        """
        Compute overall ecosystem readiness based on conformance coverage
        across all component types.

        Returns a value between 0.0 and 1.0.
        """
        if not self._components:
            return 0.0

        total = len(self._components)
        # Components that have at least one passed conformance check
        conformant = sum(
            1 for comp in self._components.values()
            if any(c.passed for c in comp.conformance_checks)
        )

        # Average conformance score across all components
        avg_score = (
            sum(comp.avg_score for comp in self._components.values()) / total
            if total > 0
            else 0.0
        )

        # Weight: 0.5 * coverage + 0.5 * average score
        coverage = conformant / total if total > 0 else 0.0
        return 0.5 * coverage + 0.5 * avg_score

    def compute_network_effects(
        self,
        agent_id: str,
        grant_id: Optional[str] = None,
    ) -> NetworkEffectMetrics:
        """
        Compute network effect advantages for a specific agent.

        Requires grant with action ``conformance:compute`` if provided.
        """
        if grant_id is not None:
            self._require_authority(grant_id, "conformance:compute", agent_id)

        agent = self.get_component("agent", agent_id)

        # 1. Agent's own conformance score
        own_conformance = agent.avg_score

        # 2. Market advantage
        market_adv = 0.0
        # Use market clearing to see where this agent ranks among all agents
        # We'll place a listing for the agent (simulate).
        # We'll use the first capability if any, otherwise a dummy.
        test_capability = agent.capabilities[0] if agent.capabilities else "general"
        # Ensure listing exists
        existing_listings = self._agent_market.list_listings(seller_id=agent_id)
        if not any(l.affordance_name == test_capability for l in existing_listings):
            self._agent_market.create_listing(
                seller_id=agent_id,
                affordance_name=test_capability,
                price=max(0.01, 10.0 - own_conformance * 10.0),  # higher conformance -> cheaper
                required_capabilities=[test_capability],
            )

        # Find market position among all agents
        all_agents = [
            c.component_id
            for c in self._components.values()
            if c.component_type == "agent"
        ]
        # Get all active listings
        all_listings = self._agent_market.list_listings(status="active")
        relevant_listings = [l for l in all_listings if l.affordance_name == test_capability]
        relevant_listings.sort(key=lambda l: l.price)  # cheaper first
        position = 0
        total = len(relevant_listings)
        for i, l in enumerate(relevant_listings):
            if l.seller_id == agent_id:
                position = i + 1
                break
        if total > 0 and position > 0:
            # Normalize: 1.0 if top, 0.0 if last
            market_adv = 1.0 - (position - 1) / total

        # 3. Routing advantage
        routing_adv = 0.0
        if test_capability:
            # Use mesh router to see how this agent ranks
            req = RouteRequest(
                required_capability=test_capability,
                max_price=float("inf"),
                min_reputation=float("-inf"),
            )
            decision = self._mesh_router.route(req)
            if decision.accepted and decision.candidate and decision.candidate.agent_id == agent_id:
                routing_adv = 1.0
            else:
                # Check rank position
                cards = self._peer_registry.find_by_capability(test_capability)
                # Compute list of candidates with scores
                candidates = []
                for card in cards:
                    rep_score = self._reputation_ledger.score(card.agent_id)
                    listings = self._agent_market.list_listings(seller_id=card.agent_id, status="active")
                    price = min(
                        (l.price for l in listings if test_capability in l.required_capabilities),
                        default=0.0,
                    )
                    rank_score = rep_score * 10.0 - price
                    candidates.append((card.agent_id, rank_score))
                candidates.sort(key=lambda x: -x[1])
                for i, (aid, _) in enumerate(candidates):
                    if aid == agent_id:
                        rank = i + 1
                        routing_adv = 1.0 - (rank - 1) / len(candidates) if len(candidates) > 0 else 0.0
                        break

        # 4. Trust advantage: average trust from other agents (using reputation graph)
        trust_scores = []
        for key, comp in self._components.items():
            if key[0] == "agent" and comp.component_id != agent_id:
                score = self._reputation_graph.score_for_agent_by_counterparty(
                    agent_id, comp.component_id
                )
                trust_scores.append(score.success_rate)
        trust_adv = sum(trust_scores) / len(trust_scores) if trust_scores else 0.0

        # Ecosystem readiness
        ecosystem = self.compute_ecosystem_readiness()

        # Overall network effect: weighted average
        overall = (
            0.25 * own_conformance
            + 0.25 * market_adv
            + 0.25 * routing_adv
            + 0.15 * trust_adv
            + 0.10 * ecosystem
        )

        return NetworkEffectMetrics(
            agent_id=agent_id,
            conformance_score=own_conformance,
            market_advantage=market_adv,
            routing_advantage=routing_adv,
            trust_advantage=trust_adv,
            overall_network_effect=overall,
            ecosystem_readiness=ecosystem,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close underlying resources (ownership remains with caller)."""
        pass  # we do not own the underlying connections


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------

def create_conformance_simulator(
    wallet_db: str = ":memory:",
    ledger_db: str = ":memory:",
    reputation_ledger_db: str = ":memory:",
    reputation_graph_db: str = ":memory:",
    peer_db: str = ":memory:",
    market_db: str = ":memory:",
    clearing_db: str = ":memory:",
    router_db: str = ":memory:",
) -> ConformanceNetworkEffectSimulator:
    """Create a fully wired simulator with in-memory stores."""
    wallet = CapabilityWallet(db_path=wallet_db)
    ledger = CausalLedger(db_path=ledger_db)
    reputation_ledger = ReputationLedger(db_path=reputation_ledger_db)
    reputation_graph = ReputationGraph(db_path=reputation_graph_db)
    peer_registry = PeerRegistry(db_path=peer_db)
    agent_market = AgentMarket(db_path=market_db)
    market_clearing = MarketClearingEngine(agent_market, reputation_ledger, clearing_db)
    mesh_router = MeshRouter(peer_registry, reputation_ledger, agent_market, router_db)
    return ConformanceNetworkEffectSimulator(
        wallet=wallet,
        ledger=ledger,
        reputation_ledger=reputation_ledger,
        reputation_graph=reputation_graph,
        peer_registry=peer_registry,
        agent_market=agent_market,
        market_clearing=market_clearing,
        mesh_router=mesh_router,
    )
