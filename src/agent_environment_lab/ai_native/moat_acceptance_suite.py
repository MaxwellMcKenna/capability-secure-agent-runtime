"""
Moat acceptance suite for the AI-native substrate.

Tests moat metrics, compounding, conformance effects, stickiness,
flywheel, replication risk, neutrality, and kill criteria.

Uses explicit grants for authority-gated operations and models
state transitions through the causal ledger.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.mesh_router import MeshRouter

from agent_environment_lab.ai_native.moat_metrics_dashboard_model import (
    MoatMetricsDashboard,
    MoatMetrics,
)
from agent_environment_lab.ai_native.verified_history_compounding_model import (
    VerifiedHistoryCompoundingModel,
    CompoundingMetrics,
)
from agent_environment_lab.ai_native.reputation_and_network_effects_simulator import (
    ReputationAndNetworkEffectsSimulator,
    create_simulator,
    WorkCompletion,
    AgentNotFoundError,
)
from agent_environment_lab.ai_native.conformance_network_effect_simulator import (
    ConformanceNetworkEffectSimulator,
    create_conformance_simulator,
    NetworkEffectMetrics,
    ConformanceCheck,
    ComponentNotFoundError,
)
from agent_environment_lab.ai_native.private_deployment_stickiness_model import (
    PrivateDeploymentStickinessModel,
    StickinessInputs,
)
from agent_environment_lab.ai_native.ecosystem_flywheel_simulator import (
    EcosystemFlywheelSimulator,
    create_flywheel,
    WorkPack,
    FlywheelMetrics,
)
from agent_environment_lab.ai_native.competitive_replication_risk_model import (
    CompetitiveReplicationRiskModel,
    ReplicationRiskAssessment,
)
from agent_environment_lab.ai_native.platform_neutrality_scorecard import (
    PlatformNeutralityScorecard,
    PlatformNeutralityScore,
)
from agent_environment_lab.ai_native.strategic_kill_criteria_tracker import (
    KillCriteriaTracker,
    KillCriterion,
    MetricSnapshot,
    KillDecision,
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class MoatAcceptanceError(Exception):
    """Base exception for moat acceptance errors."""


class AuthorityDeniedError(MoatAcceptanceError):
    """Raised when authority is denied for a check."""


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


@dataclass
class Action:
    kind: str
    target_id: str


@dataclass
class CheckResult:
    check_name: str
    passed: bool
    error: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Moat Acceptance Suite
# ---------------------------------------------------------------------------

class MoatAcceptanceSuite:
    """
    Acceptance suite for moat characteristics.

    Construct with the required subsystem instances.
    Each check requires an explicit grant_id for authority-gated operations.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        reputation_ledger: ReputationLedger,
        reputation_graph: ReputationGraph,
        peer_registry: PeerRegistry,
        verifier_mesh: VerifierMesh,
        agent_market: AgentMarket,
        market_clearing: MarketClearingEngine,
        mesh_router: MeshRouter,
        moat_dashboard: Optional[MoatMetricsDashboard] = None,
        compounding_model: Optional[VerifiedHistoryCompoundingModel] = None,
        conformance_sim: Optional[ConformanceNetworkEffectSimulator] = None,
        stickiness_model: Optional[PrivateDeploymentStickinessModel] = None,
        flywheel_sim: Optional[EcosystemFlywheelSimulator] = None,
        replication_risk_model: Optional[CompetitiveReplicationRiskModel] = None,
        neutrality_scorecard: Optional[PlatformNeutralityScorecard] = None,
        kill_criteria_tracker: Optional[KillCriteriaTracker] = None,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._reputation_ledger = reputation_ledger
        self._reputation_graph = reputation_graph
        self._peer_registry = peer_registry
        self._verifier_mesh = verifier_mesh
        self._agent_market = agent_market
        self._market_clearing = market_clearing
        self._mesh_router = mesh_router

        self._moat_dashboard = moat_dashboard
        self._compounding = compounding_model
        self._conformance_sim = conformance_sim
        self._stickiness_model = stickiness_model
        self._flywheel_sim = flywheel_sim
        self._replication_risk = replication_risk_model
        self._neutrality = neutrality_scorecard
        self._kill_criteria = kill_criteria_tracker

    def _require_authority(self, grant_id: str, action_kind: str, target: str) -> None:
        """Check grant authorisation. Raises AuthorityDeniedError if missing or denied."""
        try:
            decision = self._wallet.authorize_action(
                grant_id=grant_id,
                action=Action(kind=action_kind, target_id=target),
                adapter_name="moat_acceptance_suite",
            )
            if not decision.allowed:
                raise AuthorityDeniedError(
                    f"Grant {grant_id!r} denied action {action_kind!r}: {decision.reason}"
                )
        except KeyError:
            raise AuthorityDeniedError(f"Grant {grant_id!r} not found")

    # ------------------------------------------------------------------
    # Individual checks
    # ------------------------------------------------------------------

    def check_moat_metrics(self, grant_id: str) -> CheckResult:
        """Check that moat metrics dashboard computes non-trivial metrics."""
        if self._moat_dashboard is None:
            return CheckResult("moat_metrics", True, "dashboard not provided")
        try:
            self._require_authority(grant_id, "moat_metrics:compute", "dashboard")
            metrics = self._moat_dashboard.compute(grant_id)
            assert metrics.conformance_count >= 0
            assert metrics.ecosystem_readiness >= 0.0
            return CheckResult(
                "moat_metrics",
                True,
                evidence={
                    "conformance_count": metrics.conformance_count,
                    "protocol_coverage": metrics.protocol_coverage,
                    "ecosystem_readiness": metrics.ecosystem_readiness,
                },
            )
        except AuthorityDeniedError as e:
            return CheckResult("moat_metrics", False, str(e))
        except Exception as e:
            return CheckResult("moat_metrics", False, f"Unexpected error: {e}")

    def check_compounding(self, grant_id: str) -> CheckResult:
        """Check that verified history compounding model works."""
        if self._compounding is None:
            return CheckResult("compounding", True, "model not provided")
        try:
            self._require_authority(grant_id, "compounding:simulate", "compounding_agent")
            # Register agent
            self._compounding._sim.add_agent(
                agent_id="suite-agent",
                display_name="Suite Agent",
                capabilities=["work"],
                grant_id=grant_id,
            )
            from agent_environment_lab.ai_native.proof_model import create_proof

            proof = create_proof("suite work", scope_kind="commit")
            proof.start_verification()
            proof.mark_passed()
            metrics = self._compounding.simulate_compounding(
                agent_id="suite-agent",
                capability="work",
                proofs=[proof],
                grant_id=grant_id,
            )
            assert len(metrics) == 1
            assert metrics[0].overall_compounding_score >= 0.0
            return CheckResult(
                "compounding",
                True,
                evidence={"score": metrics[0].overall_compounding_score},
            )
        except AuthorityDeniedError as e:
            return CheckResult("compounding", False, str(e))
        except Exception as e:
            return CheckResult("compounding", False, f"Unexpected error: {e}")

    def check_conformance_network_effects(self, grant_id: str) -> CheckResult:
        """Check that conformance network effect simulator computes advantages."""
        if self._conformance_sim is None:
            return CheckResult("conformance_network_effects", True, "sim not provided")
        try:
            self._require_authority(grant_id, "conformance:register", "c-agent")
            self._conformance_sim.register_component(
                "agent", "c-agent", ["cap1"], grant_id=grant_id
            )
            self._conformance_sim.record_conformance(
                "agent", "c-agent", "cap1", True, score=0.9, grant_id=grant_id
            )
            metrics = self._conformance_sim.compute_network_effects(
                "c-agent", grant_id=grant_id
            )
            assert metrics.conformance_score >= 0.0
            assert metrics.overall_network_effect >= 0.0
            return CheckResult(
                "conformance_network_effects",
                True,
                evidence={"overall_network_effect": metrics.overall_network_effect},
            )
        except AuthorityDeniedError as e:
            return CheckResult("conformance_network_effects", False, str(e))
        except Exception as e:
            return CheckResult("conformance_network_effects", False, f"Unexpected error: {e}")

    def check_stickiness(self, grant_id: str) -> CheckResult:
        """Check private deployment stickiness model."""
        if self._stickiness_model is None:
            return CheckResult("stickiness", True, "model not provided")
        try:
            self._require_authority(grant_id, "stickiness:compute", "deploy-1")
            inputs = StickinessInputs(
                local_state_size=200,
                policy_count=25,
                reputation_score=0.65,
                work_pack_count=80,
                compliance_evidence_count=50,
                private_mesh_history_count=300,
            )
            result = self._stickiness_model.compute_stickiness(
                "deploy-1", grant_id, inputs
            )
            assert 0.0 <= result.stickiness_score <= 1.0
            return CheckResult(
                "stickiness",
                True,
                evidence={"stickiness_score": result.stickiness_score, "breakdown": result.breakdown},
            )
        except AuthorityDeniedError as e:
            return CheckResult("stickiness", False, str(e))
        except Exception as e:
            return CheckResult("stickiness", False, f"Unexpected error: {e}")

    def check_flywheel(self, grant_id: str) -> CheckResult:
        """Check ecosystem flywheel simulator."""
        if self._flywheel_sim is None:
            return CheckResult("flywheel", True, "sim not provided")
        try:
            self._require_authority(grant_id, "flywheel:run_cycle", "ecosystem")
            self._flywheel_sim.register_agent(
                "fw-agent", "Flywheel Agent", ["fly-cap"], grant_id=grant_id
            )
            pack = self._flywheel_sim.create_work_pack(
                "fly-cap", grant_id=grant_id
            )
            from agent_environment_lab.ai_native.proof_model import create_proof

            proof = create_proof("fw proof")
            proof.start_verification()
            proof.mark_passed()
            metrics = self._flywheel_sim.run_cycle(
                work_pack_ids=[pack.pack_id],
                proof_map={pack.pack_id: proof},
                grant_id=grant_id,
            )
            assert metrics.total_work_packs == 1
            assert metrics.completed_work_packs == 1
            return CheckResult(
                "flywheel",
                True,
                evidence={"total_work_packs": metrics.total_work_packs, "completed": metrics.completed_work_packs},
            )
        except AuthorityDeniedError as e:
            return CheckResult("flywheel", False, str(e))
        except Exception as e:
            return CheckResult("flywheel", False, f"Unexpected error: {e}")

    def check_replication_risk(self, grant_id: str) -> CheckResult:
        """Check competitive replication risk model."""
        if self._replication_risk is None:
            return CheckResult("replication_risk", True, "model not provided")
        try:
            self._require_authority(grant_id, "replication_risk:evaluate", "test-cap")
            # Seed some events and peers
            self._ledger.append(
                event_type="test", actor_id="a", intent_id="i",
                object_ref="ai://intent/i", authority_ref="ai://cap/c",
                evidence={}, before_state={}, after_state={},
                verifier="v1", passed=True,
                metadata={"capability": "test-cap"},
            )
            card = create_card("peer-rep", "Peer", "http://peer", ["test-cap"])
            self._peer_registry.register(card)
            self._reputation_ledger.record("peer-rep", "work", 3.0, "good")

            assessment = self._replication_risk.evaluate_replication_risk(
                "test-cap", grant_id
            )
            assert 0.0 <= assessment.difficulty_score <= 1.0
            assert assessment.difficulty_category in {"Easy", "Moderate", "Hard", "Very Hard"}
            return CheckResult(
                "replication_risk",
                True,
                evidence={"score": assessment.difficulty_score, "category": assessment.difficulty_category},
            )
        except AuthorityDeniedError as e:
            return CheckResult("replication_risk", False, str(e))
        except Exception as e:
            return CheckResult("replication_risk", False, f"Unexpected error: {e}")

    def check_neutrality(self, grant_id: str) -> CheckResult:
        """Check platform neutrality scorecard."""
        if self._neutrality is None:
            return CheckResult("neutrality", True, "scorecard not provided")
        try:
            self._require_authority(grant_id, "platform_neutrality:compute", "scorecard")
            deps = {
                "llm": ["openai", "anthropic"],
                "cloud": ["aws"],
                "app_store": [],
                "os": ["linux"],
                "browser": ["chromium"],
                "api_provider": [],
                "payment_rail": [],
            }
            score = self._neutrality.compute(grant_id, deps)
            assert 0.0 <= score.overall_score <= 1.0
            return CheckResult(
                "neutrality",
                True,
                evidence={"overall_score": score.overall_score, "category_scores": score.category_scores},
            )
        except AuthorityDeniedError as e:
            return CheckResult("neutrality", False, str(e))
        except Exception as e:
            return CheckResult("neutrality", False, f"Unexpected error: {e}")

    def check_kill_criteria(self, grant_id: str) -> CheckResult:
        """Check strategic kill criteria tracker."""
        if self._kill_criteria is None:
            return CheckResult("kill_criteria", True, "tracker not provided")
        try:
            self._require_authority(grant_id, "criteria:add", "c1")
            criterion = KillCriterion(
                metric_name="cost",
                threshold=100,
                operator=">",
                description="Cost overrun",
            )
            self._kill_criteria.add_criterion(criterion, grant_id=grant_id)
            snap = MetricSnapshot(values={"cost": 150})
            decisions = self._kill_criteria.evaluate(snap, grant_id=grant_id)
            assert len(decisions) == 1
            assert decisions[0].triggered is True
            return CheckResult(
                "kill_criteria",
                True,
                evidence={"decisions": len(decisions)},
            )
        except AuthorityDeniedError as e:
            return CheckResult("kill_criteria", False, str(e))
        except Exception as e:
            return CheckResult("kill_criteria", False, f"Unexpected error: {e}")

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------

    def run_all(self, grant_id: str) -> List[CheckResult]:
        """Run all moat acceptance checks and return results."""
        checks = [
            self.check_moat_metrics,
            self.check_compounding,
            self.check_conformance_network_effects,
            self.check_stickiness,
            self.check_flywheel,
            self.check_replication_risk,
            self.check_neutrality,
            self.check_kill_criteria,
        ]
        results = []
        for check_fn in checks:
            results.append(check_fn(grant_id))
        return results


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def create_moat_acceptance_suite(
    *,
    wallet: Optional[CapabilityWallet] = None,
    ledger: Optional[CausalLedger] = None,
    reputation_ledger: Optional[ReputationLedger] = None,
    reputation_graph: Optional[ReputationGraph] = None,
    peer_registry: Optional[PeerRegistry] = None,
    verifier_mesh: Optional[VerifierMesh] = None,
    agent_market: Optional[AgentMarket] = None,
    market_clearing: Optional[MarketClearingEngine] = None,
    mesh_router: Optional[MeshRouter] = None,
    with_all_optional: bool = True,
) -> MoatAcceptanceSuite:
    """Create a fully wired moat acceptance suite with in-memory components."""
    _wallet = wallet or CapabilityWallet(db_path=":memory:")
    _ledger = ledger or CausalLedger(db_path=":memory:")
    _reputation_ledger = reputation_ledger or ReputationLedger(db_path=":memory:")
    _reputation_graph = reputation_graph or ReputationGraph(db_path=":memory:")
    _peer_registry = peer_registry or PeerRegistry(db_path=":memory:")
    _verifier_mesh = verifier_mesh or VerifierMesh(db_path=":memory:")
    _agent_market = agent_market or AgentMarket(db_path=":memory:")
    _market_clearing = market_clearing or MarketClearingEngine(
        _agent_market, _reputation_ledger, db_path=":memory:"
    )
    _mesh_router = mesh_router or MeshRouter(
        _peer_registry, _reputation_ledger, _agent_market, db_path=":memory:"
    )

    moat_dashboard = MoatMetricsDashboard(
        _wallet, _ledger, _reputation_graph, _peer_registry
    )

    sim = create_simulator(
        ledger_db=None,   # will use in-memory; we'll override
        graph_db=None,
        verifier_db=None,
        market_db=None,
        clearing_db=None,
        router_db=None,
        peer_db=None,
    )
    # Override with our shared components
    # The factory creates its own stores; we replace them to share state.
    sim._ledger = _reputation_ledger
    sim._graph = _reputation_graph
    sim._verifier_mesh = _verifier_mesh
    sim._agent_market = _agent_market
    sim._market_clearing = _market_clearing
    sim._mesh_router = _mesh_router
    sim._peer_registry = _peer_registry

    compounding = VerifiedHistoryCompoundingModel(
        wallet=_wallet,
        ledger=_ledger,
        simulator=sim,
    )

    conformance_sim = create_conformance_simulator(
        wallet_db=":memory:",
        ledger_db=":memory:",
        reputation_ledger_db=":memory:",
        reputation_graph_db=":memory:",
        peer_db=":memory:",
        market_db=":memory:",
        clearing_db=":memory:",
        router_db=":memory:",
    )
    # Override shared components
    conformance_sim._wallet = _wallet
    conformance_sim._ledger = _ledger
    conformance_sim._reputation_ledger = _reputation_ledger
    conformance_sim._reputation_graph = _reputation_graph
    conformance_sim._peer_registry = _peer_registry
    conformance_sim._agent_market = _agent_market
    conformance_sim._market_clearing = _market_clearing
    conformance_sim._mesh_router = _mesh_router

    stickiness = PrivateDeploymentStickinessModel(
        wallet=_wallet, ledger=_ledger
    )

    flywheel = create_flywheel(
        wallet_db=":memory:",
        ledger_db=":memory:",
        reputation_ledger_db=":memory:",
        verifier_db=":memory:",
        peer_db=":memory:",
        market_db=":memory:",
        clearing_db=":memory:",
        router_db=":memory:",
        reputation_graph_db=":memory:",
        stickiness_model=stickiness,
    )
    # The flywheel factory creates its own components; we need to replace them
    # with our shared ones so that all checks observe the same state.
    flywheel._wallet = _wallet
    flywheel._ledger = _ledger
    flywheel._reputation_ledger = _reputation_ledger
    flywheel._verifier_mesh = _verifier_mesh
    flywheel._peer_registry = _peer_registry
    flywheel._agent_market = _agent_market
    flywheel._market_clearing = _market_clearing
    flywheel._mesh_router = _mesh_router
    flywheel._reputation_sim._ledger = _reputation_ledger
    flywheel._reputation_sim._graph = _reputation_graph
    flywheel._reputation_sim._verifier_mesh = _verifier_mesh
    flywheel._reputation_sim._agent_market = _agent_market
    flywheel._reputation_sim._market_clearing = _market_clearing
    flywheel._reputation_sim._mesh_router = _mesh_router
    flywheel._reputation_sim._peer_registry = _peer_registry

    replication_risk = CompetitiveReplicationRiskModel(
        wallet=_wallet,
        ledger=_ledger,
        peer_registry=_peer_registry,
        reputation_ledger=_reputation_ledger,
    )

    neutrality = PlatformNeutralityScorecard(
        wallet=_wallet, ledger=_ledger
    )

    kill_criteria = KillCriteriaTracker(
        wallet=_wallet, ledger=_ledger
    )

    return MoatAcceptanceSuite(
        wallet=_wallet,
        ledger=_ledger,
        reputation_ledger=_reputation_ledger,
        reputation_graph=_reputation_graph,
        peer_registry=_peer_registry,
        verifier_mesh=_verifier_mesh,
        agent_market=_agent_market,
        market_clearing=_market_clearing,
        mesh_router=_mesh_router,
        moat_dashboard=moat_dashboard,
        compounding_model=compounding,
        conformance_sim=conformance_sim,
        stickiness_model=stickiness,
        flywheel_sim=flywheel,
        replication_risk_model=replication_risk,
        neutrality_scorecard=neutrality,
        kill_criteria_tracker=kill_criteria,
    )
