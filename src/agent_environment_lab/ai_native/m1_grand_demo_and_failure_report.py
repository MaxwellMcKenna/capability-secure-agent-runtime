"""
M1 Grand Demo and Failure Report.

Orchestrates a grand integration demo across all M1 acceptance boundaries
and produces a machine-readable gap report listing remaining shallow areas
and kill-criteria risks.

All state transitions are explicit for later inspection, replay, or verification.
Where authority, money, side effects, memory, or cross-peer communication appear,
explicit policy/capability/proof inputs are required.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agent_environment_lab.ai_native.m1_acceptance_criteria import (
    M1AcceptanceChecker,
    M1CriteriaReport,
    CriterionResult,
    CriterionStatus,
    AgentAction,
)
from agent_environment_lab.ai_native.end_to_end_mission_suite import (
    MissionSuite,
    MissionRun,
    MissionPhase,
)
from agent_environment_lab.ai_native.cross_machine_work_market_scenario import (
    CrossMachineWorkMarketRunner,
    WorkMarketScenario,
    ScenarioState,
)
from agent_environment_lab.ai_native.state_teleportation_hardening import (
    StateTeleporter,
    WorkStatePacket,
    TransferRequirement,
)
from agent_environment_lab.ai_native.third_party_interop_acceptance import (
    ThirdPartyInteropConformance,
    ThirdPartyInteropReport,
)
from agent_environment_lab.ai_native.reputation_and_network_effects_simulator import (
    ReputationAndNetworkEffectsSimulator,
    create_simulator as _reputation_create_simulator,
)
from agent_environment_lab.ai_native.private_enterprise_mesh_scenario import (
    PrivateEnterpriseMesh,
    ConstraintRule,
)
from agent_environment_lab.ai_native.moat_metrics_dashboard_model import (
    MoatMetricsDashboard,
    MoatMetrics,
)
from agent_environment_lab.ai_native.security_scorecard import (
    SecurityScorecard,
    ScorecardEngine,
    compute_scorecard,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.mesh_observability import MeshObservability
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.proof_review_queue import ProofReviewQueue
from agent_environment_lab.ai_native.verifier_attestation import (
    VerifierAttestationStore,
    create_attestation,
    compute_state_hash,
    sign_attestation,
    verify_attestation,
)
from agent_environment_lab.ai_native.capsule_transfer import CapsuleTransferService
from agent_environment_lab.ai_native.state_capsule import StateCapsule, StateCapsuleStore
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
from agent_environment_lab.ai_native.command_model import CommandModel
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.market_risk import RiskEngine
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway
from agent_environment_lab.ai_native.causal_memory_graph import CausalMemoryGraph
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner
from agent_environment_lab.ai_native.constraint_field import ConstraintField

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "1.0.0"
DEFAULT_CHECKPOINT_SECRET: bytes = b"m1-grand-demo-secret-32-bytes!!"[:32]

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class DemoStage(Enum):
    """Stages of the grand demo."""
    ACCEPTANCE = "acceptance"
    MISSION = "mission"
    WORK_MARKET = "work_market"
    STATE_TELEPORTATION = "state_teleportation"
    THIRD_PARTY = "third_party"
    REPUTATION = "reputation"
    ENTERPRISE = "enterprise"
    MOAT_METRICS = "moat_metrics"
    SECURITY_SCORECARD = "security_scorecard"


class DemoStatus(Enum):
    """Status of a demo stage."""
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    SKIPPED = "skipped"


class GapSeverity(Enum):
    """Severity of a capability gap."""
    CRITICAL = "critical"  # Kill-criteria risk
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class DemoStageResult:
    """Result of a single grand demo stage."""
    stage: str  # DemoStage value
    status: str  # DemoStatus value
    summary: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class GapArea:
    """A single gap or shallow area identified during the demo."""
    gap_id: str
    area: str
    description: str
    severity: str  # GapSeverity value
    is_kill_criteria: bool = False
    mitigation: str = ""
    affected_modules: List[str] = field(default_factory=list)
    evidence: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.gap_id:
            self.gap_id = str(uuid.uuid4())


@dataclass
class GapReport:
    """Machine-readable gap and failure report."""
    report_id: str
    generated_at: str
    overall_status: str  # "ready", "not_ready", "partial"
    total_stages: int = 0
    passed_stages: int = 0
    failed_stages: int = 0
    error_stages: int = 0
    stages: List[Dict[str, Any]] = field(default_factory=list)
    gaps: List[Dict[str, Any]] = field(default_factory=list)
    kill_criteria_risks: List[Dict[str, Any]] = field(default_factory=list)
    shallow_areas: List[Dict[str, Any]] = field(default_factory=list)
    summary: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.report_id:
            self.report_id = str(uuid.uuid4())
        if not self.generated_at:
            self.generated_at = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True, default=str)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> GapReport:
        return cls(
            report_id=data.get("report_id", ""),
            generated_at=data.get("generated_at", ""),
            overall_status=data.get("overall_status", "partial"),
            total_stages=int(data.get("total_stages", 0)),
            passed_stages=int(data.get("passed_stages", 0)),
            failed_stages=int(data.get("failed_stages", 0)),
            error_stages=int(data.get("error_stages", 0)),
            stages=data.get("stages", []),
            gaps=data.get("gaps", []),
            kill_criteria_risks=data.get("kill_criteria_risks", []),
            shallow_areas=data.get("shallow_areas", []),
            summary=data.get("summary", ""),
            metadata=data.get("metadata", {}),
        )

    @classmethod
    def from_json(cls, json_str: str) -> GapReport:
        return cls.from_dict(json.loads(json_str))


@dataclass
class GrandDemoResult:
    """Complete result of the grand demo run."""
    demo_id: str = ""
    timestamp: str = ""
    acceptance_report: Optional[M1CriteriaReport] = None
    mission_run: Optional[MissionRun] = None
    work_market_scenario: Optional[WorkMarketScenario] = None
    state_teleportation_success: Optional[bool] = None
    third_party_report: Optional[ThirdPartyInteropReport] = None
    reputation_summary: Optional[Dict[str, Any]] = None
    enterprise_mesh_summary: Optional[Dict[str, Any]] = None
    moat_metrics: Optional[MoatMetrics] = None
    security_scorecard: Optional[SecurityScorecard] = None
    gap_report: Optional[GapReport] = None
    stage_results: List[DemoStageResult] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.demo_id:
            self.demo_id = str(uuid.uuid4())
        if not self.timestamp:
            self.timestamp = _now_iso()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "demo_id": self.demo_id,
            "timestamp": self.timestamp,
            "stage_results": [asdict(s) for s in self.stage_results],
            "gap_report": self.gap_report.to_dict() if self.gap_report else None,
            "acceptance_report": {
                "all_passed": self.acceptance_report.all_passed,
                "pass_count": self.acceptance_report.pass_count,
                "fail_count": self.acceptance_report.fail_count,
            } if self.acceptance_report else None,
            "mission_phase": self.mission_run.phase if self.mission_run else None,
            "work_market_state": (
                self.work_market_scenario.state.value
                if self.work_market_scenario else None
            ),
            "state_teleportation_success": self.state_teleportation_success,
            "third_party_overall": (
                self.third_party_report.overall_passed
                if self.third_party_report else None
            ),
            "reputation_summary": self.reputation_summary,
            "enterprise_mesh_summary": self.enterprise_mesh_summary,
            "moat_readiness": (
                self.moat_metrics.ecosystem_readiness
                if self.moat_metrics else None
            ),
            "security_overall_score": (
                self.security_scorecard.overall_score
                if self.security_scorecard else None
            ),
        }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _generate_id() -> str:
    return str(uuid.uuid4())


# ---------------------------------------------------------------------------
# Grand Demo Orchestrator
# ---------------------------------------------------------------------------


class M1GrandDemo:
    """
    Orchestrates a grand integration demo across all M1 acceptance boundaries.

    Each stage exercises authority, proof, memory, or cross-peer boundaries
    and records explicit state transitions for later inspection.

    Produces a GapReport with machine-readable gaps, shallow areas,
    and kill-criteria risks.
    """

    def __init__(
        self,
        wallet: CapabilityWallet,
        ledger: CausalLedger,
        intent_store: IntentCellStore,
        command_sandbox: CommandSandbox,
        verifier_mesh: VerifierMesh,
        agent_market: AgentMarket,
        escrow_ledger: EscrowLedger,
        dispute_resolver: DisputeResolver,
        reputation_ledger: ReputationLedger,
        reputation_graph: ReputationGraph,
        peer_registry: PeerRegistry,
        mesh_router: MeshRouter,
        mesh_observability: MeshObservability,
        market_clearing: MarketClearingEngine,
        proof_review_queue: ProofReviewQueue,
        attestation_store: VerifierAttestationStore,
        capsule_transfer: CapsuleTransferService,
        agent_port: AgentPort,
        checkpoint_secret: bytes = DEFAULT_CHECKPOINT_SECRET,
    ) -> None:
        self._wallet = wallet
        self._ledger = ledger
        self._intent_store = intent_store
        self._command_sandbox = command_sandbox
        self._verifier_mesh = verifier_mesh
        self._agent_market = agent_market
        self._escrow_ledger = escrow_ledger
        self._dispute_resolver = dispute_resolver
        self._reputation_ledger = reputation_ledger
        self._reputation_graph = reputation_graph
        self._peer_registry = peer_registry
        self._mesh_router = mesh_router
        self._mesh_observability = mesh_observability
        self._market_clearing = market_clearing
        self._proof_review_queue = proof_review_queue
        self._attestation_store = attestation_store
        self._capsule_transfer = capsule_transfer
        self._agent_port = agent_port
        self._checkpoint_secret = checkpoint_secret

        # Build CommandModel for mission suite
        self._command_model = self._build_command_model()

        # Build sub-orchestrators
        self._acceptance_checker = M1AcceptanceChecker(
            wallet=self._wallet,
            intent_store=self._intent_store,
            capsule_transfer=self._capsule_transfer,
            ledger=self._ledger,
            proof_review_queue=self._proof_review_queue,
            peer_registry=self._peer_registry,
            mesh_router=self._mesh_router,
            mesh_observability=self._mesh_observability,
            agent_market=self._agent_market,
            market_clearing=self._market_clearing,
            reputation_ledger=self._reputation_ledger,
            reputation_graph=self._reputation_graph,
            command_sandbox=self._command_sandbox,
            attestation_store=self._attestation_store,
            checkpoint_secret=self._checkpoint_secret,
        )

        self._mission_suite = MissionSuite(
            command_model=self._command_model,
            proof_review_queue=self._proof_review_queue,
        )

        self._work_market_runner = CrossMachineWorkMarketRunner(
            market=self._agent_market,
            escrow=self._escrow_ledger,
            verifier_mesh=self._verifier_mesh,
            dispute_resolver=self._dispute_resolver,
            reputation=self._reputation_ledger,
        )

        self._reputation_simulator: Optional[ReputationAndNetworkEffectsSimulator] = None
        self._enterprise_mesh: Optional[PrivateEnterpriseMesh] = None
        self._moat_dashboard: Optional[MoatMetricsDashboard] = None

        # Collected gaps during demo
        self._gaps: List[GapArea] = []

    def _build_command_model(self) -> CommandModel:
        scheduler = IntentScheduler(db_path=":memory:")
        resource_allocator = ResourceAllocator(db_path=":memory:")
        risk_engine = RiskEngine(db_path=":memory:")
        policy_engine = PolicyEngine(db_path=":memory:")
        commit_protocol = CommitProtocol(
            db_path=":memory:", verifier_mesh=self._verifier_mesh
        )
        side_effect_gateway = SideEffectGateway(wallet=self._wallet, ledger=self._ledger)
        memory_graph = CausalMemoryGraph()
        memory_miner = CausalMemoryMiner(self._ledger)
        constraint_field = ConstraintField(db_path=":memory:")

        return CommandModel(
            wallet=self._wallet,
            ledger=self._ledger,
            intent_store=self._intent_store,
            scheduler=scheduler,
            resource_allocator=resource_allocator,
            market=self._agent_market,
            market_clearing=self._market_clearing,
            reputation_ledger=self._reputation_ledger,
            risk_engine=risk_engine,
            policy_engine=policy_engine,
            verifier_mesh=self._verifier_mesh,
            commit_protocol=commit_protocol,
            side_effect_gateway=side_effect_gateway,
            command_sandbox=self._command_sandbox,
            memory_graph=memory_graph,
            memory_miner=memory_miner,
            constraint_field=constraint_field,
        )

    def _issue_demo_grant(self) -> WalletGrant:
        """Issue a broad-scope grant for the demo."""
        return self._wallet.issue_for_intent(
            intent_id="m1-grand-demo",
            subject="demo-runner",
            allowed_actions=[
                "intent:read",
                "capsule:transfer",
                "authority:audit",
                "proof:manage",
                "mesh:discover",
                "market:operate",
                "memory:access",
                "command:sandbox_status",
                "conformance:run",
                "moat:assess",
                "simulation:add_agent",
                "simulation:record_work",
                "simulation:record_conformance",
                "simulation:market_advantage",
                "simulation:route_advantage",
                "simulation:trust_advantage",
                "simulation:summary",
                "moat_metrics:compute",
                "intent:add_intent",
                "intent:start",
                "command:execute",
                "proof:verify",
                "commit:propose",
                "commit:execute",
                "intent:transition",
            ],
            ttl_seconds=3600,
        )

    # ------------------------------------------------------------------
    # Stage: Acceptance Criteria
    # ------------------------------------------------------------------

    def run_acceptance_criteria(self, grant_id: str) -> DemoStageResult:
        """Run all M1 acceptance criteria."""
        try:
            report = self._acceptance_checker.evaluate_all(grant_id=grant_id)
            status = (
                DemoStatus.PASS.value
                if report.all_passed
                else DemoStatus.FAIL.value
            )
            failed_criteria = [
                r.criterion_name
                for r in report.results
                if r.status == CriterionStatus.FAIL.value
            ]
            summary = (
                f"Acceptance: {report.pass_count}/{len(report.results)} passed"
                + (f"; failures: {failed_criteria}" if failed_criteria else "")
            )
            return DemoStageResult(
                stage=DemoStage.ACCEPTANCE.value,
                status=status,
                summary=summary,
                evidence={
                    "pass_count": report.pass_count,
                    "fail_count": report.fail_count,
                    "error_count": report.error_count,
                    "failed_criteria": failed_criteria,
                },
            )
        except Exception as e:
            return DemoStageResult(
                stage=DemoStage.ACCEPTANCE.value,
                status=DemoStatus.ERROR.value,
                summary="Acceptance criteria run failed with exception",
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Stage: Mission Suite
    # ------------------------------------------------------------------

    def run_mission_suite(self, grant_id: str) -> DemoStageResult:
        """Run the end-to-end mission suite."""
        try:
            self._verifier_mesh.register(
                VerifierSpec(
                    verifier_id="demo-verifier",
                    name="DemoVerifier",
                    verifier_type="command",
                    command=["echo", "ok"],
                )
            )
            run = self._mission_suite.run(
                goal="M1 Grand Demo: process a simple request",
                grant_id=grant_id,
                work_command=["echo", "grand-demo-complete"],
                verifier_id="demo-verifier",
            )
            status = (
                DemoStatus.PASS.value
                if run.phase == MissionPhase.COMPLETED.value
                else DemoStatus.FAIL.value
            )
            return DemoStageResult(
                stage=DemoStage.MISSION.value,
                status=status,
                summary=f"Mission suite: {run.phase}",
                evidence={
                    "phase": run.phase,
                    "mission_id": run.mission_id,
                    "proof_id": run.proof_id,
                    "error": run.error,
                },
            )
        except Exception as e:
            return DemoStageResult(
                stage=DemoStage.MISSION.value,
                status=DemoStatus.ERROR.value,
                summary="Mission suite failed with exception",
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Stage: Work Market Scenario
    # ------------------------------------------------------------------

    def run_work_market_scenario(self, grant_id: str) -> DemoStageResult:
        """Run the cross-machine work market scenario."""
        try:
            buyer_id = "buyer-demo"
            seller_id = "seller-demo"
            self._escrow_ledger.deposit(buyer_id, 500.0, "FCT")
            self._escrow_ledger.deposit(seller_id, 0.0, "FCT")

            spec = VerifierSpec(
                verifier_id="work-verifier-demo",
                name="WorkVerifier",
                verifier_type="command",
                command=["echo", "ok"],
            )
            self._verifier_mesh.register(spec)

            scenario = self._work_market_runner.start_scenario(
                buyer_id=buyer_id,
                task_description="M1 demo task",
                price=50.0,
            )
            self._work_market_runner.register_verifier(
                task_description="M1 demo task",
                spec=spec,
            )
            scenario = self._work_market_runner.create_listing(scenario)
            scenario = self._work_market_runner.place_bid(scenario, seller_id)
            scenario = self._work_market_runner.accept_bid(scenario)
            scenario = self._work_market_runner.fund_escrow(scenario)
            scenario = self._work_market_runner.submit_work(scenario, {"result": "ok"})
            scenario = self._work_market_runner.verify_work(scenario)

            if scenario.state == ScenarioState.VERIFICATION_PASSED:
                scenario = self._work_market_runner.settle(scenario)
                self._work_market_runner.learn(scenario)
                status = DemoStatus.PASS.value
                summary = "Work market scenario completed successfully"
            else:
                status = DemoStatus.FAIL.value
                summary = f"Work market scenario ended at {scenario.state.value}"

            return DemoStageResult(
                stage=DemoStage.WORK_MARKET.value,
                status=status,
                summary=summary,
                evidence={
                    "final_state": scenario.state.value,
                    "buyer_id": buyer_id,
                    "seller_id": seller_id,
                },
            )
        except Exception as e:
            return DemoStageResult(
                stage=DemoStage.WORK_MARKET.value,
                status=DemoStatus.ERROR.value,
                summary="Work market scenario failed with exception",
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Stage: State Teleportation
    # ------------------------------------------------------------------

    def run_state_teleportation(self) -> DemoStageResult:
        """Demonstrate hardened state teleportation."""
        try:
            capsule = StateCapsule(
                capsule_id="demo-capsule",
                owner="source-agent",
                artifacts={"greeting": "hello from M1 grand demo"},
                provenance=["created"],
                constraints=[],
                export_policy={"allow_export": True},
            )

            source_agent = "source-agent"
            dest_agent = "dest-agent"
            secret = self._checkpoint_secret

            self._agent_port.register_agent(source_agent, secret)
            self._agent_port.register_agent(dest_agent, secret)

            teleporter = StateTeleporter(
                agent_port=self._agent_port,
                capability_checker=lambda a, action, ctx: True,
                verifier_runner=lambda vid, proof: True,
                max_packet_ttl_seconds=300,
            )
            teleporter.register_agent_secret(source_agent, secret)
            teleporter.register_agent_secret(dest_agent, secret)

            packet = teleporter.create_packet(
                capsule,
                source_agent_ref=f"ai://agent/{source_agent}",
                destination_agent_ref=f"ai://agent/{dest_agent}",
            )
            teleporter.sign_packet(packet, source_agent, secret)
            teleporter.send_packet(packet, source_agent)

            received = teleporter.receive_packet(dest_agent)
            if not received:
                return DemoStageResult(
                    stage=DemoStage.STATE_TELEPORTATION.value,
                    status=DemoStatus.FAIL.value,
                    summary="No packets received on destination",
                )

            verified = teleporter.verify_received_packet(
                received[0], dest_agent, secret
            )
            if not verified:
                return DemoStageResult(
                    stage=DemoStage.STATE_TELEPORTATION.value,
                    status=DemoStatus.FAIL.value,
                    summary="Packet verification failed",
                )

            state = teleporter.reconstitute_state(received[0])
            return DemoStageResult(
                stage=DemoStage.STATE_TELEPORTATION.value,
                status=DemoStatus.PASS.value,
                summary="State teleportation completed successfully",
                evidence={
                    "packet_id": received[0].packet_id,
                    "artifacts_recovered": list(state.get("artifacts", {}).keys()),
                },
            )
        except Exception as e:
            return DemoStageResult(
                stage=DemoStage.STATE_TELEPORTATION.value,
                status=DemoStatus.ERROR.value,
                summary="State teleportation failed with exception",
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Stage: Third-Party Interop
    # ------------------------------------------------------------------

    def run_third_party_interop(self) -> DemoStageResult:
        """Run third-party interop conformance."""
        try:
            from agent_environment_lab.ai_native.third_party_interop_acceptance import (
                run_third_party_interop,
            )
            report = run_third_party_interop(
                agents=[{
                    "agent_id": "demo-agent",
                    "identity": {"name": "Demo Agent"},
                    "capabilities": ["demo-cap"],
                    "instruments": ["demo-inst"],
                    "budget": {"max_cost": 100.0, "currency": "credits"},
                    "policy_refs": ["policy-1"],
                    "reputation": 0.8,
                    "ports": {"http": 8001},
                }],
                instruments=[{
                    "name": "demo-instrument",
                    "verifier": "demo-verifier",
                }],
                verifiers=[{
                    "verifier_id": "demo-verifier",
                    "name": "DemoVerifier",
                    "verifier_type": "command",
                    "command": ["echo", "ok"],
                }],
                stores=[self._wallet, self._intent_store],
            )
            status = (
                DemoStatus.PASS.value
                if report.overall_passed
                else DemoStatus.FAIL.value
            )
            return DemoStageResult(
                stage=DemoStage.THIRD_PARTY.value,
                status=status,
                summary="Third-party interop conformance completed",
                evidence={
                    "overall_passed": report.overall_passed,
                    "conformance_passed": (
                        report.conformance.passed
                        if report.conformance else 0
                    ),
                },
            )
        except Exception as e:
            return DemoStageResult(
                stage=DemoStage.THIRD_PARTY.value,
                status=DemoStatus.ERROR.value,
                summary="Third-party interop failed with exception",
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Stage: Reputation Simulator
    # ------------------------------------------------------------------

    def run_reputation_simulator(self, grant_id: str) -> DemoStageResult:
        """Run the reputation and network-effects simulator."""
        try:
            self._reputation_simulator = _reputation_create_simulator(
                ledger_db=":memory:",
                graph_db=":memory:",
                verifier_db=":memory:",
                market_db=":memory:",
                clearing_db=":memory:",
                router_db=":memory:",
                peer_db=":memory:",
            )
            sim = self._reputation_simulator

            sim.add_agent(
                agent_id="agent-alpha",
                display_name="Alpha",
                capabilities=["cap-reasoning", "cap-compute"],
                grant_id=grant_id,
            )
            sim.add_agent(
                agent_id="agent-beta",
                display_name="Beta",
                capabilities=["cap-reasoning", "cap-storage"],
                grant_id=grant_id,
            )
            sim.add_agent(
                agent_id="agent-gamma",
                display_name="Gamma",
                capabilities=["cap-compute", "cap-storage"],
                grant_id=grant_id,
            )

            for agent_id in ["agent-alpha", "agent-beta", "agent-gamma"]:
                sim.record_verified_work(
                    agent_id=agent_id,
                    capability="cap-reasoning",
                    description="demo reasoning work",
                    verifier_id="verifier-demo-reasoning",
                    grant_id=grant_id,
                )

            summary = sim.get_network_effects_summary(
                "agent-alpha", grant_id=grant_id
            )
            return DemoStageResult(
                stage=DemoStage.REPUTATION.value,
                status=DemoStatus.PASS.value,
                summary="Reputation simulator completed",
                evidence={
                    "agent_count": 3,
                    "alpha_reputation": summary.get("reputation_score", 0.0),
                    "aggregate_advantage": summary.get("aggregate_advantage", {}),
                },
            )
        except Exception as e:
            return DemoStageResult(
                stage=DemoStage.REPUTATION.value,
                status=DemoStatus.ERROR.value,
                summary="Reputation simulator failed with exception",
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Stage: Enterprise Mesh
    # ------------------------------------------------------------------

    def run_enterprise_mesh(self) -> DemoStageResult:
        """Run the private enterprise mesh scenario."""
        try:
            self._enterprise_mesh = PrivateEnterpriseMesh(
                wallet=self._wallet,
                ledger=self._ledger,
            )
            mesh = self._enterprise_mesh

            rules = [
                ConstraintRule(
                    rule_id="r-human-approval",
                    rule_type="human_approval_required",
                    config={},
                    enabled=True,
                    description="Require human approval for sensitive actions",
                ),
            ]
            mesh.create_zone("enterprise-demo", "admin-demo", rules)

            req = mesh.request_action(
                zone_id="enterprise-demo",
                action_type="data_export",
                actor_id="demo-user",
                params={"dataset": "public"},
                cost=0.0,
                risk_score=0.1,
            )
            result = mesh.approve_action(
                zone_id="enterprise-demo",
                request_id=req.request_id,
                admin_id="admin-demo",
            )
            status = (
                DemoStatus.PASS.value
                if result.status == "executed"
                else DemoStatus.FAIL.value
            )
            return DemoStageResult(
                stage=DemoStage.ENTERPRISE.value,
                status=status,
                summary=f"Enterprise mesh action: {result.status}",
                evidence={
                    "zone_id": "enterprise-demo",
                    "action_status": result.status,
                },
            )
        except Exception as e:
            return DemoStageResult(
                stage=DemoStage.ENTERPRISE.value,
                status=DemoStatus.ERROR.value,
                summary="Enterprise mesh failed with exception",
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Stage: Moat Metrics
    # ------------------------------------------------------------------

    def run_moat_metrics(self, grant_id: str) -> DemoStageResult:
        """Compute moat metrics dashboard."""
        try:
            self._moat_dashboard = MoatMetricsDashboard(
                wallet=self._wallet,
                ledger=self._ledger,
                reputation_graph=self._reputation_graph,
                peer_registry=self._peer_registry,
            )
            metrics = self._moat_dashboard.compute(grant_id=grant_id)
            return DemoStageResult(
                stage=DemoStage.MOAT_METRICS.value,
                status=DemoStatus.PASS.value,
                summary=(
                    f"Moat metrics computed: "
                    f"readiness={metrics.ecosystem_readiness:.2f}"
                ),
                evidence={
                    "ecosystem_readiness": metrics.ecosystem_readiness,
                    "conformance_count": metrics.conformance_count,
                    "verified_history_count": metrics.verified_history_count,
                    "deployment_depth": metrics.deployment_depth,
                },
            )
        except Exception as e:
            return DemoStageResult(
                stage=DemoStage.MOAT_METRICS.value,
                status=DemoStatus.ERROR.value,
                summary="Moat metrics failed with exception",
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Stage: Security Scorecard
    # ------------------------------------------------------------------

    def run_security_scorecard(self) -> DemoStageResult:
        """Compute security scorecard."""
        try:
            scorecard = compute_scorecard(
                wallet=self._wallet,
                causal_ledger=self._ledger,
                peer_registry=self._peer_registry,
                mesh_observability=self._mesh_observability,
                agent_market=self._agent_market,
                command_sandbox=self._command_sandbox,
                db_path=":memory:",
            )
            return DemoStageResult(
                stage=DemoStage.SECURITY_SCORECARD.value,
                status=DemoStatus.PASS.value,
                summary=(
                    f"Security scorecard: overall={scorecard.overall_score:.2f}"
                ),
                evidence={
                    "overall_score": scorecard.overall_score,
                    "categories": list(scorecard.categories.keys()),
                },
            )
        except Exception as e:
            return DemoStageResult(
                stage=DemoStage.SECURITY_SCORECARD.value,
                status=DemoStatus.ERROR.value,
                summary="Security scorecard failed with exception",
                error=str(e),
            )

    # ------------------------------------------------------------------
    # Gap analysis
    # ------------------------------------------------------------------

    def _analyze_gaps(self, stage_results: List[DemoStageResult]) -> List[GapArea]:
        """Produce gap areas based on demo stage results."""
        gaps: List[GapArea] = []

        for sr in stage_results:
            if sr.status == DemoStatus.FAIL.value:
                gaps.append(GapArea(
                    gap_id=_generate_id(),
                    area=f"{sr.stage}_failed",
                    description=f"Stage '{sr.stage}' failed: {sr.summary}",
                    severity=GapSeverity.HIGH.value,
                    is_kill_criteria=(sr.stage in (
                        DemoStage.ACCEPTANCE.value,
                        DemoStage.MISSION.value,
                        DemoStage.STATE_TELEPORTATION.value,
                    )),
                    mitigation=f"Debug and fix stage '{sr.stage}'",
                    affected_modules=[sr.stage],
                    evidence={
                        "stage": sr.stage,
                        "summary": sr.summary,
                        "error": sr.error,
                    },
                ))
            elif sr.status == DemoStatus.ERROR.value:
                gaps.append(GapArea(
                    gap_id=_generate_id(),
                    area=f"{sr.stage}_error",
                    description=(
                        f"Stage '{sr.stage}' encountered an error: {sr.error}"
                    ),
                    severity=GapSeverity.CRITICAL.value,
                    is_kill_criteria=True,
                    mitigation=(
                        f"Investigate and fix exception in stage '{sr.stage}'"
                    ),
                    affected_modules=[sr.stage],
                    evidence={"stage": sr.stage, "error": sr.error},
                ))

        # Add structural gap assessments
        gaps.append(GapArea(
            gap_id=_generate_id(),
            area="constraint_field_integration",
            description=(
                "ConstraintField is not deeply integrated into the mission "
                "suite or work market scenario; policy violations may go "
                "undetected."
            ),
            severity=GapSeverity.MEDIUM.value,
            is_kill_criteria=False,
            mitigation=(
                "Wire ConstraintField into mission plan and work market "
                "verification."
            ),
            affected_modules=[
                "constraint_field",
                "end_to_end_mission_suite",
                "cross_machine_work_market_scenario",
            ],
        ))

        gaps.append(GapArea(
            gap_id=_generate_id(),
            area="human_approval_workflow",
            description=(
                "Human approval is modelled in enterprise mesh but not "
                "exercised across other scenarios (mission, work market)."
            ),
            severity=GapSeverity.MEDIUM.value,
            is_kill_criteria=False,
            mitigation=(
                "Add human-approval gates to mission suite and work market "
                "settlement."
            ),
            affected_modules=["enterprise_mesh", "mission_suite", "work_market"],
        ))

        gaps.append(GapArea(
            gap_id=_generate_id(),
            area="cross_peer_replay_verification",
            description=(
                "Replay and verification across peers is tested in isolation "
                "(reputation simulator) but not end-to-end with actual mesh "
                "routing."
            ),
            severity=GapSeverity.HIGH.value,
            is_kill_criteria=True,
            mitigation="Add cross-peer replay acceptance criterion.",
            affected_modules=[
                "multi_peer_mesh_simulator", "mesh_router", "recovery_manager"
            ],
        ))

        gaps.append(GapArea(
            gap_id=_generate_id(),
            area="real_model_inference",
            description=(
                "All demos use static verifiers (echo commands) rather than "
                "actual model inference. AI-native claim is unvalidated."
            ),
            severity=GapSeverity.HIGH.value,
            is_kill_criteria=True,
            mitigation=(
                "Connect verifiers to real model endpoints and measure pass "
                "rates."
            ),
            affected_modules=["verifier_mesh", "instrument_forge", "eval_harness"],
        ))

        gaps.append(GapArea(
            gap_id=_generate_id(),
            area="economic_incentive_alignment",
            description=(
                "Fake-credit economy is exercised but incentive alignment "
                "(supply/demand curves, price discovery) is shallow."
            ),
            severity=GapSeverity.MEDIUM.value,
            is_kill_criteria=False,
            mitigation=(
                "Add dynamic pricing and supply-demand simulation to market "
                "clearing."
            ),
            affected_modules=["market_clearing", "market", "escrow"],
        ))

        gaps.append(GapArea(
            gap_id=_generate_id(),
            area="oldworld_adapter_depth",
            description=(
                "OldworldFilesystem and OldworldGit exist but are not "
                "exercised in the grand demo. Real-world interop is untested."
            ),
            severity=GapSeverity.LOW.value,
            is_kill_criteria=False,
            mitigation=(
                "Add a demo stage that reads/writes via oldworld adapters "
                "under capability constraints."
            ),
            affected_modules=[
                "oldworld_filesystem", "oldworld_git", "command_sandbox"
            ],
        ))

        gaps.append(GapArea(
            gap_id=_generate_id(),
            area="recovery_and_cleanup",
            description=(
                "RecoveryManager is not exercised; crash recovery and stuck-"
                "intent detection are untested in the integrated demo."
            ),
            severity=GapSeverity.HIGH.value,
            is_kill_criteria=True,
            mitigation=(
                "Add a demo stage that simulates a crash and validates "
                "recovery."
            ),
            affected_modules=["recovery_manager", "supervisor"],
        ))

        gaps.append(GapArea(
            gap_id=_generate_id(),
            area="attention_scheduler_integration",
            description=(
                "AttentionScheduler exists but is not integrated into the "
                "grand demo flow."
            ),
            severity=GapSeverity.LOW.value,
            is_kill_criteria=False,
            mitigation=(
                "Wire attention scheduling into mission and review phases."
            ),
            affected_modules=["attention_scheduler", "mission_suite"],
        ))

        return gaps

    def _build_gap_report(
        self,
        stage_results: List[DemoStageResult],
        gaps: List[GapArea],
    ) -> GapReport:
        """Construct the machine-readable gap report."""
        passed = sum(1 for s in stage_results if s.status == DemoStatus.PASS.value)
        failed = sum(1 for s in stage_results if s.status == DemoStatus.FAIL.value)
        errors = sum(1 for s in stage_results if s.status == DemoStatus.ERROR.value)
        total = len(stage_results)

        if errors > 0:
            overall = "not_ready"
        elif failed > 0 and failed >= total * 0.3:
            overall = "not_ready"
        elif passed == total:
            overall = "ready"
        else:
            overall = "partial"

        kill_criteria = [g for g in gaps if g.is_kill_criteria]
        shallow = [
            g
            for g in gaps
            if g.severity in (GapSeverity.LOW.value, GapSeverity.MEDIUM.value)
        ]

        return GapReport(
            report_id=_generate_id(),
            generated_at=_now_iso(),
            overall_status=overall,
            total_stages=total,
            passed_stages=passed,
            failed_stages=failed,
            error_stages=errors,
            stages=[asdict(s) for s in stage_results],
            gaps=[asdict(g) for g in gaps],
            kill_criteria_risks=[asdict(k) for k in kill_criteria],
            shallow_areas=[asdict(s) for s in shallow],
            summary=(
                f"M1 Grand Demo: {passed}/{total} stages passed. "
                f"{len(kill_criteria)} kill-criteria risks, "
                f"{len(shallow)} shallow areas identified."
            ),
            metadata={
                "demo_id": _generate_id(),
                "schema_version": SCHEMA_VERSION,
            },
        )

    # ------------------------------------------------------------------
    # Run all stages
    # ------------------------------------------------------------------

    def run_all(self) -> GrandDemoResult:
        """
        Execute all grand demo stages sequentially.

        Returns a GrandDemoResult with all sub-results and a gap report.

        Raises:
            AuthorityDeniedError: If the demo grant cannot be issued.
        """
        grant = self._issue_demo_grant()
        grant_id = grant.grant_id

        result = GrandDemoResult()
        stage_results: List[DemoStageResult] = []

        # 1. Acceptance criteria
        sr = self.run_acceptance_criteria(grant_id)
        stage_results.append(sr)
        result.acceptance_report = self._acceptance_checker.evaluate_all(
            grant_id=grant_id
        )

        # 2. Mission suite
        sr = self.run_mission_suite(grant_id)
        stage_results.append(sr)

        # 3. Work market
        sr = self.run_work_market_scenario(grant_id)
        stage_results.append(sr)

        # 4. State teleportation
        sr = self.run_state_teleportation()
        stage_results.append(sr)
        result.state_teleportation_success = (
            sr.status == DemoStatus.PASS.value
        )

        # 5. Third-party interop
        sr = self.run_third_party_interop()
        stage_results.append(sr)

        # 6. Reputation simulator
        sr = self.run_reputation_simulator(grant_id)
        stage_results.append(sr)
        if self._reputation_simulator:
            try:
                result.reputation_summary = (
                    self._reputation_simulator.get_network_effects_summary(
                        "agent-alpha", grant_id=grant_id
                    )
                )
            except Exception:
                pass

        # 7. Enterprise mesh
        sr = self.run_enterprise_mesh()
        stage_results.append(sr)

        # 8. Moat metrics
        sr = self.run_moat_metrics(grant_id)
        stage_results.append(sr)

        # 9. Security scorecard
        sr = self.run_security_scorecard()
        stage_results.append(sr)

        result.stage_results = stage_results

        # Gap analysis
        gaps = self._analyze_gaps(stage_results)
        result.gap_report = self._build_gap_report(stage_results, gaps)

        # Record demo completion in ledger
        self._ledger.append(
            event_type="m1_grand_demo.completed",
            actor_id="demo-runner",
            intent_id="m1-grand-demo",
            object_ref=f"ai://event/demo-{result.demo_id}",
            authority_ref=grant_id,
            evidence=result.gap_report.to_dict(),
            before_state={},
            after_state={"completed": True},
            verifier="m1_grand_demo",
            passed=(result.gap_report.passed_stages == result.gap_report.total_stages),
            metadata={"demo_id": result.demo_id},
        )

        return result


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------


def run_grand_demo(
    wallet: Optional[CapabilityWallet] = None,
    ledger: Optional[CausalLedger] = None,
    db_prefix: str = ":memory:",
) -> GrandDemoResult:
    """Run the M1 grand demo with default in-memory services.

    Args:
        wallet: Optional pre-built wallet.
        ledger: Optional pre-built ledger.
        db_prefix: Database path prefix for in-memory defaults.

    Returns:
        GrandDemoResult with all stage results and gap report.
    """
    w = wallet or CapabilityWallet(db_path=db_prefix)
    l = ledger or CausalLedger(db_path=db_prefix)
    intent_store = IntentCellStore(db_path=db_prefix)
    command_sandbox = CommandSandbox()
    verifier_mesh = VerifierMesh(db_path=db_prefix)
    agent_market = AgentMarket(db_path=db_prefix)
    escrow_ledger = EscrowLedger(db_path=db_prefix)
    dispute_resolver = DisputeResolver(db_path=db_prefix)
    reputation_ledger = ReputationLedger(db_path=db_prefix)
    reputation_graph = ReputationGraph(db_path=db_prefix)
    peer_registry = PeerRegistry(db_path=db_prefix)
    mesh_observability = MeshObservability(db_path=db_prefix)
    market_clearing = MarketClearingEngine(
        market=agent_market,
        reputation_ledger=reputation_ledger,
    )
    mesh_router = MeshRouter(
        peer_registry=peer_registry,
        reputation_ledger=reputation_ledger,
        agent_market=agent_market,
        db_path=db_prefix,
    )
    proof_review_queue = ProofReviewQueue(db_path=db_prefix)
    attestation_store = VerifierAttestationStore(db_path=db_prefix)
    agent_port = AgentPort(transport=InProcessAgentTransport())
    capsule_transfer = CapsuleTransferService(
        StateCapsuleStore(db_path=db_prefix),
        agent_port,
    )

    demo = M1GrandDemo(
        wallet=w,
        ledger=l,
        intent_store=intent_store,
        command_sandbox=command_sandbox,
        verifier_mesh=verifier_mesh,
        agent_market=agent_market,
        escrow_ledger=escrow_ledger,
        dispute_resolver=dispute_resolver,
        reputation_ledger=reputation_ledger,
        reputation_graph=reputation_graph,
        peer_registry=peer_registry,
        mesh_router=mesh_router,
        mesh_observability=mesh_observability,
        market_clearing=market_clearing,
        proof_review_queue=proof_review_queue,
        attestation_store=attestation_store,
        capsule_transfer=capsule_transfer,
        agent_port=agent_port,
    )
    return demo.run_all()
