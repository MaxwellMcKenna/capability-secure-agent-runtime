"""
Tests for the M1 grand demo and failure report module.

Covers success path, denial/failure on missing authority, gap report
serialization roundtrip, and an edge case (empty subsystems).
"""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

from agent_environment_lab.ai_native.m1_grand_demo_and_failure_report import (
    M1GrandDemo,
    GrandDemoResult,
    GapReport,
    GapArea,
    GapSeverity,
    DemoStage,
    DemoStatus,
    DemoStageResult,
    run_grand_demo,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.mesh_observability import MeshObservability
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.proof_review_queue import ProofReviewQueue
from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore
from agent_environment_lab.ai_native.capsule_transfer import CapsuleTransferService
from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _create_demo_infra():
    """Build a fully-wired M1GrandDemo with in-memory services."""
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    intent_store = IntentCellStore(db_path=":memory:")
    command_sandbox = CommandSandbox()
    verifier_mesh = VerifierMesh(db_path=":memory:")
    agent_market = AgentMarket(db_path=":memory:")
    escrow_ledger = EscrowLedger(db_path=":memory:")
    dispute_resolver = DisputeResolver(db_path=":memory:")
    reputation_ledger = ReputationLedger(db_path=":memory:")
    reputation_graph = ReputationGraph(db_path=":memory:")
    peer_registry = PeerRegistry(db_path=":memory:")
    mesh_observability = MeshObservability(db_path=":memory:")
    market_clearing = MarketClearingEngine(
        agent_market=agent_market,
        reputation_ledger=reputation_ledger,
        db_path=":memory:",
    )
    mesh_router = MeshRouter(
        peer_registry=peer_registry,
        reputation_ledger=reputation_ledger,
        agent_market=agent_market,
        db_path=":memory:",
    )
    proof_review_queue = ProofReviewQueue(db_path=":memory:")
    attestation_store = VerifierAttestationStore(db_path=":memory:")
    capsule_transfer = CapsuleTransferService(None, None)
    agent_port = AgentPort(transport=InProcessAgentTransport())

    demo = M1GrandDemo(
        wallet=wallet,
        ledger=ledger,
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
    return demo


# ---------------------------------------------------------------------------
# Tests: Dataclasses
# ---------------------------------------------------------------------------


class TestGapArea:
    def test_construction(self):
        gap = GapArea(
            area="test_area",
            description="A test gap",
            severity=GapSeverity.HIGH.value,
            is_kill_criteria=True,
            mitigation="Fix it",
            affected_modules=["mod_a", "mod_b"],
            evidence={"key": "val"},
        )
        assert gap.area == "test_area"
        assert gap.severity == "high"
        assert gap.is_kill_criteria is True
        assert gap.gap_id != ""

    def test_to_dict(self):
        gap = GapArea(
            area="a",
            description="d",
            severity="low",
            is_kill_criteria=False,
        )
        d = asdict(gap)
        assert d["area"] == "a"
        assert d["severity"] == "low"


class TestGapReport:
    def test_empty_report(self):
        report = GapReport(overall_status="partial")
        assert report.total_stages == 0
        assert report.overall_status == "partial"
        assert len(report.gaps) == 0

    def test_to_dict_and_json(self):
        report = GapReport(
            overall_status="ready",
            total_stages=3,
            passed_stages=3,
            gaps=[{"gap_id": "g1", "area": "test", "severity": "low"}],
        )
        d = report.to_dict()
        assert d["overall_status"] == "ready"
        assert d["total_stages"] == 3
        assert len(d["gaps"]) == 1

        json_str = report.to_json()
        restored = GapReport.from_json(json_str)
        assert restored.overall_status == "ready"
        assert restored.total_stages == 3

    def test_from_dict(self):
        data = {
            "report_id": "r1",
            "generated_at": "2025-01-01T00:00:00Z",
            "overall_status": "not_ready",
            "total_stages": 5,
            "passed_stages": 2,
            "failed_stages": 2,
            "error_stages": 1,
            "stages": [],
            "gaps": [],
            "kill_criteria_risks": [],
            "shallow_areas": [],
            "summary": "Test summary",
            "metadata": {},
        }
        report = GapReport.from_dict(data)
        assert report.report_id == "r1"
        assert report.overall_status == "not_ready"
        assert report.total_stages == 5


class TestDemoStageResult:
    def test_pass_result(self):
        sr = DemoStageResult(
            stage=DemoStage.ACCEPTANCE.value,
            status=DemoStatus.PASS.value,
            summary="All good",
        )
        assert sr.stage == "acceptance"
        assert sr.status == "pass"
        assert sr.error is None

    def test_fail_result(self):
        sr = DemoStageResult(
            stage=DemoStage.MISSION.value,
            status=DemoStatus.FAIL.value,
            summary="Failed",
            evidence={"reason": "timeout"},
            error="ConnectionError",
        )
        assert sr.status == "fail"
        assert sr.error == "ConnectionError"


# ---------------------------------------------------------------------------
# Tests: Grand Demo
# ---------------------------------------------------------------------------


class TestM1GrandDemoSuccess:
    def test_run_all_completes_with_gap_report(self):
        demo = _create_demo_infra()
        result = demo.run_all()

        assert isinstance(result, GrandDemoResult)
        assert result.gap_report is not None
        assert isinstance(result.gap_report, GapReport)

        # All stages should be present
        stage_names = {sr.stage for sr in result.stage_results}
        expected_stages = {
            DemoStage.ACCEPTANCE.value,
            DemoStage.MISSION.value,
            DemoStage.WORK_MARKET.value,
            DemoStage.STATE_TELEPORTATION.value,
            DemoStage.THIRD_PARTY.value,
            DemoStage.REPUTATION.value,
            DemoStage.ENTERPRISE.value,
            DemoStage.MOAT_METRICS.value,
            DemoStage.SECURITY_SCORECARD.value,
        }
        assert stage_names == expected_stages

        # Gap report should contain structural gaps
        assert len(result.gap_report.gaps) > 0
        assert len(result.gap_report.kill_criteria_risks) > 0
        assert len(result.gap_report.shallow_areas) > 0

    def test_convenience_function(self):
        result = run_grand_demo()
        assert isinstance(result, GrandDemoResult)
        assert result.gap_report is not None


class TestM1GrandDemoDenial:
    def test_run_all_without_wallet_grants(self):
        """If wallet doesn't support issuing grants, some stages may fail
        with authority errors. However the demo itself handles exceptions
        per-stage, so it should still produce a report."""
        wallet = CapabilityWallet(db_path=":memory:")

        def _fail_issue(*args, **kwargs):
            raise PermissionError("Simulated permission denial")

        wallet.issue_for_intent = _fail_issue

        ledger = CausalLedger(db_path=":memory:")
        intent_store = IntentCellStore(db_path=":memory:")
        command_sandbox = CommandSandbox()
        verifier_mesh = VerifierMesh(db_path=":memory:")
        agent_market = AgentMarket(db_path=":memory:")
        escrow_ledger = EscrowLedger(db_path=":memory:")
        dispute_resolver = DisputeResolver(db_path=":memory:")
        reputation_ledger = ReputationLedger(db_path=":memory:")
        reputation_graph = ReputationGraph(db_path=":memory:")
        peer_registry = PeerRegistry(db_path=":memory:")
        mesh_observability = MeshObservability(db_path=":memory:")
        market_clearing = MarketClearingEngine(
            agent_market=agent_market,
            reputation_ledger=reputation_ledger,
            db_path=":memory:",
        )
        mesh_router = MeshRouter(
            peer_registry=peer_registry,
            reputation_ledger=reputation_ledger,
            agent_market=agent_market,
            db_path=":memory:",
        )
        proof_review_queue = ProofReviewQueue(db_path=":memory:")
        attestation_store = VerifierAttestationStore(db_path=":memory:")
        capsule_transfer = CapsuleTransferService(None, None)
        agent_port = AgentPort(transport=InProcessAgentTransport())

        demo = M1GrandDemo(
            wallet=wallet,
            ledger=ledger,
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

        # Should raise because _issue_demo_grant fails (it's called in run_all)
        with pytest.raises(PermissionError, match="Simulated permission denial"):
            demo.run_all()


class TestM1GrandDemoSerialization:
    def test_gap_report_json_roundtrip(self):
        gap = GapArea(
            area="test",
            description="A gap",
            severity=GapSeverity.CRITICAL.value,
            is_kill_criteria=True,
            mitigation="Do something",
            affected_modules=["m1", "m2"],
            evidence={"key": "value"},
        )
        report = GapReport(
            overall_status="partial",
            total_stages=5,
            passed_stages=3,
            failed_stages=1,
            error_stages=1,
            stages=[{
                "stage": "acceptance",
                "status": "pass",
                "summary": "ok",
                "evidence": {},
                "error": None,
            }],
            gaps=[asdict(gap)],
            kill_criteria_risks=[asdict(gap)],
            shallow_areas=[asdict(gap)],
            summary="Test report",
            metadata={"schema_version": "1.0.0"},
        )

        json_str = report.to_json()
        restored = GapReport.from_json(json_str)

        assert restored.overall_status == report.overall_status
        assert restored.total_stages == report.total_stages
        assert restored.passed_stages == report.passed_stages
        assert len(restored.gaps) == 1
        assert restored.gaps[0]["area"] == "test"
        assert restored.kill_criteria_risks[0]["is_kill_criteria"] is True

    def test_demo_result_to_dict(self):
        demo = _create_demo_infra()
        result = demo.run_all()
        d = result.to_dict()
        assert "demo_id" in d
        assert "stage_results" in d
        assert "gap_report" in d
        assert isinstance(d["stage_results"], list)
        assert len(d["stage_results"]) == 9


class TestM1GrandDemoEdgeCases:
    def test_empty_subsystems(self):
        """Run the demo with completely empty subsystems (no pre-wired data)."""
        result = run_grand_demo()
        # Should still produce a gap report even if stages partially fail
        assert result.gap_report is not None
        assert result.gap_report.total_stages == 9
        # The demo should record events in the ledger
        assert result.demo_id != ""

    def test_individual_stage_run(self):
        """Test that individual stage methods return proper results."""
        demo = _create_demo_infra()
        grant = demo._issue_demo_grant()

        # Acceptance
        sr = demo.run_acceptance_criteria(grant.grant_id)
        assert sr.stage == DemoStage.ACCEPTANCE.value
        assert sr.status in (DemoStatus.PASS.value, DemoStatus.FAIL.value)

        # Mission suite
        sr = demo.run_mission_suite(grant.grant_id)
        assert sr.stage == DemoStage.MISSION.value

        # Work market
        sr = demo.run_work_market_scenario(grant.grant_id)
        assert sr.stage == DemoStage.WORK_MARKET.value

        # State teleportation
        sr = demo.run_state_teleportation()
        assert sr.stage == DemoStage.STATE_TELEPORTATION.value

        # Third-party
        sr = demo.run_third_party_interop()
        assert sr.stage == DemoStage.THIRD_PARTY.value

        # Reputation
        sr = demo.run_reputation_simulator(grant.grant_id)
        assert sr.stage == DemoStage.REPUTATION.value

        # Enterprise mesh
        sr = demo.run_enterprise_mesh()
        assert sr.stage == DemoStage.ENTERPRISE.value

        # Moat metrics
        sr = demo.run_moat_metrics(grant.grant_id)
        assert sr.stage == DemoStage.MOAT_METRICS.value

        # Security scorecard
        sr = demo.run_security_scorecard()
        assert sr.stage == DemoStage.SECURITY_SCORECARD.value

    def test_gap_analysis_produces_kill_criteria(self):
        """Verify that the gap analysis includes kill-criteria risks."""
        demo = _create_demo_infra()
        result = demo.run_all()

        kill_criteria = result.gap_report.kill_criteria_risks
        assert len(kill_criteria) > 0, "Expected at least one kill-criteria risk"

        # Verify structure of each kill-criteria risk
        for risk in kill_criteria:
            assert "area" in risk
            assert "severity" in risk
            assert risk.get("is_kill_criteria") is True
            assert risk.get("severity") in ("critical", "high", "medium", "low")

    def test_result_to_dict_contains_all_fields(self):
        """Ensure GrandDemoResult.to_dict covers all expected fields."""
        demo = _create_demo_infra()
        result = demo.run_all()
        d = result.to_dict()

        required_keys = [
            "demo_id",
            "timestamp",
            "stage_results",
            "gap_report",
            "acceptance_report",
            "mission_phase",
            "work_market_state",
            "state_teleportation_success",
            "third_party_overall",
            "reputation_summary",
            "enterprise_mesh_summary",
            "moat_readiness",
            "security_overall_score",
        ]
        for key in required_keys:
            assert key in d, f"Missing key '{key}' in GrandDemoResult.to_dict()"
