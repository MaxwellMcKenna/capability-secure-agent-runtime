"""
Tests for the M1 acceptance review (DS‑250).

Verifies that the acceptance criteria pass, the grand demo completes,
gap report contains expected kill‑criteria, and serialization roundtrips.
Also exercises denial pathways and an empty‑subsystem edge case.
"""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.m1_acceptance_criteria import (
    M1AcceptanceChecker,
    M1CriteriaReport,
    CriterionResult,
    CriterionStatus,
)
from agent_environment_lab.ai_native.m1_grand_demo_and_failure_report import (
    M1GrandDemo,
    GrandDemoResult,
    GapReport,
    DemoStatus,
    run_grand_demo,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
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
# Fixture: complete Checker with in‑memory services
# ---------------------------------------------------------------------------

@pytest.fixture
def checker():
    wallet = CapabilityWallet(db_path=":memory:")
    intent_store = IntentCellStore(db_path=":memory:")
    capsule_transfer = CapsuleTransferService(None, None)
    ledger = CausalLedger(db_path=":memory:")
    proof_review_queue = ProofReviewQueue(db_path=":memory:")
    peer_registry = PeerRegistry(db_path=":memory:")
    rep_ledger = ReputationLedger(db_path=":memory:")
    agent_market = AgentMarket(db_path=":memory:")
    mesh_router = MeshRouter(
        peer_registry=peer_registry,
        reputation_ledger=rep_ledger,
        agent_market=agent_market,
        db_path=":memory:",
    )
    mesh_observability = MeshObservability(db_path=":memory:")
    market_clearing = MarketClearingEngine(
        agent_market=agent_market,
        reputation_ledger=rep_ledger,
        db_path=":memory:",
    )
    rep_graph = ReputationGraph(db_path=":memory:")
    command_sandbox = CommandSandbox()
    attestation_store = VerifierAttestationStore(db_path=":memory:")
    secret = b"test-secret-32-bytes-long-for-hmac!!"

    return M1AcceptanceChecker(
        wallet=wallet,
        intent_store=intent_store,
        capsule_transfer=capsule_transfer,
        ledger=ledger,
        proof_review_queue=proof_review_queue,
        peer_registry=peer_registry,
        mesh_router=mesh_router,
        mesh_observability=mesh_observability,
        agent_market=agent_market,
        market_clearing=market_clearing,
        reputation_ledger=rep_ledger,
        reputation_graph=rep_graph,
        command_sandbox=command_sandbox,
        attestation_store=attestation_store,
        checkpoint_secret=secret,
    )


@pytest.fixture
def valid_grant(checker):
    return checker._wallet.issue_for_intent(
        intent_id="review-test",
        subject="system",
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
        ],
        ttl_seconds=3600,
    )


# ---------------------------------------------------------------------------
# Acceptance Criteria Tests (success)
# ---------------------------------------------------------------------------

class TestAcceptanceSuccess:
    """All criteria should pass when correct authority is provided."""

    def test_all_criteria_pass(self, checker, valid_grant):
        report = checker.evaluate_all(grant_id=valid_grant.grant_id)
        assert report.all_passed, (
            f"Some criteria failed: "
            f"{[(r.criterion_name, r.status, r.reason) for r in report.results if r.status != CriterionStatus.PASS.value]}"
        )

    def test_individual_criterion_results(self, checker, valid_grant):
        for name, fn in [
            ("intent", checker.check_intent_based_workflow),
            ("state_teleportation", checker.check_state_teleportation),
            ("authority", checker.check_authority_integrity),
            ("proof", checker.check_proof_verifiability),
            ("mesh", checker.check_mesh_connectivity),
            ("economy", checker.check_economy_market_integrity),
            ("memory", checker.check_memory_causality),
            ("human_command", checker.check_human_command_control),
            ("conformance", checker.check_conformance_completeness),
            ("moat", checker.check_moat_readiness),
        ]:
            result = fn(grant_id=valid_grant.grant_id)
            assert result.status == CriterionStatus.PASS.value, f"{name} did not pass: {result.reason}"


# ---------------------------------------------------------------------------
# Denial Tests (missing authority)
# ---------------------------------------------------------------------------

class TestAcceptanceDenial:
    def test_all_criteria_fail_without_grant(self, checker):
        report = checker.evaluate_all(grant_id=None)
        assert not report.all_passed
        for result in report.results:
            assert result.status == CriterionStatus.FAIL.value
            assert "no grant_id provided" in result.reason.lower()

    def test_criteria_fail_with_insufficient_grant(self, checker):
        limited = checker._wallet.issue_for_intent(
            intent_id="limited",
            subject="user",
            allowed_actions=["intent:read"],  # missing most
            ttl_seconds=60,
        )
        report = checker.evaluate_all(grant_id=limited.grant_id)
        # At least one criterion must fail because many actions are not allowed
        assert not report.all_passed
        # But intent should pass (grant has intent:read)
        for result in report.results:
            if result.criterion_name == "intent_based_workflow":
                assert result.status == CriterionStatus.PASS.value
            else:
                assert result.status == CriterionStatus.FAIL.value


# ---------------------------------------------------------------------------
# Grand Demo Tests (success and gap report)
# ---------------------------------------------------------------------------

class TestGrandDemo:
    def test_demo_completes(self):
        result = run_grand_demo()
        assert isinstance(result, GrandDemoResult)
        assert result.gap_report is not None

    def test_demo_stages_present(self):
        result = run_grand_demo()
        stage_names = {sr.stage for sr in result.stage_results}
        expected = {"acceptance", "mission", "work_market", "state_teleportation",
                     "third_party", "reputation", "enterprise", "moat_metrics",
                     "security_scorecard"}
        assert stage_names == expected

    def test_gap_report_contains_kill_criteria(self):
        result = run_grand_demo()
        kill_risks = result.gap_report.kill_criteria_risks
        assert len(kill_risks) > 0
        for risk in kill_risks:
            assert risk["is_kill_criteria"] is True

    def test_acceptance_criteria_pass_in_demo(self):
        result = run_grand_demo()
        assert result.acceptance_report is not None
        assert result.acceptance_report.all_passed

    def test_demo_stage_serialization(self):
        result = run_grand_demo()
        d = result.to_dict()
        assert "demo_id" in d
        assert "stage_results" in d
        assert isinstance(d["stage_results"], list)
        assert len(d["stage_results"]) == 9


# ---------------------------------------------------------------------------
# Serialization Tests
# ---------------------------------------------------------------------------

class TestSerialization:
    def test_m1_criteria_report_roundtrip(self):
        report = M1CriteriaReport()
        report.results.append(CriterionResult(
            criterion_name="test", status=CriterionStatus.PASS.value, reason="ok",
            evidence={"key": "val"}, details="detail"
        ))
        # Simulate JSON roundtrip
        data = {
            "report_id": report.report_id,
            "results": [
                {
                    "criterion_name": r.criterion_name,
                    "status": r.status,
                    "reason": r.reason,
                    "evidence": r.evidence,
                    "details": r.details,
                }
                for r in report.results
            ],
            "created_at": report.created_at,
        }
        json_str = json.dumps(data, default=str)
        restored = json.loads(json_str)
        assert restored["report_id"] == report.report_id
        assert restored["results"][0]["criterion_name"] == "test"
        assert restored["results"][0]["status"] == "pass"

    def test_gap_report_json_roundtrip(self):
        result = run_grand_demo()
        gap_report = result.gap_report
        json_str = gap_report.to_json()
        restored = GapReport.from_json(json_str)
        assert restored.overall_status == gap_report.overall_status
        assert restored.total_stages == gap_report.total_stages
        assert len(restored.gaps) == len(gap_report.gaps)

    def test_grand_demo_result_dict_roundtrip(self):
        result = run_grand_demo()
        d = result.to_dict()
        # Quick sanity: can dump/load to ensure JSON serializable
        json_str = json.dumps(d, default=str)
        assert len(json_str) > 0

# ---------------------------------------------------------------------------
# Edge Cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_subsystems_grand_demo(self):
        """Even with no pre‑seeded data, the demo should not crash and produce a report."""
        result = run_grand_demo()
        assert result.gap_report is not None

    def test_authority_integrity_with_expired_grant(self, checker, valid_grant):
        """Inject an expired grant and verify authority integrity fails."""
        expired = checker._wallet.issue_for_intent(
            intent_id="expired-test",
            subject="user",
            allowed_actions=["*"],
            ttl_seconds=0,
        )
        # Manually set status to active and retro‑date expiry
        import sqlite3
        conn = checker._wallet._conn
        conn.execute(
            "UPDATE wallet_grants SET status='active', expires_at=? WHERE grant_id=?",
            ("2000-01-01T00:00:00Z", expired.grant_id),
        )
        conn.commit()
        result = checker.check_authority_integrity(grant_id=valid_grant.grant_id)
        assert result.status == CriterionStatus.FAIL.value
        assert "expired" in result.reason.lower() or "high" in result.reason.lower()

    def test_conformance_completeness_edge(self, checker, valid_grant):
        """Conformance runner is deterministic; should pass all core checks."""
        result = checker.check_conformance_completeness(grant_id=valid_grant.grant_id)
        assert result.status == CriterionStatus.PASS.value
        assert result.evidence["passed"] == result.evidence["total"]
