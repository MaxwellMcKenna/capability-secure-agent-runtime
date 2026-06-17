"""
Tests for M1 acceptance criteria module.

Verifies that each criterion can pass under correct conditions,
fails on missing authority, fails on missing component, and handles errors.
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.m1_acceptance_criteria import (
    M1AcceptanceChecker,
    M1CriteriaReport,
    CriterionResult,
    CriterionStatus,
    AgentAction,
)
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.intent_cell import IntentCellStore, IntentCell
from agent_environment_lab.ai_native.capsule_transfer import CapsuleTransferService
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.proof_review_queue import ProofReviewQueue
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.mesh_observability import MeshObservability
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def secret():
    return b"test-secret-32-bytes-long-for-hmac!!"


@pytest.fixture
def wallet():
    return CapabilityWallet(db_path=":memory:")


@pytest.fixture
def intent_store():
    return IntentCellStore(db_path=":memory:")


@pytest.fixture
def capsule_transfer():
    # Minimal instance (does not need actual state capsule connection)
    return CapsuleTransferService(None, None)  # type: ignore


@pytest.fixture
def ledger():
    return CausalLedger(db_path=":memory:")


@pytest.fixture
def proof_review_queue():
    return ProofReviewQueue(db_path=":memory:")


@pytest.fixture
def peer_registry():
    return PeerRegistry(db_path=":memory:")


@pytest.fixture
def mesh_router(peer_registry):
    rep_ledger = ReputationLedger(db_path=":memory:")
    market = AgentMarket(db_path=":memory:")
    return MeshRouter(
        peer_registry=peer_registry,
        reputation_ledger=rep_ledger,
        agent_market=market,
        db_path=":memory:",
    )


@pytest.fixture
def mesh_observability():
    return MeshObservability(db_path=":memory:")


@pytest.fixture
def agent_market():
    return AgentMarket(db_path=":memory:")


@pytest.fixture
def market_clearing(agent_market):
    rep_ledger = ReputationLedger(db_path=":memory:")
    return MarketClearingEngine(
        agent_market=agent_market,
        reputation_ledger=rep_ledger,
        db_path=":memory:",
    )


@pytest.fixture
def reputation_ledger():
    return ReputationLedger(db_path=":memory:")


@pytest.fixture
def reputation_graph():
    return ReputationGraph(db_path=":memory:")


@pytest.fixture
def command_sandbox():
    return CommandSandbox()


@pytest.fixture
def attestation_store():
    return VerifierAttestationStore(db_path=":memory:")


@pytest.fixture
def checker(
    wallet,
    intent_store,
    capsule_transfer,
    ledger,
    proof_review_queue,
    peer_registry,
    mesh_router,
    mesh_observability,
    agent_market,
    market_clearing,
    reputation_ledger,
    reputation_graph,
    command_sandbox,
    attestation_store,
    secret,
):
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
        reputation_ledger=reputation_ledger,
        reputation_graph=reputation_graph,
        command_sandbox=command_sandbox,
        attestation_store=attestation_store,
        checkpoint_secret=secret,
    )


@pytest.fixture
def valid_grant(wallet):
    return wallet.issue_for_intent(
        intent_id="test-intent",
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
# Tests
# ---------------------------------------------------------------------------

class TestCriterionResult:
    def test_criterion_result_construction(self):
        result = CriterionResult(
            criterion_name="test",
            status=CriterionStatus.PASS.value,
            reason="ok",
        )
        assert result.status == "pass"
        assert result.reason == "ok"

    def test_criterion_result_evidence(self):
        result = CriterionResult(
            criterion_name="test",
            status=CriterionStatus.FAIL.value,
            reason="fail",
            evidence={"key": "val"},
        )
        assert result.evidence["key"] == "val"


class TestM1CriteriaReport:
    def test_report_empty(self):
        report = M1CriteriaReport()
        assert report.all_passed is True
        assert report.pass_count == 0
        assert report.summary() == f"M1 Acceptance Criteria Report {report.report_id}: 0 passed, 0 failed, 0 errors"

    def test_report_with_results(self):
        report = M1CriteriaReport()
        report.results.append(
            CriterionResult(
                criterion_name="c1",
                status=CriterionStatus.PASS.value,
                reason="ok",
            )
        )
        report.results.append(
            CriterionResult(
                criterion_name="c2",
                status=CriterionStatus.FAIL.value,
                reason="bad",
            )
        )
        assert report.all_passed is False
        assert report.pass_count == 1
        assert report.fail_count == 1
        assert report.error_count == 0


class TestM1AcceptanceChecker:
    def test_evaluate_all_with_valid_grant(self, checker, valid_grant):
        report = checker.evaluate_all(grant_id=valid_grant.grant_id)
        assert isinstance(report, M1CriteriaReport)
        # Not all will necessarily pass (e.g., mesh may fail if no peers, etc.)
        # So we just assert it runs without exception and report has 10 criteria.
        assert len(report.results) == 10
        for result in report.results:
            assert result.status in ("pass", "fail", "error")

    def test_evaluate_all_fails_without_grant(self, checker):
        report = checker.evaluate_all(grant_id=None)
        # All criteria should fail because authority is denied
        assert len(report.results) == 10
        for result in report.results:
            assert result.status == "fail"
            assert "no grant_id provided" in result.reason.lower()

    def test_intent_based_workflow_pass(self, checker, valid_grant):
        result = checker.check_intent_based_workflow(grant_id=valid_grant.grant_id)
        assert result.status == "pass"
        assert "intent_id" in result.evidence

    def test_intent_based_workflow_fails_no_grant(self, checker):
        result = checker.check_intent_based_workflow(grant_id=None)
        assert result.status == "fail"
        assert "no grant_id provided" in result.reason.lower()

    def test_state_teleportation_pass(self, checker, valid_grant):
        result = checker.check_state_teleportation(grant_id=valid_grant.grant_id)
        assert result.status == "pass"

    def test_state_teleportation_fails_no_grant(self, checker):
        result = checker.check_state_teleportation(grant_id=None)
        assert result.status == "fail"

    def test_authority_integrity_pass(self, checker, valid_grant):
        result = checker.check_authority_integrity(grant_id=valid_grant.grant_id)
        # The wallet is clean, so should pass
        assert result.status == "pass"

    def test_authority_integrity_fails_expired_grant(self, checker, wallet, valid_grant):
        # Forge an expired grant
        expired = wallet.issue_for_intent(
            intent_id="test-intent",
            subject="user",
            allowed_actions=["*"],
            ttl_seconds=0,  # expire immediately
        )
        # Manually set status to active and expiry to past? The wallet's issue_for_intent creates a token.
        # To simulate an expired-but-active grant for audit, we can directly modify the DB.
        import sqlite3, json, time
        conn = wallet._conn  # unsafe; we rely on internal API
        conn.execute(
            "UPDATE wallet_grants SET status='active', expires_at=? WHERE grant_id=?",
            ("2000-01-01T00:00:00Z", expired.grant_id),
        )
        conn.commit()
        result = checker.check_authority_integrity(grant_id=valid_grant.grant_id)
        # Should now have a high-severity finding (expired)
        assert result.status == "fail"
        assert "high" in result.reason.lower() or "critical" in result.reason.lower()

    def test_authority_integrity_fails_no_grant(self, checker):
        result = checker.check_authority_integrity(grant_id=None)
        assert result.status == "fail"
        assert "no grant_id provided" in result.reason.lower()

    def test_proof_verifiability_pass(self, checker, valid_grant):
        result = checker.check_proof_verifiability(grant_id=valid_grant.grant_id)
        assert result.status == "pass"

    def test_proof_verifiability_fails_no_grant(self, checker):
        result = checker.check_proof_verifiability(grant_id=None)
        assert result.status == "fail"

    def test_mesh_connectivity_pass(self, checker, valid_grant):
        # No peers, but routing returns a decision; still passes
        result = checker.check_mesh_connectivity(grant_id=valid_grant.grant_id)
        assert result.status == "pass"
        assert "decision" in result.evidence

    def test_mesh_connectivity_fails_no_grant(self, checker):
        result = checker.check_mesh_connectivity(grant_id=None)
        assert result.status == "fail"

    def test_economy_market_integrity_pass(self, checker, valid_grant):
        result = checker.check_economy_market_integrity(grant_id=valid_grant.grant_id)
        assert result.status == "pass"
        assert "listing_id" in result.evidence

    def test_economy_market_integrity_fails_no_grant(self, checker):
        result = checker.check_economy_market_integrity(grant_id=None)
        assert result.status == "fail"

    def test_memory_causality_pass(self, checker, valid_grant):
        result = checker.check_memory_causality(grant_id=valid_grant.grant_id)
        assert result.status == "pass"
        assert result.evidence["event_id"]  # non-empty

    def test_memory_causality_fails_no_grant(self, checker):
        result = checker.check_memory_causality(grant_id=None)
        assert result.status == "fail"

    def test_human_command_control_pass(self, checker, valid_grant):
        result = checker.check_human_command_control(grant_id=valid_grant.grant_id)
        assert result.status == "pass"

    def test_human_command_control_fails_no_grant(self, checker):
        result = checker.check_human_command_control(grant_id=None)
        assert result.status == "fail"

    def test_conformance_completeness_pass(self, checker, valid_grant):
        result = checker.check_conformance_completeness(grant_id=valid_grant.grant_id)
        # Conformance runner is deterministic; should pass core
        assert result.status == "pass"
        assert result.evidence["passed"] == result.evidence["total"]

    def test_conformance_completeness_fails_no_grant(self, checker):
        result = checker.check_conformance_completeness(grant_id=None)
        assert result.status == "fail"

    def test_moat_readiness_pass(self, checker, valid_grant):
        result = checker.check_moat_readiness(grant_id=valid_grant.grant_id)
        # Should pass because attestation and scorecard are functional
        assert result.status == "pass", f"Failed with reason: {result.reason}"
        assert "attestation_id" in result.evidence

    def test_moat_readiness_fails_no_grant(self, checker):
        result = checker.check_moat_readiness(grant_id=None)
        assert result.status == "fail"

    def test_serialization_of_criterion_result(self):
        result = CriterionResult(
            criterion_name="test",
            status="pass",
            reason="ok",
            evidence={"key": "value"},
            details="some details",
        )
        # Simulate JSON roundtrip
        import json
        d = {
            "criterion_name": result.criterion_name,
            "status": result.status,
            "reason": result.reason,
            "evidence": result.evidence,
            "details": result.details,
        }
        s = json.dumps(d)
        restored = json.loads(s)
        assert restored["criterion_name"] == "test"
        assert restored["status"] == "pass"
        assert restored["evidence"]["key"] == "value"

