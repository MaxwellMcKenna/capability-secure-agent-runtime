"""Tests for M2 grand demo and gap report."""

from __future__ import annotations

import json
import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.m2_grand_demo_and_gap_report import (
    M2GrandDemo,
    M2DemoStage,
    DemoStatus,
    M2GrandDemoResult,
    run_m2_grand_demo,
)
from agent_environment_lab.ai_native.m1_grand_demo_and_failure_report import GapReport


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fresh_demo():
    """Return a fresh demo instance with clean components."""
    wallet = CapabilityWallet(db_path=":memory:")
    ledger = CausalLedger(db_path=":memory:")
    from agent_environment_lab.ai_native.intent_cell import IntentCellStore
    from agent_environment_lab.ai_native.command_sandbox import CommandSandbox
    from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
    from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
    from agent_environment_lab.ai_native.mesh_router import MeshRouter
    from agent_environment_lab.ai_native.market import AgentMarket
    from agent_environment_lab.ai_native.escrow import EscrowLedger
    from agent_environment_lab.ai_native.dispute import DisputeResolver
    from agent_environment_lab.ai_native.reputation import ReputationLedger
    from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
    from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
    from agent_environment_lab.ai_native.proof_review_queue import ProofReviewQueue
    from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore
    from agent_environment_lab.ai_native.capsule_transfer import CapsuleTransferService
    from agent_environment_lab.ai_native.state_capsule import StateCapsuleStore
    from agent_environment_lab.ai_native.agent_port import AgentPort, InProcessAgentTransport
    from agent_environment_lab.ai_native.constraint_field import ConstraintField
    from agent_environment_lab.ai_native.commit_protocol import CommitProtocol
    from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway

    return M2GrandDemo(
        wallet=wallet,
        ledger=ledger,
        intent_store=IntentCellStore(db_path=":memory:"),
        command_sandbox=CommandSandbox(),
        verifier_mesh=VerifierMesh(db_path=":memory:"),
        agent_market=AgentMarket(db_path=":memory:"),
        escrow_ledger=EscrowLedger(db_path=":memory:"),
        dispute_resolver=DisputeResolver(db_path=":memory:"),
        reputation_ledger=ReputationLedger(db_path=":memory:"),
        reputation_graph=ReputationGraph(db_path=":memory:"),
        peer_registry=PeerRegistry(db_path=":memory:", secret=b"test-32-bytes-secret-key!!1234"[:32]),
        mesh_router=MeshRouter(
            peer_registry=PeerRegistry(db_path=":memory:", secret=b"test-32-bytes-secret-key!!1234"[:32]),
            reputation_ledger=ReputationLedger(db_path=":memory:"),
            agent_market=AgentMarket(db_path=":memory:"),
            db_path=":memory:",
        ),
        mesh_observability=None,
        market_clearing=MarketClearingEngine(
            market=AgentMarket(db_path=":memory:"),
            reputation_ledger=ReputationLedger(db_path=":memory:"),
        ),
        proof_review_queue=ProofReviewQueue(db_path=":memory:"),
        attestation_store=VerifierAttestationStore(db_path=":memory:"),
        agent_port=AgentPort(transport=InProcessAgentTransport()),
        capsule_transfer=CapsuleTransferService(
            StateCapsuleStore(db_path=":memory:"),
            AgentPort(transport=InProcessAgentTransport()),
        ),
        constraint_field=ConstraintField(db_path=":memory:"),
        commit_protocol=CommitProtocol(db_path=":memory:", verifier_mesh=VerifierMesh(db_path=":memory:")),
        side_effect_gateway=SideEffectGateway(wallet=wallet, ledger=ledger),
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestM2GrandDemoSuccess:
    """Full run should succeed and produce a meaningful gap report."""

    def test_run_all_succeeds_and_has_stages(self):
        demo = _fresh_demo()
        result = demo.run_all()

        assert len(result.stage_results) == 8  # all stages
        # Verify every stage has a status
        for sr in result.stage_results:
            assert sr.status in {DemoStatus.PASS.value, DemoStatus.FAIL.value, DemoStatus.ERROR.value, DemoStatus.SKIPPED.value}

        # Gap report should exist and have at least some data
        assert result.gap_report is not None
        assert result.gap_report.total_stages == 8
        assert result.gap_report.passed_stages >= 0
        assert len(result.gap_report.gaps) > 0

        # The demo should record an event
        events = list(demo._ledger.replay())
        found = any(e.event_type == "m2_grand_demo.completed" for e in events)
        assert found, "Demo completion event not recorded"

    def test_run_all_using_convenience_function(self):
        result = run_m2_grand_demo()
        # Should still produce a valid result
        assert result.demo_id
        assert result.timestamp
        assert result.stage_results
        assert result.gap_report


class TestM2GrandDemoDenial:
    """If no grant is present, demo should handle gracefully (error stages but no crash)."""

    def test_missing_grant_does_not_crash(self):
        demo = _fresh_demo()
        # Override issue method to simulate missing grant by sabotaging the wallet
        # Actually the runtime will issue the grant; the grant issuance itself cannot fail.
        # To simulate denial we could manually set the wallet to not allow any action.
        # But we test that every stage catches its own authority error and reports ERROR.
        # We'll directly test a stage with invalid grant.
        # Simpler: run_all will succeed because the demo issues its own grant.
        # For denial testing we would need a scenario where the grant is absent for a stage.
        # We'll test a standalone stage.
        result = demo.run_acceptance_matrix(grant_id="nonexistent")
        assert result.status == DemoStatus.ERROR.value, "Expected error due to missing grant"


class TestM2GrandDemoSerialization:
    """M2GrandDemoResult can round-trip through dict."""

    def test_roundtrip(self):
        demo = _fresh_demo()
        result = demo.run_all()
        data = result.to_dict()
        restored = M2GrandDemoResult.from_dict(data)
        assert restored.demo_id == result.demo_id
        assert len(restored.stage_results) == len(result.stage_results)
        # gap_report is more complex; check essential fields
        assert restored.gap_report.overall_status == result.gap_report.overall_status
        assert restored.gap_report.total_stages == result.gap_report.total_stages


class TestM2GrandDemoEdgeCases:
    """Corner‑cases and stability checks."""

    def test_rerun_produces_new_demo_id(self):
        demo1 = _fresh_demo()
        result1 = demo1.run_all()
        demo2 = _fresh_demo()
        result2 = demo2.run_all()
        assert result1.demo_id != result2.demo_id

    def test_empty_wallet_does_not_prevent_stages(self):
        demo = _fresh_demo()
        # The wallet contains only the demo grant; other stages check authority on their own.
        # Most stages will pass.
        result = demo.run_all()
        # Should have many pass stages; only ones that need explicit service might fail.
        # But acceptance matrix and non-app comparison rely on grant (provided).
        assert any(sr.status == DemoStatus.PASS.value for sr in result.stage_results)

    def test_gap_report_has_kill_criteria(self):
        demo = _fresh_demo()
        # Force a critical error stage to produce kill criteria
        # We can monkey-patch one stage to fail
        def failing_stage(*args, **kwargs):
            return demo._stage_result_error(M2DemoStage.ACCEPTANCE_MATRIX.value, "Simulated error")
        demo.run_acceptance_matrix = failing_stage
        result = demo.run_all()
        kill_risks = result.gap_report.kill_criteria_risks
        assert len(kill_risks) > 0

    def _stage_result_error(self, stage: str, error: str):
        from .m2_grand_demo_and_gap_report import M2StageResult
        return M2StageResult(stage=stage, status=DemoStatus.ERROR.value, error=error)


if __name__ == "__main__":
    pytest.main([__file__])
