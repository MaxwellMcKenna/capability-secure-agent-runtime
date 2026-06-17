"""Tests for ImprovementOpportunityMiner."""

import pytest
from unittest.mock import MagicMock

from agent_environment_lab.ai_native.improvement_opportunity_miner import (
    ImprovementOpportunityMiner,
    ImprovementCandidate,
    MiningAuthorization,
    MiningRun,
    MiningState,
    ImprovementCategory,
    AuthorizationError,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierSpec, VerifierRun
from agent_environment_lab.ai_native.dispute import DisputeCase


def test_successful_mining():
    """Verify that mining with all data sources yields expected candidates."""
    # -- VerifierMesh ---------------------------------------------------------
    verifier_mesh = MagicMock()
    spec = VerifierSpec(
        verifier_id="v1", name="test", verifier_type="static_check", check_data="pass"
    )
    run_fail = VerifierRun(
        verifier_id="v1",
        verifier_type="static_check",
        passed=False,
        stderr="error",
        returncode=1,
        duration=0.5,
    )
    verifier_mesh.list.return_value = [spec]
    verifier_mesh.get_run_history.return_value = [run_fail]

    # -- MeshRouter -----------------------------------------------------------
    mesh_router = MagicMock()
    mesh_router.get_decision_history.return_value = [
        {
            "decision_id": "d1",
            "request_id": "r1",
            "accepted": False,
            "reason": "No peer found",
        }
    ]

    # -- CausalLedger ---------------------------------------------------------
    causal_ledger = MagicMock()
    event = MagicMock()
    event.event_type = "proof.failed"
    event.evidence = {"reason": "invalid"}
    event.object_ref = "ai://proof/p1"
    event.event_id = "e1"
    causal_ledger.replay.return_value = [event]

    # -- InstrumentRegistry ---------------------------------------------------
    instrument_registry = MagicMock()
    inst = MagicMock()
    inst.instrument_id = "inst1"
    inst.name = "failing_inst"
    run_mock = MagicMock()
    run_mock.passed = False
    instrument_registry.list.return_value = [inst]
    instrument_registry.get_run_history.return_value = [run_mock] * 6

    # -- AttentionScheduler ---------------------------------------------------
    attention_scheduler = MagicMock()
    item = MagicMock()
    item.item_id = "att1"
    item.requires_human = True
    item.data = {}
    attention_scheduler.list_items.return_value = [item]

    # -- DisputeResolver ------------------------------------------------------
    dispute_resolver = MagicMock()
    unresolved = DisputeCase(
        case_id="case1", claimant="a", respondent="b", claim="dispute", resolved=False
    )
    dispute_resolver.list_cases.return_value = [unresolved]

    miner = ImprovementOpportunityMiner(
        verifier_mesh=verifier_mesh,
        mesh_router=mesh_router,
        causal_ledger=causal_ledger,
        instrument_registry=instrument_registry,
        attention_scheduler=attention_scheduler,
        dispute_resolver=dispute_resolver,
    )

    auth = MiningAuthorization(authority_ref="ai://principal/test")
    run = miner.mine(auth)

    assert run.state == MiningState.COMPLETED.value
    # Expect at least one candidate for each category
    categories = {c.category for c in run.candidates}
    assert ImprovementCategory.FAILURE.value in categories
    assert ImprovementCategory.SLOW_ROUTE.value in categories
    assert ImprovementCategory.COSTLY_PROOF.value in categories
    assert ImprovementCategory.REPEATED_TASK.value in categories
    assert ImprovementCategory.HUMAN_INTERVENTION.value in categories
    assert ImprovementCategory.DISPUTE.value in categories


def test_authorization_denied_by_invalid_ref():
    """Ensure that an invalid authority_ref causes the run to FAIL."""
    miner = ImprovementOpportunityMiner()
    auth = MiningAuthorization(authority_ref="ai://unknown/test")  # invalid kind
    run = miner.mine(auth)
    assert run.state == MiningState.FAILED.value
    assert len(run.errors) > 0
    assert "not a valid ai:// reference" in run.errors[0]


def test_serialization_roundtrip():
    """MiningRun and ImprovementCandidate should survive to_dict/from_dict."""
    cand = ImprovementCandidate(
        candidate_id="c1",
        category="failure",
        severity="high",
        description="desc",
        source_refs=["ai://verifier/v1"],
        metadata={"k": "v"},
        created_at="2025-01-01T00:00:00Z",
    )
    run = MiningRun(run_id="r1", state=MiningState.COMPLETED.value, candidates=[cand])
    data = run.to_dict()
    restored = MiningRun.from_dict(data)
    assert restored.run_id == run.run_id
    assert len(restored.candidates) == 1
    assert restored.candidates[0].category == "failure"
    assert restored.candidates[0].description == "desc"


def test_empty_miner():
    """Mining with no data sources finishes successfully but produces no candidates."""
    miner = ImprovementOpportunityMiner()
    auth = MiningAuthorization(authority_ref="ai://principal/test")
    run = miner.mine(auth)
    assert run.state == MiningState.COMPLETED.value
    assert len(run.candidates) == 0
    assert len(run.errors) == 0


def test_detector_error_handling():
    """If one detector raises, others still complete and errors are recorded."""
    verifier_mesh = MagicMock()
    verifier_mesh.list.side_effect = RuntimeError("boom")

    mesh_router = MagicMock()
    mesh_router.get_decision_history.return_value = [
        {"decision_id": "d1", "request_id": "r1", "accepted": False, "reason": "none"}
    ]

    miner = ImprovementOpportunityMiner(
        verifier_mesh=verifier_mesh,
        mesh_router=mesh_router,
    )
    auth = MiningAuthorization(authority_ref="ai://principal/test")
    run = miner.mine(auth)

    assert run.state == MiningState.COMPLETED.value
    # Still got the slow route candidate
    assert any(c.category == ImprovementCategory.SLOW_ROUTE.value for c in run.candidates)
    # Error recorded for verifier detector
    assert any("verifier_mesh" in err for err in run.errors)
