"""
Tests for proof outcome ingestion module.

Exercises success, denial/failure, serialization, and edge cases.
"""

import json
import pytest
from pathlib import Path

from agent_environment_lab.ai_native.causal_ledger import CausalLedger, CausalEvent
from agent_environment_lab.ai_native.causal_memory_graph import CausalMemoryGraph, NodeType
from agent_environment_lab.ai_native.proof_outcome_ingestion import (
    ProofOutcomeIngester,
    IngestionAuthorization,
    IngestionResult,
    IngestionState,
    OutcomeType,
    AuthorizationError,
    InvalidOutcomeError,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierRun
from agent_environment_lab.ai_native.commit_protocol import CommitRecord
from agent_environment_lab.ai_native.instrument_rollback import RollbackRecord, RollbackReason
from agent_environment_lab.ai_native.dispute import DisputeResolution
from agent_environment_lab.ai_native.cost_model import CostEstimate

# Use temporary files for ledgers
@pytest.fixture
def ledger():
    return CausalLedger(":memory:")

@pytest.fixture
def memory_graph():
    return CausalMemoryGraph()

@pytest.fixture
def ingester(ledger, memory_graph):
    return ProofOutcomeIngester(ledger=ledger, memory_graph=memory_graph)

@pytest.fixture
def authorization():
    return IngestionAuthorization(
        authority_ref="ai://agent/test-agent",
        proof_ref="ai://proof/test-proof",  # required for side effects
    )

# ---------------------------------------------------------------------------
# Success cases
# ---------------------------------------------------------------------------

def test_ingest_verifier_result_success(ingester, ledger, memory_graph, authorization):
    run = VerifierRun(
        verifier_id="v1",
        verifier_type="command",
        passed=True,
        stdout="ok",
    )
    result = ingester.ingest_verifier_result(run, authorization, actor_id="actor1")
    assert result.state == IngestionState.STORED.value
    assert len(result.event_ids) == 1
    event = ledger.require(result.event_ids[0])
    assert event.event_type == "outcome.ingested.verifier_result"
    assert event.actor_id == "actor1"
    assert event.authority_ref == "ai://agent/test-agent"
    assert event.evidence["run_id"] == run.run_id
    assert result.memory_node_ids
    node = memory_graph.require_node(result.memory_node_ids[0])
    assert node.node_type == NodeType.OUTCOME

def test_ingest_commit_success(ingester, ledger, authorization):
    commit = CommitRecord(
        record_id="c1",
        proposal_id="p1",
        branch_id="b1",
        destination="/tmp",
        summary="test commit"
    )
    result = ingester.ingest_commit(commit, authorization, actor_id="actor2")
    assert result.state == IngestionState.STORED.value
    event = ledger.require(result.event_ids[0])
    assert event.event_type == "outcome.ingested.commit"
    assert "record_id" in event.evidence

def test_ingest_rollback_success(ingester, ledger, authorization):
    reason = RollbackReason(reason_type="quality", description="regression", details={"a":1})
    rollback = RollbackRecord(
        rollback_id="r1",
        variant_id="var1",
        instrument_id="inst1",
        reason=reason,
        previous_score=0.9,
        new_score=0.5,
        rolled_back_to_variant_id="var0",
    )
    result = ingester.ingest_rollback(rollback, authorization, actor_id="actor3")
    assert result.state == IngestionState.STORED.value
    event = ledger.require(result.event_ids[0])
    assert event.event_type == "outcome.ingested.rollback"
    assert event.evidence["rollback_id"] == "r1"

def test_ingest_dispute_success(ingester, ledger, authorization):
    resolution = DisputeResolution(
        resolution_id="res1",
        case_id="case1",
        outcome="claimant_wins",
        reason="evidence strong",
    )
    result = ingester.ingest_dispute(resolution, authorization, actor_id="actor4")
    assert result.state == IngestionState.STORED.value
    event = ledger.require(result.event_ids[0])
    assert event.event_type == "outcome.ingested.dispute"
    assert event.evidence["outcome"] == "claimant_wins"

def test_ingest_cost_estimate_success(ingester, ledger, authorization):
    cost = CostEstimate(
        estimate_id="e1",
        resource_ref="ai://resource/gpu",
        amount=10.0,
        unit="seconds",
        risk_estimate=None,
        metadata={},
    )
    result = ingester.ingest_cost(cost, authorization, actor_id="actor5")
    assert result.state == IngestionState.STORED.value
    event = ledger.require(result.event_ids[0])
    assert event.event_type == "outcome.ingested.cost"
    assert event.evidence["amount"] == 10.0

# ---------------------------------------------------------------------------
# Denial / failure cases
# ---------------------------------------------------------------------------

def test_ingestion_fails_without_authority(ingester):
    run = VerifierRun(verifier_id="vx", passed=False)
    with pytest.raises(ValueError):
        IngestionAuthorization(authority_ref="")  # empty

def test_ingestion_fails_invalid_authority_ref(ingester):
    with pytest.raises(Exception):  # InvalidObjectRefError
        IngestionAuthorization(authority_ref="not-a-ref")

def test_ingestion_fails_missing_proof_for_side_effects(ingester, ledger):
    run = VerifierRun(verifier_id="vx", passed=False)
    auth = IngestionAuthorization(authority_ref="ai://agent/ag1")  # no proof
    result = ingester.ingest_verifier_result(run, auth, actor_id="actor")
    assert result.state == IngestionState.FAILED.value
    assert "Authorization failed" in result.error_message

def test_ingestion_fails_empty_outcome_data(ingester, authorization):
    result = ingester.ingest_outcome(
        outcome_type="custom",
        outcome_data={},
        authorization=authorization,
        actor_id="actor",
    )
    assert result.state == IngestionState.FAILED.value
    assert "outcome_data is empty" in result.error_message

def test_ingestion_fails_invalid_object_ref(ingester, authorization):
    result = ingester.ingest_outcome(
        outcome_type="custom",
        outcome_data={"k": "v"},
        authorization=authorization,
        actor_id="actor",
        object_ref="bad-ref",
    )
    assert result.state == IngestionState.FAILED.value
    # object_ref is validated in _append_event, but may pass if not explicitly required? We'll see.
    # Actually _append_event checks object_ref required, so fails there because not valid ai:// ref.
    assert "Failed to append event" in result.error_message

# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def test_result_serialization_roundtrip(ingester, ledger, authorization):
    run = VerifierRun(verifier_id="v1", passed=True)
    result = ingester.ingest_verifier_result(run, authorization, actor_id="actor")
    d = ingester.result_to_dict(result)
    restored = ingester.result_from_dict(d)
    assert restored.state == result.state
    assert restored.event_ids == result.event_ids
    assert restored.memory_node_ids == result.memory_node_ids

# ---------------------------------------------------------------------------
# Edge case: duplicate ingestion (idempotency not enforced)
# ---------------------------------------------------------------------------

def test_duplicate_ingestion_creates_separate_events(ingester, ledger, authorization):
    run = VerifierRun(verifier_id="vdup", passed=True)
    r1 = ingester.ingest_verifier_result(run, authorization, actor_id="actor")
    r2 = ingester.ingest_verifier_result(run, authorization, actor_id="actor")
    assert r1.state == r2.state
    assert r1.event_ids != r2.event_ids
    assert len(ledger.list(event_type="outcome.ingested.verifier_result")) == 2

# ---------------------------------------------------------------------------
# Edge case: custom outcome type
# ---------------------------------------------------------------------------

def test_custom_outcome_type(ingester, ledger, authorization):
    result = ingester.ingest_outcome(
        outcome_type="custom.generated",
        outcome_data={"key": "value"},
        authorization=authorization,
        actor_id="custom-actor",
        object_ref="ai://resource/test",
    )
    assert result.state == IngestionState.STORED.value
    event = ledger.require(result.event_ids[0])
    assert event.event_type == "outcome.ingested.custom.generated"

# ---------------------------------------------------------------------------
# Test with external authority provider and policy enforcer
# ---------------------------------------------------------------------------

def test_authority_provider_denies(ledger, memory_graph, authorization):
    def deny(*args, **kwargs):
        return False
    ingester = ProofOutcomeIngester(ledger, memory_graph, authority_provider=deny)
    run = VerifierRun(verifier_id="v1", passed=True)
    result = ingester.ingest_verifier_result(run, authorization, actor_id="actor")
    assert result.state == IngestionState.FAILED.value
    assert "external authority provider denied" in result.error_message

def test_policy_enforcer_denies(ledger, memory_graph, authorization):
    def deny(*args, **kwargs):
        return False
    ingester = ProofOutcomeIngester(ledger, memory_graph, policy_enforcer=deny)
    run = VerifierRun(verifier_id="v1", passed=True)
    result = ingester.ingest_verifier_result(run, authorization, actor_id="actor")
    assert result.state == IngestionState.FAILED.value
    assert "policy enforcer denied" in result.error_message
