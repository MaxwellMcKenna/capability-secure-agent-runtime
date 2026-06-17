"""
Tests for negative_outcome_rollback module.

Covers success, denial, serialization, and an edge case.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import pytest

# Local imports
from agent_environment_lab.ai_native.negative_outcome_rollback import (
    NegativeOutcomeRollback,
    RollbackRequest,
    RollbackAction,
    RollbackResult,
    RequestState,
    ActionState,
    RollbackActionType,
    RollbackDeniedError,
    InvalidRollbackRequestError,
)
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    MemoryNode,
    NodeType,
    Provenance,
)
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.instrument_promotion import (
    InstrumentPromotionPipeline,
    PromotionRequest as PromotionReq,
    PromotionResult,
)
from agent_environment_lab.ai_native.instrument import (
    InstrumentRegistry,
    InstrumentManifest,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.peer_discovery import (
    PeerRegistry,
    AgentCard,
)
from agent_environment_lab.ai_native.market import AgentMarket


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_dir():
    with tempfile.TemporaryDirectory() as td:
        yield Path(td)


@pytest.fixture
def memory_graph():
    graph = CausalMemoryGraph()
    return graph


@pytest.fixture
def reputation_ledger(temp_dir: Path):
    db_path = temp_dir / "reputation.db"
    return ReputationLedger(str(db_path))


@pytest.fixture
def instrument_registry(temp_dir: Path):
    db_path = temp_dir / "registry.db"
    return InstrumentRegistry(str(db_path))


@pytest.fixture
def promotion_pipeline(temp_dir: Path, instrument_registry):
    # We need a VerifierMesh, even if empty
    verifier_mesh = VerifierMesh(db_path=str(temp_dir / "verifier.db"))
    return InstrumentPromotionPipeline(
        registry=instrument_registry,
        verifier_mesh=verifier_mesh,
    )


@pytest.fixture
def peer_registry(temp_dir: Path):
    db_path = temp_dir / "peers.db"
    return PeerRegistry(str(db_path))


@pytest.fixture
def agent_market(temp_dir: Path):
    db_path = temp_dir / "market.db"
    return AgentMarket(str(db_path))


@pytest.fixture
def mesh_router(temp_dir: Path, peer_registry, reputation_ledger, agent_market):
    db_path = temp_dir / "router.db"
    return MeshRouter(
        peer_registry=peer_registry,
        reputation_ledger=reputation_ledger,
        agent_market=agent_market,
        db_path=str(db_path),
    )


@pytest.fixture
def governance(temp_dir: Path):
    db_path = temp_dir / "governance.db"
    gov = SelfImprovementGovernance(str(db_path))
    # Allow instrument rollback by default (low risk, no approval)
    # We need to set policy to allow.
    # By default, instrument_rollback is medium risk -> self_approved, which should allow.
    return gov


@pytest.fixture
def rollback_engine(
    temp_dir: Path,
    memory_graph,
    mesh_router,
    reputation_ledger,
    promotion_pipeline,
    governance,
):
    db_path = temp_dir / "rollback.db"
    engine = NegativeOutcomeRollback(
        db_path=str(db_path),
        memory_graph=memory_graph,
        mesh_router=mesh_router,
        reputation_ledger=reputation_ledger,
        promotion_pipeline=promotion_pipeline,
        governance=governance,
    )
    yield engine
    engine.close()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _create_memory_node(graph: CausalMemoryGraph) -> MemoryNode:
    provenance = Provenance(
        source="test",
        event_id="ev-001",
        actor_id="actor-1",
        authority_ref="auth-1",
    )
    return graph.add_node(
        node_type=NodeType.OBSERVATION,
        label="Test memory",
        content={"key": "value"},
        provenance=provenance,
    )


def _create_route_decision(mesh_router: MeshRouter, peer_registry, reputation_ledger, agent_market) -> str:
    # We need to create a peer first
    card = AgentCard(
        agent_id="peer-1",
        display_name="Peer One",
        endpoint="http://localhost:9999",
        capabilities=["test-capability"],
        public_identity="{}",
        reachable=True,
        trust_domain="test",
    )
    peer_registry.register(card)
    # Give it some reputation
    reputation_ledger.record(agent_id="peer-1", event_type="init", score_delta=10.0)
    # Make a listing in market so it's considered
    listing = agent_market.list_listing(
        seller_id="peer-1",
        description="test",
        price=1.0,
        required_capabilities=["test-capability"],
    )
    # Route
    from agent_environment_lab.ai_native.mesh_router import RouteRequest
    decision = mesh_router.route(RouteRequest(required_capability="test-capability"))
    return decision.candidate.agent_id, decision.request_id


def _create_reputation_record(reputation_ledger: ReputationLedger) -> str:
    record = reputation_ledger.record(
        agent_id="test-agent",
        event_type="test_event",
        score_delta=5.0,
        evidence="good work",
    )
    return record.record_id


def _create_promotion(promotion_pipeline: InstrumentPromotionPipeline) -> str:
    # We need a valid promotion with verifier. Because InstrumentPromotionPipeline
    # requires verifier and regression verifiers to pass, which need actual
    # verifier specs in the VerifierMesh.  To keep test simple, we'll mock
    # the verifier mesh to return success.
    # We can add a verifier spec that always passes.
    verifier_mesh = promotion_pipeline._verifier_mesh
    spec = VerifierSpec(
        verifier_id="always-pass",
        name="always pass",
        command=["true"],
    )
    verifier_mesh.register(spec)
    # Now create a promotion request
    req = PromotionReq(
        script_path="test.py",
        script_content="print('hello')",
        name="Test Instrument",
        description="a test",
        input_schema={},
        output_schema={},
        verifier_id="always-pass",
        regression_verifier_ids=("always-pass",),
    )
    result = promotion_pipeline.promote(req)
    assert result.state == "promoted"
    return result.promotion_id


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestNegativeOutcomeRollback:
    def test_successful_rollback_all_types(
        self,
        rollback_engine,
        memory_graph,
        mesh_router,
        reputation_ledger,
        promotion_pipeline,
        peer_registry,
        agent_market,
        temp_dir,
    ):
        """Roll back memories, routes, reputation, and promotions successfully."""
        # Setup
        # 1. Memory
        node = _create_memory_node(memory_graph)
        mem_id = node.node_id
        # 2. Route (we need a route decision stored; the router's history contains decisions)
        # We'll first ensure a peer and reputation is registered, then call route.
        # For simplicity, we create a peer and a route decision.
        card = AgentCard(
            agent_id="peer-1",
            display_name="Peer One",
            endpoint="http://localhost:9999",
            capabilities=["test-capability"],
            public_identity="{}",
            reachable=True,
            trust_domain="test",
        )
        peer_registry.register(card)
        reputation_ledger.record(agent_id="peer-1", event_type="init", score_delta=10.0)
        # Create a listing
        listing = agent_market.list_listing(
            seller_id="peer-1",
            description="test",
            price=1.0,
            required_capabilities=["test-capability"],
        )
        from agent_environment_lab.ai_native.mesh_router import RouteRequest
        decision = mesh_router.route(RouteRequest(required_capability="test-capability"))
        route_decision_id = decision.request_id  # decision_id is stored internally, but we use request_id because decision_id is auto-generated inside store.  After routing, the decision's request_id is available in decision.request_id. We'll use that. But our rollback engine expects route_decision_ids (which are the decision IDs stored in router). The router's table uses decision_id. We can get that from the history. We'll fetch from mesh_router.get_decision_history and grab the first decision_id.
        history = mesh_router.get_decision_history(limit=1)
        assert history
        stored_route_decision_id = history[0]["decision_id"]
        
        # 3. Reputation
        rep_record_id = _create_reputation_record(reputation_ledger)
        # 4. Promotion
        promo_id = _create_promotion(promotion_pipeline)

        request = RollbackRequest(
            request_id="req-001",
            intent_id="intent-1",
            actor_id="actor-1",
            authority_ref="auth-1",
            outcome_description="Bad outcome detected",
            memory_ids=[mem_id],
            route_decision_ids=[stored_route_decision_id],
            reputation_record_ids=[rep_record_id],
            promotion_ids=[promo_id],
            proof_ref="proof-123",
        )

        # Execute
        result = rollback_engine.execute_request(request)

        assert result.state == RequestState.EXECUTED
        assert len(result.actions) == 4

        # Verify memory removed
        assert memory_graph.get_node(mem_id) is None

        # Verify route rollback: the router's history might still contain the decision,
        # but we cannot check invalidation directly; we just trust the action was completed.
        # We can check that a reputation record was added for the rollback.
        rep_history = reputation_ledger.history("peer-1")
        # Should include a rollback entry
        assert any("route_rollback" in entry.event_type for entry in rep_history)

        # Verify reputation reversal: original record_id should have a reversal record
        # with event_type "rollback_reputation_reversal"
        rep_history_agent = reputation_ledger.history("test-agent")
        reversal_count = sum(1 for e in rep_history_agent if e.event_type == "rollback_reputation_reversal")
        assert reversal_count >= 1

        # Promotion rollback: we can't verify via pipeline, but action state is completed
        for action in result.actions:
            assert action.state == ActionState.COMPLETED

    def test_denied_by_policy_missing_proof(self, rollback_engine):
        """Rollback request without proof_ref should raise error during evaluation."""
        request = RollbackRequest(
            request_id="req-002",
            intent_id="intent-1",
            actor_id="actor-1",
            authority_ref="auth-1",
            outcome_description="Some bad outcome",
            memory_ids=["mem-1"],
            proof_ref="",  # missing proof
        )
        with pytest.raises(InvalidRollbackRequestError) as exc_info:
            rollback_engine.evaluate_request(request)
        assert "proof_ref" in str(exc_info.value)

    def test_rejected_by_custom_policy(self, rollback_engine):
        """Custom policy that denies all rollbacks results in REJECTED state."""
        def deny_all(request):
            return False
        rollback_engine._custom_policy = deny_all
        request = RollbackRequest(
            request_id="req-003",
            intent_id="intent-1",
            actor_id="actor-1",
            authority_ref="auth-1",
            outcome_description="Bad",
            memory_ids=["mem-1"],
            proof_ref="proof-1",
        )
        result = rollback_engine.execute_request(request)
        assert result.state == RequestState.REJECTED
        assert not result.actions

    def test_partial_execution_when_one_action_fails(self, rollback_engine, memory_graph, reputation_ledger):
        """If one action fails (e.g., memory not found), the others still complete, state partially_executed."""
        # Create a memory that can be rolled back
        node = _create_memory_node(memory_graph)
        mem_id = node.node_id
        # Also create a reputation record
        rep_record_id = _create_reputation_record(reputation_ledger)

        request = RollbackRequest(
            request_id="req-004",
            intent_id="intent-1",
            actor_id="actor-1",
            authority_ref="auth-1",
            outcome_description="test partial",
            memory_ids=[mem_id, "non-existent-memory"],
            reputation_record_ids=[rep_record_id],
            proof_ref="proof-1",
        )

        result = rollback_engine.execute_request(request)
        assert result.state == RequestState.PARTIALLY_EXECUTED
        actions = result.actions
        memory_actions = [a for a in actions if a.action_type == RollbackActionType.MEMORY]
        assert len(memory_actions) == 2
        # One completed, one failed
        completed = [a for a in memory_actions if a.state == ActionState.COMPLETED]
        failed = [a for a in memory_actions if a.state == ActionState.FAILED]
        assert len(completed) == 1
        assert len(failed) == 1

    def test_serialization_roundtrip(self, rollback_engine):
        """Verify that RollbackResult can be serialized and re-read from the engine's ledger."""
        # Execute a simple successful rollback
        node = _create_memory_node(rollback_engine._memory_graph)
        request = RollbackRequest(
            request_id="req-005",
            intent_id="intent-1",
            actor_id="actor-1",
            authority_ref="auth-1",
            outcome_description="test serialize",
            memory_ids=[node.node_id],
            proof_ref="proof-1",
        )
        result = rollback_engine.execute_request(request)
        assert result.state == RequestState.EXECUTED

        # Query the engine for the same request state
        stored_state = rollback_engine.get_request_state("req-005")
        assert stored_state == RequestState.EXECUTED

        # Retrieve actions
        stored_actions = rollback_engine.get_actions_for_request("req-005")
        assert len(stored_actions) == 1
        assert stored_actions[0].action_type == RollbackActionType.MEMORY
        assert stored_actions[0].state == ActionState.COMPLETED

    def test_edge_case_empty_targets_raises(self, rollback_engine):
        """Rollback request with no target IDs should raise InvalidRollbackRequestError."""
        request = RollbackRequest(
            request_id="req-006",
            intent_id="intent-1",
            actor_id="actor-1",
            authority_ref="auth-1",
            outcome_description="no targets",
            proof_ref="proof-1",
        )
        with pytest.raises(InvalidRollbackRequestError) as exc_info:
            rollback_engine.evaluate_request(request)
        assert "At least one target id" in str(exc_info.value)
