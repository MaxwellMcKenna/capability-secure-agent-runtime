"""
Tests for the command model API.

Exercises success, denial/failure, serialization where relevant, and edge cases.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.causal_memory_graph import (
    CausalMemoryGraph,
    NodeType,
    Provenance,
)
from agent_environment_lab.ai_native.causal_memory_miner import CausalMemoryMiner
from agent_environment_lab.ai_native.command_model import (
    CommandModel,
    Mission,
    MissionStatus,
    IntentGraph,
    IntentGraphNode,
    IntentGraphEdge,
    IntentGraphEdgeType,
    AuthorityCheck,
    ResourceCheck,
    MarketOperation,
    MemoryOperation,
    RiskAssessment,
    MissionNotFoundError,
    IntentNotFoundError,
    AuthorityDeniedError,
    ProofFailedError,
    ResourceExhaustedError,
    MarketError,
    RiskThresholdExceededError,
)
from agent_environment_lab.ai_native.command_sandbox import CommandSandbox, CommandPolicy
from agent_environment_lab.ai_native.commit_protocol import CommitProtocol
from agent_environment_lab.ai_native.constraint_field import ConstraintField, ConstraintRule, ConstraintContext
from agent_environment_lab.ai_native.cost_model import CostModel
from agent_environment_lab.ai_native.intent_cell import IntentCellStore
from agent_environment_lab.ai_native.intent_scheduler import IntentScheduler, RetryStrategy
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.market_risk import RiskEngine
from agent_environment_lab.ai_native.policy_engine import PolicyEngine, PolicyAction
from agent_environment_lab.ai_native.proof_model import Proof, ProofState, ScopeKind
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.resource_allocator import ResourceAllocator
from agent_environment_lab.ai_native.side_effect_gateway import SideEffectGateway, SideEffectRequest
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def db_dir() -> str:
    """Create a temporary directory for test databases."""
    path = tempfile.mkdtemp()
    yield path
    # Cleanup
    for f in Path(path).iterdir():
        try:
            f.unlink()
        except OSError:
            pass
    try:
        Path(path).rmdir()
    except OSError:
        pass


@pytest.fixture
def wallet(db_dir: str) -> CapabilityWallet:
    return CapabilityWallet(os.path.join(db_dir, "wallet.db"))


@pytest.fixture
def ledger(db_dir: str) -> CausalLedger:
    return CausalLedger(os.path.join(db_dir, "ledger.db"))


@pytest.fixture
def intent_store(db_dir: str) -> IntentCellStore:
    return IntentCellStore(os.path.join(db_dir, "intents.db"))


@pytest.fixture
def scheduler(db_dir: str) -> IntentScheduler:
    return IntentScheduler(os.path.join(db_dir, "scheduler.db"))


@pytest.fixture
def resource_allocator(db_dir: str) -> ResourceAllocator:
    return ResourceAllocator(os.path.join(db_dir, "resources.db"))


@pytest.fixture
def market(db_dir: str) -> AgentMarket:
    return AgentMarket(os.path.join(db_dir, "market.db"))


@pytest.fixture
def reputation_ledger(db_dir: str) -> ReputationLedger:
    return ReputationLedger(os.path.join(db_dir, "reputation.db"))


@pytest.fixture
def market_clearing(market: AgentMarket, reputation_ledger: ReputationLedger) -> MarketClearingEngine:
    return MarketClearingEngine(market, reputation_ledger)


@pytest.fixture
def risk_engine(db_dir: str, market: AgentMarket, reputation_ledger: ReputationLedger) -> RiskEngine:
    return RiskEngine(
        db_path=os.path.join(db_dir, "risk.db"),
        market=market,
        reputation_ledger=reputation_ledger,
    )


@pytest.fixture
def policy_engine(db_dir: str) -> PolicyEngine:
    return PolicyEngine(os.path.join(db_dir, "policy.db"))


@pytest.fixture
def verifier_mesh(db_dir: str) -> VerifierMesh:
    return VerifierMesh(os.path.join(db_dir, "verifiers.db"))


@pytest.fixture
def commit_protocol(db_dir: str) -> CommitProtocol:
    return CommitProtocol(os.path.join(db_dir, "commits.db"))


@pytest.fixture
def command_sandbox() -> CommandSandbox:
    return CommandSandbox()


@pytest.fixture
def memory_graph() -> CausalMemoryGraph:
    return CausalMemoryGraph()


@pytest.fixture
def memory_miner(ledger: CausalLedger) -> CausalMemoryMiner:
    return CausalMemoryMiner(ledger)


@pytest.fixture
def constraint_field(db_dir: str) -> ConstraintField:
    return ConstraintField(os.path.join(db_dir, "constraints.db"))


@pytest.fixture
def side_effect_gateway(
    wallet: CapabilityWallet,
    ledger: CausalLedger,
    command_sandbox: CommandSandbox,
) -> SideEffectGateway:
    return SideEffectGateway(
        wallet=wallet,
        ledger=ledger,
        command_sandbox=command_sandbox,
    )


@pytest.fixture
def model(
    wallet: CapabilityWallet,
    ledger: CausalLedger,
    intent_store: IntentCellStore,
    scheduler: IntentScheduler,
    resource_allocator: ResourceAllocator,
    market: AgentMarket,
    market_clearing: MarketClearingEngine,
    reputation_ledger: ReputationLedger,
    risk_engine: RiskEngine,
    policy_engine: PolicyEngine,
    verifier_mesh: VerifierMesh,
    commit_protocol: CommitProtocol,
    side_effect_gateway: SideEffectGateway,
    command_sandbox: CommandSandbox,
    memory_graph: CausalMemoryGraph,
    memory_miner: CausalMemoryMiner,
    constraint_field: ConstraintField,
) -> CommandModel:
    return CommandModel(
        wallet=wallet,
        ledger=ledger,
        intent_store=intent_store,
        scheduler=scheduler,
        resource_allocator=resource_allocator,
        market=market,
        market_clearing=market_clearing,
        reputation_ledger=reputation_ledger,
        risk_engine=risk_engine,
        policy_engine=policy_engine,
        verifier_mesh=verifier_mesh,
        commit_protocol=commit_protocol,
        side_effect_gateway=side_effect_gateway,
        command_sandbox=command_sandbox,
        memory_graph=memory_graph,
        memory_miner=memory_miner,
        constraint_field=constraint_field,
    )


# ---------------------------------------------------------------------------
# Mission API tests
# ---------------------------------------------------------------------------


class TestMissionAPI:
    def test_create_mission(self, model: CommandModel) -> None:
        mission = model.create_mission(
            name="Test Mission",
            description="A test mission",
            owner="agent_1",
        )
        assert mission.mission_id
        assert mission.name == "Test Mission"
        assert mission.description == "A test mission"
        assert mission.owner == "agent_1"
        assert mission.status == MissionStatus.PENDING
        assert mission.intents == []

    def test_create_mission_empty_name(self, model: CommandModel) -> None:
        with pytest.raises(ValueError, match="name is required"):
            model.create_mission(name="", description="desc", owner="agent_1")

    def test_create_mission_empty_owner(self, model: CommandModel) -> None:
        with pytest.raises(ValueError, match="owner is required"):
            model.create_mission(name="test", description="desc", owner="")

    def test_get_mission(self, model: CommandModel) -> None:
        mission = model.create_mission(name="test", description="desc", owner="agent_1")
        retrieved = model.get_mission(mission.mission_id)
        assert retrieved.mission_id == mission.mission_id
        assert retrieved.name == "test"

    def test_get_mission_not_found(self, model: CommandModel) -> None:
        with pytest.raises(MissionNotFoundError, match="not found"):
            model.get_mission("nonexistent")

    def test_list_missions(self, model: CommandModel) -> None:
        m1 = model.create_mission(name="m1", description="d1", owner="agent_1")
        m2 = model.create_mission(name="m2", description="d2", owner="agent_2")
        m3 = model.create_mission(name="m3", description="d3", owner="agent_1")

        all_missions = model.list_missions()
        assert len(all_missions) == 3

        agent1_missions = model.list_missions(owner="agent_1")
        assert len(agent1_missions) == 2

        pending_missions = model.list_missions(status=MissionStatus.PENDING)
        assert len(pending_missions) == 3

    def test_transition_mission(self, model: CommandModel) -> None:
        mission = model.create_mission(name="test", description="desc", owner="agent_1")

        # Issue a grant for the transition
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["mission:transition"],
            ttl_seconds=3600,
        )

        # Transition to active
        updated = model.transition_mission(
            mission_id=mission.mission_id,
            new_status=MissionStatus.ACTIVE,
            reason="Starting mission",
            grant_id=grant.grant_id,
        )
        assert updated.status == MissionStatus.ACTIVE

        # Transition to completed
        updated = model.transition_mission(
            mission_id=mission.mission_id,
            new_status=MissionStatus.COMPLETED,
            reason="Mission accomplished",
            grant_id=grant.grant_id,
        )
        assert updated.status == MissionStatus.COMPLETED

    def test_transition_mission_invalid(self, model: CommandModel) -> None:
        mission = model.create_mission(name="test", description="desc", owner="agent_1")
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["mission:transition"],
            ttl_seconds=3600,
        )

        # Cannot transition from PENDING to COMPLETED directly
        with pytest.raises(ValueError, match="Cannot transition"):
            model.transition_mission(
                mission_id=mission.mission_id,
                new_status=MissionStatus.COMPLETED,
                grant_id=grant.grant_id,
            )

    def test_transition_mission_authority_denied(self, model: CommandModel) -> None:
        mission = model.create_mission(name="test", description="desc", owner="agent_1")

        # Use a grant that doesn't allow mission:transition
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["market:bid"],
            ttl_seconds=3600,
        )

        with pytest.raises(AuthorityDeniedError, match="Authority denied"):
            model.transition_mission(
                mission_id=mission.mission_id,
                new_status=MissionStatus.ACTIVE,
                grant_id=grant.grant_id,
            )

    def test_add_intent_to_mission(self, model: CommandModel) -> None:
        mission = model.create_mission(name="test", description="desc", owner="agent_1")
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["mission:add_intent"],
            ttl_seconds=3600,
        )

        # Register an intent in the scheduler first
        model.register_intent(intent_id="intent_1", priority=5)

        updated = model.add_intent_to_mission(
            mission_id=mission.mission_id,
            intent_id="intent_1",
            grant_id=grant.grant_id,
        )
        assert "intent_1" in updated.intents

        # Adding the same intent again should not duplicate
        updated = model.add_intent_to_mission(
            mission_id=mission.mission_id,
            intent_id="intent_1",
            grant_id=grant.grant_id,
        )
        assert updated.intents.count("intent_1") == 1


# ---------------------------------------------------------------------------
# Intent Graph API tests
# ---------------------------------------------------------------------------


class TestIntentGraphAPI:
    def test_build_intent_graph(self, model: CommandModel) -> None:
        mission = model.create_mission(name="test", description="desc", owner="agent_1")

        # Register intents with dependencies
        model.register_intent(intent_id="intent_a", priority=1)
        model.register_intent(intent_id="intent_b", priority=2, dependencies=["intent_a"])
        model.register_intent(intent_id="intent_c", priority=3, dependencies=["intent_b"])

        model.add_intent_to_mission(mission.mission_id, "intent_a")
        model.add_intent_to_mission(mission.mission_id, "intent_b")
        model.add_intent_to_mission(mission.mission_id, "intent_c")

        graph = model.build_intent_graph(mission.mission_id)
        assert len(graph.nodes) == 3
        assert "intent_a" in graph.nodes
        assert "intent_b" in graph.nodes
        assert "intent_c" in graph.nodes

        # Check edges
        dep_edges = [e for e in graph.edges if e.edge_type == IntentGraphEdgeType.DEPENDS_ON]
        assert len(dep_edges) == 2  # b depends on a, c depends on b

    def test_topological_sort(self, model: CommandModel) -> None:
        mission = model.create_mission(name="test", description="desc", owner="agent_1")

        model.register_intent(intent_id="intent_a", priority=1)
        model.register_intent(intent_id="intent_b", priority=2, dependencies=["intent_a"])
        model.register_intent(intent_id="intent_c", priority=3, dependencies=["intent_b"])

        model.add_intent_to_mission(mission.mission_id, "intent_a")
        model.add_intent_to_mission(mission.mission_id, "intent_b")
        model.add_intent_to_mission(mission.mission_id, "intent_c")

        order = model.topological_sort(mission.mission_id)
        assert order == ["intent_a", "intent_b", "intent_c"]

    def test_topological_sort_cycle(self, model: CommandModel) -> None:
        mission = model.create_mission(name="test", description="desc", owner="agent_1")

        # Create a cycle: a depends on b, b depends on a
        model.register_intent(intent_id="intent_a", priority=1, dependencies=["intent_b"])
        model.register_intent(intent_id="intent_b", priority=2, dependencies=["intent_a"])

        model.add_intent_to_mission(mission.mission_id, "intent_a")
        model.add_intent_to_mission(mission.mission_id, "intent_b")

        with pytest.raises(ValueError, match="contains a cycle"):
            model.topological_sort(mission.mission_id)

    def test_add_intent_graph_edge(self, model: CommandModel) -> None:
        model.register_intent(intent_id="intent_a", priority=1)
        model.register_intent(intent_id="intent_b", priority=2)

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["intent_graph:add_edge"],
            ttl_seconds=3600,
        )

        model.add_intent_graph_edge(
            source_id="intent_b",
            target_id="intent_a",
            edge_type=IntentGraphEdgeType.DEPENDS_ON,
            grant_id=grant.grant_id,
        )

        # Verify the dependency was added
        entry = model._scheduler.get("intent_b")
        assert entry is not None
        assert "intent_a" in entry.dependencies


# ---------------------------------------------------------------------------
# Authority API tests
# ---------------------------------------------------------------------------


class TestAuthorityAPI:
    def test_check_authority_allowed(self, model: CommandModel) -> None:
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["test:action"],
            ttl_seconds=3600,
        )

        result = model.check_authority(
            grant_id=grant.grant_id,
            action_kind="test:action",
            target="test_target",
            actor="agent_1",
        )
        assert result.allowed
        assert result.reason == "Authority granted"

    def test_check_authority_denied_wrong_action(self, model: CommandModel) -> None:
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["test:action"],
            ttl_seconds=3600,
        )

        result = model.check_authority(
            grant_id=grant.grant_id,
            action_kind="other:action",
            target="test_target",
            actor="agent_1",
        )
        assert not result.allowed
        assert "not in allowed_actions" in result.reason

    def test_check_authority_grant_not_found(self, model: CommandModel) -> None:
        result = model.check_authority(
            grant_id="nonexistent",
            action_kind="test:action",
            target="test_target",
            actor="agent_1",
        )
        assert not result.allowed
        assert "not found" in result.reason

    def test_check_authority_expired_grant(self, model: CommandModel) -> None:
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["test:action"],
            ttl_seconds=0,  # Expired immediately
        )

        result = model.check_authority(
            grant_id=grant.grant_id,
            action_kind="test:action",
            target="test_target",
            actor="agent_1",
        )
        assert not result.allowed
        assert "expired" in result.reason

    def test_issue_and_revoke_grant(self, model: CommandModel) -> None:
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["test:action"],
            ttl_seconds=3600,
        )
        assert grant.status == "active"

        revoked = model.revoke_grant(grant.grant_id, reason="Testing revocation")
        assert revoked.status == "revoked"

        # Check that the revoked grant is denied
        result = model.check_authority(
            grant_id=grant.grant_id,
            action_kind="test:action",
            target="test_target",
            actor="agent_1",
        )
        assert not result.allowed


# ---------------------------------------------------------------------------
# Proof API tests
# ---------------------------------------------------------------------------


class TestProofAPI:
    def test_create_proof(self, model: CommandModel) -> None:
        proof = model.create_proof(
            claim="Test claim",
            scope_kind=ScopeKind.COMMIT.value,
        )
        assert proof.proof_id
        assert proof.claim == "Test claim"
        assert proof.state == ProofState.PENDING.value

    def test_add_evidence_to_proof(self, model: CommandModel) -> None:
        proof = model.create_proof(claim="Test claim")
        proof = model.add_evidence_to_proof(
            proof=proof,
            description="Test evidence",
            data={"key": "value"},
            source="test_source",
        )
        assert len(proof.evidence) == 1
        assert proof.evidence[0]["description"] == "Test evidence"

    def test_verify_proof_with_static_verifier(self, model: CommandModel) -> None:
        # Register a static check verifier that passes
        verifier = model._verifier_mesh.register(VerifierSpec(
            name="test_verifier",
            verifier_type="static_check",
            check_data="truthy",
        ))

        proof = model.create_proof(claim="Test claim")

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["proof:verify"],
            ttl_seconds=3600,
        )

        verified = model.verify_proof(
            proof=proof,
            verifier_id=verifier.verifier_id,
            grant_id=grant.grant_id,
        )
        assert verified.state == ProofState.PASSED.value
        assert len(verified.verifier_results) == 1

    def test_verify_proof_fails_with_failing_verifier(self, model: CommandModel) -> None:
        # Register a static check verifier that fails
        verifier = model._verifier_mesh.register(VerifierSpec(
            name="failing_verifier",
            verifier_type="static_check",
            check_data="",
        ))

        proof = model.create_proof(claim="Test claim")

        with pytest.raises(ProofFailedError, match="Proof verification failed"):
            model.verify_proof(
                proof=proof,
                verifier_id=verifier.verifier_id,
            )

        assert proof.state == ProofState.FAILED.value


# ---------------------------------------------------------------------------
# Resource API tests
# ---------------------------------------------------------------------------


class TestResourceAPI:
    def test_set_and_check_budget(self, model: CommandModel) -> None:
        budget = model.set_resource_budget(
            intent_id="test_intent",
            resource_type="model_calls",
            limit=100.0,
            unit="calls",
            description="Model call budget",
        )
        assert budget.limit == 100.0
        assert budget.resource_type == "model_calls"

        check = model.check_resource_availability(
            intent_id="test_intent",
            resource_type="model_calls",
            required_amount=50.0,
        )
        assert check.available
        assert check.available_amount == 100.0

    def test_allocate_resource(self, model: CommandModel) -> None:
        model.set_resource_budget(
            intent_id="test_intent",
            resource_type="model_calls",
            limit=100.0,
        )

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["resource:allocate"],
            ttl_seconds=3600,
        )

        allocation = model.allocate_resource(
            intent_id="test_intent",
            resource_type="model_calls",
            amount=30.0,
            unit="calls",
            grant_id=grant.grant_id,
        )
        assert allocation.amount == 30.0
        assert allocation.status == "active"

        # Check remaining
        usage = model.get_resource_usage("test_intent", "model_calls")
        assert usage.total_used == 30.0
        assert usage.remaining == 70.0

    def test_allocate_exhausts_budget(self, model: CommandModel) -> None:
        model.set_resource_budget(
            intent_id="test_intent",
            resource_type="model_calls",
            limit=50.0,
        )

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["resource:allocate"],
            ttl_seconds=3600,
        )

        # Allocate 30
        model.allocate_resource(
            intent_id="test_intent",
            resource_type="model_calls",
            amount=30.0,
            grant_id=grant.grant_id,
        )

        # Allocate 30 more should exhaust (60 > 50)
        with pytest.raises(ResourceExhaustedError, match="Budget exhausted"):
            model.allocate_resource(
                intent_id="test_intent",
                resource_type="model_calls",
                amount=30.0,
                grant_id=grant.grant_id,
            )

    def test_check_resource_unavailable(self, model: CommandModel) -> None:
        model.set_resource_budget(
            intent_id="test_intent",
            resource_type="model_calls",
            limit=10.0,
        )

        check = model.check_resource_availability(
            intent_id="test_intent",
            resource_type="model_calls",
            required_amount=50.0,
        )
        assert not check.available
        assert "Only" in check.reason


# ---------------------------------------------------------------------------
# Market API tests
# ---------------------------------------------------------------------------


class TestMarketAPI:
    def test_create_listing(self, model: CommandModel) -> None:
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="seller_1",
            allowed_actions=["market:create_listing"],
            ttl_seconds=3600,
        )

        listing = model.create_market_listing(
            seller_id="seller_1",
            affordance_name="compute_power",
            description="10 units of compute power",
            price=50.0,
            currency="FCT",
            required_capabilities=["compute"],
            verifier="verifier_1",
            grant_id=grant.grant_id,
        )
        assert listing.listing_id
        assert listing.seller_id == "seller_1"
        assert listing.affordance_name == "compute_power"
        assert listing.price == 50.0
        assert listing.status == "active"

    def test_place_bid(self, model: CommandModel) -> None:
        # Create a listing first
        listing = model.create_market_listing(
            seller_id="seller_1",
            affordance_name="compute_power",
            price=50.0,
        )

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="buyer_1",
            allowed_actions=["market:place_bid"],
            ttl_seconds=3600,
        )

        bid = model.place_market_bid(
            listing_id=listing.listing_id,
            buyer_id="buyer_1",
            price=50.0,
            grant_id=grant.grant_id,
        )
        assert bid.bid_id
        assert bid.listing_id == listing.listing_id
        assert bid.buyer_id == "buyer_1"
        assert bid.price == 50.0

    def test_place_bid_on_inactive_listing(self, model: CommandModel) -> None:
        listing = model.create_market_listing(
            seller_id="seller_1",
            affordance_name="compute_power",
            price=50.0,
        )

        # Accept a bid to make the listing in_progress
        bid = model._market.place_bid(listing.listing_id, "buyer_1")
        model._market.accept_bid(bid.bid_id)

        with pytest.raises(MarketError, match="not active"):
            model.place_market_bid(
                listing_id=listing.listing_id,
                buyer_id="buyer_2",
            )

    def test_match_and_bid(self, model: CommandModel) -> None:
        # Create a listing with required capabilities
        model.create_market_listing(
            seller_id="seller_1",
            affordance_name="compute_power",
            price=50.0,
            required_capabilities=["compute"],
        )

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="buyer_1",
            allowed_actions=["market:match_and_bid"],
            ttl_seconds=3600,
        )

        result = model.match_and_bid(
            buyer_id="buyer_1",
            required_capabilities=["compute"],
            max_price=100.0,
            grant_id=grant.grant_id,
        )
        assert result.success
        assert result.bid_id is not None


# ---------------------------------------------------------------------------
# Memory API tests
# ---------------------------------------------------------------------------


class TestMemoryAPI:
    def test_add_memory_node(self, model: CommandModel) -> None:
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["memory:add_node"],
            ttl_seconds=3600,
        )

        node = model.add_memory_node(
            node_type=NodeType.OBSERVATION,
            label="Test observation",
            content={"key": "value"},
            source="test",
            event_id="event_1",
            actor_id="agent_1",
            authority_ref="ai://capability/test",
            confidence=0.9,
            grant_id=grant.grant_id,
        )
        assert node.node_id
        assert node.label == "Test observation"
        assert node.node_type == NodeType.OBSERVATION
        assert node.confidence == 0.9

    def test_query_memory_graph(self, model: CommandModel) -> None:
        # Add some nodes
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["memory:add_node", "memory:query"],
            ttl_seconds=3600,
        )

        model.add_memory_node(
            node_type=NodeType.OBSERVATION,
            label="First observation",
            content={"data": 1},
            source="test",
            event_id="event_1",
            actor_id="agent_1",
            authority_ref="ai://capability/test",
            grant_id=grant.grant_id,
        )
        model.add_memory_node(
            node_type=NodeType.BELIEF,
            label="Important belief",
            content={"data": 2},
            source="test",
            event_id="event_2",
            actor_id="agent_1",
            authority_ref="ai://capability/test",
            grant_id=grant.grant_id,
        )

        # Query all nodes
        all_nodes = model.query_memory_graph(grant_id=grant.grant_id)
        assert len(all_nodes) == 2

        # Filter by type
        beliefs = model.query_memory_graph(
            node_type=NodeType.BELIEF,
            grant_id=grant.grant_id,
        )
        assert len(beliefs) == 1
        assert beliefs[0].label == "Important belief"

        # Filter by label substring
        obs = model.query_memory_graph(
            label_contains="First",
            grant_id=grant.grant_id,
        )
        assert len(obs) == 1

    def test_mine_memory_insights(self, model: CommandModel) -> None:
        # Add some events to the ledger first
        model._ledger.append(
            event_type="test_action",
            actor_id="agent_1",
            intent_id="intent_1",
            object_ref="ai://test/obj",
            authority_ref="ai://capability/test",
            evidence={},
            after_state={},
            verifier="test",
            passed=False,
        )
        model._ledger.append(
            event_type="test_action",
            actor_id="agent_1",
            intent_id="intent_1",
            object_ref="ai://test/obj",
            authority_ref="ai://capability/test",
            evidence={},
            after_state={},
            verifier="test",
            passed=False,
        )

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["memory:mine"],
            ttl_seconds=3600,
        )

        insights = model.mine_memory_insights(grant_id=grant.grant_id)
        # Should have at least one failure pattern
        failure_insights = [i for i in insights if i.insight_type == "failure_pattern"]
        assert len(failure_insights) >= 1


# ---------------------------------------------------------------------------
# Risk API tests
# ---------------------------------------------------------------------------


class TestRiskAPI:
    def test_assess_listing_risk(self, model: CommandModel) -> None:
        listing = model.create_market_listing(
            seller_id="seller_1",
            affordance_name="compute_power",
            price=50.0,
        )

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["risk:assess_listing"],
            ttl_seconds=3600,
        )

        assessment = model.assess_listing_risk(
            listing_id=listing.listing_id,
            threshold=0.7,
            grant_id=grant.grant_id,
        )
        assert isinstance(assessment, RiskAssessment)
        assert assessment.overall_score >= 0.0
        assert assessment.overall_score <= 1.0
        assert "fraud" in assessment.category_scores
        assert "cost" in assessment.category_scores

    def test_assess_listing_risk_high_price(self, model: CommandModel) -> None:
        listing = model.create_market_listing(
            seller_id="seller_1",
            affordance_name="expensive_service",
            price=10000.0,
        )

        assessment = model.assess_listing_risk(
            listing_id=listing.listing_id,
            threshold=0.5,
        )
        # High price should increase cost risk
        assert assessment.category_scores.get("cost", 0.0) > 0.3

    def test_risk_threshold_exceeded(self, model: CommandModel) -> None:
        listing = model.create_market_listing(
            seller_id="seller_1",
            affordance_name="risky_service",
            price=10000.0,
            required_capabilities=["data_read", "data_write", "network_access"],
        )

        assessment = model.assess_listing_risk(
            listing_id=listing.listing_id,
            threshold=0.1,  # Very low threshold
        )

        with pytest.raises(RiskThresholdExceededError):
            model.check_risk_threshold(assessment)


# ---------------------------------------------------------------------------
# Policy API tests
# ---------------------------------------------------------------------------


class TestPolicyAPI:
    def test_add_and_evaluate_policy(self, model: CommandModel) -> None:
        # Add a deny-all rule for command domain
        rule = model.add_policy_rule(
            domain="command",
            rule_name="deny_all",
            effect="deny",
            config={},
            description="Deny all command actions",
        )
        assert rule.rule_id

        # Evaluate a command action
        action = PolicyAction(
            action_id="test_action",
            domain="command",
            action_type="execute",
            actor="agent_1",
            target="echo",
            payload={"argv": ["echo", "hello"]},
        )
        result = model.evaluate_policy(action)
        assert not result.allowed
        assert "Deny-all rule matched" in result.reason

    def test_policy_allow_all(self, model: CommandModel) -> None:
        # Add an allow-all rule for market domain
        model.add_policy_rule(
            domain="market",
            rule_name="allow_all",
            effect="allow",
            config={},
        )

        action = PolicyAction(
            action_id="test_action",
            domain="market",
            action_type="bid",
            actor="agent_1",
            target="listing_1",
        )
        result = model.evaluate_policy(action)
        assert result.allowed


# ---------------------------------------------------------------------------
# Side Effect API tests
# ---------------------------------------------------------------------------


class TestSideEffectAPI:
    def test_check_side_effect(self, model: CommandModel) -> None:
        request = SideEffectRequest(
            kind="command",
            action="check",
            params={"argv": ["echo", "hello"]},
        )
        result = model.check_side_effect(request)
        assert result.success

    def test_check_blocked_command(self, model: CommandModel) -> None:
        request = SideEffectRequest(
            kind="command",
            action="check",
            params={"argv": ["rm", "-rf", "/"]},
        )
        result = model.check_side_effect(request)
        assert not result.success
        assert "blocked" in result.error.lower()


# ---------------------------------------------------------------------------
# Command Sandbox API tests
# ---------------------------------------------------------------------------


class TestCommandSandboxAPI:
    def test_run_command(self, model: CommandModel) -> None:
        result = model.run_command(["echo", "hello"])
        assert result.returncode == 0
        assert result.stdout.strip() == "hello"
        assert not result.blocked

    def test_run_blocked_command(self, model: CommandModel) -> None:
        result = model.run_command(["rm", "test.txt"])
        assert result.blocked
        assert "blocked" in result.reason

    def test_check_command(self, model: CommandModel) -> None:
        result = model.check_command(["echo", "hello"])
        assert not result.blocked

        result = model.check_command(["rm", "test.txt"])
        assert result.blocked


# ---------------------------------------------------------------------------
# Commit API tests
# ---------------------------------------------------------------------------


class TestCommitAPI:
    def test_propose_commit(self, model: CommandModel) -> None:
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["commit:propose"],
            ttl_seconds=3600,
        )

        proposal = model.propose_commit(
            intent_id="test_intent",
            branch_id="test_branch",
            destination="/tmp/test_dest",
            summary="Test commit",
            grant_id=grant.grant_id,
        )
        assert proposal.proposal_id
        assert proposal.intent_id == "test_intent"
        assert proposal.branch_id == "test_branch"
        assert proposal.status == "pending"

    def test_evaluate_commit(self, model: CommandModel) -> None:
        proposal = model.propose_commit(
            intent_id="test_intent",
            branch_id="test_branch",
            destination="/tmp/test_dest",
            summary="Test commit",
        )

        decision = model.evaluate_commit(proposal.proposal_id)
        assert isinstance(decision, object)  # CommitDecision
        # Without verifiers, should pass
        assert decision.allowed


# ---------------------------------------------------------------------------
# Cost Estimation API tests
# ---------------------------------------------------------------------------


class TestCostEstimationAPI:
    def test_estimate_compute_cost(self, model: CommandModel) -> None:
        estimate = model.estimate_compute_cost(seconds=60, cpu_units=2)
        assert estimate.compute_cost > 0
        assert estimate.total_cost == estimate.compute_cost

    def test_estimate_model_cost(self, model: CommandModel) -> None:
        estimate = model.estimate_model_cost(tokens_in=500, tokens_out=500)
        assert estimate.model_cost > 0
        assert estimate.total_cost == estimate.model_cost

    def test_estimate_risk(self, model: CommandModel) -> None:
        risk = model.estimate_risk(
            reversibility=0.1,
            external_side_effects=0.2,
            money_at_risk=0.0,
            sensitive_data=0.0,
        )
        assert risk.overall_risk in ("low", "medium", "high")
        assert risk.reversibility == 0.1


# ---------------------------------------------------------------------------
# Intent Scheduler API tests
# ---------------------------------------------------------------------------


class TestIntentSchedulerAPI:
    def test_register_and_start_intent(self, model: CommandModel) -> None:
        entry = model.register_intent(
            intent_id="test_intent",
            priority=5,
            deadline=None,
        )
        assert entry.intent_id == "test_intent"
        assert entry.status == "pending"
        assert entry.priority == 5

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["intent:start"],
            ttl_seconds=3600,
        )

        started = model.start_intent(
            intent_id="test_intent",
            reason="Starting test",
            grant_id=grant.grant_id,
        )
        assert started.status == "running"

    def test_complete_intent(self, model: CommandModel) -> None:
        model.register_intent(intent_id="test_intent", priority=5)
        model.start_intent("test_intent")

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["intent:complete"],
            ttl_seconds=3600,
        )

        completed = model.complete_intent(
            intent_id="test_intent",
            reason="Completed successfully",
            grant_id=grant.grant_id,
        )
        assert completed.status == "completed"

    def test_fail_intent(self, model: CommandModel) -> None:
        model.register_intent(intent_id="test_intent", priority=5)
        model.start_intent("test_intent")

        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["intent:fail"],
            ttl_seconds=3600,
        )

        failed = model.fail_intent(
            intent_id="test_intent",
            reason="Something went wrong",
            grant_id=grant.grant_id,
        )
        assert failed.status == "failed"

    def test_get_scheduler_events(self, model: CommandModel) -> None:
        model.register_intent(intent_id="test_intent", priority=5)
        model.start_intent("test_intent")
        model.complete_intent("test_intent")

        events = model.get_scheduler_events(intent_id="test_intent")
        assert len(events) >= 3  # registered, started, completed


# ---------------------------------------------------------------------------
# Intent Cell API tests
# ---------------------------------------------------------------------------


class TestIntentCellAPI:
    def test_create_intent_cell(self, model: CommandModel) -> None:
        cell = model.create_intent_cell(
            owner="agent_1",
            goal="Test goal",
            budget=100.0,
            metadata={"key": "value"},
        )
        assert cell.intent_id
        assert cell.owner == "agent_1"
        assert cell.goal == "Test goal"
        assert cell.budget == 100.0
        assert cell.status == "active"

    def test_get_intent_cell(self, model: CommandModel) -> None:
        cell = model.create_intent_cell(owner="agent_1", goal="Test goal")
        retrieved = model.get_intent_cell(cell.intent_id)
        assert retrieved is not None
        assert retrieved.intent_id == cell.intent_id

    def test_get_intent_cell_not_found(self, model: CommandModel) -> None:
        cell = model.get_intent_cell("nonexistent")
        assert cell is None

    def test_transition_intent_cell(self, model: CommandModel) -> None:
        cell = model.create_intent_cell(owner="agent_1", goal="Test goal")

        grant = model.issue_grant(
            intent_id=cell.intent_id,
            subject="agent_1",
            allowed_actions=["intent_cell:transition"],
            ttl_seconds=3600,
        )

        updated = model.transition_intent_cell(
            intent_id=cell.intent_id,
            status="completed",
            reason="Done",
            grant_id=grant.grant_id,
        )
        assert updated.status == "completed"

    def test_get_intent_events(self, model: CommandModel) -> None:
        cell = model.create_intent_cell(owner="agent_1", goal="Test goal")
        events = model.get_intent_events(cell.intent_id)
        assert len(events) >= 1  # at least the created event


# ---------------------------------------------------------------------------
# Constraint Field API tests
# ---------------------------------------------------------------------------


class TestConstraintFieldAPI:
    def test_evaluate_constraints(self, model: CommandModel) -> None:
        # Add a constraint rule
        model._constraint_field.add_rule(ConstraintRule(
            rule_id="test_rule",
            rule_type="allow",
            config={},
            description="Allow all",
        ))

        decisions = model.evaluate_constraints(
            intent_id="test_intent",
            action="test_action",
        )
        assert len(decisions) >= 1


# ---------------------------------------------------------------------------
# Protocol Envelope API tests
# ---------------------------------------------------------------------------


class TestProtocolEnvelopeAPI:
    def test_create_and_verify_envelope(self, model: CommandModel) -> None:
        envelope = model.create_envelope(
            protocol="intent",
            message_type="test",
            sender_ref="ai://agent/agent_1",
            recipient_ref="ai://agent/agent_2",
            body={"key": "value"},
        )
        assert envelope.envelope_id
        assert envelope.protocol == "intent"

        secret = b"test_secret"
        signed = model.sign_envelope(envelope, secret)
        assert signed.signature

        verified = model.verify_envelope(signed, secret)
        assert verified

        # Wrong secret should fail
        wrong_verified = model.verify_envelope(signed, b"wrong_secret")
        assert not wrong_verified


# ---------------------------------------------------------------------------
# Schema Validation API tests
# ---------------------------------------------------------------------------


class TestSchemaValidationAPI:
    def test_validate_object(self, model: CommandModel) -> None:
        data = {
            "intent_id": "test_id",
            "owner": "agent_1",
            "goal": "Test goal",
            "state": "active",
            "priority": 5,
            "constraints": [],
            "capsule_refs": [],
        }
        validated = model.validate_object("intent", data)
        assert validated["intent_id"] == "test_id"

    def test_canonicalize_object(self, model: CommandModel) -> None:
        data = {
            "intent_id": "test_id",
            "owner": "agent_1",
            "goal": "Test goal",
            "state": "active",
            "priority": 5,
            "constraints": [],
            "capsule_refs": [],
        }
        canonical = model.canonicalize_object("intent", data)
        assert canonical["schema_version"] == "1.0.0"
        assert canonical["kind"] == "intent"

    def test_make_object_ref(self, model: CommandModel) -> None:
        ref = model.make_object_ref("intent", "test_id")
        assert ref == "ai://intent/test_id"


# ---------------------------------------------------------------------------
# Security Audit API tests
# ---------------------------------------------------------------------------


class TestSecurityAuditAPI:
    def test_run_security_audit(self, model: CommandModel) -> None:
        # Issue a grant to audit
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["security:audit"],
            ttl_seconds=3600,
        )

        report = model.run_security_audit(
            grant_id=grant.grant_id,
            metadata={"auditor": "test"},
        )
        assert report.report_id
        assert report.total_findings >= 0


# ---------------------------------------------------------------------------
# Reputation API tests
# ---------------------------------------------------------------------------


class TestReputationAPI:
    def test_get_reputation(self, model: CommandModel) -> None:
        score = model.get_reputation("agent_1")
        assert score == 0.0  # Default

    def test_record_reputation_event(self, model: CommandModel) -> None:
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["reputation:record"],
            ttl_seconds=3600,
        )

        record = model.record_reputation_event(
            agent_id="agent_1",
            event_type="successful_delivery",
            score_delta=1.0,
            evidence="Delivered on time",
            grant_id=grant.grant_id,
        )
        assert record.record_id
        assert record.score_delta == 1.0

        score = model.get_reputation("agent_1")
        assert score == 1.0


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


class TestEdgeCases:
    def test_empty_mission_list(self, model: CommandModel) -> None:
        missions = model.list_missions()
        assert missions == []

    def test_mission_with_no_intents(self, model: CommandModel) -> None:
        mission = model.create_mission(name="empty", description="No intents", owner="agent_1")
        graph = model.build_intent_graph(mission.mission_id)
        assert len(graph.nodes) == 0
        assert len(graph.edges) == 0

    def test_topological_sort_empty(self, model: CommandModel) -> None:
        mission = model.create_mission(name="empty", description="No intents", owner="agent_1")
        order = model.topological_sort(mission.mission_id)
        assert order == []

    def test_authority_check_with_wildcard(self, model: CommandModel) -> None:
        grant = model.issue_grant(
            intent_id="test_intent",
            subject="agent_1",
            allowed_actions=["*"],
            ttl_seconds=3600,
        )

        result = model.check_authority(
            grant_id=grant.grant_id,
            action_kind="any:action",
            target="anything",
            actor="agent_1",
        )
        assert result.allowed

    def test_resource_negative_amount(self, model: CommandModel) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            model._resource_allocator.allocate(
                intent_id="test_intent",
                resource_type="model_calls",
                amount=-1.0,
            )

    def test_market_listing_with_zero_price(self, model: CommandModel) -> None:
        listing = model.create_market_listing(
            seller_id="seller_1",
            affordance_name="free_service",
            price=0.0,
        )
        assert listing.price == 0.0

    def test_proof_serialization_roundtrip(self, model: CommandModel) -> None:
        proof = model.create_proof(claim="Test claim")
        proof_dict = proof.to_dict()
        restored = Proof.from_dict(proof_dict)
        assert restored.proof_id == proof.proof_id
        assert restored.claim == proof.claim
        assert restored.state == proof.state

    def test_proof_json_roundtrip(self, model: CommandModel) -> None:
        proof = model.create_proof(claim="Test claim")
        json_str = proof.to_json()
        restored = Proof.from_json(json_str)
        assert restored.proof_id == proof.proof_id
        assert restored.claim == proof.claim

    def test_risk_assessment_edge_values(self, model: CommandModel) -> None:
        risk = model.estimate_risk(
            reversibility=0.0,
            external_side_effects=0.0,
            money_at_risk=0.0,
            sensitive_data=0.0,
        )
        assert risk.overall_risk == "low"

        risk = model.estimate_risk(
            reversibility=1.0,
            external_side_effects=1.0,
            money_at_risk=1.0,
            sensitive_data=1.0,
        )
        assert risk.overall_risk == "high"

    def test_intent_scheduler_dependency_not_met(self, model: CommandModel) -> None:
        model.register_intent(intent_id="intent_a", priority=1)
        model.register_intent(intent_id="intent_b", priority=2, dependencies=["intent_a"])

        # Try to start intent_b before intent_a is completed
        with pytest.raises(Exception):  # DependencyNotMetError
            model.start_intent("intent_b")

    def test_commit_proposal_without_verifiers(self, model: CommandModel) -> None:
        proposal = model.propose_commit(
            intent_id="test_intent",
            branch_id="test_branch",
            destination="/tmp/test_dest",
            summary="Test commit without verifiers",
        )
        decision = model.evaluate_commit(proposal.proposal_id)
        assert decision.allowed  # Should pass without verifiers
