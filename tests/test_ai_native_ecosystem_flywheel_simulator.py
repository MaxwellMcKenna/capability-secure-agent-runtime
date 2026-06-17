"""
Tests for the ecosystem flywheel simulator.

Covers:
- Agent registration, work pack creation, assignment, execution (success/failure).
- Full flywheel cycle producing correct metrics.
- Authority denial when grant missing or insufficient.
- Edge cases: missing agents, invalid proof, empty cycle.
- Serialisation of WorkPack and FlywheelMetrics.
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.proof_model import Proof, ProofState, create_proof
from agent_environment_lab.ai_native.ecosystem_flywheel_simulator import (
    EcosystemFlywheelSimulator,
    create_flywheel,
    WorkPack,
    WorkPackStatus,
    FlywheelMetrics,
    AuthorityDeniedError,
    WorkPackNotFoundError,
    InvalidStateTransitionError,
)
from agent_environment_lab.ai_native.private_deployment_stickiness_model import StickinessInputs
from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.reputation_and_network_effects_simulator import (
    ReputationAndNetworkEffectsSimulator,
    create_simulator,
)
from agent_environment_lab.ai_native.conformance_network_effect_simulator import (
    ConformanceNetworkEffectSimulator,
    create_conformance_simulator,
)


def _make_passed_proof(claim: str = "test proof") -> Proof:
    """Create a proof already in PASSED state."""
    proof = create_proof(claim=claim)
    proof.start_verification()
    proof.mark_passed()
    return proof


@pytest.fixture
def flywheel() -> EcosystemFlywheelSimulator:
    """Create a fully wired in-memory flywheel."""
    return create_flywheel()


@pytest.fixture
def wallet(flywheel) -> CapabilityWallet:
    return flywheel._wallet


@pytest.fixture
def ledger(flywheel) -> CausalLedger:
    return flywheel._ledger


@pytest.fixture
def valid_grant(wallet) -> str:
    """Issue a grant authorising flywheel operations."""
    grant = wallet.issue_for_intent(
        intent_id="ecosystem",
        subject="tester",
        allowed_actions=[
            "flywheel:register_agent",
            "flywheel:create_work_pack",
            "flywheel:assign_work_pack",
            "flywheel:execute_work_pack",
            "flywheel:run_cycle",
            "conformance:register",
            "conformance:record",
            "conformance:compute",
            "stickiness:compute",
        ],
        ttl_seconds=3600,
    )
    return grant.grant_id


@pytest.fixture
def noop_grant(wallet) -> str:
    """Grant with no flywheel actions."""
    grant = wallet.issue_for_intent(
        intent_id="ecosystem",
        subject="tester",
        allowed_actions=["some:other"],
        ttl_seconds=3600,
    )
    return grant.grant_id


# -------------------------------------------------------------------
# Agent registration
# -------------------------------------------------------------------

def test_register_agent(flywheel, valid_grant):
    flywheel.register_agent("agent1", "Agent One", ["cap1"], grant_id=valid_grant)
    assert "agent1" in flywheel._agents
    assert flywheel.get_agent_capabilities("agent1") == ["cap1"]


def test_register_agent_authority_denied(flywheel, noop_grant):
    with pytest.raises(AuthorityDeniedError):
        flywheel.register_agent("agent2", "Bad Agent", ["capX"], grant_id=noop_grant)


# -------------------------------------------------------------------
# Work pack lifecycle
# -------------------------------------------------------------------

def test_create_work_pack(flywheel, valid_grant):
    pack = flywheel.create_work_pack("cap1", "Test work", grant_id=valid_grant)
    assert pack.status == WorkPackStatus.PENDING.value
    assert pack.required_capability == "cap1"


def test_assign_work_pack_success(flywheel, valid_grant):
    flywheel.register_agent("a1", "A1", ["cap1"], grant_id=valid_grant)
    pack = flywheel.create_work_pack("cap1", grant_id=valid_grant)
    assigned = flywheel.assign_work_pack(pack.pack_id, grant_id=valid_grant)
    assert assigned.status == WorkPackStatus.IN_PROGRESS.value
    assert assigned.assigned_agent_id == "a1"


def test_assign_work_pack_no_agent(flywheel, valid_grant):
    pack = flywheel.create_work_pack("cap_missing", grant_id=valid_grant)
    with pytest.raises(FlywheelError):
        flywheel.assign_work_pack(pack.pack_id, grant_id=valid_grant)


def test_assign_already_in_progress_raises(flywheel, valid_grant):
    flywheel.register_agent("a2", "A2", ["cap1"], grant_id=valid_grant)
    pack = flywheel.create_work_pack("cap1", grant_id=valid_grant)
    flywheel.assign_work_pack(pack.pack_id, grant_id=valid_grant)
    with pytest.raises(InvalidStateTransitionError):
        flywheel.assign_work_pack(pack.pack_id, grant_id=valid_grant)


def test_execute_with_passed_proof(flywheel, valid_grant):
    flywheel.register_agent("a3", "A3", ["cap1"], grant_id=valid_grant)
    pack = flywheel.create_work_pack("cap1", grant_id=valid_grant)
    flywheel.assign_work_pack(pack.pack_id, grant_id=valid_grant)
    proof = _make_passed_proof("good proof")
    result = flywheel.execute_work_pack(pack.pack_id, proof, grant_id=valid_grant)
    assert result.status == WorkPackStatus.COMPLETED.value
    assert result.proof_id == proof.proof_id
    # Reputation should have increased
    score = flywheel._reputation_ledger.score("a3")
    assert score > 0.0


def test_execute_with_failed_proof(flywheel, valid_grant):
    flywheel.register_agent("a4", "A4", ["cap1"], grant_id=valid_grant)
    pack = flywheel.create_work_pack("cap1", grant_id=valid_grant)
    flywheel.assign_work_pack(pack.pack_id, grant_id=valid_grant)
    # Create a proof in pending state (not passed)
    proof = create_proof("bad proof")
    result = flywheel.execute_work_pack(pack.pack_id, proof, grant_id=valid_grant)
    assert result.status == WorkPackStatus.FAILED.value
    # Reputation penalised
    score = flywheel._reputation_ledger.score("a4")
    assert score < 0.0


def test_execute_authority_denied(flywheel, noop_grant, valid_grant):
    flywheel.register_agent("a5", "A5", ["cap1"], grant_id=valid_grant)
    pack = flywheel.create_work_pack("cap1", grant_id=valid_grant)
    flywheel.assign_work_pack(pack.pack_id, grant_id=valid_grant)
    proof = _make_passed_proof()
    with pytest.raises(AuthorityDeniedError):
        flywheel.execute_work_pack(pack.pack_id, proof, grant_id=noop_grant)


# -------------------------------------------------------------------
# Full cycle
# -------------------------------------------------------------------

def test_run_cycle_success(flywheel, valid_grant):
    flywheel.register_agent("agentX", "X", ["capX"], grant_id=valid_grant)
    flywheel.register_agent("agentY", "Y", ["capY"], grant_id=valid_grant)

    pack1 = flywheel.create_work_pack("capX", grant_id=valid_grant)
    pack2 = flywheel.create_work_pack("capY", grant_id=valid_grant)
    proof1 = _make_passed_proof("p1")
    proof2 = _make_passed_proof("p2")

    stickiness_inputs = {
        "dep1": StickinessInputs(100, 10, 0.5, 5, 3, 20),
        "dep2": StickinessInputs(200, 20, 0.8, 10, 5, 40),
    }

    metrics = flywheel.run_cycle(
        work_pack_ids=[pack1.pack_id, pack2.pack_id],
        proof_map={pack1.pack_id: proof1, pack2.pack_id: proof2},
        grant_id=valid_grant,
        stickiness_inputs_map=stickiness_inputs,
    )

    assert metrics.total_work_packs == 2
    assert metrics.completed_work_packs == 2
    assert metrics.failed_work_packs == 0
    assert len(metrics.agent_network_effects) > 0
    assert metrics.ecosystem_readiness >= 0.0
    assert len(metrics.stickiness_scores) == 2
    assert all(0.0 <= v <= 1.0 for v in metrics.stickiness_scores.values())


def test_run_cycle_authority_denied(flywheel, noop_grant):
    pack = flywheel.create_work_pack("cap1")
    with pytest.raises(AuthorityDeniedError):
        flywheel.run_cycle(
            work_pack_ids=[pack.pack_id],
            proof_map={},
            grant_id=noop_grant,
        )


def test_partial_failure(flywheel, valid_grant):
    flywheel.register_agent("agentZ", "Z", ["capZ"], grant_id=valid_grant)
    pack = flywheel.create_work_pack("capZ", grant_id=valid_grant)
    # provide a proof that is pending (fail)
    proof = create_proof("bad")
    metrics = flywheel.run_cycle(
        work_pack_ids=[pack.pack_id],
        proof_map={pack.pack_id: proof},
        grant_id=valid_grant,
    )
    assert metrics.failed_work_packs == 1
    assert metrics.completed_work_packs == 0


def test_cycle_without_stickiness_model(flywheel, valid_grant):
    # Use flywheel that has no stickiness model (default factory gives None? factory creates one, but we can test without)
    # To test without, create a new flywheel without stickiness model.
    w = CapabilityWallet(":memory:")
    l = CausalLedger(":memory:")
    rl = ReputationLedger(":memory:")
    vm = VerifierMesh(":memory:")
    pr = PeerRegistry(":memory:")
    am = AgentMarket(":memory:")
    mc = MarketClearingEngine(am, rl, ":memory:")
    mr = MeshRouter(pr, rl, am, ":memory:")
    from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
    rg = ReputationGraph(":memory:")
    from agent_environment_lab.ai_native.reputation_and_network_effects_simulator import ReputationAndNetworkEffectsSimulator
    rs = ReputationAndNetworkEffectsSimulator(rl, rg, vm, am, mc, mr, pr)
    flywheel2 = EcosystemFlywheelSimulator(
        wallet=w, ledger=l, reputation_ledger=rl, verifier_mesh=vm,
        peer_registry=pr, agent_market=am, market_clearing=mc, mesh_router=mr,
        reputation_simulator=rs,
        stickiness_model=None,
    )
    grant = w.issue_for_intent(
        intent_id="eco", subject="tester",
        allowed_actions=["flywheel:register_agent", "flywheel:create_work_pack",
                         "flywheel:assign_work_pack", "flywheel:execute_work_pack",
                         "flywheel:run_cycle"],
    )
    flywheel2.register_agent("a", "A", ["cap"], grant_id=grant.grant_id)
    pack = flywheel2.create_work_pack("cap", grant_id=grant.grant_id)
    proof = _make_passed_proof()
    metrics = flywheel2.run_cycle(
        work_pack_ids=[pack.pack_id],
        proof_map={pack.pack_id: proof},
        grant_id=grant.grant_id,
    )
    assert "stickiness_scores" in metrics.to_dict()
    assert metrics.stickiness_scores == {}


def test_work_pack_not_found(flywheel, valid_grant):
    with pytest.raises(WorkPackNotFoundError):
        flywheel.assign_work_pack("nonexistent", grant_id=valid_grant)


# -------------------------------------------------------------------
# Serialisation
# -------------------------------------------------------------------

def test_work_pack_roundtrip():
    pack = WorkPack(
        pack_id="wp-1",
        required_capability="cap",
        description="desc",
        assigned_agent_id="agent",
        proof_id="proof-1",
        status=WorkPackStatus.COMPLETED.value,
        metadata={"key": "value"},
    )
    d = pack.to_dict()
    restored = WorkPack.from_dict(d)
    assert restored.pack_id == "wp-1"
    assert restored.status == WorkPackStatus.COMPLETED.value


def test_flywheel_metrics_roundtrip():
    metrics = FlywheelMetrics(
        cycle_id="cyc-1",
        total_work_packs=5,
        completed_work_packs=3,
        failed_work_packs=2,
        agent_network_effects={},  # we skip detailed to avoid NetworkEffectMetrics construction
        ecosystem_readiness=0.75,
        stickiness_scores={"depA": 0.8, "depB": 0.2},
    )
    d = metrics.to_dict()
    restored = FlywheelMetrics.from_dict(d)
    assert restored.cycle_id == metrics.cycle_id
    assert restored.total_work_packs == 5
    assert restored.ecosystem_readiness == 0.75
    assert restored.stickiness_scores == {"depA": 0.8, "depB": 0.2}


# -------------------------------------------------------------------
# Edge case: multiple agents with same capability, deterministic selection
# -------------------------------------------------------------------

def test_deterministic_agent_selection(flywheel, valid_grant):
    # Two agents with same capability, different reputation scores
    flywheel.register_agent("agent-high", "High", ["cap"], grant_id=valid_grant)
    flywheel.register_agent("agent-low", "Low", ["cap"], grant_id=valid_grant)
    # Boost high reputation
    flywheel._reputation_ledger.record("agent-high", "work", score_delta=10.0, evidence="")
    flywheel._reputation_ledger.record("agent-low", "work", score_delta=1.0, evidence="")

    pack = flywheel.create_work_pack("cap", grant_id=valid_grant)
    assigned = flywheel.assign_work_pack(pack.pack_id, grant_id=valid_grant)
    assert assigned.assigned_agent_id == "agent-high"

    # Verify assignment is recorded in ledger
    events = list(flywheel._ledger.replay())
    assigned_events = [e for e in events if e.event_type == "flywheel.work_pack_assigned"]
    assert len(assigned_events) == 1
    assert assigned_events[0].evidence["assigned_agent"] == "agent-high"
