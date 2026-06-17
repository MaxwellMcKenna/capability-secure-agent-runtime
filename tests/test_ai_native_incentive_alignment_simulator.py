"""
Tests for IncentiveAlignmentSimulator (DS-333).

Exercises honest delivery, low-quality work, fraud, disputes,
policy gating, and serialization edge cases.
"""

import pytest
from agent_environment_lab.ai_native.incentive_alignment_simulator import (
    IncentiveAlignmentSimulator,
    IncentiveSimulatorError,
    InsufficientAuthorityError,
    InvalidActionError,
    AgentNotFoundError,
    ContractNotFoundError,
    InvalidContractStateError,
    InsufficientFundsError,
    DisputeNotFoundError,
)
from agent_environment_lab.ai_native.contract import Contract, ContractStore
from agent_environment_lab.ai_native.escrow import EscrowLedger
from agent_environment_lab.ai_native.dispute import DisputeResolver, DisputeOutcome
from agent_environment_lab.ai_native.reputation import ReputationLedger


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def escrow():
    return EscrowLedger(":memory:")


@pytest.fixture
def contracts():
    return ContractStore(":memory:")


@pytest.fixture
def disputes():
    return DisputeResolver(":memory:")


@pytest.fixture
def reputation():
    return ReputationLedger(":memory:")


@pytest.fixture
def simulator(escrow, contracts, disputes, reputation):
    sim = IncentiveAlignmentSimulator(
        escrow_ledger=escrow,
        contract_store=contracts,
        dispute_resolver=disputes,
        reputation_ledger=reputation,
    )
    return sim


# ---------------------------------------------------------------------------
# Helper: always-allow policy (no restrictions)
# ---------------------------------------------------------------------------

def _allow_all(action, agent_id, proof):
    return True


@pytest.fixture
def simulator_permissive(escrow, contracts, disputes, reputation):
    return IncentiveAlignmentSimulator(
        escrow_ledger=escrow,
        contract_store=contracts,
        dispute_resolver=disputes,
        reputation_ledger=reputation,
        policy_check=_allow_all,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_register_agent(simulator):
    info = simulator.register_agent("alice", initial_balance=50)
    assert info.agent_id == "alice"
    assert info.capabilities == []
    assert simulator.get_balance("alice") == 50

    with pytest.raises(IncentiveSimulatorError):
        simulator.register_agent("alice", initial_balance=10)


def test_honest_delivery_flow(simulator_permissive):
    sim = simulator_permissive
    sim.register_agent("bob", initial_balance=100, capabilities=["code"])
    sim.register_agent("carol", initial_balance=0, capabilities=["code"])

    # Create contract
    steps = [
        {
            "action": "create_contract",
            "requester": "bob",
            "provider": "carol",
            "task": "build widget",
            "price": 30,
            "required_capabilities": ["code"],
        }
    ]
    events = sim.simulate(steps)
    assert len(events) == 1
    assert events[0].result == "success"

    contract_id = None
    for ev in events:
        if ev.action == "create_contract":
            contract_id = ev.params.get("contract_id")
    assert contract_id is not None

    # Accept contract
    steps = [
        {"action": "accept_contract", "contract_id": contract_id}
    ]
    events = sim.simulate(steps)
    assert events[0].result == "success"
    assert sim.escrow.balance("bob") == 70   # 100 - 30 held
    assert sim.escrow.balance("carol") == 0

    # Deliver honest work
    steps = [
        {"action": "deliver_work", "contract_id": contract_id, "outcome": "honest"}
    ]
    events = sim.simulate(steps)
    assert events[0].result == "success"
    # Escrow released, provider balance increased
    assert sim.get_balance("bob") == 70
    assert sim.get_balance("carol") == 30
    # Reputation
    assert sim.get_agent_reputation("carol") == 0.1
    assert sim.get_agent_reputation("bob") == 0.05


def test_low_quality_delivery_and_dispute(simulator_permissive):
    sim = simulator_permissive
    sim.register_agent("dave", initial_balance=100, capabilities=["write"])
    sim.register_agent("eve", initial_balance=0, capabilities=["write"])

    steps = [
        {
            "action": "create_contract",
            "requester": "dave",
            "provider": "eve",
            "task": "audit",
            "price": 50,
        }
    ]
    events = sim.simulate(steps)
    contract_id = events[0].params["contract_id"]

    sim.simulate([{"action": "accept_contract", "contract_id": contract_id}])
    sim.simulate([{"action": "deliver_work", "contract_id": contract_id, "outcome": "low_quality"}])

    assert sim.escrow.balance("dave") == 50  # funds still held
    assert sim.escrow.balance("eve") == 0
    assert sim.get_agent_reputation("eve") == -0.05

    # File dispute as requester
    sim.simulate([
        {"action": "file_dispute", "contract_id": contract_id,
         "claimant": "dave", "claim": "low quality work"}
    ])
    assert sim.get_contract_state(contract_id) == "disputed"
    # Resolve dispute in favour of claimant
    sim.simulate([
        {"action": "resolve_dispute", "contract_id": contract_id,
         "outcome": DisputeOutcome.CLAIMANT_WINS.value}
    ])
    # Funds returned to requester
    assert sim.get_balance("dave") == 100
    assert sim.get_balance("eve") == 0
    # Reputation reduced further
    assert sim.get_agent_reputation("eve") == pytest.approx(-0.20, abs=1e-2)


def test_fraud_delivery(simulator_permissive):
    sim = simulator_permissive
    sim.register_agent("frank", initial_balance=80, capabilities=["design"])
    sim.register_agent("grace", initial_balance=0, capabilities=["design"])

    steps = [
        {"action": "create_contract", "requester": "frank", "provider": "grace",
         "task": "logo", "price": 40}
    ]
    events = sim.simulate(steps)
    cid = events[0].params["contract_id"]
    sim.simulate([{"action": "accept_contract", "contract_id": cid}])
    sim.simulate([{"action": "deliver_work", "contract_id": cid, "outcome": "fraud"}])
    assert sim.get_contract_state(cid) == "failed"
    # Escrow still held
    assert sim.get_balance("frank") == 40
    # Reputation slightly down
    assert sim.get_agent_reputation("grace") == -0.05


def test_policy_denial(simulator):
    # Simulator with deny-all policy
    def deny_all(action, agent, proof):
        return False

    sim = IncentiveAlignmentSimulator(
        escrow_ledger=EscrowLedger(":memory:"),
        contract_store=ContractStore(":memory:"),
        dispute_resolver=DisputeResolver(":memory:"),
        reputation_ledger=ReputationLedger(":memory:"),
        policy_check=deny_all,
    )
    with pytest.raises(InsufficientAuthorityError):
        sim.register_agent("hacker", 10)

    # Using simulate, it should capture failure event
    events = sim.simulate([{"action": "register_agent", "agent_id": "hacker", "initial_balance": 10}])
    assert len(events) == 1
    assert "failure" in events[0].result


def test_insufficient_funds(simulator_permissive):
    sim = simulator_permissive
    sim.register_agent("ivan", 10)
    sim.register_agent("jill", 0, capabilities=["code"])

    steps = [
        {"action": "create_contract", "requester": "ivan", "provider": "jill",
         "task": "do work", "price": 15}
    ]
    events = sim.simulate(steps)
    cid = events[0].params["contract_id"]

    with pytest.raises(InsufficientFundsError):
        sim.simulate([{"action": "accept_contract", "contract_id": cid}])


def test_invalid_state_transitions(simulator_permissive):
    sim = simulator_permissive
    sim.register_agent("karl", 100)
    sim.register_agent("lisa", 0)

    steps = [
        {"action": "create_contract", "requester": "karl", "provider": "lisa",
         "task": "test", "price": 20}
    ]
    events = sim.simulate(steps)
    cid = events[0].params["contract_id"]

    # Try to deliver before acceptance
    with pytest.raises(InvalidContractStateError):
        sim.simulate([{"action": "deliver_work", "contract_id": cid, "outcome": "honest"}])

    sim.simulate([{"action": "accept_contract", "contract_id": cid}])
    sim.simulate([{"action": "deliver_work", "contract_id": cid, "outcome": "honest"}])

    # Trying to dispute a completed contract
    with pytest.raises(InvalidContractStateError):
        sim.simulate([{"action": "file_dispute", "contract_id": cid,
                       "claimant": "karl", "claim": "bad"}])

    # Trying to deliver again
    with pytest.raises(InvalidContractStateError):
        sim.simulate([{"action": "deliver_work", "contract_id": cid, "outcome": "honest"}])


def test_repeat_relationships_reputation_impact(simulator_permissive):
    sim = simulator_permissive
    sim.register_agent("mike", initial_balance=200, capabilities=["research"])
    sim.register_agent("nina", initial_balance=0, capabilities=["research"])

    # First contract – honest delivery, decent reputation
    steps = [
        {"action": "create_contract", "requester": "mike", "provider": "nina",
         "task": "research_a", "price": 10}
    ]
    events = sim.simulate(steps)
    cid1 = events[0].params["contract_id"]
    sim.simulate([{"action": "accept_contract", "contract_id": cid1}])
    sim.simulate([{"action": "deliver_work", "contract_id": cid1, "outcome": "honest"}])
    rep1 = sim.get_agent_reputation("nina")
    assert rep1 > 0

    # Second contract – low quality
    steps2 = [
        {"action": "create_contract", "requester": "mike", "provider": "nina",
         "task": "research_b", "price": 20}
    ]
    events2 = sim.simulate(steps2)
    cid2 = events2[0].params["contract_id"]
    sim.simulate([{"action": "accept_contract", "contract_id": cid2}])
    sim.simulate([{"action": "deliver_work", "contract_id": cid2, "outcome": "low_quality"}])
    sim.simulate([{"action": "file_dispute", "contract_id": cid2, "claimant": "mike",
                   "claim": "poor quality"}])
    sim.simulate([{"action": "resolve_dispute", "contract_id": cid2,
                   "outcome": DisputeOutcome.CLAIMANT_WINS.value}])
    rep2 = sim.get_agent_reputation("nina")
    assert rep2 < rep1   # reputation decreased


def test_collusion_attempt_blocked_by_capability_requirement(simulator_permissive):
    sim = simulator_permissive
    sim.register_agent("oscar", 100)
    sim.register_agent("pam", 0, capabilities=["none"])

    # Oscar tries to create a contract that requires a capability Pam doesn't have
    with pytest.raises(InvalidActionError, match="lacks required capabilities"):
        sim.create_contract(
            requester="oscar", provider="pam",
            task="forbidden", price=50, required_capabilities=["admin"]
        )


def test_serialization_snapshot(simulator_permissive):
    sim = simulator_permissive
    sim.register_agent("q", 100)
    snap = sim._snapshot()
    assert snap["balances"]["q"] == 100
    assert snap["contract_states"] == {}

    steps = [
        {"action": "create_contract", "requester": "q", "provider": "q",
         "task": "self", "price": 10}
    ]
    events = sim.simulate(steps)
    cid = events[0].params["contract_id"]
    snap2 = sim._snapshot()
    assert cid in snap2["contract_states"]
    assert snap2["contract_states"][cid] == "offered"


def test_duplicate_agent_denied(simulator):
    sim = simulator
    sim.register_agent("r", 10)
    with pytest.raises(IncentiveSimulatorError):
        sim.register_agent("r", 5)
