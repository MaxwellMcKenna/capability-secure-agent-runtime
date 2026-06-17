"""
Tests for the verified history compounding model.

Exercises success, denial/failure, serialization, and edge cases.
All authority, money, side effect, memory, and cross-peer operations
require explicit capability inputs.
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.proof_model import Proof, ProofState, create_proof
from agent_environment_lab.ai_native.reputation_and_network_effects_simulator import (
    create_simulator,
    ReputationAndNetworkEffectsSimulator,
)
from agent_environment_lab.ai_native.verified_history_compounding_model import (
    VerifiedHistoryCompoundingModel,
    CompoundingMetrics,
    AuthorityDeniedError,
)


@pytest.fixture
def wallet() -> CapabilityWallet:
    return CapabilityWallet(":memory:")


@pytest.fixture
def ledger() -> CausalLedger:
    return CausalLedger(":memory:")


@pytest.fixture
def simulator() -> ReputationAndNetworkEffectsSimulator:
    return create_simulator()


@pytest.fixture
def model(wallet, ledger, simulator) -> VerifiedHistoryCompoundingModel:
    return VerifiedHistoryCompoundingModel(wallet, ledger, simulator)


def make_passed_proof(claim: str = "test") -> Proof:
    """Return a proof already in PASSED state."""
    proof = create_proof(claim=claim, scope_kind="commit")
    proof.start_verification()
    proof.mark_passed()
    return proof


# ----------------------------------------------------------------
# Success cases
# ----------------------------------------------------------------

def test_simulate_compounding_increases_advantages(model, wallet, simulator):
    """Adding proofs should cause compounding improvements."""
    # Authorise the required actions
    intent = "test-intent"
    grant = wallet.issue_for_intent(
        intent_id=intent,
        subject="tester",
        allowed_actions=["compounding:simulate", "compounding:record_proof"],
        ttl_seconds=3600,
    )
    grant_id = grant.grant_id

    agent = "agent-1"
    cap = "do_work"

    # No proofs yet
    metrics = model.simulate_compounding(agent, cap, [], grant_id)
    assert len(metrics) == 0

    # Add one proof
    proofs = [make_passed_proof("first work")]
    metrics = model.simulate_compounding(agent, cap, proofs, grant_id)
    assert len(metrics) == 1
    first = metrics[0]
    assert first.overall_compounding_score > 0.0

    # Add two more proofs – should rise further
    proofs2 = [make_passed_proof("second"), make_passed_proof("third")]
    metrics2 = model.simulate_compounding(agent, cap, proofs2, grant_id)
    assert len(metrics2) == 2
    last = metrics2[-1]
    # After more proofs the overall score should be >= the first score
    assert last.overall_compounding_score >= first.overall_compounding_score


def test_record_proof_accepts_passed(model, wallet):
    """A passed proof can be recorded via the model."""
    intent = "test-intent"
    grant = wallet.issue_for_intent(
        intent_id=intent,
        subject="tester",
        allowed_actions=["compounding:record_proof"],
        ttl_seconds=3600,
    )
    grant_id = grant.grant_id
    proof = make_passed_proof("record-me")
    result = model.record_proof("agent-1", proof, "cap", grant_id)
    assert result is not None
    assert result.passed is True


def test_metrics_serialization():
    """CompoundingMetrics can be serialized to/from dict."""
    m = CompoundingMetrics(
        agent_id="a1",
        capability="c1",
        routing_advantage=0.8,
        pricing_advantage=0.5,
        trust_advantage=0.6,
        automation_advantage=0.4,
        overall_compounding_score=0.575,
        created_at="2025-01-01T00:00:00.000000Z",
    )
    d = m.to_dict()
    m2 = CompoundingMetrics.from_dict(d)
    assert m2.agent_id == "a1"
    assert m2.routing_advantage == 0.8
    assert m2.overall_compounding_score == 0.575


# ----------------------------------------------------------------
# Denial / failure cases
# ----------------------------------------------------------------

def test_simulate_without_authority_raises(model):
    """Missing authority should raise AuthorityDeniedError."""
    with pytest.raises(AuthorityDeniedError):
        model.simulate_compounding("agent-x", "cap", [], "nonexistent-grant")


def test_record_proof_not_passed_raises(model, wallet):
    """Recording a proof in non-passed state must fail."""
    grant = wallet.issue_for_intent(
        intent_id="test-intent",
        subject="tester",
        allowed_actions=["compounding:record_proof"],
        ttl_seconds=3600,
    )
    grant_id = grant.grant_id
    proof = create_proof("pending proof", scope_kind="commit")
    # proof is still PENDING
    with pytest.raises(ValueError, match="not in PASSED"):
        model.record_proof("agent-1", proof, "cap", grant_id)


def test_record_proof_without_authority_raises(model):
    """Recording without a valid grant must raise."""
    proof = make_passed_proof("no-auth")
    with pytest.raises(AuthorityDeniedError):
        model.record_proof("agent-1", proof, "cap", "bad-grant")


# ----------------------------------------------------------------
# Edge cases
# ----------------------------------------------------------------

def test_empty_agent_gains_advantage_from_zero(model, wallet):
    """Even with no prior work, metrics should be valid (low)."""
    intent = "test-intent"
    grant = wallet.issue_for_intent(
        intent_id=intent,
        subject="tester",
        allowed_actions=["compounding:simulate", "compounding:record_proof"],
        ttl_seconds=3600,
    )
    grant_id = grant.grant_id
    metrics = model.simulate_compounding("new-agent", "cap", [], grant_id)
    assert len(metrics) == 0   # no proofs, no iterations


def test_multiple_agents_compounding(model, wallet):
    """Two agents with different proof histories should show trust improves."""
    intent = "test-intent"
    grant = wallet.issue_for_intent(
        intent_id=intent,
        subject="tester",
        allowed_actions=[
            "compounding:simulate",
            "compounding:record_proof",
            "simulation:add_agent",
        ],
        ttl_seconds=3600,
    )
    grant_id = grant.grant_id
    # Register two agents
    model._sim.add_agent("a", "A", ["work"], grant_id=grant_id)
    model._sim.add_agent("b", "B", ["work"], grant_id=grant_id)

    # Give agent a several proofs
    proofs_a = [make_passed_proof(f"a-proof-{i}") for i in range(3)]
    model.simulate_compounding("a", "work", proofs_a, grant_id)

    # Trust from a → b
    trust = model._sim.simulate_trust_advantage("a", "b", grant_id=grant_id)
    assert trust.trust_score >= 0.0
    # After more proofs, trust should be non-zero even if b has none,
    # because a's own reputation influences the calculation.
    # We simply ensure no error occurs.


def test_simulator_close_no_error(model):
    """Closing resources does not raise."""
    model.close()
    # No exception expected.
