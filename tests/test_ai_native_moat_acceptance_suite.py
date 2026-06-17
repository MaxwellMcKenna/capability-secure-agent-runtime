"""
Tests for the moat acceptance suite.

Covers:
- All checks passing with valid grant
- Authority denial for each check
- Edge cases when optional components are missing
- Deterministic repeatability
"""

from __future__ import annotations

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.moat_acceptance_suite import (
    MoatAcceptanceSuite,
    CheckResult,
    AuthorityDeniedError,
    create_moat_acceptance_suite,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def suite() -> MoatAcceptanceSuite:
    return create_moat_acceptance_suite()


@pytest.fixture
def wallet(suite: MoatAcceptanceSuite) -> CapabilityWallet:
    return suite._wallet


@pytest.fixture
def valid_grant(wallet: CapabilityWallet) -> str:
    """Issue a grant that allows all moat acceptance actions."""
    actions = [
        "moat_metrics:compute",
        "compounding:simulate",
        "compounding:record_proof",
        "conformance:register",
        "conformance:record",
        "conformance:compute",
        "stickiness:compute",
        "flywheel:register_agent",
        "flywheel:create_work_pack",
        "flywheel:assign_work_pack",
        "flywheel:execute_work_pack",
        "flywheel:run_cycle",
        "replication_risk:evaluate",
        "platform_neutrality:compute",
        "criteria:add",
        "criteria:evaluate",
        "simulation:add_agent",
        "simulation:record_work",
    ]
    grant = wallet.issue_for_intent(
        intent_id="moat-suite",
        subject="tester",
        allowed_actions=actions,
        ttl_seconds=3600,
    )
    return grant.grant_id


# ---------------------------------------------------------------------------
# Success: all checks pass with valid grant
# ---------------------------------------------------------------------------

def test_all_checks_pass(suite: MoatAcceptanceSuite, valid_grant: str):
    results = suite.run_all(valid_grant)
    for r in results:
        assert r.passed, f"{r.check_name} failed: {r.error}"
    assert len(results) == 8


# ---------------------------------------------------------------------------
# Denial: each check fails with insufficient grant
# ---------------------------------------------------------------------------

def test_denied_moat_metrics(suite: MoatAcceptanceSuite, wallet: CapabilityWallet):
    g = wallet.issue_for_intent("t", "s", ["other"])
    result = suite.check_moat_metrics(g.grant_id)
    assert not result.passed
    assert "denied" in result.error.lower()

def test_denied_compounding(suite: MoatAcceptanceSuite, wallet: CapabilityWallet):
    g = wallet.issue_for_intent("t", "s", ["other"])
    result = suite.check_compounding(g.grant_id)
    assert not result.passed
    assert "denied" in result.error.lower()

def test_denied_conformance(suite: MoatAcceptanceSuite, wallet: CapabilityWallet):
    g = wallet.issue_for_intent("t", "s", ["other"])
    result = suite.check_conformance_network_effects(g.grant_id)
    assert not result.passed
    assert "denied" in result.error.lower()

def test_denied_stickiness(suite: MoatAcceptanceSuite, wallet: CapabilityWallet):
    g = wallet.issue_for_intent("t", "s", ["other"])
    result = suite.check_stickiness(g.grant_id)
    assert not result.passed
    assert "denied" in result.error.lower()

def test_denied_flywheel(suite: MoatAcceptanceSuite, wallet: CapabilityWallet):
    g = wallet.issue_for_intent("t", "s", ["other"])
    result = suite.check_flywheel(g.grant_id)
    assert not result.passed
    assert "denied" in result.error.lower()

def test_denied_replication_risk(suite: MoatAcceptanceSuite, wallet: CapabilityWallet):
    g = wallet.issue_for_intent("t", "s", ["other"])
    result = suite.check_replication_risk(g.grant_id)
    assert not result.passed
    assert "denied" in result.error.lower()

def test_denied_neutrality(suite: MoatAcceptanceSuite, wallet: CapabilityWallet):
    g = wallet.issue_for_intent("t", "s", ["other"])
    result = suite.check_neutrality(g.grant_id)
    assert not result.passed
    assert "denied" in result.error.lower()

def test_denied_kill_criteria(suite: MoatAcceptanceSuite, wallet: CapabilityWallet):
    g = wallet.issue_for_intent("t", "s", ["other"])
    result = suite.check_kill_criteria(g.grant_id)
    assert not result.passed
    assert "denied" in result.error.lower()


# ---------------------------------------------------------------------------
# Edge cases: missing optional components
# ---------------------------------------------------------------------------

def _build_suite_without_component(skip_field: str) -> MoatAcceptanceSuite:
    """Build a suite with one optional component set to None."""
    kw = {
        "wallet": CapabilityWallet(":memory:"),
        "ledger": CausalLedger(":memory:"),
        "reputation_ledger": ReputationLedger(":memory:"),
        "reputation_graph": ReputationGraph(":memory:"),
        "peer_registry": PeerRegistry(":memory:"),
        "verifier_mesh": VerifierMesh(":memory:"),
        "agent_market": AgentMarket(":memory:"),
        "market_clearing": MarketClearingEngine(AgentMarket(":memory:"), ReputationLedger(":memory:")),
        "mesh_router": MeshRouter(PeerRegistry(":memory:"), ReputationLedger(":memory:"), AgentMarket(":memory:")),
    }
    # Populate all optional fields as None
    for field_name in [
        "moat_dashboard", "compounding_model", "conformance_sim",
        "stickiness_model", "flywheel_sim", "replication_risk_model",
        "neutrality_scorecard", "kill_criteria_tracker",
    ]:
        if field_name != skip_field:
            kw[field_name] = None
        else:
            # Keep the one from factory (but we will override later)
            pass
    suite = MoatAcceptanceSuite(**kw)
    # Set the specific field to None
    setattr(suite, f"_{skip_field}", None)
    return suite


@pytest.mark.parametrize("missing", [
    "moat_dashboard",
    "compounding_model",
    "conformance_sim",
    "stickiness_model",
    "flywheel_sim",
    "replication_risk_model",
    "neutrality_scorecard",
    "kill_criteria_tracker",
])
def test_skip_missing_component(missing: str):
    suite = _build_suite_without_component(missing)
    # Issue a valid grant for this suite's wallet
    wallet = suite._wallet
    grant = wallet.issue_for_intent("int", "sub", ["moat_metrics:compute", "compounding:simulate",
                                                   "conformance:register", "stickiness:compute",
                                                   "flywheel:run_cycle", "replication_risk:evaluate",
                                                   "platform_neutrality:compute", "criteria:add"])
    # Run all checks; they should all pass because missing ones return True
    results = suite.run_all(grant.grant_id)
    for r in results:
        assert r.passed, f"{r.check_name} should have passed (skipped)"


# ---------------------------------------------------------------------------
# Deterministic and serialization
# ---------------------------------------------------------------------------

def test_repeatability(suite: MoatAcceptanceSuite, valid_grant: str):
    results1 = suite.run_all(valid_grant)
    results2 = suite.run_all(valid_grant)
    for r1, r2 in zip(results1, results2):
        assert r1.passed == r2.passed
        assert r1.error == r2.error
        assert r1.evidence == r2.evidence
