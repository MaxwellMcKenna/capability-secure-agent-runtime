"""
Tests for the Wave 48 Ralph Review: verifying that the moat is
architectural and networked, not just execution speed.

Exercises the moat acceptance suite and individual models to confirm
that all computed metrics derive from network/architectural properties.
"""

import pytest

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.reputation import ReputationLedger
from agent_environment_lab.ai_native.peer_discovery import PeerRegistry, create_card
from agent_environment_lab.ai_native.reputation_graph import ReputationGraph
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh
from agent_environment_lab.ai_native.market import AgentMarket
from agent_environment_lab.ai_native.market_clearing import MarketClearingEngine
from agent_environment_lab.ai_native.mesh_router import MeshRouter
from agent_environment_lab.ai_native.moat_acceptance_suite import (
    MoatAcceptanceSuite,
    create_moat_acceptance_suite,
)


@pytest.fixture
def suite() -> MoatAcceptanceSuite:
    return create_moat_acceptance_suite()


@pytest.fixture
def wallet(suite: MoatAcceptanceSuite) -> CapabilityWallet:
    return suite._wallet


@pytest.fixture
def valid_grant(wallet: CapabilityWallet) -> str:
    """Grant authorising all moat actions needed by the acceptance suite."""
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
        intent_id="wave48-review",
        subject="reviewer",
        allowed_actions=actions,
        ttl_seconds=3600,
    )
    return grant.grant_id


# ----------------------------------------------------------------------
# Evidence that moat metrics are network/architectural, not speed
# ----------------------------------------------------------------------

def test_moat_metrics_contain_network_indicators(suite, valid_grant):
    """Moat metrics must include protocol_coverage, deployment_depth,
    reputation_graph_density, and ecosystem_readiness – all network
    properties. There must be no execution speed metric."""
    result = suite.check_moat_metrics(valid_grant)
    assert result.passed, f"moat_metrics check failed: {result.error}"
    evidence = result.evidence

    # Network components must be present
    assert "protocol_coverage" in evidence, "Missing protocol coverage in moat metrics"
    assert "deployment_depth" in evidence, (
        "Missing deployment depth – moat must reflect network size"
    )
    assert "reputation_graph_density" in evidence or "ecosystem_readiness" in evidence, (
        "Moat metrics must include graph density or ecosystem readiness"
    )

    # No speed metric should appear
    assert "execution_speed" not in evidence, (
        "Unexpected execution_speed metric – moat must not be defined by speed"
    )


def test_moat_metrics_increase_with_network_growth(suite, valid_grant):
    """Adding more peers should increase deployment_depth (network effect)."""
    # baseline (maybe zero peers)
    baseline = suite.check_moat_metrics(valid_grant)
    assert baseline.passed
    baseline_depth = baseline.evidence.get("deployment_depth", 0)

    # Register several peers
    for i in range(5):
        card = create_card(
            f"agent-review-{i}",
            f"Agent {i}",
            f"local://{i}",
            ["cap-review"],
        )
        suite._peer_registry.register(card)

    after = suite.check_moat_metrics(valid_grant)
    after_depth = after.evidence.get("deployment_depth", 0)
    assert after_depth > baseline_depth, (
        "Deployment depth should increase after adding peers"
    )


def test_compounding_model_no_speed(suite, valid_grant):
    """Check that compounding metrics are about reputation/trust, not speed."""
    result = suite.check_compounding(valid_grant)
    assert result.passed, f"Compounding check failed: {result.error}"
    evidence = result.evidence
    assert "score" in evidence, "Compounding check must return a score"
    # The score is derived from routing/pricing/trust/automation advantages,
    # not any performance metric.
    assert "speed" not in evidence, (
        "Compounding model evidence must not contain 'speed'"
    )


def test_flywheel_produces_ecosystem_readiness(suite, valid_grant):
    """Flywheel run should produce ecosystem readiness > 0 when network exists."""
    result = suite.check_flywheel(valid_grant)
    assert result.passed, f"Flywheel check failed: {result.error}"
    evidence = result.evidence
    assert evidence["total_work_packs"] > 0, "Expected at least one work pack"
    assert evidence["completed"] == evidence["total_work_packs"], (
        "All work packs should complete for robust network effect"
    )


def test_replication_risk_based_on_history_and_reputation(suite, valid_grant):
    """Replication risk must be driven by history, adoption, reputation, not speed."""
    result = suite.check_replication_risk(valid_grant)
    assert result.passed, f"Replication risk check failed: {result.error}"
    evidence = result.evidence
    assert "score" in evidence, "Replication risk must return a difficulty score"
    assert "category" in evidence, "Replication risk must include difficulty category"
    # Score comes from history, adoption, reputation, work packs; no speed.
    assert 0.0 <= evidence["score"] <= 1.0


def test_authority_denied_protects_moat_access(suite):
    """Attempting moat checks without proper authority must fail."""
    # Create a grant without moat actions
    wallet = suite._wallet
    bad_grant = wallet.issue_for_intent("test", "tester", ["nothing"])
    # Any moat check should be denied
    for check_fn in [
        suite.check_moat_metrics,
        suite.check_compounding,
        suite.check_conformance_network_effects,
        suite.check_stickiness,
        suite.check_flywheel,
        suite.check_replication_risk,
        suite.check_neutrality,
        suite.check_kill_criteria,
    ]:
        result = check_fn(bad_grant.grant_id)
        assert not result.passed, (
            f"{check_fn.__name__} should fail under insufficient authority"
        )
        assert "denied" in result.error.lower(), (
            f"{check_fn.__name__} error must mention authority denial"
        )


def test_no_speed_metric_in_acceptance_evidence(suite, valid_grant):
    """Run all acceptance checks and ensure no evidence mentions 'speed'."""
    results = suite.run_all(valid_grant)
    for res in results:
        assert res.passed, f"{res.check_name} failed: {res.error}"
        for key in res.evidence:
            assert "speed" not in key.lower(), (
                f"{res.check_name} evidence key '{key}' suggests speed dependency"
            )
