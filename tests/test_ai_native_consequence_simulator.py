"""
Tests for consequence simulator (AI-native DS-343).
"""

import os
import tempfile
import pytest
from datetime import datetime, timezone, timedelta

from agent_environment_lab.ai_native.consequence_simulator import (
    ConsequenceSimulator,
    ConsequenceSimulationResult,
    SideEffectPrediction,
    CostPrediction,
    PrivacyMovementPrediction,
    ProofNeedPrediction,
    RollbackOption,
    FailureMode,
    MissingRequiredInputError,
)

from agent_environment_lab.ai_native.capability_wallet import CapabilityWallet, WalletGrant
from agent_environment_lab.ai_native.side_effect_gateway import (
    SideEffectGateway,
    SideEffectRequest,
    SideEffectResult,
)
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.cost_model import CostModel


# ---- fixtures ----------------------------------------------------------------

@pytest.fixture
def wallet_path():
    """Create a temporary CapabilityWallet."""
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    wallet = CapabilityWallet(db_path=path)
    yield wallet
    wallet.close()
    try:
        os.unlink(path)
    except Exception:
        pass


@pytest.fixture
def side_effect_gateway():
    """A simple side-effect gateway that always allows."""
    class AlwaysAllowGateway(SideEffectGateway):
        def __init__(self):
            pass

        def check(self, request: SideEffectRequest) -> SideEffectResult:
            return SideEffectResult(
                allowed=True,
                reason="Always allowed in test",
                action_type=request.action_type,
                target=request.target,
            )

        def execute(self, request: SideEffectRequest) -> SideEffectResult:
            return self.check(request)

    return AlwaysAllowGateway()


@pytest.fixture
def verifier_mesh():
    """An in-memory verifier mesh with one always-pass verifier."""
    mesh = VerifierMesh(db_path=":memory:")
    spec = VerifierSpec(
        verifier_id="test-verifier",
        name="Test Verifier",
        verifier_type="static_check",
        check_data="true",
    )
    mesh.register(spec)
    yield mesh
    mesh.close()


@pytest.fixture
def causal_ledger():
    """In-memory causal ledger."""
    ledger = CausalLedger(db_path=":memory:")
    yield ledger
    ledger.close()


@pytest.fixture
def active_grant(wallet_path: CapabilityWallet):
    """Create an active grant for testing."""
    grant = wallet_path.issue_for_intent(
        intent_id="intent-1",
        subject="test-subject",
        allowed_actions=["*"],
        ttl_seconds=3600,
    )
    return grant.grant_id


# ---- unit tests ---------------------------------------------------------------


class TestConsequenceSimulator:
    """Tests for ConsequenceSimulator.simulate()."""

    def test_success_full_stack(
        self, wallet_path, active_grant, side_effect_gateway,
        verifier_mesh, causal_ledger
    ):
        sim = ConsequenceSimulator(
            wallet=wallet_path,
            side_effect_gateway=side_effect_gateway,
            verifier_mesh=verifier_mesh,
            causal_ledger=causal_ledger,
        )
        result = sim.simulate(
            intent_id="intent-1",
            action_type="command.execute",
            target="echo hello",
            requester="agent-1",
            grant_id=active_grant,
            required_verifiers=["test-verifier"],
            cost_parameters={"compute_seconds": 0.1, "cpu_units": 1.0},
            risk_parameters={"reversibility": 0.1},
        )
        assert result is not None
        assert result.overall_allowed is True
        assert result.authority_allowed is True
        assert len(result.side_effects) > 0
        assert result.costs.total_cost > 0.0
        assert result.privacy.sensitivity == "low"
        assert result.proof_needs.expected_pass_rate == 1.0
        assert result.proof_needs.missing_verifier_count == 0
        assert result.overall_risk_score < 0.5
        assert any(opt.feasibility == "high" for opt in result.rollback_options)
        assert len(result.failure_modes) >= 1

    def test_denied_authority(self, wallet_path):
        sim = ConsequenceSimulator(wallet=wallet_path)
        # No active grant, will be denied
        result = sim.simulate(
            intent_id="intent-1",
            action_type="command.execute",
            target="echo hello",
            requester="agent-1",
            grant_id="nonexistent",
        )
        assert result.overall_allowed is False
        assert result.authority_allowed is False
        assert "not found" in result.authority_reason
        # failure modes should include authority
        assert any("authority denied" in fm.description.lower() for fm in result.failure_modes)

    def test_missing_required_input(self, wallet_path):
        sim = ConsequenceSimulator(wallet=wallet_path)
        with pytest.raises(MissingRequiredInputError):
            sim.simulate(
                intent_id="",
                action_type="",
                target="",
                requester="",
                grant_id="",
            )

    def test_serialization_roundtrip(self, wallet_path, active_grant):
        sim = ConsequenceSimulator(wallet=wallet_path)
        result = sim.simulate(
            intent_id="intent-1",
            action_type="command.execute",
            target="echo hello",
            requester="agent-1",
            grant_id=active_grant,
        )
        d = result.to_dict()
        restored = ConsequenceSimulationResult.from_dict(d)
        assert restored.overall_allowed == result.overall_allowed
        assert restored.authority_allowed == result.authority_allowed
        assert restored.overall_risk_score == result.overall_risk_score
        assert len(restored.side_effects) == len(result.side_effects)
        assert restored.costs.total_cost == result.costs.total_cost
        assert restored.privacy.sensitivity == result.privacy.sensitivity
        assert restored.proof_needs.expected_pass_rate == result.proof_needs.expected_pass_rate

    def test_edge_case_no_optional_modules(self, wallet_path, active_grant):
        sim = ConsequenceSimulator(wallet=wallet_path)
        result = sim.simulate(
            intent_id="intent-1",
            action_type="command.execute",
            target="echo hello",
            requester="agent-1",
            grant_id=active_grant,
        )
        assert result.side_effects[0].description.startswith("No side-effect gateway")
        assert result.costs.total_cost == 0.0
        assert result.proof_needs.expected_pass_rate == 1.0
        assert result.rollback_options[0].feasibility == "high"

    def test_risk_threshold_exceeded(self, wallet_path, active_grant):
        sim = ConsequenceSimulator(wallet=wallet_path)
        result = sim.simulate(
            intent_id="intent-1",
            action_type="command.delete",
            target="important_secret",
            requester="agent-1",
            grant_id=active_grant,
            risk_parameters={
                "reversibility": 0.9,
                "external_side_effects": 0.8,
                "money_at_risk": 0.5,
                "sensitive_data": 1.0,
            },
        )
        assert result.overall_risk_score >= 0.7
        assert result.overall_allowed is False  # because risk exceeds default 0.7

    def test_proof_needs_unknown_verifier(self, wallet_path, active_grant, verifier_mesh):
        sim = ConsequenceSimulator(
            wallet=wallet_path,
            verifier_mesh=verifier_mesh,
        )
        result = sim.simulate(
            intent_id="intent-1",
            action_type="command.execute",
            target="echo hello",
            requester="agent-1",
            grant_id=active_grant,
            required_verifiers=["unknown-verifier"],
        )
        assert result.proof_needs.missing_verifier_count == 1
        assert result.proof_needs.expected_pass_rate == 0.0
        assert result.overall_allowed is False

    def test_side_effect_denied(self, wallet_path, active_grant, side_effect_gateway):
        # create a gateway that denies
        class DenyGateway(SideEffectGateway):
            def __init__(self):
                pass
            def check(self, request):
                return SideEffectResult(allowed=False, reason="blocked", action_type=request.action_type, target=request.target)
            def execute(self, request):
                return self.check(request)

        sim = ConsequenceSimulator(
            wallet=wallet_path,
            side_effect_gateway=DenyGateway(),
        )
        result = sim.simulate(
            intent_id="intent-1",
            action_type="command.execute",
            target="echo hello",
            requester="agent-1",
            grant_id=active_grant,
        )
        denied = [s for s in result.side_effects if "denied" in s.description.lower()]
        assert len(denied) > 0
        assert any("blocked" in s.description for s in denied)

    def test_records_simulation_event(self, wallet_path, active_grant, causal_ledger):
        sim = ConsequenceSimulator(
            wallet=wallet_path,
            causal_ledger=causal_ledger,
        )
        sim.simulate(
            intent_id="intent-1",
            action_type="command.execute",
            target="echo hello",
            requester="agent-1",
            grant_id=active_grant,
        )
        events = causal_ledger.replay()
        sim_events = [e for e in events if e.event_type == "consequence_simulation"]
        assert len(sim_events) == 1
        assert sim_events[0].passed is True
