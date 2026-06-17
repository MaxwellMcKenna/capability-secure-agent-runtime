import pytest
import json
from pathlib import Path

from agent_environment_lab.ai_native.closed_loop_self_improvement_simulation import (
    ClosedLoopSimulation,
    ClosedLoopConfig,
    ImprovementCycleInput,
    ImprovementCycleResult,
    ImprovementCycleState,
)
from agent_environment_lab.ai_native.self_improvement_sandbox import SelfImprovementSandbox
from agent_environment_lab.ai_native.self_improvement_governance import SelfImprovementGovernance
from agent_environment_lab.ai_native.instrument_promotion import InstrumentPromotionPipeline
from agent_environment_lab.ai_native.instrument_rollback import InstrumentRollback, DefaultInstrumentEvaluator
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec
from agent_environment_lab.ai_native.verifier_attestation import VerifierAttestationStore
from agent_environment_lab.ai_native.instrument import InstrumentRegistry
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.instrument_evolution import InstrumentVariant


# ---------------------------------------------------------------------------
# Fixtures / Helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def basic_registry():
    return InstrumentRegistry()

@pytest.fixture
def governance():
    return SelfImprovementGovernance(":memory:")

@pytest.fixture
def verifier_mesh(tmp_path):
    vm = VerifierMesh(":memory:")
    # register a passing verifier
    vm.register(VerifierSpec(
        verifier_id="pass-check",
        name="Always passes",
        verifier_type="static_check",
        check_data="true",
    ))
    # register a failing verifier
    vm.register(VerifierSpec(
        verifier_id="fail-check",
        name="Always fails",
        verifier_type="static_check",
        check_data="",   # empty → fails
    ))
    return vm

@pytest.fixture
def attestation_store():
    return VerifierAttestationStore(":memory:")

@pytest.fixture
def sandbox():
    return SelfImprovementSandbox()

@pytest.fixture
def promotion_pipeline(basic_registry, verifier_mesh):
    ledger = CausalLedger(":memory:")
    return InstrumentPromotionPipeline(registry=basic_registry, verifier_mesh=verifier_mesh, ledger=ledger)

@pytest.fixture
def rollback_engine(basic_registry):
    return InstrumentRollback(registry=basic_registry, db_path=":memory:", evaluator=DefaultInstrumentEvaluator())

@pytest.fixture
def default_config(governance, verifier_mesh, attestation_store, sandbox, promotion_pipeline, rollback_engine):
    return ClosedLoopConfig(
        governance=governance,
        verifier_mesh=verifier_mesh,
        promotion_pipeline=promotion_pipeline,
        rollback_engine=rollback_engine,
        sandbox=sandbox,
        attestation_store=attestation_store,
    )

@pytest.fixture
def valid_input():
    return ImprovementCycleInput(
        outcome={"score": 0.9, "previous_score": 0.8},
        candidate_script_content="print('improved')",
        candidate_script_path="/tmp/candidate.py",
        name="test-improvement",
        description="test candidate",
        authority_ref="ai://principal/test-agent",
        required_capabilities=["test.cap"],
        verifier_id="pass-check",
        regression_verifier_ids=[],
    )


# ---------------------------------------------------------------------------
# Success: full cycle without regression
# ---------------------------------------------------------------------------

def test_full_cycle_success_no_regression(default_config, valid_input):
    sim = ClosedLoopSimulation(default_config)
    result = sim.run_cycle(valid_input)
    assert result.state == ImprovementCycleState.COMPLETED
    step_names = [s.step_name for s in result.steps]
    assert "observe_outcome" in step_names
    assert "generate_candidate" in step_names
    assert "verify_proof" in step_names
    assert "promote_instrument" in step_names
    # since score 0.9 >= previous_score 0.8 → no regression → complete
    assert "complete" in step_names
    assert "initiate_rollback" not in step_names


# ---------------------------------------------------------------------------
# Success: full cycle with regression and rollback
# ---------------------------------------------------------------------------

def test_full_cycle_success_with_rollback(default_config):
    input = ImprovementCycleInput(
        outcome={"score": 0.7, "previous_score": 0.85},
        candidate_script_content="print('regressed')",
        candidate_script_path="/tmp/candidate_reg.py",
        name="regression-case",
        description="",
        authority_ref="ai://principal/test-agent",
        verifier_id="pass-check",
    )
    sim = ClosedLoopSimulation(default_config)
    result = sim.run_cycle(input)
    assert result.state == ImprovementCycleState.COMPLETED
    steps = result.steps
    # regression should trigger rollback
    rollback_steps = [s for s in steps if s.step_name == "initiate_rollback"]
    assert len(rollback_steps) == 1
    # after rollback, complete
    complete_steps = [s for s in steps if s.step_name == "rollback_complete"]
    assert len(complete_steps) == 1


# ---------------------------------------------------------------------------
# Denial: governance blocks promotion
# ---------------------------------------------------------------------------

def test_governance_denies_promotion(governance, default_config, valid_input):
    # Override policy to require human_approval for instrument_promotion
    from agent_environment_lab.ai_native.self_improvement_governance import ChangeType, RiskLevel, ApprovalRequirement
    governance.set_policy(
        change_type=ChangeType.INSTRUMENT_PROMOTION.value,
        risk_level=RiskLevel.CRITICAL.value,
        approval_requirement=ApprovalRequirement.HUMAN_APPROVAL.value,
        description="blocked for test",
    )
    # Re-create config with modified governance
    config = default_config
    # governance is the same object, so fine

    sim = ClosedLoopSimulation(config)
    result = sim.run_cycle(valid_input)
    assert result.state == ImprovementCycleState.FAILED
    errors = [s.error for s in result.steps if s.error]
    assert any("governance denied promotion" in e for e in errors)


# ---------------------------------------------------------------------------
# Denial: verifier fails → proof step fails, cycle fails
# ---------------------------------------------------------------------------

def test_verifier_failure(default_config, valid_input):
    # use failing verifier
    input = valid_input
    input.verifier_id = "fail-check"
    sim = ClosedLoopSimulation(default_config)
    result = sim.run_cycle(input)
    assert result.state == ImprovementCycleState.FAILED
    errors = [s.error for s in result.steps if s.error]
    assert any("verifier did not pass" in e for e in errors)


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------

def test_result_serialization(default_config, valid_input):
    sim = ClosedLoopSimulation(default_config)
    result = sim.run_cycle(valid_input)
    data = result.to_dict()
    reconstructed = ImprovementCycleResult.from_dict(data)
    assert reconstructed.cycle_id == result.cycle_id
    assert reconstructed.state == result.state
    assert len(reconstructed.steps) == len(result.steps)
    for orig_step, new_step in zip(result.steps, reconstructed.steps):
        assert orig_step.step_name == new_step.step_name
        assert orig_step.from_state == new_step.from_state
        assert orig_step.to_state == new_step.to_state
        assert orig_step.success == new_step.success
        assert orig_step.details == new_step.details
        assert orig_step.error == new_step.error


# ---------------------------------------------------------------------------
# Edge case: missing authority ref → governance raises error
# ---------------------------------------------------------------------------

def test_missing_authority_ref(default_config, valid_input):
    valid_input.authority_ref = ""  # empty
    sim = ClosedLoopSimulation(default_config)
    result = sim.run_cycle(valid_input)
    # governance.evaluate_change will raise AuthorityRequiredError because authority_ref empty
    assert result.state == ImprovementCycleState.FAILED
    errors = [s.error for s in result.steps if s.error]
    # The error may come from candidate step (sandbox proposal check) or promotion step
    # Since candidate step first, it will fail there
    assert any("denied" in e or "reason" in e for e in errors)


# ---------------------------------------------------------------------------
# Edge case: empty verifier id → proof step raises, cycle fails
# ---------------------------------------------------------------------------

def test_missing_verifier_id(default_config, valid_input):
    valid_input.verifier_id = ""
    sim = ClosedLoopSimulation(default_config)
    result = sim.run_cycle(valid_input)
    assert result.state == ImprovementCycleState.FAILED
    errors = [s.error for s in result.steps if s.error]
    assert any("verifier_id is required" in e for e in errors)
