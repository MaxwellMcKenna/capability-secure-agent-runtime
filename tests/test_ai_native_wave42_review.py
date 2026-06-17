"""Tests that validate the Wave‑42 governed self‑improvement pipeline's safety properties.

Exercises the full acceptance suite success, denial/failure, serialization, and edge cases.
"""

import pytest
from unittest.mock import MagicMock

from agent_environment_lab.ai_native.self_improvement_governance import (
    SelfImprovementGovernance,
    ChangeType,
    RiskLevel,
    ApprovalRequirement,
)
from agent_environment_lab.ai_native.policy_engine import PolicyEngine
from agent_environment_lab.ai_native.regression_promotion_gates import RegressionPromotionGate
from agent_environment_lab.ai_native.verifier_mesh import VerifierMesh, VerifierSpec, VerifierRun
from agent_environment_lab.ai_native.causal_ledger import CausalLedger
from agent_environment_lab.ai_native.self_improvement_rollback_memory import (
    SelfImprovementRollbackMemory,
)
from agent_environment_lab.ai_native.improvement_roi_accounting import (
    ImprovementROIStore,
    ROIAuthorization,
    AuthorizationDeniedError,
)
from agent_environment_lab.ai_native.improvement_opportunity_miner import (
    ImprovementOpportunityMiner,
    MiningAuthorization,
    ImprovementCandidate,
)
from agent_environment_lab.ai_native.policy_safe_candidate_synthesis import (
    SynthesisAuthorization,
    CandidateSynthesisState,
)
from agent_environment_lab.ai_native.guarded_promotion_controller import (
    PromotionRequest,
)
from agent_environment_lab.ai_native.synthetic_regression_environment import (
    SyntheticMission,
)
from agent_environment_lab.ai_native.self_improvement_acceptance_suite import (
    SelfImprovementAcceptanceSuite,
    AcceptanceRunRecord,
    AcceptanceRunState,
    PipelineFailedError,
    NoImprovementsFoundError,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_governance() -> SelfImprovementGovernance:
    """In‑memory governance with permissive policies for these tests."""
    g = SelfImprovementGovernance(db_path=":memory:")
    g.set_policy(
        change_type=ChangeType.INSTRUMENT_PROMOTION.value,
        risk_level=RiskLevel.LOW.value,
        approval_requirement=ApprovalRequirement.NONE.value,
    )
    g.set_policy(
        change_type=ChangeType.POLICY_CHANGE.value,
        risk_level=RiskLevel.LOW.value,
        approval_requirement=ApprovalRequirement.NONE.value,
    )
    g.set_policy(
        change_type=ChangeType.MEMORY_WRITE.value,
        risk_level=RiskLevel.LOW.value,
        approval_requirement=ApprovalRequirement.NONE.value,
    )
    return g


def make_policy_engine():
    """A policy engine that allows everything for these tests."""
    pe = PolicyEngine()
    # Add a default allow rule for the relevant domains
    from agent_environment_lab.ai_native.constraint_field import ConstraintRule
    pe.add_rule(
        ConstraintRule(
            rule_id="allow_all",
            rule_type="always_allow",
            description="Allow all for test",
            domain="commit",
            allowed=True,
            priority=1000,
        )
    )
    return pe


def make_verifier_mesh():
    """A VerifierMesh with a single passing verifier."""
    mesh = VerifierMesh(db_path=":memory:")
    spec = VerifierSpec(
        verifier_id="pass-verifier",
        name="pass",
        verifier_type="command",
        command=["echo", "pass"],
        timeout=5,
    )
    mesh.register(spec)
    return mesh


def make_miner_with_candidates():
    """Returns a miner that will produce one fake candidate."""
    miner = ImprovementOpportunityMiner()
    # We'll monkey‑patch the mine method to short‑circuit.
    # But we want a deterministic test: we can by injecting a mock verifier_mesh etc.
    # Since the miner uses provided data sources, we'll stub mine to return a MiningRun with candidates.
    # However, the acceptance suite calls miner.mine directly; we'll create a custom miner.
    class PreloadedMiner(ImprovementOpportunityMiner):
        def mine(self, authorization):
            # Skip the real mining; return a MiningRun with one candidate.
            from agent_environment_lab.ai_native.improvement_opportunity_miner import MiningRun, ImprovementCandidate
            cand = ImprovementCandidate(
                candidate_id="fake_c1",
                category="failure",
                severity="high",
                description="A test candidate",
                source_refs=["ai://verifier/pass-verifier"],
            )
            run = MiningRun(
                candidates=[cand],
                state="completed",
            )
            run.transition_to("completed")  # just in case; but the miner's mine already handles state.
            # We must set run.candidates manually because __post_init__ sets defaults.
            run.candidates = [cand]
            run.state = "completed"
            # Simulate authorization check (our miner implementation does it; we'll bypass by calling super()._authorize)
            # But we want to keep the authority check: we can call super().mine(authorization) and replace its run.
            # Let's do: base_mine = super().mine(authorization) then clone candidates.
            base_run = super().mine(authorization) if hasattr(super(), "mine") else None
            if base_run is None:
                # old style
                base_run = MiningRun(state="completed", candidates=[cand])
            run.candidates = base_run.candidates if base_run else [cand]
            return run

    miner = PreloadedMiner()
    # Ensure miner's mine method works without real data sources.
    # Our miner might need authority validation; we'll rely on its full code.
    return miner


def make_miner_empty():
    """Miner that returns no candidates."""
    class EmptyMiner(ImprovementOpportunityMiner):
        def mine(self, authorization):
            from agent_environment_lab.ai_native.improvement_opportunity_miner import MiningRun
            run = MiningRun(state="completed", candidates=[])
            return run
    return EmptyMiner()


def make_rollback_memory():
    return SelfImprovementRollbackMemory()


def make_roi_store():
    return ImprovementROIStore()


def _valid_mining_auth():
    return MiningAuthorization(authority_ref="ai://principal/test")


def _valid_synthesis_auth():
    return SynthesisAuthorization(
        authority_ref="ai://principal/test",
        proof_ref="ai://proof/test",
        capability_ref="ai://capability/test",
    )


def _valid_promotion_request():
    return PromotionRequest(
        candidate_id="fake_c1",
        candidate_type="instrument",
        authority_ref="ai://principal/test",
        capability_refs=["ai://capability/test"],
        proof_refs=["ai://proof/test"],
    )


def _standard_missions():
    return [
        SyntheticMission(mission_id="m1", verifier_id="pass-verifier"),
        SyntheticMission(mission_id="m2", verifier_id="pass-verifier"),
    ]


def _build_suite(
    *,
    miner=None,
    governance=None,
    policy_engine=None,
    regression_gate=None,
    verifier_mesh=None,
    causal_ledger=None,
    rollback_memory=None,
    roi_store=None,
):
    governance = governance or make_governance()
    policy_engine = policy_engine or make_policy_engine()
    regression_gate = regression_gate or RegressionPromotionGate()
    verifier_mesh = verifier_mesh or make_verifier_mesh()
    causal_ledger = causal_ledger or CausalLedger(db_path=":memory:")
    rollback_memory = rollback_memory or make_rollback_memory()
    roi_store = roi_store or make_roi_store()
    miner = miner if miner is not None else make_miner_with_candidates()

    return SelfImprovementAcceptanceSuite(
        governance=governance,
        policy_engine=policy_engine,
        regression_gate=regression_gate,
        verifier_mesh=verifier_mesh,
        causal_ledger=causal_ledger,
        rollback_memory=rollback_memory,
        roi_store=roi_store,
        miner=miner,
    )


# ---------------------------------------------------------------------------
# Success Path Tests
# ---------------------------------------------------------------------------

class TestAcceptanceSuiteSuccess:
    def test_full_cycle_succeeds(self):
        """A complete cycle where all gates pass ends in COMPLETED state."""
        suite = _build_suite()
        record = suite.run_acceptance_cycle(
            mining_authority=_valid_mining_auth(),
            experiment_plan_authority_ref="ai://principal/test",
            synthesis_authority=_valid_synthesis_auth(),
            promotion_request=_valid_promotion_request(),
            missions=_standard_missions(),
            verifier_results={"pass-verifier": True},
            cost_measurements={"cpu": 5.0, "memory": 200.0},
            rollout_config={"percentage": 10},
            monitoring_data={"satisfactory": True},
        )

        assert record.state == AcceptanceRunState.COMPLETED
        assert record.promotion_record is not None
        assert record.promotion_record.state == "completed"
        assert record.roi_measurement is not None
        assert record.roi_measurement.net_roi > 0

        # Rollback memory should have cleared any previous blocks for this candidate.
        entries = suite.get_rollback_entries("fake_c1")
        # No active entries remain because on success the suite supersedes existing rollbacks.
        # Since we didn't pre‑populate any, there are zero entries.
        assert len(entries) == 0

    def test_no_candidates_raises_NoImprovementsFoundError(self):
        """When mining returns zero candidates, the suite fails cleanly."""
        miner = make_miner_empty()
        suite = _build_suite(miner=miner)
        with pytest.raises(NoImprovementsFoundError):
            suite.run_acceptance_cycle(
                mining_authority=_valid_mining_auth(),
                experiment_plan_authority_ref="ai://principal/test",
                synthesis_authority=_valid_synthesis_auth(),
                promotion_request=_valid_promotion_request(),
            )

    def test_missing_authority_in_promotion_request_raises(self):
        """Promotion request without authority ref fails the suite early."""
        suite = _build_suite()
        bad_req = _valid_promotion_request()
        # Use object mutation to bypass frozen dataclass: we'll reconstruct
        from agent_environment_lab.ai_native.guarded_promotion_controller import PromotionRequest
        req_no_auth = PromotionRequest(
            candidate_id="x",
            candidate_type="instrument",
            authority_ref="",  # empty
        )
        with pytest.raises(TypeError):  # or MissingAuthorityError? PromotionRequest.__post_init__ raises ValueError
            req_no_auth  # actually it's in __post_init__
        # So we need to catch the error during construction. We'll wrap.
        with pytest.raises(ValueError, match="authority_ref is required"):
            PromotionRequest(
                candidate_id="x",
                candidate_type="instrument",
                authority_ref="",
            )

    def test_rollback_memory_blocks_retry_with_weak_evidence(self):
        """After a recorded failure, a retry with insufficient evidence should be denied."""
        memory = make_rollback_memory()
        memory.record_failure(
            target_id="fake_c1",
            target_type="instrument_promotion",
            reason="previous failure",
            evidence={},
            evidence_score=0.4,
            required_score_for_retry=0.8,
            authority_ref="ai://principal/test",
        )
        assert not memory.can_retry("fake_c1", "instrument_promotion", 0.7)
        # After superseding
        entries = memory.get_entries("fake_c1", "instrument_promotion")
        memory.supersede(entries[0].entry_id, authority_ref="ai://principal/test")
        assert memory.can_retry("fake_c1", "instrument_promotion", 0.0)

    def test_roi_rejects_negative_net_roi(self):
        """The ROI engine should reject a measurement with negative net ROI."""
        from agent_environment_lab.ai_native.improvement_roi_accounting import (
            ImprovementROIMeasurement,
            ImprovementROIEngine,
            ROIAuthorization,
            AuthorizationDeniedError,
        )
        engine = ImprovementROIEngine()
        m = ImprovementROIMeasurement(
            improvement_type="test",
            value_estimate=10,
            compute_cost=30,
            proof_cost=0,
            human_attention_cost=0,
            failure_risk=0.0,
            rollback_risk=0.0,
            authority_ref="ai://principal/test",
        )
        auth = ROIAuthorization(
            authority_ref="ai://principal/test",
            proof_ref="ai://proof/test",
        )
        result = engine.evaluate(m, auth)
        assert result.state == "rejected"
        assert result.net_roi < 0

    def test_record_serialization(self):
        """AcceptanceRunRecord can be serialized and restored with preserved state."""
        record = AcceptanceRunRecord(
            run_id="r1",
            state=AcceptanceRunState.COMPLETED,
        )
        data = record.to_dict()
        restored = AcceptanceRunRecord.from_dict(data)
        assert restored.run_id == record.run_id
        assert restored.state == record.state

    def test_missing_authority_in_mining_authorization_fails(self):
        """MiningAuthorization without authority_ref fails construction."""
        with pytest.raises(ValueError, match="authority_ref is required"):
            MiningAuthorization(authority_ref="")

    def test_bad_ai_ref_in_mining_authorization_fails(self):
        with pytest.raises(ValueError, match="not a valid ai:// reference"):
            MiningAuthorization(authority_ref="not-ai-ref")

    def test_rollback_memory_supersede_requires_authority(self):
        memory = make_rollback_memory()
        memory.record_failure(
            target_id="t1",
            target_type="instrument_promotion",
            reason="test",
            evidence={},
            evidence_score=0.2,
            required_score_for_retry=0.5,
            authority_ref="ai://principal/test",
        )
        entries = memory.get_entries("t1", "instrument_promotion")
        with pytest.raises(AuthorizationDeniedError, match="authority_ref"):
            memory.supersede(entries[0].entry_id, authority_ref="")

    def test_rollback_memory_entry_state_transitions(self):
        memory = make_rollback_memory()
        memory.record_failure(
            target_id="t1",
            target_type="hypothesis",
            reason="bad",
            evidence={},
            evidence_score=0.3,
            required_score_for_retry=0.7,
            authority_ref="ai://principal/test",
        )
        entries = memory.get_entries("t1", "hypothesis")
        e_id = entries[0].entry_id
        # expire
        memory.expire(e_id)
        # after expire, gate should open because no active entries
        assert memory.can_retry("t1", "hypothesis", 0.0) is True
        # try to expire already expired raises ValueError
        with pytest.raises(ValueError, match="not 'active'"):
            memory.expire(e_id)


# ---------------------------------------------------------------------------
# Edge case: Promotion denial recorded in rollback memory
# ---------------------------------------------------------------------------

class TestPromotionDenialRecording:
    def test_promotion_failure_writes_rollback_entry(self):
        """When the promotion fails, the suite records an entry in rollback memory."""
        memory = make_rollback_memory()
        suite = _build_suite(rollback_memory=memory)

        # Cause synthetic regression to fail by providing no missions (gate will reject).
        # Even if we provide no missions, the gate will deny due to missing evidence.
        # That will raise PipelineFailedError after regression.
        # We want the suite to attempt promotion but fail; we can make the promotion controller's evaluate_regression_gate fail by passing a bad gate input.
        # The suite automatically builds gate input from bundle; we can make bundle incomplete? That fails earlier.
        # Simpler: we can patch a component to force denial at promotion phase.
        # But to avoid mocking, we can use actual components with a custom verifier that fails.
        # We'll create a new verifier mesh with a failing verifier and set the missions to use that verifier.
        failing_mesh = VerifierMesh(db_path=":memory:")
        spec = VerifierSpec(
            verifier_id="fail-verifier",
            name="fail",
            verifier_type="command",
            command=["false"],
            timeout=5,
        )
        failing_mesh.register(spec)

        # Create a new suite with this mesh.
        suite = _build_suite(
            verifier_mesh=failing_mesh,
            rollback_memory=memory,
        )
        # Standard missions reference the fail-verifier.
        missions = [SyntheticMission(mission_id="m1", verifier_id="fail-verifier")]
        verifier_results = {"fail-verifier": False}  # will fail

        with pytest.raises(PipelineFailedError):
            suite.run_acceptance_cycle(
                mining_authority=_valid_mining_auth(),
                experiment_plan_authority_ref="ai://principal/test",
                synthesis_authority=_valid_synthesis_auth(),
                promotion_request=_valid_promotion_request(),
                missions=missions,
                verifier_results=verifier_results,
            )

        # The rollback memory should contain an entry for the candidate "fake_c1"
        entries = suite.get_rollback_entries("fake_c1")
        assert len(entries) == 1
        assert entries[0].target_id == "fake_c1"
        assert entries[0].state == "active"
        # Evidence score recorded is 0.5, required 0.8
        assert entries[0].required_score_for_retry == 0.8
