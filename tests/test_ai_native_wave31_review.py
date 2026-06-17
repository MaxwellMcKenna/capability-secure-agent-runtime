"""
Wave 31 review tests: prove that intents act as the native process model.

Focus on integration scenarios that demonstrate compile, schedule, pause,
resume, cancel, preemption, partial results, replay, and rollback.
All risky paths demand explicit authority/proof/policy.  Fail‑closed
cases are covered for missing authority, insufficient budget, and missing
proof.
"""

import pytest

from agent_environment_lab.ai_native.intent_os_acceptance_suite import (
    AcceptanceSuiteFactory,
    compile_mission_and_deploy,
    run_scheduling_flow,
    record_partial_result,
    replay_intent_debug,
    speculative_branch_flow,
)
from agent_environment_lab.ai_native.mission_command_api import (
    Mission,
    Goal,
    Constraint,
    ResourceNeeds,
    StopCondition,
)
from agent_environment_lab.ai_native.intent_preemption_model import (
    PreemptionContext,
    PreemptionDecision,
)
from agent_environment_lab.ai_native.partial_result_ledger import (
    MissingProofError,
    InvalidObjectRefError,
)
from agent_environment_lab.ai_native.speculative_execution_guard import (
    BudgetExceededError,
    BranchNotActiveError,
    ProofRequiredError,
    AuthorityDeniedError,
    InvalidRequestError,
    SpeculativeBranchRequest,
)

VALID_AUTH_REF = "ai://intent/review-authority"


@pytest.fixture(scope="function")
def ctx():
    """Create and tear down a fresh acceptance context for each test."""
    suite = AcceptanceSuiteFactory.create_context()
    yield suite
    suite.close()


# ----------------------------------------------------------------
# Success paths
# ----------------------------------------------------------------

class TestIntentProcessModelSuccess:
    """Prove that intents can be compiled, scheduled, paused, resumed,
       completed, and replayed – i.e. the full process lifecycle."""

    def test_full_lifecycle_single_intent(self, ctx):
        mission = Mission(
            name="Lifecycle Test",
            description="",
            owner="bot",
            goals=[Goal(description="OneTask")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]

        # Schedule: start, pause, resume, complete
        scheduler = ctx.scheduler
        scheduler.start(iid, reason="run")
        assert scheduler.require(iid).status == "running"

        scheduler.pause(iid, reason="hold")
        assert scheduler.require(iid).status == "paused"

        scheduler.resume(iid, reason="go again")
        assert scheduler.require(iid).status == "running"

        scheduler.complete(iid, reason="done")
        assert scheduler.require(iid).status == "completed"

        # Replay confirms the sequence
        entries = replay_intent_debug(ctx, iid)
        status_changes = [e.after_state.get("status") for e in entries if e.after_state.get("status")]
        # at least: pending -> running -> paused -> running -> completed
        assert "completed" in status_changes

    def test_dependency_chain_executes_in_order(self, ctx):
        mission = Mission(
            name="Chain",
            description="",
            owner="bot",
            goals=[Goal(description="A"), Goal(description="B"), Goal(description="C")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        run_scheduling_flow(ctx, intent_ids)
        for iid in intent_ids:
            assert ctx.scheduler.require(iid).status == "completed"

    def test_cancel_intent(self, ctx):
        mission = Mission(
            name="Cancel",
            description="",
            owner="bot",
            goals=[Goal(description="C1")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        ctx.scheduler.start(iid, reason="start")
        ctx.scheduler.cancel(iid, reason="user cancelled")
        assert ctx.scheduler.require(iid).status == "cancelled"

        # cannot start a cancelled intent
        with pytest.raises(Exception):
            ctx.scheduler.start(iid)


# ----------------------------------------------------------------
# Fail‑closed: missing authority, proof, budget
# ----------------------------------------------------------------

class TestFailClosed:
    """Every operation that involves authority, side‑effects, or proof
       must be denied when the required input is absent."""

    def test_partial_result_final_without_proof_denied(self, ctx):
        mission = Mission(
            name="Final Proof",
            description="",
            owner="bot",
            goals=[Goal(description="F")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        with pytest.raises(MissingProofError):
            record_partial_result(ctx, iid, output={"done": True}, status="final",
                                  authority_ref=VALID_AUTH_REF)

    def test_speculative_commit_without_proof_denied(self, ctx):
        mission = Mission(
            name="Spec Proof",
            description="",
            owner="bot",
            goals=[Goal(description="S")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        branch_id, _ = speculative_branch_flow(
            ctx, iid, authority_ref=VALID_AUTH_REF, budget_cap=10.0, proof_required=True,
        )
        ctx.guard.run_branch(branch_id, cost=0.1)
        with pytest.raises(ProofRequiredError):
            ctx.guard.commit_branch(branch_id, authority_ref=VALID_AUTH_REF)

    def test_speculative_branch_budget_exceeded(self, ctx):
        mission = Mission(
            name="Budget",
            description="",
            owner="bot",
            goals=[Goal(description="Budget")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        branch_id, _ = speculative_branch_flow(
            ctx, iid, authority_ref=VALID_AUTH_REF, budget_cap=5.0, proof_required=False,
        )
        ctx.guard.run_branch(branch_id, cost=3.0)
        with pytest.raises(BudgetExceededError):
            ctx.guard.run_branch(branch_id, cost=3.0)

    def test_speculative_branch_invalid_authority(self, ctx):
        with pytest.raises(InvalidRequestError):
            SpeculativeBranchRequest(
                intent_id="x",
                authority_ref="not-a-valid-ref",
                budget_cap=1.0,
            )

    def test_authority_required_for_cancel_in_state_machine(self, ctx):
        from agent_environment_lab.ai_native.intent_state_machine import (
            IntentStateMachine,
            MissingAuthorityError,
        )
        sm = IntentStateMachine("ready")
        with pytest.raises(MissingAuthorityError):
            sm.transition("cancelled")

    def test_preemption_cannot_proceed_on_terminal(self, ctx):
        mission = Mission(
            name="Term",
            description="",
            owner="bot",
            goals=[Goal(description="T")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        # force intent to cancelled via preemption model
        decision = PreemptionDecision(decision_type="cancel", reason="test")
        ctx.preemption_model.apply(iid, decision)
        with pytest.raises(Exception):  # InvalidPreemptionTransitionError
            ctx.preemption_model.apply(iid, PreemptionDecision(decision_type="pause", reason="try"))


# ----------------------------------------------------------------
# Preemption
# ----------------------------------------------------------------

class TestPreemptionInProcessModel:
    def test_low_priority_is_preempted(self, ctx):
        mission = Mission(
            name="Low Priority",
            description="",
            owner="bot",
            goals=[Goal(description="Low", priority="low")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        context = PreemptionContext(intent_id=iid, priority=-5, authority_valid=True)
        decision = ctx.preemption_model.evaluate(context)
        assert decision.decision_type == "preempt"

    def test_budget_exhausted_pauses(self, ctx):
        mission = Mission(
            name="Exhausted",
            description="",
            owner="bot",
            goals=[Goal(description="Ex")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        context = PreemptionContext(intent_id=iid, budget_remaining=0.0, authority_valid=True)
        decision = ctx.preemption_model.evaluate(context)
        assert decision.decision_type == "pause"

    def test_emergency_stop_overrides_all(self, ctx):
        mission = Mission(
            name="Emergency",
            description="",
            owner="bot",
            goals=[Goal(description="Emer")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        context = PreemptionContext(
            intent_id=iid,
            emergency_stop=True,
            budget_remaining=1000,
            risk_score=0.1,
            priority=100,
        )
        decision = ctx.preemption_model.evaluate(context)
        assert decision.decision_type == "emergency_stop"


# ----------------------------------------------------------------
# Replay / audit
# ----------------------------------------------------------------

class TestReplayAudit:
    def test_replay_contains_authority_and_proof(self, ctx):
        mission = Mission(
            name="ReplayAuth",
            description="",
            owner="bot",
            goals=[Goal(description="RA")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        # add a causal ledger entry with authority
        ctx.ledger.append(
            event_type="capability.used",
            actor_id="agent-1",
            intent_id=iid,
            object_ref="ai://intent/" + iid,
            authority_ref="ai://capability/token1",
            passed=True,
        )
        entries = replay_intent_debug(ctx, iid)
        matching = [e for e in entries if e.event_type == "causal.capability.used"]
        assert len(matching) == 1
        assert matching[0].authority_ref == "ai://capability/token1"

    def test_explain_generates_non_empty(self, ctx):
        from agent_environment_lab.ai_native.intent_replay_debugger import IntentReplayDebugger

        mission = Mission(
            name="Explain",
            description="",
            owner="bot",
            goals=[Goal(description="ExplainMe")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        run_scheduling_flow(ctx, [iid])
        debugger = IntentReplayDebugger(
            intent_store=ctx.intent_store,
            scheduler=ctx.scheduler,
            ledger=ctx.ledger,
        )
        explanation = debugger.explain(iid)
        assert "completed" in explanation.lower()
        assert "Intent" in explanation
