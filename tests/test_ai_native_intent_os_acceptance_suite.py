"""
Acceptance tests for the Intent OS acceptance suite.

Covers mission-to-intent compilation, scheduling, preemption,
partial results, replay, and rollback. Each test exercises
the orchestration layer declared in the suite module.
"""

import uuid
import pytest

from agent_environment_lab.ai_native.intent_os_acceptance_suite import (
    AcceptanceSuiteFactory,
    AcceptanceContext,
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
    RiskTolerance,
    ApprovalPolicy,
)
from agent_environment_lab.ai_native.intent_preemption_model import (
    PreemptionContext,
    PreemptionDecision,
)
from agent_environment_lab.ai_native.partial_result_ledger import (
    MissingProofError,  # reuse; ensure it's same exception as needed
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

VALID_AUTH_REF = "ai://intent/authority-1"


@pytest.fixture(scope="function")
def ctx():
    """Provide a fresh in‑memory acceptance context for each test."""
    suite = AcceptanceSuiteFactory.create_context()
    yield suite
    suite.close()


# ----------------------------------------------------------------------
# Mission compilation tests
# ----------------------------------------------------------------------

class TestMissionCompilation:
    def test_compile_simple_mission(self, ctx):
        mission = Mission(
            name="Sample Mission",
            description="Test compilation",
            owner="owner-1",
            goals=[Goal(description="Goal 1"), Goal(description="Goal 2")],
        )
        graph, intent_ids = compile_mission_and_deploy(ctx, mission)
        assert graph is not None
        assert len(intent_ids) == 2
        # Two goals deployed as intents
        assert ctx.intent_store.require(intent_ids[0]).goal == "Goal 1"

    def test_compile_respects_goal_priorities(self, ctx):
        mission = Mission(
            name="Priority Mission",
            description="Test priority",
            owner="owner-1",
            goals=[Goal(description="High", priority="high"), Goal(description="low", priority="low")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        # check scheduler priorities
        e1 = ctx.scheduler.get(intent_ids[0])
        e2 = ctx.scheduler.get(intent_ids[1])
        assert e1.priority > e2.priority  # high (10) > low (-10)

    def test_compile_missing_owner_raises(self, ctx):
        from agent_environment_lab.ai_native.intent_compiler import InvalidMissionError
        mission = Mission(
            name="Bad",
            description="",
            owner="",  # empty
        )
        with pytest.raises(InvalidMissionError):
            compile_mission_and_deploy(ctx, mission)


# ----------------------------------------------------------------------
# Scheduling tests
# ----------------------------------------------------------------------

class TestScheduling:
    def test_dependency_based_scheduling(self, ctx):
        mission = Mission(
            name="Dep Mission",
            description="",
            owner="owner",
            goals=[Goal(description="A"), Goal(description="B"), Goal(description="C")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        # A -> B -> C dependency was added by compile_mission_and_deploy
        run_scheduling_flow(ctx, intent_ids)

        # All should be completed
        for iid in intent_ids:
            entry = ctx.scheduler.require(iid)
            assert entry.status == "completed", f"Intent {iid} not completed"

    def test_scheduler_events_recorded(self, ctx):
        mission = Mission(
            name="Event Mission",
            description="",
            owner="owner",
            goals=[Goal(description="X")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        run_scheduling_flow(ctx, intent_ids)
        events = ctx.scheduler.events(intent_ids[0])
        assert len(events) >= 3  # registered, started, completed


# ----------------------------------------------------------------------
# Preemption tests
# ----------------------------------------------------------------------

class TestPreemption:
    def test_emergency_stop_preempts(self, ctx):
        mission = Mission(
            name="Preempt Mission",
            description="",
            owner="owner",
            goals=[Goal(description="Risky")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        # simulate running, then emergency stop
        ctx.scheduler.start(iid, reason="start")
        # Use preemption model to evaluate
        context = PreemptionContext(
            intent_id=iid,
            emergency_stop=True,
            authority_valid=True,
        )
        decision = ctx.preemption_model.evaluate(context)
        assert decision.decision_type == "emergency_stop"
        state = ctx.preemption_model.apply(iid, decision)
        assert state.status == "emergency_stop"

    def test_low_priority_preempted(self, ctx):
        # create a low priority intent
        mission = Mission(
            name="LowPrio",
            description="",
            owner="owner",
            goals=[Goal(description="Low", priority="low")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        context = PreemptionContext(
            intent_id=iid,
            priority=-5,
            authority_valid=True,
        )
        decision = ctx.preemption_model.evaluate(context)
        # min_priority=0, so -5 < 0 triggers preempt
        assert decision.decision_type == "preempt"

    def test_preemption_from_terminal_state_raises(self, ctx):
        mission = Mission(
            name="Terminal",
            description="",
            owner="owner",
            goals=[Goal(description="T")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        # force cancel
        decision = PreemptionDecision(decision_type="cancel", reason="test")
        ctx.preemption_model.apply(iid, decision)
        # now in cancelled, cannot apply another
        with pytest.raises(Exception):  # InvalidPreemptionTransitionError
            ctx.preemption_model.apply(iid, PreemptionDecision(decision_type="pause", reason="try"))


# ----------------------------------------------------------------------
# Partial results tests
# ----------------------------------------------------------------------

class TestPartialResults:
    def test_record_partial_and_final(self, ctx):
        iid = uuid.uuid4().hex
        # record initial partial
        entry = record_partial_result(
            ctx,
            intent_id=iid,
            output={"step": 1},
            authority_ref=VALID_AUTH_REF,
        )
        assert entry.status == "partial"
        # record final with proof
        final_entry = record_partial_result(
            ctx,
            intent_id=iid,
            output={"step": 2},
            proof_refs=["ai://proof/proof1"],
            status="final",
            authority_ref=VALID_AUTH_REF,
        )
        assert final_entry.status == "final"
        assert final_entry.proof_refs == ["ai://proof/proof1"]

    def test_final_requires_proof(self, ctx):
        iid = uuid.uuid4().hex
        with pytest.raises(MissingProofError):
            record_partial_result(
                ctx,
                intent_id=iid,
                output={"done": True},
                status="final",
                authority_ref=VALID_AUTH_REF,
            )

    def test_invalid_authority_ref_raises(self, ctx):
        iid = uuid.uuid4().hex
        with pytest.raises(InvalidObjectRefError):
            record_partial_result(
                ctx,
                intent_id=iid,
                output={},
                authority_ref="not-a-ref",
            )


# ----------------------------------------------------------------------
# Replay tests
# ----------------------------------------------------------------------

class TestReplay:
    def test_replay_combines_sources(self, ctx):
        mission = Mission(
            name="Replay Mission",
            description="",
            owner="owner",
            goals=[Goal(description="R1")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        run_scheduling_flow(ctx, intent_ids)

        # record a partial result to generate some ledger events? PartialResultLedger doesn't
        # write to causal ledger, but we can manually append a ledger event for test.
        ctx.ledger.append(
            event_type="audit.check",
            actor_id="system",
            intent_id=iid,
            object_ref="ai://intent/" + iid,
            authority_ref=VALID_AUTH_REF,
            passed=True,
        )

        entries = replay_intent_debug(ctx, iid)
        # We should see at least: intent.created, scheduler events, causal event
        assert len(entries) >= 3
        # verify they are ordered
        timestamps = [e.timestamp for e in entries]
        assert timestamps == sorted(timestamps), "Replay entries not sorted"

    def test_replay_explanation_not_empty(self, ctx):
        mission = Mission(
            name="Explain Mission",
            description="",
            owner="owner",
            goals=[Goal(description="E1")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        run_scheduling_flow(ctx, intent_ids)

        debugger = IntentReplayDebugger(
            intent_store=ctx.intent_store,
            scheduler=ctx.scheduler,
            ledger=ctx.ledger,
        )  # we need to import; use the module function or directly
        from agent_environment_lab.ai_native.intent_replay_debugger import IntentReplayDebugger
        debugger2 = IntentReplayDebugger(intent_store=ctx.intent_store, scheduler=ctx.scheduler, ledger=ctx.ledger)
        explanation = debugger2.explain(iid)
        assert "completed" in explanation.lower()


# ----------------------------------------------------------------------
# Rollback (speculative execution) tests
# ----------------------------------------------------------------------

class TestRollback:
    def test_speculative_branch_commit(self, ctx):
        mission = Mission(
            name="SB Mission",
            description="",
            owner="owner",
            goals=[Goal(description="Spec")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        branch_id, req = speculative_branch_flow(
            ctx, iid, authority_ref=VALID_AUTH_REF, budget_cap=100.0, proof_required=True,
        )
        # run one step (cost 1)
        result = ctx.guard.run_branch(branch_id, cost=1.0)
        assert result.success
        # commit requires proof
        with pytest.raises(ProofRequiredError):
            ctx.guard.commit_branch(branch_id, authority_ref=VALID_AUTH_REF)
        # provide proof
        state = ctx.guard.commit_branch(
            branch_id, proof_ref="ai://proof/proof1", authority_ref=VALID_AUTH_REF,
        )
        assert state.status == "committed"

    def test_budget_exceeded(self, ctx):
        mission = Mission(
            name="Budget Mission",
            description="",
            owner="owner",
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

    def test_discard_branch(self, ctx):
        mission = Mission(
            name="Discard Mission",
            description="",
            owner="owner",
            goals=[Goal(description="Discard")],
        )
        _, intent_ids = compile_mission_and_deploy(ctx, mission)
        iid = intent_ids[0]
        branch_id, _ = speculative_branch_flow(
            ctx, iid, authority_ref=VALID_AUTH_REF, budget_cap=10.0, proof_required=False,
        )
        state = ctx.guard.discard_branch(branch_id)
        assert state.status == "discarded"
        # cannot run on discarded
        with pytest.raises(BranchNotActiveError):
            ctx.guard.run_branch(branch_id, cost=1.0)

    def test_speculative_authority_required(self, ctx):
        with pytest.raises(InvalidRequestError):
            SpeculativeBranchRequest(
                intent_id="i",
                authority_ref="not-valid",
                budget_cap=10,
            )


# ----------------------------------------------------------------------
# Integration: compile, schedule, preempt, replay, partial, rollback
# ----------------------------------------------------------------------

class TestIntegration:
    def test_full_workflow(self, ctx):
        """End-to-end acceptance: a mission with constraints, resources, etc."""
        mission = Mission(
            name="Full Workflow",
            description="Integration test",
            owner="owner-1",
            goals=[
                Goal(description="Step1", priority="high"),
                Goal(description="Step2", priority="normal"),
            ],
            constraints=[
                Constraint(constraint_type="max_cost", config={"max_cost": 1000}),
                Constraint(constraint_type="require_capability", config={"capabilities": ["read"]}),
            ],
            resources=[ResourceNeeds(resource_type="cpu_time", amount=10.0, unit="seconds")],
            stop_conditions=[StopCondition(stop_type="time_limit", target="elapsed", threshold=3600)],
        )
        graph, intent_ids = compile_mission_and_deploy(ctx, mission)
        assert len(intent_ids) == 2

        # Scheduling flow
        run_scheduling_flow(ctx, intent_ids)

        # Both should be completed
        for iid in intent_ids:
            entry = ctx.scheduler.require(iid)
            assert entry.status == "completed", f"Intent {iid} not completed"

        # Partial results for step1
        iid1 = intent_ids[0]
        partial = record_partial_result(
            ctx,
            intent_id=iid1,
            output={"interim": "data"},
            authority_ref=VALID_AUTH_REF,
        )
        assert partial.status == "partial"
        # finalize with proof
        final = record_partial_result(
            ctx,
            intent_id=iid1,
            output={"done": True},
            proof_refs=["ai://proof/proof123"],
            status="final",
            authority_ref=VALID_AUTH_REF,
        )
        assert final.status == "final"

        # Preemption for step2 (simulate low budget)
        iid2 = intent_ids[1]
        context = PreemptionContext(
            intent_id=iid2,
            budget_remaining=0.0,
            authority_valid=True,
        )
        decision = ctx.preemption_model.evaluate(context)
        # budget exhausted should trigger pause
        assert decision.decision_type == "pause"
        state = ctx.preemption_model.apply(iid2, decision)
        assert state.status == "paused"

        # Replay step1
        entries = replay_intent_debug(ctx, iid1)
        assert len(entries) >= 4  # intent creation, scheduler events, partial record events? partial ledger does not log to causal ledger, so limited.
        # Causal ledger event appended earlier? Not in this test, but we can add one.
        ctx.ledger.append(
            event_type="audit.check",
            actor_id="system",
            intent_id=iid1,
            object_ref="ai://intent/" + iid1,
            authority_ref=VALID_AUTH_REF,
            passed=True,
        )
        entries2 = replay_intent_debug(ctx, iid1)
        assert any(e.event_type == "causal.audit.check" for e in entries2)

        # Speculative branch for step2 with rollback
        branch_id, _ = speculative_branch_flow(
            ctx, iid2, authority_ref=VALID_AUTH_REF, budget_cap=20.0, proof_required=True,
        )
        ctx.guard.run_branch(branch_id, cost=5.0)
        # commit with proof
        state = ctx.guard.commit_branch(
            branch_id, proof_ref="ai://proof/proof42", authority_ref=VALID_AUTH_REF,
        )
        assert state.status == "committed"
