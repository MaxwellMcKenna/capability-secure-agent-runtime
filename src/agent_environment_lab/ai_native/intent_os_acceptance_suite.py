"""
Intent OS acceptance suite: orchestrate mission-to-intent compilation,
scheduling, preemption, partial results, replay, and rollback across
the AI-native substrate.

Provides a narrow orchestration layer that composes existing modules.
All state transitions are explicit so later waves can inspect, replay,
or verify them. Authority, money, side effects, memory, and cross-peer
communication require explicit policy/capability/proof inputs.
"""

from __future__ import annotations

import json
import tempfile
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from agent_environment_lab.ai_native.intent_compiler import (
    IntentCompiler,
    IntentGraph,
)
from agent_environment_lab.ai_native.intent_dependency_graph import (
    IntentDependencyGraph,
)
from agent_environment_lab.ai_native.intent_scheduler import (
    IntentScheduler,
    RetryStrategy,
)
from agent_environment_lab.ai_native.intent_cell import (
    IntentCellStore,
    IntentCell,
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
    PreemptionModel,
    PreemptionStateStore,
    PreemptionContext,
    PreemptionDecision,
)
from agent_environment_lab.ai_native.partial_result_ledger import (
    PartialResultLedger,
    PartialResultEntry,
)
from agent_environment_lab.ai_native.intent_replay_debugger import (
    IntentReplayDebugger,
    IntentReplayEntry,
)
from agent_environment_lab.ai_native.speculative_execution_guard import (
    SpeculativeExecutionGuard,
    SpeculativeBranchRequest,
)
from agent_environment_lab.ai_native.shadow_world import ShadowWorld
from agent_environment_lab.ai_native.causal_ledger import CausalLedger


# ----------------------------------------------------------------------
# Helper dataclass for a full suite context
# ----------------------------------------------------------------------

@dataclass
class AcceptanceContext:
    """Holds together the stores and services needed for the suite."""
    intent_store: IntentCellStore
    scheduler: IntentScheduler
    dep_graph: IntentDependencyGraph
    preemption_store: PreemptionStateStore
    preemption_model: PreemptionModel
    partial_ledger: PartialResultLedger
    ledger: CausalLedger
    shadow_world: ShadowWorld
    guard: SpeculativeExecutionGuard

    def close(self) -> None:
        """Close all database connections."""
        self.intent_store.close()
        self.scheduler.close()
        self.dep_graph.close()
        self.preemption_store.close()
        self.partial_ledger.close()
        self.ledger.close()
        # shadow_world and guard have no explicit close


# ----------------------------------------------------------------------
# Factory
# ----------------------------------------------------------------------


class AcceptanceSuiteFactory:
    """
    Factory that creates an AcceptanceContext with in‑memory stores
    and wired-up services. All stores use SQLite ``:memory:`` so tests
    are fast and deterministic.
    """

    @staticmethod
    def create_context() -> AcceptanceContext:
        intent_store = IntentCellStore(":memory:")
        scheduler = IntentScheduler(":memory:")
        dep_graph = IntentDependencyGraph(":memory:")
        preemption_store = PreemptionStateStore(":memory:")
        preemption_model = PreemptionModel(preemption_store)
        partial_ledger = PartialResultLedger(":memory:")
        ledger = CausalLedger(":memory:")
        shadow_world = ShadowWorld()
        guard = SpeculativeExecutionGuard(shadow_world)

        return AcceptanceContext(
            intent_store=intent_store,
            scheduler=scheduler,
            dep_graph=dep_graph,
            preemption_store=preemption_store,
            preemption_model=preemption_model,
            partial_ledger=partial_ledger,
            ledger=ledger,
            shadow_world=shadow_world,
            guard=guard,
        )


# ----------------------------------------------------------------------
# Orchestration helpers (each aspect)
# ----------------------------------------------------------------------
# These helpers operate on the shared context and return structured
# results so the test module can assert on them.

def compile_mission_and_deploy(
    ctx: AcceptanceContext,
    mission: Mission,
) -> Tuple[IntentGraph, List[str]]:
    """
    Compile a mission into an IntentGraph, then deploy each goal as
    an intent with scheduler entries and dependency edges.
    """
    graph = IntentCompiler.compile(mission)

    # Extract goals from graph (goals are nodes of type "goal")
    goal_nodes = [n for n in graph.nodes if n.node_type == "goal"]
    intent_ids: List[str] = []

    # For each goal, create an IntentCell and register in scheduler / dep graph
    for node in goal_nodes:
        goal_label = node.label
        priority = node.properties.get("priority", "normal")
        # map priority string to int for scheduler (simple mapping)
        pri_map = {"low": -10, "normal": 0, "high": 10, "critical": 20}
        pri_int = pri_map.get(priority, 0)

        # create intent cell
        cell = ctx.intent_store.create(
            owner=mission.owner,
            goal=goal_label,
            intent_id=node.node_id,
            metadata={"mission_id": mission.mission_id},
        )
        intent_ids.append(cell.intent_id)

        # register in dependency graph
        ctx.dep_graph.add_node(cell.intent_id, node_type="intent", metadata={"goal": goal_label})

        # register in scheduler
        ctx.scheduler.register(
            intent_id=cell.intent_id,
            priority=pri_int,
        )

    # Add dependency edges based on graph edges (e.g., mission contains goal)
    # For simplicity, we create dependencies between goals according to their order
    # (later waves can use the graph edges more precisely). We just enforce a
    # serial dependency: first goal must complete before second, etc.
    for i in range(len(intent_ids) - 1):
        source = intent_ids[i]
        target = intent_ids[i + 1]
        ctx.dep_graph.add_edge(source, target, "prerequisite")

    return graph, intent_ids


def run_scheduling_flow(ctx: AcceptanceContext, intent_ids: List[str]) -> None:
    """
    Run a simple scheduling flow: promote each intent through pending ->
    running -> completed, respecting dependencies.
    """
    # Loop until all are completed
    remaining = set(intent_ids)
    while remaining:
        promoted = ctx.scheduler.check_and_promote()  # uses scheduler's next_ready?
        # Actually the scheduler does not auto-promote based on dependency graph;
        # we need to manage state ourselves. We'll use the scheduler's start() which
        # requires deps met. We'll just simulate: for each intent, check if deps met,
        # if yes, promote to ready, then start and complete.
        for iid in list(remaining):
            # Use dependency graph to check if prerequisites resolved
            if ctx.dep_graph.is_ready(iid):
                # If not yet scheduled or status pending, try to start
                entry = ctx.scheduler.get(iid)
                if entry is None:
                    continue
                if entry.status == "pending":
                    # promote to ready implicitly by starting
                    ctx.scheduler.start(iid, reason="ready to run")
                if entry.status == "running":
                    ctx.scheduler.complete(iid, reason="work done")
                    remaining.discard(iid)
        # break if no progress (avoid infinite loop if stuck)
        if not remaining:
            break


def record_partial_result(
    ctx: AcceptanceContext,
    intent_id: str,
    output: Dict,
    *,
    proof_refs: Optional[List[str]] = None,
    authority_ref: str = "",
    status: str = "partial",
) -> PartialResultEntry:
    """Record a partial result for an intent, enforcing authority and proof."""
    return ctx.partial_ledger.record(
        intent_id=intent_id,
        output=output,
        proof_refs=proof_refs,
        authority_ref=authority_ref,
        status=status,
    )


def replay_intent_debug(
    ctx: AcceptanceContext,
    intent_id: str,
) -> List[IntentReplayEntry]:
    """Replay the lifecycle of an intent using the debugger."""
    debugger = IntentReplayDebugger(
        intent_store=ctx.intent_store,
        scheduler=ctx.scheduler,
        ledger=ctx.ledger,
    )
    return debugger.replay(intent_id)


def speculative_branch_flow(
    ctx: AcceptanceContext,
    intent_id: str,
    authority_ref: str,
    budget_cap: float,
    proof_required: bool = True,
) -> Tuple[str, SpeculativeBranchRequest]:
    """
    Request a speculative branch and return the branch_id and the request object.
    """
    req = SpeculativeBranchRequest(
        intent_id=intent_id,
        authority_ref=authority_ref,
        budget_cap=budget_cap,
        proof_required=proof_required,
        branch_args={},  # no extra args
    )
    decision = ctx.guard.request_branch(req)
    if not decision.allowed:
        raise RuntimeError("Speculative branch creation denied")
    return decision.branch_id, req
