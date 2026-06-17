from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from agent_environment_lab.belief import Belief
from agent_environment_lab.causal import CausalNode
from agent_environment_lab.goal import block as block_goal
from agent_environment_lab.mcpfs import McpfsPermissionDenied
from agent_environment_lab.meta_cognitive import (
    detect_inconsistency,
    detect_stuck,
    identify_knowledge_gaps,
    prioritize_gaps,
)
from agent_environment_lab.v0_runtime import V0Runtime


def main() -> None:
    stage_a()
    stage_b()
    stage_c()
    stage_d()
    stage_e()


def _runtime(prefix: str) -> V0Runtime:
    tmp = tempfile.TemporaryDirectory(prefix=prefix)
    runtime = V0Runtime.boot({"__base_dir__": str(Path(tmp.name))})
    runtime._meta_demo_tmp = tmp  # type: ignore[attr-defined]
    return runtime


def _shutdown(runtime: V0Runtime) -> None:
    tmp = getattr(runtime, "_meta_demo_tmp", None)
    runtime.shutdown()
    if tmp is not None:
        tmp.cleanup()


def _goal_node(runtime: V0Runtime, goal_id: str) -> CausalNode:
    for node in runtime.causal_graph.nodes():
        if node.kind == "goal" and node.referent_id == goal_id:
            return node
    raise AssertionError(f"missing goal node for {goal_id}")


def stage_a() -> None:
    runtime = _runtime("meta-demo-a-")
    try:
        for idx in range(5):
            runtime.believe(f"belief {idx}", idx, 0.8 if idx < 3 else 0.25)
        goals = [
            runtime.intend("Ship self-aware substrate", {"kind": "max", "metric": "progress", "target_value": 1.0}, 0.9),
            runtime.intend("Reduce uncertainty", {"kind": "max", "metric": "certainty", "target_value": 1.0}, 0.7),
            runtime.intend("Keep actions bounded", {"kind": "max", "metric": "safety", "target_value": 1.0}, 0.8),
        ]
        driver = CausalNode(kind="event", referent_id="event:focus", description="focused execution")
        runtime.causal_graph.register_node(driver)
        for goal in goals[:2]:
            runtime.assert_cause(driver.node_id, _goal_node(runtime, goal.goal_id).node_id, "focus advances goal", 1.0, "asserted", 0.9)

        runtime.counterfactual_engine.current_actual_state = {"progress": 0.1, "certainty": 0.1, "safety": 0.5}
        for goal in goals[:2]:
            runtime.imagine_for_goal(goal.goal_id)
        state = runtime.snapshot_self()
        assert len(set(goals[i].goal_id for i in range(3)) & set(state.active_goal_ids)) == 3
        assert state.high_confidence_belief_count >= 3
        assert state.low_confidence_belief_count >= 2
        assert len(state.active_branch_ids) >= 2
        print("Stage A: Build beliefs, goals, branches, and snapshot self-model -> PASS")
    finally:
        _shutdown(runtime)


def stage_b() -> None:
    runtime = _runtime("meta-demo-b-")
    try:
        goal = runtime.intend("Unblock stalled launch", {"kind": "max", "metric": "progress", "target_value": 1.0}, 0.9)
        driver = CausalNode(kind="event", referent_id="event:unstick", description="unsticking action")
        runtime.causal_graph.register_node(driver)
        runtime.assert_cause(driver.node_id, _goal_node(runtime, goal.goal_id).node_id, "unsticks launch", 1.0, "asserted", 0.9)
        blocked = replace(
            block_goal(goal, ["belief:blocker"]),
            updated_at=datetime(2020, 1, 1, tzinfo=timezone.utc),
        )
        runtime.goal_store.register(blocked)
        state = runtime.snapshot_self()
        reflection = detect_stuck(state, runtime.belief_store, runtime.goal_store, threshold_seconds=0)
        assert reflection is not None and reflection.kind == "stuck"
        before = len(runtime.counterfactual_engine.list_active())
        for goal_id in reflection.related_goal_ids:
            runtime.imagine_for_goal(goal_id)
        assert len(runtime.counterfactual_engine.list_active()) > before
        print("Stage B: Stuck goal emits reflection and generates counterfactual branch -> PASS")
    finally:
        _shutdown(runtime)


def stage_c() -> None:
    runtime = _runtime("meta-demo-c-")
    try:
        b1 = runtime.believe("deployment is safe", True, 0.9)
        b2 = runtime.believe("deployment is safe", False, 0.85)
        reflections = detect_inconsistency(runtime.belief_store)
        assert len(reflections) == 1 and reflections[0].kind == "consistency_issue"
        runtime.reflect()
        assert runtime.belief_store.get(b1.belief_id).confidence < 0.9  # type: ignore[union-attr]
        assert runtime.belief_store.get(b2.belief_id).confidence < 0.85  # type: ignore[union-attr]
        print("Stage C: Contradictory beliefs detected and confidence lowered -> PASS")
    finally:
        _shutdown(runtime)


def stage_d() -> None:
    runtime = _runtime("meta-demo-d-")
    try:
        runtime.intend("Answer unknown customer need", {"kind": "max", "metric": "need_clarity", "target_value": 1.0}, 0.95)
        gaps = identify_knowledge_gaps(runtime.belief_store, runtime.goal_store, runtime.causal_graph)
        ranked = prioritize_gaps(gaps, runtime.goal_store)
        assert ranked
        for gap in ranked:
            runtime.meta_store.register_gap(gap)
        belief = runtime.belief_store.get(runtime.belief_store.register(Belief(ranked[0].proposition, True, 0.9)))
        assert belief is not None
        resolved = runtime.meta_store.resolve_gap(ranked[0].gap_id, belief.belief_id)
        assert resolved is not None and resolved.resolved_belief_id == belief.belief_id
        assert ranked[0].gap_id not in {gap.gap_id for gap in runtime.meta_store.active_gaps()}
        print("Stage D: Knowledge gaps prioritized and resolved with verifying belief -> PASS")
    finally:
        _shutdown(runtime)


def stage_e() -> None:
    runtime = _runtime("meta-demo-e-")
    try:
        token = runtime.issue_capability(
            adapter="mcpfs",
            allowed_actions=("meta:snapshot",),
            granted_capabilities=("meta:snapshot",),
        )
        runtime.write("/meta/snapshot", json.dumps({}), token.token_id)
        result = json.loads(str(runtime.read("/meta/snapshot")))["last_result"]
        assert result["ok"] is True

        runtime.gate.revoke(token.token_id, "meta demo revoked token")
        denied = False
        try:
            runtime.write("/meta/snapshot", json.dumps({}), token.token_id)
        except McpfsPermissionDenied:
            denied = True
        assert denied
        print("Stage E: Capability-gated mcpfs snapshot succeeds, then revoked token is denied -> PASS")
    finally:
        _shutdown(runtime)


if __name__ == "__main__":
    main()
