from __future__ import annotations

import json
import tempfile
from pathlib import Path

from agent_environment_lab.causal import CausalNode
from agent_environment_lab.counterfactual import Intervention, top_alternatives
from agent_environment_lab.mcpfs import McpfsPermissionDenied
from agent_environment_lab.v0_runtime import V0Runtime


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="counterfactual-demo-") as tmp:
        runtime = V0Runtime.boot({"__base_dir__": str(Path(tmp))})
        try:
            nodes, goals = stage_a(runtime)
            generated = stage_b(runtime, nodes, goals)
            stage_c(runtime, nodes, generated)
            stage_d(runtime, generated)
            stage_e(runtime, nodes)
        finally:
            runtime.shutdown()


def stage_a(runtime: V0Runtime) -> tuple[dict[str, CausalNode], dict[str, str]]:
    ship_goal = runtime.intend("Ship useful release", {"kind": "max", "metric": "progress", "target_value": 1.0})
    quality_goal = runtime.intend("Keep quality high", {"kind": "max", "metric": "quality", "target_value": 1.0})
    nodes = {
        "focus": CausalNode(kind="event", referent_id="event:focus", description="engineering focus"),
        "implementation": CausalNode(kind="event", referent_id="event:implementation", description="implementation progress"),
        "ship_goal": CausalNode(kind="goal", referent_id=ship_goal.goal_id, description="ship goal"),
        "quality_goal": CausalNode(kind="goal", referent_id=quality_goal.goal_id, description="quality goal"),
    }
    for node in nodes.values():
        runtime.causal_graph.register_node(node)
    runtime.assert_cause(nodes["focus"].node_id, nodes["implementation"].node_id, "focus drives implementation", 0.8, "asserted", 0.9)
    runtime.assert_cause(nodes["implementation"].node_id, nodes["ship_goal"].node_id, "implementation enables shipping", 0.9, "asserted", 0.9)
    runtime.assert_cause(nodes["implementation"].node_id, nodes["quality_goal"].node_id, "implementation quality carries through", 0.7, "asserted", 0.8)

    branch = runtime.imagine(
        [Intervention(target_node_id=nodes["focus"].node_id, new_value=1.4, rationale="increase focus")],
        {"progress": 0.2, "quality": 0.3},
    )
    assert nodes["implementation"].node_id in branch.causal_predictions
    assert nodes["ship_goal"].node_id in branch.causal_predictions
    print("Stage A: 4-node causal graph + 2 goals, intervention propagates through branch predictions -> PASS")
    return nodes, {"ship": ship_goal.goal_id, "quality": quality_goal.goal_id}


def stage_b(runtime: V0Runtime, nodes: dict[str, CausalNode], goals: dict[str, str]) -> list[str]:
    runtime.counterfactual_engine.current_actual_state = {"progress": 0.1, "quality": 0.2}
    branches = runtime.imagine_for_goal(goals["ship"])
    top = top_alternatives(runtime.counterfactual_engine, goals["ship"], top_k=3)
    assert branches
    assert top
    print("Stage B: Generated top imagined branches for ship goal ranked by predicted utility -> PASS")
    return [branch.branch_id for branch in branches[:2]]


def stage_c(runtime: V0Runtime, nodes: dict[str, CausalNode], _generated: list[str]) -> None:
    common = Intervention(target_node_id=nodes["focus"].node_id, new_value=1.0, rationale="baseline focus")
    novel = Intervention(target_node_id=nodes["implementation"].node_id, new_value=1.2, rationale="direct implementation push")
    branch_a = runtime.imagine([common], {"progress": 0.1, "quality": 0.2})
    branch_b = runtime.imagine([common, novel], {"progress": 0.1, "quality": 0.2})
    result = runtime.compare_branches(
        branch_a.branch_id,
        branch_b.branch_id,
        lambda state: sum(float(value) for value in state.values() if isinstance(value, (int, float))),
    )
    assert result["delta_utility"] != 0.0
    assert result["common_interventions"]
    assert result["novel_interventions_in_b"]
    print("Stage C: Compared two branches with delta utility plus common/novel interventions -> PASS")


def stage_d(runtime: V0Runtime, generated: list[str]) -> None:
    branch_id = generated[0]
    value = runtime.regret(branch_id, {"progress": 0.15, "quality": 0.2})
    assert isinstance(value, float)
    assert value > 0.0
    print("Stage D: Regret computed for actual outcome that fell short of an alternative -> PASS")


def stage_e(runtime: V0Runtime, nodes: dict[str, CausalNode]) -> None:
    token = runtime.issue_capability(
        adapter="mcpfs",
        allowed_actions=("counterfactual:imagine",),
        granted_capabilities=("counterfactual:imagine",),
    )
    payload = {
        "actual_state": {"progress": 0.1, "quality": 0.2},
        "interventions": [
            {
                "target_node_id": nodes["focus"].node_id,
                "new_value": 1.1,
                "intervention_kind": "set",
                "rationale": "mcpfs imagined focus increase",
            }
        ],
    }
    runtime.write("/counterfactual/imagine", json.dumps(payload), token.token_id)
    result = json.loads(str(runtime.read("/counterfactual/imagine")))["last_result"]
    assert result["ok"] is True

    runtime.gate.revoke(token.token_id, "counterfactual demo revoked token")
    denied = False
    try:
        runtime.write("/counterfactual/imagine", json.dumps(payload), token.token_id)
    except McpfsPermissionDenied:
        denied = True
    assert denied
    print("Stage E: Capability-gated imagine via mcpfs succeeds, then revoked token is denied -> PASS")


if __name__ == "__main__":
    main()
