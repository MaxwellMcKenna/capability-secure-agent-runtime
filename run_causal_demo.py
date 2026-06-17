from __future__ import annotations

import json
import tempfile
from pathlib import Path

from agent_environment_lab.causal import CausalNode, attribution, propagate
from agent_environment_lab.mcpfs import McpfsPermissionDenied
from agent_environment_lab.v0_runtime import V0Runtime


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="causal-demo-") as tmp:
        runtime = V0Runtime.boot({"__base_dir__": str(Path(tmp))})
        try:
            nodes = stage_a(runtime)
            stage_b(runtime, nodes)
            stage_c(runtime, nodes)
            stage_d(runtime, nodes)
            stage_e(runtime, nodes)
        finally:
            runtime.shutdown()


def stage_a(runtime: V0Runtime) -> dict[str, CausalNode]:
    graph = runtime.causal_graph
    nodes = {
        "feedback": CausalNode(kind="event", referent_id="event:user_feedback", description="user feedback"),
        "spec": CausalNode(kind="event", referent_id="event:feature_spec", description="feature spec"),
        "implementation": CausalNode(kind="event", referent_id="event:implementation", description="implementation"),
        "tests": CausalNode(kind="event", referent_id="event:tests", description="tests"),
        "ship": CausalNode(kind="event", referent_id="event:ship", description="ship"),
    }
    for node in nodes.values():
        graph.register_node(node)
    runtime.assert_cause(nodes["feedback"].node_id, nodes["spec"].node_id, "feedback clarifies requirements", 0.9, "observed", 0.9)
    runtime.assert_cause(nodes["spec"].node_id, nodes["implementation"].node_id, "spec guides code", 0.85, "asserted", 0.85)
    runtime.assert_cause(nodes["implementation"].node_id, nodes["tests"].node_id, "implemented behavior enables tests", 0.8, "asserted", 0.8)
    runtime.assert_cause(nodes["tests"].node_id, nodes["ship"].node_id, "passing tests enable shipping", 0.95, "asserted", 0.9)

    causes = graph.causes_of(nodes["ship"].node_id, max_depth=4)
    assert [node.node_id for node, _path in causes] == [
        nodes["tests"].node_id,
        nodes["implementation"].node_id,
        nodes["spec"].node_id,
        nodes["feedback"].node_id,
    ]
    print("Stage A: Build 5-node graph and query full causes_of(ship) chain -> PASS")
    return nodes


def stage_b(runtime: V0Runtime, nodes: dict[str, CausalNode]) -> None:
    predictions = runtime.predict_effects(nodes["feedback"].node_id, {"value": 1.0}, max_depth=4)
    assert nodes["ship"].node_id in predictions
    assert predictions[nodes["ship"].node_id]["value"] > 0.0
    print("Stage B: propagate() from positive user feedback predicts downstream ship state -> PASS")


def stage_c(runtime: V0Runtime, nodes: dict[str, CausalNode]) -> None:
    predictions = runtime.intervene_counterfactual(nodes["implementation"].node_id, 1.0)
    assert nodes["tests"].node_id in predictions
    assert nodes["spec"].node_id not in predictions
    print("Stage C: intervene() on implementation predicts effects independent of upstream -> PASS")


def stage_d(runtime: V0Runtime, nodes: dict[str, CausalNode]) -> None:
    ranked = attribution(runtime.causal_graph, nodes["ship"].node_id, {"value": -1.0})
    assert ranked[0][0] == nodes["tests"].node_id
    print("Stage D: attribution() ranks the direct tests gate as most responsible for ship -> PASS")


def stage_e(runtime: V0Runtime, nodes: dict[str, CausalNode]) -> None:
    token = runtime.issue_capability(
        adapter="mcpfs",
        allowed_actions=("causal:assert",),
        granted_capabilities=("causal:assert",),
    )
    payload = {
        "source_id": nodes["feedback"].node_id,
        "target_id": nodes["ship"].node_id,
        "mechanism": "urgent feedback can directly alter ship readiness",
        "strength": 0.3,
        "evidence_type": "hypothesized",
        "confidence": 0.5,
    }
    runtime.write("/causal/edges", json.dumps(payload), token.token_id)
    assert runtime.causal_graph.paths(nodes["feedback"].node_id, nodes["ship"].node_id)

    runtime.gate.revoke(token.token_id, "causal demo revoked token")
    denied = False
    try:
        runtime.write("/causal/edges", json.dumps(payload), token.token_id)
    except McpfsPermissionDenied:
        denied = True
    assert denied
    print("Stage E: Capability-gated assert_cause via mcpfs succeeds then revoked token is denied -> PASS")


if __name__ == "__main__":
    main()
