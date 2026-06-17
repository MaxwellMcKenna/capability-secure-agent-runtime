from __future__ import annotations

import json
import tempfile
from dataclasses import replace
from pathlib import Path

from agent_environment_lab.goal import achieve, block_on_low_confidence, try_unblock
from agent_environment_lab.mcpfs import McpfsPermissionDenied
from agent_environment_lab.v0_runtime import V0Runtime


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        runtime = V0Runtime.boot({"__base_dir__": str(Path(tmp))})
        try:
            parent = runtime.intend(
                "Run successful product launch",
                {"kind": "max", "metric": "launch_progress", "target_value": 100},
                priority=0.95,
            )
            children = runtime.decompose_goal(
                parent.goal_id,
                [
                    {
                        "description": "Finalize launch messaging",
                        "utility_spec": {"kind": "max", "metric": "messaging_done", "target_value": 1},
                        "priority": 0.9,
                    },
                    {
                        "description": "Coordinate launch support coverage",
                        "utility_spec": {"kind": "max", "metric": "coverage_ready", "target_value": 1},
                        "priority": 0.8,
                    },
                    {
                        "description": "Publish launch announcement",
                        "utility_spec": {"kind": "max", "metric": "announcement_ready", "target_value": 1},
                        "priority": 0.85,
                    },
                ],
            )
            assert len(children) == 3
            print("Stage A: Create and decompose launch goal -> PASS")

            score = runtime.evaluation(parent.goal_id, {"launch_progress": 40})
            assert score == 0.4
            print("Stage B: Evaluate utility against current state -> PASS")

            belief = runtime.believe("launch date is confirmed", False, 0.3, ("calendar:draft",))
            block_target = runtime.goal_store.get(children[0].goal_id)
            assert block_target is not None
            blocked = block_on_low_confidence(block_target, runtime.belief_store, [belief.belief_id])
            assert blocked.status == "blocked"
            runtime.belief_store.register(replace(belief, confidence=0.82, point_estimate=True))
            unblocked = try_unblock(blocked, runtime.belief_store)
            assert unblocked.status == "active"
            print("Stage C: Block on low-confidence belief, raise confidence, auto-unblock -> PASS")

            achieve_target = runtime.goal_store.get(children[1].goal_id)
            assert achieve_target is not None
            achieved = achieve(achieve_target, {"source": "demo", "coverage_ready": True})
            loaded = runtime.goal_store.get(achieved.goal_id)
            assert loaded is not None and loaded.status == "achieved"
            print("Stage D: Achieve child goal and verify stored status -> PASS")

            token = runtime.issue_capability(
                adapter="mcpfs",
                allowed_actions=("goal:decompose",),
                granted_capabilities=("goal:decompose",),
            )
            runtime.write(
                f"/goals/{parent.goal_id}/decompose",
                json.dumps(
                    {
                        "sub_descriptions": [
                            {
                                "description": "Prepare launch retrospective",
                                "utility_spec": {
                                    "kind": "max",
                                    "metric": "retro_ready",
                                    "target_value": 1,
                                },
                                "priority": 0.5,
                            }
                        ]
                    }
                ),
                token.token_id,
            )
            runtime.gate.revoke(token.token_id, "demo revoked")
            denied = False
            try:
                runtime.write(
                    f"/goals/{parent.goal_id}/decompose",
                    json.dumps(
                        {
                            "sub_descriptions": [
                                {
                                    "description": "This revoked write must fail",
                                    "utility_spec": {
                                        "kind": "max",
                                        "metric": "revoked_write",
                                        "target_value": 1,
                                    },
                                    "priority": 0.1,
                                }
                            ]
                        }
                    ),
                    token.token_id,
                )
            except McpfsPermissionDenied:
                denied = True
            assert denied
            print("Stage E: Capability-gated mcpfs decompose succeeds then revoked token is denied -> PASS")
        finally:
            runtime.shutdown()


if __name__ == "__main__":
    main()
