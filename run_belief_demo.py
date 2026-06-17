from __future__ import annotations

import json
import tempfile
from pathlib import Path

from agent_environment_lab.belief import doubt, surprise, update
from agent_environment_lab.mcpfs import McpfsPermissionDenied
from agent_environment_lab.v0_runtime import V0Runtime


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="belief-demo-") as tmp:
        runtime = V0Runtime.boot({"__base_dir__": str(Path(tmp))})
        try:
            stage_a(runtime)
            stage_b(runtime)
            stage_c(runtime)
            stage_d(runtime)
            stage_e(runtime)
        finally:
            runtime.shutdown()


def stage_a(runtime: V0Runtime) -> None:
    python_pref = runtime.believe("the user prefers Python", "Python", 0.72, ("profile:001",))
    runtime.believe("the user works in New York", "New York", 0.66, ("calendar:001",))
    runtime.believe("the current task is substrate work", "belief layer", 0.91, ("prompt:round18",))

    retrieved = runtime.belief_store.get(python_pref.belief_id)
    search_results = runtime.belief_store.search("prefers")
    assert retrieved is not None
    assert retrieved.point_estimate == "Python"
    assert python_pref.belief_id in [belief.belief_id for belief in search_results]
    print("Stage A: Create, retrieve, and search beliefs -> PASS")


def stage_b(runtime: V0Runtime) -> None:
    belief = runtime.belief_store.search("prefers Python")[0]
    updated = update(belief, "Python", "conversation:latest", weight=1.0)
    runtime.belief_store.register(updated)
    assert updated.confidence > belief.confidence
    print(f"Stage B: Update confidence {belief.confidence:.3f} -> {updated.confidence:.3f} -> PASS")


def stage_c(runtime: V0Runtime) -> None:
    belief = runtime.belief_store.search("prefers Python")[0]
    magnitude = surprise(belief, "Fortran")
    assert 0.0 <= magnitude <= 1.0
    assert magnitude > 0.5
    print(f"Stage C: Surprise magnitude {magnitude:.3f} -> PASS")


def stage_d(runtime: V0Runtime) -> None:
    belief = runtime.belief_store.search("prefers Python")[0]
    decayed = doubt(belief, 0.05)
    runtime.belief_store.register(decayed)
    assert decayed.confidence == max(0.0, belief.confidence - 0.05)
    print(f"Stage D: Doubt confidence {belief.confidence:.3f} -> {decayed.confidence:.3f} -> PASS")


def stage_e(runtime: V0Runtime) -> None:
    belief = runtime.belief_store.search("prefers Python")[0]
    token = runtime.issue_capability(
        adapter="mcpfs",
        allowed_actions=("belief:update",),
        granted_capabilities=("belief:update",),
    )
    path = f"/beliefs/{belief.belief_id}/update"
    runtime.write(path, json.dumps({"observation": "Python", "source": "demo:mcpfs"}), token.token_id)
    after_grant = runtime.belief_store.get(belief.belief_id)
    assert after_grant is not None
    assert after_grant.confidence > belief.confidence

    runtime.gate.revoke(token.token_id, "belief demo revoked token")
    denied = False
    try:
        runtime.write(path, json.dumps({"observation": "Python", "source": "demo:revoked"}), token.token_id)
    except McpfsPermissionDenied:
        denied = True
    assert denied is True
    print("Stage E: Capability-gated mcpfs update grant/deny -> PASS")


if __name__ == "__main__":
    main()
