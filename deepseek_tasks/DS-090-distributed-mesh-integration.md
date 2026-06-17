# DS-090: distributed mesh integration tests

You are implementing one bounded slice of the AI-native substrate.

Wave: Distributed Mesh, DS-081 To DS-090
Wave goal: make multiple machines act as one AI-native substrate.
Question this task helps answer: can multiple machines safely behave as one substrate without centralizing all trust?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/distributed_mesh_integration.py`
- `tests/test_ai_native_distributed_mesh_integration.py`

Task requirements:
- Simulate peer loss, duplicate messages, stale revocation, and capsule conflict.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
