# DS-532: introspection capability classes

You are implementing one bounded slice of the AI-native substrate.

Wave: Cognitive Observability And Introspection Surface, DS-531 To DS-540
Wave goal: expose cognitive state publicly. Lets external observers (humans, other substrates) see what an agent thinks. Becomes part of the public observability moat (M4).
Question this task helps answer: is the agent's cognitive state legible enough that external parties can audit and reason about it?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/introspection_capability_classes.py`
- `tests/test_ai_native_introspection_capability_classes.py`

Task requirements:
- `cognitive:read:public` for non-sensitive state.
- `cognitive:read:full` for full state including beliefs about counterparties.
- Add tests for capability scope enforcement.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
