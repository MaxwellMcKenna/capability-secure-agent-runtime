# DS-521: cognitive_runtime module

You are implementing one bounded slice of the AI-native substrate.

Wave: Cognitive Layer Integration, DS-521 To DS-530
Wave goal: wire all cognitive layers into a coherent runtime. Belief ↔ Goal ↔ Causal ↔ Counterfactual ↔ Meta ↔ ToM ↔ Constitution ↔ Imagination ↔ Salience ↔ Curiosity ↔ Wisdom. Each layer queries and updates others through capability-gated paths.
Question this task helps answer: do the cognitive layers compose into a coherent reasoning runtime, or do they only work standalone?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/cognitive_runtime_module.py`
- `tests/test_ai_native_cognitive_runtime_module.py`

Task requirements:
- Central orchestrator that exposes a single API for cognitive operations.
- Routes belief queries, goal updates, causal inferences, counterfactual rollouts to underlying layers.
- Add tests for routing correctness.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
