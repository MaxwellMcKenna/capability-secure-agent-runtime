# DS-279: memory substrate acceptance suite

You are implementing one bounded slice of the AI-native substrate.

Wave: Memory As Operating Substrate, DS-271 To DS-280
Wave goal: make memory behave like governed substrate state, not context stuffing.
Question this task helps answer: can agents use memory as scoped causal infrastructure without poisoning future work?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/memory_substrate_acceptance_suite.py`
- `tests/test_ai_native_memory_substrate_acceptance_suite.py`

Task requirements:
- Verify governed write, read, query, contradiction, forgetting, snapshot, and restore behavior.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
