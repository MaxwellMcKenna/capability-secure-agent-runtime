# DS-229: closed-loop self-improvement simulation

You are implementing one bounded slice of the AI-native substrate.

Wave: Governed Learning Loop, DS-221 To DS-230
Wave goal: make learning improve future work without unsafe self-modification.
Question this task helps answer: can verified histories become better tools, routes, memories, policies, and reputations without poisoning the substrate?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/closed_loop_self_improvement_simulation.py`
- `tests/test_ai_native_closed_loop_self_improvement_simulation.py`

Task requirements:
- Simulate an improvement cycle from outcome to candidate to proof to promotion to rollback.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
