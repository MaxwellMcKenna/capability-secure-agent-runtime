# DS-246: reputation and network-effects simulator

You are implementing one bounded slice of the AI-native substrate.

Wave: M1 Acceptance And Moat, DS-241 To DS-250
Wave goal: convert the post-DS150 substrate into an M1 acceptance milestone.
Question this task helps answer: does this now look like an AI-native computer substrate, or still like an agent framework with lots of modules?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/reputation_and_network_effects_simulator.py`
- `tests/test_ai_native_reputation_and_network_effects_simulator.py`

Task requirements:
- Show how verified work history, conformance, and reputation accumulate into route, market, and trust advantages.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
