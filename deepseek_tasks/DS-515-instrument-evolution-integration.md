# DS-515: instrument-evolution integration

You are implementing one bounded slice of the AI-native substrate.

Wave: Wisdom And Long-Term Learning, DS-511 To DS-520
Wave goal: extract policy-level lessons from many episodes, distinguish durable patterns from situational noise, generate priors for future intents. Memory becomes learned wisdom, not just recall. Integrates with instrument evolution.
Question this task helps answer: can the substrate accumulate generalizable wisdom that improves outcomes on novel intents?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/instrument_evolution_integration.py`
- `tests/test_ai_native_instrument_evolution_integration.py`

Task requirements:
- Wisdom patterns inform which instruments to promote, which to retire.
- Bidirectional: instrument-evolution outcomes update wisdom.
- Add tests for promotion and retirement guided by wisdom.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
