# DS-493: attention scheduler integration

You are implementing one bounded slice of the AI-native substrate.

Wave: Salience And Attention, DS-491 To DS-500
Wave goal: rank beliefs, goals, events, and imagined worlds by relevance to active intents, novelty, risk, and deadline pressure. Required for any agent operating in high-volume contexts.
Question this task helps answer: can the substrate decide what matters right now without exhausting compute on irrelevant context?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/attention_scheduler_integration.py`
- `tests/test_ai_native_attention_scheduler_integration.py`

Task requirements:
- Replace round-robin in `attention_scheduler.py` with salience-weighted scheduling.
- Add tests for scheduler behavior under varying salience.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
