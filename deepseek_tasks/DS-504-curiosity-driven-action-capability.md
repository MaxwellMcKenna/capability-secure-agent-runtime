# DS-504: curiosity-driven action capability

You are implementing one bounded slice of the AI-native substrate.

Wave: Curiosity And Exploration, DS-501 To DS-510
Wave goal: drive information-seeking when belief uncertainty is high. Use MetaCog's knowledge gaps to schedule exploratory actions, balance exploitation/exploration, and integrate with verifier mesh to prove value of curiosity-driven discoveries.
Question this task helps answer: can the substrate close its own knowledge gaps without human prompting?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/curiosity_driven_action_capability.py`
- `tests/test_ai_native_curiosity_driven_action_capability.py`

Task requirements:
- Curiosity actions use attenuated capabilities: read-only by default, write only with `curiosity:commit` capability.
- Add tests for read/write distinction.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
