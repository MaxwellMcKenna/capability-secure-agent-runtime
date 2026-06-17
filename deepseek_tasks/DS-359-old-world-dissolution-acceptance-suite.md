# DS-359: old-world dissolution acceptance suite

You are implementing one bounded slice of the AI-native substrate.

Wave: Old-World Dissolution Adapters, DS-351 To DS-360
Wave goal: make old-world software subordinate by extracting affordances into the substrate.
Question this task helps answer: can apps, websites, files, APIs, and services be reduced to typed affordances without becoming the architecture?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/old_world_dissolution_acceptance_suite.py`
- `tests/test_ai_native_old_world_dissolution_acceptance_suite.py`

Task requirements:
- Test affordance extraction, file projection, API gateway, browser quarantine, workflow decomposition, credentials, evidence, and risk.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
