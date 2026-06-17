# DS-176: package and command sandbox policy

You are implementing one bounded slice of the AI-native substrate.

Wave: Real Work Without Apps, DS-171 To DS-180
Wave goal: prove bounded local work can happen through substrate objects instead of human-operated apps.
Question this task helps answer: can the substrate perform useful local work while old- world files, git, shell, and tools remain subordinate compatibility layers?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/package_and_command_sandbox_policy.py`
- `tests/test_ai_native_package_and_command_sandbox_policy.py`

Task requirements:
- Model allowed commands, denied commands, environment variables, and package-manager/network boundaries.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
