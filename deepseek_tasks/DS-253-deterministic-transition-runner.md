# DS-253: deterministic transition runner

You are implementing one bounded slice of the AI-native substrate.

Wave: Substrate Kernel Contracts, DS-251 To DS-260
Wave goal: make the kernel-level contracts explicit enough that later work can compose without hidden assumptions.
Question this task helps answer: can this substrate expose a coherent object runtime instead of a collection of modules?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/deterministic_transition_runner.py`
- `tests/test_ai_native_deterministic_transition_runner.py`

Task requirements:
- Run state transitions as deterministic operations with inputs, outputs, events, proofs, and rollback metadata.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
