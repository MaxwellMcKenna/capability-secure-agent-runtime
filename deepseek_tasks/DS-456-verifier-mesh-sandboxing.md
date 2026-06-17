# DS-456: verifier_mesh sandboxing

You are implementing one bounded slice of the AI-native substrate.

Wave: Weak-Era Hardening, DS-451 To DS-460
Wave goal: lock invariants and capability checks at every side-effect call site for code written by the deprecated `deepseek-chat` model (DS-002 through DS-168). The cathedral cannot stand on a foundation where capability checks are missing and sandboxes leak.
Question this task helps answer: can the substrate's existing primitives be trusted as load-bearing for cognitive layers?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/verifier_mesh_sandboxing.py`
- `tests/test_ai_native_verifier_mesh_sandboxing.py`

Task requirements:
- Add timeout enforcement on every verifier call.
- Add output capture limits and truncation.
- Add per-verifier resource bounds; isolate callable verifiers.
- Add tests for timeout enforcement, output bound, and resource exhaustion.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
