# DS-475: principle update lifecycle

You are implementing one bounded slice of the AI-native substrate.

Wave: Constitution As Reasoning Layer, DS-471 To DS-480
Wave goal: build an actual constitutional reasoner. Wave 42 of M2 was titled "Constitutional AI Layer" but the task list was alignment-checking. This wave is principle elicitation, principle composition, principle conflict resolution, principle update lifecycle, and a recursive value-check that can hold contradictions and reason about them — not just gate on them.
Question this task helps answer: can the substrate hold contradictory principles and reason about which apply, when, and why?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/principle_update_lifecycle.py`
- `tests/test_ai_native_principle_update_lifecycle.py`

Task requirements:
- Add, revise, retract principles with explicit authority and audit trail.
- Migration when retracting an active principle: replay affected commits, verify policy still holds.
- Add tests for update lifecycle and replay-on-retraction.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
