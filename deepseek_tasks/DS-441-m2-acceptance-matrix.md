# DS-441: M2 acceptance matrix

You are implementing one bounded slice of the AI-native substrate.

Wave: M2 Acceptance And Next 100 Percent Plan, DS-441 To DS-450
Wave goal: convert the post-M1 buildout into an M2 milestone and a sharper path to 100%.
Question this task helps answer: are we building a new AI-native computer substrate or a large agent framework?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/m2_acceptance_matrix.py`
- `tests/test_ai_native_m2_acceptance_matrix.py`

Task requirements:
- Codify pass, partial, fail, and unknown criteria across kernel, intent, memory, instruments, agent internet, state, authority, proof, economics, command, old-world adapters, mesh, learning, ecosystem, forensics, scale, work packs, deployment, and moat.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
