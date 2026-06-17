# DS-386: reference vectors expansion

You are implementing one bounded slice of the AI-native substrate.

Wave: Protocol Standardization And Ecosystem, DS-381 To DS-390
Wave goal: make the substrate easier for outsiders to implement and verify.
Question this task helps answer: can third parties build compatible agents, instruments, verifiers, and stores without our private code?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/reference_vectors_expansion.py`
- `tests/test_ai_native_reference_vectors_expansion.py`

Task requirements:
- Expand canonical vectors for objects, envelopes, signatures, bundles, proofs, memory, mesh, and economy.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
