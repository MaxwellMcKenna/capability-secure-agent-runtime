# DS-141: public protocol specs

You are implementing one bounded slice of the AI-native substrate.

Wave: Standards And Ecosystem, DS-141 To DS-150
Wave goal: make the platform bigger than this repo.
Question this task helps answer: can third parties interoperate without private implementation knowledge?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `docs/AI_NATIVE_PUBLIC_PROTOCOLS.md`
- `tests/test_ai_native_public_protocol_specs.py`

Task requirements:
- Publish versioned specs for intent, capsule, capability, agent port, proof, contract, mesh, memory, and economy protocols.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
