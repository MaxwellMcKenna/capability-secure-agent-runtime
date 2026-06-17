# DS-881: communicate primitive

You are implementing one bounded slice of the AI-native substrate.

Wave: Substrate-Native Primitives, DS-881 To DS-890
Wave goal: build the five substrate-native action primitives that replace old-world apps. The user never opens "Gmail" — they express "communicate with X" and the substrate routes via the right instrument.
Question this task helps answer: can the user accomplish real work (communication, scheduling, knowledge, decisions, tracking) without touching any old-world app interface?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/communicate_primitive.py`
- `tests/test_ai_native_communicate_primitive.py`

Task requirements:
- `communicate` intent with target, content, urgency, channel preferences.
- Substrate decides which instrument fires (email, slack, signal, voice).
- Capability-gated; verifier-mediated (tone check, anti-spam).
- Add tests for routing logic and capability enforcement.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
