# DS-463: ToM update mechanics

You are implementing one bounded slice of the AI-native substrate.

Wave: Theory-Of-Other-Minds, DS-461 To DS-470
Wave goal: model another agent's beliefs, goals, capabilities, and intentions as recursive belief structures with confidence and provenance. Required for negotiation, deception detection, and multi-agent coordination beyond simple message-passing.
Question this task helps answer: can an agent reason about what another agent thinks, including what that other agent thinks about this agent?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/tom_update_mechanics.py`
- `tests/test_ai_native_tom_update_mechanics.py`

Task requirements:
- Bayesian update on observed actions: when agent B does action X, update A's model of B's beliefs/goals.
- Integrate with causal_ledger: every observation that updates ToM emits an event.
- Add tests for action-driven update, evidence accumulation, and confidence decay.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
