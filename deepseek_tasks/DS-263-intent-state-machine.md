# DS-263: intent state machine

You are implementing one bounded slice of the AI-native substrate.

Wave: Intent Operating System, DS-261 To DS-270
Wave goal: make intent graphs behave like the native process model for agents.
Question this task helps answer: can work be compiled, scheduled, paused, resumed, cancelled, and audited without becoming an app workflow?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/intent_state_machine.py`
- `tests/test_ai_native_intent_state_machine.py`

Task requirements:
- Enforce allowed transitions for planned, ready, running, waiting, blocked, reviewing, committed, failed, cancelled, and rolled-back intents.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
