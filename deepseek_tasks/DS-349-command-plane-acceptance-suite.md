# DS-349: command plane acceptance suite

You are implementing one bounded slice of the AI-native substrate.

Wave: Human Command Without Apps M2, DS-341 To DS-350
Wave goal: let humans command the machine without operating its internal workflow.
Question this task helps answer: can humans steer goals, authority, risk, memory, proof, budget, and markets through command objects?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/command_plane_acceptance_suite.py`
- `tests/test_ai_native_command_plane_acceptance_suite.py`

Task requirements:
- Verify command objects, goal compilation, consequence simulation, approvals, briefings, debriefs, and policy edits.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
