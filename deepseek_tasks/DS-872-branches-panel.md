# DS-872: branches panel

You are implementing one bounded slice of the AI-native substrate.

Wave: Visible Substrate Surface, DS-871 To DS-880
Wave goal: build the seven visible panels that turn the substrate's primitives into a usable computing surface.
Question this task helps answer: when a user looks at this screen, do they see substrate operations as their primary interaction, not abstractions over apps?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/branches_panel.py`
- `tests/test_ai_native_branches_panel.py`

Task requirements:
- Center panel showing substrate-forked futures for active intents, scored by verifier mesh.
- Per-branch detail view with reasoning trace.
- User selects a branch to commit.
- Add tests for branch visualization and selection.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
