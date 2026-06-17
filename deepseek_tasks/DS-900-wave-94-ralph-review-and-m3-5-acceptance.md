# DS-900: WAVE_94 Ralph review and M3.5 acceptance

You are implementing one bounded slice of the AI-native substrate.

Wave: Onboarding And First Users, DS-891 To DS-900
Wave goal: a person can install the substrate workstation, complete onboarding in 60 seconds, and accomplish their first real task. Then bring 10 outside users in.
Question this task helps answer: when handed to someone outside the lab, can they bootstrap to value without help?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `docs/reviews/WAVE_94_RALPH_REVIEW.md`
- `docs/reviews/M3_5_ACCEPTANCE_RALPH_REVIEW.md`
- `tests/test_ai_native_m3_5_acceptance_review.py`

Task requirements:
- Output: `docs/reviews/WAVE_94_RALPH_REVIEW.md`, `docs/reviews/M3_5_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m3_5_acceptance_review.py`.
- Comprehensive demo recording: a user installs, onboards, does real work, recovers from an error, rolls back, all on substrate primitives.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
