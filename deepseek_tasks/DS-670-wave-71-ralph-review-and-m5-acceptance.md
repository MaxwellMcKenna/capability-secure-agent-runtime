# DS-670: WAVE_71 Ralph review and M5 acceptance

You are implementing one bounded slice of the AI-native substrate.

Wave: Vertical Productization And First Revenue, DS-661 To DS-670
Wave goal: $10K MRR within 6 months of M5 start.
Question this task helps answer: 

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `docs/reviews/WAVE_71_RALPH_REVIEW.md`
- `docs/reviews/M5_ACCEPTANCE_RALPH_REVIEW.md`
- `tests/test_ai_native_m5_acceptance_review.py`

Task requirements:
- Output: `docs/reviews/WAVE_71_RALPH_REVIEW.md`, `docs/reviews/M5_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m5_acceptance_review.py`.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
