# DS-860: WAVE_90 Ralph review and M9 acceptance

You are implementing one bounded slice of the AI-native substrate.

Wave: Substrate Stack Synthesis And M9 Acceptance, DS-851 To DS-860
Wave goal: complete top-to-bottom synthesis. The substrate civilization spec.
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
- `docs/reviews/WAVE_90_RALPH_REVIEW.md`
- `docs/reviews/M9_ACCEPTANCE_RALPH_REVIEW.md`
- `tests/test_ai_native_m9_acceptance_review.py`

Task requirements:
- Output: `docs/reviews/WAVE_90_RALPH_REVIEW.md`, `docs/reviews/M9_ACCEPTANCE_RALPH_REVIEW.md`, `tests/test_ai_native_m9_acceptance_review.py`.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
