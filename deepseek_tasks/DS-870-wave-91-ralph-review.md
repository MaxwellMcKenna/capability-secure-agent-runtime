# DS-870: WAVE_91 Ralph review

You are implementing one bounded slice of the AI-native substrate.

Wave: Substrate Daemon And Surface Foundation, DS-861 To DS-870
Wave goal: stand up the substrate as a long-running daemon with a clean HTTP/websocket API, then build the native application shell that fills the user's screen.
Question this task helps answer: can a human boot a machine, see the substrate as the entire computing surface, and never see the underlying OS?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `docs/reviews/WAVE_91_RALPH_REVIEW.md`
- `tests/test_ai_native_wave91_review.py`

Task requirements:
- Output: `docs/reviews/WAVE_91_RALPH_REVIEW.md`, `tests/test_ai_native_wave91_review.py`.
- Wave-level test: substrate daemon launches, app connects via websocket, full-screen window opens, layout grid renders, signed installer can be installed and uninstalled.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
