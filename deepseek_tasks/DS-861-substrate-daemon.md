# DS-861: substrate daemon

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
- `src/agent_environment_lab/ai_native/substrate_daemon.py`
- `tests/test_ai_native_substrate_daemon.py`

Task requirements:
- Headless HTTP service exposing read/write API for intents, capabilities, branches, proofs, memory, ledger.
- Single-process service launched on boot; survives client disconnects.
- Add tests for daemon lifecycle, restart recovery, graceful shutdown.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
