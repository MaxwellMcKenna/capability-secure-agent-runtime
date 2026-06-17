# DS-110: economy docs and CLI

You are implementing one bounded slice of the AI-native substrate.

Wave: Agent Economy V1, DS-101 To DS-110
Wave goal: make work delegation economically meaningful.
Question this task helps answer: can agents price, buy, sell, prove, settle, dispute, and build reputation for bounded work?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/economy_cli.py`
- `docs/AI_NATIVE_ECONOMY_CLI.md`
- `tests/test_ai_native_economy_cli.py`

Task requirements:
- Provide inspectable market, contract, escrow, dispute, and reputation views.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
