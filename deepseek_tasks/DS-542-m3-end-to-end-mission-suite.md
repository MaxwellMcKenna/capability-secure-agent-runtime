# DS-542: M3 end-to-end mission suite

You are implementing one bounded slice of the AI-native substrate.

Wave: M3 Acceptance And Ralph Review, DS-541 To DS-550
Wave goal: validate the cathedral end-to-end. M3 acceptance demo: a single intent runs end-to-end through the cognitive runtime, generating beliefs, simulating counterfactuals, querying ToM about a counterparty, consulting constitution, exploring with curiosity, recording wisdom, producing witnessed decision.
Question this task helps answer: does the cathedral, as built, demonstrate substrate cognition that no LLM-plus-tools assembly can match?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/m3_end_to_end_mission_suite.py`
- `tests/test_ai_native_m3_end_to_end_mission_suite.py`

Task requirements:
- A single high-stakes ambiguous intent runs through full cognitive runtime; trace captured.
- Multiple scenarios: negotiation, exploration, decision under uncertainty.
- Add tests.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
