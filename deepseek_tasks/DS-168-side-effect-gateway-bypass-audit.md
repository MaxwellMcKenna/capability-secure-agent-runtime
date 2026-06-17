# DS-168: side-effect gateway bypass audit

You are implementing one bounded slice of the AI-native substrate.

Wave: Hostile Environment Hardening, DS-161 To DS-170
Wave goal: make safety properties harder to fake.
Question this task helps answer: can authority, proof, memory, and side effects survive hostile content and compromised agents?

Important boundaries:
- Do not ask for or depend on strategy, Ralph review, roadmap, or private vision docs.
- Use only the files supplied by the manifest as context.
- Modify only the allowed output files below; the runner will reject anything else.
- Keep it deterministic and stdlib-only unless an existing imported local module already provides the behavior.
- Prefer small, typed dataclasses/functions that compose with existing `agent_environment_lab.ai_native` modules.
- Add focused tests that prove the behavior and fail closed for risky authority, policy, or side-effect cases.
- Do not weaken, delete, or skip existing tests.

Allowed output files:
- `src/agent_environment_lab/ai_native/side_effect_gateway_bypass_audit.py`
- `tests/test_ai_native_side_effect_gateway_bypass_audit.py`

Task requirements:
- Add tests that search for command, filesystem, git, network, browser, and device paths that bypass the gateway.

Implementation shape:
- Create a narrow module for the capability unless this task explicitly targets docs or TypeScript.
- Model state transitions explicitly enough that later waves can inspect, replay, or verify them.
- Where authority, money, side effects, memory, or cross-peer communication appear, require explicit policy/capability/proof inputs.
- Tests should exercise success, denial/failure, serialization where relevant, and one edge case.

Done means `./verify.sh` passes after this task.
